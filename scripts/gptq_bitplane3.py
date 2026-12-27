#!/usr/bin/env python3
"""
zLLM GPTQ-BitPlane3 Converter (Zero-QAT Post-Training Quantization on Consumer GPU)
===================================================================================
Converts a Hugging Face Qwen2/Qwen2.5 CausalLM directly into a standalone `.zllm` v1
binary file using sequential layer-wise GPTQ (Cholesky Hessian error compensation) +
per-group optimal MSE scale grid-search:

  - FFN (`gate_proj`, `up_proj`, `down_proj`):
      Exact 3-plane dyadic bit-plane grid:
        w_hat = scale_fp16 * q,  q in {-7, -5, -3, -1, +1, +3, +5, +7}, group_size=128
  - Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`):
      Exact group-32 symmetric INT4 grid (`int4_g32`):
        w_hat = scale_fp16 * q,  q in {-8..+7}, group_size=32
  - Embeddings / lm_head:
      Row-wise symmetric INT8 (`int8_row`) + Plane-0 lm_head screening table
  - Embedded BPE vocab tables + tokenizer.json for standalone `zllm-run.exe`

Calibration uses `Salesforce/wikitext` (`wikitext-2-raw-v1`, `train` split ONLY;
strictly disjoint from the `test` split used for PPL evaluation).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm.zllm_format import ZLLMWriter, build_compact_vocab_blobs


def find_optimal_scale_bp3(W_grp: torch.Tensor, n_grid: int = 24) -> torch.Tensor:
    """
    Grid-search optimal FP16 scale per row for a [M, 128] group onto the exact
    3-plane odd dyadic grid {-7, -5, -3, -1, +1, +3, +5, +7}.
    """
    max_abs = W_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [M, 1]
    best_err = torch.full((W_grp.shape[0],), float("inf"), device=W_grp.device, dtype=torch.float32)
    best_sc = (max_abs / 7.0).squeeze(-1).to(torch.float16)

    # Search shrink factor alpha in [0.45, 1.00]
    for i in range(n_grid):
        alpha = 1.0 - (0.55 * i / max(n_grid - 1, 1))
        sc_fp16 = ((max_abs * alpha) / 7.0).clamp(min=1e-6).to(torch.float16)
        sc_f = sc_fp16.float()
        idx = torch.clamp(torch.round((W_grp / sc_f + 7.0) * 0.5), 0.0, 7.0)
        q = sc_f * (2.0 * idx - 7.0)
        err = (W_grp - q).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc_fp16.squeeze(-1), best_sc)

    return best_sc  # [M] float16


def find_optimal_scale_int4(W_grp: torch.Tensor, n_grid: int = 16) -> torch.Tensor:
    """
    Grid-search optimal FP16 scale per row for a [M, 32] group onto the exact
    symmetric INT4 grid {-8, -7, ..., +7}.
    """
    max_abs = W_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
    best_err = torch.full((W_grp.shape[0],), float("inf"), device=W_grp.device, dtype=torch.float32)
    best_sc = (max_abs / 7.0).squeeze(-1).to(torch.float16)

    for i in range(n_grid):
        alpha = 1.0 - (0.35 * i / max(n_grid - 1, 1))
        sc_fp16 = ((max_abs * alpha) / 7.0).clamp(min=1e-6).to(torch.float16)
        sc_f = sc_fp16.float()
        q = torch.clamp(torch.round(W_grp / sc_f), -8.0, 7.0) * sc_f
        err = (W_grp - q).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc_fp16.squeeze(-1), best_sc)

    return best_sc  # [M] float16


@torch.no_grad()
def cholesky_hessian_inv(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    """Compute upper-triangular Cholesky factor of H^{-1} with standard GPTQ dampening."""
    K = H.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(K, device=H.device)
    H[diag_idx, diag_idx] += damp

    # Retry with stronger dampening if numerical instability occurs
    for mult in (1.0, 5.0, 20.0, 100.0):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)
            return H_inv_chol
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult
    raise RuntimeError("Cholesky factorization failed even after dampening.")


@torch.no_grad()
def gptq_quantize_bp3(
    weight: torch.Tensor,
    H_inv: torch.Tensor,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPTQ onto exact 3-Plane Dyadic Bit-Plane grid (group_size=128, FP16 scales).
    Returns:
      - W_deq:      [M, K] float32 dequantized weight (exact hardware value)
      - q_idx:      [M, K] uint8 in [0..7]
      - scales_f16: [M, K // 128] float16
    """
    W = weight.detach().float().clone()
    M, K = W.shape
    assert K % group_size == 0
    n_groups = K // group_size

    W_deq = torch.empty_like(W)
    q_idx_all = torch.empty((M, K), dtype=torch.uint8, device=W.device)
    scales_all = torch.empty((M, n_groups), dtype=torch.float16, device=W.device)

    for g in range(n_groups):
        i1 = g * group_size
        i2 = i1 + group_size
        W1 = W[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]

        # Optimal FP16 scale on the current residual group
        sc_fp16 = find_optimal_scale_bp3(W1)  # [M]
        scales_all[:, g] = sc_fp16
        sc_f = sc_fp16.float()  # [M]

        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        idx1 = torch.empty((M, group_size), dtype=torch.uint8, device=W.device)

        for j in range(group_size):
            w_col = W1[:, j]
            d = Hinv1[j, j]
            idx_j = torch.clamp(torch.round((w_col / sc_f + 7.0) * 0.5), 0.0, 7.0)
            q_col = sc_f * (2.0 * idx_j - 7.0)

            Q1[:, j] = q_col
            idx1[:, j] = idx_j.to(torch.uint8)
            err_j = (w_col - q_col) / d
            Err1[:, j] = err_j

            if j + 1 < group_size:
                W1[:, j + 1 :] -= err_j.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        W_deq[:, i1:i2] = Q1
        q_idx_all[:, i1:i2] = idx1
        if i2 < K:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return W_deq, q_idx_all, scales_all


@torch.no_grad()
def gptq_quantize_int4_g32(
    weight: torch.Tensor,
    H_inv: torch.Tensor,
    group_size: int = 32,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPTQ onto exact group-32 symmetric INT4 grid (`int4_g32`, q in [-8..+7]).
    Returns:
      - W_deq:      [M, K] float32 dequantized weight
      - u_all:      [M, K] uint8 in [0..15] (q + 8)
      - scales_f16: [M, K // 32] float16
    """
    W = weight.detach().float().clone()
    M, K = W.shape
    assert K % group_size == 0
    n_groups = K // group_size

    W_deq = torch.empty_like(W)
    u_all = torch.empty((M, K), dtype=torch.uint8, device=W.device)
    scales_all = torch.empty((M, n_groups), dtype=torch.float16, device=W.device)

    for i1 in range(0, K, block_size):
        i2 = min(i1 + block_size, K)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]
        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        u1 = torch.empty((M, cnt), dtype=torch.uint8, device=W.device)

        sc_f = None
        for j in range(cnt):
            col = i1 + j
            if col % group_size == 0:
                g = col // group_size
                sc_fp16 = find_optimal_scale_int4(W1[:, j : j + group_size])
                scales_all[:, g] = sc_fp16
                sc_f = sc_fp16.float()

            w_col = W1[:, j]
            d = Hinv1[j, j]
            q_int = torch.clamp(torch.round(w_col / sc_f), -8.0, 7.0)
            q_col = q_int * sc_f

            Q1[:, j] = q_col
            u1[:, j] = (q_int + 8.0).to(torch.uint8)
            err_j = (w_col - q_col) / d
            Err1[:, j] = err_j

            if j + 1 < cnt:
                W1[:, j + 1 :] -= err_j.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        W_deq[:, i1:i2] = Q1
        u_all[:, i1:i2] = u1
        if i2 < K:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return W_deq, u_all, scales_all


def pack_bp3_from_exact(q_idx: torch.Tensor, scales_fp16: torch.Tensor, group_size: int = 128) -> Tuple[bytes, bytes, bytes]:
    """Pack exact `(q_idx [M,K], scales_fp16 [M, K//128])` into zLLM C/CUDA binary layout."""
    M, K = q_idx.shape
    n_tiles = M // 16
    n_groups = K // group_size
    q = q_idx.cpu().view(n_tiles, 16, n_groups, group_size).permute(0, 2, 1, 3).contiguous()
    bits_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)

    def _pack_plane(bits: torch.Tensor) -> torch.Tensor:
        return (bits.view(n_tiles, n_groups, 16, group_size // 8, 8) * bits_w).sum(
            dim=-1, dtype=torch.uint8
        ).contiguous()

    p0 = _pack_plane((q >> 2) & 1)
    p1 = _pack_plane((q >> 1) & 1)
    p2 = _pack_plane(q & 1)
    p12 = torch.cat([p1, p2], dim=2).contiguous()
    sc = scales_fp16.cpu().view(n_tiles, 16, n_groups).permute(0, 2, 1).contiguous()
    return p0.numpy().tobytes(), p12.numpy().tobytes(), sc.view(torch.uint16).numpy().tobytes()


def pack_int4_g32_from_exact(u_all: torch.Tensor, scales_fp16: torch.Tensor) -> Tuple[bytes, bytes]:
    """Pack exact `(u_all [M,K] in 0..15, scales_fp16 [M, K//32])` into split-nibble `int4_g32`."""
    M, K = u_all.shape
    u = u_all.cpu().view(M, K // 32, 32)
    packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).contiguous()
    sc = scales_fp16.cpu().contiguous()
    return packed.numpy().tobytes(), sc.numpy().tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description="zLLM GPTQ-BitPlane3 Converter")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-gptq-bp3.zllm"))
    parser.add_argument("--save-fakequant", type=str, default=str(REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-gptq-bp3-fakequant.pt"))
    parser.add_argument("--stats-out", type=str, default=str(REPO_ROOT / "build" / "results" / "gptq_bp3_1.5b_convert.json"))
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU is required for GPTQ conversion."
    torch.cuda.set_device(0)
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(0)
    proc = psutil.Process(os.getpid())
    peak_ram_bytes = proc.memory_info().rss

    def update_peak_ram() -> None:
        nonlocal peak_ram_bytes
        rss = proc.memory_info().rss
        if rss > peak_ram_bytes:
            peak_ram_bytes = rss

    t_start = time.perf_counter()
    print(f"[GPTQ-BP3] Model: {args.model} | Device: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"[GPTQ-BP3] Calibration: wikitext-2-raw-v1 TRAIN ({args.nsamples} x {args.seqlen} = {args.nsamples * args.seqlen} tok)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.eval()
    update_peak_ram()

    # Build calibration data strictly from WikiText-2 TRAIN split (0% overlap with TEST)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_text = "\n\n".join(x for x in wt_train["text"] if x.strip())
    train_ids = tokenizer.encode(train_text, add_special_tokens=False)
    rng = np.random.default_rng(42)
    max_start = len(train_ids) - args.seqlen - 1
    starts = rng.integers(0, max_start, size=args.nsamples)
    cal_ids = torch.tensor([train_ids[s : s + args.seqlen] for s in starts], dtype=torch.long)  # [N, S]

    # Compute initial hidden states after embed_tokens (kept on CPU to keep VRAM < 1.5 GB)
    embed_dev = model.model.embed_tokens.to(device)
    inps = torch.empty((args.nsamples, args.seqlen, cfg.hidden_size), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for b0 in range(0, args.nsamples, args.batch_size):
            b1 = min(b0 + args.batch_size, args.nsamples)
            inps[b0:b1] = embed_dev(cal_ids[b0:b1].to(device)).cpu()
    model.model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()
    update_peak_ram()

    # Precompute rotary position embeddings for [1, seqlen]
    rotary_emb = model.model.rotary_emb.to(device)
    pos_ids = torch.arange(args.seqlen, device=device).unsqueeze(0)
    with torch.no_grad():
        dummy_x = torch.zeros((1, args.seqlen, cfg.hidden_size), dtype=torch.bfloat16, device=device)
        pos_emb = rotary_emb(dummy_x, pos_ids)  # (cos, sin)
    rotary_emb.to("cpu")

    # Causal mask for seqlen
    causal_mask = torch.triu(
        torch.full((1, 1, args.seqlen, args.seqlen), float("-inf"), dtype=torch.bfloat16, device=device),
        diagonal=1,
    )

    packed_bp3: Dict[str, Tuple[bytes, bytes, bytes, List[int], List[int], List[int]]] = {}
    packed_q4: Dict[str, Tuple[bytes, bytes, int, int]] = {}

    layers = model.model.layers
    n_layers = len(layers)

    for l_idx in range(n_layers):
        t_l0 = time.perf_counter()
        layer = layers[l_idx].to(device)

        # Accumulate input Hessians for the 4 distinct input spaces in this layer:
        #   qkv (shared by q,k,v), o_proj, mlp_in (shared by gate,up), down_proj
        D = cfg.hidden_size
        F_dim = cfg.intermediate_size
        H_qkv = torch.zeros((D, D), dtype=torch.float32, device=device)
        H_o = torch.zeros((D, D), dtype=torch.float32, device=device)
        H_mlp = torch.zeros((D, D), dtype=torch.float32, device=device)
        H_down = torch.zeros((F_dim, F_dim), dtype=torch.float32, device=device)
        ns_qkv = ns_o = ns_mlp = ns_down = 0

        def make_hook(H_buf: torch.Tensor, counter_name: str):
            def _hook(_mod, inp, _out):
                nonlocal ns_qkv, ns_o, ns_mlp, ns_down
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()  # [B*S, K]
                n = x.shape[0]
                if counter_name == "qkv":
                    old_n = ns_qkv
                    ns_qkv += n
                    H_buf.mul_(old_n / ns_qkv).addmm_(x.t(), x, beta=1.0, alpha=2.0 / ns_qkv)
                elif counter_name == "o":
                    old_n = ns_o
                    ns_o += n
                    H_buf.mul_(old_n / ns_o).addmm_(x.t(), x, beta=1.0, alpha=2.0 / ns_o)
                elif counter_name == "mlp":
                    old_n = ns_mlp
                    ns_mlp += n
                    H_buf.mul_(old_n / ns_mlp).addmm_(x.t(), x, beta=1.0, alpha=2.0 / ns_mlp)
                elif counter_name == "down":
                    old_n = ns_down
                    ns_down += n
                    H_buf.mul_(old_n / ns_down).addmm_(x.t(), x, beta=1.0, alpha=2.0 / ns_down)
            return _hook

        hooks = [
            layer.self_attn.q_proj.register_forward_hook(make_hook(H_qkv, "qkv")),
            layer.self_attn.o_proj.register_forward_hook(make_hook(H_o, "o")),
            layer.mlp.gate_proj.register_forward_hook(make_hook(H_mlp, "mlp")),
            layer.mlp.down_proj.register_forward_hook(make_hook(H_down, "down")),
        ]

        with torch.no_grad():
            for b0 in range(0, args.nsamples, args.batch_size):
                b1 = min(b0 + args.batch_size, args.nsamples)
                x_b = inps[b0:b1].to(device)
                _ = layer(x_b, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)

        for h in hooks:
            h.remove()

        # 1) GPTQ Attention (int4_g32)
        Hinv_qkv = cholesky_hessian_inv(H_qkv, args.percdamp)
        del H_qkv
        for proj_name in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(layer.self_attn, proj_name)
            w_deq, u_all, sc_f16 = gptq_quantize_int4_g32(mod.weight.data, Hinv_qkv, group_size=32, block_size=128)
            mod.weight.data.copy_(w_deq.to(mod.weight.dtype))
            p_bytes, s_bytes = pack_int4_g32_from_exact(u_all, sc_f16)
            M, K = mod.weight.shape
            packed_q4[f"model.layers.{l_idx}.self_attn.{proj_name}"] = (p_bytes, s_bytes, M, K)
        del Hinv_qkv

        Hinv_o = cholesky_hessian_inv(H_o, args.percdamp)
        del H_o
        mod_o = layer.self_attn.o_proj
        w_deq, u_all, sc_f16 = gptq_quantize_int4_g32(mod_o.weight.data, Hinv_o, group_size=32, block_size=128)
        mod_o.weight.data.copy_(w_deq.to(mod_o.weight.dtype))
        p_bytes, s_bytes = pack_int4_g32_from_exact(u_all, sc_f16)
        packed_q4[f"model.layers.{l_idx}.self_attn.o_proj"] = (p_bytes, s_bytes, mod_o.weight.shape[0], mod_o.weight.shape[1])
        del Hinv_o

        # 2) GPTQ FFN (exact 3-Plane Dyadic Bit-Plane, group_size=128)
        Hinv_mlp = cholesky_hessian_inv(H_mlp, args.percdamp)
        del H_mlp
        for proj_name in ("gate_proj", "up_proj"):
            mod = getattr(layer.mlp, proj_name)
            w_deq, q_idx, sc_f16 = gptq_quantize_bp3(mod.weight.data, Hinv_mlp, group_size=128)
            mod.weight.data.copy_(w_deq.to(mod.weight.dtype))
            p0_b, p12_b, sc_b = pack_bp3_from_exact(q_idx, sc_f16, group_size=128)
            M, K = mod.weight.shape
            packed_bp3[f"model.layers.{l_idx}.mlp.{proj_name}"] = (
                p0_b, p12_b, sc_b,
                [M // 16, K // 128, 16, 16],
                [M // 16, K // 128, 32, 16],
                [M // 16, K // 128, 16],
            )
        del Hinv_mlp

        Hinv_down = cholesky_hessian_inv(H_down, args.percdamp)
        del H_down
        mod_down = layer.mlp.down_proj
        w_deq, q_idx, sc_f16 = gptq_quantize_bp3(mod_down.weight.data, Hinv_down, group_size=128)
        mod_down.weight.data.copy_(w_deq.to(mod_down.weight.dtype))
        p0_b, p12_b, sc_b = pack_bp3_from_exact(q_idx, sc_f16, group_size=128)
        M, K = mod_down.weight.shape
        packed_bp3[f"model.layers.{l_idx}.mlp.down_proj"] = (
            p0_b, p12_b, sc_b,
            [M // 16, K // 128, 16, 16],
            [M // 16, K // 128, 32, 16],
            [M // 16, K // 128, 16],
        )
        del Hinv_down

        # 3) Propagate quantized layer outputs to become inputs for layer l+1
        with torch.no_grad():
            for b0 in range(0, args.nsamples, args.batch_size):
                b1 = min(b0 + args.batch_size, args.nsamples)
                x_b = inps[b0:b1].to(device)
                out_b = layer(x_b, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                if isinstance(out_b, tuple):
                    out_b = out_b[0]
                inps[b0:b1] = out_b.cpu()

        layer.to("cpu")
        torch.cuda.empty_cache()
        update_peak_ram()
        if (l_idx + 1) % 4 == 0 or l_idx == n_layers - 1:
            print(
                f"  [Layer {l_idx+1:2d}/{n_layers}] {time.perf_counter() - t_l0:.2f}s | "
                f"VRAM peak={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB | "
                f"RAM peak={peak_ram_bytes/(1024**3):.2f} GiB",
                flush=True,
            )

    del inps, causal_mask, pos_emb, pos_ids
    gc.collect()
    torch.cuda.empty_cache()

    # Export bit-exact `.zllm` v1 file
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    head_dim = getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // int(cfg.num_attention_heads))
    compact_cfg = {
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
        "head_dim": int(head_dim),
        "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
        "rope_theta": float(getattr(cfg, "rope_theta", 1_000_000.0)),
        "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", True)),
        "eos_token_id": cfg.eos_token_id,
        "bos_token_id": getattr(cfg, "bos_token_id", None),
    }

    writer = ZLLMWriter(
        out_path,
        metadata={
            "model_id": f"{args.model}-zllm-gptq-bp3",
            "architecture": "Qwen2ForCausalLM",
            "attn_dtype": "int4_g32",
            "embed_dtype": "int8",
            "ffn_format": "bp3_dyadic_g128_gptq",
            "config": compact_cfg,
        },
    )

    if getattr(tokenizer, "backend_tokenizer", None) is not None:
        tok_bytes = tokenizer.backend_tokenizer.to_str().encode("utf-8")
        writer.set_tokenizer_json(tok_bytes)
        v_bytes, v_offs, v_ranks = build_compact_vocab_blobs(tok_bytes, compact_cfg["vocab_size"])
        writer.add_raw_tensor("vocab.bytes", "u8", [len(v_bytes)], v_bytes)
        writer.add_raw_tensor("vocab.offsets", "u32", [compact_cfg["vocab_size"] + 1], v_offs)
        writer.add_raw_tensor("vocab.ranks", "i32", [compact_cfg["vocab_size"]], v_ranks)

    for prefix, (p0_b, p12_b, sc_b, s0, s12, ssc) in packed_bp3.items():
        writer.add_raw_tensor(f"{prefix}.plane0", "bp3_plane0", s0, p0_b)
        writer.add_raw_tensor(f"{prefix}.plane12", "bp3_plane12", s12, p12_b)
        writer.add_raw_tensor(f"{prefix}.scales", "bp3_scales", ssc, sc_b)

    for prefix, (p_bytes, s_bytes, M, K) in packed_q4.items():
        writer.add_raw_tensor(f"{prefix}.int4", "int4_g32", [M, K // 2], p_bytes)
        writer.add_raw_tensor(f"{prefix}.q4_scales", "fp16", [M, K // 32], s_bytes)

    sd = model.state_dict()
    lm_head_t = sd.get("model.embed_tokens.weight")
    skip_w = {f"{p}.weight" for p in packed_bp3} | {f"{p}.weight" for p in packed_q4}
    for name, tensor in sd.items():
        if name in skip_w:
            continue
        if compact_cfg["tie_word_embeddings"] and name == "lm_head.weight" and lm_head_t is not None:
            continue
        if name in ("model.embed_tokens.weight", "lm_head.weight") and tensor.ndim == 2:
            writer.add_int8_rowwise_linear(name[: -len(".weight")], tensor)
        else:
            t_dtype = "fp32" if "norm" in name else "fp16"
            writer.add_torch_tensor(name, tensor, target_dtype=t_dtype)

    if lm_head_t is not None:
        writer.add_lm_head_plane0_screen(lm_head_t, group_size=128)

    writer.finalize()
    total_sec = time.perf_counter() - t_start
    update_peak_ram()

    # Save fake-quant PyTorch state_dict for apples-to-apples Step 2(a) eval
    if args.save_fakequant:
        torch.save(model.state_dict(), args.save_fakequant)

    file_mb = out_path.stat().st_size / (1024**2)
    peak_vram_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_vram_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
    peak_ram_gb = peak_ram_bytes / (1024**3)

    stats = {
        "model": args.model,
        "method": "Sequential layer-wise GPTQ (Cholesky Hessian, damp=0.01) + per-group optimal MSE FP16 scale search (FFN bp3 g128 {-7..+7}, Attn int4_g32 {-8..+7})",
        "calibration": f"wikitext-2-raw-v1 train ({args.nsamples} x {args.seqlen} tok)",
        "gpu": torch.cuda.get_device_name(0),
        "convert_time_sec": round(total_sec, 2),
        "peak_vram_allocated_gib": round(peak_vram_alloc_gb, 3),
        "peak_vram_reserved_gib": round(peak_vram_res_gb, 3),
        "peak_ram_gib": round(peak_ram_gb, 3),
        "zllm_path": str(out_path),
        "zllm_size_mib": round(file_mb, 2),
        "zllm_size_mb_decimal": round(out_path.stat().st_size / 1e6, 2),
    }
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n[GPTQ-BP3] DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
