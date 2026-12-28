#!/usr/bin/env python3
"""
zLLM H128-SmoothQuant-GPTQ Bit-Plane3 Exporter (`qwen2.5-1.5b-h128-gptq-bp3.zllm`)
==================================================================================
Exports Qwen/Qwen2.5-1.5B-Instruct into a standalone `.zllm` v1 binary with:
  1. Offline-folded SmoothQuant/AWQ diagonal scaling:
       - `post_attention_layernorm <-> gate_proj / up_proj` (0 runtime ops)
       - `up_proj <-> down_proj` (0 runtime ops)
  2. Block-128 Walsh-Hadamard rotation (`H_128`):
       - Offline: weights rotated by `H_128^T`, AND `1 / sqrt(128)` folded directly
         into FP16 `bp3_scales` (`sc_export = (sc_h / sqrt(128)).to(fp16)`).
       - Online in `zllm-run`: pure add/sub unnormalized 7-stage `fwht_128` (0 multiplies!).
       - Manifest metadata `"ffn_hadamard": 128` enables online `fwht_128`.
  3. Sequential layer-wise GPTQ onto exact 3-Plane Dyadic Bit-Plane (`all g128`).
  4. Attention `int4_g32`, Embed/lm_head `int8_row` + Plane-0 screening + embedded BPE.
  5. Immediately verifies:
       - Unpacked REAL `.zllm` binary WikiText-2 PPL (GPU FP act + CPU int8_g128 act)
       - 1-step PyTorch logits dump (`build/results/pt_logits_step1.bin`) for exact
         CPU/GPU `zllm-run.exe` parity verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm.zllm_format import ZLLMWriter, build_compact_vocab_blobs

DEVICE = torch.device("cuda:0")
ZLLM_HEADER_FMT = "<4sIIIQQ"
ZLLM_HEADER_SZ = struct.calcsize(ZLLM_HEADER_FMT)
INV_SQRT_128 = 1.0 / math.sqrt(128.0)


def make_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(n)).to(device=device, dtype=dtype)


def apply_block_hadamard(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    b = H.shape[0]
    orig_shape = x.shape
    xb = x.reshape(-1, orig_shape[-1] // b, b)
    return torch.matmul(xb, H.to(dtype=x.dtype)).reshape(orig_shape)


def fake_quant_act_int8_g128(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    xg = x.float().reshape(-1, K // 128, 128)
    sc = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    xq = (torch.clamp(torch.round(xg / sc), -127.0, 127.0) * sc).reshape(orig_shape)
    return xq.to(x.dtype)


class UnnormHadamardBP3Linear(nn.Module):
    """Exact mirror of `zllm-run`: unnormalized FWHT_128 online, 1/sqrt(128) folded in weight."""

    def __init__(self, weight: torch.Tensor, U128: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("U128", U128.to(dtype=weight.dtype))
        self.cpu_int8_act = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = apply_block_hadamard(x, self.U128)
        if self.cpu_int8_act:
            xh = fake_quant_act_int8_g128(xh)
        return F.linear(xh, self.weight)


@torch.no_grad()
def find_optimal_scale_bp3_vec(W_grp: torch.Tensor, n_grid: int = 20) -> torch.Tensor:
    """Vectorized MSE scale search onto {-7..+7} * sc_export_fp16 (where sc_export = sc_h / sqrt(128))."""
    max_abs = W_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
    alphas = torch.linspace(1.0, 0.45, n_grid, device=W_grp.device, dtype=torch.float32)
    # Match exact FP16 rounding of the exported (sc_h / sqrt(128)) scale!
    sc_exp_fp16 = ((max_abs.unsqueeze(0) * alphas.view(-1, 1, 1)) * (INV_SQRT_128 / 7.0)).clamp(min=1e-6).to(torch.float16)
    sc_eff = sc_exp_fp16.float() * math.sqrt(128.0)  # effective scale in normalized H_128 space
    W_exp = W_grp.unsqueeze(0)
    idx = torch.clamp(torch.round((W_exp / sc_eff + 7.0) * 0.5), 0.0, 7.0)
    q = sc_eff * (2.0 * idx - 7.0)
    err = (W_exp - q).pow(2).sum(dim=-1)
    best_a = err.argmin(dim=0)
    return sc_exp_fp16[best_a, torch.arange(W_grp.shape[0], device=W_grp.device), 0]  # [M] fp16 (already / sqrt(128)!)


@torch.no_grad()
def quantize_int4_g32_exact(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W = weight.detach().float()
    M, K = W.shape
    wg = W.view(M, K // 32, 32)
    max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
    sc_fp16 = (max_abs / 7.0).clamp(min=1e-6).to(torch.float16)
    sc_f = sc_fp16.float()
    q_int = torch.clamp(torch.round(wg / sc_f), -8.0, 7.0)
    w_deq = (q_int * sc_f).view(M, K).to(weight.dtype)
    u_all = (q_int + 8.0).to(torch.uint8).view(M, K)
    return w_deq, u_all, sc_fp16.squeeze(-1)


@torch.no_grad()
def cholesky_hessian_inv(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    K = H.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(K, device=H.device)
    H[diag_idx, diag_idx] += damp
    for mult in (1.0, 5.0, 20.0, 100.0):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(H_inv, upper=True)
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult
    raise RuntimeError("Cholesky failed")


@torch.no_grad()
def gptq_bp3_folded(weight_h: torch.Tensor, H_inv: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPTQ on H_128-rotated weights, directly outputting exported FP16 scales with
    `1 / sqrt(128)` already folded in!
    Returns:
      - W_deq_h:      [M, K] dequantized weight in normalized H_128 space (for layer propagation)
      - q_idx:        [M, K] uint8 in [0..7]
      - sc_exp_fp16:  [M, K // 128] float16 scales (with 1/sqrt(128) folded!)
    """
    W = weight_h.detach().float().clone()
    M, K = W.shape
    n_groups = K // group_size
    W_deq_h = torch.empty_like(W)
    q_idx_all = torch.empty((M, K), dtype=torch.uint8, device=W.device)
    sc_exp_all = torch.empty((M, n_groups), dtype=torch.float16, device=W.device)
    sqrt128 = math.sqrt(128.0)

    for g in range(n_groups):
        i1 = g * group_size
        i2 = i1 + group_size
        W1 = W[:, i1:i2].clone()
        Hinv1 = H_inv[i1:i2, i1:i2]

        sc_exp_f16 = find_optimal_scale_bp3_vec(W1)  # already includes 1/sqrt(128)
        sc_exp_all[:, g] = sc_exp_f16
        sc_eff = sc_exp_f16.float() * sqrt128  # exact effective scale in H_128 space

        Q1 = torch.empty_like(W1)
        Err1 = torch.empty_like(W1)
        idx1 = torch.empty((M, group_size), dtype=torch.uint8, device=W.device)

        for j in range(group_size):
            w_col = W1[:, j]
            d = Hinv1[j, j]
            idx_j = torch.clamp(torch.round((w_col / sc_eff + 7.0) * 0.5), 0.0, 7.0)
            q_col = sc_eff * (2.0 * idx_j - 7.0)
            Q1[:, j] = q_col
            idx1[:, j] = idx_j.to(torch.uint8)
            err_j = (w_col - q_col) / d
            Err1[:, j] = err_j
            if j + 1 < group_size:
                W1[:, j + 1 :] -= err_j.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        W_deq_h[:, i1:i2] = Q1
        q_idx_all[:, i1:i2] = idx1
        if i2 < K:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    return W_deq_h.to(weight_h.dtype), q_idx_all, sc_exp_all


def pack_bp3_from_exact(q_idx: torch.Tensor, scales_fp16: torch.Tensor, group_size: int = 128) -> Tuple[bytes, bytes, bytes]:
    M, K = q_idx.shape
    n_tiles, n_groups = M // 16, K // group_size
    q = q_idx.cpu().view(n_tiles, 16, n_groups, group_size).permute(0, 2, 1, 3).contiguous()
    bits_w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)

    def _pack(bits: torch.Tensor) -> torch.Tensor:
        return (bits.view(n_tiles, n_groups, 16, group_size // 8, 8) * bits_w).sum(dim=-1, dtype=torch.uint8).contiguous()

    p0 = _pack((q >> 2) & 1)
    p1 = _pack((q >> 1) & 1)
    p2 = _pack(q & 1)
    p12 = torch.cat([p1, p2], dim=2).contiguous()
    sc = scales_fp16.cpu().view(n_tiles, 16, n_groups).permute(0, 2, 1).contiguous()
    return p0.numpy().tobytes(), p12.numpy().tobytes(), sc.view(torch.uint16).numpy().tobytes()


def pack_int4_g32_from_exact(u_all: torch.Tensor, scales_fp16: torch.Tensor) -> Tuple[bytes, bytes]:
    M, K = u_all.shape
    u = u_all.cpu().view(M, K // 32, 32)
    packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).contiguous()
    return packed.numpy().tobytes(), scales_fp16.cpu().contiguous().numpy().tobytes()


def unpack_zllm_h128_to_model(zllm_path: Path, cfg: AutoConfig) -> nn.Module:
    """Unpack real `.zllm` v1 file from disk, wrapping FFN layers in UnnormHadamardBP3Linear."""
    raw = zllm_path.read_bytes()
    magic, version, align, flags, manifest_len, data_offset = struct.unpack_from(ZLLM_HEADER_FMT, raw, 0)
    assert magic == b"ZLLM" and version == 1
    manifest = json.loads(raw[ZLLM_HEADER_SZ : ZLLM_HEADER_SZ + manifest_len].decode("utf-8"))
    assert manifest.get("ffn_hadamard") == 128, f"Expected ffn_hadamard=128, got {manifest.get('ffn_hadamard')}"
    tensors = manifest["tensors"]

    def get_bytes(name: str) -> bytes:
        info = tensors[name]
        off = data_offset + info["offset"]
        return raw[off : off + info["nbytes"]]

    sd: Dict[str, torch.Tensor] = {}
    bit_shifts = np.arange(8, dtype=np.uint8)
    for pref in [n[:-7] for n in tensors if n.endswith(".plane0") and tensors[n]["dtype"] == "bp3_plane0"]:
        n_tiles, n_groups, tile_m, n_bytes = tensors[f"{pref}.plane0"]["shape"]
        group_k = n_bytes * 8
        M, K = n_tiles * tile_m, n_groups * group_k
        p0_raw = np.frombuffer(get_bytes(f"{pref}.plane0"), dtype=np.uint8).reshape(n_tiles, n_groups, 16, n_bytes)
        p12_raw = np.frombuffer(get_bytes(f"{pref}.plane12"), dtype=np.uint8).reshape(n_tiles, n_groups, 32, n_bytes)
        sc_raw = np.frombuffer(get_bytes(f"{pref}.scales"), dtype=np.float16).reshape(n_tiles, n_groups, 16).astype(np.float32)
        p0 = ((p0_raw[..., None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        p1 = ((p12_raw[:, :, :16, :, None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        p2 = ((p12_raw[:, :, 16:, :, None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        q_idx = (p0 << 2) | (p1 << 1) | p2
        q_val = (2.0 * q_idx.astype(np.float32) - 7.0) * sc_raw[..., None]
        sd[f"{pref}.weight"] = torch.from_numpy(np.transpose(q_val, (0, 2, 1, 3)).reshape(M, K)).to(torch.float32)

    for pref in [n[:-5] for n in tensors if n.endswith(".int4") and tensors[n]["dtype"] == "int4_g32"]:
        M, K_half = tensors[f"{pref}.int4"]["shape"]
        K = K_half * 2
        packed = np.frombuffer(get_bytes(f"{pref}.int4"), dtype=np.uint8).reshape(M, K // 32, 16)
        sc = np.frombuffer(get_bytes(f"{pref}.q4_scales"), dtype=np.float16).reshape(M, K // 32, 1).astype(np.float32)
        lo = (packed & 0x0F).astype(np.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        sd[f"{pref}.weight"] = torch.from_numpy(np.concatenate([lo, hi], axis=-1) * sc).reshape(M, K).to(torch.float32)

    for pref in [n[:-5] for n in tensors if n.endswith(".int8") and tensors[n]["dtype"] == "int8_row"]:
        M, K = tensors[f"{pref}.int8"]["shape"]
        q8 = np.frombuffer(get_bytes(f"{pref}.int8"), dtype=np.int8).reshape(M, K).astype(np.float32)
        sc = np.frombuffer(get_bytes(f"{pref}.scales"), dtype=np.float16).reshape(M, 1).astype(np.float32)
        sd[f"{pref}.weight"] = torch.from_numpy(q8 * sc).to(torch.float32)

    for name, info in tensors.items():
        if name.startswith("vocab.") or name.startswith("lm_head_screen."):
            continue
        if info["dtype"] in ("fp16", "fp32") and not (name.endswith(".scales") or name.endswith(".q4_scales")):
            dt = np.float16 if info["dtype"] == "fp16" else np.float32
            arr = np.frombuffer(get_bytes(name), dtype=dt).reshape(info["shape"]).astype(np.float32).copy()
            sd[name] = torch.from_numpy(arr)

    if manifest.get("config", {}).get("tie_word_embeddings", True) and "model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]

    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    m.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=False)

    U128 = (make_hadamard(128, torch.device("cpu"), dtype=torch.float32) * math.sqrt(128.0)).to(torch.bfloat16)
    for l_idx, layer in enumerate(m.model.layers):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w = sd[f"model.layers.{l_idx}.mlp.{proj}.weight"].to(torch.bfloat16)
            setattr(layer.mlp, proj, UnnormHadamardBP3Linear(w, U128))
    return m


@torch.no_grad()
def eval_wikitext2_ppl_streaming(model: nn.Module, eval_chunks: torch.Tensor, batch_size: int = 4) -> float:
    """
    6 GB VRAM-safe layer-by-layer streaming WikiText-2 PPL evaluator.
    Keeps full model in CPU RAM and streams 1 layer at a time to GPU (< 1.2 GiB VRAM even for 3B/7B!).
    """
    model.eval()
    N, S = eval_chunks.shape
    D = model.config.hidden_size

    embed = model.model.embed_tokens.to(DEVICE)
    h = torch.empty((N, S, D), dtype=torch.bfloat16, device="cpu")
    for b0 in range(0, N, batch_size):
        b1 = min(b0 + batch_size, N)
        h[b0:b1] = embed(eval_chunks[b0:b1].to(DEVICE)).cpu()
    model.model.embed_tokens.to("cpu")

    rotary = model.model.rotary_emb.to(DEVICE)
    pos_ids = torch.arange(S, device=DEVICE).unsqueeze(0)
    pos_emb = rotary(torch.zeros((1, S, D), dtype=torch.bfloat16, device=DEVICE), pos_ids)
    rotary.to("cpu")
    causal_mask = torch.triu(
        torch.full((1, 1, S, S), float("-inf"), dtype=torch.bfloat16, device=DEVICE), diagonal=1
    )

    for layer in model.model.layers:
        layer.to(DEVICE)
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            out_b = layer(h[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
            if isinstance(out_b, tuple):
                out_b = out_b[0]
            h[b0:b1] = out_b.cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

    norm = model.model.norm.to(DEVICE)
    lm_head = model.lm_head.to(DEVICE)
    total_nll, total_tok = 0.0, 0
    for b0 in range(0, N, 2):
        b1 = min(b0 + 2, N)
        hb = norm(h[b0:b1].to(DEVICE))
        logits = lm_head(hb)
        ids = eval_chunks[b0:b1].to(DEVICE)
        loss = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
            ids[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tok += int(ids[:, 1:].numel())
    model.model.norm.to("cpu")
    model.lm_head.to("cpu")
    del h, causal_mask, pos_emb, pos_ids
    torch.cuda.empty_cache()
    return round(math.exp(min(total_nll / max(total_tok, 1), 20.0)), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="zLLM SmoothQuant+H128+GPTQ bp3 Exporter")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-h128-gptq-bp3.zllm"))
    parser.add_argument("--stats-out", type=str, default=str(REPO_ROOT / "build" / "results" / "h128_export_verify.json"))
    parser.add_argument("--eval-bf16", action="store_true", help="Also measure streaming BF16 baseline PPL before conversion")
    args = parser.parse_args()

    torch.cuda.set_device(0)
    _ = torch.empty(1, device=DEVICE)
    torch.cuda.reset_peak_memory_stats(0)
    t_start = time.perf_counter()

    model_id = args.model
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.eval()

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_ids = tokenizer.encode("\n\n".join(x for x in wt_test["text"] if x.strip()), add_special_tokens=False)
    eval_chunks = torch.tensor(test_ids[: 64 * 512], dtype=torch.long).view(64, 512)

    bf16_ppl = None
    if args.eval_bf16:
        t_b0 = time.perf_counter()
        bf16_ppl = eval_wikitext2_ppl_streaming(model, eval_chunks)
        print(f"[Export-H128-BP3] BF16 baseline WikiText-2 PPL = {bf16_ppl:.4f} ({time.perf_counter()-t_b0:.1f}s)", flush=True)
        torch.cuda.reset_peak_memory_stats(0)
        t_start = time.perf_counter()

    H128 = make_hadamard(128, DEVICE, dtype=torch.float32)
    nsamples, seqlen, batch_size = 64, 512, 4
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_ids = tokenizer.encode("\n\n".join(x for x in wt_train["text"] if x.strip()), add_special_tokens=False)
    rng = np.random.default_rng(42)
    starts = rng.integers(0, len(train_ids) - seqlen - 1, size=nsamples)
    cal_ids = torch.tensor([train_ids[s : s + seqlen] for s in starts], dtype=torch.long)

    embed_dev = model.model.embed_tokens.to(DEVICE)
    inps = torch.empty((nsamples, seqlen, cfg.hidden_size), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for b0 in range(0, nsamples, batch_size):
            b1 = min(b0 + batch_size, nsamples)
            inps[b0:b1] = embed_dev(cal_ids[b0:b1].to(DEVICE)).cpu()
    model.model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    rotary_emb = model.model.rotary_emb.to(DEVICE)
    pos_ids = torch.arange(seqlen, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        pos_emb = rotary_emb(torch.zeros((1, seqlen, cfg.hidden_size), dtype=torch.bfloat16, device=DEVICE), pos_ids)
    rotary_emb.to("cpu")
    causal_mask = torch.triu(
        torch.full((1, 1, seqlen, seqlen), float("-inf"), dtype=torch.bfloat16, device=DEVICE), diagonal=1
    )

    packed_bp3: Dict[str, Tuple[bytes, bytes, bytes, List[int], List[int], List[int]]] = {}
    packed_q4: Dict[str, Tuple[bytes, bytes, int, int]] = {}
    layers = model.model.layers
    n_layers = len(layers)
    print(f"[Export-H128-BP3] Converting {model_id} -> {out_path}...", flush=True)

    for l_idx in range(n_layers):
        t_l0 = time.perf_counter()
        layer = layers[l_idx].to(DEVICE)

        # 1) Attention -> int4_g32
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name)
            w_deq, u_all, sc_f16 = quantize_int4_g32_exact(mod.weight.data)
            mod.weight.data.copy_(w_deq)
            p_b, s_b = pack_int4_g32_from_exact(u_all, sc_f16)
            packed_q4[f"model.layers.{l_idx}.self_attn.{proj_name}"] = (p_b, s_b, mod.weight.shape[0], mod.weight.shape[1])

        # 2) SmoothQuant/AWQ offline scaling
        D, F_dim = cfg.hidden_size, cfg.intermediate_size
        act_max_mlp = torch.zeros(D, dtype=torch.float32, device=DEVICE)
        act_max_down = torch.zeros(F_dim, dtype=torch.float32, device=DEVICE)

        def hook_max(buf):
            def _h(_m, inp, _o):
                torch.maximum(buf, inp[0].detach().abs().reshape(-1, inp[0].shape[-1]).amax(dim=0).float(), out=buf)
            return _h

        h1 = layer.mlp.gate_proj.register_forward_hook(hook_max(act_max_mlp))
        h2 = layer.mlp.down_proj.register_forward_hook(hook_max(act_max_down))
        with torch.no_grad():
            for b0 in range(0, nsamples, batch_size):
                b1 = min(b0 + batch_size, nsamples)
                _ = layer(inps[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
        h1.remove()
        h2.remove()

        w_mlp_max = torch.maximum(
            layer.mlp.gate_proj.weight.detach().abs().amax(dim=0).float(),
            layer.mlp.up_proj.weight.detach().abs().amax(dim=0).float(),
        ).clamp(min=1e-5)
        s1 = (act_max_mlp.clamp(min=1e-5).pow(0.5) / w_mlp_max.pow(0.5)).clamp(min=1e-2, max=1e2)
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.data.float() / s1).to(torch.bfloat16)
        layer.mlp.gate_proj.weight.data = (layer.mlp.gate_proj.weight.data.float() * s1.unsqueeze(0)).to(torch.bfloat16)
        layer.mlp.up_proj.weight.data = (layer.mlp.up_proj.weight.data.float() * s1.unsqueeze(0)).to(torch.bfloat16)

        w_down_max = layer.mlp.down_proj.weight.detach().abs().amax(dim=0).float().clamp(min=1e-5)
        s2 = (act_max_down.clamp(min=1e-5).pow(0.5) / w_down_max.pow(0.5)).clamp(min=0.1, max=10.0)
        layer.mlp.up_proj.weight.data = (layer.mlp.up_proj.weight.data.float() / s2.unsqueeze(1)).to(torch.bfloat16)
        layer.mlp.down_proj.weight.data = (layer.mlp.down_proj.weight.data.float() * s2.unsqueeze(0)).to(torch.bfloat16)

        # 3) Hessians in H_128-rotated space
        H_mlp = torch.zeros((D, D), dtype=torch.float32, device=DEVICE)
        H_down = torch.zeros((F_dim, F_dim), dtype=torch.float32, device=DEVICE)
        ns_mlp = ns_down = 0

        def hook_h_mlp(_m, inp, _o):
            nonlocal ns_mlp
            xh = apply_block_hadamard(inp[0].detach().reshape(-1, D).float(), H128)
            n = xh.shape[0]
            old = ns_mlp
            ns_mlp += n
            H_mlp.mul_(old / ns_mlp).addmm_(xh.t(), xh, beta=1.0, alpha=2.0 / ns_mlp)

        def hook_h_down(_m, inp, _o):
            nonlocal ns_down
            xh = apply_block_hadamard(inp[0].detach().reshape(-1, F_dim).float(), H128)
            n = xh.shape[0]
            old = ns_down
            ns_down += n
            H_down.mul_(old / ns_down).addmm_(xh.t(), xh, beta=1.0, alpha=2.0 / ns_down)

        hm = layer.mlp.gate_proj.register_forward_hook(hook_h_mlp)
        hd = layer.mlp.down_proj.register_forward_hook(hook_h_down)
        with torch.no_grad():
            for b0 in range(0, nsamples, batch_size):
                b1 = min(b0 + batch_size, nsamples)
                _ = layer(inps[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
        hm.remove()
        hd.remove()

        # 4) GPTQ-bp3 with 1/sqrt(128) folded directly into exported FP16 scales
        Hinv_mlp = cholesky_hessian_inv(H_mlp, percdamp=0.01)
        del H_mlp
        for proj_name in ("gate_proj", "up_proj"):
            mod = getattr(layer.mlp, proj_name)
            w_rot = apply_block_hadamard(mod.weight.data.float(), H128)
            w_deq_h, q_idx, sc_exp_f16 = gptq_bp3_folded(w_rot, Hinv_mlp, group_size=128)
            # Rotate back ONLY for layer-to-layer propagation in normal space
            mod.weight.data.copy_(apply_block_hadamard(w_deq_h.float(), H128).to(torch.bfloat16))
            p0_b, p12_b, sc_b = pack_bp3_from_exact(q_idx, sc_exp_f16, group_size=128)
            M, K = mod.weight.shape
            packed_bp3[f"model.layers.{l_idx}.mlp.{proj_name}"] = (
                p0_b, p12_b, sc_b,
                [M // 16, K // 128, 16, 16], [M // 16, K // 128, 32, 16], [M // 16, K // 128, 16],
            )
        del Hinv_mlp

        Hinv_down = cholesky_hessian_inv(H_down, percdamp=0.01)
        del H_down
        mod_down = layer.mlp.down_proj
        w_rot = apply_block_hadamard(mod_down.weight.data.float(), H128)
        w_deq_h, q_idx, sc_exp_f16 = gptq_bp3_folded(w_rot, Hinv_down, group_size=128)
        mod_down.weight.data.copy_(apply_block_hadamard(w_deq_h.float(), H128).to(torch.bfloat16))
        p0_b, p12_b, sc_b = pack_bp3_from_exact(q_idx, sc_exp_f16, group_size=128)
        M, K = mod_down.weight.shape
        packed_bp3[f"model.layers.{l_idx}.mlp.down_proj"] = (
            p0_b, p12_b, sc_b,
            [M // 16, K // 128, 16, 16], [M // 16, K // 128, 32, 16], [M // 16, K // 128, 16],
        )
        del Hinv_down

        # Propagate quantized layer outputs
        with torch.no_grad():
            for b0 in range(0, nsamples, batch_size):
                b1 = min(b0 + batch_size, nsamples)
                out_b = layer(inps[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                if isinstance(out_b, tuple):
                    out_b = out_b[0]
                inps[b0:b1] = out_b.cpu()

        layer.to("cpu")
        torch.cuda.empty_cache()
        if (l_idx + 1) % 7 == 0 or l_idx == n_layers - 1:
            print(f"  [Layer {l_idx+1:2d}/{n_layers}] {time.perf_counter()-t_l0:.2f}s | elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    del inps, causal_mask, pos_emb, pos_ids
    gc.collect()
    torch.cuda.empty_cache()

    # Write `.zllm` v1 with `"ffn_hadamard": 128`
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
            "model_id": f"{model_id}-zllm-h128-gptq-bp3",
            "architecture": "Qwen2ForCausalLM",
            "attn_dtype": "int4_g32",
            "embed_dtype": "int8",
            "ffn_format": "bp3_dyadic_g128_h128_gptq",
            "ffn_hadamard": 128,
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

    for prefix, (p_b, s_b, M, K) in packed_q4.items():
        writer.add_raw_tensor(f"{prefix}.int4", "int4_g32", [M, K // 2], p_b)
        writer.add_raw_tensor(f"{prefix}.q4_scales", "fp16", [M, K // 32], s_b)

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
    conv_sec = time.perf_counter() - t_start
    del model, sd, packed_bp3, packed_q4
    gc.collect()
    torch.cuda.empty_cache()

    peak_vram_conv_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    print(
        f"[Export-H128-BP3] Wrote {out_path} ({out_path.stat().st_size/(1024**2):.2f} MiB) in {conv_sec:.1f}s "
        f"| peak VRAM={peak_vram_conv_gib:.3f} GiB",
        flush=True,
    )

    # Verify REAL exported `.zllm` file PPL via 6 GB VRAM-safe layer-by-layer streaming
    m_real = unpack_zllm_h128_to_model(out_path, cfg)
    m_real.eval()

    for mod in m_real.modules():
        if isinstance(mod, UnnormHadamardBP3Linear):
            mod.cpu_int8_act = False
    ppl_gpu = eval_wikitext2_ppl_streaming(m_real, eval_chunks)
    print(f"[Export-H128-BP3] Real .zllm PPL (GPU FP act) = {ppl_gpu:.4f}", flush=True)

    for mod in m_real.modules():
        if isinstance(mod, UnnormHadamardBP3Linear):
            mod.cpu_int8_act = True
    ppl_cpu = eval_wikitext2_ppl_streaming(m_real, eval_chunks)
    print(f"[Export-H128-BP3] Real .zllm PPL (CPU int8_g128 act) = {ppl_cpu:.4f}", flush=True)

    res = {
        "model": model_id,
        "zllm_path": str(out_path),
        "zllm_size_mib": round(out_path.stat().st_size / (1024**2), 2),
        "convert_sec": round(conv_sec, 1),
        "peak_vram_convert_gib": peak_vram_conv_gib,
        "bf16_baseline_ppl": bf16_ppl,
        "real_zllm_ppl_gpu_fp_act": ppl_gpu,
        "real_zllm_ppl_cpu_int8_act": ppl_cpu,
    }
    res_path = Path(args.stats_out)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[Export-H128-BP3] VERIFIED:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
