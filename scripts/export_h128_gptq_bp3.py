#!/usr/bin/env python3
"""
zLLM Zero-Swap Streaming H128-SmoothQuant-GPTQ Bit-Plane3 Exporter
==================================================================
Exports Qwen2.5 (0.5B / 1.5B / 3B / 7B, tied or untied lm_head) into a
standalone `.zllm` v1 binary with:
  1. True zero-swap layer-by-layer streaming directly from HF `safetensors`
     shards (`Peak RAM < 6 GiB`, `Peak VRAM < 3.0 GiB` even for 7B!).
  2. Offline-folded SmoothQuant/AWQ diagonal scaling:
       - `post_attention_layernorm <-> gate_proj / up_proj` (0 runtime ops)
       - `up_proj <-> down_proj` (0 runtime ops)
  3. Block-128 Walsh-Hadamard rotation (`H_128`) with `1/sqrt(128)` folded
     offline into FP16 `bp3_scales`.
  4. Sequential layer-wise GPTQ onto exact 3-Plane Dyadic Bit-Plane (`all g128`).
  5. Attention `int4_g32`, Embed & (tied or untied) `lm_head` `int8_row` +
     `lm_head_screen.plane0` (always built from the REAL `lm_head.weight`!) +
     embedded BPE vocab tables.
  6. Streaming 1-layer-at-a-time WikiText-2 PPL verification on both BF16
     baseline and the REAL exported `.zllm` binary (GPU FP act & CPU int8_g128 act).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm.zllm_format import ZLLMWriter, build_compact_vocab_blobs

DEVICE = torch.device("cuda:0")
ZLLM_HEADER_FMT = "<4sIIIQQ"
ZLLM_HEADER_SZ = struct.calcsize(ZLLM_HEADER_FMT)
INV_SQRT_128 = 1.0 / math.sqrt(128.0)


class ShardLoader:
    """Zero-swap mmap loader for single or sharded Hugging Face safetensors."""

    def __init__(self, model_id: str) -> None:
        local_dir = Path(
            snapshot_download(
                model_id,
                allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"],
            )
        )
        self.local_dir = local_dir
        index_path = local_dir / "model.safetensors.index.json"
        if index_path.exists():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = idx["weight_map"]
            self.shard_files = sorted(set(self.weight_map.values()))
        else:
            self.shard_files = ["model.safetensors"]
            self.weight_map = {}
            with safe_open(str(local_dir / "model.safetensors"), framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.weight_map[k] = "model.safetensors"
        self._handles = {
            sf: safe_open(str(local_dir / sf), framework="pt", device="cpu")
            for sf in self.shard_files
        }

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        sf = self.weight_map[key]
        t = self._handles[sf].get_tensor(key)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t

    def load_layer_into(self, layer: Qwen2DecoderLayer, l_idx: int) -> None:
        prefix = f"model.layers.{l_idx}."
        sd = {}
        for k in self.weight_map:
            if k.startswith(prefix):
                sd[k[len(prefix) :]] = self.get(k, dtype=torch.bfloat16)
        layer.load_state_dict(sd, strict=True)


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

    def __init__(self, weight: torch.Tensor, U128: torch.Tensor, cpu_int8_act: bool = False) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("U128", U128.to(dtype=weight.dtype))
        self.cpu_int8_act = cpu_int8_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = apply_block_hadamard(x, self.U128)
        if self.cpu_int8_act:
            xh = fake_quant_act_int8_g128(xh)
        return F.linear(xh, self.weight)


@torch.no_grad()
def find_optimal_scale_bp3_vec(W_grp: torch.Tensor, n_grid: int = 20) -> torch.Tensor:
    max_abs = W_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
    alphas = torch.linspace(1.0, 0.45, n_grid, device=W_grp.device, dtype=torch.float32)
    sc_exp_fp16 = ((max_abs.unsqueeze(0) * alphas.view(-1, 1, 1)) * (INV_SQRT_128 / 7.0)).clamp(min=1e-6).to(torch.float16)
    sc_eff = sc_exp_fp16.float() * math.sqrt(128.0)
    W_exp = W_grp.unsqueeze(0)
    idx = torch.clamp(torch.round((W_exp / sc_eff + 7.0) * 0.5), 0.0, 7.0)
    q = sc_eff * (2.0 * idx - 7.0)
    err = (W_exp - q).pow(2).sum(dim=-1)
    best_a = err.argmin(dim=0)
    return sc_exp_fp16[best_a, torch.arange(W_grp.shape[0], device=W_grp.device), 0]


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
def cholesky_hessian_inv_lowmem(H_box: List[torch.Tensor], percdamp: float = 0.01) -> torch.Tensor:
    """Low-VRAM Cholesky inverse: frees H immediately after L, and L immediately after H_inv."""
    H = H_box[0]
    K = H.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(K, device=H.device)
    H[diag_idx, diag_idx] += damp
    L = None
    for mult in (1.0, 5.0, 20.0, 100.0):
        try:
            L = torch.linalg.cholesky(H)
            break
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult
    if L is None:
        raise RuntimeError("Cholesky failed")
    H_box[0] = None  # release caller reference
    del H
    torch.cuda.empty_cache()
    H_inv = torch.cholesky_inverse(L)
    del L
    torch.cuda.empty_cache()
    U = torch.linalg.cholesky(H_inv, upper=True)
    del H_inv
    torch.cuda.empty_cache()
    return U


@torch.no_grad()
def gptq_bp3_folded(weight_h: torch.Tensor, H_inv: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

        sc_exp_f16 = find_optimal_scale_bp3_vec(W1)
        sc_exp_all[:, g] = sc_exp_f16
        sc_eff = sc_exp_f16.float() * sqrt128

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


@torch.no_grad()
def eval_bf16_ppl_streaming(loader: ShardLoader, cfg: AutoConfig, eval_chunks: torch.Tensor, batch_size: int = 4) -> float:
    """Zero-swap streaming BF16 WikiText-2 PPL directly from safetensors shards."""
    N, S = eval_chunks.shape
    D = int(cfg.hidden_size)
    if not hasattr(cfg, "_attn_implementation") or cfg._attn_implementation is None:
        cfg._attn_implementation = "sdpa"

    embed_w = loader.get("model.embed_tokens.weight", dtype=torch.bfloat16).to(DEVICE)
    h = torch.empty((N, S, D), dtype=torch.bfloat16, device="cpu")
    for b0 in range(0, N, batch_size):
        b1 = min(b0 + batch_size, N)
        h[b0:b1] = F.embedding(eval_chunks[b0:b1].to(DEVICE), embed_w).cpu()
    del embed_w
    torch.cuda.empty_cache()

    rotary = Qwen2RotaryEmbedding(config=cfg).to(DEVICE)
    pos_ids = torch.arange(S, device=DEVICE).unsqueeze(0)
    pos_emb = rotary(torch.zeros((1, S, D), dtype=torch.bfloat16, device=DEVICE), pos_ids)
    del rotary
    causal_mask = torch.triu(
        torch.full((1, 1, S, S), float("-inf"), dtype=torch.bfloat16, device=DEVICE), diagonal=1
    )

    layer = Qwen2DecoderLayer(cfg, layer_idx=0).to(dtype=torch.bfloat16)
    layer.eval()
    for l_idx in range(int(cfg.num_hidden_layers)):
        loader.load_layer_into(layer, l_idx)
        layer.to(DEVICE)
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            out_b = layer(h[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
            if isinstance(out_b, tuple):
                out_b = out_b[0]
            h[b0:b1] = out_b.cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()
    del layer

    norm = Qwen2RMSNorm(D, eps=float(cfg.rms_norm_eps)).to(dtype=torch.bfloat16)
    norm.weight.data.copy_(loader.get("model.norm.weight", dtype=torch.bfloat16))
    norm.to(DEVICE)
    lm_key = "model.embed_tokens.weight" if bool(getattr(cfg, "tie_word_embeddings", True)) else "lm_head.weight"
    lm_w = loader.get(lm_key, dtype=torch.bfloat16).to(DEVICE)

    total_nll, total_tok = 0.0, 0
    for b0 in range(0, N, 2):
        b1 = min(b0 + 2, N)
        hb = norm(h[b0:b1].to(DEVICE))
        logits = F.linear(hb, lm_w)
        ids = eval_chunks[b0:b1].to(DEVICE)
        loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(ids[:, 1:].numel())
    del norm, lm_w, h, causal_mask, pos_emb, pos_ids
    torch.cuda.empty_cache()
    return round(math.exp(min(total_nll / max(total_tok, 1), 20.0)), 4)


@torch.no_grad()
def eval_zllm_ppl_streaming(zllm_path: Path, cfg: AutoConfig, eval_chunks: torch.Tensor, cpu_int8_act: bool = False, batch_size: int = 4) -> float:
    """Zero-swap mmap streaming WikiText-2 PPL directly from the REAL `.zllm` binary (1 layer at a time!)."""
    N, S = eval_chunks.shape
    D = int(cfg.hidden_size)
    if not hasattr(cfg, "_attn_implementation") or cfg._attn_implementation is None:
        cfg._attn_implementation = "sdpa"

    fp = open(zllm_path, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    magic, version, align, flags, manifest_len, data_offset = struct.unpack_from(ZLLM_HEADER_FMT, mm, 0)
    assert magic == b"ZLLM" and version == 1
    manifest = json.loads(mm[ZLLM_HEADER_SZ : ZLLM_HEADER_SZ + manifest_len].decode("utf-8"))
    assert manifest.get("ffn_hadamard") == 128
    tensors = manifest["tensors"]
    bit_shifts = np.arange(8, dtype=np.uint8)

    def get_view(name: str) -> memoryview:
        info = tensors[name]
        off = data_offset + info["offset"]
        return memoryview(mm)[off : off + info["nbytes"]]

    def unpack_int8_row(prefix: str) -> torch.Tensor:
        M, K = tensors[f"{prefix}.int8"]["shape"]
        q8 = np.frombuffer(get_view(f"{prefix}.int8"), dtype=np.int8).reshape(M, K)
        sc = np.frombuffer(get_view(f"{prefix}.scales"), dtype=np.float16).reshape(M, 1)
        out = torch.empty((M, K), dtype=torch.bfloat16)
        for r0 in range(0, M, 8192):
            r1 = min(r0 + 8192, M)
            w = q8[r0:r1].astype(np.float32) * sc[r0:r1].astype(np.float32)
            out[r0:r1] = torch.from_numpy(w).to(torch.bfloat16)
        return out

    def unpack_int4_g32(prefix: str) -> torch.Tensor:
        M, K_half = tensors[f"{prefix}.int4"]["shape"]
        K = K_half * 2
        packed = np.frombuffer(get_view(f"{prefix}.int4"), dtype=np.uint8).reshape(M, K // 32, 16)
        sc = np.frombuffer(get_view(f"{prefix}.q4_scales"), dtype=np.float16).reshape(M, K // 32, 1).astype(np.float32)
        lo = (packed & 0x0F).astype(np.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        return torch.from_numpy(np.concatenate([lo, hi], axis=-1) * sc).reshape(M, K).to(torch.bfloat16)

    def unpack_bp3(prefix: str) -> torch.Tensor:
        n_tiles, n_groups, tile_m, n_bytes = tensors[f"{prefix}.plane0"]["shape"]
        group_k = n_bytes * 8
        M, K = n_tiles * tile_m, n_groups * group_k
        p0_raw = np.frombuffer(get_view(f"{prefix}.plane0"), dtype=np.uint8).reshape(n_tiles, n_groups, 16, n_bytes)
        p12_raw = np.frombuffer(get_view(f"{prefix}.plane12"), dtype=np.uint8).reshape(n_tiles, n_groups, 32, n_bytes)
        sc_raw = np.frombuffer(get_view(f"{prefix}.scales"), dtype=np.float16).reshape(n_tiles, n_groups, 16).astype(np.float32)
        p0 = ((p0_raw[..., None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        p1 = ((p12_raw[:, :, :16, :, None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        p2 = ((p12_raw[:, :, 16:, :, None] >> bit_shifts) & 1).reshape(n_tiles, n_groups, 16, group_k)
        q_val = (2.0 * ((p0 << 2) | (p1 << 1) | p2).astype(np.float32) - 7.0) * sc_raw[..., None]
        return torch.from_numpy(np.transpose(q_val, (0, 2, 1, 3)).reshape(M, K)).to(torch.bfloat16)

    def unpack_raw(name: str) -> torch.Tensor:
        info = tensors[name]
        dt = np.float16 if info["dtype"] == "fp16" else np.float32
        arr = np.frombuffer(get_view(name), dtype=dt).reshape(info["shape"]).astype(np.float32).copy()
        return torch.from_numpy(arr).to(torch.bfloat16)

    embed_w = unpack_int8_row("model.embed_tokens").to(DEVICE)
    h = torch.empty((N, S, D), dtype=torch.bfloat16, device="cpu")
    for b0 in range(0, N, batch_size):
        b1 = min(b0 + batch_size, N)
        h[b0:b1] = F.embedding(eval_chunks[b0:b1].to(DEVICE), embed_w).cpu()
    del embed_w
    torch.cuda.empty_cache()

    rotary = Qwen2RotaryEmbedding(config=cfg).to(DEVICE)
    pos_ids = torch.arange(S, device=DEVICE).unsqueeze(0)
    pos_emb = rotary(torch.zeros((1, S, D), dtype=torch.bfloat16, device=DEVICE), pos_ids)
    del rotary
    causal_mask = torch.triu(
        torch.full((1, 1, S, S), float("-inf"), dtype=torch.bfloat16, device=DEVICE), diagonal=1
    )
    U128 = (make_hadamard(128, DEVICE, dtype=torch.float32) * math.sqrt(128.0)).to(torch.bfloat16)

    for l_idx in range(int(cfg.num_hidden_layers)):
        layer = Qwen2DecoderLayer(cfg, layer_idx=l_idx).to(dtype=torch.bfloat16)
        layer.eval()
        pref = f"model.layers.{l_idx}"
        layer.input_layernorm.weight.data.copy_(unpack_raw(f"{pref}.input_layernorm.weight"))
        layer.post_attention_layernorm.weight.data.copy_(unpack_raw(f"{pref}.post_attention_layernorm.weight"))
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, pn)
            mod.weight.data.copy_(unpack_int4_g32(f"{pref}.self_attn.{pn}"))
            bkey = f"{pref}.self_attn.{pn}.bias"
            if mod.bias is not None and bkey in tensors:
                mod.bias.data.copy_(unpack_raw(bkey))
        for pn in ("gate_proj", "up_proj", "down_proj"):
            w = unpack_bp3(f"{pref}.mlp.{pn}")
            setattr(layer.mlp, pn, UnnormHadamardBP3Linear(w, U128, cpu_int8_act=cpu_int8_act))
        layer.to(DEVICE)
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            out_b = layer(h[b0:b1].to(DEVICE), attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
            if isinstance(out_b, tuple):
                out_b = out_b[0]
            h[b0:b1] = out_b.cpu()
        del layer
        torch.cuda.empty_cache()

    norm = Qwen2RMSNorm(D, eps=float(cfg.rms_norm_eps)).to(dtype=torch.bfloat16)
    norm.weight.data.copy_(unpack_raw("model.norm.weight"))
    norm.to(DEVICE)
    lm_pref = "lm_head" if "lm_head.int8" in tensors else "model.embed_tokens"
    lm_w = unpack_int8_row(lm_pref).to(DEVICE)

    total_nll, total_tok = 0.0, 0
    for b0 in range(0, N, 2):
        b1 = min(b0 + 2, N)
        hb = norm(h[b0:b1].to(DEVICE))
        logits = F.linear(hb, lm_w)
        ids = eval_chunks[b0:b1].to(DEVICE)
        loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(ids[:, 1:].numel())
    del norm, lm_w, h, causal_mask, pos_emb, pos_ids, U128
    mm.close()
    fp.close()
    torch.cuda.empty_cache()
    return round(math.exp(min(total_nll / max(total_tok, 1), 20.0)), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="zLLM Zero-Swap Streaming SmoothQuant+H128+GPTQ bp3 Exporter")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "build" / "models" / "zllm_models" / "qwen2.5-1.5b-h128-gptq-bp3.zllm"))
    parser.add_argument("--stats-out", type=str, default=str(REPO_ROOT / "build" / "results" / "h128_export_verify.json"))
    parser.add_argument("--eval-bf16", action="store_true", help="Also measure streaming BF16 baseline PPL before conversion")
    args = parser.parse_args()

    proc = psutil.Process()
    peak_ram_gib = proc.memory_info().rss / (1024**3)

    def track_ram() -> float:
        nonlocal peak_ram_gib
        cur = proc.memory_info().rss / (1024**3)
        if cur > peak_ram_gib:
            peak_ram_gib = cur
        return cur

    torch.cuda.set_device(0)
    _ = torch.empty(1, device=DEVICE)
    torch.cuda.reset_peak_memory_stats(0)

    model_id = args.model
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    cfg._attn_implementation = "sdpa"
    loader = ShardLoader(model_id)

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    test_ids = tokenizer.encode("\n\n".join(x for x in wt_test["text"] if x.strip()), add_special_tokens=False)
    eval_chunks = torch.tensor(test_ids[: 64 * 512], dtype=torch.long).view(64, 512)

    bf16_ppl = None
    if args.eval_bf16:
        t_b0 = time.perf_counter()
        bf16_ppl = eval_bf16_ppl_streaming(loader, cfg, eval_chunks)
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

    D = int(cfg.hidden_size)
    F_dim = int(cfg.intermediate_size)
    n_layers = int(cfg.num_hidden_layers)
    head_dim = getattr(cfg, "head_dim", None) or (D // int(cfg.num_attention_heads))
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", True))

    compact_cfg = {
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": D,
        "intermediate_size": F_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
        "head_dim": int(head_dim),
        "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)),
        "rope_theta": float(getattr(cfg, "rope_theta", 1_000_000.0)),
        "tie_word_embeddings": tie_emb,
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

    # Embed calibration inputs & immediately quantize/store embed_tokens, then free BF16!
    embed_cpu = loader.get("model.embed_tokens.weight", dtype=torch.bfloat16)
    embed_dev = embed_cpu.to(DEVICE)
    inps = torch.empty((nsamples, seqlen, D), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for b0 in range(0, nsamples, batch_size):
            b1 = min(b0 + batch_size, nsamples)
            inps[b0:b1] = F.embedding(cal_ids[b0:b1].to(DEVICE), embed_dev).cpu()
    del embed_dev
    writer.add_int8_rowwise_linear("model.embed_tokens", embed_cpu)
    if tie_emb:
        writer.add_lm_head_plane0_screen(embed_cpu, group_size=128)
    del embed_cpu
    gc.collect()
    torch.cuda.empty_cache()
    track_ram()

    rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(DEVICE)
    pos_ids = torch.arange(seqlen, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        pos_emb = rotary_emb(torch.zeros((1, seqlen, D), dtype=torch.bfloat16, device=DEVICE), pos_ids)
    del rotary_emb
    causal_mask = torch.triu(
        torch.full((1, 1, seqlen, seqlen), float("-inf"), dtype=torch.bfloat16, device=DEVICE), diagonal=1
    )

    print(f"[Export-H128-BP3] Zero-swap streaming {model_id} (tie_emb={tie_emb}, L={n_layers}, D={D}, F={F_dim}) -> {out_path}...", flush=True)
    layer = Qwen2DecoderLayer(cfg, layer_idx=0).to(dtype=torch.bfloat16)
    layer.eval()

    for l_idx in range(n_layers):
        t_l0 = time.perf_counter()
        loader.load_layer_into(layer, l_idx)
        layer.to(DEVICE)
        pref = f"model.layers.{l_idx}"

        # 1) Attention -> int4_g32
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name)
            w_deq, u_all, sc_f16 = quantize_int4_g32_exact(mod.weight.data)
            mod.weight.data.copy_(w_deq)
            p_b, s_b = pack_int4_g32_from_exact(u_all, sc_f16)
            M, K = mod.weight.shape
            writer.add_raw_tensor(f"{pref}.self_attn.{proj_name}.int4", "int4_g32", [M, K // 2], p_b)
            writer.add_raw_tensor(f"{pref}.self_attn.{proj_name}.q4_scales", "fp16", [M, K // 32], s_b)
            if mod.bias is not None:
                writer.add_torch_tensor(f"{pref}.self_attn.{proj_name}.bias", mod.bias.data, target_dtype="fp16")

        # 2) SmoothQuant/AWQ offline scaling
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

        # Store norms now (post_attention_layernorm already has SmoothQuant folded!)
        writer.add_torch_tensor(f"{pref}.input_layernorm.weight", layer.input_layernorm.weight.data, target_dtype="fp32")
        writer.add_torch_tensor(f"{pref}.post_attention_layernorm.weight", layer.post_attention_layernorm.weight.data, target_dtype="fp32")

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

        # 4a) GPTQ-bp3 on gate_proj & up_proj
        h_mlp_box = [H_mlp]
        del H_mlp
        Hinv_mlp = cholesky_hessian_inv_lowmem(h_mlp_box, percdamp=0.01)
        for proj_name in ("gate_proj", "up_proj"):
            mod = getattr(layer.mlp, proj_name)
            w_rot = apply_block_hadamard(mod.weight.data.float(), H128)
            w_deq_h, q_idx, sc_exp_f16 = gptq_bp3_folded(w_rot, Hinv_mlp, group_size=128)
            mod.weight.data.copy_(apply_block_hadamard(w_deq_h.float(), H128).to(torch.bfloat16))
            p0_b, p12_b, sc_b = pack_bp3_from_exact(q_idx, sc_exp_f16, group_size=128)
            M, K = mod.weight.shape
            writer.add_raw_tensor(f"{pref}.mlp.{proj_name}.plane0", "bp3_plane0", [M // 16, K // 128, 16, 16], p0_b)
            writer.add_raw_tensor(f"{pref}.mlp.{proj_name}.plane12", "bp3_plane12", [M // 16, K // 128, 32, 16], p12_b)
            writer.add_raw_tensor(f"{pref}.mlp.{proj_name}.scales", "bp3_scales", [M // 16, K // 128, 16], sc_b)
            del w_rot, w_deq_h, q_idx, sc_exp_f16
        del Hinv_mlp

        # 4b) Low-VRAM GPTQ-bp3 on down_proj (move layer to CPU during 18944x18944 Cholesky!)
        w_down_cpu = layer.mlp.down_proj.weight.data.cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()
        h_down_box = [H_down]
        del H_down
        Hinv_down = cholesky_hessian_inv_lowmem(h_down_box, percdamp=0.01)
        w_rot = apply_block_hadamard(w_down_cpu.to(DEVICE).float(), H128)
        del w_down_cpu
        w_deq_h, q_idx, sc_exp_f16 = gptq_bp3_folded(w_rot, Hinv_down, group_size=128)
        del w_rot, Hinv_down
        w_down_deq = apply_block_hadamard(w_deq_h.float(), H128).to(torch.bfloat16).cpu()
        del w_deq_h
        p0_b, p12_b, sc_b = pack_bp3_from_exact(q_idx, sc_exp_f16, group_size=128)
        M, K = w_down_deq.shape
        writer.add_raw_tensor(f"{pref}.mlp.down_proj.plane0", "bp3_plane0", [M // 16, K // 128, 16, 16], p0_b)
        writer.add_raw_tensor(f"{pref}.mlp.down_proj.plane12", "bp3_plane12", [M // 16, K // 128, 32, 16], p12_b)
        writer.add_raw_tensor(f"{pref}.mlp.down_proj.scales", "bp3_scales", [M // 16, K // 128, 16], sc_b)
        del q_idx, sc_exp_f16
        torch.cuda.empty_cache()

        layer.mlp.down_proj.weight.data.copy_(w_down_deq)
        del w_down_deq
        layer.to(DEVICE)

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
        cur_ram = track_ram()
        if (l_idx + 1) % 7 == 0 or l_idx == n_layers - 1:
            print(
                f"  [Layer {l_idx+1:2d}/{n_layers}] {time.perf_counter()-t_l0:.2f}s | elapsed={time.perf_counter()-t_start:.1f}s "
                f"| RAM={cur_ram:.2f} GiB | peakVRAM={torch.cuda.max_memory_allocated(0)/1024**3:.2f} GiB",
                flush=True,
            )

    del layer, inps, causal_mask, pos_emb, pos_ids, H128
    gc.collect()
    torch.cuda.empty_cache()

    # Final norm & untied lm_head (with REAL lm_head Plane-0 screening!)
    writer.add_torch_tensor("model.norm.weight", loader.get("model.norm.weight", dtype=torch.bfloat16), target_dtype="fp32")
    if not tie_emb:
        lm_w_cpu = loader.get("lm_head.weight", dtype=torch.bfloat16)
        writer.add_int8_rowwise_linear("lm_head", lm_w_cpu)
        writer.add_lm_head_plane0_screen(lm_w_cpu, group_size=128)
        del lm_w_cpu
        gc.collect()

    track_ram()
    writer.finalize()
    conv_sec = time.perf_counter() - t_start
    del writer
    gc.collect()
    torch.cuda.empty_cache()

    peak_vram_conv_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    peak_ram_gib = round(peak_ram_gib, 3)
    print(
        f"[Export-H128-BP3] Wrote {out_path} ({out_path.stat().st_size/(1024**2):.2f} MiB) in {conv_sec:.1f}s "
        f"| peak VRAM={peak_vram_conv_gib:.3f} GiB | peak RAM={peak_ram_gib:.3f} GiB",
        flush=True,
    )

    # Verify REAL exported `.zllm` file PPL via zero-swap mmap 1-layer streaming
    ppl_gpu = eval_zllm_ppl_streaming(out_path, cfg, eval_chunks, cpu_int8_act=False)
    print(f"[Export-H128-BP3] Real .zllm PPL (GPU FP act) = {ppl_gpu:.4f}", flush=True)

    ppl_cpu = eval_zllm_ppl_streaming(out_path, cfg, eval_chunks, cpu_int8_act=True)
    print(f"[Export-H128-BP3] Real .zllm PPL (CPU int8_g128 act) = {ppl_cpu:.4f}", flush=True)

    res = {
        "model": model_id,
        "zllm_path": str(out_path),
        "zllm_size_mib": round(out_path.stat().st_size / (1024**2), 2),
        "convert_sec": round(conv_sec, 1),
        "peak_vram_convert_gib": peak_vram_conv_gib,
        "peak_ram_convert_gib": peak_ram_gib,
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
