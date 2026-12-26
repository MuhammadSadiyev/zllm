"""
Zero-Training lm_head Plane-0 Screening + INT8 W8A16 / BF16 Refinement (Exp 4B-v2).

Provides:
  - Orthonormal Fast Walsh-Hadamard Transform (`fwht_inplace`)
  - 16-row cosine-clustered vocabulary tiling (`cosine_cluster_tiles_16`)
  - ctypes bindings to `libzllm_lm_head.so` and C wall-clock benchmark runner
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "build"
LM_HEAD_LIB_PATH = BUILD_DIR / "libzllm_lm_head.so"
LM_HEAD_CLI_PATH = BUILD_DIR / ("bench_lm_head_cli.exe" if os.name == "nt" else "bench_lm_head_cli")


def fwht_inplace(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Fast Walsh-Hadamard Transform along the last dimension (power of 2)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires a power-of-2 last dimension, got {n}")
    h = 1
    out = x.clone()
    while h < n:
        out = out.view(*x.shape[:-1], n // (2 * h), 2, h)
        a = out[..., 0, :].clone()
        b = out[..., 1, :].clone()
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.view(*x.shape)
        h *= 2
    out.mul_(1.0 / math.sqrt(n))
    return out


def cosine_cluster_tiles_16(
    W_bf16: torch.Tensor, n_coarse: int = 128, seed: int = 42
) -> Tuple[torch.Tensor, float, float]:
    """
    Fast spherical k-means + 1st-PC sort on normalized lm_head rows to group vocabulary
    rows into 16-row cosine-clustered tiles (invariant under orthogonal FWHT).
    """
    V, D = W_bf16.shape
    rng = torch.Generator().manual_seed(seed)
    proj = torch.randn(D, 128, generator=rng) / math.sqrt(128.0)

    Z = torch.empty((V, 128), dtype=torch.float32)
    for s in range(0, V, 16384):
        e = min(s + 16384, V)
        wn = F.normalize(W_bf16[s:e].float(), dim=-1)
        Z[s:e] = F.normalize(wn @ proj, dim=-1)

    init_idx = torch.randperm(V, generator=rng)[:n_coarse]
    centroids = Z[init_idx].clone()
    assign = torch.empty(V, dtype=torch.long)
    for _ in range(6):
        for s in range(0, V, 16384):
            e = min(s + 16384, V)
            assign[s:e] = (Z[s:e] @ centroids.T).argmax(dim=-1)
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, Z)
        centroids = F.normalize(new_c + 1e-6 * centroids, dim=-1)

    sort_dir = F.normalize(torch.randn(128, generator=rng), dim=0)
    proj_1d = Z @ sort_dir
    key = assign.float() * 10.0 + (proj_1d + 2.0)
    perm = torch.argsort(key)

    def _sample_intra_cos(indices: torch.Tensor) -> float:
        n_sample = min(500, V // 16)
        tiles = F.normalize(W_bf16[indices[: n_sample * 16]].float(), dim=-1).view(n_sample, 16, D)
        gram = torch.bmm(tiles, tiles.transpose(1, 2))
        mask = ~torch.eye(16, dtype=torch.bool)
        return float(gram[:, mask].mean().item())

    clustered_cos = _sample_intra_cos(perm)
    random_cos = _sample_intra_cos(torch.randperm(V, generator=rng))
    return perm, clustered_cos, random_cos


def build_pinned_hot_tokens(
    vocab_size: int,
    n_pin: int = 1024,
    token_freqs: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Return indices of the `n_pin` highest-frequency vocabulary tokens to always
    refine in Stage-2 alongside dynamic Plane-0 top-M tiles.

    In BPE tokenizers (including Qwen2.5), low token IDs (0..n_pin-1) correspond
    directly to the highest-frequency bytes, punctuation, and common subwords when
    an external corpus frequency histogram is not provided.
    """
    k = max(0, min(int(n_pin), int(vocab_size)))
    if k == 0:
        return torch.empty(0, dtype=torch.long)
    if token_freqs is not None:
        return torch.topk(token_freqs.float(), k).indices.to(torch.long)
    return torch.arange(k, dtype=torch.long)


def merge_stage2_candidates(
    top_tiles: torch.Tensor,
    perm: torch.Tensor,
    inv_perm: torch.Tensor,
    pinned_orig_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Merge dynamic Stage-1 top-M tile row indices (in permuted tile space) with
    optional pinned hot-token IDs (in original vocab space), returning unique
    permuted row indices for Stage-2 refinement.
    """
    row_offsets = torch.arange(16, dtype=torch.long).unsqueeze(0)
    sr = (top_tiles.unsqueeze(1) * 16 + row_offsets).reshape(-1)
    if pinned_orig_ids is None or pinned_orig_ids.numel() == 0:
        return sr
    pinned_perm = inv_perm[pinned_orig_ids]
    return torch.unique(torch.cat([sr, pinned_perm], dim=0))


def load_lm_head_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    """Load the compiled libzllm_lm_head.so shared library."""
    path = lib_path or LM_HEAD_LIB_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Compiled lm_head library not found at {path}. Run `make build` first."
        )
    lib = ctypes.CDLL(str(path), winmode=0) if os.name == "nt" else ctypes.CDLL(str(path))
    lib.zllm_lm_head_get_isa.restype = ctypes.c_char_p
    return lib


def get_lm_head_isa(lib_path: Path | None = None) -> str:
    """Return the active compile-time ISA selected for lm_head screening."""
    lib = load_lm_head_lib(lib_path)
    return lib.zllm_lm_head_get_isa().decode("utf-8")


def run_lm_head_c_benchmark(iters: int = 12, cli_path: Path | None = None) -> Dict[str, Any]:
    """Run the compiled C AVX-512 lm_head wall-clock benchmark."""
    binary = cli_path or LM_HEAD_CLI_PATH
    if not binary.exists():
        raise FileNotFoundError(
            f"Compiled lm_head CLI not found at {binary}. Run `make build` first."
        )
    out = subprocess.check_output([str(binary), str(iters)], text=True).strip()
    return json.loads(out)
