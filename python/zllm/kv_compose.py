"""
Multi-Document (`k > 1`) KV-Cache Page Composition via Exact RoPE Shifting (`v0.4.0`).

When `k` documents are independently precomputed into C2 KV pages, each page `i`
starts at RoPE position `0`: `[0 .. S_i - 1]`. To compose `k` pages into a single
unified KV cache without re-prefilling the documents:
  1. Keep document 0 at `[0 .. S_0 - 1]` (preserving its attention-sink tokens 0..3
     and system prompt).
  2. For each subsequent document `i >= 1`, drop its leading `skip_prefix_tokens`
     (sinks / duplicate system prefix) and apply an exact RoPE rotation `R(delta)`
     to its Key tensor `K_i` where `delta = cur_pos - skip_prefix_tokens`.
  3. Values `V_i` carry no positional encoding and concatenate directly.

Because RoPE rotations form an abelian group (`R(delta) @ R(p) = R(p + delta)`),
this shift is mathematically exact up to floating-point precision and executes in
< 1 ms on GPU/CPU.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from .kv_codec import N_SINKS, build_dynamic_cache


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard HuggingFace Llama/Qwen2 rotate_half helper."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_shift(
    K: torch.Tensor,
    delta: int,
    rope_theta: float = 1_000_000.0,
) -> torch.Tensor:
    """
    Shift cached RoPE-encoded Keys `K` (`[..., S, D]`) forward (or backward) by `delta`
    positions using the exact abelian identity `R(delta) @ R(p) = R(p + delta)`.

    Computation is performed in FP32 for numerical accuracy and cast back to `K.dtype`.
    """
    if delta == 0:
        return K
    D = K.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"Head dimension D={D} must be even for RoPE shifting.")

    device = K.device
    orig_dtype = K.dtype
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / float(D))
    )
    angles = float(delta) * inv_freq  # [D // 2]
    emb = torch.cat((angles, angles), dim=-1)  # [D]
    cos = emb.cos()
    sin = emb.sin()

    kf = K.float()
    shifted = kf * cos + _rotate_half(kf) * sin
    return shifted.to(orig_dtype)


def compose_kv_pages(
    kv_pages: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    rope_theta: float = 1_000_000.0,
    skip_prefix_tokens: int = N_SINKS,
) -> Tuple[torch.Tensor, torch.Tensor, int, List[Dict[str, int]]]:
    """
    Compose `k >= 1` independently precomputed `(K_i, V_i)` tensors (`[L, H, S_i, D]`)
    into one contiguous `(K_merged, V_merged)` tensor pair with exact RoPE offsets.

    Args:
        kv_pages: Sequence of `(K_i, V_i)` tensor pairs, each `[L, H, S_i, D]`.
        rope_theta: Model RoPE base frequency (e.g. `1_000_000.0` for Qwen2.5,
            `500_000.0` for Llama-3, `10_000.0` for Llama-2).
        skip_prefix_tokens: Number of leading tokens to drop from pages `i >= 1`
            (at least `N_SINKS=4`, or the exact shared system-prompt token length).

    Returns:
        `(K_merged, V_merged, total_seq_len, segment_spans)` where each span dict
        records `{"page_index", "orig_len", "kept_len", "start_pos", "end_pos", "rope_delta"}`.
    """
    if not kv_pages:
        raise ValueError("kv_pages must contain at least one (K, V) page.")

    if len(kv_pages) == 1:
        K0, V0 = kv_pages[0]
        S0 = int(K0.shape[2])
        return K0, V0, S0, [
            {
                "page_index": 0,
                "orig_len": S0,
                "kept_len": S0,
                "start_pos": 0,
                "end_pos": S0,
                "rope_delta": 0,
            }
        ]

    k_parts: List[torch.Tensor] = []
    v_parts: List[torch.Tensor] = []
    spans: List[Dict[str, int]] = []
    cur_pos = 0

    for idx, (K_i, V_i) in enumerate(kv_pages):
        S_i = int(K_i.shape[2])
        if idx == 0:
            k_parts.append(K_i)
            v_parts.append(V_i)
            spans.append(
                {
                    "page_index": idx,
                    "orig_len": S_i,
                    "kept_len": S_i,
                    "start_pos": 0,
                    "end_pos": S_i,
                    "rope_delta": 0,
                }
            )
            cur_pos += S_i
        else:
            skip = min(max(0, skip_prefix_tokens), max(0, S_i - 1))
            K_slice = K_i[:, :, skip:, :]
            V_slice = V_i[:, :, skip:, :]
            delta = cur_pos - skip
            K_shifted = apply_rope_shift(K_slice, delta=delta, rope_theta=rope_theta)
            kept = int(K_shifted.shape[2])
            k_parts.append(K_shifted)
            v_parts.append(V_slice)
            spans.append(
                {
                    "page_index": idx,
                    "orig_len": S_i,
                    "kept_len": kept,
                    "start_pos": cur_pos,
                    "end_pos": cur_pos + kept,
                    "rope_delta": delta,
                }
            )
            cur_pos += kept

    K_merged = torch.cat(k_parts, dim=2).contiguous()
    V_merged = torch.cat(v_parts, dim=2).contiguous()
    return K_merged, V_merged, cur_pos, spans


def compose_kv_pages_to_cache(
    kv_pages: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    rope_theta: float = 1_000_000.0,
    skip_prefix_tokens: int = N_SINKS,
) -> Tuple[object, int, List[Dict[str, int]]]:
    """Compose `k` `(K_i, V_i)` pages and wrap the result in a Transformers DynamicCache."""
    K_merged, V_merged, total_len, spans = compose_kv_pages(
        kv_pages,
        rope_theta=rope_theta,
        skip_prefix_tokens=skip_prefix_tokens,
    )
    return build_dynamic_cache(K_merged, V_merged), total_len, spans
