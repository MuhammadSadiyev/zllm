"""
Quantization-Aware Training (QAT) for zLLM 3-Plane Dyadic Bit-Plane FFN Layers.

Matches the exact C kernel arithmetic in `csrc/bitplane_ffn.c`:
  - Group-128 FP16 scales along `in_features` (K)
  - 3 dyadic bit-planes:
      w_hat = scale * (4*(2*p0 - 1) + 2*(2*p1 - 1) + 1*(2*p2 - 1))
            = scale * q,  with q in {-7, -5, -3, -1, +1, +3, +5, +7}
  - Two-phase 16-row tile sparsity (`eval_tile_phase1` + `eval_tile_phase2`):
      * Phase 1 computes 1-bit Plane 0 (`scale * 4*(2*p0 - 1)`) for 100% of tiles.
      * Each 16-row tile is scored by `max_{r in tile} |y_p0[r]|`.
      * Phase 2 adds Planes 1-2 (`scale * (2*(2*p1 - 1) + (2*p2 - 1))`) ONLY to
        the top `keep_ratio` tiles per token (e.g. `keep_ratio=0.25` -> 75% of
        Planes 1-2 skipped, matching `csrc/bitplane_ffn.c` Local Top-K).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

TILE_M = 16
GROUP_K = 128
LLOYD_MAX_3BIT_GAUSS = 0.376  # Optimal scale multiplier for 3-bit uniform odd grid {-7..+7}


def quantize_3plane_dyadic(
    weight: torch.Tensor,
    group_size: int = GROUP_K,
    scale_override: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize a 2D weight matrix [M, K] into zLLM's exact 3-plane dyadic layout.

    Returns:
      - w_p0:  [M, K] Plane-0 contribution: `scale * 4 * (2*p0 - 1)`
      - w_p12: [M, K] Planes 1-2 refinement: `scale * (2*(2*p1 - 1) + (2*p2 - 1))`
      - q_idx: [M, K] uint8 plane bits in [0..7] (`bit2=p0, bit1=p1, bit0=p2`)
      - scales_fp16: [M, K // group_size] float16 per-group scales
    """
    M, K = weight.shape
    if K % group_size != 0:
        raise ValueError(f"in_features ({K}) must be divisible by group_size ({group_size})")
    n_groups = K // group_size
    wg = weight.float().view(M, n_groups, group_size)

    if scale_override is not None:
        sc = scale_override.float().clamp(min=1e-6).unsqueeze(-1)
    else:
        rms = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        sc = (LLOYD_MAX_3BIT_GAUSS * rms).clamp(min=1e-6)

    # Match C kernel FP16 scale precision
    sc_fp16 = sc.to(torch.float16)
    sc_f = sc_fp16.float()

    q_idx = torch.clamp(torch.round((wg / sc_f + 7.0) * 0.5), 0.0, 7.0).to(torch.uint8)
    p0 = ((q_idx >> 2) & 1).float()
    p1 = ((q_idx >> 1) & 1).float()
    p2 = (q_idx & 1).float()

    q_p0 = 4.0 * (2.0 * p0 - 1.0)
    q_p12 = 2.0 * (2.0 * p1 - 1.0) + (2.0 * p2 - 1.0)

    w_p0 = (sc_f * q_p0).view(M, K).to(weight.dtype)
    w_p12 = (sc_f * q_p12).view(M, K).to(weight.dtype)
    return w_p0, w_p12, q_idx.view(M, K), sc_fp16.squeeze(-1)


def fake_quant_act_int8_per_group(x: torch.Tensor, group_size: int = GROUP_K) -> torch.Tensor:
    """Straight-through per-token, per-group-128 symmetric INT8 activation fake-quantization."""
    orig_shape = x.shape
    K = orig_shape[-1]
    if K % group_size != 0:
        return x
    xg = x.float().view(-1, K // group_size, group_size)
    sc = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    xq = (torch.clamp(torch.round(xg / sc), -127.0, 127.0) * sc).view(orig_shape).to(x.dtype)
    return x + (xq - x).detach()


class BitPlaneLinear(nn.Module):
    """
    Drop-in QAT replacement for nn.Linear implementing zLLM's exact 3-plane dyadic
    quantization + 2-phase 16-row tile Top-K sparsity with Straight-Through Estimator (STE).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        keep_ratio: float = 1.0,
        quant_act: bool = True,
        learnable_scale: bool = True,
        tile_m: int = TILE_M,
        group_k: int = GROUP_K,
    ) -> None:
        super().__init__()
        if in_features % group_k != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by group_k ({group_k})")
        if out_features % tile_m != 0:
            raise ValueError(f"out_features ({out_features}) must be divisible by tile_m ({tile_m})")

        self.in_features = in_features
        self.out_features = out_features
        self.keep_ratio = float(keep_ratio)
        self.quant_act = bool(quant_act)
        self.tile_m = tile_m
        self.group_k = group_k
        self.n_tiles = out_features // tile_m
        self.n_groups = in_features // group_k

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        if learnable_scale:
            self.scale = nn.Parameter(torch.ones(out_features, self.n_groups, dtype=torch.float32))
        else:
            self.register_parameter("scale", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        keep_ratio: float = 1.0,
        quant_act: bool = True,
        learnable_scale: bool = True,
    ) -> "BitPlaneLinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            keep_ratio=keep_ratio,
            quant_act=quant_act,
            learnable_scale=learnable_scale,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)

        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias)
            if layer.scale is not None:
                wg = linear.weight.float().view(linear.out_features, layer.n_groups, layer.group_k)
                rms = wg.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
                layer.scale.copy_((LLOYD_MAX_3BIT_GAUSS * rms).to(layer.scale.dtype))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_eff = fake_quant_act_int8_per_group(x, self.group_k) if self.quant_act else x
        sc_override = self.scale.abs().clamp(min=1e-6) if self.scale is not None else None
        w_p0, w_p12, _, _ = quantize_3plane_dyadic(self.weight, self.group_k, scale_override=sc_override)

        # Dense 3-plane mode (0% sparse)
        if self.keep_ratio >= 0.999:
            w_full = w_p0 + w_p12
            w_ste = self.weight + (w_full - self.weight).detach()
            return F.linear(x_eff, w_ste, self.bias)

        # 2-Phase Tile-Sparse mode (exact match to csrc/bitplane_ffn.c):
        #   Phase 1: Plane 0 on 100% of tiles -> score each 16-row tile by max |y_p0|
        #   Phase 2: Add Planes 1-2 ONLY on top-K active tiles per token
        w_p0_ste = self.weight + (w_p0 - self.weight).detach()
        w_full_ste = self.weight + ((w_p0 + w_p12) - self.weight).detach()

        y_p0 = F.linear(x_eff, w_p0_ste, None)
        y_full = F.linear(x_eff, w_full_ste, None)

        orig_shape = y_p0.shape
        y_p0_tiles = y_p0.detach().view(-1, self.n_tiles, self.tile_m)
        tile_scores = y_p0_tiles.abs().amax(dim=-1)  # [N_tok, n_tiles]

        k_keep = max(1, min(self.n_tiles, int(round(self.n_tiles * self.keep_ratio))))
        topk_idx = torch.topk(tile_scores, k=k_keep, dim=-1).indices
        mask_tiles = torch.zeros_like(tile_scores, dtype=y_p0.dtype)
        mask_tiles.scatter_(1, topk_idx, 1.0)
        mask = mask_tiles.unsqueeze(-1).expand(-1, -1, self.tile_m).reshape(orig_shape)

        out = y_p0 + mask * (y_full - y_p0)
        if self.bias is not None:
            out = out + self.bias
        return out


def replace_ffn_with_bitplane(
    model: nn.Module,
    keep_ratio: float = 1.0,
    quant_act: bool = True,
    learnable_scale: bool = True,
    target_names: Iterable[str] = ("gate_proj", "up_proj", "down_proj"),
) -> List[str]:
    """
    Replace all FFN linear layers (`gate_proj`, `up_proj`, `down_proj`) in a Hugging Face
    Llama/Qwen model with `BitPlaneLinear` QAT modules. Returns replaced module names.
    """
    targets = set(target_names)
    replaced: List[str] = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                if child.in_features % GROUP_K == 0 and child.out_features % TILE_M == 0:
                    bp = BitPlaneLinear.from_linear(
                        child,
                        keep_ratio=keep_ratio,
                        quant_act=quant_act,
                        learnable_scale=learnable_scale,
                    )
                    setattr(parent, child_name, bp)
                    full = f"{parent_name}.{child_name}" if parent_name else child_name
                    replaced.append(full)
    return replaced


def set_bitplane_keep_ratio(model: nn.Module, keep_ratio: float) -> int:
    """Update `keep_ratio` across all `BitPlaneLinear` layers (for progressive sparsity annealing)."""
    n = 0
    for m in model.modules():
        if isinstance(m, BitPlaneLinear):
            m.keep_ratio = float(keep_ratio)
            n += 1
    return n


@torch.no_grad()
def export_bitplane_layer_packed(layer: BitPlaneLinear) -> Dict[str, bytes]:
    """
    Pack a trained `BitPlaneLinear` layer into exact 64B-aligned C binary buffers
    matching `BitPlaneMatrix` in `csrc/bitplane_ffn.c`:
      - plane0:      [N_TILES, N_GROUPS, 16 rows x 16 bytes = 256 B]
      - plane12:     [N_TILES, N_GROUPS, 2 x 256 B = 512 B]
      - scales_fp16: [N_TILES, N_GROUPS, 16 x uint16]
    """
    sc_override = layer.scale.abs().clamp(min=1e-6) if layer.scale is not None else None
    _, _, q_idx, sc_fp16 = quantize_3plane_dyadic(layer.weight, layer.group_k, scale_override=sc_override)
    # q_idx: [M, K] -> [N_TILES, 16, N_GROUPS, 128] -> [N_TILES, N_GROUPS, 16, 16, 8]
    q = q_idx.cpu().view(layer.n_tiles, TILE_M, layer.n_groups, GROUP_K).permute(0, 2, 1, 3).contiguous()
    bits_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)

    def _pack_plane(plane_bits: torch.Tensor) -> torch.Tensor:
        # plane_bits: [N_TILES, N_GROUPS, 16, 128] in {0, 1}
        b8 = plane_bits.view(layer.n_tiles, layer.n_groups, TILE_M, 16, 8)
        return (b8 * bits_weights).sum(dim=-1, dtype=torch.uint8).contiguous()

    p0 = _pack_plane((q >> 2) & 1)
    p1 = _pack_plane((q >> 1) & 1)
    p2 = _pack_plane(q & 1)
    p12 = torch.cat([p1, p2], dim=2).contiguous()  # [N_TILES, N_GROUPS, 32, 16] = 512 B per (tile, group)
    sc = sc_fp16.cpu().view(layer.n_tiles, TILE_M, layer.n_groups).permute(0, 2, 1).contiguous()
    return {
        "plane0": p0.numpy().tobytes(),
        "plane12": p12.numpy().tobytes(),
        "scales_fp16": sc.view(torch.uint16).numpy().tobytes(),
    }
