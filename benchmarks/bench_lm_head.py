#!/usr/bin/env python3
"""
Reproducible Experiment 4B-v2 Benchmark:
Zero-Training lm_head Plane-0 Screening + INT8 W8A16 / BF16 Stage-2 Refinement.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm.lm_head import (  # noqa: E402
    build_pinned_hot_tokens,
    cosine_cluster_tiles_16,
    fwht_inplace,
    merge_stage2_candidates,
    run_lm_head_c_benchmark,
)

DIVERSE_PROMPTS = [
    "Explain how the Fast Walsh-Hadamard Transform spreads activation outliers across channels in neural networks:",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n",
    "The Treaty of Westphalia in 1648 established the principle of state sovereignty in Europe because",
    "In Linux io_uring, submission queue entries (SQEs) are passed to the kernel without copying via",
    "SELECT u.department, COUNT(*) AS headcount, AVG(u.salary) FROM employees u WHERE u.active = 1 GROUP BY",
    "To solve the differential equation dy/dx + 2xy = x, we multiply both sides by the integrating factor",
    "In quantum electrodynamics, the anomalous magnetic moment of the electron arises from loop corrections",
    "The primary difference between NVMe PCIe Gen4 and Gen5 random 4K read latency is governed by",
    "Once upon a winter evening in Zurich, the clockmaker inspected the brass escapement and noticed",
    "When designing a high-throughput cache eviction policy, S3-FIFO outperforms LRU on scan-heavy workloads because",
    "Photosynthesis converts solar energy into chemical energy inside the thylakoid membrane through two photosystems:",
    "In distributed consensus algorithms like Raft, a leader must commit at least one log entry from its current term",
    "The recipe for classic French brioche requires cold butter incorporated gradually into enriched dough until",
    "During cardiac depolarization, voltage-gated sodium channels open rapidly, causing the membrane potential to",
    "In corporate valuation, discounted cash flow (DCF) analysis discounts projected free cash flows by the WACC",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="zLLM Experiment 4B-v2: lm_head Plane-0 Screening Benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--c-only", action="store_true", help="Run only the C wall-clock speed benchmark")
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--pin-tokens", type=int, default=8192, help="Pinned high-frequency token cache size (0 to disable)")
    parser.add_argument("--out", default=str(REPO_ROOT / "build" / "results" / "bench_lm_head.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    speed_data = run_lm_head_c_benchmark(iters=args.iters)
    print("C AVX-512 Speed:", json.dumps(speed_data))
    if args.c_only:
        out_path.write_text(json.dumps(speed_data, indent=2))
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.eval()
    W_bf16 = model.lm_head.weight.detach().clone()
    V, D_orig = W_bf16.shape
    D_pad = 1 << (D_orig - 1).bit_length()
    n_groups = D_pad // 128
    n_tiles = V // 16

    hidden_list = []
    with torch.no_grad():
        for prompt in DIVERSE_PROMPTS:
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
            h = model.model(input_ids=ids).last_hidden_state.squeeze(0)
            hidden_list.append(h[2:].clone())
            if sum(x.shape[0] for x in hidden_list) >= 200:
                break
    H_f32 = torch.cat(hidden_list, dim=0)[:200].float().contiguous()
    del model
    gc.collect()

    logits_exact = torch.empty((200, V), dtype=torch.float32)
    for s in range(0, V, 16384):
        e = min(s + 16384, V)
        logits_exact[:, s:e] = H_f32 @ W_bf16[s:e].float().T
    exact_top1 = logits_exact.argmax(dim=-1)
    exact_top5 = logits_exact.topk(5, dim=-1).indices
    exact_top50_vals, exact_top50_idx = logits_exact.topk(50, dim=-1)
    exact_top50_probs = F.softmax(exact_top50_vals, dim=-1)

    perm, clustered_cos, random_cos = cosine_cluster_tiles_16(W_bf16, n_coarse=128, seed=42)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(V)

    rng = torch.Generator().manual_seed(2026)
    rademacher = torch.where(torch.randint(0, 2, (D_pad,), generator=rng) == 1, 1.0, -1.0)
    H_pad = torch.zeros((200, D_pad), dtype=torch.float32)
    H_pad[:, :D_orig] = H_f32
    H_pad.mul_(rademacher)
    H_rot = fwht_inplace(H_pad)
    H_g = H_rot.view(200, n_groups, 128)
    h_sc = H_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    H_int8_deq = (torch.clamp(torch.round(H_g / h_sc), -127, 127) * h_sc).view(200, D_pad)

    stage1_tiled = torch.empty((200, V), dtype=torch.float32)
    w8a16_tiled = torch.empty((200, V), dtype=torch.float32)

    for s in range(0, V, 8192):
        e = min(s + 8192, V)
        n_c = e - s
        w_orig = W_bf16[perm[s:e]].float()
        w_row_sc = w_orig.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        w_i8_deq = torch.clamp(torch.round(w_orig / w_row_sc), -127, 127) * w_row_sc
        w8a16_tiled[:, s:e] = H_f32 @ w_i8_deq.T
        del w_i8_deq

        w_pad = torch.zeros((n_c, D_pad), dtype=torch.float32)
        w_pad[:, :D_orig] = w_orig
        w_pad.mul_(rademacher)
        w_rot = fwht_inplace(w_pad)
        w_g = w_rot.view(n_c, n_groups, 128)
        rms_g = w_g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        scales_g = (0.376 * rms_g).to(torch.float16).float()
        q_idx = torch.clamp(torch.round((w_g / scales_g + 7.0) / 2.0), 0, 7).to(torch.int8)
        p0 = torch.where((q_idx & 4) != 0, 1.0, -1.0)
        stage1_tiled[:, s:e] = H_int8_deq @ (scales_g * (4.0 * p0)).view(n_c, D_pad).T
        del w_pad, w_orig, w_rot, w_g, q_idx, p0

    tile_max = stage1_tiled.view(200, n_tiles, 16).amax(dim=-1)
    bf16_tiled = logits_exact[:, perm]
    del logits_exact, W_bf16
    gc.collect()

    bf16_bytes = V * D_orig * 2
    p0_bytes = V * (D_pad // 8) + V * n_groups * 2
    pinned_ids = build_pinned_hot_tokens(V, n_pin=args.pin_tokens)

    configs = [
        ("INT8_W8A16_M512", 512, w8a16_tiled, 16 * (D_orig + 4), speed_data["w8a16_m512_ms"], speed_data["speedup_w8a16_m512"], None),
        ("BF16_M512",       512, bf16_tiled,  16 * (D_orig * 2), speed_data["bf16_m512_ms"],  speed_data["speedup_bf16_m512"], None),
    ]
    if args.pin_tokens > 0:
        configs.extend([
            (f"INT8_W8A16_M512_PIN{args.pin_tokens}", 512, w8a16_tiled, 16 * (D_orig + 4), speed_data["w8a16_m512_ms"], speed_data["speedup_w8a16_m512"], pinned_ids),
            (f"BF16_M512_PIN{args.pin_tokens}",       512, bf16_tiled,  16 * (D_orig * 2), speed_data["bf16_m512_ms"],  speed_data["speedup_bf16_m512"], pinned_ids),
        ])

    modes = {}
    for key, M, s2_tiled, tile_b, c_ms, sp, pin_t in configs:
        top_tiles = tile_max.topk(M, dim=-1).indices
        top1_hits, top5_recalls, kls = 0, [], []
        extra_rows_list = []
        for i in range(200):
            sr = merge_stage2_candidates(top_tiles[i], perm, inv_perm, pin_t)
            extra_rows_list.append(int(sr.numel()) - M * 16)
            orig_ids = perm[sr]
            z = stage1_tiled[i].clone()
            vals = s2_tiled[i, sr]
            z[sr] = vals
            z_orig = z[inv_perm]
            if int(orig_ids[vals.argmax()].item()) == int(exact_top1[i].item()):
                top1_hits += 1
            top5_recalls.append(len(set(orig_ids[vals.topk(5).indices].tolist()) & set(exact_top5[i].tolist())) / 5.0)
            idx50 = exact_top50_idx[i]
            kl = float(F.kl_div(F.log_softmax(z_orig[idx50], dim=-1), exact_top50_probs[i], reduction="sum").item())
            kls.append(max(kl, 0.0))

        avg_extra_rows = float(np.mean(extra_rows_list))
        row_b = tile_b / 16.0
        bytes_read = p0_bytes + M * tile_b + avg_extra_rows * row_b
        modes[key] = {
            "top1_agreement_pct": round(100.0 * top1_hits / 200.0, 2),
            "top5_recall_pct": round(100.0 * float(np.mean(top5_recalls)), 2),
            "top50_kl_mean": round(float(np.mean(kls)), 4),
            "top50_kl_p95": round(float(np.percentile(kls, 95)), 4),
            "dram_mb": round(bytes_read / 1e6, 2),
            "bf16_skipped_pct": round(100.0 * (1.0 - bytes_read / bf16_bytes), 2),
            "c_ms": c_ms,
            "c_speedup": sp,
        }

    summary = {"model": args.model, "c_speed": speed_data, "modes": modes}
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
