#!/usr/bin/env python3
"""
Reproducible Experiment 4A Benchmark:
Bit-Plane FFN Kernel Shootout (AND+POPCNT VPOPCNTDQ vs VPSHUFB LUT) + Multi-Core Scheduling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from zllm.ffn_bench import run_ffn_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="zLLM Experiment 4A: Bit-Plane FFN Decode Shootout")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--out", default=str(REPO_ROOT / "build" / "results" / "bench_ffn_decode.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = run_ffn_benchmark(iters=args.iters)
    out_path.write_text(json.dumps(data, indent=2))

    print(f"\n=== zLLM FFN Decode Shootout (ISA: {data['config']['isa']}, Threads: {data['config']['threads']}) ===")
    print(f"{'Configuration':<54} | {'ms':>7} | {'GB/s':>6} | {'vs FP32':>7} | {'vs INT8':>7} | {'1.5B tok/s':>10}")
    print("-" * 106)
    for r in data["results"]:
        print(
            f"{r['name']:<54} | {r['ms']:>7.3f} | {r['gb_s']:>6.2f} | "
            f"{r['speedup_vs_fp32']:>6.2f}x | {r['speedup_vs_int8']:>6.2f}x | {r['full_1_5b_est_tok_s']:>10.2f}"
        )
    s = data["summary"]
    print(
        f"\nWinner: {s['winning_kernel']} ({s['winning_schedule']}) — {s['winning_ms']:.3f} ms "
        f"({s['best_speedup_vs_fp32']}x vs FP32, {s['best_speedup_vs_int8']}x vs INT8)"
    )


if __name__ == "__main__":
    main()
