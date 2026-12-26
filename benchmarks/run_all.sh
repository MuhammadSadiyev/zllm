#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> [1/4] Building zLLM C kernels..."
make build

echo "==> [2/4] Running smoke tests..."
pytest tests/test_smoke.py

echo "==> [3/4] Running Experiment 4A (Bit-Plane FFN Decode Shootout)..."
python3 benchmarks/bench_ffn_decode.py --iters 40

echo "==> [4/4] Running Experiment 4B-v2 (C AVX-512 lm_head Speed Benchmark)..."
python3 benchmarks/bench_lm_head.py --c-only --iters 12

echo ""
echo "Done! To run full Qwen2.5-1.5B accuracy benchmarks (requires model weights):"
echo "  python3 benchmarks/bench_kv_prefill.py"
echo "  python3 benchmarks/bench_lm_head.py"
