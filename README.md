# zLLM (`v0.2`)

[![CI](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MuhammadSadiyev/zllm)](https://github.com/MuhammadSadiyev/zllm/releases/latest)

**Hardware-native CPU, GPU & NVMe acceleration for local LLMs — 13×–21.5× faster RAG prefill (CPU & CUDA GPU), 6.86× faster `lm_head` projection (`D_KL = 0.0436`), and 12.9× faster FFN decode kernels.**

<p align="center">
  <img src="docs/assets/zllm_benchmark_race.gif" alt="1x Real-Time Benchmark Visualization: zLLM v0.2.1 + llama.cpp (0.27s) vs llama.cpp Q4_K_M re-prefill (5.03s)" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/benchmarks_v0_1.png" alt="zLLM v0.1 Verified CPU + NVMe Benchmarks (RAG Prefill, FFN Decode, lm_head)" width="100%" />
</p>

`zLLM` is a zero-dependency C (AVX-512 / AVX2 + OpenMP) and Python systems engine that eliminates the three biggest bottlenecks of local LLM inference across commodity CPUs, consumer GPUs, and NVMe storage: redundant RAG prefill, dense FFN memory bandwidth, and giant vocabulary `lm_head` projections.

---

## Verified Benchmarks

Measured on **AMD EPYC 9B45 (Zen 5, 2 vCPUs, AVX-512 `VPOPCNTDQ + VNNI + BF16`, Linux `6.12` `O_DIRECT`)**, **Intel Core i5-13420H (12t, AVX2)**, and **NVIDIA GeForce RTX 4050 Laptop GPU (`-ngl 99`, CUDA 12.4)** using **`Qwen/Qwen2.5-1.5B-Instruct`**. All numbers come directly from reproducible scripts in this repository (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full methodology and raw tables).

| Bottleneck | Baseline | `zLLM` Primitive | Latency | Speedup | Fidelity / Footprint |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **RAG Prefill (Zen 5 CPU)** | `zstd` Raw-Text RAG (`17,852.1 ms` p50) | **C2 `INT4-KV + zstd`** over `O_DIRECT` | **828.8 ms** p50 | **21.54×** | **97.0%** paraphrase acc (**0.0 pp** drop vs. BF16); `5.183 MiB`/doc (`50.61 GiB` / 10k docs) |
| **RAG Prefill (i5 CPU & RTX 4050 GPU)** | `llama.cpp` `Q4_K_M`: `5.03 s` (CPU) / `7.82 s` (GPU, 3.9k tok) | **`zLLM` + `llama.cpp`** (`--ngl 0` / `--ngl 99`) | **273 ms** (CPU) / **506 ms** (GPU) | **18.4×** (CPU) / **15.5×** (GPU) | Exact `'Sendai'`; **2.27×** smaller KV than `llama.cpp` `q8_0/q4_0` (while `q4_0/q4_0` degenerates) |
| **FFN Decode GEMV** (`8960 × 1536`) | AVX-512 FP32 (`3.338 ms`) / VNNI INT8 (`0.647 ms`) | **3-Plane `AND+POPCNT` (`VPOPCNTDQ`)** + Local Top-K (85% sparse) | **0.258 ms** (Zen 5) / **0.113 ms** (i5 AVX2) | **12.94×** FP32 / **2.51×–3.27×** INT8 | Exact 0-bit equivalence vs. scalar; **~40.1 tok/s** (2 vCPU) / **~91.6 tok/s** (i5) est. FFN |
| **`lm_head` Output** (`151,936 × 1536`, zero training) | AVX-512 BF16 `vdpbf16ps` (`33.08 ms`, `466.75 MB`) | **FWHT Plane-0 + INT8 W8A16** (`M = 512` + `PIN8192`) | **4.82 ms** | **6.86×** | **98.5%** Top-1 (**99.5%** BF16); **`D_KL = 0.0436`** (`< 0.05`); **85.6%–87.9%** DRAM skipped |

---

## How It Works (3 Hardware-Native Primitives)

### 1. Prefill Acceleration: `INT4-KV + zstd` Pages over `O_DIRECT` (`python/zllm/kv_codec.py`, `nvme_store.py`)
- Real `Qwen2.5-1.5B-Instruct` KV tensors exhibit **`20.88×` channel-wise Key outliers** and extreme attention-sink sensitivity on tokens `0..3`—naive per-token quantization collapses QA accuracy to ~36–41%.
- `zLLM` uses **KIVI-style per-channel asymmetric INT4 Keys + 4 exact BF16 attention-sink tokens + per-token asymmetric group-128 INT4 Values + `zstd` (level 3)** packed into **64 KiB-aligned NVMe pages** read via Linux `O_DIRECT` (`posix_memalign` + `pread`).
- Cuts KV footprint **4.36×** vs. BF16 (`22.61 MiB → 5.183 MiB` per ~827-token dossier), loads + dequantizes in **43.47 ms** p50, and eliminates full-document prefill for a **21.54×** E2E TTFT speedup with **0.0 pp** paraphrase accuracy loss.

### 2. FFN Decode: 3-Plane `AND+POPCNT` (`VPOPCNTDQ`) + Per-Core Local Top-K (`csrc/bitplane_ffn.c`)
- Weights are stored in a **bit-plane-first, 64B-aligned, 16-neuron tiled layout** (`Plane 0` = sign, `Planes 1–2` = dyadic refinement, group-128 FP16 scales).
- On Zen 5 / AVX-512 CPUs, bit-serial `AND+POPCNT` (`_mm512_popcnt_epi64`) over bit-sliced INT8 activations outperforms `VPSHUFB` LUT by **2.13×** in dense mode (`0.360 ms` vs. `0.766 ms`) and **1.13×** in sparse mode (`0.258 ms` vs. `0.292 ms`), while `VPSHUFB` is retained as a compile-time AVX2 fallback.
- **Per-Core Local Top-K** scans `Plane 0` (100% tiles) and refines only the top-25% tiles per thread with `Planes 1–2`, eliminating cross-thread barriers and global sorting overhead.

### 3. Output Head: Zero-Training FWHT Plane-0 Screening + INT8 W8A16 (`csrc/lm_head_screen.c`, `python/zllm/lm_head.py`)
- Offline randomized Fast Walsh-Hadamard Transform (`1536 → 2048`) spreads channel outliers, and vocabulary rows are grouped into `9,496` 16-row cosine-clustered tiles.
- **Stage 1** scans all tiles using 1-bit `Plane 0` (`VPOPCNTDQ`, `3.92 ms`, `43.76 MB`), retaining the exact BF16 Top-1 token **98.0%** of the time in the top `M = 256` tiles and **99.0%** in `M = 512`.
- **Stage 2** refines only the surviving `M = 512` tiles (`5.39%` of vocab) using **per-row INT8 weights × FP32 activations (W8A16)**—crucial because `Qwen2.5-1.5B` final hidden states have a **21.14×** max/RMS outlier ratio that degrades naive `W8A8` VNNI to 94.0% Top-1.

---

## Quickstart

### Prerequisites
- Linux `x86_64` with `gcc` (OpenMP + AVX-512 recommended; AVX2/scalar fallbacks compile automatically)
- Python `>= 3.10`, `numpy`, `torch`, `pytest` (and `transformers` + `libzstd` for full Qwen2.5 RAG/`lm_head` benchmarks)

### CLI Quickstart (`zllm index` / `zllm ask` / `zllm bench`)
```bash
pip install -e ".[rag]"

# Option A: Fast llama.cpp backend — CPU (273 ms, 18.4x) or CUDA/Metal GPU (`--ngl 99`: 210-506 ms, 13.1x-15.5x)
# Supports sha256 incremental re-indexing and `--max-cache-gb` LRU eviction cap
zllm index ./my_docs/ --out ./my_index/ --backend llama-cpp --gguf /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --ngl 99 --max-cache-gb 10
zllm ask ./my_index/ "Where is Project Aegis-0000 headquartered?" --ngl 99

# Option B: PyTorch BF16 C2 INT4-KV + zstd backend
zllm index ./my_docs/ --out ./my_index/
zllm ask ./my_index/ "Where is Project Aegis-0000 headquartered?"

# Run the compiled C Bit-Plane FFN benchmark on your CPU
zllm bench --iters 20
```

### Build, Test & Benchmark
```bash
# 1. Compile C shared libraries (libzllm_ffn.so, libzllm_lm_head.so) and benchmark CLIs
make build

# 2. Run fast CPU smoke tests (0-bit C kernel equivalence, KV codec roundtrip, O_DIRECT store, FWHT)
pytest tests/test_smoke.py

# 3. Run all C hardware micro-benchmarks
./benchmarks/run_all.sh
```

To run the full `Qwen/Qwen2.5-1.5B-Instruct` accuracy & TTFT benchmarks (requires Hugging Face weights):
```bash
python3 benchmarks/bench_kv_prefill.py --model Qwen/Qwen2.5-1.5B-Instruct
python3 benchmarks/bench_lm_head.py --model Qwen/Qwen2.5-1.5B-Instruct
python3 benchmarks/bench_vllm_vs_zllm.py --model Qwen/Qwen2.5-1.5B-Instruct
```

### OpenAI-Compatible Server (`v0.3`: `zllm serve`)

Start a persistent warm server (`GET /health`, `GET /v1/models`, `GET /v1/documents`, `POST /v1/chat/completions` with JSON & SSE streaming) that plugs directly into Open WebUI, LM Studio, Continue, or the OpenAI Python SDK:
```bash
# 1. Index a folder of documents once (CPU or GPU via --ngl 99)
zllm index ./docs --out ./idx --backend llama-cpp --gguf model.gguf --ngl 99 --max-cache-gb 10

# 2. Serve persistently on http://127.0.0.1:8000/v1 (zero per-request startup)
zllm serve ./idx --ngl 99 --port 8000

# 3. Multi-document (k > 1) RoPE-shifted KV composition (PyTorch CPU/GPU)
zllm ask ./idx "Compare Project Aegis and Project Borealis." --top-k 2

# 4. Export any Hugging Face model into a single 64B-aligned .zllm binary (mmap-ready)
zllm convert Qwen/Qwen2.5-1.5B-Instruct --out qwen2.5-1.5b.zllm
zllm inspect qwen2.5-1.5b.zllm

# 5. Run the standalone zero-dependency C engine (318 KB binary, no Python/PyTorch/llama.cpp)
./build/zllm-run qwen2.5-1.5b.zllm --prompt "What is the capital of France?" --chat --steps 16 --threads 12 --keep-ratio 0.25 --lm-tiles 256 --pin-tokens 4096
```

---

## Current Limitations & Roadmap (`v0.7` → `v1.0`)

`zLLM` now includes a **standalone zero-dependency C11 + OpenMP + SIMD runtime (`build/zllm-run`, 318 KB)** that directly `mmap`s `.zllm` v1 models (`1,062 MiB` for `Qwen2.5-1.5B` with tied-embedding dedup, embedded BPE tokenizer, and `lm_head` Plane-0 screening) and reaches **`40.96 tok/s` end-to-end 1.5B CPU decode** on an Intel Core i5-13420H (12t AVX2 `VPSHUFB` + `lm_head` screening, matching/surpassing `llama.cpp b13717 Q4_K_M` at `39.49 tok/s` on the same CPU; coherent 3-bit output requires QAT-calibrated weights), alongside `zllm index` / `zllm ask` / `zllm serve` / `zllm convert` / `zllm inspect`. Specific caveats measured in our benchmarks:

- **`lm_head` Screening Tail Distribution (`D_KL`):** Base `M = 512` Plane-0 screening achieves **98.50% Top-1** (`INT8 W8A16`) with mean Top-50 `D_KL = 0.0926`. Enabling the **pinned top-8,192 BPE hot-token cache** (`--pin-tokens 8192`) cuts mean Top-50 `D_KL` to **`0.0436`** (`< 0.05`) with **99.50% Top-1 / 98.70% Top-5** (BF16 Stage-2) while still skipping **85.63% DRAM** (`67.08 MB`, `INT8 W8A16`).
- **Multi-Document (`k > 1`) KV Composition (`v0.4`):** `zllm.kv_compose` composes multiple independently precomputed C2 pages in `< 1 ms` using exact abelian RoPE shifting (`R(delta) @ R(p) = R(p + delta)`) while preserving page 0's 4 BF16 attention sinks and stripping duplicate system prefixes. Selective CacheBlend boundary recomputation for tightly cross-dependent chunks and `llama.cpp` multi-slot composition are next on the roadmap.
- **FFN 85% Tile Sparsity Validation:** Experiment 4A validates the hardware kernel latency (`0.258 ms`, `2.51×` over VNNI INT8) and exact 0-bit arithmetic equivalence of the 3-plane layout. Full end-to-end reasoning accuracy under 85% sparse FFN routing requires QAT/distillation calibration (*`v0.2` / `v1.0` roadmap*).

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
