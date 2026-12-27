<div align="center">

# zLLM

**Run local AI models faster on regular laptops, servers, and GPUs.**

[![CI](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MuhammadSadiyev/zllm)](https://github.com/MuhammadSadiyev/zllm/releases/latest)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20(CPU%20%2F%20CUDA)-lightgrey.svg)](docs/BENCHMARKS.md)

[Quick Start](#quick-start) · [Benchmarks](#benchmarks-at-a-glance) · [How It Works](#how-it-works) · [Full Methodology](docs/BENCHMARKS.md) · [Roadmap](#status-and-roadmap)

</div>

---

Local AI tools are slow when reading long documents because they re-read the entire file from scratch on every question, and they waste memory bandwidth moving huge weight matrices on every generated word.

**zLLM** fixes both problems with:
- **Instant document memory on SSD:** Index a document once into a compact `5.1 MiB` page on disk, then answer questions **15x to 21x faster** on CPU or GPU without re-reading the document.
- **A standalone 318 KB C engine (`zllm-run`):** Single native binary (no Python, no PyTorch, no `llama.cpp` needed) that runs a `Qwen2.5-1.5B` model packed into **`839.7 MiB`** at **`40.96 tok/s`** on a laptop CPU.
- **Drop-in OpenAI API (`zllm serve`):** Connect Open WebUI, LM Studio, Continue, Cursor, or the OpenAI Python SDK directly to `http://127.0.0.1:8000/v1`.

<p align="center">
  <img src="docs/assets/zllm_benchmark_race.gif" alt="1x Real-Time Visualization: zLLM (0.27s) vs llama.cpp re-prefill (5.03s) on Intel Core i5" width="100%" />
</p>

---

## Benchmarks at a Glance

All numbers below were measured on real hardware using `Qwen/Qwen2.5-1.5B-Instruct` with reproducible scripts in [`benchmarks/`](benchmarks/). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for raw tables, exact commands, and hardware caveats.

| Task & Hardware | Baseline | zLLM | Result |
| :--- | :--- | :--- | :--- |
| **Read 1.1k-token doc (Intel i5 laptop CPU)** | `llama.cpp` `Q4_K_M`: `5.03 s` | `zLLM` + `llama.cpp` | **`0.27 s`** (**18.4x faster**, exact match) |
| **Read 3.9k-token doc (RTX 4050 6 GB GPU)** | `llama.cpp` CUDA: `7.82 s` | `zLLM` + `llama.cpp` (`--ngl 99`) | **`0.51 s`** (**15.5x faster**, exact match) |
| **Read 7.3k-token doc from disk (Tesla T4 GPU)** | `PyTorch` cold: `1.59 s` / `vLLM 0.36` cold*: `8.99 s` / Raw FP16 disk: `0.34 s` (`199 MiB`) | `zLLM` C2 `O_DIRECT` + GPU decode | **`0.215 s`** (`30.0 MiB`, **6.6x smaller**, 5/5 exact) |
| **Read 250-doc corpus (AMD EPYC Zen 5 CPU)** | `PyTorch` BF16 RAG: `17.85 s` | `zLLM` C2 `O_DIRECT` | **`0.83 s`** (**21.5x faster**, 97% acc, `5.18 MiB`/doc) |
| **Standalone C text generation (Intel i5 CPU)** | `llama.cpp` `Q4_K_M`: `39.49 tok/s` (`1,065 MiB`) | `zllm-run` (318 KB C binary, `839.7 MiB` `.zllm`) | **`40.96 tok/s`** *(QAT weights in progress for coherent 3-bit output)* |
| **Large vocabulary output (`151k` tokens, Zen 5)** | Exact BF16 `lm_head`: `33.08 ms` (`466.8 MB`) | `zLLM` Plane-0 screen + `PIN8192` | **`4.82 ms`** (**6.86x faster**, **85.6%** less RAM read) |

*\*Note on Tesla T4 (`sm_75`): `vLLM 0.36.0` disables FlashAttention-2 on `sm_75` and falls back to `TRITON_ATTN`. On `sm_80+` GPUs (L4/A100/RTX 40xx), use `PyTorch` SDPA (`1.59 s`, **7.4x speedup**) as the conservative cold-prefill reference. Full breakdown in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).*

---

## Quick Start

### 1. Install and build

```bash
git clone https://github.com/MuhammadSadiyev/zllm.git
cd zllm
make build
pip install -e ".[rag]"
```

Run the 15-test verification suite:
```bash
pytest -v tests/test_smoke.py
```

### 2. Index your documents and ask questions (CPU or GPU)

```bash
# Index a folder of .txt, .md, or .pdf files once (use --ngl 99 for GPU, --ngl 0 for CPU)
zllm index ./docs --out ./idx --backend llama-cpp --gguf /path/to/model.gguf --ngl 99 --max-cache-gb 10

# Ask questions with instant KV-page loading
zllm ask ./idx "Where is Project Aegis-0000 headquartered?" --ngl 99

# Multi-document synthesis (composes top-k independent KV pages via exact RoPE shifting)
zllm ask ./idx "Compare Project Aegis and Project Borealis." --top-k 2
```

### 3. Start an OpenAI-compatible local server (`zllm serve`)

Plug **Open WebUI**, **LM Studio**, **Continue**, **Cursor**, or the **OpenAI Python SDK** directly into `http://127.0.0.1:8000/v1`:

```bash
zllm serve ./idx --ngl 99 --port 8000
```

Endpoints: `GET /health`, `GET /v1/models`, `GET /v1/documents`, `POST /v1/chat/completions` (JSON + SSE streaming).

### 4. Convert a model and run the 318 KB standalone C engine (zero Python)

```bash
# Pack any Hugging Face Qwen2/Llama model into a single 64B-aligned .zllm file (mmap-ready)
zllm convert Qwen/Qwen2.5-1.5B-Instruct --out qwen2.5-1.5b.zllm
zllm inspect qwen2.5-1.5b.zllm

# Run directly in native C (AVX-512 VPOPCNTDQ / AVX2 VPSHUFB + embedded BPE tokenizer)
./build/zllm-run qwen2.5-1.5b.zllm --prompt "What is the capital of France?" --chat --steps 32 --threads 12 --keep-ratio 0.25
```

---

## How It Works

zLLM attacks the three main bottlenecks of running LLMs locally:

1. **Compressed Document Memory on SSD (`KVC2`):**
   Instead of storing raw text and re-computing the document on every query, zLLM saves the model's internal Key/Value memory as 4-bit quantized + `zstd` compressed 64 KiB pages on NVMe (`O_DIRECT`), keeping the first 4 attention-sink tokens in exact BF16 so accuracy does not drop. Multiple independent document pages can be combined on the fly using exact RoPE position shifting (`python/zllm/kv_compose.py`).
2. **3-Bit Bit-Plane FFN (`csrc/bitplane_ffn.c`, `zllm_runtime.c`):**
   Weights are stored in 3 separate bit-planes (`3.125 bits/weight`, 64-byte aligned). On AVX-512 CPUs, `AND+POPCNT` (`VPOPCNTDQ`) computes dot products without floating-point multiplies; on AVX2 CPUs, `VPSHUFB` lookup tables handle it automatically. A 2-phase router checks Plane 0 first and skips inactive tiles.
3. **Fast Output Vocabulary Screening (`csrc/lm_head_screen.c`, `python/zllm/lm_head.py`):**
   Modern models have 150,000+ words in their output layer (`466 MB` in BF16). zLLM scans 1-bit sign planes first, keeps the top candidate tiles plus the 8,192 most common tokens, and runs high-precision math only on those candidates, skipping **85.6%** of memory reads with zero training.

<p align="center">
  <img src="docs/assets/benchmarks_v0_1.png" alt="zLLM Verified Hardware Benchmarks (RAG Prefill, FFN Decode, lm_head)" width="100%" />
</p>

---

## Status and Roadmap

zLLM is under active development. Here is what works today and what is next:

- [x] **Document KV Paging (`KVC2`):** Linux `O_DIRECT` + Windows fallback, `sha256` incremental caching, `--max-cache-gb` LRU eviction, GPU dequant (`decode_kv_c2_device`), and `k > 1` multi-document RoPE composition.
- [x] **OpenAI-Compatible Server (`zllm serve`):** Persistent warm server with JSON and SSE streaming.
- [x] **Single-File `.zllm` v1 Format (`zllm convert` / `inspect`):** 64-byte aligned `mmap` container (`839.7 MiB` for `Qwen2.5-1.5B` with embedded BPE tokenizer and `lm_head` screening).
- [x] **Standalone 318 KB C Engine (`build/zllm-run`):** AVX-512 `VPOPCNTDQ` + AVX2 `VPSHUFB` + OpenMP + embedded BPE (`40.96 tok/s` on Intel i5-13420H).
- [ ] **3-Bit QAT Model Weights (In Progress):** Initial 250-step pilot on 2x T4 cut 3-bit WikiText-2 perplexity **35.7x** (`1,583 -> 44.36`) and restored factual RAG answers (`"Sendai"`, `"Dr. Kenji Sato"`). Scaling QAT to reach FP16/Q4_K_M quality (`PPL ~13`) and publishing ready-to-run `.zllm` weights on Hugging Face.
- [ ] **Native C Backends:** Apple Silicon (`ARM NEON` + `Metal`), native CUDA kernels inside `zllm-run`, and direct `KVC2` NVMe loading inside the C binary.

---

## Contributing & License

- Want to share numbers on your CPU or GPU? Post them in [Issue #1 (Community Benchmarks)](https://github.com/MuhammadSadiyev/zllm/issues/1).
- Licensed under **Apache License 2.0** (see [`LICENSE`](LICENSE)).
