# zLLM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cover-zllm-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/cover-zllm-light.svg" />
  <img alt="zLLM" src="docs/assets/cover-zllm-dark.svg" />
</picture>

<div align="center">

**Fast local AI on everyday CPUs, 6 GB GPUs, and NVMe SSDs**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/MuhammadSadiyev/zllm?color=brightgreen)](https://github.com/MuhammadSadiyev/zllm/releases/latest)

[Why I Built zLLM](#why-i-built-zllm) · [Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Models](#pretrained-zllm-models) · [Full Report](docs/BENCHMARKS.md)

</div>

## Why I Built zLLM

This project started with a fairly wild question: *is there any realistic way for an independent builder to compete with frontier labs like OpenAI, Google, or Anthropic?*

Competing head-on with data-center compute is obviously out of the question. The only theoretical path was finding ways to make AI orders of magnitude (~1000×) cheaper. While exploring that direction on everyday hardware, it became clear that hitting 1000× on today's infrastructure isn't something you just solve overnight.

Still, chasing that constraint led to real systems ideas worth building: 0-QAT 3-bit bit-plane kernels, two-stage `lm_head` screening, and treating an NVMe SSD as persistent KV-cache memory instead of paying the prefill tax over and over. **zLLM** is the result of those experiments.

Right now, zLLM is not a drop-in replacement for `llama.cpp` or `Ollama`. Those ecosystems are massive and battle-tested. My goal isn't to clone them—it's to push specific bottlenecks (memory bandwidth, quantization layout, and persistent KV storage) further than general-purpose engines currently do, and eventually build something genuinely better for running strong local AI on modest hardware.

## What's Inside

- **`zllm-run` (Standalone C + CUDA):** Zero-dependency C11 + OpenMP + dynamic NVRTC runtime (no Python, PyTorch, or CUDA SDK needed). Runs `Qwen2.5` (`0.5B`–`7B`) in a single `.zllm` file with 3.125-bit Bit-Plane FFN, Tensor Core `mma.sync` batch-verify, and lossless `--draft` speculative decoding.
- **Persistent SSD KV-Cache (`KVC2` / `KVR2`):** Save compressed document KV states onto your SSD once and answer follow-up questions **15× to 21× faster** without re-reading the file.
- **OpenAI API Server (`zllm serve`):** Drop-in server for Open WebUI, Continue, or Python SDK (works with `.zllm` or any GGUF via `--backend llama-cpp`).

## Quick Start

### 1. Run `Qwen2.5-7B` on a 6 GB Laptop GPU (`zllm-run`)

```bash
git clone https://github.com/MuhammadSadiyev/zllm.git && cd zllm
make build   # Windows: gcc -O3 -march=native -fopenmp csrc/zllm_runtime.c -o build/zllm-run.exe -lm

# Download 7B (3.60 GiB) + optional 0.5B draft (296 MiB)
curl -L -o qwen2.5-7b.zllm https://huggingface.co/xabarquti/Qwen2.5-7B-Instruct-zLLM/resolve/main/qwen2.5-7b-h128-gptq-bp3.zllm
curl -L -o qwen2.5-0.5b.zllm https://huggingface.co/xabarquti/Qwen2.5-0.5B-Instruct-zLLM/resolve/main/qwen2.5-0.5b-h128-gptq-bp3.zllm

# Standalone GPU (50.7 tok/s on RTX 4050, 3.60 GiB VRAM)
./build/zllm-run qwen2.5-7b.zllm --gpu --chat --steps 256 --lm-tiles 512 --pin-tokens 8192 \
  --prompt "Explain what a CPU cache is in one sentence."

# Lossless speculative decoding (64.8 - 102.5 tok/s, 100% bit-exact, 3.99 GiB total VRAM)
./build/zllm-run qwen2.5-7b.zllm --gpu --chat --steps 256 --lm-tiles 512 --pin-tokens 8192 \
  --draft qwen2.5-0.5b.zllm --draft-k 5 \
  --prompt "A bat and a ball cost \$1.10 in total. The bat costs \$1.00 more than the ball. How much does the ball cost?"
```

### 2. SSD Document Memory & OpenAI Server (`zllm`)

```bash
pip install -e ".[rag]"

zllm index ./docs --out ./idx                                  # Index .txt / .md / .pdf once
zllm ask ./idx "Where is Project Aegis-0000 headquartered?"    # Answer from SSD KV page
zllm serve ./idx --port 8000                                   # OpenAI-compatible API
```

*(Pass `--backend llama-cpp --gguf /path/to/model.gguf --ngl 99` to use any local GGUF model with SSD KV paging.)*

<p align="center">
  <img src="docs/assets/zllm_benchmark_race.gif" alt="1x Real-Time Benchmark: zLLM (0.27s) vs llama.cpp (5.03s)" width="88%" />
  <br />
  <i>1x real-time document QA on an Intel Core i5 laptop: <b>zLLM (0.27s)</b> vs llama.cpp re-prefill (5.03s)</i>
</p>

## Benchmarks

Measured on one laptop (**Intel Core i5-13420H** + **NVIDIA RTX 4050 Laptop 6 GB**) against **`llama.cpp b13717`**. Full tables, kernel profiles, and reproducible scripts are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Standalone Decode (`zllm-run` vs `llama.cpp`)

| Model | Engine / Format | Size | GPU Base (`tg64`) | GPU + `0.5B` Draft | CPU `12t` (`tg64`) | WikiText-2 ΔPPL (vs BF16) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **1.5B** | **`zLLM` `bp3+H128`** | **775 MiB** | **189.8 tok/s** | 130.6 – 206.6 tok/s | **50.4 – 51.2 tok/s** | `+1.70` (`14.04`) |
| **1.5B** | `llama.cpp` `Q3_K_M` / `Q4_K_M` | 786 / 1,065 MiB | 163.9 / 144.6 tok/s | *not measured* | 46.2 / 39.5 tok/s | `Q4`: `+0.72` (`13.06`) |
| **3B** | **`zLLM` `bp3+H128`** | **1,436 MiB** | **105.8 tok/s** | **98.6 – 140.4 tok/s** | 25.1 tok/s | `+1.32` (`12.46`) |
| **3B** | `llama.cpp` `Q3_K_M` / `Q4_K_M` | 1,517 / 2,007 MiB | 97.4 / 82.8 tok/s | *not measured* | **27.9** / 21.8 tok/s | *see BENCHMARKS.md* |
| **7B** | **`zLLM` `bp3+H128`** | **3,687 MiB** | **50.7 tok/s** | **64.8 – 102.5 tok/s** | **15.2 tok/s** | **`+0.74`** (`10.23`) |
| **7B** | `llama.cpp` `Q3_K_M` / `Q4_K_M` | 3,632 / 4,466 MiB | 47.1 / 36.6 tok/s | *not measured* | 11.5 / 9.0 tok/s | *see BENCHMARKS.md* |

> **Fairness notes:**
> - `zLLM` uses Plane-0 `lm_head` screening (`--lm-tiles 512 --pin-tokens 8192`: `98.0%` Top-1 agree, `D_KL = 0.0436`; pass `--lm-tiles 0` for exact `lm_head`), while `llama.cpp` evaluates the exact full `lm_head`.
> - `GPU + 0.5B Draft` is 100% token-for-token bit-exact against `zLLM` Base (`temp=0.0`); `llama.cpp` also supports speculative decoding (not measured here).
> - PPL is measured on identical non-overlapping `64×512` WikiText-2 windows from unpacked `.zllm` binaries (`GPTQ` calibrated on `64×512` WikiText-2 train). Separate strided `llama-perplexity` numbers are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#9e-separate-llama-perplexity-reference-strided--c-512---chunks-64--7b-live-prompt-summary).

### SSD KV-Cache Document QA (`Qwen2.5-1.5B-Instruct`)

| Hardware & Context | Baseline (Re-Prefill) | zLLM (SSD KV Page) | Speedup |
| :--- | :--- | :--- | :--- |
| Intel i5 CPU (`1.2K` tok) | `llama.cpp Q4_K_M`: `5.03 s` | **`0.27 s`** | **18.4× faster** |
| RTX 4050 6 GB GPU (`3.9K` tok) | `llama.cpp` CUDA: `7.82 s` | **`0.51 s`** | **15.5× faster** |
| Tesla T4 GPU (`7.3K` tok) | `PyTorch` `1.59 s` / FP16 disk `199 MiB` | **`0.215 s`** (`30 MiB`) | **7.4× faster, 6.6× smaller** |

## Pretrained `.zllm` Models

All checkpoints are zero-QAT (`SmoothQuant + H_128 + GPTQ bp3`), converted directly on a single RTX 4050 6 GB via [`scripts/export_h128_gptq_bp3.py`](scripts/export_h128_gptq_bp3.py):

| Model | Size | Convert Time (RTX 4050) | WikiText-2 PPL | Download |
| :--- | ---: | ---: | ---: | :--- |
| `Qwen2.5-0.5B-Instruct` *(Draft)* | 296 MiB | 2.7 min | - | [Hugging Face](https://huggingface.co/xabarquti/Qwen2.5-0.5B-Instruct-zLLM) |
| `Qwen2.5-1.5B-Instruct` | 775 MiB | 6.8 min | 14.04 | [Hugging Face](https://huggingface.co/xabarquti/Qwen2.5-1.5B-Instruct-zLLM) |
| `Qwen2.5-3B-Instruct` | 1,436 MiB | 12.1 min | 12.46 | [Hugging Face](https://huggingface.co/xabarquti/Qwen2.5-3B-Instruct-zLLM) |
| `Qwen2.5-7B-Instruct` | 3,687 MiB | 13.5 min | 10.23 | [Hugging Face](https://huggingface.co/xabarquti/Qwen2.5-7B-Instruct-zLLM) |

## Current Limitations

- **Architectures:** `zllm-run` currently supports `Qwen2 / Qwen2.5` (`hidden_size` and `intermediate_size` divisible by `128`). For Llama-3, Gemma, Mistral, or MoE, use `zllm --backend llama-cpp`.
- **Cold prefill:** Tensor Core Chunk-8 prefill is `3×–4×` faster than `zLLM v0.8` (`653–863 tok/s` on 1.5B, `158–203 tok/s` on 7B), but `llama.cpp` cuBLAS GEMM is still much faster on long cold GPU prefills.
- **Hardware:** `zllm-run` targets `x86_64` (AVX2 / AVX-512) and NVIDIA CUDA (`sm_80+`). Apple Metal and Vulkan are not yet implemented.

## Docs & Contributing

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): Raw benchmark logs, CUDA kernel register/spill profiles, and methodology
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): `.zllm` v1 binary layout, `KVC2` KV pages, Bit-Plane FFN, and roadmap
- [`CONTRIBUTING.md`](CONTRIBUTING.md): PRs, bug reports, and hardware numbers ([Issue #1](https://github.com/MuhammadSadiyev/zllm/issues/1)) are welcome

Apache License 2.0 (see [`LICENSE`](LICENSE)).
