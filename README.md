# zLLM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cover-zllm-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/cover-zllm-light.svg" />
  <img alt="zLLM" src="docs/assets/cover-zllm-dark.svg" />
</picture>

<div align="center">

<b>Fast local AI on CPUs, GPUs, and NVMe SSDs</b>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/MuhammadSadiyev/zllm?color=brightgreen)](https://github.com/MuhammadSadiyev/zllm/releases/latest)

[Benchmarks](docs/BENCHMARKS.md) / [Architecture & Roadmap](docs/ARCHITECTURE.md) / [Pretrained `.zllm` Weights](https://huggingface.co/xabarquti/Qwen2.5-1.5B-Instruct-zLLM) / [Technical Report](paper/zllm_tech_report.tex)

</div>

## Description

The goal of `zLLM` is to make local AI models fast on everyday laptops, servers, and GPUs with minimal setup.

It saves compressed document memory directly on your SSD (answering questions over long files **15x to 28x faster** without re-reading them), provides a drop-in OpenAI API server (`zllm serve`), and includes a standalone C engine (`zllm-run`) with its own `.zllm` single-file model format.

## Quick start

```bash
git clone https://github.com/MuhammadSadiyev/zllm.git
cd zllm
make build
pip install -e ".[rag]"
```

Index a folder of `.txt`, `.md`, or `.pdf` files once and start asking questions (automatically downloads `Qwen/Qwen2.5-1.5B-Instruct` on first run):

```bash
# Index documents onto SSD once and ask questions
zllm index ./docs --out ./idx
zllm ask ./idx "Where is Project Aegis-0000 headquartered?"

# Ask across multiple documents at once (RoPE-shifted KV composition)
zllm ask ./idx "Compare Project Aegis and Project Borealis." --top-k 2

# Launch an OpenAI-compatible server (Open WebUI, LM Studio, Continue, Python SDK)
zllm serve ./idx --port 8000
```

For maximum CPU or CUDA GPU speed (`18.4x` CPU / `15.5x` GPU speedup), pass any local GGUF model with `--backend llama-cpp`:

```bash
zllm index ./docs --out ./idx --backend llama-cpp --gguf /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --ngl 99
zllm serve ./idx --ngl 99 --port 8000
```

<p align="center">
  <img src="docs/assets/zllm_benchmark_race.gif" alt="1x Real-Time Benchmark Visualization: zLLM (0.27s) vs llama.cpp (5.03s)" width="90%" />
  <br />
  <i>1x real-time document QA on an Intel Core i5 laptop: <b>zLLM (0.27s)</b> vs llama.cpp re-prefill (5.03s)</i>
</p>

## Key results

Measured on an everyday laptop (**Intel Core i5-13420H** + **NVIDIA RTX 4050 Laptop 6 GB**) and Tesla T4 (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for raw tables, kernel profiles, and reproducible scripts):

### 1. SSD KV-Cache Document QA (`Qwen/Qwen2.5-1.5B-Instruct`)

| Workload | Baseline | zLLM | Improvement |
| :--- | :--- | :--- | :--- |
| **Document QA (Intel i5 laptop CPU, 1.2K tok)** | `llama.cpp` `Q4_K_M`: `5.03 s` | **`0.27 s`** | **18.4x faster** |
| **Document QA (RTX 4050 6 GB GPU, 3.9K tok)** | `llama.cpp` CUDA: `7.82 s` | **`0.51 s`** | **15.5x faster** |
| **Long doc from disk (Tesla T4 GPU, 7.3K tok)** | `PyTorch` `1.59 s` / `vLLM` cold `8.99 s` / FP16 disk `199 MiB` | **`0.215 s`** (`30 MiB`) | **6.6x smaller**, **7.4x+ faster** |

### 2. Standalone C + CUDA Engine (`zllm-run`) vs. `llama.cpp b13717` (`1.5B / 3B / 7B`)

Zero-QAT `SmoothQuant + H_128 + GPTQ bp3` (3.125-bit FFN, `int4_g32` Attention, `lm=512/pin=8192`) with Tensor Core `mma.sync` Chunk-8 prefill and lossless `0.5B` speculative decoding (`--draft`, **100% token-for-token bit-exact** at `temp=0.0`):

| Model | Engine / Format | Size / VRAM | GPU Base `tg64` | GPU Spec (`+0.5B`, bit-exact) | GPU Prefill (Chunk-8) | CPU `12t` `tg64` | WikiText-2 PPL (`64x512` non-overlap, Δ vs BF16) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **1.5B** | **`zLLM` `bp3+H128`** | **`775 MiB`** | **`189.8 tok/s`** (`+31.3%` vs Q4) | **up to `206.6 tok/s`** (`K=3`, `1.07 GiB`) | **`653 - 863 tok/s`** | **`50.4 - 51.2 tok/s`** | **`14.04`** (BF16 `12.35`, **`+1.70`**) |
| **1.5B** | `llama.cpp` `Q3_K_M` / `Q4_K_M` | `786` / `1,065 MiB` | `163.9` / `144.6 tok/s` | - | - | `46.2` / `39.5 tok/s` | `Q4_K_M`: `13.06` (`+0.72`)* |
| **3B** | **`zLLM` `bp3+H128`** | **`1,436 MiB`** | **`105.8 tok/s`** (`+27.7%` vs Q4) | **`98.6 - 140.4 tok/s`** (`K=4`, `1.73 GiB`) | **`356 - 456 tok/s`** | **`25.1 tok/s`** | **`12.46`** (BF16 `11.14`, **`+1.32`**) |
| **3B** | `llama.cpp` `Q3_K_M` / `Q4_K_M` | `1,517` / `2,007 MiB` | `97.4` / `82.8 tok/s` | - | - | `27.9` / `21.8 tok/s` | *see strided PPL note below* |
| **7B** | **`zLLM` `bp3+H128`** | **`3,687 MiB`** | **`50.7 tok/s`** (`+38.7%` vs Q4) | **`64.8 - 102.5 tok/s`** (`K=5`, `3.99 GiB`, **`2.80x`** vs Q4) | **`158 - 203 tok/s`** | **`15.2 tok/s`** (`+69.7%` vs Q4) | **`10.23`** (BF16 `9.49`, **`+0.74`**) |
| **7B** | `llama.cpp` `Q3_K_M` / `Q4_K_M` | `3,632` / `4,466 MiB` | `47.1` / `36.6 tok/s` | - | - | `11.5` / `9.0 tok/s` | *see strided PPL note below* |

*\*PPL methodology note: All `zLLM` and BF16 PPL numbers above are measured with identical non-overlapping `64 x 512` windows (`ctx=512, stride=512`) directly from the unpacked `.zllm` binary (identical on GPU FP and CPU `int8_g128` activations). `llama-perplexity -c 512 --chunks 64` uses strided/overlapping windows (evaluating each chunk's second half with 256 tokens of prior context), so its raw numbers are reported separately in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#9-full-qwen25-family-05b--15b--3b--7b-avx2-cpu-attention-tensor-core-mmasync--llamacpp-baselines-v090).*

## Standalone C + CUDA engine (`zllm-run`)

`zLLM` includes a zero-dependency C11 + OpenMP + dynamic CUDA Driver API/NVRTC runtime (`build/zllm-run`, no Python, PyTorch, Visual Studio, or 4 GB CUDA Toolkit required) and a 64-byte aligned `.zllm` single-file format (SmoothQuant + Block-128 Hadamard `fwht_128` + 3-plane Bit-Plane FFN, group-32 `INT4` Attention, `FP16` KV cache, embedded BPE tokenizer, `KVR2` SSD KV-page save/load, `lm_head` Plane-0 screening, and Tensor Core `mma.sync` batch-verify/prefill).

### Ready-to-run `.zllm` checkpoints (Hugging Face, zero-QAT)

- **0.5B (Draft):** [`xabarquti/Qwen2.5-0.5B-Instruct-zLLM`](https://huggingface.co/xabarquti/Qwen2.5-0.5B-Instruct-zLLM) (`296 MiB`)
- **1.5B:** [`xabarquti/Qwen2.5-1.5B-Instruct-zLLM`](https://huggingface.co/xabarquti/Qwen2.5-1.5B-Instruct-zLLM) (`775 MiB`, `PPL 14.04`)
- **3B:** [`xabarquti/Qwen2.5-3B-Instruct-zLLM`](https://huggingface.co/xabarquti/Qwen2.5-3B-Instruct-zLLM) (`1,436 MiB`, `PPL 12.46`)
- **7B:** [`xabarquti/Qwen2.5-7B-Instruct-zLLM`](https://huggingface.co/xabarquti/Qwen2.5-7B-Instruct-zLLM) (`3,687 MiB`, `PPL 10.23`, fits 100% in 6 GB VRAM)

```bash
# Download 7B (3.60 GiB, PPL 10.23) + 0.5B draft (296 MiB)
curl -L -o qwen2.5-7b-h128-gptq-bp3.zllm https://huggingface.co/xabarquti/Qwen2.5-7B-Instruct-zLLM/resolve/main/qwen2.5-7b-h128-gptq-bp3.zllm
curl -L -o qwen2.5-0.5b-h128-gptq-bp3.zllm https://huggingface.co/xabarquti/Qwen2.5-0.5B-Instruct-zLLM/resolve/main/qwen2.5-0.5b-h128-gptq-bp3.zllm

# Run 7B on NVIDIA CUDA GPU (50.7 tok/s standalone, 3.60 GiB VRAM)
./build/zllm-run qwen2.5-7b-h128-gptq-bp3.zllm --gpu --chat --steps 256 --lm-tiles 512 --pin-tokens 8192 --prompt "Explain what a CPU cache is in one sentence."

# Lossless speculative decoding on GPU (64.8 - 102.5 tok/s on RTX 4050 6 GB, 100% bit-exact)
./build/zllm-run qwen2.5-7b-h128-gptq-bp3.zllm --gpu --chat --steps 256 --lm-tiles 512 --pin-tokens 8192 --draft qwen2.5-0.5b-h128-gptq-bp3.zllm --draft-k 5 --prompt "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show step by step."

# Run 1.5B on CPU (50-51 tok/s on i5-13420H) or pure-C SSD document KV memory (28x faster than cold prefill)
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm -i --steps 128 --threads 12 --lm-tiles 512 --pin-tokens 8192
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm --doc dossier.txt --save-kv dossier.kvr2
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm --load-kv dossier.kvr2 --prompt "Where is Project Aegis headquartered?"
```

> **Note:** Our zero-swap streaming converter (`scripts/export_h128_gptq_bp3.py`) converts `0.5B / 1.5B / 3B / 7B` directly from Hugging Face `safetensors` shards on a single RTX 4050 6 GB laptop in **2.7 / 6.8 / 12.1 / 13.5 minutes** (0 QAT). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#9-full-qwen25-family-05b--15b--3b--7b-avx2-cpu-attention-tensor-core-mmasync--llamacpp-baselines-v090) for full tables and honest quality notes.

## Documentation

- [Benchmarks & Charts](docs/BENCHMARKS.md) (`llama.cpp`, `vLLM`, `PyTorch`, QAT pilot)
- [Architecture & Roadmap](docs/ARCHITECTURE.md) (`KVC2`, Bit-Plane FFN, `lm_head` screening, `.zllm` v1)
- [Reproducible Benchmark Scripts](benchmarks/) (`bench_kv_prefill.py`, `bench_lm_head.py`, `bench_vllm_vs_zllm.py`)
- [Technical Report (LaTeX / Typst)](paper/)

## Contributing

Pull requests, bug reports, and hardware benchmarks are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) or post your CPU/GPU numbers in [Issue #1](https://github.com/MuhammadSadiyev/zllm/issues/1).

## License

Apache License 2.0 - see [`LICENSE`](LICENSE).
