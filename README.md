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

Measured on real hardware with `Qwen/Qwen2.5-1.5B-Instruct` (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for raw tables, charts, and reproducible scripts):

| Workload | Baseline | zLLM | Improvement |
| :--- | :--- | :--- | :--- |
| **Document QA (Intel i5 laptop CPU, 1.2K tok)** | `llama.cpp` `Q4_K_M`: `5.03 s` | **`0.27 s`** | **18.4x faster** |
| **Document QA (RTX 4050 6 GB GPU, 3.9K tok)** | `llama.cpp` CUDA: `7.82 s` | **`0.51 s`** | **15.5x faster** |
| **Long doc from disk (Tesla T4 GPU, 7.3K tok)** | `PyTorch` `1.59 s` / `vLLM` cold `8.99 s` / FP16 disk `199 MiB` | **`0.215 s`** (`30 MiB`) | **6.6x smaller**, **7.4x+ faster** |
| **Standalone C decode (Intel i5 CPU, `H_128 + GPTQ bp3`)** | `llama.cpp` `Q4_K_M`: `39.49 tok/s` (`1,065 MiB`, `PPL 13.06`) | **`43.14 tok/s`** (`lm=512/pin=8192`) / **`44.31 tok/s`** (`lm=256/pin=4096`), `775 MiB`, **`PPL 14.04`** | **+9-12% faster, 290 MiB smaller** *(0-QAT, 6.8 min on RTX 4050)* |
| **Standalone C + CUDA GPU (RTX 4050, `H_128 + GPTQ bp3`)** | `llama.cpp` CUDA `Q4_K_M`: `144.56 +/- 1.43 tok/s` (`1,065 MiB` VRAM) | **`144.27 +/- 0.81 tok/s`** (`lm=512/pin=8192`) / **`144.95 +/- 7.68 tok/s`** (`148.6` warm, `lm=256/pin=4096`), **`771.7 MiB` VRAM** | **Matches/beats `Q4_K_M` speed with 293 MiB less VRAM** *(CUDA Graphs, zero SDK)* |

## Standalone C + CUDA engine (`zllm-run`)

`zLLM` includes a zero-dependency C11 + OpenMP + dynamic CUDA Driver API/NVRTC runtime (`build/zllm-run`, no Python, PyTorch, Visual Studio, or 4 GB CUDA Toolkit required) and a 64-byte aligned `.zllm` single-file format (`775.2 MiB` for `Qwen2.5-1.5B` with SmoothQuant + Block-128 Hadamard `fwht_128` + 3-plane Bit-Plane FFN, group-32 `INT4` Attention, `FP16` KV cache, embedded BPE tokenizer, `KVR2` SSD KV-page save/load, and `lm_head` Plane-0 screening):

```bash
# Download the ready-to-run zero-QAT 3-bit checkpoint (775 MiB, PPL 14.04) from Hugging Face
curl -L -o qwen2.5-1.5b-h128-gptq-bp3.zllm https://huggingface.co/xabarquti/Qwen2.5-1.5B-Instruct-zLLM/resolve/main/qwen2.5-1.5b-h128-gptq-bp3.zllm

# Run on CPU (AVX2 / AVX-512: 43-44 tok/s on i5 laptop, fwht_128 = 0.06 ms/tok)
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm -i --steps 128 --threads 8 --lm-tiles 512 --pin-tokens 8192
# Run natively on NVIDIA CUDA GPU (RTX 4050: 144-149 tok/s tg64, 772 MiB VRAM)
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm --gpu --chat --steps 128 --lm-tiles 512 --pin-tokens 8192 --prompt "Explain what a CPU cache is in one sentence."
# Pure-C SSD document KV memory (7.25 ms load, 28x faster than cold prefill)
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm --doc dossier.txt --save-kv dossier.kvr2
./build/zllm-run qwen2.5-1.5b-h128-gptq-bp3.zllm --load-kv dossier.kvr2 --prompt "Where is Project Aegis headquartered?"
```

> **Note:** Our zero-QAT `SmoothQuant + H_128 + GPTQ bp3` converter (`scripts/export_h128_gptq_bp3.py`) converts `Qwen2.5-1.5B-Instruct` on a single RTX 4050 6 GB laptop in **6.8 minutes** (`PPL 14.04` vs BF16 `12.35`, `llama.cpp Q4_K_M 13.06`, and our earlier 67-min A100 QAT checkpoint `24.43`), with `cos = 0.9998` CPU/GPU logits parity. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#8-zero-qat-smoothquant--block-128-hadamard-h_128--gptq-bp3-v082) for full tables and honest quality notes.

## Documentation

- [Benchmarks & Charts](docs/BENCHMARKS.md) (`llama.cpp`, `vLLM`, `PyTorch`, QAT pilot)
- [Architecture & Roadmap](docs/ARCHITECTURE.md) (`KVC2`, Bit-Plane FFN, `lm_head` screening, `.zllm` v1)
- [Reproducible Benchmark Scripts](benchmarks/) (`bench_kv_prefill.py`, `bench_lm_head.py`, `bench_vllm_vs_zllm.py`)
- [Technical Report (LaTeX / Typst)](paper/)

## Contributing

Pull requests, bug reports, and hardware benchmarks are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) or post your CPU/GPU numbers in [Issue #1](https://github.com/MuhammadSadiyev/zllm/issues/1).

## License

Apache License 2.0 - see [`LICENSE`](LICENSE).
