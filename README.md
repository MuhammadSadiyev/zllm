# zLLM

![zLLM](docs/assets/cover-zllm.svg)

<div align="center">

<b>Fast local AI on CPUs, GPUs, and NVMe SSDs</b>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadSadiyev/zllm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/MuhammadSadiyev/zllm?color=brightgreen)](https://github.com/MuhammadSadiyev/zllm/releases/latest)

[Benchmarks](docs/BENCHMARKS.md) / [Architecture & Roadmap](docs/ARCHITECTURE.md) / [Technical Report](paper/zllm_tech_report.tex) / [Community Benchmarks](https://github.com/MuhammadSadiyev/zllm/issues/1)

</div>

## Description

The goal of `zLLM` is to make local AI models fast on everyday laptops, servers, and GPUs with minimal setup.

It saves compressed document memory directly on your SSD (answering questions over long files **15x to 21x faster** without re-reading them) and includes a standalone **318 KB C engine** (`zllm-run`) with its own `.zllm` single-file model format and an OpenAI-compatible local server (`zllm serve`).

## Quick start

Build the C engine and install the CLI:

```bash
git clone https://github.com/MuhammadSadiyev/zllm.git
cd zllm
make build
pip install -e ".[rag]"
```

Once installed:

```bash
# 1. Index a folder of documents once and ask questions (CPU or GPU via --ngl 99)
zllm index ./docs --out ./idx --backend llama-cpp --gguf model.gguf --ngl 99
zllm ask ./idx "Where is Project Aegis-0000 headquartered?" --ngl 99

# 2. Launch an OpenAI-compatible API server (Open WebUI, LM Studio, Continue, Python SDK)
zllm serve ./idx --ngl 99 --port 8000

# 3. Pack a Hugging Face model into a single .zllm file and run the 318 KB C binary (no Python)
zllm convert Qwen/Qwen2.5-1.5B-Instruct --out qwen2.5-1.5b.zllm
./build/zllm-run qwen2.5-1.5b.zllm --prompt "What is the capital of France?" --chat --steps 32
```

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/zllm_benchmark_race.gif" alt="1x Real-Time Benchmark Visualization: zLLM (0.27s) vs llama.cpp (5.03s)" />
      <br />
      <i>1x real-time document QA: <b>zLLM (0.27s)</b> vs llama.cpp re-prefill (5.03s)</i>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/benchmarks_v0_1.png" alt="zLLM Verified Hardware Benchmarks" />
      <br />
      <i>Verified benchmarks across NVMe KV paging, Bit-Plane FFN, and lm_head</i>
    </td>
  </tr>
</table>

## Key results

Measured on real hardware with `Qwen/Qwen2.5-1.5B-Instruct` (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full tables and scripts):

| Workload | Baseline | zLLM | Improvement |
| :--- | :--- | :--- | :--- |
| **Document QA (Intel i5 laptop CPU)** | `llama.cpp` `Q4_K_M`: `5.03 s` | **`0.27 s`** | **18.4x faster** |
| **Document QA (RTX 4050 6 GB GPU)** | `llama.cpp` CUDA: `7.82 s` | **`0.51 s`** | **15.5x faster** |
| **Long doc from disk (Tesla T4 GPU)** | `PyTorch` `1.59 s` / `vLLM` cold `8.99 s` / FP16 disk `199 MiB` | **`0.215 s`** (`30 MiB`) | **6.6x smaller**, **7.4x+ faster** |
| **Standalone C decode (Intel i5 CPU)** | `llama.cpp` `Q4_K_M`: `39.49 tok/s` (`1,065 MiB`) | **`40.96 tok/s`** (`840 MiB`) | **318 KB C binary** *(QAT weights in progress)* |

## Documentation

- [Full Benchmarks & Methodology](docs/BENCHMARKS.md) (`llama.cpp`, `vLLM`, `PyTorch`, `QAT` pilot)
- [Architecture & Roadmap](docs/ARCHITECTURE.md) (`KVC2`, 3-bit Bit-Plane FFN, `lm_head` screening, `.zllm` v1)
- [Reproducible Benchmark Scripts](benchmarks/) (`bench_kv_prefill.py`, `bench_lm_head.py`, `bench_vllm_vs_zllm.py`)
- [Technical Report (LaTeX / Typst)](paper/)

## Contributing

- Pull requests and issues are welcome.
- Share hardware results from your CPU or GPU in [Issue #1 (Community Benchmarks)](https://github.com/MuhammadSadiyev/zllm/issues/1).
- Run `pytest -v tests/test_smoke.py` (15 tests) before opening a PR.

## License

Apache License 2.0 - see [`LICENSE`](LICENSE).
