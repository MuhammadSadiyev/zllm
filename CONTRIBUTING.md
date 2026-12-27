# Contributing to zLLM

Thank you for your interest in contributing to `zLLM`.

## Development setup

```bash
git clone https://github.com/MuhammadSadiyev/zllm.git
cd zllm
make build
pip install -e ".[rag]"
pytest -v tests/test_smoke.py
```

All 15 smoke tests (C kernel bit-equivalence, KV codec, `O_DIRECT` store, OpenAI server, RoPE multi-doc composition, `.zllm` v1 `mmap` format, and `build/zllm-run`) should pass before opening a pull request.

## Where help is most useful

- **Hardware benchmarks:** Run `./benchmarks/run_all.sh` or `benchmarks/bench_vllm_vs_zllm.py` on your CPU/GPU and post results in [Issue #1](https://github.com/MuhammadSadiyev/zllm/issues/1).
- **Native C backends (`csrc/zllm_runtime.c`):** Apple Silicon (`ARM NEON` / `Metal`), native CUDA kernels, and direct `KVC2` NVMe loading in C.
- **Model architectures:** Adding converter and runtime support for Llama-3, Gemma, and Mistral in `python/zllm/zllm_format.py` and `csrc/zllm_runtime.c`.
- **QAT calibration:** Scaling 3-plane Bit-Plane FFN QAT (`python/zllm/qat.py`) and publishing calibrated `.zllm` weights.

## Code style

- Keep C kernels warning-free under `gcc -O3 -Wall -Wextra` on both Linux and Windows (MinGW).
- Keep Python modules dependency-light and add a unit test in `tests/test_smoke.py` for any new format or API feature.
