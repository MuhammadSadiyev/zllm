# zLLM Architecture & Roadmap

This document explains how zLLM's core components work under the hood and tracks current limitations and roadmap milestones.

---

## Core Components

### 1. Compressed Document Memory on SSD (`KVC2`)
- **Files:** `python/zllm/kv_codec.py`, `python/zllm/nvme_store.py`, `python/zllm/kv_compose.py`
- **Problem:** Standard RAG pipelines store raw text and re-run full transformer prefill on every query. Naive per-token INT4 KV quantization breaks models like `Qwen2.5-1.5B-Instruct` due to `20.88x` channel-wise Key outliers and attention sinks on tokens `0..3`.
- **Solution:** `KVC2` stores per-channel asymmetric INT4 Keys, per-token group-128 INT4 Values, and exact BF16 attention sinks (`0..3`), compressed with `zstd` (level 3) into 64 KiB-aligned NVMe pages read via Linux `O_DIRECT`.
- **GPU Decode & Multi-Doc Composition:** `decode_kv_c2_device()` transfers the compact decompressed payload (~4x smaller than FP16) in one H2D copy and dequantizes directly on GPU (`0.000000` bit parity vs CPU). `compose_kv_pages()` combines `k > 1` independent document pages using exact abelian RoPE shifting (`R(delta) @ R(p) = R(p + delta)`).

### 2. 3-Bit Bit-Plane FFN (`VPOPCNTDQ` / `VPSHUFB`)
- **Files:** `csrc/bitplane_ffn.c`, `csrc/zllm_runtime.c`, `python/zllm/qat.py`
- **Layout:** Weights are packed into 3 separate 1-bit planes (`Plane 0` = sign, `Planes 1-2` = dyadic refinement, group-128 FP16 scales, 64-byte aligned 16-row tiles, `3.125 bits/weight`).
- **SIMD Execution:** Uses AVX-512 `VPOPCNTDQ` (`AND+POPCNT`) on Zen 5 / AVX-512 CPUs and AVX2 `VPSHUFB` lookup tables on AVX2 laptops, with optional 2-phase tile-sparse routing (`--keep-ratio 0.25`).

### 3. Zero-Training `lm_head` Plane-0 Screening
- **Files:** `csrc/lm_head_screen.c`, `python/zllm/lm_head.py`, `csrc/zllm_runtime.c`
- **Method:** Stage 1 scans 1-bit sign planes across all `V / 16` vocabulary tiles (`~32 MiB` vs `466.75 MiB` FP16). Stage 2 refines only the top-`M` tiles plus pinned frequent BPE tokens (`0..8191`) using outlier-safe `INT8 W8A16` or exact `FP16`/`BF16`, skipping `85.6%` of DRAM reads with `D_KL = 0.0436` (`< 0.05`) and zero training.

### 4. Single-File `.zllm` v1 Format & Standalone C Engine (`zllm-run`)
- **Files:** `python/zllm/zllm_format.py`, `csrc/zllm_runtime.c`
- **Format:** 32-byte `ZLLM` header + JSON manifest + embedded `tokenizer.json` and compact binary BPE vocab tables + 64-byte aligned tensor blob (`mmap` ready). Packs `Qwen2.5-1.5B-Instruct` into **`839.72 MiB`** (`3.51x` smaller than FP16, `225 MiB` smaller than GGUF `Q4_K_M`).
- **Runtime:** `build/zllm-run` (`318 KB`, C11 + OpenMP, zero external dependencies) reaches **`40.96 tok/s`** end-to-end 1.5B CPU decode on Intel Core i5-13420H.

---

## Status & Roadmap (`v0.7` -> `v1.0`)

- [x] `KVC2` NVMe `O_DIRECT` paging + `sha256` caching + `--max-cache-gb` LRU eviction
- [x] GPU-accelerated `KVC2` decode (`decode_kv_c2_device`) + `vLLM` comparison on Tesla T4
- [x] Persistent OpenAI-compatible HTTP server (`zllm serve`, JSON + SSE streaming)
- [x] Multi-document (`k > 1`) RoPE-shifted KV composition (`--top-k`)
- [x] Single-file `.zllm` v1 `mmap` format (`zllm convert` / `zllm inspect`)
- [x] Standalone 318 KB C engine (`build/zllm-run`, AVX-512 / AVX2 + `lm_head` screening + embedded BPE)
- [ ] **3-Bit QAT Weights:** Initial 250-step pilot cut 3-bit WikiText-2 PPL **35.7x** (`1,583 -> 44.36`) and restored factual RAG QA (`"Sendai"`, `"Dr. Kenji Sato"`). Scaling QAT to match FP16/Q4_K_M perplexity (`~13`) and publishing ready-to-run `.zllm` weights on Hugging Face.
- [ ] **Native C Backends:** Apple Silicon (`ARM NEON` + `Metal`), native CUDA kernels in `zllm-run`, direct `KVC2` NVMe loading in C, and `Llama-3 / Gemma / Mistral` architecture support.
