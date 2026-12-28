# zLLM — Complete Benchmark Methodology & Raw Results

<p align="center">
  <img src="assets/benchmarks_v0_1.png" alt="zLLM Verified Hardware Benchmarks" width="100%" />
</p>

## Hardware & Software Environments

> **Latest Results (`v0.9.0`):** Jump directly to [Section 9](#9-full-qwen25-family-05b--15b--3b--7b-avx2-cpu-attention-tensor-core-mmasync--llamacpp-baselines-v090) for the current `0.5B / 1.5B / 3B / 7B` standalone C/CUDA numbers and `llama.cpp b13717` (`Q3_K_M` & `Q4_K_M`) baselines. Sections 1-8 preserve the chronological benchmark log from `v0.1` through `v0.8.2`.

- **Sections 1-3 (`v0.1` AVX-512 & `O_DIRECT` KV):** Linux `6.12.117+` KVM VM, 2 vCPUs AMD EPYC 9B45 (Zen 5 `avx512_vpopcntdq`), 7.76 GiB RAM, `virtio-blk` XFS `O_DIRECT`, `gcc -O3 -march=native -fopenmp`, `libzstd 1.5.4`.
- **Sections 4, 7b, 8, 9 (Commodity Laptop):** Windows `x86_64`, Intel Core i5-13420H (8C/12T, AVX2 + VNNI), 16 GiB RAM, NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 6 GiB GDDR6), `llama.cpp b13717`.
- **Sections 5-7 (Cloud GPUs):** NVIDIA Tesla T4 (15 GiB, `sm_75`), NVIDIA A100-SXM4-40GB / 80GB (`sm_80`).

---

## 1. Experiment 3: Precomputed Quantized KV-Cache Pages vs. Raw-Text (`zstd`) RAG

- **Corpus:** 250 factual dossiers (~826.7 avg prefix tokens, ~849.7 avg full tokens) indexed by a hybrid sparse+dense entity router (`100.0%` top-1 doc retrieval, `0.178 ms` p50 latency).
- **Queries:** 100 canonical QA + 100 paraphrased QA + 50 out-of-corpus/off-topic distractors.
- **Critical Finding:** `Qwen2.5-1.5B-Instruct` exhibits **`20.88×` channel-wise Key outliers** (`|K|_max = 320.0`) plus extreme attention-sink sensitivity on tokens `0..3`. Preserving 4 BF16 attention-sink tokens + KIVI per-channel Key quantization restores full BF16 generation accuracy.

### Latency & Accuracy

| System | SSD Load + Deq / Decomp p50 | Query-Only TTFT p50 / p95 | E2E TTFT p50 / p95 | E2E Speedup | Cond. Gen Acc (Canon / Para) | Exact BF16 Match | Router-Gated Acc (Canon / Para) | Distractor Abstain% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline A (`zstd` RAG, BF16)** | 0.017 ms | — | 17,852.1 / 20,682.4 ms | 1.00× | 99.0% / 97.0% | 100.0% | 84.0% / 94.0% | 94.0% |
| **Proto C1 (`FP8-K + INT4-V`)** | 46.58 ms | 784.4 / 829.4 ms | 830.0 / 877.9 ms | 21.51× | 99.0% / 97.0% | 99.0% | 84.0% / 94.0% | 94.0% |
| **Proto C2 (`INT4-KV + zstd`, Default)** | **43.47 ms** | 788.2 / 827.4 ms | **828.8 / 875.5 ms** | **21.54×** | **98.0% / 97.0%** | **95.0%** | **84.0% / 94.0%** | **94.0%** |

### Storage Footprint & Scaling

| System | Size / Dossier (827 tok) | Compression vs. BF16 KV | Expansion vs. `zstd` Text | 10,000 Dossiers | 100,000 Dossiers |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline A (`zstd` Raw Text)** | 0.0019 MiB (`1.95 KiB`) | — | 1.0× | 0.019 GiB | 0.19 GiB |
| Unquantized BF16 KV Cache | 22.61 MiB | 1.00× | 11,840× | 220.8 GiB | 2,208.0 GiB |
| **Proto C1 (`FP8-K + INT4-V`)** | 8.790 MiB | 2.57× | 4,604× | 85.84 GiB | 858.4 GiB |
| **Proto C2 (`INT4-KV + zstd`)** | **5.183 MiB** | **4.36×** | **2,715×** | **50.61 GiB** | **506.1 GiB** |

---

## 2. Experiment 4A: Bit-Plane FFN Kernel Shootout (`M = 8,960`, `K = 1,536`)

- **Memory Pressure:** Rotated across `8` distinct matrices (`> 32 MiB` L3 cache for all formats), 40 iterations, 2 OpenMP threads.
- **Correctness:** Exact 0-bit integer equivalence verified across Scalar, `VPSHUFB LUT`, and `AND+POPCNT (VPOPCNTDQ)`.

| Kernel & Configuration | Sparsity | Schedule | Latency (ms) | Eff. BW (GB/s) | Speedup vs FP32 | Speedup vs INT8 | Est. 1.5B (tok/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline FP32 Dense** (`AVX-512 FMA`) | 0% | Static | 3.338 | 16.49 | 1.00× | 0.19× | 3.10 |
| **Baseline INT8 Dense** (`AVX-512 VNNI`) | 0% | Static | 0.647 | 21.27 | 5.16× | 1.00× | 16.00 |
| `VPSHUFB LUT` — Dense 3-Plane | 0% | Static | 0.766 | 7.02 | 4.36× | 0.84× | 13.51 |
| `VPSHUFB LUT` — Sparse 2-Phase | 85% (top-25% tiles) | Static L2 | 0.319 | 8.77 | 10.46× | 2.03× | 32.45 |
| `VPSHUFB LUT` — Sparse 2-Phase | 85% (top-25% tiles) | Dynamic Steal | 0.322 | 8.68 | 10.37× | 2.01× | 32.15 |
| `VPSHUFB LUT` — Sparse 2-Phase | 85% (top-25% tiles) | Local Top-K | 0.292 | 9.58 | 11.43× | 2.22× | 35.45 |
| `AND+POPCNT` (`VPOPCNTDQ`) — Dense 3-Plane | 0% | Static | 0.360 | 14.92 | 9.27× | 1.80× | 28.76 |
| `AND+POPCNT` (`VPOPCNTDQ`) — Sparse 2-Phase | 85% (top-25% tiles) | Static L2 | 0.273 | 10.24 | 12.23× | 2.37× | 37.92 |
| `AND+POPCNT` (`VPOPCNTDQ`) — Sparse 2-Phase | 85% (top-25% tiles) | Dynamic Steal | 0.281 | 9.95 | 11.88× | 2.30× | 36.84 |
| **`AND+POPCNT` (`VPOPCNTDQ`) — Sparse 2-Phase** | **85% (top-25% tiles)** | **Local Top-K** | **0.258** | **10.84** | **12.94×** | **2.51×** | **40.12** |

---

## 3. Experiment 4B-v2: Zero-Training `lm_head` Plane-0 Screening (`151,936 × 1,536 → FWHT 2,048`)

- **Setup:** 200 real final-layer hidden states from `Qwen/Qwen2.5-1.5B-Instruct`, `9,496` 16-row cosine-clustered tiles (intra-tile cosine `0.1263` vs. `0.1099` random). Stage-1 Plane-0 alone reads `43.76 MB` in `3.924 ms` and retains Top-1 at **98.00%** (`M = 256`) and **99.00%** (`M = 512`).
- **Outlier Note:** Final-layer hidden states exhibit a **21.14×** max/RMS outlier ratio, capping dense per-token `W8A8` at `94.50%` Top-1 while `W8A16` achieves `99.50%` dense Top-1.

| Mode | Top-1 Agree | Top-5 Recall | Top-50 KL (Mean / p95) | DRAM Read (MB) | BF16 Skipped | C Latency (ms) | Speedup vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exact BF16 `lm_head`** | 100.00% | 100.00% | 0.0000 / 0.0000 | 466.75 | 0.00% | 33.08 | 1.00× |
| **Option 1a (`INT8 W8A8`, `M = 256`)** | 93.50% | 89.90% | 0.2015 / 1.0226 | 50.08 | 89.27% | 3.91 | 8.46× |
| **Option 1a (`INT8 W8A8`, `M = 512`)** | 94.00% | 91.90% | 0.1030 / 0.4612 | 56.41 | 87.92% | 4.37 | 7.57× |
| **Option 1b (`INT8 W8A16`, `M = 256`)** | 97.50% | 92.80% | 0.1926 / 0.9763 | 50.07 | 89.27% | 4.19 | 7.90× |
| **Option 1b (`INT8 W8A16`, `M = 512`)** | **98.50%** | 95.90% | 0.0927 / 0.4250 | 56.37 | **87.92%** | 4.82 | **6.86×** |
| **Option 2 (`Exact BF16`, `M = 256`)** | **98.00%** | 93.50% | 0.1929 / 0.9758 | 56.34 | **87.93%** | 4.52 | **7.32×** |
| **Option 2 (`Exact BF16`, `M = 512`)** | **99.00%** | **96.90%** | 0.0926 / 0.4247 | 68.92 | **85.23%** | 5.40 | **6.13×** |

### Pinned Frequent-Token Cache Ablation (`v0.2` — Achieving `D_KL < 0.05` Zero-Training)

Always refining the lowest `K_pin` BPE token IDs (`0..K_pin-1`, highest-frequency bytes/punctuation/subwords) in Stage-2 alongside the dynamic top-512 Plane-0 tiles (`Qwen/Qwen2.5-1.5B-Instruct`, 200 real hidden states):

| Mode (`M = 512` + Pinned Hot Tokens) | Top-1 Agree | Top-5 Recall | Top-50 KL (Mean / p95) | DRAM Read (MB) | BF16 Skipped |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `INT8 W8A16` (no pin) | 97.50% | 95.30% | 0.0925 / 0.4202 | 56.37 | 87.92% |
| `INT8 W8A16` + `PIN1024` | 98.00% | 96.00% | 0.0762 / 0.3321 | 57.44 | 87.69% |
| `INT8 W8A16` + `PIN4096` | 98.00% | 96.70% | 0.0582 / 0.2877 | 61.42 | 86.84% |
| **`INT8 W8A16` + `PIN8192`** | **98.00%** | **97.10%** | **0.0436 / 0.2374** | **67.08** | **85.63%** |
| **`Exact BF16` + `PIN8192`** | **99.50%** | **98.70%** | **0.0434 / 0.2367** | **90.29** | **80.66%** |

---

## 4. Head-to-Head Laptop Reference: `zLLM v0.1` vs. `llama.cpp` (`Q4_K_M`, `b13717`)

Measured on a commodity AVX2 laptop (**13th Gen Intel Core i5-13420H**, 8 cores / 12 threads, AVX2 + VNNI, no AVX-512, Windows `x86_64`) using `Qwen/Qwen2.5-1.5B-Instruct` (`Q4_K_M` GGUF via official `llama.cpp b13717` `ggml-cpu-alderlake.dll` vs. `zLLM v0.1`):

### RAG Prefill TTFT (`1,181` total tokens = `1,159` doc + `22` query tokens)

| Engine / Mode | Backend & Precision | Threads | TTFT (s) | Speedup vs. `llama.cpp` `Q4_K_M` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| PyTorch Raw-Text RAG | CPU BF16 (re-prefill) | 12 | 172.75 s | 0.03× | Exact `'Sendai'` |
| **`llama.cpp` (`b13717`)** | `Q4_K_M` (`ggml-cpu-alderlake`) | 12 | **5.03 s** | 1.00× | `llama-bench` `pp1181 = 235.01 ± 7.26 tok/s` (`pp830 = 248.93 tok/s` @ 8t = `3.33 s`) |
| **`zLLM` C2 Page (PyTorch)** | `INT4-KV + zstd` (`5.12 MiB`) + PyTorch BF16 query | 12 | **1.75 s** | **2.88×** | **`70.7 ms`** page load+deq + `1,674.7 ms` PyTorch BF16 query; exact `'Sendai'` |
| **`zLLM v0.2.1` + `llama.cpp`** | `zstd` 64 KiB KV-slot page (`11.62 MiB`, `q8_0/q4_0`) + `llama-server` | 12 | **0.273 s** (`273.3 ms`) | **18.40×** | `0.23 ms` route + `38.3 ms` page/zstd + `38.4 ms` slot restore + `196.6 ms` query (22 tok); `26.5 tok/s` decode; exact `'Sendai'` |

> **Why `v0.2` targets `llama.cpp` / `ggml` integration:** Even while paying `1.67 s` of unoptimized PyTorch BF16 for the 22 query tokens, `zLLM` C2 is already **2.88× faster** than `llama.cpp` `Q4_K_M` re-prefilling (`5.03 s`) because loading + dequantizing the 1,159-token KV page takes only **`70.7 ms`**.

### Decode / FFN Reference on Intel Core i5-13420H (`AVX2`, 12 threads)

| Benchmark | Measured Latency / Throughput | Notes |
| :--- | ---: | :--- |
| `llama.cpp` (`b13717`, `Q4_K_M`, `tg32`) | **39.49 ± 2.60 tok/s** | Full end-to-end 1.5B decode (`ggml-cpu-alderlake`, 12t) |
| `zLLM` AVX2 `VPSHUFB` Dense (0% sparse) | `0.304 ms` (`34.05` est. FFN tok/s) | 1.22× vs. INT8 baseline (`0.370 ms`) |
| `zLLM` AVX2 `VPSHUFB` Sparse Local Top-K | **`0.113 ms`** (`91.61` est. FFN tok/s) | **3.27×** vs. INT8 (`0.370 ms`), **22.95×** vs. FP32 (`2.593 ms`); micro-benchmark pending QAT |

### GPU Reference on NVIDIA GeForce RTX 4050 Laptop GPU (`-ngl 99`, CUDA 12.4, `llama.cpp b13717`)

Same `Qwen/Qwen2.5-1.5B-Instruct` (`Q4_K_M`, `-ctk q8_0 -ctv q4_0 --flash-attn on`) offloaded to a 6 GiB laptop GPU:

| Document Length | `llama.cpp` CUDA Re-Prefill TTFT | `zLLM` + `llama.cpp` CUDA TTFT | GPU Speedup | `zstd` Page Size | Exact Answer |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `1,147` tokens | `2,756.5 ms` (`2.76 s`) | **`210.5 ms`** (`70.0 ms` zstd + `40.9 ms` restore + `99.6 ms` query) | **13.09×** | `11.56 MiB` | `"Sendai"` |
| `3,907` tokens | `7,818.7 ms` (`7.82 s`) | **`506.1 ms`** (`340.7 ms` zstd + `81.4 ms` restore + `84.0 ms` query) | **15.45×** | `37.88 MiB` | `"Sendai"` |

---

## 5. `vLLM 0.36.0` vs. `zLLM` C2 on Linux CUDA (`NVIDIA Tesla T4`, `O_DIRECT`)

Apples-to-apples comparison on the same **NVIDIA Tesla T4** (`14.56 GiB` VRAM, Linux `O_DIRECT` verified `true`) using **`Qwen/Qwen2.5-1.5B-Instruct` (FP16)** across 5 distinct factual dossiers (needles at start, middle, and end) and 3 context lengths (`benchmarks/bench_vllm_vs_zllm.py`):

- **Engine configs:** `vLLM 0.36.0` (`dtype=half`, CUDA graphs on, `enable_prefix_caching=True`, `max_model_len=12288`, `gpu_memory_utilization=0.85`; allocated `7.44 GiB` / **`278,528` tokens** GPU KV cache -> ~38 docs at `7.3k` tokens or ~233 docs at `1.2k` tokens before VRAM eviction) vs. `PyTorch 2.14.1+cu130` SDPA vs. uncompressed FP16 `O_DIRECT` disk paging vs. `zLLM` C2 (`O_DIRECT` read + `libzstd` + GPU INT4 dequant; `0.000000` max_abs_diff CPU/GPU parity).

| Avg Prefix Tokens | `vLLM 0.36` Cold TTFT (p50) | `PyTorch` SDPA Cold TTFT (p50) | `vLLM` Warm APC (VRAM Hit) | Raw FP16 Disk (`O_DIRECT`) | **`zLLM` C2 Disk + GPU Dequant** | Disk Footprint (FP16 -> zLLM) | Exact Match (All Modes) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1,192` | `412.8 ms` | `197.3 ms` | `81.3 ms` | `84.1 ms` | **`73.4 ms`** | `32.59` -> **`6.19 MiB`** (`5.27×`) | `5/5` |
| `3,704` | `2,574.1 ms` | `681.5 ms` | `101.8 ms` | `168.5 ms` | **`136.9 ms`** | `101.27` -> **`16.38 MiB`** (`6.18×`) | `5/5` |
| `7,292` | `8,988.6 ms` | `1,592.4 ms` | `231.0 ms` | `339.6 ms` | **`215.0 ms`** | `199.38` -> **`30.02 MiB`** (`6.64×`) | `5/5` |

### `7,292`-Token Breakdown & Hardware Caveat
- **Disk paging latency (`7,292` tokens):** Raw FP16 `O_DIRECT` read took **`239.1 ms`** (`199.38 MiB`) + `50.1 ms` H2D + `49.8 ms` GPU query = **`339.6 ms`**. `zLLM` C2 took **`16.4 ms`** `O_DIRECT` read (`30.02 MiB`, **14.6× faster disk I/O**) + `109.5 ms` CPU `libzstd` + `29.7 ms` H2D & GPU INT4 dequant + `51.1 ms` GPU query = **`215.0 ms`** (**1.58× faster** than raw FP16 disk paging while using **6.64× less storage**).
- **`sm_75` Attention Caveat:** On Tesla T4 (`sm_75`), `vLLM 0.36.0` disables FlashAttention-2 (`sm_80+` only) and falls back to `TRITON_ATTN`, making `vLLM` cold prefill slower than PyTorch SDPA (`8.99 s` vs. `1.59 s` at `7.3k`). On Ampere+ GPUs (`L4`/`A100`/`RTX 40xx`), `vLLM` cold prefill is faster than PyTorch SDPA (see Section 5b below), so the conservative T4 cold-prefill speedup reference is **2.69×–7.41×** (vs. PyTorch SDPA) alongside **5.62×–41.81×** vs. `vLLM 0.36.0` on T4.

### 5b. `vLLM 0.36.0` (FlashAttention-2) vs. `zLLM` C2 on `NVIDIA A100-SXM4-40GB` (`O_DIRECT`)

Same reproducible script (`benchmarks/bench_vllm_vs_zllm.py`, `Qwen/Qwen2.5-1.5B-Instruct` FP16, `O_DIRECT = true`, `5/5` exact match across all modes) on an **NVIDIA A100-SXM4-40GB** (`sm_80`, FlashAttention-2 enabled, `1,091,584`-token GPU KV cache):

| Avg Prefix Tokens | `vLLM 0.36` Cold (FA2) | `PyTorch` SDPA Cold | `vLLM` Warm APC | Raw FP16 Disk (`O_DIRECT`) | **`zLLM` C2 Disk + GPU Dequant** | Disk Footprint (FP16 -> zLLM) | Exact Match |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1,192` | `32.4 ms` | `44.1 ms` | `15.5 ms` | `92.1 ms` | **`77.3 ms`** | `32.59` -> **`6.19 MiB`** (`5.27×`) | `5/5` |
| `3,704` | `69.2 ms` | `85.1 ms` | `22.6 ms` | `218.9 ms` | **`116.8 ms`** | `101.27` -> **`16.36 MiB`** (`6.19×`) | `5/5` |
| `7,292` | `142.2 ms` | `176.9 ms` | `33.7 ms` | `266.5 ms` | **`180.9 ms`** | `199.38` -> **`30.05 MiB`** (`6.63×`) | `5/5` |

- **A100 Profiling Takeaway (`7,292` tokens):** `zLLM` C2 is **1.47× faster** than raw FP16 disk paging (`180.9 ms` vs. `266.5 ms`) with **6.63× smaller storage** and **10.9× faster disk I/O** (`16.1 ms` vs. `175.8 ms`). However, **`106.1 ms` (`58.6%`)** of `zLLM` C2 TTFT is single-threaded CPU `zstd` decompression; the remaining `disk_read (16.1 ms) + H2D & GPU INT4 dequant (17.9 ms) + GPU query (42.3 ms)` totals only **`76.3 ms`** (`1.86×` faster than A100 `vLLM` FlashAttention-2 cold prefill `142.2 ms`). Adding an LZ4 / raw packed INT4 mode to eliminate the CPU `zstd` bottleneck is tracked for the next release.

---

## 6. 3-Plane Bit-Plane FFN QAT Pilot (`Qwen/Qwen2.5-1.5B-Instruct`, 2× Tesla T4)

First end-to-end Quantization-Aware Training (QAT) pilot using `python/zllm/qat.py` (`BitPlaneLinear`, exact 3-plane dyadic levels `{-7, -5, -3, -1, +1, +3, +5, +7} * scale`, `3.125 bits/weight`) with frozen FP16 Teacher KL-divergence distillation (`KL(T=2.0) + 0.2 * CE`) on streaming `HuggingFaceFW/fineweb-edu` and held-out `Salesforce/wikitext` (`wikitext-2-raw-v1` test, 32,768 tokens) + 3-dossier RAG QA (`275.5 min` total on 2× NVIDIA Tesla T4):

| Stage | Steps | WikiText-2 PPL (↓) | RAG Factual QA | Training Loss | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FP16 Teacher Baseline** | 0 | **12.33** | 66.7% (2/3)* | — | *3rd answer was `"$275 million"` vs substring `"275m"` |
| **0-step PTQ (Dense 3-Plane, T4 FP16)** | 0 | 1,583.48 | 0.0% (0/3) | — | Uncalibrated 3-bit collapses to gibberish |
| **0-step PTQ (Sparse Top-25%)** | 0 | 1,911,518.96 | 0.0% (0/3) | — | Uncalibrated 2-phase sparse collapses |
| **Phase 1 QAT — Dense 3-Plane (`keep=1.0`)** | **250** | **44.36** (**35.7× ↓**) | **66.7% (2/3)** | `9.93 -> 1.94` | Restores fluent English + exact RAG (`"Sendai"`, `"Dr. Kenji Sato"`) in ~1M tokens |
| **Phase 2 QAT — Sparse Top-25% (`keep=0.25`)** | 350 | 197.79 (**9,664× ↓**) | 0.0% (0/3) | `8.77 -> 3.28` | Restores grammatical prose; needs larger token budget (50M–500M tok) for full factual accuracy |

> **Key Takeaway:** Dense 3-plane Bit-Plane FFN recovers rapidly (`1,583 -> 44.36` PPL and `2/3` exact RAG match after just 250 steps / ~1M tokens, with loss still steeply decreasing).

---

## 7. A100 1,000-Step Dense 3-Plane QAT & Standalone C Engine (`zllm-run v0.7.2`)

Scaling `benchmarks/train_qat_dense3.py` to **1,000 steps (`4.10M` tokens, `AdamW-fused`, BF16, `41.37 min` on 1× NVIDIA A100-SXM4-40GB)** and exporting directly to `.zllm` v1:

| Checkpoint | Tokens Seen | WikiText-2 PPL (↓) | RAG Factual QA | Math QA | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16 Teacher** | 0 | **12.343** | 66.7% (2/3) | 100.0% (2/2) | Reference |
| **0-step PTQ (Dense 3-Plane, A100 BF16)** | 0 | 1,550.143 | 0.0% (0/3) | 0.0% (0/2) | Uncalibrated |
| **Step 300** | 1.23M | 50.709 | 0.0% (0/3) | 0.0% (0/2) | Loss `10.17 -> 3.46` |
| **Step 600** | 2.46M | 43.523 | 0.0% (0/3) | 0.0% (0/2) | Exported `839.72 MiB` |
| **Step 1,000** | **4.10M** | **30.057** (**51.6× ↓**) | **66.7% (2/3)** | **50.0% (1/2)** | First 3-bit Math solve (`150km`) + `"Sendai"`, `"Dr. Kenji Sato"` |
| **Step 3,000 (A100-80GB, `66.8 min`)** | **12.29M** | **24.201** (**64.1× ↓**) | **66.7% (2/3)** | **50.0% (1/2)** | Published on Hugging Face: [`xabarquti/Qwen2.5-1.5B-Instruct-zLLM`](https://huggingface.co/xabarquti/Qwen2.5-1.5B-Instruct-zLLM) (`775.22 MiB`, solves `60*2.5=150 km` & explains CPU cache cleanly on RTX 4050) |

### Live End-to-End CPU Decode (`zllm-run.exe v0.7.2` vs. `llama.cpp b13717`, Intel Core i5-13420H)

Repacking Attention projections (`Q/K/V/O`) to group-32 `INT4` (`scripts/repack_attn_int4.py`) with `FP16` active KV cache, true 256-bit AVX2 `VPSHUFB` Fused SwiGLU Bit-Plane FFN, and Plane-0 `lm_head` screening (`--lm-tiles 256 --pin-tokens 4096`):

| Engine (`Qwen2.5-1.5B-Instruct`, CPU) | Model Size | End-to-End Decode | Per-Token Breakdown | Live C Output (`"What is the capital of France?"`) |
| :--- | ---: | ---: | :--- | :--- |
| `llama.cpp b13717` (`Q4_K_M`, 12t CPU) | `1,065 MiB` | `39.49 ± 2.60 tok/s` | `ggml-cpu-alderlake` | Coherent FP16-grade |
| **`zLLM` `zllm-run.exe` (CPU, Dense `keep=1.00`, 8t)** | **`775.22 MiB`** | **`49.31 tok/s`** (**+24.9%**) | `attn 6.31 ms` + `ffn 12.16 ms` + `lm_head 1.79 ms` (`20.26 ms/tok`, `mmap 19.28 ms`) | `"The capital of France is Paris. It was founded in..."` (clean `<\|im_end\|>` stop) |
| `llama.cpp b13717` (`Q4_K_M`, RTX 4050 CUDA) | `1,065 MiB` VRAM | `144.56 ± 1.43 tok/s` | `ggml-cuda.dll` (`tg64`) | Coherent FP16-grade |
| **`zLLM` `zllm-run.exe --gpu` (RTX 4050 CUDA `sm_89`)** | **`771.1 MiB` VRAM** | **`151.06 tok/s`** (**+4.5%**) | CUDA Graphs + Shared-mem 256t Bit-Plane FFN + Fused QKV INT4 + Register Online-Softmax GQA + 256t GPU Plane-0 `lm_head` (`prefill 175.84 tok/s`, zero CUDA SDK/MSVC) | `"The capital of France is Paris. It was founded in 1254..."` |

> **Honest Quality Note:** At 3,000 QAT steps (`12.29M` tokens on A100-80GB, `PPL 24.20` in PyTorch / `24.43` unpacked `.zllm`), the standalone C/CUDA binary produces coherent English, solves simple arithmetic (`60 km/h * 2.5 h = 150 km`), and extracts facts in RAG (`66.7%`), but still trails full FP16/Q4_K_M on WikiText-2 PPL (`24.43` vs `12.35`). This motivated our zero-QAT `SmoothQuant + H_128 + GPTQ` pipeline below, which drops `.zllm` PPL from `24.43` to **`14.04`** in `6.8 minutes` on a single RTX 4050.

---

## 8. Zero-QAT SmoothQuant + Block-128 Hadamard (`H_128`) + GPTQ `bp3` (`v0.8.2`)

Our 3-plane dyadic Bit-Plane grid `{-7, -5, -3, -1, +1, +3, +5, +7} * scale_fp16` (`group_size=128`, `3.125 bits/weight`) has no `0` level and no zero-point, so plain GPTQ stalls at `PPL 62.05` on `Qwen2.5-1.5B-Instruct` due to FFN channel outliers. Folding diagonal SmoothQuant scaling (`post_attention_layernorm <-> gate/up`, `up_proj <-> down_proj`) offline and applying a Block-128 Walsh-Hadamard rotation (`H_128`, with `1/sqrt(128)` folded offline into `bp3_scales` and pure add/sub 7-stage `fwht_128` online) eliminates outlier clipping and fixes CPU `int8_g128` activation collapse (`scripts/export_h128_gptq_bp3.py`, **`406.2 s` / `6.8 min`** on 1x RTX 4050 6 GB, **`1.38 GiB`** peak VRAM, **0 QAT**).

### Apples-to-Apples WikiText-2 PPL (`Qwen/Qwen2.5-1.5B-Instruct`, `64 x 512`, `ctx=512`, `stride=512`)

| Model | File Size | WikiText-2 PPL (↓) | ΔPPL (vs BF16) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Original `Qwen2.5-1.5B-Instruct` (BF16) | `3,090 MiB` | **12.3480** | `0.0000` | Reference baseline |
| `llama.cpp Q4_K_M` (GGUF) | `1,065 MiB` | **13.0649** | `+0.7169` | Standard 4-bit GGUF |
| Old A100 QAT `s3000` (`.zllm` unpacked) | `775.22 MiB` | `24.4251` | `+12.0771` | 66.8 min on A100-80GB (`12.29M` tok) |
| Plain GPTQ `bp3` (`.zllm` unpacked, no `H_128`/AWQ) | `775.22 MiB` | `62.0517` | `+49.7037` | Fails GO/NO-GO due to `0`-free grid outliers |
| **`SmoothQuant + H_128 + GPTQ bp3` (Real `.zllm`, GPU FP act)** | **`775.22 MiB`** | **`14.0437`** | **`+1.6957`** | **0 QAT, 6.8 min on RTX 4050** (`10.4` PPL better than A100 QAT) |
| **`SmoothQuant + H_128 + GPTQ bp3` (Real `.zllm`, CPU `int8_g128` act)** | **`775.22 MiB`** | **`14.0433`** | **`+1.6953`** | CPU `int8_g128` collapse completely eliminated (`-0.0004` diff) |

### 1-Step Logits Parity & Live Decode Speed (`qwen2.5-1.5b-h128-gptq-bp3.zllm`)

- **1-Step Logits Parity (`"What is 2+2?"`, `V = 151,936`):**
  - `zllm-run --gpu` vs PyTorch: `max_abs_diff = 0.4425`, `mean_abs_diff = 0.0651`, **`cos = 0.999621`**, `Top-1 = 17 vs 17`
  - `zllm-run` CPU vs PyTorch: `max_abs_diff = 0.5290`, `mean_abs_diff = 0.0837`, **`cos = 0.999370`**, `Top-1 = 17 vs 17`
  - `zllm-run --gpu` vs CPU: `max_abs_diff = 0.3072`, `mean_abs_diff = 0.0521`, **`cos = 0.999769`**, `Top-1 = 17 vs 17`
- **OPT-V2 CUDA Kernel Profile (RTX 4050 `sm_89`, `0 B` local-memory spilling across all 10 kernels):**
  - Vectorized 32-bit coalesced `u32` + `float4` INT4 Attention (`Attn QKV+O: 1.674 -> 1.094 ms/tok`), 64-thread `u32` Bit-Plane FFN (`FFN gate+up: 2.628 -> 2.225 ms/tok`, **`135.3 GB/s`** = `87%` of RTX 4050 GDDR6 peak), 2x Split-K `down_proj` (`1.724 -> 1.460 ms/tok`), and 4-warp FlashDecoding online-softmax GQA (`1.627 -> 1.360 ms/tok`).
  - End-to-end effective GDDR6 bandwidth (`~590 MB/tok`): **`112.0 GB/s`** mean (`189.8 tok/s`) / **`116.3 GB/s`** peak (`197.2 tok/s`).
- **Live Throughput (Intel Core i5-13420H + NVIDIA RTX 4050 6 GB, 5 runs on GPU):**

| Backend & `lm_head` Setting | `tg64` Decode | `tg128` Decode | `fwht_128` Overhead | Memory |
| :--- | ---: | ---: | ---: | ---: |
| `llama.cpp b13717 Q4_K_M` (CPU 12t) | `39.49 ± 2.60 tok/s` | — | — | `1,065 MiB` |
| **`zllm-run` CPU 8t (`lm=256, pin=4096`)** | — | **`44.31 tok/s`** | **`0.06 ms/tok`** (`0.27%`) | **`775.2 MiB`** |
| **`zllm-run` CPU 8t (`lm=512, pin=8192`, `D_KL=0.0436`)** | — | **`43.14 tok/s`** (84 tok) | **`0.06 ms/tok`** (`0.26%`) | **`775.2 MiB`** |
| `llama.cpp b13717 Q4_K_M` (RTX 4050 CUDA) | `144.56 ± 1.43 tok/s` | — | — | `1,065 MiB` VRAM |
| **`zllm-run --gpu` OPT-V2 (`lm=256, pin=4096`, 5 runs)** | **`182.23 ± 5.38 tok/s`** (`188.8` peak) | **`185.32 tok/s`** | `~0.00 ms/tok` | **`772.2 MiB` VRAM** |
| **`zllm-run --gpu` OPT-V2 (`lm=512, pin=8192`, 5 runs)** | **`189.81 ± 4.59 tok/s`** (**`197.2` peak**, **+31.3%**) | **`189.48 tok/s`** | `~0.00 ms/tok` | **`772.2 MiB` VRAM** |

> **Honest Quality Note:** On `qwen2.5-1.5b-h128-gptq-bp3.zllm` (`PPL 14.04`), prose, Python code snippets, and 3-bullet technical summaries are fluent with clean `<|im_end|>` stops and exact CPU/GPU parity. On delicate multi-step reasoning traps like the Bat-and-Ball word problem, 3.125-bit quantization on a 1.5B model can still slip relative to BF16 (`$0.30` vs BF16 `$0.05`). Scaling to 3B (`PPL 12.46`) and 7B (`PPL 10.23`) eliminates this slip cleanly (both solve Bat-and-Ball to `$0.05` step-by-step).

---

## 9. Full `Qwen2.5` Family (`0.5B / 1.5B / 3B / 7B`), AVX2 CPU Attention, Tensor Core `mma.sync` & `llama.cpp` Baselines (`v0.9.0`)

### 9a. Zero-QAT `SmoothQuant + H_128 + GPTQ bp3` Scaling (`RTX 4050 6 GB`)

All four models were exported directly from Hugging Face `safetensors` shards on a single 6 GB laptop RTX 4050 (`scripts/export_h128_gptq_bp3.py`, zero QAT, layer-by-layer streaming, GPTQ calibrated on `64 x 512` WikiText-2 `train`) and verified on the **real unpacked `.zllm` binary** (exact `lm_head` in PyTorch) using identical non-overlapping `64 x 512` WikiText-2 `test` windows:

| Model | `.zllm` Size | Convert Time (RTX 4050) | Peak VRAM | BF16 PPL (`64x512`) | Real `.zllm` PPL (GPU FP) | Real `.zllm` PPL (CPU `int8_g128`) | ΔPPL (vs BF16) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen2.5-0.5B-Instruct`** *(Draft)* | `296.38 MiB` | `162.1 s` (`2.7 min`) | `0.44 GiB` | `18.7527` | - | - | *(Draft model)* |
| **`Qwen2.5-1.5B-Instruct`** | `775.22 MiB` | `406.2 s` (`6.8 min`) | `1.38 GiB` | `12.3480` | **`14.0437`** | **`14.0433`** | **`+1.6957`** |
| **`Qwen2.5-3B-Instruct`** | `1,436.09 MiB` | `728.1 s` (`12.1 min`) | `2.18 GiB` | `11.1407` | **`12.4566`** | **`12.4553`** | **`+1.3159`** |
| **`Qwen2.5-7B-Instruct`** *(untied)* | `3,687.08 MiB` | `810.5 s` (`13.5 min`) | `4.09 GiB` | `9.4917` | **`10.2383`** | **`10.2320`** | **`+0.7466`** |

### 9b. AVX2 CPU `int4_g32` Attention Optimization (`csrc/zllm_runtime.c`)

Replacing scalar group-32 activation quantization and 3 separate Q/K/V OpenMP regions with AVX2 `quant_act_g32_avx2`, 4-row `_mm256_maddubs_epi16` + F16C `_mm_cvtph_ps`, and fused single-region QKV (`1-step` CPU logits parity `cos = 0.999403`, `Top-1 = 17 vs 17`):

- **`1.5B` CPU `12t` (`i5-13420H`):** `attn` dropped from `7.19 ms` to **`5.13 - 5.19 ms`** (`-27.8%`), pushing decode to **`50.43 tok/s`** (`lm=512/pin=8192`) and **`51.15 tok/s`** (`lm=256/pin=4096`), **`+10.8%` faster than `llama.cpp Q3_K_M` (`46.17 tok/s`)** and **`+27.7%` to `+29.5%` faster than `Q4_K_M` (`39.49 tok/s`)**.
- **`3B` CPU `12t` (`lm=512/pin=8192`):** **`25.09 tok/s`** (`-10.0%` vs `llama.cpp Q3_K_M 27.89 tok/s`, `+15.0%` vs `Q4_K_M 21.83 tok/s`).
- **`7B` CPU `12t` (`lm=512/pin=8192`):** **`15.22 tok/s`** (`+32.2%` vs `llama.cpp Q3_K_M 11.51 tok/s`, `+69.7%` vs `Q4_K_M 8.97 tok/s`).

### 9c. Tensor Core `mma.sync.aligned.m16n8k16` Batch-Verify & Chunk-8 Prefill (`csrc/zllm_cuda.h`)

Dequantizing `bp3`, `int4_g32`, and `lm_head` Plane-0 weights once per tile via pure register-ALU `pack_f16x2` (`0 B` local-memory spill across all 16 CUDA kernels on `sm_89`) and executing `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`:

| `3B` `verify (B=5)` Kernel (`graph_off`) | Before (`ms/step`) | Tensor Core `mma.sync` (`ms/step`) | Speedup |
| :--- | ---: | ---: | ---: |
| `FFN gate+up+SwiGLU (bp3)` | `14.526 ms` | **`5.856 ms`** | **2.48x** |
| `FFN down_proj (bp3)` | `12.172 ms` | **`3.430 ms`** | **3.55x** |
| `lm_head (B x Plane0 + Stage2)` | `4.838 ms` | **`1.689 ms`** | **2.86x** |
| `Attn QKV + O_proj (int4_g32)` | `4.593 ms` | **`2.458 ms`** | **1.87x** |
| `RoPE + KV + GQA + RMSNorm + FWHT` | `1.810 ms` | **`1.553 ms`** | `1.17x` |
| **Total (`graph_off` / `graph_on`)** | **`37.94 ms`** | **`14.99 ms`** (`14.39 - 14.69 ms` graph_on) | **2.58x** |

- **Chunk-8 Tensor Core Prefill speedup (`3.0x - 4.0x`):** `1.5B` jumped to **`653 - 863 tok/s`**, `3B` to **`356 - 456 tok/s`**, and `7B` to **`158 - 203 tok/s`**.
- **Lossless Speculative Decoding (`--draft qwen2.5-0.5b-h128-gptq-bp3.zllm`, `temp=0.0`):** **`18/18` (`100%`) `EXACT=True`** token-for-token parity across `1.5B`, `3B`, and `7B` on P1 (Bat & Ball, 256 tok), P2 (Palindrome Python, 128 tok), and P3 (AVX-512 3 bullets, 128 tok).

### 9d. Head-to-Head Speed: `zLLM` vs. `llama.cpp b13717` (`i5-13420H` + `RTX 4050 6 GB`)

All `llama.cpp` models (including `7B-Q4_K_M`, `4,466 MiB`) fit fully on GPU (`-ngl 99`) via `llama-bench.exe -p 0 -n 64 -r 3`. Note that `llama.cpp` evaluates the exact full `lm_head`, whereas `zLLM` uses Plane-0 screening (`lm=512/pin=8192`, `98.0%` Top-1 agree, `D_KL = 0.0436`), and `llama.cpp` speculative decoding was not measured here:

| Model | Engine / Format | File Size | GPU `tg64` (Base) | GPU `Spec` (`+0.5B`, bit-exact) | CPU `12t` `tg64` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **1.5B** | **`zLLM` `bp3+H128`** | **`775.2 MiB`** | **`189.8 tok/s`** | `130.6 - 206.6 tok/s` (`K=3`) | **`50.4 - 51.2 tok/s`** |
| **1.5B** | `llama.cpp` `Q3_K_M` | `786.0 MiB` | `163.9 tok/s` | *not measured* | `46.2 tok/s` |
| **1.5B** | `llama.cpp` `Q4_K_M` | `1,065.0 MiB` | `144.6 tok/s` | *not measured* | `39.5 tok/s` |
| **3B** | **`zLLM` `bp3+H128`** | **`1,436.1 MiB`** | **`105.8 tok/s`** | **`98.6 - 140.4 tok/s`** (`K=4`) | `25.1 tok/s` |
| **3B** | `llama.cpp` `Q3_K_M` | `1,516.8 MiB` | `97.4 tok/s` | *not measured* | **`27.9 tok/s`** |
| **3B** | `llama.cpp` `Q4_K_M` | `2,007.4 MiB` | `82.8 tok/s` | *not measured* | `21.8 tok/s` |
| **7B** | **`zLLM` `bp3+H128`** | **`3,687.1 MiB`** | **`50.7 tok/s`** | **`64.8 - 102.5 tok/s`** (`K=5`, `3.99 GiB` VRAM) | **`15.2 tok/s`** |
| **7B** | `llama.cpp` `Q3_K_M` | `3,632.0 MiB` | `47.1 tok/s` | *not measured* | `11.5 tok/s` |
| **7B** | `llama.cpp` `Q4_K_M` | `4,466.1 MiB` | `36.6 tok/s` | *not measured* | `9.0 tok/s` |

### 9e. Separate `llama-perplexity` Reference (`strided -c 512 --chunks 64`) & `7B` Live Prompt Summary

Because `llama-perplexity.exe -c 512 --chunks 64` evaluates overlapping strided windows (giving each evaluated token 256+ tokens of prior context, unlike the non-overlapping `64 x 512` windows in Section 9a), its raw WikiText-2 PPL values are reported separately here for transparency:

| `llama.cpp` GGUF (`bartowski` / `Qwen`) | Strided WikiText-2 PPL (`-c 512 --chunks 64`) |
| :--- | ---: |
| `Qwen2.5-1.5B-Instruct-Q3_K_M` | `10.8070` |
| `Qwen2.5-3B-Instruct-Q3_K_M` / `Q4_K_M` | `12.9003` / `8.9377` |
| `Qwen2.5-7B-Instruct-Q3_K_M` / `Q4_K_M` | `7.6572` / `7.3726` |

- **`Qwen2.5-7B-Instruct-zLLM` (`PPL 10.23`, `3,687 MiB`) live generation check (`temp=0.0`, RTX 4050):**
  - **P1 (Bat & Ball):** Sets up `x + (x + 1) = 1.10 -> 2x = 0.10 -> x = 0.05` (`$0.05`, 5 cents); `Base 50.68 tok/s` -> `Spec K=5` **`102.49 tok/s`** (`avg_accept = 3.31/5`, `EXACT=True`).
  - **P2 (Palindrome Python):** Clean `O(n^2)` time / `O(1)` space `"Expand Around Center"` function; `Base 50.83 tok/s` -> `Spec K=5` **`73.63 tok/s`** (`avg_accept = 1.95/5`, `EXACT=True`).
  - **P3 (AVX-512 VPOPCNTDQ):** 3 concise, accurate bullets (*Parallelism*, *Instruction Efficiency*, *Memory Access Patterns*); `Base 50.07 tok/s` -> `Spec K=5` **`64.81 tok/s`** (`avg_accept = 1.62/5`, `EXACT=True`).
