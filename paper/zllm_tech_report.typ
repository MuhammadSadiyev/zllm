#set page(
  paper: "us-letter",
  margin: (x: 0.72in, y: 0.75in),
  numbering: "1",
  number-align: center,
)
#set text(font: ("Times New Roman", "Georgia", "DejaVu Serif"), size: 9.8pt, lang: "en")
#set par(justify: true, leading: 0.56em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.8em, weak: true)
  text(size: 11.5pt, weight: "bold", it)
  v(0.35em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.55em, weak: true)
  text(size: 10.2pt, weight: "bold", it)
  v(0.25em, weak: true)
}
#show raw: set text(font: ("Consolas", "DejaVu Sans Mono"), size: 8.6pt)

// Title block (full width)
#align(center)[
  #text(size: 15.5pt, weight: "bold")[
    zLLM: Hardware-Native CPU and NVMe Acceleration Primitives\
    for Local LLM Inference
  ]
  #v(0.6em)
  #text(size: 10.5pt)[Mukhammad Sadiev] \
  #text(size: 9pt, fill: rgb("#1d4ed8"))[`https://github.com/MuhammadSadiyev/zllm`] \
  #text(size: 9pt, fill: rgb("#475569"))[December 2026 — Open-Source Technical Report (Apache-2.0)]
]

#v(0.5em)
#block(
  fill: rgb("#f8fafc"),
  stroke: 0.6pt + rgb("#cbd5e1"),
  inset: 9pt,
  radius: 4pt,
  width: 100%,
)[
  #align(center)[#text(weight: "bold", size: 9.8pt)[Abstract]]
  #v(0.25em)
  #set text(size: 9.1pt)
  Deploying large language models (LLMs) on commodity CPU-only hardware is constrained by three distinct bottlenecks: repeated document prefill latency in retrieval-augmented generation (RAG), memory-bandwidth-bound feed-forward network (FFN) decode, and large-vocabulary output projections (`lm_head`). We present *zLLM*, an open-source (Apache-2.0) C (AVX-512/AVX2 + OpenMP) and Python systems engine implementing three hardware-native primitives validated on `Qwen/Qwen2.5-1.5B-Instruct` (BF16) across an AMD EPYC 9B45 (Zen 5, 2 vCPUs, Linux `O_DIRECT`) server and an Intel Core i5-13420H (AVX2, 12 threads) laptop. First, precomputed 64 KiB-aligned `INT4-KV + zstd` NVMe pages combining KIVI-style per-channel Key quantization with 4 exact BF16 attention-sink tokens deliver a *21.54x* end-to-end RAG TTFT speedup (17,852.1 ms to 828.8 ms p50) with *97.0%* paraphrase QA accuracy (0.0 pp drop vs. BF16) at 5.183 MiB/dossier; on an Intel i5 laptop, the same page codec loads a 1,159-token KV page in 70.7 ms (1.75 s total TTFT vs. 5.03 s for `llama.cpp` `Q4_K_M` re-prefilling). Second, a 3-plane dyadic bit-plane FFN GEMV kernel (`AND+POPCNT` via AVX-512 `VPOPCNTDQ`) with Per-Core Local Top-K achieves 0.360 ms dense (*1.80x* vs. VNNI INT8) and 0.258 ms at 85% tile sparsity (*2.51x* vs. VNNI INT8, *12.94x* vs. FP32 FMA), while automatically falling back to `VPSHUFB` LUT on AVX2 laptops (0.113 ms, *3.27x* vs. INT8). Third, zero-training two-stage `lm_head` screening (randomized FWHT 1536 -> 2048, 16-row cosine-clustered tiles, Stage-1 Plane-0 screening + Stage-2 `INT8 W8A16` refinement) cuts BF16 `lm_head` latency by *6.86x* (33.08 ms to 4.82 ms) and skips *87.92%* of DRAM traffic (466.75 MB to 56.37 MB) at *98.50%* Top-1 agreement. Adding a zero-training pinned top-8,192 BPE hot-token cache lowers mean Top-50 KL divergence from 0.0925 to *0.0436* (< 0.05) with *99.50%* Top-1 / *98.70%* Top-5 (BF16 Stage-2) while still skipping *85.63%* DRAM (`W8A16`).
]

#v(0.5em)

#figure(
  image("../docs/assets/benchmarks_v0_1.png", width: 100%),
  caption: text(size: 8.5pt)[Verified CPU + NVMe benchmarks for `zLLM` on `Qwen/Qwen2.5-1.5B-Instruct` (BF16) using AMD EPYC 9B45 (Zen 5, 2 vCPUs, AVX-512 `VPOPCNTDQ` + `VNNI` + `BF16`, Linux `O_DIRECT`).],
) <fig-overview>

#v(0.4em)

#columns(2, gutter: 14pt)[

= Introduction
While GPU-centric inference engines optimize batched throughput on high-bandwidth memory (HBM), privacy-sensitive, edge, and on-premise deployments frequently run on commodity CPU + NVMe servers or laptops without discrete GPUs. On such machines, local RAG and token generation hit three structural bottlenecks:

+ *Redundant RAG prefill:* Re-prefilling an 830-token document on a 2-vCPU server with `Qwen2.5-1.5B-Instruct` (BF16) takes 17.85 s before the first token appears; even quantized `llama.cpp` (`Q4_K_M`) takes 5.03 s on a 12-thread Intel i5 laptop for a 1,181-token document.
+ *Dense FFN decode bandwidth:* Matrix-vector products ($8960 times 1536$) dominate per-token decode latency once weights exceed L3 cache capacity.
+ *Large-vocabulary `lm_head` DRAM traffic:* Modern models use vocabularies exceeding 150,000 tokens ($151,936 times 1536$ in Qwen2.5), requiring 466.75 MB of BF16 weight reads per generated token.

Rather than proposing a monolithic replacement for `llama.cpp`, *zLLM* isolates and validates three modular, reproducible C and Python primitives targeting these exact bottlenecks, alongside a working `zllm index` / `zllm ask` CLI.

= Hardware and Evaluation Setup
All server experiments were executed on a CPU-only KVM virtual machine equipped with *2 vCPUs of AMD EPYC 9B45 (Zen 5)* (`avx2`, `fma`, `avx512f`, `avx512_vnni`, `avx512_vpopcntdq`, `avx512_bf16`), 7.76 GiB RAM, 32 MiB L3 cache, Linux `6.12.117+`, and an XFS `virtio-blk` volume accessed via Linux `O_DIRECT` with 64 KiB `posix_memalign` buffers. C kernels were compiled with `gcc -O3 -march=native -fopenmp`.

To verify portability across consumer hardware without AVX-512, we also benchmarked on a *13th Gen Intel Core i5-13420H* laptop (8 cores / 12 threads, AVX2 + VNNI, no AVX-512, Windows `x86_64`, `llvm-mingw` Clang 22.1.8) against the official `llama.cpp b13717` CPU release (`ggml-cpu-alderlake.dll`). All model evaluations use `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, $d = 1536$, $d_"ff" = 8960$, 12Q/2KV GQA, $V = 151,936$).

= NVMe KV-Cache Prefill (`INT4-KV + zstd`)

== Outlier and Attention-Sink Diagnosis
Naive per-token INT4 KV-cache quantization on `Qwen2.5-1.5B-Instruct` collapsed factual QA accuracy to ~36-41%. Tensor inspection revealed two causes:
- *Channel-wise Key outliers:* Key tensors exhibit a *20.88x* channel-wise outlier ratio ($|K|_max = 320.0$), so per-token scaling destroys dynamic range across normal channels.
- *Attention sinks:* Tokens `0..3` carry disproportionate attention mass [2]; quantizing them degrades downstream retrieval accuracy.

== 64 KiB-Aligned Page Format (Proto C1 & C2)
We pack each document's precomputed KV cache into 64 KiB-aligned binary pages read via `O_DIRECT` `pread()`:
- *Proto C1 (`FP8-K + INT4-V`):* First 4 tokens in exact BF16, mean-centered per-channel FP8 (`e4m3fn`) Keys, and per-token asymmetric group-128 INT4 Values.
- *Proto C2 (`INT4-KV + zstd`, Default):* First 4 tokens in exact BF16, KIVI-style [1] per-channel asymmetric INT4 Keys, per-token asymmetric group-128 INT4 Values, and `zstd` (level 3) compression.

== Server RAG Results (250 Dossiers, 250 Queries)
On 250 factual dossiers (~826.7 avg prefix tokens) evaluated over 100 canonical QA, 100 paraphrased QA, and 50 out-of-corpus distractor queries (hybrid router: 100.0% top-1 retrieval in 0.178 ms p50), Proto C2 cuts E2E TTFT p50 by *21.54x* with *0.0 pp* paraphrase accuracy loss and a *4.36x* storage reduction vs. BF16 KV (22.61 MiB to 5.183 MiB/dossier; 50.61 GiB for 10,000 dossiers).

#figure(
  table(
    columns: 5,
    stroke: (x: none, y: 0.5pt + rgb("#cbd5e1")),
    inset: 4pt,
    align: (left, right, right, right, right),
    text(size: 7.8pt, weight: "bold")[System],
    text(size: 7.8pt, weight: "bold")[Load p50],
    text(size: 7.8pt, weight: "bold")[E2E p50],
    text(size: 7.8pt, weight: "bold")[Speedup],
    text(size: 7.8pt, weight: "bold")[Para / MiB],
    text(size: 7.8pt)[`zstd` RAG], text(size: 7.8pt)[0.02 ms], text(size: 7.8pt)[17,852 ms], text(size: 7.8pt)[1.00x], text(size: 7.8pt)[97% / 0.002],
    text(size: 7.8pt)[Proto C1], text(size: 7.8pt)[46.58 ms], text(size: 7.8pt)[830.0 ms], text(size: 7.8pt)[21.51x], text(size: 7.8pt)[97% / 8.790],
    text(size: 7.8pt, weight: "bold")[Proto C2], text(size: 7.8pt, weight: "bold")[43.47 ms], text(size: 7.8pt, weight: "bold")[828.8 ms], text(size: 7.8pt, weight: "bold")[21.54x], text(size: 7.8pt, weight: "bold")[97% / 5.183],
  ),
  caption: text(size: 8pt)[Exp 3: RAG prefill on AMD Zen 5 (2 vCPUs, Qwen2.5-1.5B BF16).],
)

== Comparison vs. `llama.cpp` `Q4_K_M` on AVX2 Laptop
Benchmarked on the same Intel Core i5-13420H laptop (12 threads) for a 1,181-token RAG document (1,159 doc + 22 query tokens):
- *PyTorch BF16 raw-text RAG:* 172.75 s TTFT.
- *`llama.cpp b13717` (`Q4_K_M`, `pp1181`):* 235.01 ± 7.26 tok/s -> *5.03 s* TTFT (`tg32` decode: 39.49 ± 2.60 tok/s).
- *`zLLM` C2 (5.12 MiB page):* *1.75 s* TTFT (*70.7 ms* page load+deq + 1,674.7 ms PyTorch BF16 query) — *2.88x faster than `llama.cpp` `Q4_K_M`* even before `ggml` integration.

= Bit-Plane FFN Decode Kernels
We evaluate a 3-plane dyadic bit-plane-first layout for FFN GEMV ($M = 8960, K = 1536$, rotated across 8 matrices > 32 MiB L3): 16-neuron 64B-aligned tiles (560 tiles), group-128 FP16 scales (12 groups), Plane 0 (sign), and Planes 1-2 (refinement), representing $w = s (4(2p_0 - 1) + 2(2p_1 - 1) + (2p_2 - 1))$. Exact 0-bit integer equivalence across Scalar, `VPSHUFB` LUT, and `VPOPCNTDQ` is verified in automated tests.

#figure(
  table(
    columns: 4,
    stroke: (x: none, y: 0.5pt + rgb("#cbd5e1")),
    inset: 4pt,
    align: (left, right, right, right),
    text(size: 7.8pt, weight: "bold")[Kernel & Mode],
    text(size: 7.8pt, weight: "bold")[Zen 5 (2t)],
    text(size: 7.8pt, weight: "bold")[vs INT8],
    text(size: 7.8pt, weight: "bold")[i5 AVX2 (12t)],
    text(size: 7.8pt)[FP32 Dense (FMA)], text(size: 7.8pt)[3.338 ms], text(size: 7.8pt)[0.19x], text(size: 7.8pt)[2.593 ms],
    text(size: 7.8pt)[INT8 Dense (VNNI)], text(size: 7.8pt)[0.647 ms], text(size: 7.8pt)[1.00x], text(size: 7.8pt)[0.370 ms],
    text(size: 7.8pt)[`VPSHUFB` Dense], text(size: 7.8pt)[0.766 ms], text(size: 7.8pt)[0.84x], text(size: 7.8pt)[0.304 ms],
    text(size: 7.8pt)[`VPSHUFB` Top-K (85%)], text(size: 7.8pt)[0.292 ms], text(size: 7.8pt)[2.22x], text(size: 7.8pt, weight: "bold")[0.113 ms],
    text(size: 7.8pt)[`VPOPCNTDQ` Dense], text(size: 7.8pt)[0.360 ms], text(size: 7.8pt)[1.80x], text(size: 7.8pt)[0.385 ms\*],
    text(size: 7.8pt, weight: "bold")[`VPOPCNTDQ` Top-K], text(size: 7.8pt, weight: "bold")[0.258 ms], text(size: 7.8pt, weight: "bold")[2.51x], text(size: 7.8pt)[0.271 ms\*],
  ),
  caption: text(size: 8pt)[Exp 4A: FFN GEMV (`8960x1536`). \*Scalar popcnt fallback on AVX2-only i5 where `VPSHUFB` wins at 3.27x vs INT8.],
)

On Zen 5 AVX-512, `VPSHUFB` saturates shuffle ports and trails `VPOPCNTDQ` by 2.13x dense (0.766 ms vs. 0.360 ms). With Per-Core Local Top-K (no cross-thread barriers), `VPOPCNTDQ` reaches *0.258 ms* (*12.94x* vs. FP32, *2.51x* vs. VNNI INT8, ~40.12 tok/s est. 1.5B FFN on 2 vCPUs). On an AVX2-only Intel i5 laptop, the compile-time `VPSHUFB` fallback wins at *0.113 ms* (*3.27x* vs. INT8, ~91.61 tok/s est.).

= Zero-Training `lm_head` Screening
Dense AVX-512 BF16 `vdpbf16ps` (`151,936 x 1536`) takes 33.08 ms and reads 466.75 MB per token. We accelerate `lm_head` without training:
+ *Offline prep:* Randomized FWHT (`1536 -> 2048`) [4] spreads weight outliers; rows are grouped into 9,496 cosine-clustered 16-row tiles (intra-tile cosine 0.1263 vs. 0.1099 random).
+ *Stage 1 (Plane-0):* Scan all 9,496 tiles via `VPOPCNTDQ` (3.924 ms, 43.76 MB). Across 200 real hidden states from 15 diverse prompts, exact BF16 Top-1 survives in top-$M = 512$ tiles (5.39% vocab) *99.0%* of the time.
+ *Stage 2 (`W8A16` + Pinned Hot-Token Cache):* Final hidden states have a *21.14x* max/RMS outlier ratio, capping `W8A8` VNNI at 94.0% Top-1. Per-row INT8 weights x FP32 activations (`W8A16`) restores *98.50%* Top-1 at *4.82 ms* (*6.86x*, *87.92%* DRAM skipped). Pinning the lowest $K_"pin"$ BPE token IDs (highest-frequency bytes, punctuation, common subwords) into Stage-2 cuts Top-50 $D_"KL"$ below 0.05.

#figure(
  table(
    columns: 5,
    stroke: (x: none, y: 0.5pt + rgb("#cbd5e1")),
    inset: 3.5pt,
    align: (left, right, right, right, right),
    text(size: 7.5pt, weight: "bold")[Mode ($M=512$)],
    text(size: 7.5pt, weight: "bold")[Top-1],
    text(size: 7.5pt, weight: "bold")[Top-5],
    text(size: 7.5pt, weight: "bold")[KL Mean],
    text(size: 7.5pt, weight: "bold")[DRAM Skip],
    text(size: 7.5pt)[Exact BF16], text(size: 7.5pt)[100.0%], text(size: 7.5pt)[100.0%], text(size: 7.5pt)[0.0000], text(size: 7.5pt)[0.0%],
    text(size: 7.5pt)[`W8A8` VNNI], text(size: 7.5pt)[94.0%], text(size: 7.5pt)[91.9%], text(size: 7.5pt)[0.1030], text(size: 7.5pt)[87.9%],
    text(size: 7.5pt)[`W8A16` (no pin)], text(size: 7.5pt)[98.5%], text(size: 7.5pt)[95.9%], text(size: 7.5pt)[0.0925], text(size: 7.5pt)[87.9%],
    text(size: 7.5pt)[`W8A16` + PIN1024], text(size: 7.5pt)[98.0%], text(size: 7.5pt)[96.0%], text(size: 7.5pt)[0.0762], text(size: 7.5pt)[87.7%],
    text(size: 7.5pt)[`W8A16` + PIN4096], text(size: 7.5pt)[98.0%], text(size: 7.5pt)[96.7%], text(size: 7.5pt)[0.0582], text(size: 7.5pt)[86.8%],
    text(size: 7.5pt, weight: "bold")[`W8A16` + PIN8192], text(size: 7.5pt, weight: "bold")[98.0%], text(size: 7.5pt, weight: "bold")[97.1%], text(size: 7.5pt, weight: "bold")[0.0436], text(size: 7.5pt, weight: "bold")[85.6%],
    text(size: 7.5pt, weight: "bold")[BF16 + PIN8192], text(size: 7.5pt, weight: "bold")[99.5%], text(size: 7.5pt, weight: "bold")[98.7%], text(size: 7.5pt, weight: "bold")[0.0434], text(size: 7.5pt, weight: "bold")[80.7%],
  ),
  caption: text(size: 8pt)[Exp 4B-v2 and v0.2 pinned hot-token ablation (200 real hidden states, Qwen2.5-1.5B-Instruct).],
)

= Limitations and Future Work
- *Modular scope:* `zLLM` provides a working `zllm index` / `zllm ask` CLI and standalone C kernels, not yet a fused `llama.cpp` replacement. Integrating C2 KV pages and `lm_head` screening into `ggml` is our primary next step.
- *Single-document prefill:* Exp 3 validates top-1 document ($k = 1$) KV-page loading; multi-document ($k > 1$) CacheBlend-style [3] selective recomputation is planned next.
- *Sparse FFN accuracy:* Exp 4A validates kernel latency and exact 0-bit integer equivalence; end-to-end reasoning accuracy at 85% tile sparsity requires QAT/distillation validation.

= References
#set text(size: 8.3pt)
[1] Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," *ICML*, 2024. \
[2] G. Xiao et al., "Efficient Streaming Language Models with Attention Sinks," *ICLR*, 2024. \
[3] J. Yao et al., "CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion," *EuroSys*, 2025. \
[4] A. Tseng et al., "QuIP\#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks," *ICML*, 2024. \
[5] Qwen Team, "Qwen2.5 Technical Report," *arXiv:2412.15115*, 2024. \
[6] G. Gerganov et al., "llama.cpp: LLM inference in C/C++," GitHub, 2023-2026.
]
