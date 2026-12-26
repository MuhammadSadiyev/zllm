/*
 * zLLM v0.1 — Two-Stage lm_head Plane-0 Screening + INT8 W8A16 / BF16 Refinement (Exp 4B-v2)
 *
 * Vocabulary dimensions: Qwen2.5-1.5B (V=151,936 -> 9,496 x 16-row tiles, D_orig=1536, D_pad=2048).
 * Stage 1: Plane-0 1-bit sign screening across all 9,496 tiles (AVX-512 VPOPCNTDQ or portable popcnt).
 * Stage 2: Exact refinement on top-M tiles (M=256, M=512) using:
 *   - INT8 W8A16 (per-row symmetric INT8 weights x FP32 activations, outlier-safe)
 *   - INT8 W8A8  (per-row symmetric INT8 weights x per-token INT8 activations, AVX-512 VNNI)
 *   - Exact BF16 (AVX-512 BF16 vdpbf16ps or portable fallback)
 */

#include "common.h"

#define V_ROWS    151936
#define TILE_M    16
#define N_TILES   (V_ROWS / TILE_M)   /* 9496 */
#define D_ORIG    1536
#define D_PAD     2048
#define N_GROUPS  (D_PAD / 128)       /* 16 */

typedef struct {
    float score;
    int   tile;
} TileScore;

static int cmp_ts_desc(const void *a, const void *b) {
    float sa = ((const TileScore *)a)->score;
    float sb = ((const TileScore *)b)->score;
    return (sb > sa) - (sb < sa);
}

static inline void plane_dot_popcnt(const uint8_t * restrict plane_256B,
                                    const uint64_t act_bp[8][2], int32_t gsum,
                                    int32_t out16[16]) {
    const uint64_t *w64 = (const uint64_t *)plane_256B;
#if ZLLM_HAS_AVX512_VPOPCNTDQ
    __m512i w0 = _mm512_load_si512((const void *)(w64 +  0));
    __m512i w1 = _mm512_load_si512((const void *)(w64 +  8));
    __m512i w2 = _mm512_load_si512((const void *)(w64 + 16));
    __m512i w3 = _mm512_load_si512((const void *)(w64 + 24));

    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();

    for (int b = 0; b < 7; b++) {
        __m512i ab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)act_bp[b]));
        acc0 = _mm512_add_epi64(acc0, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w0, ab)), b));
        acc1 = _mm512_add_epi64(acc1, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w1, ab)), b));
        acc2 = _mm512_add_epi64(acc2, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w2, ab)), b));
        acc3 = _mm512_add_epi64(acc3, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w3, ab)), b));
    }
    {
        __m512i ab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)act_bp[7]));
        acc0 = _mm512_sub_epi64(acc0, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w0, ab)), 7));
        acc1 = _mm512_sub_epi64(acc1, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w1, ab)), 7));
        acc2 = _mm512_sub_epi64(acc2, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w2, ab)), 7));
        acc3 = _mm512_sub_epi64(acc3, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w3, ab)), 7));
    }
    int64_t t0[8], t1[8], t2[8], t3[8];
    _mm512_storeu_si512((void *)t0, acc0); _mm512_storeu_si512((void *)t1, acc1);
    _mm512_storeu_si512((void *)t2, acc2); _mm512_storeu_si512((void *)t3, acc3);
    for (int i = 0; i < 4; i++) {
        out16[0  + i] = 2 * (int32_t)(t0[2*i] + t0[2*i + 1]) - gsum;
        out16[4  + i] = 2 * (int32_t)(t1[2*i] + t1[2*i + 1]) - gsum;
        out16[8  + i] = 2 * (int32_t)(t2[2*i] + t2[2*i + 1]) - gsum;
        out16[12 + i] = 2 * (int32_t)(t3[2*i] + t3[2*i + 1]) - gsum;
    }
#else
    for (int i = 0; i < 16; i++) {
        uint64_t w_lo = w64[2 * i + 0], w_hi = w64[2 * i + 1];
        int32_t acc = 0;
        for (int b = 0; b < 7; b++) {
            int c = __builtin_popcountll(w_lo & act_bp[b][0]) + __builtin_popcountll(w_hi & act_bp[b][1]);
            acc += (c << b);
        }
        int c7 = __builtin_popcountll(w_lo & act_bp[7][0]) + __builtin_popcountll(w_hi & act_bp[7][1]);
        acc -= (c7 << 7);
        out16[i] = 2 * acc - gsum;
    }
#endif
}

static void gemv_bf16_lm_head(const uint16_t * restrict W_bf16,
                              const uint16_t * restrict x_bf16,
                              float * restrict out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < V_ROWS; i++) {
        const uint16_t *wr = W_bf16 + (size_t)i * D_ORIG;
#if ZLLM_HAS_AVX512_BF16
        __m512 acc = _mm512_setzero_ps();
        for (int k = 0; k < D_ORIG; k += 32) {
            __m512bh vw = (__m512bh)_mm512_loadu_si512((const void *)(wr + k));
            __m512bh vx = (__m512bh)_mm512_loadu_si512((const void *)(x_bf16 + k));
            acc = _mm512_dpbf16_ps(acc, vw, vx);
        }
        out[i] = _mm512_reduce_add_ps(acc);
#else
        float acc = 0.0f;
        for (int k = 0; k < D_ORIG; k++) acc += zllm_bf16_to_fp32(wr[k]) * zllm_bf16_to_fp32(x_bf16[k]);
        out[i] = acc;
#endif
    }
}

static void stage1_plane0(const uint8_t * restrict p0, const uint16_t * restrict scales,
                          const uint64_t act_bp[N_GROUPS][8][2], const int32_t gsum[N_GROUPS],
                          float * restrict logits, TileScore * restrict ts) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < N_TILES; t++) {
        float acc[16] = {0};
        for (int g = 0; g < N_GROUPS; g++) {
            size_t idx = (size_t)t * N_GROUPS + g;
            int32_t d0[16];
            plane_dot_popcnt(p0 + idx * 256, act_bp[g], gsum[g], d0);
            const uint16_t *sc = scales + idx * 16;
            for (int i = 0; i < 16; i++) acc[i] += zllm_fp16_to_fp32(sc[i]) * (4.0f * (float)d0[i]);
        }
        float mx = -1e30f;
        for (int i = 0; i < 16; i++) {
            logits[t * 16 + i] = acc[i];
            if (acc[i] > mx) mx = acc[i];
        }
        ts[t].score = mx;
        ts[t].tile = t;
    }
    qsort(ts, N_TILES, sizeof(TileScore), cmp_ts_desc);
}

static void stage2_int8_vnni(const int8_t * restrict W_i8, const float * restrict w_scale,
                             const int32_t * restrict w_sum, const uint8_t * restrict x_u8,
                             float x_scale, const TileScore * restrict ts, int M_keep,
                             int rot_offset, float * restrict logits) {
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < M_keep; k++) {
        int t = (ts[k].tile + rot_offset) % N_TILES;
        int row_base = t * TILE_M;
        for (int r = 0; r < TILE_M; r++) {
            int row = row_base + r;
            const int8_t *wr = W_i8 + (size_t)row * D_ORIG;
#if ZLLM_HAS_AVX512_VNNI
            __m512i acc = _mm512_setzero_si512();
            for (int c = 0; c < D_ORIG; c += 64) {
                __m512i vx = _mm512_loadu_si512((const void *)(x_u8 + c));
                __m512i vw = _mm512_loadu_si512((const void *)(wr + c));
                acc = _mm512_dpbusd_epi32(acc, vx, vw);
            }
            int32_t dot = _mm512_reduce_add_epi32(acc) - 128 * w_sum[row];
#else
            int32_t dot = 0;
            for (int c = 0; c < D_ORIG; c++) dot += ((int32_t)x_u8[c] - 128) * (int32_t)wr[c];
            (void)w_sum;
#endif
            logits[row] = (float)dot * w_scale[row] * x_scale;
        }
    }
}

static void stage2_int8_w8a16(const int8_t * restrict W_i8, const float * restrict w_scale,
                              const float * restrict x_f32, const TileScore * restrict ts,
                              int M_keep, int rot_offset, float * restrict logits) {
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < M_keep; k++) {
        int t = (ts[k].tile + rot_offset) % N_TILES;
        int row_base = t * TILE_M;
        for (int r = 0; r < TILE_M; r++) {
            int row = row_base + r;
            const int8_t *wr = W_i8 + (size_t)row * D_ORIG;
#if ZLLM_HAS_AVX512F
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            for (int c = 0; c < D_ORIG; c += 32) {
                __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(wr + c))));
                __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(wr + c + 16))));
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x_f32 + c), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x_f32 + c + 16), acc1);
            }
            logits[row] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) * w_scale[row];
#else
            float acc = 0.0f;
            for (int c = 0; c < D_ORIG; c++) acc += (float)wr[c] * x_f32[c];
            logits[row] = acc * w_scale[row];
#endif
        }
    }
}

static void stage2_bf16(const uint16_t * restrict W_bf16, const uint16_t * restrict x_bf16,
                        const TileScore * restrict ts, int M_keep, int rot_offset,
                        float * restrict logits) {
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < M_keep; k++) {
        int t = (ts[k].tile + rot_offset) % N_TILES;
        int row_base = t * TILE_M;
        for (int r = 0; r < TILE_M; r++) {
            int row = row_base + r;
            const uint16_t *wr = W_bf16 + (size_t)row * D_ORIG;
#if ZLLM_HAS_AVX512_BF16
            __m512 acc = _mm512_setzero_ps();
            for (int c = 0; c < D_ORIG; c += 32) {
                __m512bh vw = (__m512bh)_mm512_loadu_si512((const void *)(wr + c));
                __m512bh vx = (__m512bh)_mm512_loadu_si512((const void *)(x_bf16 + c));
                acc = _mm512_dpbf16_ps(acc, vw, vx);
            }
            logits[row] = _mm512_reduce_add_ps(acc);
#else
            float acc = 0.0f;
            for (int c = 0; c < D_ORIG; c++) acc += zllm_bf16_to_fp32(wr[c]) * zllm_bf16_to_fp32(x_bf16[c]);
            logits[row] = acc;
#endif
        }
    }
}

const char *zllm_lm_head_get_isa(void) {
#if ZLLM_HAS_AVX512_VPOPCNTDQ && ZLLM_HAS_AVX512_BF16
    return "AVX-512 VPOPCNTDQ + BF16 + VNNI";
#elif ZLLM_HAS_AVX512_VPOPCNTDQ
    return "AVX-512 VPOPCNTDQ";
#elif ZLLM_HAS_AVX2
    return "AVX2";
#else
    return "Scalar";
#endif
}

int zllm_lm_head_run_benchmark(int iters) {
    if (iters <= 0) iters = 12;
    size_t bf16_sz = (size_t)V_ROWS * D_ORIG * sizeof(uint16_t);
    size_t i8_sz   = (size_t)V_ROWS * D_ORIG * sizeof(int8_t);
    size_t p0_sz   = (size_t)N_TILES * N_GROUPS * 256;
    size_t sc_sz   = (size_t)N_TILES * N_GROUPS * 16 * 2;

    uint16_t *W_bf16  = (uint16_t *)zllm_aligned_alloc(64, bf16_sz);
    int8_t   *W_i8    = (int8_t *)zllm_aligned_alloc(64, i8_sz);
    uint16_t *x_bf16  = (uint16_t *)zllm_aligned_alloc(64, D_ORIG * 2);
    uint8_t  *x_u8    = (uint8_t *)zllm_aligned_alloc(64, D_ORIG);
    float    *x_f32   = (float *)zllm_aligned_alloc(64, D_ORIG * sizeof(float));
    uint8_t  *p0      = (uint8_t *)zllm_aligned_alloc(64, p0_sz);
    uint16_t *scales  = (uint16_t *)zllm_aligned_alloc(64, sc_sz);
    float    *w_scale = (float *)zllm_aligned_alloc(64, V_ROWS * sizeof(float));
    int32_t  *w_sum   = (int32_t *)zllm_aligned_alloc(64, V_ROWS * sizeof(int32_t));
    float    *logits  = (float *)zllm_aligned_alloc(64, V_ROWS * sizeof(float));

    memset(W_bf16, 0x3c, bf16_sz);
    memset(W_i8,   0x15, i8_sz);
    memset(x_bf16, 0x3c, D_ORIG * 2);
    memset(x_u8,   0x90, D_ORIG);
    for (int i = 0; i < D_ORIG; i++) x_f32[i] = 0.25f;
    memset(p0,     0x55, p0_sz);
    uint16_t sc16 = zllm_fp32_to_fp16(0.01f);
    for (size_t i = 0; i < (size_t)N_TILES * N_GROUPS * 16; i++) scales[i] = sc16;
    for (int i = 0; i < V_ROWS; i++) { w_scale[i] = 0.002f; w_sum[i] = 1024; }

    uint64_t act_bp[N_GROUPS][8][2];
    int32_t gsum[N_GROUPS];
    for (int g = 0; g < N_GROUPS; g++) {
        gsum[g] = 17;
        for (int b = 0; b < 8; b++) {
            act_bp[g][b][0] = 0x5555555555555555ULL;
            act_bp[g][b][1] = 0xAAAAAAAAAAAAAAAAULL;
        }
    }

    gemv_bf16_lm_head(W_bf16, x_bf16, logits);
    double t0 = zllm_now_ms();
    for (int it = 0; it < iters; it++) gemv_bf16_lm_head(W_bf16, x_bf16, logits);
    double bf16_ms = (zllm_now_ms() - t0) / iters;

    TileScore *ts = (TileScore *)malloc(N_TILES * sizeof(TileScore));
    int Ms[2] = {256, 512};
    double w8a8_ms[2] = {0, 0}, w8a16_ms[2] = {0, 0}, s2_bf16_ms[2] = {0, 0};

    stage1_plane0(p0, scales, act_bp, gsum, logits, ts);
    t0 = zllm_now_ms();
    for (int it = 0; it < iters; it++) stage1_plane0(p0, scales, act_bp, gsum, logits, ts);
    double stage1_only_ms = (zllm_now_ms() - t0) / iters;

    for (int mi = 0; mi < 2; mi++) {
        int M_keep = Ms[mi];
        double tot = 0.0;
        for (int it = 0; it < iters + 1; it++) {
            int rot = (it * 733) % N_TILES;
            double s = zllm_now_ms();
            stage1_plane0(p0, scales, act_bp, gsum, logits, ts);
            stage2_int8_vnni(W_i8, w_scale, w_sum, x_u8, 0.01f, ts, M_keep, rot, logits);
            if (it > 0) tot += (zllm_now_ms() - s);
        }
        w8a8_ms[mi] = tot / iters;

        tot = 0.0;
        for (int it = 0; it < iters + 1; it++) {
            int rot = (it * 733) % N_TILES;
            double s = zllm_now_ms();
            stage1_plane0(p0, scales, act_bp, gsum, logits, ts);
            stage2_int8_w8a16(W_i8, w_scale, x_f32, ts, M_keep, rot, logits);
            if (it > 0) tot += (zllm_now_ms() - s);
        }
        w8a16_ms[mi] = tot / iters;

        tot = 0.0;
        for (int it = 0; it < iters + 1; it++) {
            int rot = (it * 733) % N_TILES;
            double s = zllm_now_ms();
            stage1_plane0(p0, scales, act_bp, gsum, logits, ts);
            stage2_bf16(W_bf16, x_bf16, ts, M_keep, rot, logits);
            if (it > 0) tot += (zllm_now_ms() - s);
        }
        s2_bf16_ms[mi] = tot / iters;
    }

    printf("{\"isa\": \"%s\", \"bf16_lm_head_ms\": %.3f, \"stage1_only_ms\": %.3f, "
           "\"w8a8_m256_ms\": %.3f, \"w8a8_m512_ms\": %.3f, "
           "\"w8a16_m256_ms\": %.3f, \"w8a16_m512_ms\": %.3f, "
           "\"bf16_m256_ms\": %.3f, \"bf16_m512_ms\": %.3f, "
           "\"speedup_w8a8_m256\": %.2f, \"speedup_w8a8_m512\": %.2f, "
           "\"speedup_w8a16_m256\": %.2f, \"speedup_w8a16_m512\": %.2f, "
           "\"speedup_bf16_m256\": %.2f, \"speedup_bf16_m512\": %.2f}\n",
           zllm_lm_head_get_isa(), bf16_ms, stage1_only_ms,
           w8a8_ms[0], w8a8_ms[1],
           w8a16_ms[0], w8a16_ms[1],
           s2_bf16_ms[0], s2_bf16_ms[1],
           bf16_ms / w8a8_ms[0], bf16_ms / w8a8_ms[1],
           bf16_ms / w8a16_ms[0], bf16_ms / w8a16_ms[1],
           bf16_ms / s2_bf16_ms[0], bf16_ms / s2_bf16_ms[1]);

    free(ts); zllm_aligned_free(W_bf16); zllm_aligned_free(W_i8); zllm_aligned_free(x_bf16);
    zllm_aligned_free(x_u8); zllm_aligned_free(x_f32);
    zllm_aligned_free(p0); zllm_aligned_free(scales); zllm_aligned_free(w_scale);
    zllm_aligned_free(w_sum); zllm_aligned_free(logits);
    return 0;
}

#ifdef ZLLM_BUILD_CLI
int main(int argc, char **argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 12;
    return zllm_lm_head_run_benchmark(iters);
}
#endif
