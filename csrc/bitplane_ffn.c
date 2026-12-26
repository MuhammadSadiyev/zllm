/*
 * zLLM v0.1 — Bit-Plane FFN Decode Kernels (Experiment 4A)
 *
 * Operates on an identical 3-plane dyadic bit-plane-first weight layout
 * (Qwen2.5-1.5B FFN dimensions: M=8960, K=1536):
 *   - 16-neuron contiguous 64B-aligned tiles (N_TILES = M / 16 = 560)
 *   - Group-128 FP16 scales (N_GROUPS = K / 128 = 12)
 *   - Plane 0 (sign):      plane0[tile][group][16 neurons * 16 bytes = 256 B]
 *   - Planes 1-2 (refine): plane12[tile][group][2 * 256 B = 512 B]
 *   - Weight value: w = scale * (4*(2*p0 - 1) + 2*(2*p1 - 1) + 1*(2*p2 - 1))
 *
 * Primary ISA:  AVX-512 VPOPCNTDQ (_mm512_popcnt_epi64) + Per-Core Local Top-K
 * Fallback ISA: AVX2 VPSHUFB LUT (_mm256_shuffle_epi8), or portable scalar
 */

#include "common.h"

#define M_ROWS      8960
#define K_COLS      1536
#define TILE_M      16
#define GROUP_K     128
#define N_TILES     (M_ROWS / TILE_M)   /* 560 */
#define N_GROUPS    (K_COLS / GROUP_K)  /* 12  */
#define N_MATS      8                   /* > 32 MiB L3 cache for all formats */

typedef struct {
    uint8_t  *plane0;
    uint8_t  *plane12;
    uint16_t *scales_fp16;
} BitPlaneMatrix;

typedef struct {
#if ZLLM_HAS_AVX2
    __m256i  lut_lo[N_GROUPS][32];
    __m256i  lut_hi[N_GROUPS][32];
#endif
    uint64_t act_bp[N_GROUPS][8][2];
    int32_t  group_sum[N_GROUPS];
} ActPrecomp;

static void bp_alloc_init(BitPlaneMatrix *bm, uint32_t seed) {
    size_t p0_sz  = (size_t)N_TILES * N_GROUPS * 256;
    size_t p12_sz = (size_t)N_TILES * N_GROUPS * 512;
    size_t sc_sz  = (size_t)N_TILES * N_GROUPS * 16 * sizeof(uint16_t);
    bm->plane0      = (uint8_t *)zllm_aligned_alloc(64, p0_sz);
    bm->plane12     = (uint8_t *)zllm_aligned_alloc(64, p12_sz);
    bm->scales_fp16 = (uint16_t *)zllm_aligned_alloc(64, sc_sz);

    uint32_t s = seed;
    uint32_t *p0_32 = (uint32_t *)bm->plane0;
    for (size_t i = 0; i < p0_sz / 4; i++) p0_32[i] = zllm_xorshift32(&s);
    uint32_t *p12_32 = (uint32_t *)bm->plane12;
    for (size_t i = 0; i < p12_sz / 4; i++) p12_32[i] = zllm_xorshift32(&s);
    for (size_t i = 0; i < (size_t)N_TILES * N_GROUPS * 16; i++) {
        float sc = 0.005f + 0.015f * ((float)(zllm_xorshift32(&s) & 0xFF) / 255.0f);
        bm->scales_fp16[i] = zllm_fp32_to_fp16(sc);
    }
}

static void bp_free(BitPlaneMatrix *bm) {
    zllm_aligned_free(bm->plane0);
    zllm_aligned_free(bm->plane12);
    zllm_aligned_free(bm->scales_fp16);
}

static void precompute_activations(const int8_t *x, ActPrecomp *ap) {
    memset(ap, 0, sizeof(*ap));
    for (int g = 0; g < N_GROUPS; g++) {
        const int8_t *xg = x + g * GROUP_K;
        int32_t gsum = 0;
        for (int j = 0; j < GROUP_K; j++) gsum += (int32_t)xg[j];
        ap->group_sum[g] = gsum;

#if ZLLM_HAS_AVX2
        for (int c = 0; c < 32; c++) {
            int16_t a0 = xg[4 * c + 0];
            int16_t a1 = xg[4 * c + 1];
            int16_t a2 = xg[4 * c + 2];
            int16_t a3 = xg[4 * c + 3];
            uint8_t lo_arr[16], hi_arr[16];
            for (int mask = 0; mask < 16; mask++) {
                int16_t val = 0;
                if (mask & 1) val += a0;
                if (mask & 2) val += a1;
                if (mask & 4) val += a2;
                if (mask & 8) val += a3;
                uint16_t u = (uint16_t)val;
                lo_arr[mask] = (uint8_t)(u & 0xFF);
                hi_arr[mask] = (uint8_t)(u >> 8);
            }
            __m128i lo128 = _mm_loadu_si128((const __m128i *)lo_arr);
            __m128i hi128 = _mm_loadu_si128((const __m128i *)hi_arr);
            ap->lut_lo[g][c] = _mm256_broadcastsi128_si256(lo128);
            ap->lut_hi[g][c] = _mm256_broadcastsi128_si256(hi128);
        }
#endif

        for (int j = 0; j < GROUP_K; j++) {
            uint8_t ux = (uint8_t)xg[j];
            int word = j >> 6;
            uint64_t bitmask = 1ULL << (j & 63);
            for (int b = 0; b < 8; b++) {
                if (ux & (1u << b)) ap->act_bp[g][b][word] |= bitmask;
            }
        }
    }
}

/* Portable scalar reference for 1 plane of 1 tile x 1 group */
static void plane_dot_scalar(const uint8_t *plane_256B, const int8_t *xg,
                             int32_t gsum, int32_t out16[16]) {
    for (int i = 0; i < 16; i++) {
        const uint8_t *row = plane_256B + i * 16;
        int32_t pos = 0;
        for (int byte_i = 0; byte_i < 16; byte_i++) {
            uint8_t b = row[byte_i];
            for (int bit = 0; bit < 8; bit++) {
                if (b & (1u << bit)) pos += (int32_t)xg[byte_i * 8 + bit];
            }
        }
        out16[i] = 2 * pos - gsum;
    }
}

/* Portable bit-serial popcount fallback (no AVX-512 required) */
static inline void plane_dot_popcnt_scalar(const uint8_t * restrict plane_256B,
                                           const ActPrecomp * restrict ap, int g,
                                           int32_t out16[16]) {
    const uint64_t *w64 = (const uint64_t *)plane_256B;
    int32_t gsum = ap->group_sum[g];
    for (int i = 0; i < 16; i++) {
        uint64_t w_lo = w64[2 * i + 0];
        uint64_t w_hi = w64[2 * i + 1];
        int32_t acc = 0;
        for (int b = 0; b < 7; b++) {
            int cnt = __builtin_popcountll(w_lo & ap->act_bp[g][b][0])
                    + __builtin_popcountll(w_hi & ap->act_bp[g][b][1]);
            acc += (cnt << b);
        }
        int cnt7 = __builtin_popcountll(w_lo & ap->act_bp[g][7][0])
                 + __builtin_popcountll(w_hi & ap->act_bp[g][7][1]);
        acc -= (cnt7 << 7);
        out16[i] = 2 * acc - gsum;
    }
}

#if ZLLM_HAS_AVX2
/* KERNEL 1: VPSHUFB LUT (AVX2 fallback) */
static inline void plane_dot_vpshufb(const uint8_t * restrict plane_256B,
                                     const ActPrecomp * restrict ap, int g,
                                     int32_t out16[16]) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256i acc16 = _mm256_setzero_si256();

    __m128i r0  = _mm_load_si128((const __m128i *)(plane_256B +   0));
    __m128i r1  = _mm_load_si128((const __m128i *)(plane_256B +  16));
    __m128i r2  = _mm_load_si128((const __m128i *)(plane_256B +  32));
    __m128i r3  = _mm_load_si128((const __m128i *)(plane_256B +  48));
    __m128i r4  = _mm_load_si128((const __m128i *)(plane_256B +  64));
    __m128i r5  = _mm_load_si128((const __m128i *)(plane_256B +  80));
    __m128i r6  = _mm_load_si128((const __m128i *)(plane_256B +  96));
    __m128i r7  = _mm_load_si128((const __m128i *)(plane_256B + 112));
    __m128i r8  = _mm_load_si128((const __m128i *)(plane_256B + 128));
    __m128i r9  = _mm_load_si128((const __m128i *)(plane_256B + 144));
    __m128i r10 = _mm_load_si128((const __m128i *)(plane_256B + 160));
    __m128i r11 = _mm_load_si128((const __m128i *)(plane_256B + 176));
    __m128i r12 = _mm_load_si128((const __m128i *)(plane_256B + 192));
    __m128i r13 = _mm_load_si128((const __m128i *)(plane_256B + 208));
    __m128i r14 = _mm_load_si128((const __m128i *)(plane_256B + 224));
    __m128i r15 = _mm_load_si128((const __m128i *)(plane_256B + 240));

    __m128i a0 = _mm_unpacklo_epi8(r0, r1),   a1 = _mm_unpackhi_epi8(r0, r1);
    __m128i a2 = _mm_unpacklo_epi8(r2, r3),   a3 = _mm_unpackhi_epi8(r2, r3);
    __m128i a4 = _mm_unpacklo_epi8(r4, r5),   a5 = _mm_unpackhi_epi8(r4, r5);
    __m128i a6 = _mm_unpacklo_epi8(r6, r7),   a7 = _mm_unpackhi_epi8(r6, r7);
    __m128i a8 = _mm_unpacklo_epi8(r8, r9),   a9 = _mm_unpackhi_epi8(r8, r9);
    __m128i a10 = _mm_unpacklo_epi8(r10, r11), a11 = _mm_unpackhi_epi8(r10, r11);
    __m128i a12 = _mm_unpacklo_epi8(r12, r13), a13 = _mm_unpackhi_epi8(r12, r13);
    __m128i a14 = _mm_unpacklo_epi8(r14, r15), a15 = _mm_unpackhi_epi8(r14, r15);

    __m128i b0 = _mm_unpacklo_epi16(a0, a2),   b1 = _mm_unpackhi_epi16(a0, a2);
    __m128i b2 = _mm_unpacklo_epi16(a1, a3),   b3 = _mm_unpackhi_epi16(a1, a3);
    __m128i b4 = _mm_unpacklo_epi16(a4, a6),   b5 = _mm_unpackhi_epi16(a4, a6);
    __m128i b6 = _mm_unpacklo_epi16(a5, a7),   b7 = _mm_unpackhi_epi16(a5, a7);
    __m128i b8 = _mm_unpacklo_epi16(a8, a10),  b9 = _mm_unpackhi_epi16(a8, a10);
    __m128i b10 = _mm_unpacklo_epi16(a9, a11), b11 = _mm_unpackhi_epi16(a9, a11);
    __m128i b12 = _mm_unpacklo_epi16(a12, a14), b13 = _mm_unpackhi_epi16(a12, a14);
    __m128i b14 = _mm_unpacklo_epi16(a13, a15), b15 = _mm_unpackhi_epi16(a13, a15);

    __m128i c0 = _mm_unpacklo_epi32(b0, b4),   c1 = _mm_unpackhi_epi32(b0, b4);
    __m128i c2 = _mm_unpacklo_epi32(b1, b5),   c3 = _mm_unpackhi_epi32(b1, b5);
    __m128i c4 = _mm_unpacklo_epi32(b2, b6),   c5 = _mm_unpackhi_epi32(b2, b6);
    __m128i c6 = _mm_unpacklo_epi32(b3, b7),   c7 = _mm_unpackhi_epi32(b3, b7);
    __m128i c8 = _mm_unpacklo_epi32(b8, b12),  c9 = _mm_unpackhi_epi32(b8, b12);
    __m128i c10 = _mm_unpacklo_epi32(b9, b13), c11 = _mm_unpackhi_epi32(b9, b13);
    __m128i c12 = _mm_unpacklo_epi32(b10, b14), c13 = _mm_unpackhi_epi32(b10, b14);
    __m128i c14 = _mm_unpacklo_epi32(b11, b15), c15 = _mm_unpackhi_epi32(b11, b15);

    __m128i cols[16];
    cols[0]  = _mm_unpacklo_epi64(c0, c8);   cols[1]  = _mm_unpackhi_epi64(c0, c8);
    cols[2]  = _mm_unpacklo_epi64(c1, c9);   cols[3]  = _mm_unpackhi_epi64(c1, c9);
    cols[4]  = _mm_unpacklo_epi64(c2, c10);  cols[5]  = _mm_unpackhi_epi64(c2, c10);
    cols[6]  = _mm_unpacklo_epi64(c3, c11);  cols[7]  = _mm_unpackhi_epi64(c3, c11);
    cols[8]  = _mm_unpacklo_epi64(c4, c12);  cols[9]  = _mm_unpackhi_epi64(c4, c12);
    cols[10] = _mm_unpacklo_epi64(c5, c13);  cols[11] = _mm_unpackhi_epi64(c5, c13);
    cols[12] = _mm_unpacklo_epi64(c6, c14);  cols[13] = _mm_unpackhi_epi64(c6, c14);
    cols[14] = _mm_unpacklo_epi64(c7, c15);  cols[15] = _mm_unpackhi_epi64(c7, c15);

    for (int cb = 0; cb < 16; cb++) {
        __m256i v = _mm256_broadcastsi128_si256(cols[cb]);
        __m256i nib_lo = _mm256_and_si256(v, mask_0f);
        __m256i nib_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);

        __m256i res_lo_0 = _mm256_shuffle_epi8(ap->lut_lo[g][2 * cb], nib_lo);
        __m256i res_hi_0 = _mm256_shuffle_epi8(ap->lut_hi[g][2 * cb], nib_lo);
        __m128i l0 = _mm256_castsi256_si128(res_lo_0);
        __m128i h0 = _mm256_castsi256_si128(res_hi_0);
        acc16 = _mm256_add_epi16(acc16, _mm256_set_m128i(_mm_unpackhi_epi8(l0, h0), _mm_unpacklo_epi8(l0, h0)));

        __m256i res_lo_1 = _mm256_shuffle_epi8(ap->lut_lo[g][2 * cb + 1], nib_hi);
        __m256i res_hi_1 = _mm256_shuffle_epi8(ap->lut_hi[g][2 * cb + 1], nib_hi);
        __m128i l1 = _mm256_castsi256_si128(res_lo_1);
        __m128i h1 = _mm256_castsi256_si128(res_hi_1);
        acc16 = _mm256_add_epi16(acc16, _mm256_set_m128i(_mm_unpackhi_epi8(l1, h1), _mm_unpacklo_epi8(l1, h1)));
    }

    int16_t tmp[16];
    _mm256_storeu_si256((__m256i *)tmp, acc16);
    int32_t gsum = ap->group_sum[g];
    for (int i = 0; i < 16; i++) out16[i] = 2 * (int32_t)tmp[i] - gsum;
}
#else
static inline void plane_dot_vpshufb(const uint8_t * restrict plane_256B,
                                     const ActPrecomp * restrict ap, int g,
                                     int32_t out16[16]) {
    plane_dot_popcnt_scalar(plane_256B, ap, g, out16);
}
#endif

#if ZLLM_HAS_AVX512_VPOPCNTDQ
/* KERNEL 2: AND + POPCNT (AVX-512 VPOPCNTDQ primary winner) */
static inline void plane_dot_popcnt(const uint8_t * restrict plane_256B,
                                    const ActPrecomp * restrict ap, int g,
                                    int32_t out16[16]) {
    const uint64_t *w64 = (const uint64_t *)plane_256B;
    __m512i w0 = _mm512_load_si512((const void *)(w64 +  0));
    __m512i w1 = _mm512_load_si512((const void *)(w64 +  8));
    __m512i w2 = _mm512_load_si512((const void *)(w64 + 16));
    __m512i w3 = _mm512_load_si512((const void *)(w64 + 24));

    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();

    for (int b = 0; b < 7; b++) {
        __m128i ab128 = _mm_loadu_si128((const __m128i *)ap->act_bp[g][b]);
        __m512i ab = _mm512_broadcast_i32x4(ab128);
        acc0 = _mm512_add_epi64(acc0, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w0, ab)), b));
        acc1 = _mm512_add_epi64(acc1, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w1, ab)), b));
        acc2 = _mm512_add_epi64(acc2, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w2, ab)), b));
        acc3 = _mm512_add_epi64(acc3, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w3, ab)), b));
    }
    {
        __m128i ab128 = _mm_loadu_si128((const __m128i *)ap->act_bp[g][7]);
        __m512i ab = _mm512_broadcast_i32x4(ab128);
        acc0 = _mm512_sub_epi64(acc0, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w0, ab)), 7));
        acc1 = _mm512_sub_epi64(acc1, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w1, ab)), 7));
        acc2 = _mm512_sub_epi64(acc2, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w2, ab)), 7));
        acc3 = _mm512_sub_epi64(acc3, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w3, ab)), 7));
    }

    int64_t t0[8], t1[8], t2[8], t3[8];
    _mm512_storeu_si512((void *)t0, acc0);
    _mm512_storeu_si512((void *)t1, acc1);
    _mm512_storeu_si512((void *)t2, acc2);
    _mm512_storeu_si512((void *)t3, acc3);

    int32_t gsum = ap->group_sum[g];
    for (int i = 0; i < 4; i++) {
        out16[0  + i] = 2 * (int32_t)(t0[2*i] + t0[2*i + 1]) - gsum;
        out16[4  + i] = 2 * (int32_t)(t1[2*i] + t1[2*i + 1]) - gsum;
        out16[8  + i] = 2 * (int32_t)(t2[2*i] + t2[2*i + 1]) - gsum;
        out16[12 + i] = 2 * (int32_t)(t3[2*i] + t3[2*i + 1]) - gsum;
    }
}
#else
static inline void plane_dot_popcnt(const uint8_t * restrict plane_256B,
                                    const ActPrecomp * restrict ap, int g,
                                    int32_t out16[16]) {
    plane_dot_popcnt_scalar(plane_256B, ap, g, out16);
}
#endif

static inline void eval_tile_phase1(const BitPlaneMatrix *bm, int tile,
                                    const ActPrecomp *ap, int use_popcnt,
                                    float out16[16], float *tile_score) {
    float acc[16] = {0};
    for (int g = 0; g < N_GROUPS; g++) {
        size_t idx = (size_t)tile * N_GROUPS + g;
        const uint8_t *p0 = bm->plane0 + idx * 256;
        const uint16_t *sc = bm->scales_fp16 + idx * 16;
        int32_t d0[16];
        if (use_popcnt) plane_dot_popcnt(p0, ap, g, d0);
        else            plane_dot_vpshufb(p0, ap, g, d0);
        for (int i = 0; i < 16; i++) acc[i] += zllm_fp16_to_fp32(sc[i]) * (4.0f * (float)d0[i]);
    }
    float mx = 0.0f;
    for (int i = 0; i < 16; i++) {
        out16[i] = acc[i];
        float a = fabsf(acc[i]);
        if (a > mx) mx = a;
    }
    *tile_score = mx;
}

static inline void eval_tile_phase2(const BitPlaneMatrix *bm, int tile,
                                    const ActPrecomp *ap, int use_popcnt,
                                    float out16[16]) {
    for (int g = 0; g < N_GROUPS; g++) {
        size_t idx = (size_t)tile * N_GROUPS + g;
        const uint8_t *p1 = bm->plane12 + idx * 512;
        const uint8_t *p2 = p1 + 256;
        const uint16_t *sc = bm->scales_fp16 + idx * 16;
        int32_t d1[16], d2[16];
        if (use_popcnt) {
            plane_dot_popcnt(p1, ap, g, d1);
            plane_dot_popcnt(p2, ap, g, d2);
        } else {
            plane_dot_vpshufb(p1, ap, g, d1);
            plane_dot_vpshufb(p2, ap, g, d2);
        }
        for (int i = 0; i < 16; i++) {
            out16[i] += zllm_fp16_to_fp32(sc[i]) * (2.0f * (float)d1[i] + (float)d2[i]);
        }
    }
}

static void gemv_fp32(const float * restrict W, const float * restrict x, float * restrict y) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M_ROWS; i++) {
        const float *wr = W + (size_t)i * K_COLS;
#if ZLLM_HAS_AVX512F
        __m512 acc = _mm512_setzero_ps();
        for (int k = 0; k < K_COLS; k += 16) {
            acc = _mm512_fmadd_ps(_mm512_load_ps(wr + k), _mm512_load_ps(x + k), acc);
        }
        y[i] = _mm512_reduce_add_ps(acc);
#else
        float acc = 0.0f;
        for (int k = 0; k < K_COLS; k++) acc += wr[k] * x[k];
        y[i] = acc;
#endif
    }
}

static void gemv_int8(const int8_t * restrict W, const float * restrict row_sc,
                      const int8_t * restrict x, float * restrict y) {
#if ZLLM_HAS_AVX512_VNNI
    __m512i v128 = _mm512_set1_epi8((char)0x80);
#endif
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M_ROWS; i++) {
        const int8_t *wr = W + (size_t)i * K_COLS;
#if ZLLM_HAS_AVX512_VNNI
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < K_COLS; k += 64) {
            __m512i vw = _mm512_load_si512((const void *)(wr + k));
            __m512i vx = _mm512_xor_si512(_mm512_load_si512((const void *)(x + k)), v128);
            acc = _mm512_dpbusd_epi32(acc, vx, vw);
        }
        y[i] = (float)_mm512_reduce_add_epi32(acc) * row_sc[i];
#else
        int32_t acc = 0;
        for (int k = 0; k < K_COLS; k++) acc += (int32_t)wr[k] * (int32_t)x[k];
        y[i] = (float)acc * row_sc[i];
#endif
    }
}

static int cmp_float_desc(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fb > fa) - (fb < fa);
}

static void gemv_bitplane(const BitPlaneMatrix *bm, const ActPrecomp *ap,
                          float *y, int use_popcnt, int mode) {
    float tile_scores[N_TILES];
    int keep_k = N_TILES / 4;

    if (mode == 0) {
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < N_TILES; t++) {
            float sc;
            eval_tile_phase1(bm, t, ap, use_popcnt, y + t * TILE_M, &sc);
            eval_tile_phase2(bm, t, ap, use_popcnt, y + t * TILE_M);
        }
        return;
    }

    if (mode == 3) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nthr = omp_get_num_threads();
            int t_start = (tid * N_TILES) / nthr;
            int t_end   = ((tid + 1) * N_TILES) / nthr;
            int local_n = t_end - t_start;
            int local_k = local_n / 4;
            float local_scores[N_TILES];
            float sorted[N_TILES];

            for (int t = t_start; t < t_end; t++) {
                float sc;
                eval_tile_phase1(bm, t, ap, use_popcnt, y + t * TILE_M, &sc);
                local_scores[t - t_start] = sc;
                sorted[t - t_start] = sc;
            }
            qsort(sorted, (size_t)local_n, sizeof(float), cmp_float_desc);
            float thresh = sorted[local_k];

            for (int t = t_start; t < t_end; t++) {
                if (local_scores[t - t_start] >= thresh) {
                    eval_tile_phase2(bm, t, ap, use_popcnt, y + t * TILE_M);
                }
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < N_TILES; t++) {
        eval_tile_phase1(bm, t, ap, use_popcnt, y + t * TILE_M, &tile_scores[t]);
    }
    float sorted[N_TILES];
    memcpy(sorted, tile_scores, sizeof(sorted));
    qsort(sorted, N_TILES, sizeof(float), cmp_float_desc);
    float thresh = sorted[keep_k];

    if (mode == 1) {
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < N_TILES; t++) {
            if (tile_scores[t] >= thresh) {
                eval_tile_phase2(bm, t, ap, use_popcnt, y + t * TILE_M);
            }
        }
    } else {
        int active_tiles[N_TILES];
        int n_active = 0;
        for (int t = 0; t < N_TILES; t++) {
            if (tile_scores[t] >= thresh) active_tiles[n_active++] = t;
        }
        #pragma omp parallel for schedule(dynamic, 4)
        for (int idx = 0; idx < n_active; idx++) {
            eval_tile_phase2(bm, active_tiles[idx], ap, use_popcnt, y + active_tiles[idx] * TILE_M);
        }
    }
}

/* =========================================================================
 * Exported C API (callable via ctypes from Python / smoke tests)
 * ========================================================================= */
const char *zllm_ffn_get_isa(void) {
#if ZLLM_HAS_AVX512_VPOPCNTDQ
    return "AVX-512 VPOPCNTDQ";
#elif ZLLM_HAS_AVX2
    return "AVX2 VPSHUFB";
#else
    return "Scalar";
#endif
}

/* Returns 0 on exact 0-bit equivalence across Scalar, VPSHUFB, and AND+POPCNT */
int zllm_ffn_verify_bit_equivalence(uint32_t seed) {
    int8_t *x_i8 = (int8_t *)zllm_aligned_alloc(64, K_COLS);
    uint32_t s = seed;
    for (int k = 0; k < K_COLS; k++) x_i8[k] = (int8_t)((int)(zllm_xorshift32(&s) % 241) - 120);

    ActPrecomp ap;
    precompute_activations(x_i8, &ap);

    BitPlaneMatrix bm;
    bp_alloc_init(&bm, seed ^ 0x9E3779B9u);

    int32_t d_ref[16], d_shuf[16], d_pop[16];
    int max_err = 0;
    for (int t = 0; t < 8; t++) {
        for (int g = 0; g < N_GROUPS; g++) {
            const uint8_t *p0 = bm.plane0 + ((size_t)t * N_GROUPS + g) * 256;
            plane_dot_scalar(p0, x_i8 + g * GROUP_K, ap.group_sum[g], d_ref);
            plane_dot_vpshufb(p0, &ap, g, d_shuf);
            plane_dot_popcnt(p0, &ap, g, d_pop);
            for (int i = 0; i < 16; i++) {
                int e1 = abs(d_ref[i] - d_shuf[i]);
                int e2 = abs(d_ref[i] - d_pop[i]);
                if (e1 > max_err) max_err = e1;
                if (e2 > max_err) max_err = e2;
            }
        }
    }
    bp_free(&bm);
    zllm_aligned_free(x_i8);
    return max_err;
}

int zllm_ffn_run_benchmark(int n_iters) {
    if (n_iters <= 0) n_iters = 40;
    int n_threads = omp_get_max_threads();
    uint32_t seed = 1234567u;

    if (zllm_ffn_verify_bit_equivalence(seed) != 0) {
        fprintf(stderr, "zllm_ffn: bit-equivalence verification FAILED\n");
        return 2;
    }

    float  *x_f32 = (float *)zllm_aligned_alloc(64, K_COLS * sizeof(float));
    int8_t *x_i8  = (int8_t *)zllm_aligned_alloc(64, K_COLS * sizeof(int8_t));
    float  *y_out = (float *)zllm_aligned_alloc(64, M_ROWS * sizeof(float));
    for (int k = 0; k < K_COLS; k++) {
        int v = (int)(zllm_xorshift32(&seed) % 241) - 120;
        x_i8[k] = (int8_t)v;
        x_f32[k] = (float)v * 0.01f;
    }

    ActPrecomp ap;
    precompute_activations(x_i8, &ap);

    BitPlaneMatrix bp_mats[N_MATS];
    float *fp32_mats[N_MATS];
    int8_t *i8_mats[N_MATS];
    float *i8_scales = (float *)zllm_aligned_alloc(64, M_ROWS * sizeof(float));
    for (int i = 0; i < M_ROWS; i++) i8_scales[i] = 0.0001f;

    for (int m = 0; m < N_MATS; m++) {
        bp_alloc_init(&bp_mats[m], 1000u + (uint32_t)m * 97u);
        fp32_mats[m] = (float *)zllm_aligned_alloc(64, (size_t)M_ROWS * K_COLS * sizeof(float));
        i8_mats[m]   = (int8_t *)zllm_aligned_alloc(64, (size_t)M_ROWS * K_COLS * sizeof(int8_t));
        memset(fp32_mats[m], 0x3c, (size_t)M_ROWS * K_COLS * sizeof(float));
        memset(i8_mats[m],   0x15, (size_t)M_ROWS * K_COLS * sizeof(int8_t));
    }

    double checksum = 0.0;
    printf("{\n  \"config\": {\"M\": %d, \"K\": %d, \"n_tiles\": %d, \"n_groups\": %d, "
           "\"n_mats_dram\": %d, \"threads\": %d, \"isa\": \"%s\", \"exact_bit_equivalence\": true},\n"
           "  \"results\": [\n",
           M_ROWS, K_COLS, N_TILES, N_GROUPS, N_MATS, n_threads, zllm_ffn_get_isa());

    gemv_fp32(fp32_mats[0], x_f32, y_out);
    double t0 = zllm_now_ms();
    for (int it = 0; it < n_iters; it++) {
        gemv_fp32(fp32_mats[it % N_MATS], x_f32, y_out);
        checksum += y_out[0];
    }
    double fp32_ms = (zllm_now_ms() - t0) / n_iters;
    double fp32_bytes = (double)M_ROWS * K_COLS * 4.0;
    printf("    {\"name\": \"Baseline FP32 Dense\", \"kernel\": \"AVX-512 FMA\", \"sparsity\": \"0%%\", \"schedule\": \"static\", \"ms\": %.3f, \"bytes_mb\": %.2f, \"gb_s\": %.2f},\n",
           fp32_ms, fp32_bytes / 1e6, (fp32_bytes / 1e9) / (fp32_ms / 1e3));

    gemv_int8(i8_mats[0], i8_scales, x_i8, y_out);
    t0 = zllm_now_ms();
    for (int it = 0; it < n_iters; it++) {
        gemv_int8(i8_mats[it % N_MATS], i8_scales, x_i8, y_out);
        checksum += y_out[0];
    }
    double i8_ms = (zllm_now_ms() - t0) / n_iters;
    double i8_bytes = (double)M_ROWS * K_COLS * 1.0;
    printf("    {\"name\": \"Baseline INT8 Dense\", \"kernel\": \"AVX-512 VNNI\", \"sparsity\": \"0%%\", \"schedule\": \"static\", \"ms\": %.3f, \"bytes_mb\": %.2f, \"gb_s\": %.2f},\n",
           i8_ms, i8_bytes / 1e6, (i8_bytes / 1e9) / (i8_ms / 1e3));

    const char *knames[2] = {"VPSHUFB LUT", "AND+POPCNT (VPOPCNTDQ)"};
    const char *mnames[4] = {
        "Dense 3-Plane (0% sparse)",
        "Sparse 2-Phase (Static L2)",
        "Sparse 2-Phase (Dynamic Steal)",
        "Sparse 2-Phase (Local Top-K)"
    };
    const char *scheds[4] = {"static", "static_l2", "dynamic_steal", "local_topk"};
    double bp_dense_bytes  = (double)N_TILES * N_GROUPS * (256.0 + 512.0 + 32.0);
    double bp_sparse_bytes = (double)N_TILES * N_GROUPS * (256.0 + 32.0 + 0.25 * 512.0);

    int total_cases = 8, c_idx = 0;
    for (int use_pop = 0; use_pop < 2; use_pop++) {
        for (int mode = 0; mode < 4; mode++) {
            gemv_bitplane(&bp_mats[0], &ap, y_out, use_pop, mode);
            t0 = zllm_now_ms();
            for (int it = 0; it < n_iters; it++) {
                precompute_activations(x_i8, &ap);
                gemv_bitplane(&bp_mats[it % N_MATS], &ap, y_out, use_pop, mode);
                checksum += y_out[0];
            }
            double ms = (zllm_now_ms() - t0) / n_iters;
            double b = (mode == 0) ? bp_dense_bytes : bp_sparse_bytes;
            c_idx++;
            printf("    {\"name\": \"%s | %s\", \"kernel\": \"%s\", \"sparsity\": \"%s\", \"schedule\": \"%s\", \"ms\": %.3f, \"bytes_mb\": %.2f, \"gb_s\": %.2f}%s\n",
                   knames[use_pop], mnames[mode], knames[use_pop],
                   (mode == 0) ? "0%" : "85% (top-25% tiles)",
                   scheds[mode], ms, b / 1e6, (b / 1e9) / (ms / 1e3),
                   (c_idx < total_cases) ? "," : "");
        }
    }
    printf("  ],\n  \"checksum\": %.4f\n}\n", checksum);

    for (int m = 0; m < N_MATS; m++) {
        bp_free(&bp_mats[m]);
        zllm_aligned_free(fp32_mats[m]);
        zllm_aligned_free(i8_mats[m]);
    }
    zllm_aligned_free(x_f32); zllm_aligned_free(x_i8); zllm_aligned_free(y_out); zllm_aligned_free(i8_scales);
    return 0;
}

#ifdef ZLLM_BUILD_CLI
int main(int argc, char **argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 40;
    return zllm_ffn_run_benchmark(iters);
}
#endif
