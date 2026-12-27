/*
 * zllm_runtime.c — Standalone Zero-Dependency C11 + OpenMP `.zllm` v1 Inference Engine (`v0.6.0`)
 *
 * Directly memory-maps (mmap / MapViewOfFile) a 64B-aligned `.zllm` v1 binary model and
 * executes the complete Qwen2 / Llama Transformer forward pass natively in C:
 *   - FP16 Token Embeddings (with tied lm_head support)
 *   - RMSNorm (FP32)
 *   - GQA Attention with per-row INT8 (or FP16) projections, optional Q/K/V biases, and RoPE
 *   - SwiGLU FFN using zLLM's exact 3-Plane Dyadic Bit-Plane layout (`bp3_plane0`, `bp3_plane12`,
 *     `bp3_scales`) matching `csrc/bitplane_ffn.c` and `python/zllm/zllm_format.py`
 *   - Final RMSNorm + FP16 lm_head argmax decoding
 *
 * Build:
 *   make build   (produces build/zllm-run or build/zllm-run.exe)
 * Usage:
 *   ./build/zllm-run model.zllm --tokens "151644,8948,198" --steps 16 --threads 8
 */

#include "common.h"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* -------------------------------------------------------------------------- */
/* 1. .zllm v1 Binary Header & Zero-Copy mmap Container                       */
/* -------------------------------------------------------------------------- */

#pragma pack(push, 1)
typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t alignment;
    uint32_t flags;
    uint64_t manifest_len;
    uint64_t data_offset;
} ZllmHeader;
#pragma pack(pop)

typedef struct {
    int   vocab_size;
    int   hidden_size;
    int   intermediate_size;
    int   num_layers;
    int   num_heads;
    int   num_kv_heads;
    int   head_dim;
    float rms_norm_eps;
    float rope_theta;
    int   tie_word_embeddings;
    int   eos_token_id;
} ZllmConfig;

typedef struct {
    const uint8_t *base;
    size_t         file_size;
    uint64_t       data_offset;
    const char    *manifest;
    size_t         manifest_len;
#ifdef _WIN32
    HANDLE         hFile;
    HANDLE         hMap;
#else
    int            fd;
#endif
} ZllmMmap;

static int zllm_mmap_open(const char *path, ZllmMmap *m) {
    memset(m, 0, sizeof(*m));
#ifdef _WIN32
    m->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (m->hFile == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->hFile, &sz)) { CloseHandle(m->hFile); return -1; }
    m->file_size = (size_t)sz.QuadPart;
    m->hMap = CreateFileMappingA(m->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->hMap) { CloseHandle(m->hFile); return -1; }
    m->base = (const uint8_t *)MapViewOfFile(m->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!m->base) { CloseHandle(m->hMap); CloseHandle(m->hFile); return -1; }
#else
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return -1;
    struct stat st;
    if (fstat(m->fd, &st) != 0) { close(m->fd); return -1; }
    m->file_size = (size_t)st.st_size;
    void *p = mmap(NULL, m->file_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (p == MAP_FAILED) { close(m->fd); return -1; }
    m->base = (const uint8_t *)p;
#endif
    if (m->file_size < sizeof(ZllmHeader)) return -2;
    ZllmHeader hdr;
    memcpy(&hdr, m->base, sizeof(hdr));
    if (memcmp(hdr.magic, "ZLLM", 4) != 0 || hdr.version != 1) return -3;
    if (sizeof(ZllmHeader) + hdr.manifest_len > m->file_size) return -4;
    m->manifest     = (const char *)(m->base + sizeof(ZllmHeader));
    m->manifest_len = (size_t)hdr.manifest_len;
    m->data_offset  = hdr.data_offset;
    return 0;
}

static void zllm_mmap_close(ZllmMmap *m) {
#ifdef _WIN32
    if (m->base) UnmapViewOfFile(m->base);
    if (m->hMap) CloseHandle(m->hMap);
    if (m->hFile && m->hFile != INVALID_HANDLE_VALUE) CloseHandle(m->hFile);
#else
    if (m->base) munmap((void *)m->base, m->file_size);
    if (m->fd >= 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
}

/* -------------------------------------------------------------------------- */
/* 2. Minimal Zero-Dependency JSON Manifest Extractor                         */
/* -------------------------------------------------------------------------- */

static const char *find_json_key(const char *buf, size_t len, const char *key) {
    char pat[256];
    int plen = snprintf(pat, sizeof(pat), "\"%s\":", key);
    if (plen <= 0 || (size_t)plen >= len) return NULL;
    const char *end = buf + len - (size_t)plen;
    for (const char *p = buf; p <= end; p++) {
        if (*p == '"' && memcmp(p, pat, (size_t)plen) == 0) {
            return p + plen;
        }
    }
    return NULL;
}

static double parse_json_number(const char *buf, size_t len, const char *key, double def_val) {
    const char *p = find_json_key(buf, len, key);
    if (!p) return def_val;
    while (*p == ' ' || *p == '\t' || *p == '[') p++;
    if (*p == 'n') return def_val; /* null */
    return strtod(p, NULL);
}

static int parse_json_bool(const char *buf, size_t len, const char *key, int def_val) {
    const char *p = find_json_key(buf, len, key);
    if (!p) return def_val;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

static const void *find_tensor_ptr(const ZllmMmap *m, const char *name, uint64_t *out_nbytes) {
    const char *t_sec = find_json_key(m->manifest, m->manifest_len, "tensors");
    if (!t_sec) return NULL;
    size_t rem = (size_t)((m->manifest + m->manifest_len) - t_sec);
    const char *entry = find_json_key(t_sec, rem, name);
    if (!entry) return NULL;
    size_t erem = (size_t)((m->manifest + m->manifest_len) - entry);
    /* Limit search to the closing brace of this tensor entry */
    const char *brace = (const char *)memchr(entry, '}', erem);
    if (!brace) return NULL;
    size_t elen = (size_t)(brace - entry);

    const char *off_p = find_json_key(entry, elen, "offset");
    const char *nb_p  = find_json_key(entry, elen, "nbytes");
    if (!off_p || !nb_p) return NULL;
    uint64_t rel_off = strtoull(off_p, NULL, 10);
    uint64_t nbytes  = strtoull(nb_p, NULL, 10);
    if (m->data_offset + rel_off + nbytes > m->file_size) return NULL;
    if (out_nbytes) *out_nbytes = nbytes;
    return (const void *)(m->base + m->data_offset + rel_off);
}

/* -------------------------------------------------------------------------- */
/* 3. Model Weight Pointers & Quantized Kernels                               */
/* -------------------------------------------------------------------------- */

typedef struct {
    const int8_t   *q;
    const uint16_t *scales;
    const uint16_t *fp16; /* non-NULL if stored in FP16 instead of INT8 */
    const uint16_t *bias; /* optional FP16 bias (Qwen2.5 Q/K/V) */
} LinearWeight;

typedef struct {
    const uint8_t  *plane0;
    const uint8_t  *plane12;
    const uint16_t *scales;
} BitPlaneWeight;

typedef struct {
    const float    *in_norm;
    const float    *post_norm;
    LinearWeight    wq, wk, wv, wo;
    BitPlaneWeight  w_gate, w_up, w_down;
} LayerWeights;

typedef struct {
    ZllmConfig      cfg;
    const uint16_t *embed_tokens;
    const float    *final_norm;
    const uint16_t *lm_head;
    LayerWeights   *layers;
} ZllmModel;

static int load_linear_weight(const ZllmMmap *m, const char *prefix, LinearWeight *lw, int required) {
    memset(lw, 0, sizeof(*lw));
    char k1[192], k2[192], k3[192], kb[192];
    snprintf(k1, sizeof(k1), "%s.int8", prefix);
    snprintf(k2, sizeof(k2), "%s.scales", prefix);
    snprintf(k3, sizeof(k3), "%s.weight", prefix);
    snprintf(kb, sizeof(kb), "%s.bias", prefix);

    lw->q      = (const int8_t *)find_tensor_ptr(m, k1, NULL);
    lw->scales = (const uint16_t *)find_tensor_ptr(m, k2, NULL);
    if (!lw->q || !lw->scales) {
        lw->q = NULL;
        lw->scales = NULL;
        lw->fp16 = (const uint16_t *)find_tensor_ptr(m, k3, NULL);
    }
    lw->bias = (const uint16_t *)find_tensor_ptr(m, kb, NULL);
    if (required && !lw->q && !lw->fp16) {
        fprintf(stderr, "zllm-run: missing linear weight %s\n", prefix);
        return -1;
    }
    return 0;
}

static int load_bp3_weight(const ZllmMmap *m, const char *prefix, BitPlaneWeight *bw) {
    char k0[192], k12[192], ks[192];
    snprintf(k0,  sizeof(k0),  "%s.plane0", prefix);
    snprintf(k12, sizeof(k12), "%s.plane12", prefix);
    snprintf(ks,  sizeof(ks),  "%s.scales", prefix);
    bw->plane0  = (const uint8_t *)find_tensor_ptr(m, k0, NULL);
    bw->plane12 = (const uint8_t *)find_tensor_ptr(m, k12, NULL);
    bw->scales  = (const uint16_t *)find_tensor_ptr(m, ks, NULL);
    if (!bw->plane0 || !bw->plane12 || !bw->scales) {
        fprintf(stderr, "zllm-run: missing 3-plane FFN weight %s\n", prefix);
        return -1;
    }
    return 0;
}

static int zllm_model_bind(const ZllmMmap *m, ZllmModel *mdl) {
    memset(mdl, 0, sizeof(*mdl));
    const char *cfg_p = find_json_key(m->manifest, m->manifest_len, "config");
    if (!cfg_p) { fprintf(stderr, "zllm-run: missing config in manifest\n"); return -1; }
    size_t crem = (size_t)((m->manifest + m->manifest_len) - cfg_p);

    mdl->cfg.vocab_size          = (int)parse_json_number(cfg_p, crem, "vocab_size", 0);
    mdl->cfg.hidden_size         = (int)parse_json_number(cfg_p, crem, "hidden_size", 0);
    mdl->cfg.intermediate_size   = (int)parse_json_number(cfg_p, crem, "intermediate_size", 0);
    mdl->cfg.num_layers          = (int)parse_json_number(cfg_p, crem, "num_hidden_layers", 0);
    mdl->cfg.num_heads           = (int)parse_json_number(cfg_p, crem, "num_attention_heads", 0);
    mdl->cfg.num_kv_heads        = (int)parse_json_number(cfg_p, crem, "num_key_value_heads", mdl->cfg.num_heads);
    mdl->cfg.head_dim            = (int)parse_json_number(cfg_p, crem, "head_dim", mdl->cfg.hidden_size / (mdl->cfg.num_heads ? mdl->cfg.num_heads : 1));
    mdl->cfg.rms_norm_eps        = (float)parse_json_number(cfg_p, crem, "rms_norm_eps", 1e-6);
    mdl->cfg.rope_theta          = (float)parse_json_number(cfg_p, crem, "rope_theta", 1000000.0);
    mdl->cfg.tie_word_embeddings = parse_json_bool(cfg_p, crem, "tie_word_embeddings", 1);
    mdl->cfg.eos_token_id        = (int)parse_json_number(cfg_p, crem, "eos_token_id", -1);

    mdl->embed_tokens = (const uint16_t *)find_tensor_ptr(m, "model.embed_tokens.weight", NULL);
    mdl->final_norm   = (const float *)find_tensor_ptr(m, "model.norm.weight", NULL);
    mdl->lm_head      = (const uint16_t *)find_tensor_ptr(m, "lm_head.weight", NULL);
    if (!mdl->lm_head && mdl->cfg.tie_word_embeddings) {
        mdl->lm_head = mdl->embed_tokens;
    }
    if (!mdl->embed_tokens || !mdl->final_norm || !mdl->lm_head) {
        fprintf(stderr, "zllm-run: missing embed_tokens / final_norm / lm_head\n");
        return -1;
    }

    mdl->layers = (LayerWeights *)calloc((size_t)mdl->cfg.num_layers, sizeof(LayerWeights));
    for (int l = 0; l < mdl->cfg.num_layers; l++) {
        char buf[192];
        snprintf(buf, sizeof(buf), "model.layers.%d.input_layernorm.weight", l);
        mdl->layers[l].in_norm = (const float *)find_tensor_ptr(m, buf, NULL);
        snprintf(buf, sizeof(buf), "model.layers.%d.post_attention_layernorm.weight", l);
        mdl->layers[l].post_norm = (const float *)find_tensor_ptr(m, buf, NULL);
        if (!mdl->layers[l].in_norm || !mdl->layers[l].post_norm) return -1;

        snprintf(buf, sizeof(buf), "model.layers.%d.self_attn.q_proj", l);
        if (load_linear_weight(m, buf, &mdl->layers[l].wq, 1) != 0) return -1;
        snprintf(buf, sizeof(buf), "model.layers.%d.self_attn.k_proj", l);
        if (load_linear_weight(m, buf, &mdl->layers[l].wk, 1) != 0) return -1;
        snprintf(buf, sizeof(buf), "model.layers.%d.self_attn.v_proj", l);
        if (load_linear_weight(m, buf, &mdl->layers[l].wv, 1) != 0) return -1;
        snprintf(buf, sizeof(buf), "model.layers.%d.self_attn.o_proj", l);
        if (load_linear_weight(m, buf, &mdl->layers[l].wo, 1) != 0) return -1;

        snprintf(buf, sizeof(buf), "model.layers.%d.mlp.gate_proj", l);
        if (load_bp3_weight(m, buf, &mdl->layers[l].w_gate) != 0) return -1;
        snprintf(buf, sizeof(buf), "model.layers.%d.mlp.up_proj", l);
        if (load_bp3_weight(m, buf, &mdl->layers[l].w_up) != 0) return -1;
        snprintf(buf, sizeof(buf), "model.layers.%d.mlp.down_proj", l);
        if (load_bp3_weight(m, buf, &mdl->layers[l].w_down) != 0) return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 4. Math Kernels (RMSNorm, INT8/FP16 GEMV, 3-Plane Bit-Plane GEMV, RoPE)    */
/* -------------------------------------------------------------------------- */

static void rmsnorm_fp32(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void matvec_linear(float *out, const float *x, const LinearWeight *w, int M, int K) {
    if (w->q) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < M; r++) {
            const int8_t *row = w->q + (size_t)r * (size_t)K;
            float acc = 0.0f;
            int k = 0;
#if ZLLM_HAS_AVX2
            __m256 vacc0 = _mm256_setzero_ps();
            __m256 vacc1 = _mm256_setzero_ps();
            for (; k + 15 < K; k += 16) {
                __m128i q8 = _mm_loadu_si128((const __m128i *)(row + k));
                __m256i i0 = _mm256_cvtepi8_epi32(q8);
                __m256i i1 = _mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8));
                __m256 f0  = _mm256_cvtepi32_ps(i0);
                __m256 f1  = _mm256_cvtepi32_ps(i1);
                vacc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + k), vacc0);
                vacc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + k + 8), vacc1);
            }
            __m256 vsum = _mm256_add_ps(vacc0, vacc1);
            __m128 lo = _mm256_castps256_ps128(vsum);
            __m128 hi = _mm256_extractf128_ps(vsum, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc = _mm_cvtss_f32(s4);
#endif
            for (; k < K; k++) acc += (float)row[k] * x[k];
            float val = acc * zllm_fp16_to_fp32(w->scales[r]);
            if (w->bias) val += zllm_fp16_to_fp32(w->bias[r]);
            out[r] = val;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < M; r++) {
            const uint16_t *row = w->fp16 + (size_t)r * (size_t)K;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += zllm_fp16_to_fp32(row[k]) * x[k];
            if (w->bias) acc += zllm_fp16_to_fp32(w->bias[r]);
            out[r] = acc;
        }
    }
}

/*
 * Fast 3-Plane Dyadic Bit-Plane GEMV matching `csrc/bitplane_ffn.c`:
 *   Weight levels: {-7, -5, -3, -1, +1, +3, +5, +7} * scale
 *   = scale * (4*(2*p0 - 1) + 2*(2*p1 - 1) + 1*(2*p2 - 1))
 *   = scale * (8*dot(p0,x) + 4*dot(p1,x) + 2*dot(p2,x) - 7*sum(x))
 *
 * Using 4-bit LUT over pre-summed nibble activations (16 floats per 4-elem block)
 * gives O(K/4) scalar adds per plane with zero bit-unpacking branches!
 */
static void matvec_bitplane3(
    float *out,
    const float *x,
    const BitPlaneWeight *bw,
    int M,
    int K,
    float *nib_lut_scratch, /* [K/4 * 16] floats */
    float *grp_sum_scratch  /* [K/128] floats */
) {
    const int n_tiles  = M / 16;
    const int n_groups = K / 128;
    const int n_nib    = K / 4;

    /* Precompute 16-entry nibble LUT for every 4 elements of x (amortized across all M rows!) */
    for (int nb = 0; nb < n_nib; nb++) {
        const float a0 = x[nb * 4 + 0];
        const float a1 = x[nb * 4 + 1];
        const float a2 = x[nb * 4 + 2];
        const float a3 = x[nb * 4 + 3];
        float *lut = nib_lut_scratch + (size_t)nb * 16;
        lut[0]  = 0.0f;
        lut[1]  = a0;
        lut[2]  = a1;
        lut[3]  = a0 + a1;
        lut[4]  = a2;
        lut[5]  = a2 + a0;
        lut[6]  = a2 + a1;
        lut[7]  = a2 + a0 + a1;
        lut[8]  = a3;
        lut[9]  = a3 + a0;
        lut[10] = a3 + a1;
        lut[11] = a3 + a0 + a1;
        lut[12] = a3 + a2;
        lut[13] = a3 + a2 + a0;
        lut[14] = a3 + a2 + a1;
        lut[15] = a3 + a2 + a0 + a1;
    }
    for (int g = 0; g < n_groups; g++) {
        float s = 0.0f;
        const float *xg = x + g * 128;
        for (int i = 0; i < 128; i++) s += xg[i];
        grp_sum_scratch[g] = s;
    }

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_tiles; t++) {
        float acc[16];
        for (int r = 0; r < 16; r++) acc[r] = 0.0f;

        for (int g = 0; g < n_groups; g++) {
            const size_t tg = (size_t)t * (size_t)n_groups + (size_t)g;
            const uint8_t  *p0_base  = bw->plane0  + tg * 256;
            const uint8_t  *p12_base = bw->plane12 + tg * 512;
            const uint16_t *sc_base  = bw->scales  + tg * 16;
            const float    *lut_g    = nib_lut_scratch + (size_t)g * 32 * 16;
            const float     gsum7    = 7.0f * grp_sum_scratch[g];

            for (int r = 0; r < 16; r++) {
                const uint8_t *r0 = p0_base  + r * 16;
                const uint8_t *r1 = p12_base + r * 16;
                const uint8_t *r2 = p12_base + (16 + r) * 16;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                for (int b = 0; b < 16; b++) {
                    const float *l_lo = lut_g + (size_t)(b * 2) * 16;
                    const float *l_hi = lut_g + (size_t)(b * 2 + 1) * 16;
                    uint8_t b0 = r0[b], b1 = r1[b], b2 = r2[b];
                    d0 += l_lo[b0 & 0x0F] + l_hi[b0 >> 4];
                    d1 += l_lo[b1 & 0x0F] + l_hi[b1 >> 4];
                    d2 += l_lo[b2 & 0x0F] + l_hi[b2 >> 4];
                }
                float sc = zllm_fp16_to_fp32(sc_base[r]);
                acc[r] += sc * (8.0f * d0 + 4.0f * d1 + 2.0f * d2 - gsum7);
            }
        }
        for (int r = 0; r < 16; r++) out[t * 16 + r] = acc[r];
    }
}

static void apply_rope_vec(float *vec, int n_heads, int head_dim, int pos, float rope_theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float freq  = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        for (int h = 0; h < n_heads; h++) {
            float *vh = vec + h * head_dim;
            float x1 = vh[i];
            float x2 = vh[i + half];
            vh[i]        = x1 * c - x2 * s;
            vh[i + half] = x2 * c + x1 * s;
        }
    }
}

static int lm_head_argmax_fp16(const float *x, const uint16_t *emb, int V, int D) {
    float best_val = -1e30f;
    int   best_id  = 0;

    #pragma omp parallel
    {
        float local_val = -1e30f;
        int   local_id  = 0;
        #pragma omp for schedule(static) nowait
        for (int v = 0; v < V; v++) {
            const uint16_t *row = emb + (size_t)v * (size_t)D;
            float acc = 0.0f;
            int k = 0;
#if ZLLM_HAS_AVX2 && defined(__F16C__)
            __m256 vacc0 = _mm256_setzero_ps();
            __m256 vacc1 = _mm256_setzero_ps();
            for (; k + 15 < D; k += 16) {
                __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + k)));
                __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + k + 8)));
                vacc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + k), vacc0);
                vacc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + k + 8), vacc1);
            }
            __m256 vsum = _mm256_add_ps(vacc0, vacc1);
            __m128 lo = _mm256_castps256_ps128(vsum);
            __m128 hi = _mm256_extractf128_ps(vsum, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc = _mm_cvtss_f32(s4);
#endif
            for (; k < D; k++) acc += zllm_fp16_to_fp32(row[k]) * x[k];
            if (acc > local_val) {
                local_val = acc;
                local_id  = v;
            }
        }
        #pragma omp critical
        {
            if (local_val > best_val) {
                best_val = local_val;
                best_id  = local_id;
            }
        }
    }
    return best_id;
}

/* -------------------------------------------------------------------------- */
/* 5. Runtime State & Full Forward Step                                       */
/* -------------------------------------------------------------------------- */

typedef struct {
    int    max_seq;
    float *x, *xb, *xb2;
    float *q, *k, *v, *att_scores;
    float *hb, *hb2;
    float *nib_lut;
    float *grp_sum;
    float *key_cache;   /* [L, max_seq, kv_dim] */
    float *value_cache; /* [L, max_seq, kv_dim] */
} RunState;

static void run_state_alloc(RunState *s, const ZllmConfig *c, int max_seq) {
    int D = c->hidden_size;
    int F = c->intermediate_size;
    int kv_dim = c->num_kv_heads * c->head_dim;
    int max_k = (D > F) ? D : F;
    s->max_seq     = max_seq;
    s->x           = (float *)zllm_aligned_alloc(64, (size_t)D * sizeof(float));
    s->xb          = (float *)zllm_aligned_alloc(64, (size_t)D * sizeof(float));
    s->xb2         = (float *)zllm_aligned_alloc(64, (size_t)D * sizeof(float));
    s->q           = (float *)zllm_aligned_alloc(64, (size_t)c->num_heads * (size_t)c->head_dim * sizeof(float));
    s->k           = (float *)zllm_aligned_alloc(64, (size_t)kv_dim * sizeof(float));
    s->v           = (float *)zllm_aligned_alloc(64, (size_t)kv_dim * sizeof(float));
    s->att_scores  = (float *)zllm_aligned_alloc(64, (size_t)c->num_heads * (size_t)max_seq * sizeof(float));
    s->hb          = (float *)zllm_aligned_alloc(64, (size_t)F * sizeof(float));
    s->hb2         = (float *)zllm_aligned_alloc(64, (size_t)F * sizeof(float));
    s->nib_lut     = (float *)zllm_aligned_alloc(64, (size_t)(max_k / 4) * 16 * sizeof(float));
    s->grp_sum     = (float *)zllm_aligned_alloc(64, (size_t)(max_k / 128 + 1) * sizeof(float));
    s->key_cache   = (float *)zllm_aligned_alloc(64, (size_t)c->num_layers * (size_t)max_seq * (size_t)kv_dim * sizeof(float));
    s->value_cache = (float *)zllm_aligned_alloc(64, (size_t)c->num_layers * (size_t)max_seq * (size_t)kv_dim * sizeof(float));
}

static void run_state_free(RunState *s) {
    zllm_aligned_free(s->x);
    zllm_aligned_free(s->xb);
    zllm_aligned_free(s->xb2);
    zllm_aligned_free(s->q);
    zllm_aligned_free(s->k);
    zllm_aligned_free(s->v);
    zllm_aligned_free(s->att_scores);
    zllm_aligned_free(s->hb);
    zllm_aligned_free(s->hb2);
    zllm_aligned_free(s->nib_lut);
    zllm_aligned_free(s->grp_sum);
    zllm_aligned_free(s->key_cache);
    zllm_aligned_free(s->value_cache);
}

static int forward_token(const ZllmModel *mdl, RunState *s, int token_id, int pos, int compute_logits) {
    const ZllmConfig *c = &mdl->cfg;
    const int D = c->hidden_size;
    const int F = c->intermediate_size;
    const int q_dim  = c->num_heads * c->head_dim;
    const int kv_dim = c->num_kv_heads * c->head_dim;
    const int kv_mul = c->num_heads / c->num_kv_heads;
    const float inv_sqrt_d = 1.0f / sqrtf((float)c->head_dim);

    if (token_id < 0 || token_id >= c->vocab_size) token_id = 0;
    const uint16_t *emb_row = mdl->embed_tokens + (size_t)token_id * (size_t)D;
    for (int i = 0; i < D; i++) s->x[i] = zllm_fp16_to_fp32(emb_row[i]);

    for (int l = 0; l < c->num_layers; l++) {
        const LayerWeights *lw = &mdl->layers[l];
        rmsnorm_fp32(s->xb, s->x, lw->in_norm, D, c->rms_norm_eps);

        matvec_linear(s->q, s->xb, &lw->wq, q_dim, D);
        matvec_linear(s->k, s->xb, &lw->wk, kv_dim, D);
        matvec_linear(s->v, s->xb, &lw->wv, kv_dim, D);

        apply_rope_vec(s->q, c->num_heads, c->head_dim, pos, c->rope_theta);
        apply_rope_vec(s->k, c->num_kv_heads, c->head_dim, pos, c->rope_theta);

        size_t layer_off = (size_t)l * (size_t)s->max_seq * (size_t)kv_dim;
        float *kc_pos = s->key_cache   + layer_off + (size_t)pos * (size_t)kv_dim;
        float *vc_pos = s->value_cache + layer_off + (size_t)pos * (size_t)kv_dim;
        memcpy(kc_pos, s->k, (size_t)kv_dim * sizeof(float));
        memcpy(vc_pos, s->v, (size_t)kv_dim * sizeof(float));

        /* Multi-head GQA causal attention */
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < c->num_heads; h++) {
            const float *qh = s->q + h * c->head_dim;
            float *att = s->att_scores + (size_t)h * (size_t)s->max_seq;
            int kvh = h / kv_mul;

            float max_s = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const float *kh = s->key_cache + layer_off + (size_t)t * (size_t)kv_dim + kvh * c->head_dim;
                float dot = 0.0f;
                for (int d = 0; d < c->head_dim; d++) dot += qh[d] * kh[d];
                dot *= inv_sqrt_d;
                att[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int t = 0; t <= pos; t++) {
                att[t] = expf(att[t] - max_s);
                sum_e += att[t];
            }
            float inv_e = 1.0f / sum_e;
            for (int t = 0; t <= pos; t++) att[t] *= inv_e;

            float *oh = s->xb + h * c->head_dim;
            for (int d = 0; d < c->head_dim; d++) oh[d] = 0.0f;
            for (int t = 0; t <= pos; t++) {
                const float *vh = s->value_cache + layer_off + (size_t)t * (size_t)kv_dim + kvh * c->head_dim;
                float a = att[t];
                for (int d = 0; d < c->head_dim; d++) oh[d] += a * vh[d];
            }
        }

        matvec_linear(s->xb2, s->xb, &lw->wo, D, q_dim);
        for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];

        /* SwiGLU FFN with zLLM 3-Plane Bit-Plane weights */
        rmsnorm_fp32(s->xb, s->x, lw->post_norm, D, c->rms_norm_eps);
        matvec_bitplane3(s->hb,  s->xb, &lw->w_gate, F, D, s->nib_lut, s->grp_sum);
        matvec_bitplane3(s->hb2, s->xb, &lw->w_up,   F, D, s->nib_lut, s->grp_sum);
        for (int i = 0; i < F; i++) {
            float g = s->hb[i];
            s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i];
        }
        matvec_bitplane3(s->xb2, s->hb, &lw->w_down, D, F, s->nib_lut, s->grp_sum);
        for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];
    }

    if (!compute_logits) return -1;
    rmsnorm_fp32(s->xb, s->x, mdl->final_norm, D, c->rms_norm_eps);
    return lm_head_argmax_fp16(s->xb, mdl->lm_head, c->vocab_size, D);
}

/* -------------------------------------------------------------------------- */
/* 6. Standalone CLI (`zllm-run`)                                             */
/* -------------------------------------------------------------------------- */

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.zllm> [--tokens \"1,2,3\"] [--steps 16] [--threads 0]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *tokens_str = "1";
    int steps   = 16;
    int threads = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_str = argv[++i];
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif

    double t_open0 = zllm_now_ms();
    ZllmMmap mm;
    if (zllm_mmap_open(model_path, &mm) != 0) {
        fprintf(stderr, "zllm-run: failed to mmap %s\n", model_path);
        return 1;
    }
    ZllmModel mdl;
    if (zllm_model_bind(&mm, &mdl) != 0) {
        zllm_mmap_close(&mm);
        return 1;
    }
    double open_ms = zllm_now_ms() - t_open0;

    /* Parse comma-separated prompt token IDs */
    int prompt[4096];
    int n_prompt = 0;
    const char *p = tokens_str;
    while (*p && n_prompt < 4096) {
        char *endp = NULL;
        long id = strtol(p, &endp, 10);
        if (endp == p) break;
        prompt[n_prompt++] = (int)id;
        p = (*endp == ',') ? endp + 1 : endp;
    }
    if (n_prompt == 0) { prompt[0] = 1; n_prompt = 1; }

    int max_seq = n_prompt + steps + 16;
    RunState state;
    run_state_alloc(&state, &mdl.cfg, max_seq);

    printf("[zllm-run] Model: %s | L=%d D=%d F=%d H=%d/%d V=%d | threads=%d | mmap=%.2f ms\n",
           model_path, mdl.cfg.num_layers, mdl.cfg.hidden_size, mdl.cfg.intermediate_size,
           mdl.cfg.num_heads, mdl.cfg.num_kv_heads, mdl.cfg.vocab_size,
           omp_get_max_threads(), open_ms);

    double t_pref0 = zllm_now_ms();
    int next_tok = 0;
    for (int i = 0; i < n_prompt; i++) {
        next_tok = forward_token(&mdl, &state, prompt[i], i, (i == n_prompt - 1));
    }
    double pref_ms = zllm_now_ms() - t_pref0;

    int gen_ids[2048];
    int n_gen = 0;
    if (steps > 0) gen_ids[n_gen++] = next_tok;

    double t_dec0 = zllm_now_ms();
    int pos = n_prompt;
    for (int s = 1; s < steps && n_gen < 2048; s++) {
        if (mdl.cfg.eos_token_id >= 0 && next_tok == mdl.cfg.eos_token_id) break;
        next_tok = forward_token(&mdl, &state, next_tok, pos++, 1);
        gen_ids[n_gen++] = next_tok;
    }
    double dec_ms = zllm_now_ms() - t_dec0;

    double dec_tok_s = (n_gen > 1 && dec_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / dec_ms) : 0.0;
    printf("[zllm-run] Prefill: %d tok in %.1f ms (%.2f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s)\n",
           n_prompt, pref_ms, (double)n_prompt * 1000.0 / (pref_ms > 1e-6 ? pref_ms : 1.0),
           n_gen, dec_ms, dec_tok_s);
    printf("TOKENS:");
    for (int i = 0; i < n_gen; i++) printf("%s%d", (i == 0 ? " " : ","), gen_ids[i]);
    printf("\n");

    run_state_free(&state);
    free(mdl.layers);
    zllm_mmap_close(&mm);
    return 0;
}
