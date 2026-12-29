/*
 * zllm_runtime.c — Standalone Zero-Dependency C11 + OpenMP + SIMD `.zllm` v1 Engine (`v0.7.0`)
 *
 * Directly memory-maps (mmap / MapViewOfFile) a 64B-aligned `.zllm` v1 binary model and
 * executes the complete Qwen2 / Llama Transformer forward pass natively in C:
 *   - Embedded zero-dependency BPE Tokenizer (`--prompt "Hello"`, `--chat`, streaming UTF-8 output)
 *   - FP16 Token Embeddings (with tied lm_head support)
 *   - RMSNorm (FP32)
 *   - GQA Attention with per-row INT8 AVX2 (or FP16) projections, optional Q/K/V biases, and RoPE
 *   - SwiGLU FFN using AVX-512 VPOPCNTDQ / AVX2 VPSHUFB LUT 3-Plane Bit-Plane kernels
 *     with optional 2-Phase Tile-Sparse routing (`--keep-ratio 0.25`)
 *   - Two-Stage Plane-0 `lm_head` Screening (`--lm-tiles 512 --pin-tokens 8192`) cutting
 *     lm_head DRAM traffic by ~85% on 151k-vocab models
 *
 * Build:
 *   make build   (produces build/zllm-run or build/zllm-run.exe)
 * Usage:
 *   ./build/zllm-run model.zllm --prompt "What is 2+2?" --chat --steps 32 --threads 12
 */

#include "common.h"
#include "zllm_cuda.h"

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
    int   ffn_hadamard;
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
        if (*p == '"' && memcmp(p, pat, (size_t)plen) == 0) return p + plen;
    }
    return NULL;
}

static double parse_json_number(const char *buf, size_t len, const char *key, double def_val) {
    const char *p = find_json_key(buf, len, key);
    if (!p) return def_val;
    while (*p == ' ' || *p == '\t' || *p == '[') p++;
    if (*p == 'n') return def_val;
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
/* 3. Embedded Zero-Dependency BPE Tokenizer                                  */
/* -------------------------------------------------------------------------- */

typedef struct {
    int             vocab_size;
    const uint8_t  *bytes;
    const uint32_t *offsets;
    const int32_t  *ranks;
    int            *ht_ids;    /* open-addressing hash table -> token_id (-1 empty) */
    uint32_t        ht_mask;
    int             byte_tok[256];
} ZllmVocab;

static uint64_t fnv1a_bytes(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void vocab_build_hash(ZllmVocab *v) {
    uint32_t cap = 1;
    while (cap < (uint32_t)v->vocab_size * 2u) cap <<= 1;
    v->ht_mask = cap - 1;
    v->ht_ids  = (int *)malloc((size_t)cap * sizeof(int));
    for (uint32_t i = 0; i < cap; i++) v->ht_ids[i] = -1;
    for (int b = 0; b < 256; b++) v->byte_tok[b] = -1;

    for (int tid = 0; tid < v->vocab_size; tid++) {
        uint32_t s = v->offsets[tid];
        uint32_t e = v->offsets[tid + 1];
        uint32_t l = e - s;
        if (l == 0) continue;
        if (l == 1 && v->ranks[tid] >= 0 && v->byte_tok[v->bytes[s]] == -1) {
            v->byte_tok[v->bytes[s]] = tid;
        }
        uint32_t slot = (uint32_t)(fnv1a_bytes(v->bytes + s, l) & v->ht_mask);
        while (v->ht_ids[slot] != -1) {
            int cur = v->ht_ids[slot];
            uint32_t cs = v->offsets[cur], cl = v->offsets[cur + 1] - cs;
            if (cl == l && memcmp(v->bytes + cs, v->bytes + s, l) == 0) break;
            slot = (slot + 1) & v->ht_mask;
        }
        if (v->ht_ids[slot] == -1) v->ht_ids[slot] = tid;
    }
}

static int vocab_lookup(const ZllmVocab *v, const uint8_t *data, size_t len) {
    if (!v->ht_ids || len == 0) return -1;
    uint32_t slot = (uint32_t)(fnv1a_bytes(data, len) & v->ht_mask);
    while (v->ht_ids[slot] != -1) {
        int cur = v->ht_ids[slot];
        uint32_t cs = v->offsets[cur], cl = v->offsets[cur + 1] - cs;
        if (cl == len && memcmp(v->bytes + cs, data, len) == 0) return cur;
        slot = (slot + 1) & v->ht_mask;
    }
    return -1;
}

static int vocab_encode_bpe(const ZllmVocab *v, const char *text, int *out_ids, int max_out) {
    size_t n_bytes = strlen(text);
    if (n_bytes == 0 || max_out <= 0) return 0;

    int n = 0;
    for (size_t i = 0; i < n_bytes && n < max_out; i++) {
        uint8_t b = (uint8_t)text[i];
        int tid = v->byte_tok[b];
        if (tid < 0) tid = vocab_lookup(v, &b, 1);
        if (tid >= 0) out_ids[n++] = tid;
    }

    uint8_t merge_buf[512];
    for (;;) {
        int best_rank = 0x7FFFFFFF;
        int best_idx  = -1;
        int best_tid  = -1;

        for (int i = 0; i + 1 < n; i++) {
            uint32_t s0 = v->offsets[out_ids[i]],     l0 = v->offsets[out_ids[i] + 1] - s0;
            uint32_t s1 = v->offsets[out_ids[i + 1]], l1 = v->offsets[out_ids[i + 1] + 1] - s1;
            if (l0 + l1 > sizeof(merge_buf)) continue;
            memcpy(merge_buf,      v->bytes + s0, l0);
            memcpy(merge_buf + l0, v->bytes + s1, l1);
            int tid = vocab_lookup(v, merge_buf, l0 + l1);
            if (tid >= 0 && v->ranks[tid] >= 0 && v->ranks[tid] < best_rank) {
                best_rank = v->ranks[tid];
                best_idx  = i;
                best_tid  = tid;
            }
        }
        if (best_idx < 0) break;
        out_ids[best_idx] = best_tid;
        for (int i = best_idx + 1; i + 1 < n; i++) out_ids[i] = out_ids[i + 1];
        n--;
    }
    return n;
}

static void vocab_print_token(const ZllmVocab *v, int tid) {
    if (!v->bytes || !v->offsets || tid < 0 || tid >= v->vocab_size) return;
    uint32_t s = v->offsets[tid], l = v->offsets[tid + 1] - s;
    if (l > 0) fwrite(v->bytes + s, 1, l, stdout);
}

/* -------------------------------------------------------------------------- */
/* 4. Model Weight Pointers & SIMD Kernels (AVX-512 VPOPCNTDQ / AVX2 VPSHUFB) */
/* -------------------------------------------------------------------------- */

typedef struct {
    const uint8_t  *q4;
    const uint16_t *q4_scales;
    const int8_t   *q;
    const uint16_t *scales;
    const uint16_t *fp16;
    const uint16_t *bias;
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
    LinearWeight    embed_tokens;
    const float    *final_norm;
    LinearWeight    lm_head;
    const uint8_t  *lm_screen_p0;
    const uint16_t *lm_screen_sc;
    ZllmVocab       vocab;
    LayerWeights   *layers;
} ZllmModel;

static int load_linear_weight(const ZllmMmap *m, const char *prefix, LinearWeight *lw, int required) {
    memset(lw, 0, sizeof(*lw));
    char k4[192], k4s[192], k1[192], k2[192], k3[192], kb[192];
    snprintf(k4,  sizeof(k4),  "%s.int4", prefix);
    snprintf(k4s, sizeof(k4s), "%s.q4_scales", prefix);
    snprintf(k1,  sizeof(k1),  "%s.int8", prefix);
    snprintf(k2,  sizeof(k2),  "%s.scales", prefix);
    snprintf(k3,  sizeof(k3),  "%s.weight", prefix);
    snprintf(kb,  sizeof(kb),  "%s.bias", prefix);

    lw->q4        = (const uint8_t *)find_tensor_ptr(m, k4, NULL);
    lw->q4_scales = (const uint16_t *)find_tensor_ptr(m, k4s, NULL);
    if (!lw->q4 || !lw->q4_scales) {
        lw->q4 = NULL;
        lw->q4_scales = NULL;
        lw->q      = (const int8_t *)find_tensor_ptr(m, k1, NULL);
        lw->scales = (const uint16_t *)find_tensor_ptr(m, k2, NULL);
        if (!lw->q || !lw->scales) {
            lw->q = NULL;
            lw->scales = NULL;
            lw->fp16 = (const uint16_t *)find_tensor_ptr(m, k3, NULL);
        }
    }
    lw->bias = (const uint16_t *)find_tensor_ptr(m, kb, NULL);
    if (required && !lw->q4 && !lw->q && !lw->fp16) {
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
    mdl->cfg.ffn_hadamard        = (int)parse_json_number(m->manifest, m->manifest_len, "ffn_hadamard", 0);

    if (load_linear_weight(m, "model.embed_tokens", &mdl->embed_tokens, 1) != 0) return -1;
    mdl->final_norm = (const float *)find_tensor_ptr(m, "model.norm.weight", NULL);
    if (load_linear_weight(m, "lm_head", &mdl->lm_head, 0) != 0 || (!mdl->lm_head.q && !mdl->lm_head.fp16)) {
        if (mdl->cfg.tie_word_embeddings) mdl->lm_head = mdl->embed_tokens;
    }
    if (!mdl->final_norm || (!mdl->lm_head.q && !mdl->lm_head.fp16)) {
        fprintf(stderr, "zllm-run: missing embed_tokens / final_norm / lm_head\n");
        return -1;
    }

    mdl->lm_screen_p0 = (const uint8_t *)find_tensor_ptr(m, "lm_head_screen.plane0", NULL);
    mdl->lm_screen_sc = (const uint16_t *)find_tensor_ptr(m, "lm_head_screen.scales", NULL);

    mdl->vocab.vocab_size = mdl->cfg.vocab_size;
    mdl->vocab.bytes   = (const uint8_t *)find_tensor_ptr(m, "vocab.bytes", NULL);
    mdl->vocab.offsets = (const uint32_t *)find_tensor_ptr(m, "vocab.offsets", NULL);
    mdl->vocab.ranks   = (const int32_t *)find_tensor_ptr(m, "vocab.ranks", NULL);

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
/* 5. Dynamic ActPrecomp + AVX-512 VPOPCNTDQ / AVX2 VPSHUFB Bit-Plane Kernels */
/* -------------------------------------------------------------------------- */

typedef struct {
    int       max_groups;
#if ZLLM_HAS_AVX2
    __m256i  *lut_lo;    /* [max_groups * 32] */
    __m256i  *lut_hi;    /* [max_groups * 32] */
#endif
    uint64_t *act_bp;    /* [max_groups * 8 * 2] */
    int32_t  *group_sum; /* [max_groups] */
    float    *group_sc;  /* [max_groups] */
} ActPrecompDyn;

static void act_precomp_alloc(ActPrecompDyn *ap, int max_groups) {
    ap->max_groups = max_groups;
#if ZLLM_HAS_AVX2
    ap->lut_lo = (__m256i *)zllm_aligned_alloc(64, (size_t)max_groups * 32 * sizeof(__m256i));
    ap->lut_hi = (__m256i *)zllm_aligned_alloc(64, (size_t)max_groups * 32 * sizeof(__m256i));
#endif
    ap->act_bp    = (uint64_t *)zllm_aligned_alloc(64, (size_t)max_groups * 16 * sizeof(uint64_t));
    ap->group_sum = (int32_t *)zllm_aligned_alloc(64, (size_t)max_groups * sizeof(int32_t));
    ap->group_sc  = (float *)zllm_aligned_alloc(64, (size_t)max_groups * sizeof(float));
}

static void act_precomp_free(ActPrecompDyn *ap) {
#if ZLLM_HAS_AVX2
    zllm_aligned_free(ap->lut_lo);
    zllm_aligned_free(ap->lut_hi);
#endif
    zllm_aligned_free(ap->act_bp);
    zllm_aligned_free(ap->group_sum);
    zllm_aligned_free(ap->group_sc);
}

static void act_precomp_build(const float *x, int K, ActPrecompDyn *ap) {
    const int n_groups = K / 128;
    #pragma omp parallel for schedule(static) if(n_groups >= 32)
    for (int g = 0; g < n_groups; g++) {
        const float *xg_f = x + g * 128;
        float amax = 1e-8f;
        for (int j = 0; j < 128; j++) {
            float v = fabsf(xg_f[j]);
            if (v > amax) amax = v;
        }
        float sc = amax / 127.0f;
        float inv_sc = 127.0f / amax;
        ap->group_sc[g] = sc;

        int8_t xg[128];
        int32_t gsum = 0;
        for (int j = 0; j < 128; j++) {
            int q = (int)lrintf(xg_f[j] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            xg[j] = (int8_t)q;
            gsum += q;
        }
        ap->group_sum[g] = gsum;

#if ZLLM_HAS_AVX512_VPOPCNTDQ || !ZLLM_HAS_AVX2
        uint64_t *bp = ap->act_bp + (size_t)g * 16;
        memset(bp, 0, 16 * sizeof(uint64_t));
        for (int j = 0; j < 128; j++) {
            uint8_t ux = (uint8_t)xg[j];
            int word = j >> 6;
            uint64_t bitmask = 1ULL << (j & 63);
            for (int b = 0; b < 8; b++) {
                if (ux & (1u << b)) bp[b * 2 + word] |= bitmask;
            }
        }
#endif
#if ZLLM_HAS_AVX2 && !ZLLM_HAS_AVX512_VPOPCNTDQ
        __m256i *llo = ap->lut_lo + (size_t)g * 16;
        __m256i *lhi = ap->lut_hi + (size_t)g * 16;
        for (int cb = 0; cb < 16; cb++) {
            uint8_t lo0[16], hi0[16], lo1[16], hi1[16];
            int c0 = 2 * cb, c1 = 2 * cb + 1;
            int16_t a0 = xg[4 * c0 + 0], a1 = xg[4 * c0 + 1], a2 = xg[4 * c0 + 2], a3 = xg[4 * c0 + 3];
            int16_t b0 = xg[4 * c1 + 0], b1 = xg[4 * c1 + 1], b2 = xg[4 * c1 + 2], b3 = xg[4 * c1 + 3];
            for (int mask = 0; mask < 16; mask++) {
                int16_t v0 = 0, v1 = 0;
                if (mask & 1) { v0 += a0; v1 += b0; }
                if (mask & 2) { v0 += a1; v1 += b1; }
                if (mask & 4) { v0 += a2; v1 += b2; }
                if (mask & 8) { v0 += a3; v1 += b3; }
                uint16_t u0 = (uint16_t)v0, u1 = (uint16_t)v1;
                lo0[mask] = (uint8_t)(u0 & 0xFF); hi0[mask] = (uint8_t)(u0 >> 8);
                lo1[mask] = (uint8_t)(u1 & 0xFF); hi1[mask] = (uint8_t)(u1 >> 8);
            }
            llo[cb] = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)lo1), _mm_loadu_si128((const __m128i *)lo0));
            lhi[cb] = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)hi1), _mm_loadu_si128((const __m128i *)hi0));
        }
#endif
    }
}

static inline void plane_dot_simd(const uint8_t * restrict plane_256B,
                                  const ActPrecompDyn * restrict ap, int g,
                                  int32_t out16[16]) {
    int32_t gsum = ap->group_sum[g];
#if ZLLM_HAS_AVX512_VPOPCNTDQ
    const uint64_t *w64 = (const uint64_t *)plane_256B;
    const uint64_t *bp  = ap->act_bp + (size_t)g * 16;
    __m512i w0 = _mm512_loadu_si512((const void *)(w64 +  0));
    __m512i w1 = _mm512_loadu_si512((const void *)(w64 +  8));
    __m512i w2 = _mm512_loadu_si512((const void *)(w64 + 16));
    __m512i w3 = _mm512_loadu_si512((const void *)(w64 + 24));
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
    for (int b = 0; b < 7; b++) {
        __m512i ab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(bp + b * 2)));
        acc0 = _mm512_add_epi64(acc0, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w0, ab)), b));
        acc1 = _mm512_add_epi64(acc1, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w1, ab)), b));
        acc2 = _mm512_add_epi64(acc2, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w2, ab)), b));
        acc3 = _mm512_add_epi64(acc3, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(w3, ab)), b));
    }
    {
        __m512i ab = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(bp + 14)));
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
#elif ZLLM_HAS_AVX2
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i *llo = ap->lut_lo + (size_t)g * 16;
    const __m256i *lhi = ap->lut_hi + (size_t)g * 16;
    __m256i acc_lo8 = _mm256_setzero_si256();
    __m256i acc_hi8 = _mm256_setzero_si256();

    __m128i r0  = _mm_loadu_si128((const __m128i *)(plane_256B +   0));
    __m128i r1  = _mm_loadu_si128((const __m128i *)(plane_256B +  16));
    __m128i r2  = _mm_loadu_si128((const __m128i *)(plane_256B +  32));
    __m128i r3  = _mm_loadu_si128((const __m128i *)(plane_256B +  48));
    __m128i r4  = _mm_loadu_si128((const __m128i *)(plane_256B +  64));
    __m128i r5  = _mm_loadu_si128((const __m128i *)(plane_256B +  80));
    __m128i r6  = _mm_loadu_si128((const __m128i *)(plane_256B +  96));
    __m128i r7  = _mm_loadu_si128((const __m128i *)(plane_256B + 112));
    __m128i r8  = _mm_loadu_si128((const __m128i *)(plane_256B + 128));
    __m128i r9  = _mm_loadu_si128((const __m128i *)(plane_256B + 144));
    __m128i r10 = _mm_loadu_si128((const __m128i *)(plane_256B + 160));
    __m128i r11 = _mm_loadu_si128((const __m128i *)(plane_256B + 176));
    __m128i r12 = _mm_loadu_si128((const __m128i *)(plane_256B + 192));
    __m128i r13 = _mm_loadu_si128((const __m128i *)(plane_256B + 208));
    __m128i r14 = _mm_loadu_si128((const __m128i *)(plane_256B + 224));
    __m128i r15 = _mm_loadu_si128((const __m128i *)(plane_256B + 240));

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
        __m128i nib_lo = _mm_and_si128(cols[cb], mask_0f);
        __m128i nib_hi = _mm_and_si128(_mm_srli_epi16(cols[cb], 4), mask_0f);
        __m256i idx    = _mm256_set_m128i(nib_hi, nib_lo);

        __m256i lo2 = _mm256_shuffle_epi8(llo[cb], idx);
        __m256i hi2 = _mm256_shuffle_epi8(lhi[cb], idx);
        acc_lo8 = _mm256_add_epi16(acc_lo8, _mm256_unpacklo_epi8(lo2, hi2));
        acc_hi8 = _mm256_add_epi16(acc_hi8, _mm256_unpackhi_epi8(lo2, hi2));
    }
    __m128i sum_lo8 = _mm_add_epi16(_mm256_castsi256_si128(acc_lo8), _mm256_extracti128_si256(acc_lo8, 1));
    __m128i sum_hi8 = _mm_add_epi16(_mm256_castsi256_si128(acc_hi8), _mm256_extracti128_si256(acc_hi8, 1));
    int16_t tmp[16];
    _mm_storeu_si128((__m128i *)(tmp + 0), sum_lo8);
    _mm_storeu_si128((__m128i *)(tmp + 8), sum_hi8);
    for (int i = 0; i < 16; i++) out16[i] = 2 * (int32_t)tmp[i] - gsum;
#else
    const uint64_t *w64 = (const uint64_t *)plane_256B;
    const uint64_t *bp  = ap->act_bp + (size_t)g * 16;
    for (int i = 0; i < 16; i++) {
        uint64_t w_lo = w64[2 * i + 0], w_hi = w64[2 * i + 1];
        int32_t acc = 0;
        for (int b = 0; b < 7; b++) {
            int c = __builtin_popcountll(w_lo & bp[b * 2]) + __builtin_popcountll(w_hi & bp[b * 2 + 1]);
            acc += (c << b);
        }
        int c7 = __builtin_popcountll(w_lo & bp[14]) + __builtin_popcountll(w_hi & bp[15]);
        acc -= (c7 << 7);
        out16[i] = 2 * acc - gsum;
    }
#endif
}

typedef struct {
    float score;
    int   tile;
} TileScore;

static int cmp_ts_desc(const void *a, const void *b) {
    float sa = ((const TileScore *)a)->score;
    float sb = ((const TileScore *)b)->score;
    return (sb > sa) - (sb < sa);
}

static void matvec_bitplane3_simd(
    float *out,
    const ActPrecompDyn *ap,
    const BitPlaneWeight *bw,
    int M,
    int K,
    float keep_ratio,
    TileScore *ts_scratch
) {
    const int n_tiles  = M / 16;
    const int n_groups = K / 128;

    if (keep_ratio >= 0.999f) {
        /* Dense 3-plane SIMD */
        #pragma omp parallel for schedule(guided)
        for (int t = 0; t < n_tiles; t++) {
            float acc[16] = {0};
            for (int g = 0; g < n_groups; g++) {
                size_t tg = (size_t)t * (size_t)n_groups + (size_t)g;
                int32_t d0[16], d1[16], d2[16];
                plane_dot_simd(bw->plane0  + tg * 256,       ap, g, d0);
                plane_dot_simd(bw->plane12 + tg * 512,       ap, g, d1);
                plane_dot_simd(bw->plane12 + tg * 512 + 256, ap, g, d2);
                const uint16_t *sc = bw->scales + tg * 16;
                float xsc = ap->group_sc[g];
                for (int r = 0; r < 16; r++) {
                    acc[r] += zllm_fp16_to_fp32(sc[r]) * xsc * (float)(4 * d0[r] + 2 * d1[r] + d2[r]);
                }
            }
            for (int r = 0; r < 16; r++) out[t * 16 + r] = acc[r];
        }
        return;
    }

    /* 2-Phase Tile-Sparse SIMD (matches csrc/bitplane_ffn.c & zllm.qat) */
    #pragma omp parallel for schedule(guided)
    for (int t = 0; t < n_tiles; t++) {
        float acc[16] = {0};
        for (int g = 0; g < n_groups; g++) {
            size_t tg = (size_t)t * (size_t)n_groups + (size_t)g;
            int32_t d0[16];
            plane_dot_simd(bw->plane0 + tg * 256, ap, g, d0);
            const uint16_t *sc = bw->scales + tg * 16;
            float xsc = ap->group_sc[g];
            for (int r = 0; r < 16; r++) {
                acc[r] += zllm_fp16_to_fp32(sc[r]) * xsc * (float)(4 * d0[r]);
            }
        }
        float mx = 0.0f;
        for (int r = 0; r < 16; r++) {
            out[t * 16 + r] = acc[r];
            float a = fabsf(acc[r]);
            if (a > mx) mx = a;
        }
        ts_scratch[t].score = mx;
        ts_scratch[t].tile  = t;
    }

    qsort(ts_scratch, (size_t)n_tiles, sizeof(TileScore), cmp_ts_desc);
    int k_keep = (int)lrintf((float)n_tiles * keep_ratio);
    if (k_keep < 1) k_keep = 1;
    if (k_keep > n_tiles) k_keep = n_tiles;

    #pragma omp parallel for schedule(guided)
    for (int idx = 0; idx < k_keep; idx++) {
        int t = ts_scratch[idx].tile;
        float acc[16];
        for (int r = 0; r < 16; r++) acc[r] = out[t * 16 + r];
        for (int g = 0; g < n_groups; g++) {
            size_t tg = (size_t)t * (size_t)n_groups + (size_t)g;
            int32_t d1[16], d2[16];
            plane_dot_simd(bw->plane12 + tg * 512,       ap, g, d1);
            plane_dot_simd(bw->plane12 + tg * 512 + 256, ap, g, d2);
            const uint16_t *sc = bw->scales + tg * 16;
            float xsc = ap->group_sc[g];
            for (int r = 0; r < 16; r++) {
                acc[r] += zllm_fp16_to_fp32(sc[r]) * xsc * (float)(2 * d1[r] + d2[r]);
            }
        }
        for (int r = 0; r < 16; r++) out[t * 16 + r] = acc[r];
    }
}

/* -------------------------------------------------------------------------- */
/* 6. RMSNorm, INT8/FP16 Attention Linear, RoPE, & Screened lm_head           */
/* -------------------------------------------------------------------------- */

static void rmsnorm_fp32(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* Unnormalized Block-128 Walsh-Hadamard Transform (pure add/sub, zero multiplies;
 * 1/sqrt(128) is folded offline into bp3 weight scales). Fits in 16 AVX2 YMM regs! */
static void fwht_128_vec(float *x, int n) {
    for (int base = 0; base < n; base += 128) {
        float *p = x + base;
#if ZLLM_HAS_AVX2
        const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
        const __m256 s2 = _mm256_setr_ps(0.0f,  0.0f, -0.0f, -0.0f, 0.0f,  0.0f, -0.0f, -0.0f);
        const __m256 s4 = _mm256_setr_ps(0.0f,  0.0f,  0.0f,  0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
        __m256 v[16];
        for (int i = 0; i < 16; i++) {
            __m256 t = _mm256_loadu_ps(p + i * 8);
            /* Stage 1 (stride 1) */
            t = _mm256_add_ps(_mm256_xor_ps(t, s1), _mm256_permute_ps(t, 0xB1));
            /* Stage 2 (stride 2) */
            t = _mm256_add_ps(_mm256_xor_ps(t, s2), _mm256_permute_ps(t, 0x4E));
            /* Stage 3 (stride 4) */
            t = _mm256_add_ps(_mm256_xor_ps(t, s4), _mm256_permute2f128_ps(t, t, 0x01));
            v[i] = t;
        }
        /* Stage 4 (stride 8 -> pairs of 1 vector) */
        for (int i = 0; i < 16; i += 2) {
            __m256 a = v[i], b = v[i + 1];
            v[i]     = _mm256_add_ps(a, b);
            v[i + 1] = _mm256_sub_ps(a, b);
        }
        /* Stage 5 (stride 16 -> pairs of 2 vectors) */
        for (int i = 0; i < 16; i += 4) {
            for (int k = 0; k < 2; k++) {
                __m256 a = v[i + k], b = v[i + k + 2];
                v[i + k]     = _mm256_add_ps(a, b);
                v[i + k + 2] = _mm256_sub_ps(a, b);
            }
        }
        /* Stage 6 (stride 32 -> pairs of 4 vectors) */
        for (int i = 0; i < 16; i += 8) {
            for (int k = 0; k < 4; k++) {
                __m256 a = v[i + k], b = v[i + k + 4];
                v[i + k]     = _mm256_add_ps(a, b);
                v[i + k + 4] = _mm256_sub_ps(a, b);
            }
        }
        /* Stage 7 (stride 64 -> pairs of 8 vectors) */
        for (int k = 0; k < 8; k++) {
            __m256 a = v[k], b = v[k + 8];
            _mm256_storeu_ps(p + k * 8,       _mm256_add_ps(a, b));
            _mm256_storeu_ps(p + (k + 8) * 8, _mm256_sub_ps(a, b));
        }
#else
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; j++) {
                    float a = p[i + j], b = p[i + j + len];
                    p[i + j]       = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
#endif
    }
}

/* Fast AVX2 group-32 INT8 activation quantizer (replaces scalar lrintf loop!) */
static void quant_act_g32_avx2(const float *x, int K, int8_t *xq_buf, float *xsc_buf, int32_t *xsum_buf) {
    const int n_groups = K / 32;
#if ZLLM_HAS_AVX2
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_127     = _mm256_set1_ps(127.0f);
    const __m256 v_m127    = _mm256_set1_ps(-127.0f);
    const __m256i ones16   = _mm256_set1_epi16(1);
    const __m256i ones8    = _mm256_set1_epi8(1);
    for (int g = 0; g < n_groups; g++) {
        const float *xg = x + g * 32;
        __m256 f0 = _mm256_loadu_ps(xg);
        __m256 f1 = _mm256_loadu_ps(xg + 8);
        __m256 f2 = _mm256_loadu_ps(xg + 16);
        __m256 f3 = _mm256_loadu_ps(xg + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, f0), _mm256_andnot_ps(sign_mask, f1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, f2), _mm256_andnot_ps(sign_mask, f3));
        __m256 m8  = _mm256_max_ps(m01, m23);
        __m128 m4  = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        if (amax < 1e-8f) amax = 1e-8f;
        xsc_buf[g] = amax * (1.0f / 127.0f);
        __m256 vinv = _mm256_set1_ps(127.0f / amax);

        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, vinv), v_m127), v_127));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, vinv), v_m127), v_127));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f2, vinv), v_m127), v_127));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f3, vinv), v_m127), v_127));

        /* Pack 4x8 int32 -> 1x32 int8 in-order */
        __m256i p01 = _mm256_packs_epi32(i0, i1); /* [0..3, 8..11 | 4..7, 12..15] */
        __m256i p23 = _mm256_packs_epi32(i2, i3); /* [16..19, 24..27 | 20..23, 28..31] */
        __m256i q8  = _mm256_packs_epi16(p01, p23);
        /* Fix cross-lane permute from AVX2 packs */
        __m128i lo_lane = _mm256_castsi256_si128(q8);
        __m128i hi_lane = _mm256_extracti128_si256(q8, 1);
        /* lo_lane: [0..3, 8..11, 16..19, 24..27], hi_lane: [4..7, 12..15, 20..23, 28..31] */
        __m128i a0 = _mm_unpacklo_epi32(lo_lane, hi_lane); /* [0..3, 4..7, 8..11, 12..15] */
        __m128i a1 = _mm_unpackhi_epi32(lo_lane, hi_lane); /* [16..19, 20..23, 24..27, 28..31] */
        __m256i x32 = _mm256_set_m128i(a1, a0);
        _mm256_storeu_si256((__m256i *)(xq_buf + g * 32), x32);

        /* Fast sum of 32 int8s using maddubs(1, x32) */
        __m256i s16 = _mm256_maddubs_epi16(ones8, x32);
        __m256i s32 = _mm256_madd_epi16(s16, ones16);
        __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_hadd_epi32(s4, s4);
        s4 = _mm_hadd_epi32(s4, s4);
        xsum_buf[g] = _mm_cvtsi128_si32(s4);
    }
#else
    for (int g = 0; g < n_groups; g++) {
        const float *xg = x + g * 32;
        float amax = 1e-8f;
        for (int j = 0; j < 32; j++) { float a = fabsf(xg[j]); if (a > amax) amax = a; }
        xsc_buf[g] = amax / 127.0f;
        float inv = 127.0f / amax;
        int32_t s = 0;
        int8_t *dq = xq_buf + g * 32;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(xg[j] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dq[j] = (int8_t)q;
            s += q;
        }
        xsum_buf[g] = s;
    }
#endif
}

/* 4-row parallel AVX2 + F16C int4_g32 dot-product kernel (reuses x32 across 4 rows, zero scalar FP16!) */
static inline void matvec_int4_g32_4rows(
    float *out, const LinearWeight *w, int r0, int K,
    const int8_t *xq_buf, const float *xsc_buf, const int32_t *xsum_buf)
{
    const int n_groups = K / 32;
    const size_t row_stride_q = (size_t)(K / 2);
    const uint8_t  *rq0 = w->q4 + (size_t)(r0 + 0) * row_stride_q;
    const uint8_t  *rq1 = w->q4 + (size_t)(r0 + 1) * row_stride_q;
    const uint8_t  *rq2 = w->q4 + (size_t)(r0 + 2) * row_stride_q;
    const uint8_t  *rq3 = w->q4 + (size_t)(r0 + 3) * row_stride_q;
    const uint16_t *rs0 = w->q4_scales + (size_t)(r0 + 0) * (size_t)n_groups;
    const uint16_t *rs1 = w->q4_scales + (size_t)(r0 + 1) * (size_t)n_groups;
    const uint16_t *rs2 = w->q4_scales + (size_t)(r0 + 2) * (size_t)n_groups;
    const uint16_t *rs3 = w->q4_scales + (size_t)(r0 + 3) * (size_t)n_groups;

#if ZLLM_HAS_AVX2
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m128 vacc4 = _mm_setzero_ps();
    for (int g = 0; g < n_groups; g++) {
        __m256i x32 = _mm256_loadu_si256((const __m256i *)(xq_buf + g * 32));
        __m128i pk0 = _mm_loadu_si128((const __m128i *)(rq0 + g * 16));
        __m128i pk1 = _mm_loadu_si128((const __m128i *)(rq1 + g * 16));
        __m128i pk2 = _mm_loadu_si128((const __m128i *)(rq2 + g * 16));
        __m128i pk3 = _mm_loadu_si128((const __m128i *)(rq3 + g * 16));

        __m256i u0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0, 4), mask_0f), _mm_and_si128(pk0, mask_0f));
        __m256i u1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1, 4), mask_0f), _mm_and_si128(pk1, mask_0f));
        __m256i u2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk2, 4), mask_0f), _mm_and_si128(pk2, mask_0f));
        __m256i u3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk3, 4), mask_0f), _mm_and_si128(pk3, mask_0f));

        __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x32), ones16);
        __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x32), ones16);
        __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x32), ones16);
        __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x32), ones16);

        /* Simultaneous horizontal sum of 4 rows into 1 __m128i [dot0, dot1, dot2, dot3] */
        __m256i h01 = _mm256_hadd_epi32(d0, d1);
        __m256i h23 = _mm256_hadd_epi32(d2, d3);
        __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        __m128i dots4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        dots4 = _mm_sub_epi32(dots4, _mm_set1_epi32(8 * xsum_buf[g]));

#ifdef __F16C__
        __m128i sc16 = _mm_setr_epi16((short)rs0[g], (short)rs1[g], (short)rs2[g], (short)rs3[g], 0, 0, 0, 0);
        __m128  sc4  = _mm_cvtph_ps(sc16);
#else
        __m128  sc4  = _mm_setr_ps(zllm_fp16_to_fp32(rs0[g]), zllm_fp16_to_fp32(rs1[g]),
                                   zllm_fp16_to_fp32(rs2[g]), zllm_fp16_to_fp32(rs3[g]));
#endif
        __m128  xsc4 = _mm_set1_ps(xsc_buf[g]);
        vacc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(sc4, xsc4), vacc4);
    }
    if (w->bias) {
#ifdef __F16C__
        __m128 b4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(w->bias + r0)));
#else
        __m128 b4 = _mm_setr_ps(zllm_fp16_to_fp32(w->bias[r0]), zllm_fp16_to_fp32(w->bias[r0+1]),
                                zllm_fp16_to_fp32(w->bias[r0+2]), zllm_fp16_to_fp32(w->bias[r0+3]));
#endif
        vacc4 = _mm_add_ps(vacc4, b4);
    }
    _mm_storeu_ps(out + r0, vacc4);
#else
    for (int k = 0; k < 4; k++) {
        int r = r0 + k;
        const uint8_t  *row_q4 = w->q4 + (size_t)r * row_stride_q;
        const uint16_t *row_sc = w->q4_scales + (size_t)r * (size_t)n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; g++) {
            const uint8_t *pg = row_q4 + g * 16;
            const int8_t  *xg = xq_buf + g * 32;
            int32_t dot_u = 0;
            for (int j = 0; j < 16; j++) {
                dot_u += (int32_t)(pg[j] & 0x0F) * (int32_t)xg[j];
                dot_u += (int32_t)(pg[j] >> 4)   * (int32_t)xg[j + 16];
            }
            acc += (float)(dot_u - 8 * xsum_buf[g]) * (zllm_fp16_to_fp32(row_sc[g]) * xsc_buf[g]);
        }
        if (w->bias) acc += zllm_fp16_to_fp32(w->bias[r]);
        out[r] = acc;
    }
#endif
}

/* Fused Q+K+V int4_g32 MatVec: quantizes x ONCE + 1 single OpenMP static region (eliminates 2 barriers/layer!) */
static void matvec_qkv_int4_g32(
    float *oq, float *ok, float *ov, const float *x,
    const LinearWeight *wq, const LinearWeight *wk, const LinearWeight *wv,
    int q_dim, int kv_dim, int K)
{
    int8_t  xq_buf[16384];
    float   xsc_buf[512];
    int32_t xsum_buf[512];
    quant_act_g32_avx2(x, K, xq_buf, xsc_buf, xsum_buf);
    const int nq4 = q_dim / 4;
    const int nk4 = kv_dim / 4;
    const int tot4 = nq4 + 2 * nk4;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < tot4; b++) {
        if (b < nq4) {
            matvec_int4_g32_4rows(oq, wq, b * 4, K, xq_buf, xsc_buf, xsum_buf);
        } else if (b < nq4 + nk4) {
            matvec_int4_g32_4rows(ok, wk, (b - nq4) * 4, K, xq_buf, xsc_buf, xsum_buf);
        } else {
            matvec_int4_g32_4rows(ov, wv, (b - nq4 - nk4) * 4, K, xq_buf, xsc_buf, xsum_buf);
        }
    }
}

static void matvec_linear(float *out, const float *x, const LinearWeight *w, int M, int K) {
    if (w->q4 && (K % 32 == 0) && (M % 4 == 0)) {
        int8_t  xq_buf[16384];
        float   xsc_buf[512];
        int32_t xsum_buf[512];
        quant_act_g32_avx2(x, K, xq_buf, xsc_buf, xsum_buf);
        const int n4 = M / 4;
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < n4; b++) {
            matvec_int4_g32_4rows(out, w, b * 4, K, xq_buf, xsc_buf, xsum_buf);
        }
    } else if (w->q) {
        #pragma omp parallel for schedule(guided)
        for (int r = 0; r < M; r++) {
            const int8_t *row = w->q + (size_t)r * (size_t)K;
            float acc = 0.0f;
            int k = 0;
#if ZLLM_HAS_AVX2
            __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
            for (; k + 15 < K; k += 16) {
                __m128i q8 = _mm_loadu_si128((const __m128i *)(row + k));
                vacc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), _mm256_loadu_ps(x + k), vacc0);
                vacc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8))), _mm256_loadu_ps(x + k + 8), vacc1);
            }
            __m256 vsum = _mm256_add_ps(vacc0, vacc1);
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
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
        #pragma omp parallel for schedule(guided)
        for (int r = 0; r < M; r++) {
            const uint16_t *row = w->fp16 + (size_t)r * (size_t)K;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += zllm_fp16_to_fp32(row[k]) * x[k];
            if (w->bias) acc += zllm_fp16_to_fp32(w->bias[r]);
            out[r] = acc;
        }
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
            float x1 = vh[i], x2 = vh[i + half];
            vh[i]        = x1 * c - x2 * s;
            vh[i + half] = x2 * c + x1 * s;
        }
    }
}

static inline float dot_linear_row(const LinearWeight *lw, int row_idx, const float *x, int D) {
    if (lw->q) {
        const int8_t *row = lw->q + (size_t)row_idx * (size_t)D;
        float acc = 0.0f;
        int k = 0;
#if ZLLM_HAS_AVX2
        __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
        for (; k + 15 < D; k += 16) {
            __m128i q8 = _mm_loadu_si128((const __m128i *)(row + k));
            vacc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), _mm256_loadu_ps(x + k), vacc0);
            vacc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8))), _mm256_loadu_ps(x + k + 8), vacc1);
        }
        __m256 vsum = _mm256_add_ps(vacc0, vacc1);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        acc = _mm_cvtss_f32(s4);
#endif
        for (; k < D; k++) acc += (float)row[k] * x[k];
        return acc * zllm_fp16_to_fp32(lw->scales[row_idx]);
    }
    const uint16_t *row = lw->fp16 + (size_t)row_idx * (size_t)D;
    float acc = 0.0f;
    int k = 0;
#if ZLLM_HAS_AVX2 && defined(__F16C__)
    __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
    for (; k + 15 < D; k += 16) {
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + k)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + k + 8)));
        vacc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + k), vacc0);
        vacc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + k + 8), vacc1);
    }
    __m256 vsum = _mm256_add_ps(vacc0, vacc1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    acc = _mm_cvtss_f32(s4);
#endif
    for (; k < D; k++) acc += zllm_fp16_to_fp32(row[k]) * x[k];
    return acc;
}

static inline float apply_rep_penalty(float logit, int token_id, const int *recent, int n_recent, float penalty) {
    if (penalty <= 1.0f || !recent || n_recent <= 0) return logit;
    for (int i = 0; i < n_recent; i++) {
        if (recent[i] == token_id) {
            return (logit > 0.0f) ? (logit / penalty) : (logit * penalty);
        }
    }
    return logit;
}

static int lm_head_argmax_full(const float *x, const LinearWeight *emb, int V, int D,
                               const int *recent, int n_recent, float rep_penalty) {
    float best_val = -1e30f;
    int   best_id  = 0;
    #pragma omp parallel
    {
        float local_val = -1e30f;
        int   local_id  = 0;
        #pragma omp for schedule(guided) nowait
        for (int v = 0; v < V; v++) {
            float acc = apply_rep_penalty(dot_linear_row(emb, v, x, D), v, recent, n_recent, rep_penalty);
            if (acc > local_val) { local_val = acc; local_id = v; }
        }
        #pragma omp critical
        {
            if (local_val > best_val) { best_val = local_val; best_id = local_id; }
        }
    }
    return best_id;
}

/* -------------------------------------------------------------------------- */
/* 6b. Top-P / Temperature Sampling Helper                                    */
/* -------------------------------------------------------------------------- */

typedef struct {
    float val;
    int   id;
} TopCand;

static inline void topk_insert(TopCand *cands, int *n_cands, int cap, float val, int id) {
    int n = *n_cands;
    if (n < cap) {
        cands[n].val = val;
        cands[n].id  = id;
        *n_cands = n + 1;
        return;
    }
    int min_i = 0;
    float min_v = cands[0].val;
    for (int i = 1; i < cap; i++) {
        if (cands[i].val < min_v) { min_v = cands[i].val; min_i = i; }
    }
    if (val > min_v) {
        cands[min_i].val = val;
        cands[min_i].id  = id;
    }
}

static int cmp_cand_desc(const void *a, const void *b) {
    float va = ((const TopCand *)a)->val;
    float vb = ((const TopCand *)b)->val;
    return (vb > va) - (vb < va);
}

static int sample_top_p(TopCand *cands, int n_cands, float temp, float top_p, uint32_t *rng) {
    if (n_cands <= 0) return 0;
    qsort(cands, (size_t)n_cands, sizeof(TopCand), cmp_cand_desc);
    if (temp <= 0.0f || n_cands == 1) return cands[0].id;
    float max_v = cands[0].val;
    float probs[64];
    float sum = 0.0f;
    for (int i = 0; i < n_cands; i++) {
        probs[i] = expf((cands[i].val - max_v) / temp);
        sum += probs[i];
    }
    float inv_sum = 1.0f / (sum > 1e-12f ? sum : 1.0f);
    float cdf = 0.0f;
    int cutoff = n_cands;
    for (int i = 0; i < n_cands; i++) {
        probs[i] *= inv_sum;
        cdf += probs[i];
        if (cdf >= top_p && i >= 0) { cutoff = i + 1; break; }
    }
    float r = ((float)(zllm_xorshift32(rng) & 0xFFFFFFu) / 16777216.0f) * cdf;
    float acc = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        acc += probs[i];
        if (r <= acc) return cands[i].id;
    }
    return cands[0].id;
}

static int lm_head_argmax_screened(
    const float *x,
    const ZllmModel *mdl,
    ActPrecompDyn *ap,
    TileScore *ts,
    int m_tiles,
    int pin_tokens,
    const int *stop_ids,
    int n_stop,
    const int *recent,
    int n_recent,
    float rep_penalty,
    float temp,
    float top_p,
    uint32_t *rng
) {
    const int V = mdl->cfg.vocab_size;
    const int D = mdl->cfg.hidden_size;
    if (!mdl->lm_screen_p0 || !mdl->lm_screen_sc || V % 16 != 0 || D % 128 != 0 || m_tiles <= 0) {
        return lm_head_argmax_full(x, &mdl->lm_head, V, D, recent, n_recent, rep_penalty);
    }

    const int n_tiles  = V / 16;
    const int n_groups = D / 128;
    act_precomp_build(x, D, ap);

    /* Stage 1: 1-bit Plane-0 screening across all V/16 tiles (~32 MiB vs 467 MiB) */
    #pragma omp parallel for schedule(guided)
    for (int t = 0; t < n_tiles; t++) {
        float acc[16] = {0};
        for (int g = 0; g < n_groups; g++) {
            size_t tg = (size_t)t * (size_t)n_groups + (size_t)g;
            int32_t d0[16];
            plane_dot_simd(mdl->lm_screen_p0 + tg * 256, ap, g, d0);
            const uint16_t *sc = mdl->lm_screen_sc + tg * 16;
            float xsc = ap->group_sc[g];
            for (int r = 0; r < 16; r++) acc[r] += zllm_fp16_to_fp32(sc[r]) * xsc * (float)d0[r];
        }
        float mx = -1e30f;
        for (int r = 0; r < 16; r++) if (acc[r] > mx) mx = acc[r];
        ts[t].score = mx;
        ts[t].tile  = t;
    }

    qsort(ts, (size_t)n_tiles, sizeof(TileScore), cmp_ts_desc);
    int k_tiles = (m_tiles < n_tiles) ? m_tiles : n_tiles;
    int pin_end = (pin_tokens < V) ? pin_tokens : V;

    /* Stage 2: INT8 W8A16 refinement on top-M tiles + pinned hot tokens + stop tokens */
    if (temp <= 0.0f) {
        float best_val = -1e30f;
        int   best_id  = 0;
        #pragma omp parallel
        {
            float lv = -1e30f;
            int   li = 0;
            #pragma omp for schedule(guided) nowait
            for (int v = 0; v < pin_end; v++) {
                float acc = apply_rep_penalty(dot_linear_row(&mdl->lm_head, v, x, D), v, recent, n_recent, rep_penalty);
                if (acc > lv) { lv = acc; li = v; }
            }
            #pragma omp for schedule(guided) nowait
            for (int idx = 0; idx < k_tiles; idx++) {
                int row_base = ts[idx].tile * 16;
                if (row_base + 15 < pin_end) continue;
                for (int r = 0; r < 16; r++) {
                    int v = row_base + r;
                    if (v < pin_end) continue;
                    float acc = apply_rep_penalty(dot_linear_row(&mdl->lm_head, v, x, D), v, recent, n_recent, rep_penalty);
                    if (acc > lv) { lv = acc; li = v; }
                }
            }
            #pragma omp critical
            {
                if (lv > best_val) { best_val = lv; best_id = li; }
            }
        }
        for (int i = 0; i < n_stop; i++) {
            int v = stop_ids[i];
            if (v >= 0 && v < V) {
                float acc = dot_linear_row(&mdl->lm_head, v, x, D);
                if (acc > best_val) { best_val = acc; best_id = v; }
            }
        }
        return best_id;
    }

    TopCand g_cands[64];
    int     g_n = 0;
    #pragma omp parallel
    {
        TopCand lc[64];
        int     ln = 0;
        #pragma omp for schedule(guided) nowait
        for (int v = 0; v < pin_end; v++) {
            float acc = apply_rep_penalty(dot_linear_row(&mdl->lm_head, v, x, D), v, recent, n_recent, rep_penalty);
            topk_insert(lc, &ln, 64, acc, v);
        }
        #pragma omp for schedule(guided) nowait
        for (int idx = 0; idx < k_tiles; idx++) {
            int row_base = ts[idx].tile * 16;
            if (row_base + 15 < pin_end) continue;
            for (int r = 0; r < 16; r++) {
                int v = row_base + r;
                if (v < pin_end) continue;
                float acc = apply_rep_penalty(dot_linear_row(&mdl->lm_head, v, x, D), v, recent, n_recent, rep_penalty);
                topk_insert(lc, &ln, 64, acc, v);
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < ln; i++) topk_insert(g_cands, &g_n, 64, lc[i].val, lc[i].id);
        }
    }
    for (int i = 0; i < n_stop; i++) {
        int v = stop_ids[i];
        if (v >= 0 && v < V) {
            topk_insert(g_cands, &g_n, 64, dot_linear_row(&mdl->lm_head, v, x, D), v);
        }
    }
    return sample_top_p(g_cands, g_n, temp, top_p, rng);
}

/* -------------------------------------------------------------------------- */
/* 7. Runtime State & Full Forward Step                                       */
/* -------------------------------------------------------------------------- */

typedef struct {
    int            max_seq;
    float          keep_ratio;
    int            lm_tiles;
    int            pin_tokens;
    float          rep_penalty;
    float          temp;
    float          top_p;
    uint32_t       rng;
    int            stop_ids[8];
    int            n_stop;
    float         *x, *xb, *xb2;
    float         *q, *k, *v, *att_scores;
    float         *hb, *hb2;
    ActPrecompDyn  ap;
    TileScore     *ts;
    double         prof_attn_ms;
    double         prof_qkv_ms;
    double         prof_gqa_ms;
    double         prof_o_ms;
    double         prof_ffn_ms;
    double         prof_fwht_ms;
    double         prof_lm_ms;
    int            prof_tokens;
    int            do_profile;
    uint16_t      *key_cache;
    uint16_t      *value_cache;
} RunState;

static void run_state_alloc(RunState *s, const ZllmConfig *c, int max_seq,
                            float keep_ratio, int lm_tiles, int pin_tokens, float rep_penalty) {
    int D = c->hidden_size;
    int F = c->intermediate_size;
    int kv_dim = c->num_kv_heads * c->head_dim;
    int max_k  = (D > F) ? D : F;
    int max_tiles = (c->vocab_size / 16 > F / 16) ? (c->vocab_size / 16) : (F / 16);
    if (max_tiles < 16) max_tiles = 16;

    s->max_seq     = max_seq;
    s->keep_ratio  = keep_ratio;
    s->lm_tiles    = lm_tiles;
    s->pin_tokens  = pin_tokens;
    s->rep_penalty = rep_penalty;
    s->temp        = 0.0f;
    s->top_p       = 0.9f;
    s->rng         = 42u;
    s->n_stop      = 0;
    s->prof_attn_ms = 0.0;
    s->prof_qkv_ms  = 0.0;
    s->prof_gqa_ms  = 0.0;
    s->prof_o_ms    = 0.0;
    s->prof_ffn_ms  = 0.0;
    s->prof_fwht_ms = 0.0;
    s->prof_lm_ms   = 0.0;
    s->prof_tokens  = 0;
    s->do_profile   = 0;
    s->x           = (float *)zllm_aligned_alloc(64, (size_t)D * sizeof(float));
    s->xb          = (float *)zllm_aligned_alloc(64, (size_t)D * sizeof(float));
    s->xb2         = (float *)zllm_aligned_alloc(64, (size_t)D * sizeof(float));
    s->q           = (float *)zllm_aligned_alloc(64, (size_t)c->num_heads * (size_t)c->head_dim * sizeof(float));
    s->k           = (float *)zllm_aligned_alloc(64, (size_t)kv_dim * sizeof(float));
    s->v           = (float *)zllm_aligned_alloc(64, (size_t)kv_dim * sizeof(float));
    s->att_scores  = (float *)zllm_aligned_alloc(64, (size_t)c->num_heads * (size_t)max_seq * sizeof(float));
    s->hb          = (float *)zllm_aligned_alloc(64, (size_t)F * sizeof(float));
    s->hb2         = (float *)zllm_aligned_alloc(64, (size_t)F * sizeof(float));
    act_precomp_alloc(&s->ap, max_k / 128 + 1);
    s->ts          = (TileScore *)zllm_aligned_alloc(64, (size_t)max_tiles * sizeof(TileScore));
    s->key_cache   = (uint16_t *)zllm_aligned_alloc(64, (size_t)c->num_layers * (size_t)max_seq * (size_t)kv_dim * sizeof(uint16_t));
    s->value_cache = (uint16_t *)zllm_aligned_alloc(64, (size_t)c->num_layers * (size_t)max_seq * (size_t)kv_dim * sizeof(uint16_t));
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
    act_precomp_free(&s->ap);
    zllm_aligned_free(s->ts);
    zllm_aligned_free(s->key_cache);
    zllm_aligned_free(s->value_cache);
}

static int forward_token(const ZllmModel *mdl, RunState *s, int token_id, int pos,
                         int compute_logits, const int *recent, int n_recent) {
    const ZllmConfig *c = &mdl->cfg;
    const int D = c->hidden_size;
    const int F = c->intermediate_size;
    const int q_dim  = c->num_heads * c->head_dim;
    const int kv_dim = c->num_kv_heads * c->head_dim;
    const int kv_mul = c->num_heads / c->num_kv_heads;
    const float inv_sqrt_d = 1.0f / sqrtf((float)c->head_dim);

    if (token_id < 0 || token_id >= c->vocab_size) token_id = 0;
    if (mdl->embed_tokens.q) {
        const int8_t *emb_row = mdl->embed_tokens.q + (size_t)token_id * (size_t)D;
        float sc = zllm_fp16_to_fp32(mdl->embed_tokens.scales[token_id]);
        for (int i = 0; i < D; i++) s->x[i] = (float)emb_row[i] * sc;
    } else {
        const uint16_t *emb_row = mdl->embed_tokens.fp16 + (size_t)token_id * (size_t)D;
        for (int i = 0; i < D; i++) s->x[i] = zllm_fp16_to_fp32(emb_row[i]);
    }

    for (int l = 0; l < c->num_layers; l++) {
        const LayerWeights *lw = &mdl->layers[l];
        double tp0 = s->do_profile ? zllm_now_ms() : 0.0;
        rmsnorm_fp32(s->xb, s->x, lw->in_norm, D, c->rms_norm_eps);

        if (lw->wq.q4 && lw->wk.q4 && lw->wv.q4 && (D % 32 == 0) && (q_dim % 4 == 0) && (kv_dim % 4 == 0)) {
            matvec_qkv_int4_g32(s->q, s->k, s->v, s->xb, &lw->wq, &lw->wk, &lw->wv, q_dim, kv_dim, D);
        } else {
            matvec_linear(s->q, s->xb, &lw->wq, q_dim, D);
            matvec_linear(s->k, s->xb, &lw->wk, kv_dim, D);
            matvec_linear(s->v, s->xb, &lw->wv, kv_dim, D);
        }
        double tp_qkv = s->do_profile ? zllm_now_ms() : 0.0;

        apply_rope_vec(s->q, c->num_heads, c->head_dim, pos, c->rope_theta);
        apply_rope_vec(s->k, c->num_kv_heads, c->head_dim, pos, c->rope_theta);

        size_t layer_off = (size_t)l * (size_t)s->max_seq * (size_t)kv_dim;
        uint16_t *k_dst = s->key_cache   + layer_off + (size_t)pos * (size_t)kv_dim;
        uint16_t *v_dst = s->value_cache + layer_off + (size_t)pos * (size_t)kv_dim;
        for (int i = 0; i < kv_dim; i++) {
            k_dst[i] = zllm_fp32_to_fp16(s->k[i]);
            v_dst[i] = zllm_fp32_to_fp16(s->v[i]);
        }

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < c->num_heads; h++) {
            const float *qh = s->q + h * c->head_dim;
            float *att = s->att_scores + (size_t)h * (size_t)s->max_seq;
            int kvh = h / kv_mul;

            float max_s = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const uint16_t *kh = s->key_cache + layer_off + (size_t)t * (size_t)kv_dim + kvh * c->head_dim;
                float dot = 0.0f;
                int d = 0;
#if ZLLM_HAS_AVX2 && defined(__F16C__)
                __m256 vdot = _mm256_setzero_ps();
                for (; d + 7 < c->head_dim; d += 8) {
                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kh + d))), vdot);
                }
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vdot), _mm256_extractf128_ps(vdot, 1));
                s4 = _mm_hadd_ps(s4, s4);
                s4 = _mm_hadd_ps(s4, s4);
                dot = _mm_cvtss_f32(s4);
#endif
                for (; d < c->head_dim; d++) dot += qh[d] * zllm_fp16_to_fp32(kh[d]);
                dot *= inv_sqrt_d;
                att[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
            float inv_e = 1.0f / sum_e;
            for (int t = 0; t <= pos; t++) att[t] *= inv_e;

            float *oh = s->xb + h * c->head_dim;
            for (int d = 0; d < c->head_dim; d++) oh[d] = 0.0f;
            for (int t = 0; t <= pos; t++) {
                const uint16_t *vh = s->value_cache + layer_off + (size_t)t * (size_t)kv_dim + kvh * c->head_dim;
                float a = att[t];
                int d = 0;
#if ZLLM_HAS_AVX2 && defined(__F16C__)
                __m256 va = _mm256_set1_ps(a);
                for (; d + 7 < c->head_dim; d += 8) {
                    __m256 cur = _mm256_loadu_ps(oh + d);
                    __m256 vv  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vh + d)));
                    _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(va, vv, cur));
                }
#endif
                for (; d < c->head_dim; d++) oh[d] += a * zllm_fp16_to_fp32(vh[d]);
            }
        }

        double tp_gqa = s->do_profile ? zllm_now_ms() : 0.0;
        matvec_linear(s->xb2, s->xb, &lw->wo, D, q_dim);
        for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];
        double tp1 = s->do_profile ? zllm_now_ms() : 0.0;
        if (s->do_profile) {
            s->prof_qkv_ms += (tp_qkv - tp0);
            s->prof_gqa_ms += (tp_gqa - tp_qkv);
            s->prof_o_ms   += (tp1 - tp_gqa);
        }

        /* SwiGLU FFN with AVX-512 VPOPCNTDQ / AVX2 VPSHUFB Bit-Plane Kernels */
        rmsnorm_fp32(s->xb, s->x, lw->post_norm, D, c->rms_norm_eps);
        double tfw0 = (s->do_profile && c->ffn_hadamard == 128) ? zllm_now_ms() : 0.0;
        if (c->ffn_hadamard == 128) fwht_128_vec(s->xb, D);
        double fwht_l_ms = (s->do_profile && c->ffn_hadamard == 128) ? (zllm_now_ms() - tfw0) : 0.0;
        act_precomp_build(s->xb, D, &s->ap); /* amortized once across gate_proj + up_proj! */
        if (s->keep_ratio >= 0.999f) {
            /* Fused Dense Gate + Up + SwiGLU in a single OpenMP region */
            const int n_tiles  = F / 16;
            const int n_groups = D / 128;
            #pragma omp parallel for schedule(guided)
            for (int t = 0; t < n_tiles; t++) {
                float ag[16] = {0}, au[16] = {0};
                for (int g = 0; g < n_groups; g++) {
                    size_t tg = (size_t)t * (size_t)n_groups + (size_t)g;
                    int32_t d0[16], d1[16], d2[16];
                    float xsc = s->ap.group_sc[g];
                    plane_dot_simd(lw->w_gate.plane0  + tg * 256,       &s->ap, g, d0);
                    plane_dot_simd(lw->w_gate.plane12 + tg * 512,       &s->ap, g, d1);
                    plane_dot_simd(lw->w_gate.plane12 + tg * 512 + 256, &s->ap, g, d2);
                    const uint16_t *scg = lw->w_gate.scales + tg * 16;
                    for (int r = 0; r < 16; r++) ag[r] += zllm_fp16_to_fp32(scg[r]) * xsc * (float)(4 * d0[r] + 2 * d1[r] + d2[r]);

                    plane_dot_simd(lw->w_up.plane0  + tg * 256,       &s->ap, g, d0);
                    plane_dot_simd(lw->w_up.plane12 + tg * 512,       &s->ap, g, d1);
                    plane_dot_simd(lw->w_up.plane12 + tg * 512 + 256, &s->ap, g, d2);
                    const uint16_t *scu = lw->w_up.scales + tg * 16;
                    for (int r = 0; r < 16; r++) au[r] += zllm_fp16_to_fp32(scu[r]) * xsc * (float)(4 * d0[r] + 2 * d1[r] + d2[r]);
                }
                for (int r = 0; r < 16; r++) {
                    float gv = ag[r];
                    s->hb[t * 16 + r] = (gv / (1.0f + expf(-gv))) * au[r];
                }
            }
        } else {
            matvec_bitplane3_simd(s->hb,  &s->ap, &lw->w_gate, F, D, s->keep_ratio, s->ts);
            matvec_bitplane3_simd(s->hb2, &s->ap, &lw->w_up,   F, D, s->keep_ratio, s->ts);
            for (int i = 0; i < F; i++) {
                float g = s->hb[i];
                s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i];
            }
        }
        if (c->ffn_hadamard == 128) {
            double tfw1 = s->do_profile ? zllm_now_ms() : 0.0;
            fwht_128_vec(s->hb, F);
            if (s->do_profile) fwht_l_ms += (zllm_now_ms() - tfw1);
        }
        act_precomp_build(s->hb, F, &s->ap);
        matvec_bitplane3_simd(s->xb2, &s->ap, &lw->w_down, D, F, s->keep_ratio, s->ts);
        for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];
        if (s->do_profile) {
            double tp2 = zllm_now_ms();
            s->prof_attn_ms += (tp1 - tp0);
            s->prof_fwht_ms += fwht_l_ms;
            s->prof_ffn_ms  += (tp2 - tp1) - fwht_l_ms;
        }
    }

    if (!compute_logits) return -1;
    double tpl0 = s->do_profile ? zllm_now_ms() : 0.0;
    rmsnorm_fp32(s->xb, s->x, mdl->final_norm, D, c->rms_norm_eps);
    int tok = lm_head_argmax_screened(s->xb, mdl, &s->ap, s->ts, s->lm_tiles, s->pin_tokens,
                                      s->stop_ids, s->n_stop, recent, n_recent, s->rep_penalty,
                                      s->temp, s->top_p, &s->rng);
    if (s->do_profile) {
        s->prof_lm_ms += (zllm_now_ms() - tpl0);
        s->prof_tokens++;
    }
    return tok;
}

/* -------------------------------------------------------------------------- */
/* 7b. Native C `KVR2` Zero-Decompression INT4-KV SSD Save / Load             */
/*     100% binary-compatible with `python/zllm/kv_codec.py` (`KVR2` magic)   */
/* -------------------------------------------------------------------------- */

#pragma pack(push, 1)
typedef struct {
    char     magic[4];    /* "KVR2" */
    uint32_t L;
    uint32_t H;
    uint32_t S;
    uint32_t D;
    uint32_t n_sinks;
    uint32_t payload_len;
} Kvr2Header;
#pragma pack(pop)

static inline uint16_t zllm_fp32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static int kvr2_save(const char *path, const ZllmConfig *c, const RunState *s, int S) {
    const int L = c->num_layers;
    const int H = c->num_kv_heads;
    const int D = c->head_dim;
    const int kv_dim = H * D;
    const int n_sinks = (S < 4) ? S : 4;
    const int S_body = S - n_sinks;

    size_t sink_nbytes = (size_t)L * (size_t)H * (size_t)n_sinks * (size_t)D * 2;
    size_t k_nbytes    = (size_t)L * (size_t)H * (size_t)S_body * (size_t)(D / 2);
    size_t k_meta      = (size_t)L * (size_t)H * (size_t)D * 2;
    size_t v_nbytes    = (size_t)L * (size_t)H * (size_t)S_body * (size_t)(D / 2);
    size_t v_meta      = (size_t)L * (size_t)H * (size_t)S_body * 2;
    size_t payload_len = 2 * sink_nbytes + k_nbytes + 2 * k_meta + v_nbytes + 2 * v_meta;
    size_t raw_len     = sizeof(Kvr2Header) + payload_len;
    size_t aligned_len = ((raw_len + 65535u) / 65536u) * 65536u;

    uint8_t *buf = (uint8_t *)calloc(1, aligned_len);
    if (!buf) return -1;

    Kvr2Header hdr;
    memcpy(hdr.magic, "KVR2", 4);
    hdr.L = (uint32_t)L; hdr.H = (uint32_t)H; hdr.S = (uint32_t)S;
    hdr.D = (uint32_t)D; hdr.n_sinks = (uint32_t)n_sinks; hdr.payload_len = (uint32_t)payload_len;
    memcpy(buf, &hdr, sizeof(hdr));

    uint8_t  *p = buf + sizeof(hdr);
    uint16_t *k_sinks = (uint16_t *)p; p += sink_nbytes;
    uint16_t *v_sinks = (uint16_t *)p; p += sink_nbytes;
    uint8_t  *k_pack  = p;             p += k_nbytes;
    uint16_t *k_sc    = (uint16_t *)p; p += k_meta;
    uint16_t *k_min   = (uint16_t *)p; p += k_meta;
    uint8_t  *v_pack  = p;             p += v_nbytes;
    uint16_t *v_sc    = (uint16_t *)p; p += v_meta;
    uint16_t *v_min   = (uint16_t *)p;

    #pragma omp parallel for schedule(static)
    for (int l = 0; l < L; l++) {
        size_t layer_off = (size_t)l * (size_t)s->max_seq * (size_t)kv_dim;
        for (int h = 0; h < H; h++) {
            /* 1. Sinks [l, h, 0..n_sinks-1, d] in exact BF16 */
            for (int t = 0; t < n_sinks; t++) {
                const uint16_t *src_k = s->key_cache   + layer_off + (size_t)t * (size_t)kv_dim + h * D;
                const uint16_t *src_v = s->value_cache + layer_off + (size_t)t * (size_t)kv_dim + h * D;
                uint16_t *dst_k = k_sinks + (((size_t)l * H + h) * n_sinks + t) * D;
                uint16_t *dst_v = v_sinks + (((size_t)l * H + h) * n_sinks + t) * D;
                for (int d = 0; d < D; d++) {
                    dst_k[d] = zllm_fp32_to_bf16(zllm_fp16_to_fp32(src_k[d]));
                    dst_v[d] = zllm_fp32_to_bf16(zllm_fp16_to_fp32(src_v[d]));
                }
            }
            if (S_body <= 0) continue;

            /* 2. Keys: per-channel asymmetric INT4 across t in [n_sinks..S-1] */
            float ch_min[256], ch_sc[256], ch_inv[256];
            for (int d = 0; d < D; d++) {
                float mn = 1e30f, mx = -1e30f;
                for (int t = n_sinks; t < S; t++) {
                    float val = zllm_fp16_to_fp32(s->key_cache[layer_off + (size_t)t * (size_t)kv_dim + h * D + d]);
                    if (val < mn) mn = val;
                    if (val > mx) mx = val;
                }
                float sc = (mx - mn);
                if (sc < 1e-6f) sc = 1e-6f;
                sc /= 15.0f;
                ch_min[d] = mn; ch_sc[d] = sc; ch_inv[d] = 1.0f / sc;
                size_t ch_idx = ((size_t)l * H + h) * D + d;
                k_sc[ch_idx]  = zllm_fp32_to_fp16(sc);
                k_min[ch_idx] = zllm_fp32_to_fp16(mn);
            }
            for (int tb = 0; tb < S_body; tb++) {
                const uint16_t *src_k = s->key_cache + layer_off + (size_t)(tb + n_sinks) * (size_t)kv_dim + h * D;
                uint8_t *dst = k_pack + (((size_t)l * H + h) * S_body + tb) * (D / 2);
                for (int j = 0; j < D / 2; j++) {
                    int d0 = 2 * j, d1 = d0 + 1;
                    int q0 = (int)lrintf((zllm_fp16_to_fp32(src_k[d0]) - ch_min[d0]) * ch_inv[d0]);
                    int q1 = (int)lrintf((zllm_fp16_to_fp32(src_k[d1]) - ch_min[d1]) * ch_inv[d1]);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    dst[j] = (uint8_t)(q0 | (q1 << 4));
                }
            }

            /* 3. Values: per-token asymmetric INT4 across d in [0..D-1] */
            for (int tb = 0; tb < S_body; tb++) {
                const uint16_t *src_v = s->value_cache + layer_off + (size_t)(tb + n_sinks) * (size_t)kv_dim + h * D;
                float mn = 1e30f, mx = -1e30f;
                float vf[256];
                for (int d = 0; d < D; d++) {
                    vf[d] = zllm_fp16_to_fp32(src_v[d]);
                    if (vf[d] < mn) mn = vf[d];
                    if (vf[d] > mx) mx = vf[d];
                }
                float sc = (mx - mn);
                if (sc < 1e-6f) sc = 1e-6f;
                sc /= 15.0f;
                float inv = 1.0f / sc;
                size_t vm_idx = ((size_t)l * H + h) * S_body + tb;
                v_sc[vm_idx]  = zllm_fp32_to_fp16(sc);
                v_min[vm_idx] = zllm_fp32_to_fp16(mn);
                uint8_t *dst = v_pack + vm_idx * (D / 2);
                for (int j = 0; j < D / 2; j++) {
                    int q0 = (int)lrintf((vf[2 * j]     - mn) * inv);
                    int q1 = (int)lrintf((vf[2 * j + 1] - mn) * inv);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    dst[j] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return -2; }
    size_t nw = fwrite(buf, 1, aligned_len, fp);
    fclose(fp);
    free(buf);
    return (nw == aligned_len) ? 0 : -3;
}

static int kvr2_peek_seq(const char *path, int *out_S) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    Kvr2Header hdr;
    size_t nr = fread(&hdr, 1, sizeof(hdr), fp);
    fclose(fp);
    if (nr != sizeof(hdr) || memcmp(hdr.magic, "KVR2", 4) != 0) return -2;
    *out_S = (int)hdr.S;
    return 0;
}

static int kvr2_load(const char *path, const ZllmConfig *c, RunState *s, int *out_S) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < (long)sizeof(Kvr2Header)) { fclose(fp); return -2; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return -3; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(buf); fclose(fp); return -4; }
    fclose(fp);

    Kvr2Header hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (memcmp(hdr.magic, "KVR2", 4) != 0 ||
        (int)hdr.L != c->num_layers || (int)hdr.H != c->num_kv_heads || (int)hdr.D != c->head_dim) {
        fprintf(stderr, "zllm-run: incompatible KVR2 page %s\n", path);
        free(buf);
        return -5;
    }
    const int L = (int)hdr.L, H = (int)hdr.H, S = (int)hdr.S, D = (int)hdr.D, n_sinks = (int)hdr.n_sinks;
    const int S_body = S - n_sinks;
    const int kv_dim = H * D;
    if (S >= s->max_seq) { fprintf(stderr, "zllm-run: KVR2 S=%d exceeds ctx=%d\n", S, s->max_seq); free(buf); return -6; }

    size_t sink_nbytes = (size_t)L * (size_t)H * (size_t)n_sinks * (size_t)D * 2;
    size_t k_nbytes    = (size_t)L * (size_t)H * (size_t)S_body * (size_t)(D / 2);
    size_t k_meta      = (size_t)L * (size_t)H * (size_t)D * 2;
    size_t v_nbytes    = (size_t)L * (size_t)H * (size_t)S_body * (size_t)(D / 2);
    size_t v_meta      = (size_t)L * (size_t)H * (size_t)S_body * 2;

    const uint8_t  *p = buf + sizeof(hdr);
    const uint16_t *k_sinks = (const uint16_t *)p; p += sink_nbytes;
    const uint16_t *v_sinks = (const uint16_t *)p; p += sink_nbytes;
    const uint8_t  *k_pack  = p;                   p += k_nbytes;
    const uint16_t *k_sc    = (const uint16_t *)p; p += k_meta;
    const uint16_t *k_min   = (const uint16_t *)p; p += k_meta;
    const uint8_t  *v_pack  = p;                   p += v_nbytes;
    const uint16_t *v_sc    = (const uint16_t *)p; p += v_meta;
    const uint16_t *v_min   = (const uint16_t *)p;

    #pragma omp parallel for schedule(static)
    for (int l = 0; l < L; l++) {
        size_t layer_off = (size_t)l * (size_t)s->max_seq * (size_t)kv_dim;
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < n_sinks; t++) {
                const uint16_t *src_k = k_sinks + (((size_t)l * H + h) * n_sinks + t) * D;
                const uint16_t *src_v = v_sinks + (((size_t)l * H + h) * n_sinks + t) * D;
                uint16_t *dst_k = s->key_cache   + layer_off + (size_t)t * (size_t)kv_dim + h * D;
                uint16_t *dst_v = s->value_cache + layer_off + (size_t)t * (size_t)kv_dim + h * D;
                for (int d = 0; d < D; d++) {
                    dst_k[d] = zllm_fp32_to_fp16(zllm_bf16_to_fp32(src_k[d]));
                    dst_v[d] = zllm_fp32_to_fp16(zllm_bf16_to_fp32(src_v[d]));
                }
            }
            if (S_body <= 0) continue;

            float ch_sc[256], ch_min[256];
            for (int d = 0; d < D; d++) {
                size_t ch_idx = ((size_t)l * H + h) * D + d;
                ch_sc[d]  = zllm_fp16_to_fp32(k_sc[ch_idx]);
                ch_min[d] = zllm_fp16_to_fp32(k_min[ch_idx]);
            }
            for (int tb = 0; tb < S_body; tb++) {
                const uint8_t *kp = k_pack + (((size_t)l * H + h) * S_body + tb) * (D / 2);
                uint16_t *dk = s->key_cache + layer_off + (size_t)(tb + n_sinks) * (size_t)kv_dim + h * D;
                for (int j = 0; j < D / 2; j++) {
                    int d0 = 2 * j, d1 = d0 + 1;
                    dk[d0] = zllm_fp32_to_fp16((float)(kp[j] & 0x0F) * ch_sc[d0] + ch_min[d0]);
                    dk[d1] = zllm_fp32_to_fp16((float)(kp[j] >> 4)   * ch_sc[d1] + ch_min[d1]);
                }

                size_t vm_idx = ((size_t)l * H + h) * S_body + tb;
                float vsc = zllm_fp16_to_fp32(v_sc[vm_idx]);
                float vmn = zllm_fp16_to_fp32(v_min[vm_idx]);
                const uint8_t *vp = v_pack + vm_idx * (D / 2);
                uint16_t *dv = s->value_cache + layer_off + (size_t)(tb + n_sinks) * (size_t)kv_dim + h * D;
                for (int j = 0; j < D / 2; j++) {
                    dv[2 * j]     = zllm_fp32_to_fp16((float)(vp[j] & 0x0F) * vsc + vmn);
                    dv[2 * j + 1] = zllm_fp32_to_fp16((float)(vp[j] >> 4)   * vsc + vmn);
                }
            }
        }
    }
    free(buf);
    *out_S = S;
    return 0;
}

static char *read_text_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    buf[nr] = '\0';
    fclose(fp);
    return buf;
}

static void zllm_cuda_upload_linear(CudaRuntime *cr, const LinearWeight *src, CudaLinear *dst, int M, int K) {
    memset(dst, 0, sizeof(*dst));
    if (src->q4 && src->q4_scales) {
        dst->is_q4 = 1;
        dst->q4    = zllm_cu_upload(cr, src->q4,        (size_t)M * (size_t)(K / 2));
        dst->q4_sc = zllm_cu_upload(cr, src->q4_scales, (size_t)M * (size_t)(K / 32) * 2);
    } else if (src->q && src->scales) {
        dst->is_q4 = 0;
        dst->q8    = zllm_cu_upload(cr, src->q,      (size_t)M * (size_t)K);
        dst->sc    = zllm_cu_upload(cr, src->scales, (size_t)M * 2);
    }
    if (src->bias) dst->bias = zllm_cu_upload(cr, src->bias, (size_t)M * 2);
}

static void zllm_cuda_upload_bp3(CudaRuntime *cr, const BitPlaneWeight *src, CudaBP3 *dst, int M, int K) {
    size_t n_tiles = (size_t)(M / 16), n_groups = (size_t)(K / 128);
    dst->p0  = zllm_cu_upload(cr, src->plane0,  n_tiles * n_groups * 256);
    dst->p12 = zllm_cu_upload(cr, src->plane12, n_tiles * n_groups * 512);
    dst->sc  = zllm_cu_upload(cr, src->scales,  n_tiles * n_groups * 32);
}

static int zllm_cuda_upload_model(CudaRuntime *cr, const ZllmModel *mdl, int max_seq) {
    const ZllmConfig *c = &mdl->cfg;
    const int D = c->hidden_size, F = c->intermediate_size, V = c->vocab_size;
    const int q_dim = c->num_heads * c->head_dim, kv_dim = c->num_kv_heads * c->head_dim;

    if (mdl->embed_tokens.q && mdl->embed_tokens.scales) {
        cr->d_embed_q8 = zllm_cu_upload(cr, mdl->embed_tokens.q,      (size_t)V * (size_t)D);
        cr->d_embed_sc = zllm_cu_upload(cr, mdl->embed_tokens.scales, (size_t)V * 2);
    } else {
        cr->d_embed_fp16 = zllm_cu_upload(cr, mdl->embed_tokens.fp16, (size_t)V * (size_t)D * 2);
    }
    cr->d_final_norm = zllm_cu_upload(cr, mdl->final_norm, (size_t)D * sizeof(float));
    if (mdl->lm_head.q == mdl->embed_tokens.q && cr->d_embed_q8) {
        cr->d_lm_q8 = cr->d_embed_q8;
        cr->d_lm_sc = cr->d_embed_sc;
    } else if (mdl->lm_head.q && mdl->lm_head.scales) {
        cr->d_lm_q8 = zllm_cu_upload(cr, mdl->lm_head.q,      (size_t)V * (size_t)D);
        cr->d_lm_sc = zllm_cu_upload(cr, mdl->lm_head.scales, (size_t)V * 2);
    } else {
        fprintf(stderr, "zllm-cuda: GPU path currently requires INT8 embeddings/lm_head (.zllm v0.7+)\n");
        return -1;
    }

    cr->num_layers = c->num_layers;
    cr->layers = (CudaLayer *)calloc((size_t)c->num_layers, sizeof(CudaLayer));
    for (int l = 0; l < c->num_layers; l++) {
        const LayerWeights *lw = &mdl->layers[l];
        CudaLayer *cl = &cr->layers[l];
        cl->in_norm   = zllm_cu_upload(cr, lw->in_norm,   (size_t)D * sizeof(float));
        cl->post_norm = zllm_cu_upload(cr, lw->post_norm, (size_t)D * sizeof(float));
        zllm_cuda_upload_linear(cr, &lw->wq, &cl->wq, q_dim,  D);
        zllm_cuda_upload_linear(cr, &lw->wk, &cl->wk, kv_dim, D);
        zllm_cuda_upload_linear(cr, &lw->wv, &cl->wv, kv_dim, D);
        zllm_cuda_upload_linear(cr, &lw->wo, &cl->wo, D,      q_dim);
        zllm_cuda_upload_bp3(cr, &lw->w_gate, &cl->w_gate, F, D);
        zllm_cuda_upload_bp3(cr, &lw->w_up,   &cl->w_up,   F, D);
        zllm_cuda_upload_bp3(cr, &lw->w_down, &cl->w_down, D, F);
    }

    cr->max_seq      = max_seq;
    cr->d_x          = zllm_cu_alloc(cr, (size_t)D * sizeof(float));
    cr->d_xb         = zllm_cu_alloc(cr, (size_t)D * sizeof(float));
    cr->d_q          = zllm_cu_alloc(cr, (size_t)q_dim * sizeof(float));
    cr->d_k          = zllm_cu_alloc(cr, (size_t)kv_dim * sizeof(float));
    cr->d_v          = zllm_cu_alloc(cr, (size_t)kv_dim * sizeof(float));
    cr->d_hb         = zllm_cu_alloc(cr, (size_t)F * sizeof(float));
    cr->d_att_scores = zllm_cu_alloc(cr, (size_t)c->num_heads * (size_t)max_seq * sizeof(float));
    cr->d_k_cache    = zllm_cu_alloc(cr, (size_t)c->num_layers * (size_t)max_seq * (size_t)kv_dim * 2);
    cr->d_v_cache    = zllm_cu_alloc(cr, (size_t)c->num_layers * (size_t)max_seq * (size_t)kv_dim * 2);
    cr->d_blk_val    = zllm_cu_alloc(cr, 512 * sizeof(float));
    cr->d_blk_id     = zllm_cu_alloc(cr, 512 * sizeof(int));
    cr->d_out_tok    = zllm_cu_alloc(cr, sizeof(int));
    cr->d_recent     = zllm_cu_alloc(cr, 64 * sizeof(int));
    cr->d_step_meta  = zllm_cu_alloc(cr, 4 * sizeof(int));
    if (mdl->lm_screen_p0 && mdl->lm_screen_sc && (V % 16 == 0) && (D % 128 == 0)) {
        size_t n_tiles = (size_t)(V / 16), n_groups = (size_t)(D / 128);
        cr->d_lm_p0       = zllm_cu_upload(cr, mdl->lm_screen_p0, n_tiles * n_groups * 256);
        cr->d_lm_p0_sc    = zllm_cu_upload(cr, mdl->lm_screen_sc, n_tiles * n_groups * 32);
        cr->d_tile_scores = zllm_cu_alloc(cr, n_tiles * sizeof(float));
        cr->d_thresh      = zllm_cu_alloc(cr, sizeof(float));
    }
    return 0;
}

static void zllm_cuda_launch_linear(CudaRuntime *cr, CUdeviceptr d_out, CUdeviceptr d_x,
                                    const CudaLinear *w, int M, int K, int add_to_out) {
    unsigned int grid = (unsigned int)((M + 3) / 4);
    if (w->is_q4) {
        void *args[] = { &d_out, &d_x, (void *)&w->q4, (void *)&w->q4_sc, (void *)&w->bias, &M, &K, &add_to_out };
        cr->api.cuLaunchKernel(cr->fn_matvec_int4, grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
    } else {
        void *args[] = { &d_out, &d_x, (void *)&w->q8, (void *)&w->sc, (void *)&w->bias, &M, &K, &add_to_out };
        cr->api.cuLaunchKernel(cr->fn_matvec_int8, grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
    }
}

static inline void zllm_ev_begin(CudaRuntime *cr, int rec) {
    if (rec && cr->ev_count < 256) cr->api.cuEventRecord(cr->ev_pool[cr->ev_count * 2], cr->stream);
}
static inline void zllm_ev_end(CudaRuntime *cr, int rec, int slot) {
    if (rec && cr->ev_count < 256) {
        cr->api.cuEventRecord(cr->ev_pool[cr->ev_count * 2 + 1], cr->stream);
        cr->ev_slot[cr->ev_count] = slot;
        cr->ev_count++;
    }
}

static void zllm_cuda_enqueue_step(CudaRuntime *cr, const ZllmModel *mdl, int compute_logits,
                                   float rep_penalty, int pin_end, int rec_events) {
    const ZllmConfig *c = &mdl->cfg;
    int D = c->hidden_size, F = c->intermediate_size, V = c->vocab_size;
    int q_dim = c->num_heads * c->head_dim, kv_dim = c->num_kv_heads * c->head_dim;
    int n_heads = c->num_heads, n_kv_heads = c->num_kv_heads, head_dim = c->head_dim;
    int max_seq = cr->max_seq;
    float eps = c->rms_norm_eps, theta = c->rope_theta;
    int no_fwht = 0;
    int do_fwht = (c->ffn_hadamard == 128) ? 1 : 0;

    zllm_ev_begin(cr, rec_events);
    {
        unsigned int grid = (unsigned int)((D + 255) / 256);
        if (cr->d_embed_q8) {
            void *args[] = { &cr->d_x, &cr->d_embed_q8, &cr->d_embed_sc, &cr->d_step_meta, &D };
            cr->api.cuLaunchKernel(cr->fn_embed_int8, grid, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        } else {
            void *args[] = { &cr->d_x, &cr->d_embed_fp16, &cr->d_step_meta, &D };
            cr->api.cuLaunchKernel(cr->fn_embed_fp16, grid, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
    }
    zllm_ev_end(cr, rec_events, 7);

    for (int l = 0; l < c->num_layers; l++) {
        const CudaLayer *cl = &cr->layers[l];
        zllm_ev_begin(cr, rec_events);
        {
            void *args[] = { &cr->d_xb, &cr->d_x, (void *)&cl->in_norm, &D, &eps, &no_fwht };
            cr->api.cuLaunchKernel(cr->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        zllm_ev_end(cr, rec_events, 0);

        zllm_ev_begin(cr, rec_events);
        if (cl->wq.is_q4 && cl->wk.is_q4 && cl->wv.is_q4) {
            unsigned int qkv_grid = (unsigned int)((q_dim + 2 * kv_dim + 3) / 4);
            void *args[] = {
                &cr->d_q, &cr->d_k, &cr->d_v, &cr->d_xb,
                (void *)&cl->wq.q4, (void *)&cl->wq.q4_sc, (void *)&cl->wq.bias,
                (void *)&cl->wk.q4, (void *)&cl->wk.q4_sc, (void *)&cl->wk.bias,
                (void *)&cl->wv.q4, (void *)&cl->wv.q4_sc, (void *)&cl->wv.bias,
                &q_dim, &kv_dim, &D
            };
            cr->api.cuLaunchKernel(cr->fn_qkv_int4, qkv_grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        } else {
            zllm_cuda_launch_linear(cr, cr->d_q, cr->d_xb, &cl->wq, q_dim,  D, 0);
            zllm_cuda_launch_linear(cr, cr->d_k, cr->d_xb, &cl->wk, kv_dim, D, 0);
            zllm_cuda_launch_linear(cr, cr->d_v, cr->d_xb, &cl->wv, kv_dim, D, 0);
        }
        zllm_ev_end(cr, rec_events, 1);

        size_t layer_bytes = (size_t)l * (size_t)max_seq * (size_t)kv_dim * 2;
        CUdeviceptr lk = cr->d_k_cache + layer_bytes;
        CUdeviceptr lv = cr->d_v_cache + layer_bytes;
        zllm_ev_begin(cr, rec_events);
        {
            void *args[] = { &cr->d_q, &cr->d_k, &cr->d_v, &lk, &lv, &n_heads, &n_kv_heads, &head_dim, &cr->d_step_meta, &max_seq, &theta };
            cr->api.cuLaunchKernel(cr->fn_rope_kv_store, (unsigned int)n_heads, 1, 1, (unsigned int)(head_dim / 2), 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_xb, &cr->d_q, &lk, &lv, &cr->d_att_scores, &n_heads, &n_kv_heads, &head_dim, &cr->d_step_meta, &max_seq };
            cr->api.cuLaunchKernel(cr->fn_gqa_attention, (unsigned int)n_heads, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        zllm_ev_end(cr, rec_events, 2);

        zllm_ev_begin(cr, rec_events);
        zllm_cuda_launch_linear(cr, cr->d_x, cr->d_xb, &cl->wo, D, q_dim, 1);
        zllm_ev_end(cr, rec_events, 1);

        zllm_ev_begin(cr, rec_events);
        {
            void *args[] = { &cr->d_xb, &cr->d_x, (void *)&cl->post_norm, &D, &eps, &do_fwht };
            cr->api.cuLaunchKernel(cr->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        zllm_ev_end(cr, rec_events, 0);

        zllm_ev_begin(cr, rec_events);
        {
            void *args[] = {
                &cr->d_hb, &cr->d_xb,
                (void *)&cl->w_gate.p0, (void *)&cl->w_gate.p12, (void *)&cl->w_gate.sc,
                (void *)&cl->w_up.p0,   (void *)&cl->w_up.p12,   (void *)&cl->w_up.sc,
                &F, &D
            };
            cr->api.cuLaunchKernel(cr->fn_fused_swiglu_bp3, (unsigned int)(F / 16), 1, 1, 64, 1, 1, 0, cr->stream, args, NULL);
        }
        zllm_ev_end(cr, rec_events, 3);

        if (do_fwht) {
            zllm_ev_begin(cr, rec_events);
            void *args[] = { &cr->d_hb, &F };
            cr->api.cuLaunchKernel(cr->fn_fwht_128, (unsigned int)(F / 128), 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
            zllm_ev_end(cr, rec_events, 4);
        }

        zllm_ev_begin(cr, rec_events);
        {
            void *args[] = {
                &cr->d_x, &cr->d_hb,
                (void *)&cl->w_down.p0, (void *)&cl->w_down.p12, (void *)&cl->w_down.sc,
                &D, &F
            };
            cr->api.cuLaunchKernel(cr->fn_matvec_bp3_add, (unsigned int)(D / 16), 2, 1, 64, 1, 1, 0, cr->stream, args, NULL);
        }
        zllm_ev_end(cr, rec_events, 5);
    }

    if (!compute_logits) return;
    zllm_ev_begin(cr, rec_events);
    {
        void *args[] = { &cr->d_xb, &cr->d_x, &cr->d_final_norm, &D, &eps, &no_fwht };
        cr->api.cuLaunchKernel(cr->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
    }
    zllm_ev_end(cr, rec_events, 0);

    zllm_ev_begin(cr, rec_events);
    int n_blocks = 512;
    if (cr->d_lm_p0 && cr->d_lm_p0_sc) {
        int n_tiles = V / 16;
        {
            void *args[] = { &cr->d_tile_scores, &cr->d_blk_val, &cr->d_xb, &cr->d_lm_p0, &cr->d_lm_p0_sc, &n_tiles, &D };
            cr->api.cuLaunchKernel(cr->fn_lm_screen_p0, (unsigned int)n_tiles, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_thresh, &cr->d_tile_scores, &n_tiles };
            cr->api.cuLaunchKernel(cr->fn_lm_screen_thresh, 1, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_blk_val, &cr->d_blk_id, &cr->d_xb, &cr->d_lm_q8, &cr->d_lm_sc,
                             &cr->d_tile_scores, &cr->d_thresh, &V, &D, &pin_end, &cr->d_recent, &cr->d_step_meta, &rep_penalty };
            cr->api.cuLaunchKernel(cr->fn_lm_screen_refine, (unsigned int)n_blocks, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
    } else {
        int nr_zero = 0;
        void *args[] = { &cr->d_blk_val, &cr->d_blk_id, &cr->d_xb, &cr->d_lm_q8, &cr->d_lm_sc, &V, &D, &cr->d_recent, &nr_zero, &rep_penalty };
        cr->api.cuLaunchKernel(cr->fn_lm_s1, (unsigned int)n_blocks, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
    }
    {
        void *args[] = { &cr->d_out_tok, &cr->d_blk_val, &cr->d_blk_id, &n_blocks };
        cr->api.cuLaunchKernel(cr->fn_lm_s2, 1, 1, 1, 1, 1, 1, 0, cr->stream, args, NULL);
    }
    zllm_ev_end(cr, rec_events, 6);
    if (rec_events) cr->ev_tokens++;
}

static int zllm_cuda_forward_token(CudaRuntime *cr, const ZllmModel *mdl, int token_id, int pos,
                                   int compute_logits, const int *recent, int n_recent, float rep_penalty, int pin_end) {
    int V = mdl->cfg.vocab_size;
    if (token_id < 0 || token_id >= V) token_id = 0;
    int nr = (n_recent > 64) ? 64 : n_recent;
    int meta[3] = { token_id, pos, nr };
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_step_meta, meta, sizeof(meta), cr->stream);
    if (nr > 0 && recent) {
        cr->api.cuMemcpyHtoDAsync_v2(cr->d_recent, recent, (size_t)nr * sizeof(int), cr->stream);
    }

    if (!compute_logits) {
        zllm_cuda_enqueue_step(cr, mdl, 0, rep_penalty, pin_end, 0);
        return -1;
    }

    if (cr->gpu_profile) {
        int rec = (cr->gpu_profile == 2) ? 1 : 0;
        cr->ev_count = 0;
        zllm_cuda_enqueue_step(cr, mdl, 1, rep_penalty, pin_end, rec);
    } else if (!cr->graph_ready) {
        if (cr->api.cuStreamBeginCapture_v2(cr->stream, 0) == CUDA_SUCCESS) {
            zllm_cuda_enqueue_step(cr, mdl, 1, rep_penalty, pin_end, 0);
            if (cr->api.cuStreamEndCapture(cr->stream, &cr->decode_graph) == CUDA_SUCCESS &&
                cr->api.cuGraphInstantiateWithFlags(&cr->decode_graph_exec, cr->decode_graph, 0) == CUDA_SUCCESS) {
                cr->graph_ready = 1;
                cr->api.cuGraphLaunch(cr->decode_graph_exec, cr->stream);
            } else {
                zllm_cuda_enqueue_step(cr, mdl, 1, rep_penalty, pin_end, 0);
            }
        } else {
            zllm_cuda_enqueue_step(cr, mdl, 1, rep_penalty, pin_end, 0);
        }
    } else {
        cr->api.cuGraphLaunch(cr->decode_graph_exec, cr->stream);
    }

    int out_tok = 0;
    cr->api.cuMemcpyDtoHAsync_v2(&out_tok, cr->d_out_tok, sizeof(int), cr->stream);
    cr->api.cuStreamSynchronize(cr->stream);
    if (cr->gpu_profile == 2 && cr->ev_count > 0) {
        for (int i = 0; i < cr->ev_count; i++) {
            float ms = 0.0f;
            cr->api.cuEventElapsedTime(&ms, cr->ev_pool[i * 2], cr->ev_pool[i * 2 + 1]);
            cr->ev_ms[cr->ev_slot[i]] += (double)ms;
        }
    }
    return out_tok;
}

static void zllm_cuda_alloc_batch(CudaRuntime *cr, const ZllmModel *mdl, int max_b) {
    if (cr->batch_cap >= max_b) return;
    const ZllmConfig *c = &mdl->cfg;
    int D = c->hidden_size, F = c->intermediate_size, V = c->vocab_size;
    int q_dim = c->num_heads * c->head_dim, kv_dim = c->num_kv_heads * c->head_dim;
    cr->batch_cap = max_b;
    cr->d_bx           = zllm_cu_alloc(cr, (size_t)max_b * (size_t)D * sizeof(float));
    cr->d_bxb          = zllm_cu_alloc(cr, (size_t)max_b * (size_t)D * sizeof(float));
    cr->d_bq           = zllm_cu_alloc(cr, (size_t)max_b * (size_t)q_dim * sizeof(float));
    cr->d_bk           = zllm_cu_alloc(cr, (size_t)max_b * (size_t)kv_dim * sizeof(float));
    cr->d_bv           = zllm_cu_alloc(cr, (size_t)max_b * (size_t)kv_dim * sizeof(float));
    cr->d_bhb          = zllm_cu_alloc(cr, (size_t)max_b * (size_t)F * sizeof(float));
    cr->d_btok         = zllm_cu_alloc(cr, (size_t)max_b * sizeof(int));
    cr->d_bout         = zllm_cu_alloc(cr, (size_t)max_b * sizeof(int));
    cr->d_brecent      = zllm_cu_alloc(cr, (size_t)max_b * 64 * sizeof(int));
    cr->d_bmeta        = zllm_cu_alloc(cr, (size_t)max_b * 3 * sizeof(int));
    cr->d_btile_scores = zllm_cu_alloc(cr, (size_t)max_b * (size_t)(V / 16) * sizeof(float));
    cr->d_bthresh      = zllm_cu_alloc(cr, (size_t)max_b * sizeof(float));
    cr->d_bblk_val     = zllm_cu_alloc(cr, (size_t)max_b * 512 * sizeof(float));
    cr->d_bblk_id      = zllm_cu_alloc(cr, (size_t)max_b * 512 * sizeof(int));
}

static void zllm_cuda_enqueue_batch_verify(CudaRuntime *cr, const ZllmModel *mdl, int B,
                                           int compute_logits, float rep_penalty, int pin_end, int prof) {
    const ZllmConfig *c = &mdl->cfg;
    int D = c->hidden_size, F = c->intermediate_size, V = c->vocab_size;
    int q_dim = c->num_heads * c->head_dim, kv_dim = c->num_kv_heads * c->head_dim;
    int n_heads = c->num_heads, n_kv_heads = c->num_kv_heads, head_dim = c->head_dim;
    int max_seq = cr->max_seq;
    float eps = c->rms_norm_eps, theta = c->rope_theta;
    int no_fwht = 0, do_fwht = (c->ffn_hadamard == 128) ? 1 : 0;
    if (prof) { cr->ev_count = 0; cr->ev_tokens++; }
#define BPROF_BEG(slot) do { if (prof && cr->ev_count < 512) { cr->ev_slot[cr->ev_count] = (slot); cr->api.cuEventRecord(cr->ev_pool[cr->ev_count * 2], cr->stream); } } while (0)
#define BPROF_END()     do { if (prof && cr->ev_count < 512) { cr->api.cuEventRecord(cr->ev_pool[cr->ev_count * 2 + 1], cr->stream); cr->ev_count++; } } while (0)

    BPROF_BEG(7);
    {
        unsigned int gx = (unsigned int)((D + 255) / 256);
        void *args[] = { &cr->d_bx, &cr->d_embed_q8, &cr->d_embed_sc, &cr->d_btok, &B, &D };
        cr->api.cuLaunchKernel(cr->fn_b_embed_int8, gx, (unsigned int)B, 1, 256, 1, 1, 0, cr->stream, args, NULL);
    }
    BPROF_END();

    for (int l = 0; l < c->num_layers; l++) {
        const CudaLayer *cl = &cr->layers[l];
        BPROF_BEG(0);
        {
            void *args[] = { &cr->d_bxb, &cr->d_bx, (void *)&cl->in_norm, &D, &eps, &no_fwht, &B };
            cr->api.cuLaunchKernel(cr->fn_b_rmsnorm, (unsigned int)B, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();
        BPROF_BEG(1);
        {
            unsigned int qkv_grid = (unsigned int)((q_dim + 2 * kv_dim + 63) / 64);
            void *args[] = {
                &cr->d_bq, &cr->d_bk, &cr->d_bv, &cr->d_bxb,
                (void *)&cl->wq.q4, (void *)&cl->wq.q4_sc, (void *)&cl->wq.bias,
                (void *)&cl->wk.q4, (void *)&cl->wk.q4_sc, (void *)&cl->wk.bias,
                (void *)&cl->wv.q4, (void *)&cl->wv.q4_sc, (void *)&cl->wv.bias,
                &q_dim, &kv_dim, &D, &B
            };
            cr->api.cuLaunchKernel(cr->fn_b_qkv_int4, qkv_grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();

        size_t layer_bytes = (size_t)l * (size_t)max_seq * (size_t)kv_dim * 2;
        CUdeviceptr lk = cr->d_k_cache + layer_bytes;
        CUdeviceptr lv = cr->d_v_cache + layer_bytes;
        BPROF_BEG(2);
        {
            void *args[] = { &cr->d_bq, &cr->d_bk, &cr->d_bv, &lk, &lv, &n_heads, &n_kv_heads, &head_dim, &cr->d_step_meta, &max_seq, &theta, &B };
            cr->api.cuLaunchKernel(cr->fn_b_rope_kv, (unsigned int)n_heads, (unsigned int)B, 1, (unsigned int)(head_dim / 2), 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_bxb, &cr->d_bq, &lk, &lv, &n_heads, &n_kv_heads, &head_dim, &cr->d_step_meta, &max_seq, &B };
            cr->api.cuLaunchKernel(cr->fn_b_gqa, (unsigned int)n_heads, (unsigned int)B, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();
        BPROF_BEG(1);
        {
            int add_to = 1;
            unsigned int o_grid = (unsigned int)((D + 63) / 64);
            void *args[] = { &cr->d_bx, &cr->d_bxb, (void *)&cl->wo.q4, (void *)&cl->wo.q4_sc, (void *)&cl->wo.bias, &D, &q_dim, &add_to, &B };
            cr->api.cuLaunchKernel(cr->fn_b_matvec_int4, o_grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();

        BPROF_BEG(0);
        {
            void *args[] = { &cr->d_bxb, &cr->d_bx, (void *)&cl->post_norm, &D, &eps, &do_fwht, &B };
            cr->api.cuLaunchKernel(cr->fn_b_rmsnorm, (unsigned int)B, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();
        BPROF_BEG(3);
        {
            unsigned int f_grid = (unsigned int)((F / 16 + 3) / 4);
            void *args[] = {
                &cr->d_bhb, &cr->d_bxb,
                (void *)&cl->w_gate.p0, (void *)&cl->w_gate.p12, (void *)&cl->w_gate.sc,
                (void *)&cl->w_up.p0,   (void *)&cl->w_up.p12,   (void *)&cl->w_up.sc,
                &F, &D, &B
            };
            cr->api.cuLaunchKernel(cr->fn_b_swiglu_bp3, f_grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();
        if (do_fwht) {
            BPROF_BEG(4);
            void *args[] = { &cr->d_bhb, &F, &B };
            cr->api.cuLaunchKernel(cr->fn_b_fwht_128, (unsigned int)(F / 128), (unsigned int)B, 1, 128, 1, 1, 0, cr->stream, args, NULL);
            BPROF_END();
        }
        BPROF_BEG(5);
        {
            unsigned int d_grid = (unsigned int)((D / 16 + 3) / 4);
            void *args[] = {
                &cr->d_bx, &cr->d_bhb,
                (void *)&cl->w_down.p0, (void *)&cl->w_down.p12, (void *)&cl->w_down.sc,
                &D, &F, &B
            };
            cr->api.cuLaunchKernel(cr->fn_b_down_bp3, d_grid, 4, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();
    }

    if (compute_logits) {
        BPROF_BEG(0);
        {
            void *args[] = { &cr->d_bxb, &cr->d_bx, &cr->d_final_norm, &D, &eps, &no_fwht, &B };
            cr->api.cuLaunchKernel(cr->fn_b_rmsnorm, (unsigned int)B, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();

        BPROF_BEG(6);
        int n_blocks = 512, n_tiles = V / 16;
        {
            unsigned int p0_grid = (unsigned int)((n_tiles + 3) / 4);
            void *args[] = { &cr->d_btile_scores, &cr->d_bxb, &cr->d_lm_p0, &cr->d_lm_p0_sc, &n_tiles, &D, &B };
            cr->api.cuLaunchKernel(cr->fn_b_lm_p0, p0_grid, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_bthresh, &cr->d_btile_scores, &n_tiles, &B };
            cr->api.cuLaunchKernel(cr->fn_b_lm_thresh, (unsigned int)B, 1, 1, 256, 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_bblk_val, &cr->d_bblk_id, &cr->d_bxb, &cr->d_lm_q8, &cr->d_lm_sc,
                             &cr->d_btile_scores, &cr->d_bthresh, &V, &D, &pin_end, &cr->d_brecent, &cr->d_bmeta, &rep_penalty, &B };
            cr->api.cuLaunchKernel(cr->fn_b_lm_refine, (unsigned int)n_blocks, 1, 1, 128, 1, 1, 0, cr->stream, args, NULL);
        }
        {
            void *args[] = { &cr->d_bout, &cr->d_bblk_val, &cr->d_bblk_id, &n_blocks, &B };
            cr->api.cuLaunchKernel(cr->fn_b_lm_s2, 1, 1, 1, (unsigned int)B, 1, 1, 0, cr->stream, args, NULL);
        }
        BPROF_END();
    }
#undef BPROF_BEG
#undef BPROF_END
}

static void zllm_cuda_prefill_chunk(CudaRuntime *cr, const ZllmModel *mdl, const int *toks, int B, int pos0) {
    int meta[3] = { toks[0], pos0, 0 };
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_step_meta, meta, sizeof(meta), cr->stream);
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_btok, toks, (size_t)B * sizeof(int), cr->stream);
    zllm_cuda_enqueue_batch_verify(cr, mdl, B, 0, 1.0f, 0, 0);
}

static void zllm_cuda_verify_batch(CudaRuntime *cr, const ZllmModel *mdl, const int *in_toks, int B, int pos0,
                                   const int *gen_ids, int n_gen, float rep_penalty, int pin_end, int *out_preds) {
    int meta[3] = { in_toks[0], pos0, 0 };
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_step_meta, meta, sizeof(meta), cr->stream);
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_btok, in_toks, (size_t)B * sizeof(int), cr->stream);

    /* Exact per-slot recent history for 100% bit-exact repetition penalty parity! */
    int h_rec[8 * 64];
    int h_bmeta[8 * 3];
    for (int b = 0; b < B; b++) {
        int tot_hist = n_gen + b; /* gen_ids[0..n_gen-1] + in_toks[1..b] (already accepted draft tokens) */
        int win = (tot_hist < 64) ? tot_hist : 64;
        int start = tot_hist - win;
        for (int k = 0; k < win; k++) {
            int idx = start + k;
            h_rec[b * 64 + k] = (idx < n_gen) ? gen_ids[idx] : in_toks[1 + (idx - n_gen)];
        }
        h_bmeta[b * 3 + 0] = in_toks[b];
        h_bmeta[b * 3 + 1] = pos0 + b;
        h_bmeta[b * 3 + 2] = win;
    }
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_brecent, h_rec, (size_t)B * 64 * sizeof(int), cr->stream);
    cr->api.cuMemcpyHtoDAsync_v2(cr->d_bmeta, h_bmeta, (size_t)B * 3 * sizeof(int), cr->stream);

    if (cr->gpu_profile) {
        zllm_cuda_enqueue_batch_verify(cr, mdl, B, 1, rep_penalty, pin_end, cr->gpu_profile == 2);
    } else if (cr->verify_graph_B == B && cr->verify_graph_exec) {
        cr->api.cuGraphLaunch(cr->verify_graph_exec, cr->stream);
    } else if (!cr->verify_graph_exec && B > 1) {
        if (cr->api.cuStreamBeginCapture_v2(cr->stream, 0) == CUDA_SUCCESS) {
            zllm_cuda_enqueue_batch_verify(cr, mdl, B, 1, rep_penalty, pin_end, 0);
            if (cr->api.cuStreamEndCapture(cr->stream, &cr->verify_graph) == CUDA_SUCCESS &&
                cr->api.cuGraphInstantiateWithFlags(&cr->verify_graph_exec, cr->verify_graph, 0) == CUDA_SUCCESS) {
                cr->verify_graph_B = B;
                cr->api.cuGraphLaunch(cr->verify_graph_exec, cr->stream);
            } else {
                zllm_cuda_enqueue_batch_verify(cr, mdl, B, 1, rep_penalty, pin_end, 0);
            }
        } else {
            zllm_cuda_enqueue_batch_verify(cr, mdl, B, 1, rep_penalty, pin_end, 0);
        }
    } else {
        zllm_cuda_enqueue_batch_verify(cr, mdl, B, 1, rep_penalty, pin_end, 0);
    }

    cr->api.cuMemcpyDtoHAsync_v2(out_preds, cr->d_bout, (size_t)B * sizeof(int), cr->stream);
    cr->api.cuStreamSynchronize(cr->stream);
    if (cr->gpu_profile == 2 && cr->ev_count > 0) {
        for (int i = 0; i < cr->ev_count; i++) {
            float ms = 0.0f;
            cr->api.cuEventElapsedTime(&ms, cr->ev_pool[i * 2], cr->ev_pool[i * 2 + 1]);
            cr->ev_ms[cr->ev_slot[i]] += (double)ms;
        }
    }
}

/* -------------------------------------------------------------------------- */
/* 7d. CPU Mini-GEMM Batch Verify (`B <= 8` tokens per single weight load)    */
/* -------------------------------------------------------------------------- */
static void matvec_int4_g32_4rows_batch(
    float *out, int out_stride, const LinearWeight *w, int r0, int K, int B,
    const int8_t *xq_all, const float *xsc_all, const int32_t *xsum_all, int add_to_out)
{
    const int n_groups = K / 32;
    const size_t row_stride_q = (size_t)(K / 2);
    const uint8_t  *rq0 = w->q4 + (size_t)(r0 + 0) * row_stride_q;
    const uint8_t  *rq1 = w->q4 + (size_t)(r0 + 1) * row_stride_q;
    const uint8_t  *rq2 = w->q4 + (size_t)(r0 + 2) * row_stride_q;
    const uint8_t  *rq3 = w->q4 + (size_t)(r0 + 3) * row_stride_q;
    const uint16_t *rs0 = w->q4_scales + (size_t)(r0 + 0) * (size_t)n_groups;
    const uint16_t *rs1 = w->q4_scales + (size_t)(r0 + 1) * (size_t)n_groups;
    const uint16_t *rs2 = w->q4_scales + (size_t)(r0 + 2) * (size_t)n_groups;
    const uint16_t *rs3 = w->q4_scales + (size_t)(r0 + 3) * (size_t)n_groups;

#if ZLLM_HAS_AVX2
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m128 vacc[8];
    for (int b = 0; b < B; b++) vacc[b] = _mm_setzero_ps();
    for (int g = 0; g < n_groups; g++) {
        __m128i pk0 = _mm_loadu_si128((const __m128i *)(rq0 + g * 16));
        __m128i pk1 = _mm_loadu_si128((const __m128i *)(rq1 + g * 16));
        __m128i pk2 = _mm_loadu_si128((const __m128i *)(rq2 + g * 16));
        __m128i pk3 = _mm_loadu_si128((const __m128i *)(rq3 + g * 16));
        __m256i u0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk0, 4), mask_0f), _mm_and_si128(pk0, mask_0f));
        __m256i u1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk1, 4), mask_0f), _mm_and_si128(pk1, mask_0f));
        __m256i u2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk2, 4), mask_0f), _mm_and_si128(pk2, mask_0f));
        __m256i u3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(pk3, 4), mask_0f), _mm_and_si128(pk3, mask_0f));
#ifdef __F16C__
        __m128 sc4 = _mm_cvtph_ps(_mm_setr_epi16((short)rs0[g], (short)rs1[g], (short)rs2[g], (short)rs3[g], 0, 0, 0, 0));
#else
        __m128 sc4 = _mm_setr_ps(zllm_fp16_to_fp32(rs0[g]), zllm_fp16_to_fp32(rs1[g]),
                                 zllm_fp16_to_fp32(rs2[g]), zllm_fp16_to_fp32(rs3[g]));
#endif
        for (int b = 0; b < B; b++) {
            __m256i x32 = _mm256_loadu_si256((const __m256i *)(xq_all + (size_t)b * (size_t)K + g * 32));
            __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x32), ones16);
            __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x32), ones16);
            __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, x32), ones16);
            __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, x32), ones16);
            __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
            __m128i dots4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            dots4 = _mm_sub_epi32(dots4, _mm_set1_epi32(8 * xsum_all[b * n_groups + g]));
            vacc[b] = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(sc4, _mm_set1_ps(xsc_all[b * n_groups + g])), vacc[b]);
        }
    }
    __m128 b4 = _mm_setzero_ps();
    if (w->bias) {
#ifdef __F16C__
        b4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(w->bias + r0)));
#else
        b4 = _mm_setr_ps(zllm_fp16_to_fp32(w->bias[r0]), zllm_fp16_to_fp32(w->bias[r0+1]),
                         zllm_fp16_to_fp32(w->bias[r0+2]), zllm_fp16_to_fp32(w->bias[r0+3]));
#endif
    }
    for (int b = 0; b < B; b++) {
        float *dst = out + (size_t)b * (size_t)out_stride + r0;
        __m128 v = _mm_add_ps(vacc[b], b4);
        if (add_to_out) v = _mm_add_ps(v, _mm_loadu_ps(dst));
        _mm_storeu_ps(dst, v);
    }
#else
    for (int b = 0; b < B; b++) {
        float *dst = out + (size_t)b * (size_t)out_stride;
        float tmp[4];
        matvec_int4_g32_4rows(tmp - r0, w, r0, K, xq_all + (size_t)b * (size_t)K,
                              xsc_all + b * n_groups, xsum_all + b * n_groups);
        for (int k = 0; k < 4; k++) dst[r0 + k] = add_to_out ? (dst[r0 + k] + tmp[k]) : tmp[k];
    }
#endif
}

static void forward_batch_cpu(const ZllmModel *mdl, RunState *s, const int *in_toks, int B, int pos0,
                              const int *gen_ids, int n_gen, int *out_preds) {
    const ZllmConfig *c = &mdl->cfg;
    const int D = c->hidden_size, F = c->intermediate_size;
    const int q_dim = c->num_heads * c->head_dim, kv_dim = c->num_kv_heads * c->head_dim;
    const int kv_mul = c->num_heads / c->num_kv_heads;
    const float inv_sqrt_d = 1.0f / sqrtf((float)c->head_dim);

    float *bx  = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)D * sizeof(float));
    float *bxb = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)D * sizeof(float));
    float *bq  = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)q_dim * sizeof(float));
    float *bk  = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)kv_dim * sizeof(float));
    float *bv  = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)kv_dim * sizeof(float));
    float *bhb = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)F * sizeof(float));
    float *att_batch = (float *)zllm_aligned_alloc(64, (size_t)B * (size_t)c->num_heads * (size_t)s->max_seq * sizeof(float));
    int8_t  *xq_all   = (int8_t *)zllm_aligned_alloc(64, (size_t)B * (size_t)D * sizeof(int8_t));
    float   *xsc_all  = (float *)malloc((size_t)B * (size_t)(D / 32) * sizeof(float));
    int32_t *xsum_all = (int32_t *)malloc((size_t)B * (size_t)(D / 32) * sizeof(int32_t));
    int max_g = (F > D ? F : D) / 128;
    ActPrecompDyn ap_b[8];
    for (int b = 0; b < B; b++) act_precomp_alloc(&ap_b[b], max_g);

    for (int b = 0; b < B; b++) {
        int tid = in_toks[b];
        if (tid < 0 || tid >= c->vocab_size) tid = 0;
        const int8_t *erow = mdl->embed_tokens.q + (size_t)tid * (size_t)D;
        float sc = zllm_fp16_to_fp32(mdl->embed_tokens.scales[tid]);
        float *dst = bx + (size_t)b * (size_t)D;
        for (int i = 0; i < D; i++) dst[i] = (float)erow[i] * sc;
    }

    for (int l = 0; l < c->num_layers; l++) {
        const LayerWeights *lw = &mdl->layers[l];
        for (int b = 0; b < B; b++) {
            rmsnorm_fp32(bxb + (size_t)b * (size_t)D, bx + (size_t)b * (size_t)D, lw->in_norm, D, c->rms_norm_eps);
            quant_act_g32_avx2(bxb + (size_t)b * (size_t)D, D, xq_all + (size_t)b * (size_t)D,
                               xsc_all + (size_t)b * (size_t)(D / 32), xsum_all + (size_t)b * (size_t)(D / 32));
        }
        int nq4 = q_dim / 4, nk4 = kv_dim / 4, tot4 = nq4 + 2 * nk4;
        #pragma omp parallel for schedule(static)
        for (int idx = 0; idx < tot4; idx++) {
            if (idx < nq4) matvec_int4_g32_4rows_batch(bq, q_dim, &lw->wq, idx * 4, D, B, xq_all, xsc_all, xsum_all, 0);
            else if (idx < nq4 + nk4) matvec_int4_g32_4rows_batch(bk, kv_dim, &lw->wk, (idx - nq4) * 4, D, B, xq_all, xsc_all, xsum_all, 0);
            else matvec_int4_g32_4rows_batch(bv, kv_dim, &lw->wv, (idx - nq4 - nk4) * 4, D, B, xq_all, xsc_all, xsum_all, 0);
        }

        size_t layer_off = (size_t)l * (size_t)s->max_seq * (size_t)kv_dim;
        for (int b = 0; b < B; b++) {
            int p = pos0 + b;
            apply_rope_vec(bq + (size_t)b * (size_t)q_dim, c->num_heads, c->head_dim, p, c->rope_theta);
            apply_rope_vec(bk + (size_t)b * (size_t)kv_dim, c->num_kv_heads, c->head_dim, p, c->rope_theta);
            uint16_t *kd = s->key_cache   + layer_off + (size_t)p * (size_t)kv_dim;
            uint16_t *vd = s->value_cache + layer_off + (size_t)p * (size_t)kv_dim;
            const float *ks = bk + (size_t)b * (size_t)kv_dim;
            const float *vs = bv + (size_t)b * (size_t)kv_dim;
            for (int i = 0; i < kv_dim; i++) { kd[i] = zllm_fp32_to_fp16(ks[i]); vd[i] = zllm_fp32_to_fp16(vs[i]); }
        }

        #pragma omp parallel for schedule(static)
        for (int bh = 0; bh < B * c->num_heads; bh++) {
            int b = bh / c->num_heads, h = bh % c->num_heads;
            int p = pos0 + b;
            const float *qh = bq + (size_t)b * (size_t)q_dim + h * c->head_dim;
            float *oh = bxb + (size_t)b * (size_t)D + h * c->head_dim;
            int kvh = h / kv_mul;
            float *att_local = att_batch + (size_t)bh * (size_t)s->max_seq;
            float max_s = -1e30f;
            for (int t = 0; t <= p; t++) {
                const uint16_t *kh = s->key_cache + layer_off + (size_t)t * (size_t)kv_dim + kvh * c->head_dim;
                float dot = 0.0f;
                int d = 0;
#if ZLLM_HAS_AVX2 && defined(__F16C__)
                __m256 vdot = _mm256_setzero_ps();
                for (; d + 7 < c->head_dim; d += 8) {
                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kh + d))), vdot);
                }
                __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vdot), _mm256_extractf128_ps(vdot, 1));
                s4 = _mm_hadd_ps(s4, s4);
                s4 = _mm_hadd_ps(s4, s4);
                dot = _mm_cvtss_f32(s4);
#endif
                for (; d < c->head_dim; d++) dot += qh[d] * zllm_fp16_to_fp32(kh[d]);
                dot *= inv_sqrt_d;
                att_local[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int t = 0; t <= p; t++) { att_local[t] = expf(att_local[t] - max_s); sum_e += att_local[t]; }
            float inv_e = 1.0f / sum_e;
            for (int t = 0; t <= p; t++) att_local[t] *= inv_e;
            for (int d = 0; d < c->head_dim; d++) oh[d] = 0.0f;
            for (int t = 0; t <= p; t++) {
                const uint16_t *vh = s->value_cache + layer_off + (size_t)t * (size_t)kv_dim + kvh * c->head_dim;
                float a = att_local[t];
                int d = 0;
#if ZLLM_HAS_AVX2 && defined(__F16C__)
                __m256 va = _mm256_set1_ps(a);
                for (; d + 7 < c->head_dim; d += 8) {
                    __m256 cur = _mm256_loadu_ps(oh + d);
                    __m256 vv  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vh + d)));
                    _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(va, vv, cur));
                }
#endif
                for (; d < c->head_dim; d++) oh[d] += a * zllm_fp16_to_fp32(vh[d]);
            }
        }

        for (int b = 0; b < B; b++) {
            quant_act_g32_avx2(bxb + (size_t)b * (size_t)D, q_dim, xq_all + (size_t)b * (size_t)D,
                               xsc_all + (size_t)b * (size_t)(D / 32), xsum_all + (size_t)b * (size_t)(D / 32));
        }
        #pragma omp parallel for schedule(static)
        for (int idx = 0; idx < D / 4; idx++) {
            matvec_int4_g32_4rows_batch(bx, D, &lw->wo, idx * 4, q_dim, B, xq_all, xsc_all, xsum_all, 1);
        }

        /* FFN Batched Mini-GEMM (loads bp3 plane0/plane12/scales ONCE for all B tokens!) */
        for (int b = 0; b < B; b++) {
            float *xb = bxb + (size_t)b * (size_t)D;
            rmsnorm_fp32(xb, bx + (size_t)b * (size_t)D, lw->post_norm, D, c->rms_norm_eps);
            if (c->ffn_hadamard == 128) fwht_128_vec(xb, D);
            act_precomp_build(xb, D, &ap_b[b]);
        }
        const int n_tiles_f = F / 16, n_groups_d = D / 128;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n_tiles_f; t++) {
            float ag[8][16], au[8][16];
            memset(ag, 0, sizeof(ag)); memset(au, 0, sizeof(au));
            for (int g = 0; g < n_groups_d; g++) {
                size_t tg = (size_t)t * (size_t)n_groups_d + (size_t)g;
                const uint8_t  *gp0 = lw->w_gate.plane0 + tg * 256, *gp1 = lw->w_gate.plane12 + tg * 512, *gp2 = gp1 + 256;
                const uint8_t  *up0 = lw->w_up.plane0   + tg * 256, *up1 = lw->w_up.plane12   + tg * 512, *up2 = up1 + 256;
                const uint16_t *scg = lw->w_gate.scales + tg * 16, *scu = lw->w_up.scales + tg * 16;
                float fscg[16], fscu[16];
                for (int r = 0; r < 16; r++) { fscg[r] = zllm_fp16_to_fp32(scg[r]); fscu[r] = zllm_fp16_to_fp32(scu[r]); }
                for (int b = 0; b < B; b++) {
                    int32_t d0[16], d1[16], d2[16];
                    float xsc = ap_b[b].group_sc[g];
                    plane_dot_simd(gp0, &ap_b[b], g, d0); plane_dot_simd(gp1, &ap_b[b], g, d1); plane_dot_simd(gp2, &ap_b[b], g, d2);
                    for (int r = 0; r < 16; r++) ag[b][r] += fscg[r] * xsc * (float)(4 * d0[r] + 2 * d1[r] + d2[r]);
                    plane_dot_simd(up0, &ap_b[b], g, d0); plane_dot_simd(up1, &ap_b[b], g, d1); plane_dot_simd(up2, &ap_b[b], g, d2);
                    for (int r = 0; r < 16; r++) au[b][r] += fscu[r] * xsc * (float)(4 * d0[r] + 2 * d1[r] + d2[r]);
                }
            }
            for (int b = 0; b < B; b++) {
                float *dst = bhb + (size_t)b * (size_t)F + t * 16;
                for (int r = 0; r < 16; r++) { float gv = ag[b][r]; dst[r] = (gv / (1.0f + expf(-gv))) * au[b][r]; }
            }
        }

        for (int b = 0; b < B; b++) {
            float *hb = bhb + (size_t)b * (size_t)F;
            if (c->ffn_hadamard == 128) fwht_128_vec(hb, F);
            act_precomp_build(hb, F, &ap_b[b]);
        }
        const int n_tiles_d = D / 16, n_groups_f = F / 128;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < n_tiles_d; t++) {
            float acc[8][16];
            memset(acc, 0, sizeof(acc));
            for (int g = 0; g < n_groups_f; g++) {
                size_t tg = (size_t)t * (size_t)n_groups_f + (size_t)g;
                const uint8_t  *dp0 = lw->w_down.plane0 + tg * 256, *dp1 = lw->w_down.plane12 + tg * 512, *dp2 = dp1 + 256;
                const uint16_t *scd = lw->w_down.scales + tg * 16;
                float fscd[16];
                for (int r = 0; r < 16; r++) fscd[r] = zllm_fp16_to_fp32(scd[r]);
                for (int b = 0; b < B; b++) {
                    int32_t d0[16], d1[16], d2[16];
                    float xsc = ap_b[b].group_sc[g];
                    plane_dot_simd(dp0, &ap_b[b], g, d0); plane_dot_simd(dp1, &ap_b[b], g, d1); plane_dot_simd(dp2, &ap_b[b], g, d2);
                    for (int r = 0; r < 16; r++) acc[b][r] += fscd[r] * xsc * (float)(4 * d0[r] + 2 * d1[r] + d2[r]);
                }
            }
            for (int b = 0; b < B; b++) {
                float *dst = bx + (size_t)b * (size_t)D + t * 16;
                for (int r = 0; r < 16; r++) dst[r] += acc[b][r];
            }
        }
    }

    int rec_tmp[64];
    for (int b = 0; b < B; b++) {
        rmsnorm_fp32(s->xb, bx + (size_t)b * (size_t)D, mdl->final_norm, D, c->rms_norm_eps);
        int tot_hist = n_gen + b;
        int win = (tot_hist < 64) ? tot_hist : 64;
        int start = tot_hist - win;
        for (int k = 0; k < win; k++) {
            int idx = start + k;
            rec_tmp[k] = (idx < n_gen) ? gen_ids[idx] : in_toks[1 + (idx - n_gen)];
        }
        out_preds[b] = lm_head_argmax_screened(s->xb, mdl, &s->ap, s->ts, s->lm_tiles, s->pin_tokens,
                                               s->stop_ids, s->n_stop, rec_tmp, win, s->rep_penalty,
                                               s->temp, s->top_p, &s->rng);
    }

    for (int b = 0; b < B; b++) act_precomp_free(&ap_b[b]);
    free(xsum_all); free(xsc_all);
    zllm_aligned_free(xq_all); zllm_aligned_free(att_batch); zllm_aligned_free(bhb); zllm_aligned_free(bv);
    zllm_aligned_free(bk); zllm_aligned_free(bq); zllm_aligned_free(bxb); zllm_aligned_free(bx);
}

/* -------------------------------------------------------------------------- */
/* 8. Standalone CLI (`zllm-run`)                                             */
/* -------------------------------------------------------------------------- */

static const char *detect_simd_name(void) {
#if ZLLM_HAS_AVX512_VPOPCNTDQ
    return "AVX-512 VPOPCNTDQ";
#elif ZLLM_HAS_AVX2
    return "AVX2 VPSHUFB";
#else
    return "Portable Scalar";
#endif
}

static int is_stop_id(const int *stop_ids, int n_stop, int tok) {
    for (int i = 0; i < n_stop; i++) if (stop_ids[i] == tok) return 1;
    return 0;
}

static void add_stop_id(int *stop_ids, int *n_stop, int tok) {
    if (tok < 0 || *n_stop >= 8) return;
    if (!is_stop_id(stop_ids, *n_stop, tok)) stop_ids[(*n_stop)++] = tok;
}

static int is_stop_token(const RunState *s, int tok) {
    return is_stop_id(s->stop_ids, s->n_stop, tok);
}

static void add_stop_token(RunState *s, int tok) {
    add_stop_id(s->stop_ids, &s->n_stop, tok);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <model.zllm> [--prompt \"Hello\"] [--doc file.txt] [--save-kv page.kvr2] "
                "[--load-kv page.kvr2] [--chat] [--interactive|-i] [--tokens \"1,2,3\"] "
                "[--steps 64] [--ctx-size 2048] [--threads 0] [--keep-ratio 1.0] [--lm-tiles 512] "
                "[--pin-tokens 8192] [--repeat-penalty 1.10] [--temp 0.0] [--top-p 0.9] [--seed 42] [--profile]\n",
                argv[0]);
        return 1;
    }
    const char *model_path  = argv[1];
    const char *prompt_text = NULL;
    const char *doc_path    = NULL;
    const char *save_kv     = NULL;
    const char *load_kv     = NULL;
    const char *tokens_str  = NULL;
    const char *dump_logits = NULL;
    const char *draft_path  = NULL;
    int   draft_k     = 4;
    int   use_chat    = 0;
    int   use_gpu     = 0;
    int   interactive = 0;
    int   steps       = 64;
    int   ctx_size    = 2048;
    int   threads     = 0;
    float keep_ratio  = 1.0f;
    int   lm_tiles    = 512;
    int   pin_tokens  = 8192;
    float rep_penalty = 1.10f;
    float temp        = 0.0f;
    float top_p       = 0.9f;
    uint32_t seed     = 42u;
    int   do_profile  = 0;
    int   gpu_profile = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_text = argv[++i];
        else if (strcmp(argv[i], "--doc") == 0 && i + 1 < argc) doc_path = argv[++i];
        else if (strcmp(argv[i], "--save-kv") == 0 && i + 1 < argc) save_kv = argv[++i];
        else if (strcmp(argv[i], "--load-kv") == 0 && i + 1 < argc) load_kv = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_str = argv[++i];
        else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_logits = argv[++i];
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft_path = argv[++i];
        else if (strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) draft_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chat") == 0) use_chat = 1;
        else if (strcmp(argv[i], "--gpu") == 0) use_gpu = 1;
        else if (strcmp(argv[i], "--interactive") == 0 || strcmp(argv[i], "-i") == 0) { interactive = 1; use_chat = 1; }
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) ctx_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep-ratio") == 0 && i + 1 < argc) keep_ratio = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lm-tiles") == 0 && i + 1 < argc) lm_tiles = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pin-tokens") == 0 && i + 1 < argc) pin_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--profile") == 0) do_profile = 1;
        else if (strcmp(argv[i], "--gpu-profile") == 0) gpu_profile = 1;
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

    if (interactive) {
        if (!mdl.vocab.bytes || !mdl.vocab.offsets || !mdl.vocab.ranks) {
            fprintf(stderr, "zllm-run: --interactive requires embedded vocab tables\n");
            free(mdl.layers);
            zllm_mmap_close(&mm);
            return 1;
        }
        vocab_build_hash(&mdl.vocab);
        if (use_gpu) {
            if (load_kv || save_kv) {
                fprintf(stderr, "zllm-run: --load-kv / --save-kv is currently supported in CPU mode only (omit --gpu).\n");
                free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
                return 1;
            }
            if (temp > 0.0f) {
                fprintf(stderr, "[zllm-run] Note: --gpu currently uses greedy decoding (ignoring --temp %.2f).\n", temp);
            }
            int max_seq = (ctx_size > steps + 128) ? ctx_size : (steps + 128);
            double t_cu0 = zllm_now_ms();
            CudaRuntime cr;
            if (zllm_cuda_init(&cr) != 0 || zllm_cuda_upload_model(&cr, &mdl, max_seq) != 0) {
                if (cr.ctx) cr.api.cuCtxDestroy_v2(cr.ctx);
                free(cr.layers);
                free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
                return 1;
            }
            if (cr.cc_major >= 8 && cr.fn_b_qkv_int4) {
                zllm_cuda_alloc_batch(&cr, &mdl, 8);
            }
            double cu_init_ms = zllm_now_ms() - t_cu0;

            int im_start = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_start|>", 12);
            int im_end   = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_end|>", 10);
            int stop_ids[8], n_stop = 0;
            add_stop_id(stop_ids, &n_stop, mdl.cfg.eos_token_id);
            add_stop_id(stop_ids, &n_stop, im_end);
            add_stop_id(stop_ids, &n_stop, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|endoftext|>", 13));
            add_stop_id(stop_ids, &n_stop, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|eot_id|>", 10));

            printf("[zllm-run] Interactive chat (GPU) | %s (sm_%d%d, %.1f/%.1f MiB VRAM) | L=%d D=%d F=%d | ctx=%d | mmap=%.1f ms | cuda_init=%.1f ms\n",
                   cr.dev_name, cr.cc_major, cr.cc_minor,
                   (double)cr.used_vram / (1024.0 * 1024.0), (double)cr.total_vram / (1024.0 * 1024.0),
                   mdl.cfg.num_layers, mdl.cfg.hidden_size, mdl.cfg.intermediate_size,
                   max_seq, open_ms, cu_init_ms);
            printf("[zllm-run] Type a message (or /reset to clear KV cache, /exit to quit).\n");

            char line[4096];
            int turn_toks[4096];
            int gen_ids[2048];
            int pos = 0;

            for (;;) {
                printf("\n> ");
                fflush(stdout);
                if (!fgets(line, sizeof(line), stdin)) break;
                size_t len = strlen(line);
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
                if (len == 0) continue;
                if (strcmp(line, "/exit") == 0 || strcmp(line, "exit") == 0 || strcmp(line, "quit") == 0) break;
                if (strcmp(line, "/reset") == 0) {
                    pos = 0;
                    printf("[zllm-run] KV cache cleared.\n");
                    continue;
                }

                int n_turn = 0;
                if (im_start >= 0 && im_end >= 0) {
                    turn_toks[n_turn++] = im_start;
                    n_turn += vocab_encode_bpe(&mdl.vocab, "user\n", turn_toks + n_turn, 4096 - n_turn);
                    n_turn += vocab_encode_bpe(&mdl.vocab, line, turn_toks + n_turn, 4096 - n_turn);
                    turn_toks[n_turn++] = im_end;
                    n_turn += vocab_encode_bpe(&mdl.vocab, "\n", turn_toks + n_turn, 4096 - n_turn);
                    turn_toks[n_turn++] = im_start;
                    n_turn += vocab_encode_bpe(&mdl.vocab, "assistant\n", turn_toks + n_turn, 4096 - n_turn);
                } else {
                    n_turn = vocab_encode_bpe(&mdl.vocab, line, turn_toks, 4096);
                }
                if (pos + n_turn + steps + 8 >= max_seq) {
                    printf("[zllm-run] Context window reached (%d/%d); resetting KV cache.\n", pos, max_seq);
                    pos = 0;
                }

                double t_p0 = zllm_now_ms();
                int next_tok = 0;
                int i = 0;
                if (cr.cc_major >= 8 && cr.fn_b_qkv_int4 && n_turn > 8) {
                    while (i + 8 < n_turn) {
                        zllm_cuda_prefill_chunk(&cr, &mdl, turn_toks + i, 8, pos);
                        pos += 8;
                        i += 8;
                    }
                }
                for (; i < n_turn; i++) {
                    next_tok = zllm_cuda_forward_token(&cr, &mdl, turn_toks[i], pos++, (i == n_turn - 1), NULL, 0, rep_penalty, pin_tokens);
                }
                cr.api.cuCtxSynchronize();
                double p_ms = zllm_now_ms() - t_p0;

                int n_gen = 0;
                if (steps > 0 && !is_stop_id(stop_ids, n_stop, next_tok)) {
                    gen_ids[n_gen++] = next_tok;
                    vocab_print_token(&mdl.vocab, next_tok);
                    fflush(stdout);
                }
                double t_d0 = zllm_now_ms();
                for (int s = 1; s < steps && n_gen < 2048 && pos < max_seq - 4; s++) {
                    if (is_stop_id(stop_ids, n_stop, next_tok)) break;
                    int win = (n_gen < 64) ? n_gen : 64;
                    next_tok = zllm_cuda_forward_token(&cr, &mdl, next_tok, pos++, 1, gen_ids + (n_gen - win), win, rep_penalty, pin_tokens);
                    if (is_stop_id(stop_ids, n_stop, next_tok)) break;
                    gen_ids[n_gen++] = next_tok;
                    vocab_print_token(&mdl.vocab, next_tok);
                    fflush(stdout);
                }
                cr.api.cuCtxSynchronize();
                double d_ms = zllm_now_ms() - t_d0;

                if (im_end >= 0 && pos < max_seq - 2) {
                    zllm_cuda_forward_token(&cr, &mdl, im_end, pos++, 0, NULL, 0, rep_penalty, pin_tokens);
                    int nl_tok[4];
                    int n_nl = vocab_encode_bpe(&mdl.vocab, "\n", nl_tok, 4);
                    for (int k = 0; k < n_nl && pos < max_seq - 1; k++) {
                        zllm_cuda_forward_token(&cr, &mdl, nl_tok[k], pos++, 0, NULL, 0, rep_penalty, pin_tokens);
                    }
                    cr.api.cuStreamSynchronize(cr.stream);
                }
                double dec_tps = (n_gen > 1 && d_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / d_ms) : 0.0;
                printf("\n[prefill %d tok @ %.1f tok/s | decode %d tok @ %.1f tok/s | ctx %d/%d]\n",
                       n_turn, (double)n_turn * 1000.0 / (p_ms > 1e-6 ? p_ms : 1.0),
                       n_gen, dec_tps, pos, max_seq);
            }

            if (cr.decode_graph_exec) cr.api.cuGraphExecDestroy(cr.decode_graph_exec);
            if (cr.decode_graph) cr.api.cuGraphDestroy(cr.decode_graph);
            cr.api.cuCtxDestroy_v2(cr.ctx);
            free(cr.layers);
            free(mdl.vocab.ht_ids);
            free(mdl.layers);
            zllm_mmap_close(&mm);
            return 0;
        }
        int loaded_S = 0;
        if (load_kv) {
            if (kvr2_peek_seq(load_kv, &loaded_S) != 0) {
                fprintf(stderr, "zllm-run: failed to open KVR2 page %s\n", load_kv);
                free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm); return 1;
            }
        }
        int max_seq = (ctx_size > loaded_S + steps + 128) ? ctx_size : (loaded_S + steps + 128);
        RunState state;
        run_state_alloc(&state, &mdl.cfg, max_seq, keep_ratio, lm_tiles, pin_tokens, rep_penalty);
        state.temp = temp; state.top_p = top_p; state.rng = seed ? seed : 42u;
        int im_start = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_start|>", 12);
        int im_end   = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_end|>", 10);
        add_stop_token(&state, mdl.cfg.eos_token_id);
        add_stop_token(&state, im_end);
        add_stop_token(&state, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|endoftext|>", 13));
        add_stop_token(&state, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|eot_id|>", 10));

        int pos = 0;
        if (load_kv) {
            double t_kv0 = zllm_now_ms();
            if (kvr2_load(load_kv, &mdl.cfg, &state, &pos) != 0) {
                run_state_free(&state); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm); return 1;
            }
            printf("[zllm-run] Loaded KVR2 SSD page %s (%d tokens) in %.2f ms\n", load_kv, pos, zllm_now_ms() - t_kv0);
        }

        printf("[zllm-run] Interactive chat | ISA=%s | L=%d D=%d F=%d | ctx=%d | threads=%d | mmap=%.2f ms\n",
               detect_simd_name(), mdl.cfg.num_layers, mdl.cfg.hidden_size, mdl.cfg.intermediate_size,
               max_seq, omp_get_max_threads(), open_ms);
        printf("[zllm-run] Type a message (or /reset to clear KV cache, /exit to quit).\n");

        char line[4096];
        int turn_toks[4096];
        int gen_ids[2048];

        for (;;) {
            printf("\n> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            if (strcmp(line, "/exit") == 0 || strcmp(line, "exit") == 0 || strcmp(line, "quit") == 0) break;
            if (strcmp(line, "/reset") == 0) {
                pos = 0;
                printf("[zllm-run] KV cache cleared.\n");
                continue;
            }

            int n_turn = 0;
            if (im_start >= 0 && im_end >= 0) {
                turn_toks[n_turn++] = im_start;
                n_turn += vocab_encode_bpe(&mdl.vocab, "user\n", turn_toks + n_turn, 4096 - n_turn);
                n_turn += vocab_encode_bpe(&mdl.vocab, line, turn_toks + n_turn, 4096 - n_turn);
                turn_toks[n_turn++] = im_end;
                n_turn += vocab_encode_bpe(&mdl.vocab, "\n", turn_toks + n_turn, 4096 - n_turn);
                turn_toks[n_turn++] = im_start;
                n_turn += vocab_encode_bpe(&mdl.vocab, "assistant\n", turn_toks + n_turn, 4096 - n_turn);
            } else {
                n_turn = vocab_encode_bpe(&mdl.vocab, line, turn_toks, 4096);
            }
            if (pos + n_turn + steps + 8 >= max_seq) {
                printf("[zllm-run] Context window reached (%d/%d); resetting KV cache.\n", pos, max_seq);
                pos = 0;
            }

            double t_p0 = zllm_now_ms();
            int next_tok = 0;
            for (int i = 0; i < n_turn; i++) {
                next_tok = forward_token(&mdl, &state, turn_toks[i], pos++, (i == n_turn - 1), NULL, 0);
            }
            double p_ms = zllm_now_ms() - t_p0;

            int n_gen = 0;
            if (steps > 0 && !is_stop_token(&state, next_tok)) {
                gen_ids[n_gen++] = next_tok;
                vocab_print_token(&mdl.vocab, next_tok);
                fflush(stdout);
            }
            double t_d0 = zllm_now_ms();
            for (int s = 1; s < steps && n_gen < 2048 && pos < max_seq - 4; s++) {
                if (is_stop_token(&state, next_tok)) break;
                int win = (n_gen < 64) ? n_gen : 64;
                next_tok = forward_token(&mdl, &state, next_tok, pos++, 1, gen_ids + (n_gen - win), win);
                if (is_stop_token(&state, next_tok)) break;
                gen_ids[n_gen++] = next_tok;
                vocab_print_token(&mdl.vocab, next_tok);
                fflush(stdout);
            }
            double d_ms = zllm_now_ms() - t_d0;

            if (im_end >= 0 && pos < max_seq - 2) {
                forward_token(&mdl, &state, im_end, pos++, 0, NULL, 0);
                int nl_tok[4];
                int n_nl = vocab_encode_bpe(&mdl.vocab, "\n", nl_tok, 4);
                for (int i = 0; i < n_nl && pos < max_seq - 1; i++) {
                    forward_token(&mdl, &state, nl_tok[i], pos++, 0, NULL, 0);
                }
            }
            double dec_tps = (n_gen > 1 && d_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / d_ms) : 0.0;
            printf("\n[prefill %d tok @ %.1f tok/s | decode %d tok @ %.1f tok/s | ctx %d/%d]\n",
                   n_turn, (double)n_turn * 1000.0 / (p_ms > 1e-6 ? p_ms : 1.0),
                   n_gen, dec_tps, pos, max_seq);
        }

        run_state_free(&state);
        free(mdl.vocab.ht_ids);
        free(mdl.layers);
        zllm_mmap_close(&mm);
        return 0;
    }

    int *prompt = (int *)malloc(16384 * sizeof(int));
    int n_prompt = 0;

    if (doc_path || prompt_text) {
        if (!mdl.vocab.bytes || !mdl.vocab.offsets || !mdl.vocab.ranks) {
            fprintf(stderr, "zllm-run: --prompt/--doc requires embedded vocab tables\n");
            free(prompt); free(mdl.layers); zllm_mmap_close(&mm); return 1;
        }
        vocab_build_hash(&mdl.vocab);
        int im_start = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_start|>", 12);
        int im_end   = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_end|>", 10);

        if (doc_path) {
            char *doc_txt = read_text_file(doc_path);
            if (!doc_txt) {
                fprintf(stderr, "zllm-run: failed to read --doc %s\n", doc_path);
                free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm); return 1;
            }
            if (im_start >= 0 && im_end >= 0) {
                prompt[n_prompt++] = im_start;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "system\nYou are a precise factual assistant. Answer using only the document.<|im_end|>\n", prompt + n_prompt, 16384 - n_prompt);
                /* Replace literal <|im_end|> cleanly: encode properly */
                n_prompt = 0;
                prompt[n_prompt++] = im_start;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "system\nYou are a precise factual assistant. Answer using only the document.", prompt + n_prompt, 16384 - n_prompt);
                prompt[n_prompt++] = im_end;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "\n", prompt + n_prompt, 16384 - n_prompt);
                prompt[n_prompt++] = im_start;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "user\nDocument:\n", prompt + n_prompt, 16384 - n_prompt);
                n_prompt += vocab_encode_bpe(&mdl.vocab, doc_txt, prompt + n_prompt, 16384 - n_prompt);
                n_prompt += vocab_encode_bpe(&mdl.vocab, "\n", prompt + n_prompt, 16384 - n_prompt);
            } else {
                n_prompt += vocab_encode_bpe(&mdl.vocab, doc_txt, prompt + n_prompt, 16384 - n_prompt);
            }
            free(doc_txt);
        }

        if (prompt_text) {
            if (load_kv) {
                /* Continuing after a precomputed KVR2 document prefix */
                n_prompt += vocab_encode_bpe(&mdl.vocab, "Question: ", prompt + n_prompt, 16384 - n_prompt);
                n_prompt += vocab_encode_bpe(&mdl.vocab, prompt_text, prompt + n_prompt, 16384 - n_prompt);
                if (im_start >= 0 && im_end >= 0) {
                    prompt[n_prompt++] = im_end;
                    n_prompt += vocab_encode_bpe(&mdl.vocab, "\n", prompt + n_prompt, 16384 - n_prompt);
                    prompt[n_prompt++] = im_start;
                    n_prompt += vocab_encode_bpe(&mdl.vocab, "assistant\n", prompt + n_prompt, 16384 - n_prompt);
                }
            } else if (doc_path) {
                n_prompt += vocab_encode_bpe(&mdl.vocab, "Question: ", prompt + n_prompt, 16384 - n_prompt);
                n_prompt += vocab_encode_bpe(&mdl.vocab, prompt_text, prompt + n_prompt, 16384 - n_prompt);
                if (im_start >= 0 && im_end >= 0) {
                    prompt[n_prompt++] = im_end;
                    n_prompt += vocab_encode_bpe(&mdl.vocab, "\n", prompt + n_prompt, 16384 - n_prompt);
                    prompt[n_prompt++] = im_start;
                    n_prompt += vocab_encode_bpe(&mdl.vocab, "assistant\n", prompt + n_prompt, 16384 - n_prompt);
                }
            } else if (use_chat && im_start >= 0 && im_end >= 0) {
                prompt[n_prompt++] = im_start;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "user\n", prompt + n_prompt, 16384 - n_prompt);
                n_prompt += vocab_encode_bpe(&mdl.vocab, prompt_text, prompt + n_prompt, 16384 - n_prompt);
                prompt[n_prompt++] = im_end;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "\n", prompt + n_prompt, 16384 - n_prompt);
                prompt[n_prompt++] = im_start;
                n_prompt += vocab_encode_bpe(&mdl.vocab, "assistant\n", prompt + n_prompt, 16384 - n_prompt);
            } else {
                n_prompt += vocab_encode_bpe(&mdl.vocab, prompt_text, prompt + n_prompt, 16384 - n_prompt);
            }
        }
    } else if (tokens_str) {
        const char *p = tokens_str;
        while (*p && n_prompt < 16384) {
            char *endp = NULL;
            long id = strtol(p, &endp, 10);
            if (endp == p) break;
            prompt[n_prompt++] = (int)id;
            p = (*endp == ',') ? endp + 1 : endp;
        }
    }
    if (n_prompt == 0) { prompt[0] = 1; n_prompt = 1; }

    int loaded_S = 0;
    if (load_kv) {
        if (kvr2_peek_seq(load_kv, &loaded_S) != 0) {
            fprintf(stderr, "zllm-run: failed to read KVR2 header %s\n", load_kv);
            free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm); return 1;
        }
    }

    int max_seq = loaded_S + n_prompt + steps + 32;

    if (use_gpu) {
        if (load_kv || save_kv) {
            fprintf(stderr, "zllm-run: --load-kv / --save-kv is currently supported in CPU mode only (omit --gpu).\n");
            free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
            return 1;
        }
        if (temp > 0.0f) {
            fprintf(stderr, "[zllm-run] Note: --gpu currently uses greedy decoding (ignoring --temp %.2f).\n", temp);
        }
        double t_cu0 = zllm_now_ms();
        CudaRuntime cr;
        if (zllm_cuda_init(&cr) != 0 || zllm_cuda_upload_model(&cr, &mdl, max_seq) != 0) {
            if (cr.ctx) cr.api.cuCtxDestroy_v2(cr.ctx);
            free(cr.layers);
            free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm); return 1;
        }
        double cu_init_ms = zllm_now_ms() - t_cu0;
        int stop_ids[8], n_stop = 0;
        if (mdl.cfg.eos_token_id >= 0) stop_ids[n_stop++] = mdl.cfg.eos_token_id;
        if (mdl.vocab.ht_ids) {
            int s1 = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_end|>", 10);
            int s2 = vocab_lookup(&mdl.vocab, (const uint8_t *)"<|endoftext|>", 13);
            if (s1 >= 0) stop_ids[n_stop++] = s1;
            if (s2 >= 0) stop_ids[n_stop++] = s2;
        }

        printf("[zllm-run] GPU=%s (sm_%d%d, %.1f/%.1f MiB VRAM) | L=%d D=%d F=%d | mmap=%.1f ms | cuda_init=%.1f ms\n",
               cr.dev_name, cr.cc_major, cr.cc_minor,
               (double)cr.used_vram / (1024.0 * 1024.0), (double)cr.total_vram / (1024.0 * 1024.0),
               mdl.cfg.num_layers, mdl.cfg.hidden_size, mdl.cfg.intermediate_size, open_ms, cu_init_ms);

        double t_p0 = zllm_now_ms();
        int next_tok = 0, pos = 0;
        if (cr.cc_major >= 8 && cr.fn_b_qkv_int4 && n_prompt > 8 && !dump_logits) {
            zllm_cuda_alloc_batch(&cr, &mdl, 8);
            while (pos + 8 < n_prompt) {
                zllm_cuda_prefill_chunk(&cr, &mdl, prompt + pos, 8, pos);
                pos += 8;
            }
        }
        for (int i = pos; i < n_prompt; i++) {
            next_tok = zllm_cuda_forward_token(&cr, &mdl, prompt[i], pos++, (i == n_prompt - 1), NULL, 0, rep_penalty, pin_tokens);
        }
        cr.api.cuCtxSynchronize();
        double p_ms = zllm_now_ms() - t_p0;

        if (dump_logits) {
            float *h_xb = (float *)malloc((size_t)mdl.cfg.hidden_size * sizeof(float));
            float *h_lg = (float *)malloc((size_t)mdl.cfg.vocab_size * sizeof(float));
            cr.api.cuMemcpyDtoH_v2(h_xb, cr.d_xb, (size_t)mdl.cfg.hidden_size * sizeof(float));
            #pragma omp parallel for schedule(static)
            for (int v = 0; v < mdl.cfg.vocab_size; v++) {
                h_lg[v] = dot_linear_row(&mdl.lm_head, v, h_xb, mdl.cfg.hidden_size);
            }
            FILE *fp = fopen(dump_logits, "wb");
            if (fp) { fwrite(h_lg, sizeof(float), (size_t)mdl.cfg.vocab_size, fp); fclose(fp); }
            free(h_xb); free(h_lg);
        }

        int gen_ids[2048], n_gen = 0;
        int stopped = 0;
        for (int k = 0; k < n_stop; k++) if (next_tok == stop_ids[k]) stopped = 1;
        if (steps > 0 && !stopped) {
            gen_ids[n_gen++] = next_tok;
            if (prompt_text) { printf("OUTPUT: "); vocab_print_token(&mdl.vocab, next_tok); fflush(stdout); }
        }
        double t_d0 = zllm_now_ms();
        if (draft_path && draft_k >= 1 && draft_k <= 7 && !stopped) {
            if (cr.cc_major < 8 || !cr.fn_b_qkv_int4) {
                fprintf(stderr, "zllm-run: --gpu --draft requires an Ampere+ GPU (sm_80+, detected sm_%d%d).\n",
                        cr.cc_major, cr.cc_minor);
                if (cr.decode_graph_exec) cr.api.cuGraphExecDestroy(cr.decode_graph_exec);
                if (cr.decode_graph) cr.api.cuGraphDestroy(cr.decode_graph);
                cr.api.cuCtxDestroy_v2(cr.ctx);
                free(cr.layers); free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
                return 1;
            }
            ZllmMmap d_mm;
            ZllmModel d_mdl;
            if (zllm_mmap_open(draft_path, &d_mm) != 0 || zllm_model_bind(&d_mm, &d_mdl) != 0) {
                fprintf(stderr, "zllm-run: failed to load --draft %s\n", draft_path);
                return 1;
            }
            CudaRuntime cr_d;
            zllm_cuda_init_shared(&cr_d, &cr);
            zllm_cuda_upload_model(&cr_d, &d_mdl, max_seq);
            zllm_cuda_alloc_batch(&cr, &mdl, 8);
            zllm_cuda_alloc_batch(&cr_d, &d_mdl, 8);
            printf("[zllm-run] Speculative GPU Draft=%s (K=%d, Draft VRAM=%.1f MiB, Total VRAM=%.1f MiB)\n",
                   draft_path, draft_k, (double)cr_d.used_vram / (1024.0 * 1024.0),
                   (double)(cr.used_vram + cr_d.used_vram) / (1024.0 * 1024.0));
            /* Prefill draft KV cache on prompt (chunk-8 Tensor Core!) */
            int d_pos = 0;
            while (d_pos + 8 <= n_prompt) {
                zllm_cuda_prefill_chunk(&cr_d, &d_mdl, prompt + d_pos, 8, d_pos);
                d_pos += 8;
            }
            for (int i = d_pos; i < n_prompt; i++) {
                zllm_cuda_forward_token(&cr_d, &d_mdl, prompt[i], i, 0, NULL, 0, 1.0f, pin_tokens);
            }
            cr.api.cuCtxSynchronize();
            t_d0 = zllm_now_ms();

            int last_tok = next_tok;
            int total_steps = 0, total_accepted = 0;
            double total_verify_ms = 0.0, total_draft_ms = 0.0;
            int d_tok[8], in_toks[8], t_pred[8];
            if (gpu_profile) {
                for (int i = 0; i < 1024; i++) cr.api.cuEventCreate(&cr.ev_pool[i], 0);
                zllm_cuda_print_kernel_regs(&cr);
            }

            while (n_gen < steps && n_gen < 2048 && !stopped) {
                int rem = steps - n_gen;
                int k_cur = (rem > draft_k) ? draft_k : (rem - 1);
                if (k_cur <= 0) {
                    int win = (n_gen < 64) ? n_gen : 64;
                    next_tok = zllm_cuda_forward_token(&cr, &mdl, last_tok, pos++, 1, gen_ids + (n_gen - win), win, rep_penalty, pin_tokens);
                    for (int k = 0; k < n_stop; k++) if (next_tok == stop_ids[k]) stopped = 1;
                    if (!stopped) {
                        gen_ids[n_gen++] = next_tok;
                        if (prompt_text) { vocab_print_token(&mdl.vocab, next_tok); fflush(stdout); }
                    }
                    break;
                }
                double td0 = zllm_now_ms();
                int d_in = last_tok;
                for (int i = 0; i < k_cur; i++) {
                    d_tok[i] = zllm_cuda_forward_token(&cr_d, &d_mdl, d_in, pos + i, 1, NULL, 0, 1.0f, pin_tokens);
                    d_in = d_tok[i];
                }
                total_draft_ms += (zllm_now_ms() - td0);

                in_toks[0] = last_tok;
                for (int i = 0; i < k_cur; i++) in_toks[i + 1] = d_tok[i];
                if (gpu_profile) cr.gpu_profile = (total_steps >= 2 && k_cur == draft_k) ? 2 : 1;
                double tv0 = zllm_now_ms();
                zllm_cuda_verify_batch(&cr, &mdl, in_toks, k_cur + 1, pos, gen_ids, n_gen, rep_penalty, pin_tokens, t_pred);
                total_verify_ms += (zllm_now_ms() - tv0);
                total_steps++;

                int accepted = 0, mismatched = 0;
                for (int i = 0; i < k_cur; i++) {
                    if (t_pred[i] == d_tok[i]) {
                        for (int k = 0; k < n_stop; k++) if (d_tok[i] == stop_ids[k]) stopped = 1;
                        if (stopped) break;
                        gen_ids[n_gen++] = d_tok[i];
                        if (prompt_text) { vocab_print_token(&mdl.vocab, d_tok[i]); fflush(stdout); }
                        accepted++;
                    } else {
                        for (int k = 0; k < n_stop; k++) if (t_pred[i] == stop_ids[k]) stopped = 1;
                        if (!stopped) {
                            gen_ids[n_gen++] = t_pred[i];
                            if (prompt_text) { vocab_print_token(&mdl.vocab, t_pred[i]); fflush(stdout); }
                            last_tok = t_pred[i];
                        }
                        pos += accepted + 1;
                        mismatched = 1;
                        break;
                    }
                }
                total_accepted += accepted;
                if (!stopped && !mismatched) {
                    int bonus = t_pred[k_cur];
                    for (int k = 0; k < n_stop; k++) if (bonus == stop_ids[k]) stopped = 1;
                    if (!stopped) {
                        gen_ids[n_gen++] = bonus;
                        if (prompt_text) { vocab_print_token(&mdl.vocab, bonus); fflush(stdout); }
                        zllm_cuda_forward_token(&cr_d, &d_mdl, d_tok[k_cur - 1], pos + k_cur, 0, NULL, 0, 1.0f, pin_tokens);
                        pos += k_cur + 1;
                        last_tok = bonus;
                    }
                }
            }
            cr.api.cuCtxSynchronize();
            double d_ms = zllm_now_ms() - t_d0;
            if (prompt_text && n_gen > 0) printf("\n");
            double dec_tps = (n_gen > 1 && d_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / d_ms) : 0.0;
            printf("[zllm-run] GPU Speculative Decode: %d tok in %.1f ms (%.2f tok/s) | steps=%d | avg_accept=%.2f/%d | verify=%.2f ms/step | draft=%.2f ms/step\n",
                   n_gen, d_ms, dec_tps, total_steps,
                   total_steps > 0 ? (double)total_accepted / (double)total_steps : 0.0, draft_k,
                   total_steps > 0 ? total_verify_ms / (double)total_steps : 0.0,
                   total_steps > 0 ? total_draft_ms / (double)total_steps : 0.0);
            printf("TOKENS:");
            for (int i = 0; i < n_gen; i++) printf("%s%d", (i == 0 ? " " : ","), gen_ids[i]);
            printf("\n");
            if (gpu_profile && cr.ev_tokens > 0) {
                double n = (double)cr.ev_tokens, tot = 0.0;
                for (int i = 0; i < 8; i++) tot += cr.ev_ms[i] / n;
                const char *names[8] = {
                    "k_batch_rmsnorm (pre+post+final)",
                    "Attn QKV + O_proj (int4_g32)",
                    "RoPE + KV write + GQA (B)",
                    "FFN gate+up+SwiGLU (bp3)",
                    "k_batch_fwht_128 (d_hb)",
                    "FFN down_proj (bp3)",
                    "lm_head (B x Plane0+Stage2)",
                    "Embed lookup (int8)"
                };
                printf("\n[gpu-verify-profile] B=%d averaged over %d verify steps (graph_off):\n", draft_k + 1, cr.ev_tokens);
                for (int i = 0; i < 8; i++) {
                    double m = cr.ev_ms[i] / n;
                    printf("  %-32s | %6.3f ms/step | %5.1f%%\n", names[i], m, 100.0 * m / (tot > 1e-9 ? tot : 1.0));
                }
                printf("  %-32s | %6.3f ms/step | 100.0%%\n", "SUM (GPU verify kernels)", tot);
                for (int i = 0; i < 1024; i++) cr.api.cuEventDestroy_v2(cr.ev_pool[i]);
            }
            free(cr_d.layers); free(d_mdl.layers); zllm_mmap_close(&d_mm);
            cr.api.cuCtxDestroy_v2(cr.ctx);
            free(cr.layers); free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
            return 0;
        }
        if (gpu_profile) {
            for (int i = 0; i < 512; i++) cr.api.cuEventCreate(&cr.ev_pool[i], 0);
            zllm_cuda_print_kernel_regs(&cr);
        }
        for (int s = 1; s < steps && n_gen < 2048 && !stopped; s++) {
            int win = (n_gen < 64) ? n_gen : 64;
            if (gpu_profile) cr.gpu_profile = (s > 16) ? 2 : 1; /* 16-tok warmup, then CUDA Event record */
            next_tok = zllm_cuda_forward_token(&cr, &mdl, next_tok, pos++, 1, gen_ids + (n_gen - win), win, rep_penalty, pin_tokens);
            for (int k = 0; k < n_stop; k++) if (next_tok == stop_ids[k]) stopped = 1;
            if (stopped) break;
            gen_ids[n_gen++] = next_tok;
            if (prompt_text) { vocab_print_token(&mdl.vocab, next_tok); fflush(stdout); }
        }
        cr.api.cuCtxSynchronize();
        double d_ms = zllm_now_ms() - t_d0;
        if (prompt_text && n_gen > 0) printf("\n");
        double dec_tps = (n_gen > 1 && d_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / d_ms) : 0.0;
        printf("[zllm-run] GPU Prefill: %d tok in %.1f ms (%.2f tok/s) | GPU Decode: %d tok in %.1f ms (%.2f tok/s)\n",
               n_prompt, p_ms, (double)n_prompt * 1000.0 / (p_ms > 1e-6 ? p_ms : 1.0), n_gen, d_ms, dec_tps);
        printf("TOKENS:");
        for (int i = 0; i < n_gen; i++) printf("%s%d", (i == 0 ? " " : ","), gen_ids[i]);
        printf("\n");
        if (gpu_profile && cr.ev_tokens > 0) {
            double n = (double)cr.ev_tokens;
            double tot = 0.0;
            for (int i = 0; i < 8; i++) tot += cr.ev_ms[i] / n;
            const char *names[8] = {
                "k_rmsnorm (pre+post_fwht+final)",
                "Attn QKV + O_proj (int4_g32)",
                "RoPE + KV write + GQA Attention",
                "FFN gate+up+SwiGLU (bp3)",
                "k_fwht_128 (d_hb, 70x128)",
                "FFN down_proj (bp3)",
                "lm_head (Plane-0 + Stage-2)",
                "Embed lookup (int8)"
            };
            printf("\n[gpu-profile] Averaged over %d decode tokens (after 16-tok warmup, graph_off):\n", cr.ev_tokens);
            for (int i = 0; i < 8; i++) {
                double m = cr.ev_ms[i] / n;
                printf("  %-32s | %6.3f ms/tok | %5.1f%%\n", names[i], m, 100.0 * m / (tot > 1e-9 ? tot : 1.0));
            }
            printf("  %-32s | %6.3f ms/tok | 100.0%%\n", "SUM (GPU kernels only)", tot);
            for (int i = 0; i < 512; i++) cr.api.cuEventDestroy_v2(cr.ev_pool[i]);
        }
        cr.api.cuCtxDestroy_v2(cr.ctx);
        free(cr.layers); free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
        return 0;
    }

    RunState state;
    run_state_alloc(&state, &mdl.cfg, max_seq, keep_ratio, lm_tiles, pin_tokens, rep_penalty);
    state.temp = temp; state.top_p = top_p; state.rng = seed ? seed : 42u;
    add_stop_token(&state, mdl.cfg.eos_token_id);
    if (mdl.vocab.ht_ids) {
        add_stop_token(&state, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|im_end|>", 10));
        add_stop_token(&state, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|endoftext|>", 13));
        add_stop_token(&state, vocab_lookup(&mdl.vocab, (const uint8_t *)"<|eot_id|>", 10));
    }

    printf("[zllm-run] ISA=%s | L=%d D=%d F=%d H=%d/%d V=%d | keep=%.2f | lm_screen=%s | threads=%d | mmap=%.2f ms\n",
           detect_simd_name(), mdl.cfg.num_layers, mdl.cfg.hidden_size, mdl.cfg.intermediate_size,
           mdl.cfg.num_heads, mdl.cfg.num_kv_heads, mdl.cfg.vocab_size,
           keep_ratio, (mdl.lm_screen_p0 && lm_tiles > 0) ? "on" : "off",
           omp_get_max_threads(), open_ms);

    int pos = 0;
    double kv_load_ms = 0.0;
    if (load_kv) {
        double t_kv0 = zllm_now_ms();
        if (kvr2_load(load_kv, &mdl.cfg, &state, &pos) != 0) {
            run_state_free(&state); free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm); return 1;
        }
        kv_load_ms = zllm_now_ms() - t_kv0;
        printf("[zllm-run] Loaded KVR2 SSD page %s (%d tokens) in %.2f ms\n", load_kv, pos, kv_load_ms);
    }

    double t_pref0 = zllm_now_ms();
    int next_tok = 0;
    int need_logits = (save_kv && !prompt_text) ? 0 : 1;
    for (int i = 0; i < n_prompt; i++) {
        next_tok = forward_token(&mdl, &state, prompt[i], pos++, (need_logits && i == n_prompt - 1), NULL, 0);
    }
    double pref_ms = zllm_now_ms() - t_pref0;

    if (dump_logits) {
        float *h_lg = (float *)malloc((size_t)mdl.cfg.vocab_size * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < mdl.cfg.vocab_size; v++) {
            h_lg[v] = dot_linear_row(&mdl.lm_head, v, state.xb, mdl.cfg.hidden_size);
        }
        FILE *fp = fopen(dump_logits, "wb");
        if (fp) { fwrite(h_lg, sizeof(float), (size_t)mdl.cfg.vocab_size, fp); fclose(fp); }
        free(h_lg);
    }

    if (save_kv) {
        double t_sv0 = zllm_now_ms();
        if (kvr2_save(save_kv, &mdl.cfg, &state, pos) != 0) {
            fprintf(stderr, "zllm-run: failed to save KVR2 page %s\n", save_kv);
        } else {
            printf("[zllm-run] Saved KVR2 SSD page %s (%d tokens) in %.2f ms\n", save_kv, pos, zllm_now_ms() - t_sv0);
        }
        if (!prompt_text) {
            printf("[zllm-run] Indexed %d tokens in %.1f ms (%.2f tok/s)\n",
                   n_prompt, pref_ms, (double)n_prompt * 1000.0 / (pref_ms > 1e-6 ? pref_ms : 1.0));
            run_state_free(&state); free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
            return 0;
        }
    }

    int gen_ids[2048];
    int n_gen = 0;
    if (steps > 0 && !is_stop_token(&state, next_tok)) {
        gen_ids[n_gen++] = next_tok;
        if (prompt_text) {
            printf("OUTPUT: ");
            vocab_print_token(&mdl.vocab, next_tok);
            fflush(stdout);
        }
    }

    double t_dec0 = zllm_now_ms();
    if (draft_path && draft_k >= 1 && draft_k <= 7 && steps > 0 && !is_stop_token(&state, next_tok)) {
        ZllmMmap d_mm;
        ZllmModel d_mdl;
        if (zllm_mmap_open(draft_path, &d_mm) != 0 || zllm_model_bind(&d_mm, &d_mdl) != 0) {
            fprintf(stderr, "zllm-run: failed to load --draft %s\n", draft_path);
            return 1;
        }
        RunState d_state;
        run_state_alloc(&d_state, &d_mdl.cfg, max_seq, keep_ratio, lm_tiles, pin_tokens, 1.0f);
        d_state.temp = 0.0f;
        for (int i = 0; i < n_prompt; i++) forward_token(&d_mdl, &d_state, prompt[i], i, 0, NULL, 0);
        t_dec0 = zllm_now_ms();

        int last_tok = next_tok, stopped = 0;
        int total_steps = 0, total_accepted = 0;
        double total_verify_ms = 0.0, total_draft_ms = 0.0;
        int d_tok[8], in_toks[8], t_pred[8];

        while (n_gen < steps && n_gen < 2048 && !stopped) {
            int rem = steps - n_gen;
            int k_cur = (rem > draft_k) ? draft_k : (rem - 1);
            if (k_cur <= 0) {
                int win = (n_gen < 64) ? n_gen : 64;
                next_tok = forward_token(&mdl, &state, last_tok, pos++, 1, gen_ids + (n_gen - win), win);
                if (!is_stop_token(&state, next_tok)) {
                    gen_ids[n_gen++] = next_tok;
                    if (prompt_text) { vocab_print_token(&mdl.vocab, next_tok); fflush(stdout); }
                }
                break;
            }
            double td0 = zllm_now_ms();
            int d_in = last_tok;
            for (int i = 0; i < k_cur; i++) {
                d_tok[i] = forward_token(&d_mdl, &d_state, d_in, pos + i, 1, NULL, 0);
                d_in = d_tok[i];
            }
            total_draft_ms += (zllm_now_ms() - td0);

            in_toks[0] = last_tok;
            for (int i = 0; i < k_cur; i++) in_toks[i + 1] = d_tok[i];
            double tv0 = zllm_now_ms();
            forward_batch_cpu(&mdl, &state, in_toks, k_cur + 1, pos, gen_ids, n_gen, t_pred);
            total_verify_ms += (zllm_now_ms() - tv0);
            total_steps++;

            int accepted = 0, mismatched = 0;
            for (int i = 0; i < k_cur; i++) {
                if (t_pred[i] == d_tok[i]) {
                    if (is_stop_token(&state, d_tok[i])) { stopped = 1; break; }
                    gen_ids[n_gen++] = d_tok[i];
                    if (prompt_text) { vocab_print_token(&mdl.vocab, d_tok[i]); fflush(stdout); }
                    accepted++;
                } else {
                    if (is_stop_token(&state, t_pred[i])) { stopped = 1; }
                    else {
                        gen_ids[n_gen++] = t_pred[i];
                        if (prompt_text) { vocab_print_token(&mdl.vocab, t_pred[i]); fflush(stdout); }
                        last_tok = t_pred[i];
                    }
                    pos += accepted + 1;
                    mismatched = 1;
                    break;
                }
            }
            total_accepted += accepted;
            if (!stopped && !mismatched) {
                int bonus = t_pred[k_cur];
                if (is_stop_token(&state, bonus)) { stopped = 1; }
                else {
                    gen_ids[n_gen++] = bonus;
                    if (prompt_text) { vocab_print_token(&mdl.vocab, bonus); fflush(stdout); }
                    forward_token(&d_mdl, &d_state, d_tok[k_cur - 1], pos + k_cur, 0, NULL, 0);
                    pos += k_cur + 1;
                    last_tok = bonus;
                }
            }
        }
        double dec_ms = zllm_now_ms() - t_dec0;
        if (prompt_text && n_gen > 0) printf("\n");
        double dec_tps = (n_gen > 1 && dec_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / dec_ms) : 0.0;
        printf("[zllm-run] CPU Speculative Decode: %d tok in %.1f ms (%.2f tok/s) | steps=%d | avg_accept=%.2f/%d | verify=%.2f ms/step | draft=%.2f ms/step\n",
               n_gen, dec_ms, dec_tps, total_steps,
               total_steps > 0 ? (double)total_accepted / (double)total_steps : 0.0, draft_k,
               total_steps > 0 ? total_verify_ms / (double)total_steps : 0.0,
               total_steps > 0 ? total_draft_ms / (double)total_steps : 0.0);
        printf("TOKENS:");
        for (int i = 0; i < n_gen; i++) printf("%s%d", (i == 0 ? " " : ","), gen_ids[i]);
        printf("\n");
        run_state_free(&d_state); free(d_mdl.layers); zllm_mmap_close(&d_mm);
        run_state_free(&state); free(prompt); free(mdl.vocab.ht_ids); free(mdl.layers); zllm_mmap_close(&mm);
        return 0;
    }
    state.do_profile = do_profile;
    for (int s = 1; s < steps && n_gen < 2048; s++) {
        if (is_stop_token(&state, next_tok)) break;
        int win = (n_gen < 64) ? n_gen : 64;
        next_tok = forward_token(&mdl, &state, next_tok, pos++, 1, gen_ids + (n_gen - win), win);
        if (is_stop_token(&state, next_tok)) break;
        gen_ids[n_gen++] = next_tok;
        if (prompt_text) {
            vocab_print_token(&mdl.vocab, next_tok);
            fflush(stdout);
        }
    }
    double dec_ms = zllm_now_ms() - t_dec0;
    if (prompt_text && n_gen > 0) printf("\n");

    double dec_tok_s = (n_gen > 1 && dec_ms > 0.0) ? ((double)(n_gen - 1) * 1000.0 / dec_ms) : 0.0;
    if (load_kv) {
        printf("[zllm-run] TTFT (KVR2 load %.1f ms + query %d tok %.1f ms) = %.1f ms | Decode: %d tok in %.1f ms (%.2f tok/s)\n",
               kv_load_ms, n_prompt, pref_ms, kv_load_ms + pref_ms, n_gen, dec_ms, dec_tok_s);
    } else {
        printf("[zllm-run] Prefill: %d tok in %.1f ms (%.2f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s)\n",
               n_prompt, pref_ms, (double)n_prompt * 1000.0 / (pref_ms > 1e-6 ? pref_ms : 1.0),
               n_gen, dec_ms, dec_tok_s);
    }
    if (do_profile && state.prof_tokens > 0) {
        double n = (double)state.prof_tokens;
        printf("[profile/tok] attn=%.2f ms (qkv=%.2f gqa=%.2f o=%.2f) | ffn=%.2f ms | fwht=%.2f ms | lm_head=%.2f ms | sum=%.2f ms\n",
               state.prof_attn_ms / n, state.prof_qkv_ms / n, state.prof_gqa_ms / n, state.prof_o_ms / n,
               state.prof_ffn_ms / n, state.prof_fwht_ms / n, state.prof_lm_ms / n,
               (state.prof_attn_ms + state.prof_ffn_ms + state.prof_fwht_ms + state.prof_lm_ms) / n);
    }
    printf("TOKENS:");
    for (int i = 0; i < n_gen; i++) printf("%s%d", (i == 0 ? " " : ","), gen_ids[i]);
    printf("\n");

    run_state_free(&state);
    free(prompt);
    free(mdl.vocab.ht_ids);
    free(mdl.layers);
    zllm_mmap_close(&mm);
    return 0;
}
