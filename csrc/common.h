#ifndef ZLLM_COMMON_H
#define ZLLM_COMMON_H

#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <malloc.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_thread_num(void)  { return 0; }
static inline int omp_get_num_threads(void) { return 1; }
#endif

/* Compile-time ISA detection flags */
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
#define ZLLM_HAS_AVX512_VPOPCNTDQ 1
#else
#define ZLLM_HAS_AVX512_VPOPCNTDQ 0
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#define ZLLM_HAS_AVX512_VNNI 1
#else
#define ZLLM_HAS_AVX512_VNNI 0
#endif

#if defined(__AVX512BF16__) && defined(__AVX512F__)
#define ZLLM_HAS_AVX512_BF16 1
#else
#define ZLLM_HAS_AVX512_BF16 0
#endif

#if defined(__AVX512F__)
#define ZLLM_HAS_AVX512F 1
#else
#define ZLLM_HAS_AVX512F 0
#endif

#if defined(__AVX2__)
#define ZLLM_HAS_AVX2 1
#else
#define ZLLM_HAS_AVX2 0
#endif

#define ZLLM_CACHELINE_ALIGN 64
#define ZLLM_PAGE_ALIGN      65536

static inline double zllm_now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

static inline void *zllm_aligned_alloc(size_t align, size_t size) {
    void *ptr = NULL;
    size_t padded = ((size + align - 1) / align) * align;
    if (padded == 0) padded = align;
#ifdef _WIN32
    ptr = _aligned_malloc(padded, align);
    if (ptr == NULL) {
        fprintf(stderr, "zllm: _aligned_malloc(%zu, %zu) failed\n", padded, align);
        exit(1);
    }
#else
    if (posix_memalign(&ptr, align, padded) != 0) {
        fprintf(stderr, "zllm: posix_memalign(%zu, %zu) failed\n", align, padded);
        exit(1);
    }
#endif
    return ptr;
}

static inline void zllm_aligned_free(void *ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline uint32_t zllm_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* IEEE-754 FP16 <-> FP32 conversion (hardware F16C when available, portable fallback otherwise) */
static inline float zllm_fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

static inline uint16_t zllm_fp32_to_fp16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
#endif
}

static inline float zllm_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

#endif /* ZLLM_COMMON_H */
