/*
 * zllm_cuda.h — Zero-SDK Dynamic CUDA Driver API + NVRTC GPU Backend for `zllm-run`
 *
 * Compiles with plain GCC / MinGW (no nvcc, no Visual Studio, no 4 GB CUDA Toolkit needed!).
 * Dynamically loads `nvcuda.dll` / `libcuda.so.1` + `nvrtc64_120_0.dll` / `libnvrtc.so`,
 * compiles native CUBIN kernels for the detected GPU (`sm_XX`), uploads the entire `.zllm`
 * model (3-Plane Bit-Plane FFN, Group-32 INT4 Attention, INT8/FP16 embeddings & lm_head)
 * into VRAM, and runs full Transformer decode on GPU with only 4 bytes (next_tok) read back
 * per generated token.
 */

#ifndef ZLLM_CUDA_H
#define ZLLM_CUDA_H

#include "common.h"

#ifndef _WIN32
#include <dlfcn.h>
#endif

/* Minimal CUDA Driver API & NVRTC types (zero external headers required) */
typedef int      CUresult;
typedef int      CUdevice;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef uint64_t CUdeviceptr;

typedef int      nvrtcResult;
typedef void    *nvrtcProgram;

#define CUDA_SUCCESS 0
#define NVRTC_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

/* Dynamic function pointer table */
typedef struct {
    void *h_cuda;
    void *h_nvrtc;

    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDeviceTotalMem_v2)(size_t *, CUdevice);
    CUresult (*cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy_v2)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuMemAlloc_v2)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree_v2)(CUdeviceptr);
    CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);

    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char * const *, const char * const *);
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char * const *);
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram *);
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char *);
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t *);
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char *);
} CudaApi;

static void *zllm_dlopen(const char *name) {
#ifdef _WIN32
    return (void *)LoadLibraryA(name);
#else
    return dlopen(name, RTLD_LAZY);
#endif
}

static void *zllm_dlsym(void *h, const char *sym) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)h, sym);
#else
    return dlsym(h, sym);
#endif
}

static int zllm_cuda_load_api(CudaApi *api) {
    memset(api, 0, sizeof(*api));
#ifdef _WIN32
    api->h_cuda = zllm_dlopen("nvcuda.dll");
    const char *nvrtc_names[] = {
        "nvrtc64_120_0.dll", "build\\nvrtc64_120_0.dll",
        "nvrtc64_120_0.alt.dll", "nvrtc64_112_0.dll", NULL
    };
#else
    api->h_cuda = zllm_dlopen("libcuda.so.1");
    if (!api->h_cuda) api->h_cuda = zllm_dlopen("libcuda.so");
    const char *nvrtc_names[] = { "libnvrtc.so.12", "libnvrtc.so", NULL };
#endif
    if (!api->h_cuda) {
        fprintf(stderr, "zllm-cuda: failed to load CUDA driver library (nvcuda.dll / libcuda.so.1)\n");
        return -1;
    }
    for (int i = 0; nvrtc_names[i]; i++) {
        api->h_nvrtc = zllm_dlopen(nvrtc_names[i]);
        if (api->h_nvrtc) break;
    }
    if (!api->h_nvrtc) {
        fprintf(stderr, "zllm-cuda: failed to load NVRTC library (nvrtc64_120_0.dll / libnvrtc.so)\n");
        return -2;
    }

#define LOAD_SYM(lib, field, name) do { \
    *(void **)(&api->field) = zllm_dlsym(lib, name); \
    if (!api->field) { fprintf(stderr, "zllm-cuda: missing symbol %s\n", name); return -3; } \
} while (0)

    LOAD_SYM(api->h_cuda, cuInit,               "cuInit");
    LOAD_SYM(api->h_cuda, cuDeviceGet,          "cuDeviceGet");
    LOAD_SYM(api->h_cuda, cuDeviceGetName,      "cuDeviceGetName");
    LOAD_SYM(api->h_cuda, cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD_SYM(api->h_cuda, cuDeviceTotalMem_v2,  "cuDeviceTotalMem_v2");
    LOAD_SYM(api->h_cuda, cuCtxCreate_v2,       "cuCtxCreate_v2");
    LOAD_SYM(api->h_cuda, cuCtxDestroy_v2,      "cuCtxDestroy_v2");
    LOAD_SYM(api->h_cuda, cuCtxSynchronize,     "cuCtxSynchronize");
    LOAD_SYM(api->h_cuda, cuMemAlloc_v2,        "cuMemAlloc_v2");
    LOAD_SYM(api->h_cuda, cuMemFree_v2,         "cuMemFree_v2");
    LOAD_SYM(api->h_cuda, cuMemsetD8_v2,        "cuMemsetD8_v2");
    LOAD_SYM(api->h_cuda, cuMemcpyHtoD_v2,      "cuMemcpyHtoD_v2");
    LOAD_SYM(api->h_cuda, cuMemcpyDtoH_v2,      "cuMemcpyDtoH_v2");
    LOAD_SYM(api->h_cuda, cuModuleLoadData,     "cuModuleLoadData");
    LOAD_SYM(api->h_cuda, cuModuleUnload,       "cuModuleUnload");
    LOAD_SYM(api->h_cuda, cuModuleGetFunction,  "cuModuleGetFunction");
    LOAD_SYM(api->h_cuda, cuLaunchKernel,       "cuLaunchKernel");

    LOAD_SYM(api->h_nvrtc, nvrtcCreateProgram,     "nvrtcCreateProgram");
    LOAD_SYM(api->h_nvrtc, nvrtcCompileProgram,    "nvrtcCompileProgram");
    LOAD_SYM(api->h_nvrtc, nvrtcDestroyProgram,    "nvrtcDestroyProgram");
    LOAD_SYM(api->h_nvrtc, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
    LOAD_SYM(api->h_nvrtc, nvrtcGetProgramLog,     "nvrtcGetProgramLog");
    *(void **)(&api->nvrtcGetCUBINSize) = zllm_dlsym(api->h_nvrtc, "nvrtcGetCUBINSize");
    *(void **)(&api->nvrtcGetCUBIN)     = zllm_dlsym(api->h_nvrtc, "nvrtcGetCUBIN");
    LOAD_SYM(api->h_nvrtc, nvrtcGetPTXSize,        "nvrtcGetPTXSize");
    LOAD_SYM(api->h_nvrtc, nvrtcGetPTX,            "nvrtcGetPTX");
#undef LOAD_SYM
    return 0;
}

/* -------------------------------------------------------------------------- */
/* Embedded CUDA C++ Kernels (compiled to native sm_XX CUBIN at startup)      */
/* -------------------------------------------------------------------------- */

static const char *ZLLM_CUDA_KERNELS_SRC =
"typedef unsigned char  u8;\n"
"typedef signed char    i8;\n"
"typedef unsigned short u16;\n"
"typedef unsigned int   u32;\n"
"typedef unsigned long long u64;\n"
"\n"
"__device__ __forceinline__ float fp16_to_fp32(u16 h) {\n"
"    float f;\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h));\n"
"    return f;\n"
"}\n"
"__device__ __forceinline__ u16 fp32_to_fp16(float f) {\n"
"    u16 h;\n"
"    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(f));\n"
"    return h;\n"
"}\n"
"__device__ __forceinline__ float warp_sum(float v) {\n"
"    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);\n"
"    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);\n"
"    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);\n"
"    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);\n"
"    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
"    return v;\n"
"}\n"
"\n"
"extern \"C\" {\n"
"\n"
"__global__ void k_embed_int8(float *x, const i8 *q, const u16 *sc, int tok, int D) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < D) x[i] = (float)q[(u64)tok * (u64)D + i] * fp16_to_fp32(sc[tok]);\n"
"}\n"
"\n"
"__global__ void k_embed_fp16(float *x, const u16 *emb, int tok, int D) {\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < D) x[i] = fp16_to_fp32(emb[(u64)tok * (u64)D + i]);\n"
"}\n"
"\n"
"__global__ void k_rmsnorm(float *out, const float *x, const float *w, int D, float eps) {\n"
"    __shared__ float s_sum[8];\n"
"    int tid = threadIdx.x;\n"
"    float ss = 0.0f;\n"
"    for (int i = tid; i < D; i += 256) { float v = x[i]; ss += v * v; }\n"
"    ss = warp_sum(ss);\n"
"    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;\n"
"    __syncthreads();\n"
"    if (tid == 0) {\n"
"        float tot = 0.0f;\n"
"        for (int i = 0; i < 8; i++) tot += s_sum[i];\n"
"        s_sum[0] = rsqrtf(tot / (float)D + eps);\n"
"    }\n"
"    __syncthreads();\n"
"    float inv = s_sum[0];\n"
"    for (int i = tid; i < D; i += 256) out[i] = x[i] * inv * w[i];\n"
"}\n"
"\n"
"/* Group-32 INT4 MatVec (4 warps/block = 4 rows/block, split nibble layout) */\n"
"__global__ void k_matvec_int4_g32(float *out, const float *x, const u8 *q4, const u16 *q4_sc,\n"
"                                  const u16 *bias, int M, int K, int add_to_out) {\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int r = blockIdx.x * 4 + warp;\n"
"    if (r >= M) return;\n"
"    int n_groups = K >> 5;\n"
"    const u8  *row_q4 = q4    + (u64)r * (u64)(K >> 1);\n"
"    const u16 *row_sc = q4_sc + (u64)r * (u64)n_groups;\n"
"    float acc = 0.0f;\n"
"    int half_l = lane & 15;\n"
"    int hi_bit = lane >> 4;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        u8 b = row_q4[g * 16 + half_l];\n"
"        int q = hi_bit ? ((b >> 4) - 8) : ((b & 0x0F) - 8);\n"
"        acc += ((float)q * fp16_to_fp32(row_sc[g])) * x[g * 32 + lane];\n"
"    }\n"
"    acc = warp_sum(acc);\n"
"    if (lane == 0) {\n"
"        if (bias) acc += fp16_to_fp32(bias[r]);\n"
"        if (add_to_out) out[r] += acc;\n"
"        else out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"/* Per-row INT8 MatVec (4 warps/block) */\n"
"__global__ void k_matvec_int8(float *out, const float *x, const i8 *q8, const u16 *sc,\n"
"                              const u16 *bias, int M, int K, int add_to_out) {\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int r = blockIdx.x * 4 + warp;\n"
"    if (r >= M) return;\n"
"    const i8 *row = q8 + (u64)r * (u64)K;\n"
"    float acc = 0.0f;\n"
"    for (int k = lane; k < K; k += 32) acc += (float)row[k] * x[k];\n"
"    acc = warp_sum(acc);\n"
"    if (lane == 0) {\n"
"        float v = acc * fp16_to_fp32(sc[r]);\n"
"        if (bias) v += fp16_to_fp32(bias[r]);\n"
"        if (add_to_out) out[r] += v;\n"
"        else out[r] = v;\n"
"    }\n"
"}\n"
"\n"
"/* RoPE + FP16 KV Cache Store */\n"
"__global__ void k_rope_kv_store(float *q, float *k, const float *v,\n"
"                                u16 *k_cache, u16 *v_cache,\n"
"                                int n_heads, int n_kv_heads, int head_dim,\n"
"                                int pos, int max_seq, float rope_theta) {\n"
"    int half = head_dim >> 1;\n"
"    int i = threadIdx.x;\n"
"    int h = blockIdx.x;\n"
"    if (i >= half) return;\n"
"    float freq  = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);\n"
"    float angle = (float)pos * freq;\n"
"    float cs = cosf(angle), sn = sinf(angle);\n"
"    if (h < n_heads) {\n"
"        float *qh = q + h * head_dim;\n"
"        float x1 = qh[i], x2 = qh[i + half];\n"
"        qh[i]        = x1 * cs - x2 * sn;\n"
"        qh[i + half] = x2 * cs + x1 * sn;\n"
"    }\n"
"    if (h < n_kv_heads) {\n"
"        float *kh = k + h * head_dim;\n"
"        float x1 = kh[i], x2 = kh[i + half];\n"
"        float r1 = x1 * cs - x2 * sn;\n"
"        float r2 = x2 * cs + x1 * sn;\n"
"        kh[i] = r1; kh[i + half] = r2;\n"
"        int kv_dim = n_kv_heads * head_dim;\n"
"        u16 *kd = k_cache + (u64)pos * (u64)kv_dim + h * head_dim;\n"
"        u16 *vd = v_cache + (u64)pos * (u64)kv_dim + h * head_dim;\n"
"        const float *vh = v + h * head_dim;\n"
"        kd[i]        = fp32_to_fp16(r1);\n"
"        kd[i + half] = fp32_to_fp16(r2);\n"
"        vd[i]        = fp32_to_fp16(vh[i]);\n"
"        vd[i + half] = fp32_to_fp16(vh[i + half]);\n"
"    }\n"
"}\n"
"\n"
"/* GQA Attention (1 block of 128 threads = head_dim per query head, FP16 KV cache) */\n"
"__global__ void k_gqa_attention(float *out, const float *q, const u16 *k_cache, const u16 *v_cache,\n"
"                                float *att_scores, int n_heads, int n_kv_heads, int head_dim,\n"
"                                int pos, int max_seq) {\n"
"    int h = blockIdx.x;\n"
"    int d = threadIdx.x;\n"
"    if (h >= n_heads || d >= head_dim) return;\n"
"    int kv_mul = n_heads / n_kv_heads;\n"
"    int kvh = h / kv_mul;\n"
"    int kv_dim = n_kv_heads * head_dim;\n"
"    float inv_sqrt = rsqrtf((float)head_dim);\n"
"    float qd = q[h * head_dim + d];\n"
"    float *att = att_scores + (u64)h * (u64)max_seq;\n"
"    __shared__ float s_dot[4];\n"
"    __shared__ float s_max;\n"
"    __shared__ float s_sum;\n"
"    int warp = d >> 5, lane = d & 31;\n"
"    float lmax = -1e30f;\n"
"    for (int t = 0; t <= pos; t++) {\n"
"        const u16 *kh = k_cache + (u64)t * (u64)kv_dim + kvh * head_dim;\n"
"        float prod = qd * fp16_to_fp32(kh[d]);\n"
"        prod = warp_sum(prod);\n"
"        if (lane == 0) s_dot[warp] = prod;\n"
"        __syncthreads();\n"
"        if (d == 0) {\n"
"            float tot = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * inv_sqrt;\n"
"            att[t] = tot;\n"
"            if (tot > lmax) lmax = tot;\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    if (d == 0) { s_max = lmax; float se = 0.0f; for (int t = 0; t <= pos; t++) { float e = expf(att[t] - s_max); att[t] = e; se += e; } s_sum = 1.0f / se; }\n"
"    __syncthreads();\n"
"    float inv_e = s_sum;\n"
"    float o = 0.0f;\n"
"    for (int t = 0; t <= pos; t++) {\n"
"        const u16 *vh = v_cache + (u64)t * (u64)kv_dim + kvh * head_dim;\n"
"        o += (att[t] * inv_e) * fp16_to_fp32(vh[d]);\n"
"    }\n"
"    out[h * head_dim + d] = o;\n"
"}\n"
"\n"
"/* Fused 3-Plane Bit-Plane SwiGLU Gate + Up (1 block = 64 threads = 16 rows x 4 threads/row) */\n"
"__global__ void k_fused_swiglu_bp3(float *hb, const float *x,\n"
"                                   const u8 *gp0, const u8 *gp12, const u16 *gsc,\n"
"                                   const u8 *up0, const u8 *up12, const u16 *usc,\n"
"                                   int F, int D) {\n"
"    int t = blockIdx.x;\n"
"    int r = threadIdx.x >> 2;   /* 0..15 row inside tile */\n"
"    int j = threadIdx.x & 3;    /* 0..3 -> 32 bits per thread across 128-elem group */\n"
"    int n_groups = D >> 7;\n"
"    float ag = 0.0f, au = 0.0f;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"        const u32 *g0 = (const u32 *)(gp0  + tg * 256 + r * 16);\n"
"        const u32 *g1 = (const u32 *)(gp12 + tg * 512 + r * 16);\n"
"        const u32 *g2 = (const u32 *)(gp12 + tg * 512 + 256 + r * 16);\n"
"        const u32 *u0 = (const u32 *)(up0  + tg * 256 + r * 16);\n"
"        const u32 *u1 = (const u32 *)(up12 + tg * 512 + r * 16);\n"
"        const u32 *u2 = (const u32 *)(up12 + tg * 512 + 256 + r * 16);\n"
"        u32 gw0 = g0[j], gw1 = g1[j], gw2 = g2[j];\n"
"        u32 uw0 = u0[j], uw1 = u1[j], uw2 = u2[j];\n"
"        const float *xg = x + g * 128 + j * 32;\n"
"        float sg = 0.0f, su = 0.0f;\n"
"        #pragma unroll\n"
"        for (int b = 0; b < 32; b++) {\n"
"            float xv = xg[b];\n"
"            int gq = (((gw0 >> b) & 1u) << 2) | (((gw1 >> b) & 1u) << 1) | ((gw2 >> b) & 1u);\n"
"            int uq = (((uw0 >> b) & 1u) << 2) | (((uw1 >> b) & 1u) << 1) | ((uw2 >> b) & 1u);\n"
"            sg += (float)(2 * gq - 7) * xv;\n"
"            su += (float)(2 * uq - 7) * xv;\n"
"        }\n"
"        ag += sg * fp16_to_fp32(gsc[tg * 16 + r]);\n"
"        au += su * fp16_to_fp32(usc[tg * 16 + r]);\n"
"    }\n"
"    /* Reduce 4 sub-threads per row */\n"
"    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);\n"
"    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 2);\n"
"    au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);\n"
"    au += __shfl_xor_sync(0xFFFFFFFFu, au, 2);\n"
"    if (j == 0) {\n"
"        hb[t * 16 + r] = (ag / (1.0f + expf(-ag))) * au;\n"
"    }\n"
"}\n"
"\n"
"/* 3-Plane Bit-Plane Down Projection + Residual Add */\n"
"__global__ void k_matvec_bp3_add(float *x_out, const float *hb,\n"
"                                 const u8 *dp0, const u8 *dp12, const u16 *dsc,\n"
"                                 int D, int F) {\n"
"    int t = blockIdx.x;\n"
"    int r = threadIdx.x >> 2;\n"
"    int j = threadIdx.x & 3;\n"
"    int n_groups = F >> 7;\n"
"    float acc = 0.0f;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"        const u32 *w0 = (const u32 *)(dp0  + tg * 256 + r * 16);\n"
"        const u32 *w1 = (const u32 *)(dp12 + tg * 512 + r * 16);\n"
"        const u32 *w2 = (const u32 *)(dp12 + tg * 512 + 256 + r * 16);\n"
"        u32 b0 = w0[j], b1 = w1[j], b2 = w2[j];\n"
"        const float *hg = hb + g * 128 + j * 32;\n"
"        float s = 0.0f;\n"
"        #pragma unroll\n"
"        for (int b = 0; b < 32; b++) {\n"
"            int q = (((b0 >> b) & 1u) << 2) | (((b1 >> b) & 1u) << 1) | ((b2 >> b) & 1u);\n"
"            s += (float)(2 * q - 7) * hg[b];\n"
"        }\n"
"        acc += s * fp16_to_fp32(dsc[tg * 16 + r]);\n"
"    }\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);\n"
"    if (j == 0) x_out[t * 16 + r] += acc;\n"
"}\n"
"\n"
"/* Exact GPU lm_head Argmax Stage 1 (each block reduces a slice of V -> 1 best pair) */\n"
"__global__ void k_lm_head_argmax_s1(float *blk_val, int *blk_id, const float *x,\n"
"                                    const i8 *q8, const u16 *sc, int V, int D,\n"
"                                    const int *recent, int n_recent, float rep_penalty) {\n"
"    __shared__ float sv[4];\n"
"    __shared__ int   si[4];\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int stride = gridDim.x * 4;\n"
"    int r_start = blockIdx.x * 4 + warp;\n"
"    float best_v = -1e30f;\n"
"    int   best_i = 0;\n"
"    for (int r = r_start; r < V; r += stride) {\n"
"        const i8 *row = q8 + (u64)r * (u64)D;\n"
"        float acc = 0.0f;\n"
"        for (int k = lane; k < D; k += 32) acc += (float)row[k] * x[k];\n"
"        acc = warp_sum(acc);\n"
"        if (lane == 0) {\n"
"            float val = acc * fp16_to_fp32(sc[r]);\n"
"            if (rep_penalty > 1.0f && n_recent > 0) {\n"
"                for (int i = 0; i < n_recent; i++) {\n"
"                    if (recent[i] == r) { val = (val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty); break; }\n"
"                }\n"
"            }\n"
"            if (val > best_v) { best_v = val; best_i = r; }\n"
"        }\n"
"    }\n"
"    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }\n"
"    __syncthreads();\n"
"    if (threadIdx.x == 0) {\n"
"        float bv = sv[0]; int bi = si[0];\n"
"        for (int i = 1; i < 4; i++) if (sv[i] > bv) { bv = sv[i]; bi = si[i]; }\n"
"        blk_val[blockIdx.x] = bv;\n"
"        blk_id[blockIdx.x]  = bi;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_lm_head_argmax_s2(int *out_tok, const float *blk_val, const int *blk_id, int n_blocks) {\n"
"    float bv = -1e30f; int bi = 0;\n"
"    for (int i = 0; i < n_blocks; i++) {\n"
"        if (blk_val[i] > bv) { bv = blk_val[i]; bi = blk_id[i]; }\n"
"    }\n"
"    out_tok[0] = bi;\n"
"}\n"
"\n"
"} /* extern C */\n";

/* -------------------------------------------------------------------------- */
/* GPU Model & State Structs                                                  */
/* -------------------------------------------------------------------------- */

typedef struct {
    CUdeviceptr q4, q4_sc, q8, sc, bias;
    int is_q4;
} CudaLinear;

typedef struct {
    CUdeviceptr p0, p12, sc;
} CudaBP3;

typedef struct {
    CUdeviceptr in_norm, post_norm;
    CudaLinear  wq, wk, wv, wo;
    CudaBP3     w_gate, w_up, w_down;
} CudaLayer;

typedef struct {
    CudaApi     api;
    CUdevice    dev;
    CUcontext   ctx;
    CUmodule    mod;
    char        dev_name[128];
    int         cc_major, cc_minor;
    size_t      total_vram;
    size_t      used_vram;

    CUfunction  fn_embed_int8, fn_embed_fp16, fn_rmsnorm;
    CUfunction  fn_matvec_int4, fn_matvec_int8;
    CUfunction  fn_rope_kv_store, fn_gqa_attention;
    CUfunction  fn_fused_swiglu_bp3, fn_matvec_bp3_add;
    CUfunction  fn_lm_s1, fn_lm_s2;

    CUdeviceptr d_embed_q8, d_embed_sc, d_embed_fp16;
    CUdeviceptr d_final_norm;
    CUdeviceptr d_lm_q8, d_lm_sc;
    int         num_layers;
    CudaLayer  *layers;

    /* Activation & KV buffers */
    int         max_seq;
    CUdeviceptr d_x, d_xb, d_q, d_k, d_v, d_hb, d_att_scores;
    CUdeviceptr d_k_cache, d_v_cache;
    CUdeviceptr d_blk_val, d_blk_id, d_out_tok, d_recent;
} CudaRuntime;

static CUdeviceptr zllm_cu_upload(CudaRuntime *cr, const void *host_ptr, size_t nbytes) {
    if (!host_ptr || nbytes == 0) return 0;
    CUdeviceptr dp = 0;
    if (cr->api.cuMemAlloc_v2(&dp, nbytes) != CUDA_SUCCESS) {
        fprintf(stderr, "zllm-cuda: cuMemAlloc(%zu bytes) failed\n", nbytes);
        exit(1);
    }
    if (cr->api.cuMemcpyHtoD_v2(dp, host_ptr, nbytes) != CUDA_SUCCESS) {
        fprintf(stderr, "zllm-cuda: cuMemcpyHtoD(%zu bytes) failed\n", nbytes);
        exit(1);
    }
    cr->used_vram += nbytes;
    return dp;
}

static CUdeviceptr zllm_cu_alloc(CudaRuntime *cr, size_t nbytes) {
    CUdeviceptr dp = 0;
    if (cr->api.cuMemAlloc_v2(&dp, nbytes) != CUDA_SUCCESS) {
        fprintf(stderr, "zllm-cuda: cuMemAlloc(%zu bytes) failed\n", nbytes);
        exit(1);
    }
    cr->api.cuMemsetD8_v2(dp, 0, nbytes);
    cr->used_vram += nbytes;
    return dp;
}

static int zllm_cuda_init(CudaRuntime *cr) {
    memset(cr, 0, sizeof(*cr));
    if (zllm_cuda_load_api(&cr->api) != 0) return -1;
    if (cr->api.cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "zllm-cuda: cuInit failed\n"); return -2; }
    if (cr->api.cuDeviceGet(&cr->dev, 0) != CUDA_SUCCESS) { fprintf(stderr, "zllm-cuda: no CUDA device 0\n"); return -3; }
    cr->api.cuDeviceGetName(cr->dev_name, sizeof(cr->dev_name), cr->dev);
    cr->api.cuDeviceGetAttribute(&cr->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cr->dev);
    cr->api.cuDeviceGetAttribute(&cr->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cr->dev);
    cr->api.cuDeviceTotalMem_v2(&cr->total_vram, cr->dev);
    if (cr->api.cuCtxCreate_v2(&cr->ctx, 0, cr->dev) != CUDA_SUCCESS) { fprintf(stderr, "zllm-cuda: cuCtxCreate failed\n"); return -4; }

    /* Compile embedded CUDA C++ kernels to native CUBIN via NVRTC */
    nvrtcProgram prog = NULL;
    if (cr->api.nvrtcCreateProgram(&prog, ZLLM_CUDA_KERNELS_SRC, "zllm_kernels.cu", 0, NULL, NULL) != NVRTC_SUCCESS) {
        fprintf(stderr, "zllm-cuda: nvrtcCreateProgram failed\n");
        return -5;
    }
    char arch_opt[64];
    int use_cubin = (cr->api.nvrtcGetCUBINSize && cr->api.nvrtcGetCUBIN);
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=%s_%d%d", use_cubin ? "sm" : "compute", cr->cc_major, cr->cc_minor);
    const char *opts[] = { arch_opt, "--use_fast_math" };
    nvrtcResult cres = cr->api.nvrtcCompileProgram(prog, 2, opts);
    if (cres != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        cr->api.nvrtcGetProgramLogSize(prog, &log_sz);
        char *log = (char *)malloc(log_sz + 1);
        cr->api.nvrtcGetProgramLog(prog, log);
        log[log_sz] = '\0';
        fprintf(stderr, "zllm-cuda: NVRTC compile error (%d):\n%s\n", cres, log);
        free(log);
        cr->api.nvrtcDestroyProgram(&prog);
        return -6;
    }

    CUresult mres = -1;
    if (use_cubin) {
        size_t sz = 0;
        cr->api.nvrtcGetCUBINSize(prog, &sz);
        char *cubin = (char *)malloc(sz);
        cr->api.nvrtcGetCUBIN(prog, cubin);
        mres = cr->api.cuModuleLoadData(&cr->mod, cubin);
        free(cubin);
    } else {
        size_t sz = 0;
        cr->api.nvrtcGetPTXSize(prog, &sz);
        char *ptx = (char *)malloc(sz);
        cr->api.nvrtcGetPTX(prog, ptx);
        mres = cr->api.cuModuleLoadData(&cr->mod, ptx);
        free(ptx);
    }
    cr->api.nvrtcDestroyProgram(&prog);
    if (mres != CUDA_SUCCESS) {
        fprintf(stderr, "zllm-cuda: cuModuleLoadData failed (%d)\n", mres);
        return -7;
    }

#define GET_FN(field, name) do { \
    if (cr->api.cuModuleGetFunction(&cr->field, cr->mod, name) != CUDA_SUCCESS) { \
        fprintf(stderr, "zllm-cuda: missing kernel %s\n", name); return -8; \
    } \
} while (0)
    GET_FN(fn_embed_int8,       "k_embed_int8");
    GET_FN(fn_embed_fp16,       "k_embed_fp16");
    GET_FN(fn_rmsnorm,          "k_rmsnorm");
    GET_FN(fn_matvec_int4,      "k_matvec_int4_g32");
    GET_FN(fn_matvec_int8,      "k_matvec_int8");
    GET_FN(fn_rope_kv_store,    "k_rope_kv_store");
    GET_FN(fn_gqa_attention,    "k_gqa_attention");
    GET_FN(fn_fused_swiglu_bp3, "k_fused_swiglu_bp3");
    GET_FN(fn_matvec_bp3_add,   "k_matvec_bp3_add");
    GET_FN(fn_lm_s1,            "k_lm_head_argmax_s1");
    GET_FN(fn_lm_s2,            "k_lm_head_argmax_s2");
#undef GET_FN
    return 0;
}

#endif /* ZLLM_CUDA_H */
