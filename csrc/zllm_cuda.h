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
typedef void    *CUgraph;
typedef void    *CUgraphExec;
typedef void    *CUevent;
typedef uint64_t CUdeviceptr;

typedef int      nvrtcResult;
typedef void    *nvrtcProgram;

#define CUDA_SUCCESS 0
#define NVRTC_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES 1
#define CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES  2
#define CU_FUNC_ATTRIBUTE_NUM_REGS          4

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
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync_v2)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamBeginCapture_v2)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, uint64_t);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuFuncGetAttribute)(int *, int, CUfunction);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy_v2)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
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
    const char *env_nvrtc = getenv("ZLLM_NVRTC_PATH");
    if (env_nvrtc && env_nvrtc[0] != '\0') {
        api->h_nvrtc = zllm_dlopen(env_nvrtc);
    }
    for (int i = 0; !api->h_nvrtc && nvrtc_names[i]; i++) {
        api->h_nvrtc = zllm_dlopen(nvrtc_names[i]);
    }
    if (!api->h_nvrtc) {
        fprintf(stderr,
                "zllm-cuda: failed to load NVRTC library (nvrtc64_120_0.dll / libnvrtc.so.12).\n"
                "  Hint: Install CUDA Runtime / `pip install nvidia-cuda-nvrtc-cu12`, or set ZLLM_NVRTC_PATH.\n");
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
    LOAD_SYM(api->h_cuda, cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2");
    LOAD_SYM(api->h_cuda, cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2");
    LOAD_SYM(api->h_cuda, cuStreamCreate,       "cuStreamCreate");
    LOAD_SYM(api->h_cuda, cuStreamSynchronize,  "cuStreamSynchronize");
    LOAD_SYM(api->h_cuda, cuStreamBeginCapture_v2, "cuStreamBeginCapture_v2");
    LOAD_SYM(api->h_cuda, cuStreamEndCapture,   "cuStreamEndCapture");
    LOAD_SYM(api->h_cuda, cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
    LOAD_SYM(api->h_cuda, cuGraphLaunch,        "cuGraphLaunch");
    LOAD_SYM(api->h_cuda, cuGraphExecDestroy,   "cuGraphExecDestroy");
    LOAD_SYM(api->h_cuda, cuGraphDestroy,       "cuGraphDestroy");
    LOAD_SYM(api->h_cuda, cuModuleLoadData,     "cuModuleLoadData");
    LOAD_SYM(api->h_cuda, cuModuleUnload,       "cuModuleUnload");
    LOAD_SYM(api->h_cuda, cuModuleGetFunction,  "cuModuleGetFunction");
    LOAD_SYM(api->h_cuda, cuFuncGetAttribute,   "cuFuncGetAttribute");
    LOAD_SYM(api->h_cuda, cuEventCreate,        "cuEventCreate");
    LOAD_SYM(api->h_cuda, cuEventDestroy_v2,    "cuEventDestroy_v2");
    LOAD_SYM(api->h_cuda, cuEventRecord,        "cuEventRecord");
    LOAD_SYM(api->h_cuda, cuEventSynchronize,   "cuEventSynchronize");
    LOAD_SYM(api->h_cuda, cuEventElapsedTime,   "cuEventElapsedTime");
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
"/* Unnormalized 7-stage Walsh-Hadamard (H_128, pure add/sub, 1/sqrt(128) folded offline) */\n"
"__device__ __forceinline__ void fwht_128_smem(float *sh, int tid) {\n"
"    float v0 = 0.0f;\n"
"    if (tid < 128) {\n"
"        float v = sh[tid];\n"
"        int lane = tid & 31;\n"
"        #pragma unroll\n"
"        for (int s = 1; s <= 16; s <<= 1) {\n"
"            float p = __shfl_xor_sync(0xFFFFFFFFu, v, s);\n"
"            v = (lane & s) ? (p - v) : (v + p);\n"
"        }\n"
"        sh[tid] = v;\n"
"        v0 = v;\n"
"    }\n"
"    __syncthreads();\n"
"    if (tid < 128) {\n"
"        float p32 = sh[tid ^ 32];\n"
"        v0 = (tid & 32) ? (p32 - v0) : (v0 + p32);\n"
"    }\n"
"    __syncthreads();\n"
"    if (tid < 128) sh[tid] = v0;\n"
"    __syncthreads();\n"
"    if (tid < 128) {\n"
"        float p64 = sh[tid ^ 64];\n"
"        v0 = (tid & 64) ? (p64 - v0) : (v0 + p64);\n"
"    }\n"
"    __syncthreads();\n"
"    if (tid < 128) sh[tid] = v0;\n"
"    __syncthreads();\n"
"}\n"
"\n"
"extern \"C\" {\n"
"\n"
"__global__ void k_embed_int8(float *x, const i8 *q, const u16 *sc, const int *meta, int D) {\n"
"    int tok = meta[0];\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < D) x[i] = (float)q[(u64)tok * (u64)D + i] * fp16_to_fp32(sc[tok]);\n"
"}\n"
"\n"
"__global__ void k_embed_fp16(float *x, const u16 *emb, const int *meta, int D) {\n"
"    int tok = meta[0];\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i < D) x[i] = fp16_to_fp32(emb[(u64)tok * (u64)D + i]);\n"
"}\n"
"\n"
"__global__ void k_rmsnorm(float *out, const float *x, const float *w, int D, float eps, int do_fwht) {\n"
"    __shared__ float s_sum[8];\n"
"    __shared__ float sh[256];\n"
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
"    if (!do_fwht) {\n"
"        for (int i = tid; i < D; i += 256) out[i] = x[i] * inv * w[i];\n"
"    } else {\n"
"        /* Process 2x128 blocks in parallel across all 256 threads (2x faster!) */\n"
"        int half_id = tid >> 7;\n"
"        int lt = tid & 127;\n"
"        int lane = tid & 31;\n"
"        float *my_sh = sh + (half_id << 7);\n"
"        for (int g = 0; g < D; g += 256) {\n"
"            int idx = g + tid;\n"
"            float v0 = (idx < D) ? (x[idx] * inv * w[idx]) : 0.0f;\n"
"            #pragma unroll\n"
"            for (int s = 1; s <= 16; s <<= 1) {\n"
"                float p = __shfl_xor_sync(0xFFFFFFFFu, v0, s);\n"
"                v0 = (lane & s) ? (p - v0) : (v0 + p);\n"
"            }\n"
"            my_sh[lt] = v0;\n"
"            __syncthreads();\n"
"            float p32 = my_sh[lt ^ 32];\n"
"            v0 = (lt & 32) ? (p32 - v0) : (v0 + p32);\n"
"            __syncthreads();\n"
"            my_sh[lt] = v0;\n"
"            __syncthreads();\n"
"            float p64 = my_sh[lt ^ 64];\n"
"            v0 = (lt & 64) ? (p64 - v0) : (v0 + p64);\n"
"            if (idx < D) out[idx] = v0;\n"
"            __syncthreads();\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Group-32 INT4 MatVec (4 warps/block, 32-bit coalesced u32 + float4 loads: 8 weights/iter!) */\n"
"__global__ void k_matvec_int4_g32(float *out, const float * __restrict__ x, const u8 * __restrict__ q4, const u16 * __restrict__ q4_sc,\n"
"                                  const u16 * __restrict__ bias, int M, int K, int add_to_out) {\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int r = blockIdx.x * 4 + warp;\n"
"    if (r >= M) return;\n"
"    int n_groups = K >> 5;\n"
"    const u32 *row_q4 = (const u32 *)(q4 + (u64)r * (u64)(K >> 1));\n"
"    const u16 *row_sc = q4_sc + (u64)r * (u64)n_groups;\n"
"    int grp0 = lane >> 2;\n"
"    int sub  = lane & 3;\n"
"    float acc = 0.0f;\n"
"    for (int g = grp0; g < n_groups; g += 8) {\n"
"        u32 w4 = row_q4[g * 4 + sub];\n"
"        float sc = fp16_to_fp32(row_sc[g]);\n"
"        const float4 xlo = ((const float4 *)(x + g * 32))[sub];\n"
"        const float4 xhi = ((const float4 *)(x + g * 32 + 16))[sub];\n"
"        float s = (float)((int)(w4 & 0xFu) - 8) * xlo.x\n"
"                + (float)((int)((w4 >> 8) & 0xFu) - 8) * xlo.y\n"
"                + (float)((int)((w4 >> 16) & 0xFu) - 8) * xlo.z\n"
"                + (float)((int)((w4 >> 24) & 0xFu) - 8) * xlo.w\n"
"                + (float)((int)((w4 >> 4) & 0xFu) - 8) * xhi.x\n"
"                + (float)((int)((w4 >> 12) & 0xFu) - 8) * xhi.y\n"
"                + (float)((int)((w4 >> 20) & 0xFu) - 8) * xhi.z\n"
"                + (float)((int)((w4 >> 28) & 0xFu) - 8) * xhi.w;\n"
"        acc = fmaf(s, sc, acc);\n"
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
"                                const int *meta, int max_seq, float rope_theta) {\n"
"    int pos = meta[1];\n"
"    int half = head_dim >> 1;\n"
"    int i = threadIdx.x;\n"
"    int h = blockIdx.x;\n"
"    if (i >= half) return;\n"
"    float freq  = 1.0f / __powf(rope_theta, (float)(2 * i) / (float)head_dim);\n"
"    float angle = (float)pos * freq;\n"
"    float cs, sn;\n"
"    __sincosf(angle, &sn, &cs);\n"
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
"/* Fused Q+K+V Group-32 INT4 MatVec (32-bit coalesced u32 + float4 loads, 8 weights/iter!) */\n"
"__global__ void k_qkv_int4_g32(float *oq, float *ok, float *ov, const float * __restrict__ x,\n"
"                               const u8 * __restrict__ qq4, const u16 * __restrict__ qsc, const u16 * __restrict__ qbias,\n"
"                               const u8 * __restrict__ kq4, const u16 * __restrict__ ksc, const u16 * __restrict__ kbias,\n"
"                               const u8 * __restrict__ vq4, const u16 * __restrict__ vsc, const u16 * __restrict__ vbias,\n"
"                               int q_dim, int kv_dim, int K) {\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int idx = blockIdx.x * 4 + warp;\n"
"    int tot = q_dim + 2 * kv_dim;\n"
"    if (idx >= tot) return;\n"
"    float *out; const u8 *q4; const u16 *q4_sc; const u16 *bias; int r;\n"
"    if (idx < q_dim) { r = idx; out = oq; q4 = qq4; q4_sc = qsc; bias = qbias; }\n"
"    else if (idx < q_dim + kv_dim) { r = idx - q_dim; out = ok; q4 = kq4; q4_sc = ksc; bias = kbias; }\n"
"    else { r = idx - q_dim - kv_dim; out = ov; q4 = vq4; q4_sc = vsc; bias = vbias; }\n"
"    int n_groups = K >> 5;\n"
"    const u32 *row_q4 = (const u32 *)(q4 + (u64)r * (u64)(K >> 1));\n"
"    const u16 *row_sc = q4_sc + (u64)r * (u64)n_groups;\n"
"    int grp0 = lane >> 2;\n"
"    int sub  = lane & 3;\n"
"    float acc = 0.0f;\n"
"    for (int g = grp0; g < n_groups; g += 8) {\n"
"        u32 w4 = row_q4[g * 4 + sub];\n"
"        float sc = fp16_to_fp32(row_sc[g]);\n"
"        const float4 xlo = ((const float4 *)(x + g * 32))[sub];\n"
"        const float4 xhi = ((const float4 *)(x + g * 32 + 16))[sub];\n"
"        float s = (float)((int)(w4 & 0xFu) - 8) * xlo.x\n"
"                + (float)((int)((w4 >> 8) & 0xFu) - 8) * xlo.y\n"
"                + (float)((int)((w4 >> 16) & 0xFu) - 8) * xlo.z\n"
"                + (float)((int)((w4 >> 24) & 0xFu) - 8) * xlo.w\n"
"                + (float)((int)((w4 >> 4) & 0xFu) - 8) * xhi.x\n"
"                + (float)((int)((w4 >> 12) & 0xFu) - 8) * xhi.y\n"
"                + (float)((int)((w4 >> 20) & 0xFu) - 8) * xhi.z\n"
"                + (float)((int)((w4 >> 28) & 0xFu) - 8) * xhi.w;\n"
"        acc = fmaf(s, sc, acc);\n"
"    }\n"
"    acc = warp_sum(acc);\n"
"    if (lane == 0) {\n"
"        if (bias) acc += fp16_to_fp32(bias[r]);\n"
"        out[r] = acc;\n"
"    }\n"
"}\n"
"\n"
"/* 4-Warp FlashDecoding Online-Softmax GQA Attention (48 warps across 12 heads = 4x parallelism!) */\n"
"__global__ void k_gqa_attention(float *out, const float * __restrict__ q,\n"
"                                const u16 * __restrict__ k_cache, const u16 * __restrict__ v_cache,\n"
"                                float *att_scores, int n_heads, int n_kv_heads, int head_dim,\n"
"                                const int *meta, int max_seq) {\n"
"    __shared__ float s_m[4];\n"
"    __shared__ float s_l[4];\n"
"    __shared__ float s_o[4][128];\n"
"    int pos = meta[1];\n"
"    int h = blockIdx.x;\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (h >= n_heads) return;\n"
"    int kv_mul = n_heads / n_kv_heads;\n"
"    int kvh = h / kv_mul;\n"
"    int kv_dim = n_kv_heads * head_dim;\n"
"    float inv_sqrt = rsqrtf((float)head_dim);\n"
"    const float *qh = q + h * head_dim;\n"
"    float q0 = qh[lane], q1 = qh[lane + 32];\n"
"    float q2 = (head_dim == 128) ? qh[lane + 64] : 0.0f;\n"
"    float q3 = (head_dim == 128) ? qh[lane + 96] : 0.0f;\n"
"    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
"    float m = -1e30f, l = 0.0f;\n"
"    for (int t = warp; t <= pos; t += 4) {\n"
"        u64 off = (u64)t * (u64)kv_dim + (u64)(kvh * head_dim);\n"
"        const u16 *kh = k_cache + off;\n"
"        float dot = q0 * fp16_to_fp32(kh[lane]) + q1 * fp16_to_fp32(kh[lane + 32]);\n"
"        if (head_dim == 128) dot += q2 * fp16_to_fp32(kh[lane + 64]) + q3 * fp16_to_fp32(kh[lane + 96]);\n"
"        float score = warp_sum(dot) * inv_sqrt;\n"
"        float m_new = fmaxf(m, score);\n"
"        float sc = __expf(m - m_new);\n"
"        float p  = __expf(score - m_new);\n"
"        l = l * sc + p;\n"
"        m = m_new;\n"
"        const u16 *vh = v_cache + off;\n"
"        o0 = fmaf(p, fp16_to_fp32(vh[lane]),      o0 * sc);\n"
"        o1 = fmaf(p, fp16_to_fp32(vh[lane + 32]), o1 * sc);\n"
"        if (head_dim == 128) {\n"
"            o2 = fmaf(p, fp16_to_fp32(vh[lane + 64]), o2 * sc);\n"
"            o3 = fmaf(p, fp16_to_fp32(vh[lane + 96]), o3 * sc);\n"
"        }\n"
"    }\n"
"    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }\n"
"    s_o[warp][lane]      = o0;\n"
"    s_o[warp][lane + 32] = o1;\n"
"    if (head_dim == 128) { s_o[warp][lane + 64] = o2; s_o[warp][lane + 96] = o3; }\n"
"    __syncthreads();\n"
"    if (warp == 0) {\n"
"        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));\n"
"        float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;\n"
"        float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;\n"
"        float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;\n"
"        float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;\n"
"        float inv_l = 1.0f / (w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3]);\n"
"        float *oh = out + h * head_dim;\n"
"        oh[lane]      = (w0 * s_o[0][lane]      + w1 * s_o[1][lane]      + w2 * s_o[2][lane]      + w3 * s_o[3][lane])      * inv_l;\n"
"        oh[lane + 32] = (w0 * s_o[0][lane + 32] + w1 * s_o[1][lane + 32] + w2 * s_o[2][lane + 32] + w3 * s_o[3][lane + 32]) * inv_l;\n"
"        if (head_dim == 128) {\n"
"            oh[lane + 64] = (w0 * s_o[0][lane + 64] + w1 * s_o[1][lane + 64] + w2 * s_o[2][lane + 64] + w3 * s_o[3][lane + 64]) * inv_l;\n"
"            oh[lane + 96] = (w0 * s_o[0][lane + 96] + w1 * s_o[1][lane + 96] + w2 * s_o[2][lane + 96] + w3 * s_o[3][lane + 96]) * inv_l;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Fused 3-Plane Bit-Plane SwiGLU Gate + Up (64 threads = 16 rows x 4 threads/row, 32-bit coalesced u32 loads + float4 sx!) */\n"
"__global__ void k_fused_swiglu_bp3(float *hb, const float * __restrict__ x,\n"
"                                   const u8 * __restrict__ gp0, const u8 * __restrict__ gp12, const u16 * __restrict__ gsc,\n"
"                                   const u8 * __restrict__ up0, const u8 * __restrict__ up12, const u16 * __restrict__ usc,\n"
"                                   int F, int D) {\n"
"    __shared__ float sx[128];\n"
"    int t = blockIdx.x;\n"
"    int tid = threadIdx.x;\n"
"    int r = tid >> 2;\n"
"    int j = tid & 3;\n"
"    int n_groups = D >> 7;\n"
"    float ag = 0.0f, au = 0.0f;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        sx[tid]      = x[g * 128 + tid];\n"
"        sx[tid + 64] = x[g * 128 + tid + 64];\n"
"        __syncthreads();\n"
"        u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"        u32 gw0 = ((const u32 *)(gp0  + tg * 256 + r * 16))[j];\n"
"        u32 gw1 = ((const u32 *)(gp12 + tg * 512 + r * 16))[j];\n"
"        u32 gw2 = ((const u32 *)(gp12 + tg * 512 + 256 + r * 16))[j];\n"
"        u32 uw0 = ((const u32 *)(up0  + tg * 256 + r * 16))[j];\n"
"        u32 uw1 = ((const u32 *)(up12 + tg * 512 + r * 16))[j];\n"
"        u32 uw2 = ((const u32 *)(up12 + tg * 512 + 256 + r * 16))[j];\n"
"        const float *xg = sx + j * 32;\n"
"        float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sxsum = 0.0f;\n"
"        float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f;\n"
"        #pragma unroll\n"
"        for (int b = 0; b < 32; b++) {\n"
"            float xv = xg[b];\n"
"            sxsum += xv;\n"
"            if ((gw0 >> b) & 1u) sg0 += xv;\n"
"            if ((gw1 >> b) & 1u) sg1 += xv;\n"
"            if ((gw2 >> b) & 1u) sg2 += xv;\n"
"            if ((uw0 >> b) & 1u) su0 += xv;\n"
"            if ((uw1 >> b) & 1u) su1 += xv;\n"
"            if ((uw2 >> b) & 1u) su2 += xv;\n"
"        }\n"
"        float sg = 8.0f * sg0 + 4.0f * sg1 + 2.0f * sg2 - 7.0f * sxsum;\n"
"        float su = 8.0f * su0 + 4.0f * su1 + 2.0f * su2 - 7.0f * sxsum;\n"
"        ag = fmaf(sg, fp16_to_fp32(gsc[tg * 16 + r]), ag);\n"
"        au = fmaf(su, fp16_to_fp32(usc[tg * 16 + r]), au);\n"
"        __syncthreads();\n"
"    }\n"
"    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);\n"
"    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 2);\n"
"    au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);\n"
"    au += __shfl_xor_sync(0xFFFFFFFFu, au, 2);\n"
"    if (j == 0) hb[t * 16 + r] = (ag / (1.0f + __expf(-ag))) * au;\n"
"}\n"
"\n"
"/* Dedicated Block-128 Unnormalized FWHT kernel (70 blocks x 128 threads, zero redundant work, captured in CUDA Graph) */\n"
"__global__ void k_fwht_128(float *x, int N) {\n"
"    __shared__ float sh[128];\n"
"    int base = blockIdx.x * 128;\n"
"    int tid = threadIdx.x;\n"
"    if (base + tid < N) sh[tid] = x[base + tid];\n"
"    __syncthreads();\n"
"    fwht_128_smem(sh, tid);\n"
"    if (base + tid < N) x[base + tid] = sh[tid];\n"
"}\n"
"\n"
"/* 2x Split-K 3-Plane Bit-Plane Down Projection + Residual Add (grid=(D/16, 2), 64 threads/block, 192 blocks = 2x SM occupancy!) */\n"
"__global__ void k_matvec_bp3_add(float *x_out, const float * __restrict__ hb,\n"
"                                 const u8 * __restrict__ dp0, const u8 * __restrict__ dp12, const u16 * __restrict__ dsc,\n"
"                                 int D, int F) {\n"
"    __shared__ float sh[128];\n"
"    int t = blockIdx.x;\n"
"    int split = blockIdx.y;\n"
"    int tid = threadIdx.x;\n"
"    int r = tid >> 2;\n"
"    int j = tid & 3;\n"
"    int n_groups = F >> 7;\n"
"    int g_mid = n_groups >> 1;\n"
"    int g_start = split ? g_mid : 0;\n"
"    int g_end   = split ? n_groups : g_mid;\n"
"    float acc = 0.0f;\n"
"    for (int g = g_start; g < g_end; g++) {\n"
"        sh[tid]      = hb[g * 128 + tid];\n"
"        sh[tid + 64] = hb[g * 128 + tid + 64];\n"
"        __syncthreads();\n"
"        u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"        u32 b0 = ((const u32 *)(dp0  + tg * 256 + r * 16))[j];\n"
"        u32 b1 = ((const u32 *)(dp12 + tg * 512 + r * 16))[j];\n"
"        u32 b2 = ((const u32 *)(dp12 + tg * 512 + 256 + r * 16))[j];\n"
"        const float *hg = sh + j * 32;\n"
"        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, hsum = 0.0f;\n"
"        #pragma unroll\n"
"        for (int b = 0; b < 32; b++) {\n"
"            float hv = hg[b];\n"
"            hsum += hv;\n"
"            if ((b0 >> b) & 1u) s0 += hv;\n"
"            if ((b1 >> b) & 1u) s1 += hv;\n"
"            if ((b2 >> b) & 1u) s2 += hv;\n"
"        }\n"
"        float s = 8.0f * s0 + 4.0f * s1 + 2.0f * s2 - 7.0f * hsum;\n"
"        acc = fmaf(s, fp16_to_fp32(dsc[tg * 16 + r]), acc);\n"
"        __syncthreads();\n"
"    }\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);\n"
"    if (j == 0) atomicAdd(&x_out[t * 16 + r], acc);\n"
"}\n"
"\n"
"/* Vectorized 16-byte INT8 lm_head Argmax Stage 1 (4 warps/block, int4 coalesced loads) */\n"
"__global__ void k_lm_head_argmax_s1(float *blk_val, int *blk_id, const float * __restrict__ x,\n"
"                                    const i8 * __restrict__ q8, const u16 * __restrict__ sc, int V, int D,\n"
"                                    const int *recent, int n_recent, float rep_penalty) {\n"
"    __shared__ float sv[4];\n"
"    __shared__ int   si[4];\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int stride = gridDim.x * 4;\n"
"    int r_start = blockIdx.x * 4 + warp;\n"
"    float best_v = -1e30f;\n"
"    int   best_i = 0;\n"
"    int D16 = D >> 4;\n"
"    for (int r = r_start; r < V; r += stride) {\n"
"        const int4 *row16 = (const int4 *)(q8 + (u64)r * (u64)D);\n"
"        float acc = 0.0f;\n"
"        for (int c = lane; c < D16; c += 32) {\n"
"            int4 v16 = row16[c];\n"
"            int k0 = c << 4;\n"
"            const i8 *b = (const i8 *)&v16;\n"
"            #pragma unroll\n"
"            for (int m = 0; m < 16; m++) acc = fmaf((float)b[m], x[k0 + m], acc);\n"
"        }\n"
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
"/* GPU Stage-1 Plane-0 lm_head Screening (256 threads = 16 rows x 16 threads/row, 32 MiB instead of 233 MiB!) */\n"
"__global__ void k_lm_screen_p0(float *tile_scores, float *blk_max, const float * __restrict__ x,\n"
"                               const u8 * __restrict__ p0, const u16 * __restrict__ p0_sc, int n_tiles, int D) {\n"
"    __shared__ float sx[128];\n"
"    __shared__ float st[16];\n"
"    int t = blockIdx.x;\n"
"    if (t >= n_tiles) return;\n"
"    int tid = threadIdx.x;\n"
"    int r = tid >> 4;\n"
"    int j = tid & 15;\n"
"    int n_groups = D >> 7;\n"
"    float acc = 0.0f;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        if (tid < 128) sx[tid] = x[g * 128 + tid];\n"
"        __syncthreads();\n"
"        u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"        u32 w0 = p0[tg * 256 + r * 16 + j];\n"
"        const float *xg = sx + j * 8;\n"
"        float s = 0.0f;\n"
"        #pragma unroll\n"
"        for (int b = 0; b < 8; b++) s += (((w0 >> b) & 1u) ? xg[b] : -xg[b]);\n"
"        acc = fmaf(s, fp16_to_fp32(p0_sc[tg * 16 + r]), acc);\n"
"        __syncthreads();\n"
"    }\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);\n"
"    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);\n"
"    if (j == 0) st[r] = acc;\n"
"    __syncthreads();\n"
"    if (tid == 0) {\n"
"        float mx = st[0];\n"
"        for (int i = 1; i < 16; i++) if (st[i] > mx) mx = st[i];\n"
"        tile_scores[t] = mx;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_lm_screen_thresh(float *out_thresh, const float *tile_scores, int n_tiles) {\n"
"    float mx = -1e30f;\n"
"    for (int i = threadIdx.x; i < n_tiles; i += blockDim.x) if (tile_scores[i] > mx) mx = tile_scores[i];\n"
"    __shared__ float sm[8];\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));\n"
"    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;\n"
"    __syncthreads();\n"
"    if (threadIdx.x == 0) {\n"
"        float gmx = sm[0];\n"
"        for (int i = 1; i < 8; i++) if (sm[i] > gmx) gmx = sm[i];\n"
"        out_thresh[0] = gmx * 0.50f;\n"
"    }\n"
"}\n"
"\n"
"/* GPU Stage-2 Screened INT8 Refinement (only pinned 0..pin_end-1 + hot tiles + stop tokens!) */\n"
"__global__ void k_lm_screen_refine(float *blk_val, int *blk_id, const float * __restrict__ x,\n"
"                                   const i8 * __restrict__ q8, const u16 * __restrict__ sc,\n"
"                                   const float * __restrict__ tile_scores, const float * __restrict__ thresh_ptr,\n"
"                                   int V, int D, int pin_end, const int *recent, const int *meta, float rep_penalty) {\n"
"    int n_recent = meta[2];\n"
"    __shared__ float sv[4];\n"
"    __shared__ int   si[4];\n"
"    float thresh = thresh_ptr[0];\n"
"    int warp = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    int stride = gridDim.x * 4;\n"
"    int r_start = blockIdx.x * 4 + warp;\n"
"    float best_v = -1e30f;\n"
"    int   best_i = 0;\n"
"    int D16 = D >> 4;\n"
"    for (int r = r_start; r < V; r += stride) {\n"
"        if (r >= pin_end && r < V - 320 && tile_scores[r >> 4] < thresh) continue;\n"
"        const int4 *row16 = (const int4 *)(q8 + (u64)r * (u64)D);\n"
"        float acc = 0.0f;\n"
"        for (int c = lane; c < D16; c += 32) {\n"
"            int4 v16 = row16[c];\n"
"            int k0 = c << 4;\n"
"            const i8 *b = (const i8 *)&v16;\n"
"            #pragma unroll\n"
"            for (int m = 0; m < 16; m++) acc = fmaf((float)b[m], x[k0 + m], acc);\n"
"        }\n"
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
"/* -------------------------------------------------------------------------- */\n"
"/* Tensor Core mma.sync.aligned.m16n8k16 Mini-GEMM Kernels (B <= 8, sm_80+)   */\n"
"/* -------------------------------------------------------------------------- */\n"
"#if ZLLM_SM_ARCH >= 800\n"
"__device__ __forceinline__ u32 pack_f16x2(float lo, float hi) {\n"
"    u32 r;\n"
"    asm(\"cvt.rn.f16x2.f32 %0, %2, %1;\" : \"=r\"(r) : \"f\"(lo), \"f\"(hi));\n"
"    return r;\n"
"}\n"
"__device__ __forceinline__ void mma_m16n8k16(\n"
"    float &d0, float &d1, float &d2, float &d3,\n"
"    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,\n"
"    float c0, float c1, float c2, float c3) {\n"
"    asm volatile(\n"
"        \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
"        \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\\n\"\n"
"        : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n"
"        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n"
"          \"f\"(c0), \"f\"(c1), \"f\"(c2), \"f\"(c3));\n"
"}\n"
"__device__ __forceinline__ u32 bp3_pair_f16x2(u32 p0, u32 p1, u32 p2, int sh) {\n"
"    int v0 = (int)((((p0 >> sh) & 1u) << 3) | (((p1 >> sh) & 1u) << 2) | (((p2 >> sh) & 1u) << 1)) - 7;\n"
"    int v1 = (int)((((p0 >> (sh + 1)) & 1u) << 3) | (((p1 >> (sh + 1)) & 1u) << 2) | (((p2 >> (sh + 1)) & 1u) << 1)) - 7;\n"
"    return pack_f16x2((float)v0, (float)v1);\n"
"}\n"
"__device__ __forceinline__ u32 i4_pair_f16x2(u32 n0, u32 n1) {\n"
"    return pack_f16x2((float)((int)n0 - 8), (float)((int)n1 - 8));\n"
"}\n"
"__device__ __forceinline__ u32 p0_pair_f16x2(u32 p0, int sh) {\n"
"    u32 lo = ((p0 >> sh) & 1u) ? 0x3C00u : 0xBC00u;\n"
"    u32 hi = ((p0 >> (sh + 1)) & 1u) ? 0x3C00u : 0xBC00u;\n"
"    return lo | (hi << 16);\n"
"}\n"
"\n"
"__global__ void k_batch_embed_int8(float *bx, const i8 *q, const u16 *sc, const int *btok, int B, int D) {\n"
"    int b = blockIdx.y;\n"
"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (b >= B || i >= D) return;\n"
"    int tok = btok[b];\n"
"    bx[(u64)b * (u64)D + i] = (float)q[(u64)tok * (u64)D + i] * fp16_to_fp32(sc[tok]);\n"
"}\n"
"\n"
"__global__ void k_batch_rmsnorm(float *out, const float *x, const float *w, int D, float eps, int do_fwht, int B) {\n"
"    int b = blockIdx.x;\n"
"    if (b >= B) return;\n"
"    const float *xb = x + (u64)b * (u64)D;\n"
"    float *ob = out + (u64)b * (u64)D;\n"
"    __shared__ float s_sum[8];\n"
"    __shared__ float sh[256];\n"
"    int tid = threadIdx.x;\n"
"    float ss = 0.0f;\n"
"    for (int i = tid; i < D; i += 256) { float v = xb[i]; ss += v * v; }\n"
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
"    if (!do_fwht) {\n"
"        for (int i = tid; i < D; i += 256) ob[i] = xb[i] * inv * w[i];\n"
"    } else {\n"
"        int half_id = tid >> 7, lt = tid & 127, lane = tid & 31;\n"
"        float *my_sh = sh + (half_id << 7);\n"
"        for (int g = 0; g < D; g += 256) {\n"
"            int idx = g + tid;\n"
"            float v0 = (idx < D) ? (xb[idx] * inv * w[idx]) : 0.0f;\n"
"            #pragma unroll\n"
"            for (int s = 1; s <= 16; s <<= 1) {\n"
"                float p = __shfl_xor_sync(0xFFFFFFFFu, v0, s);\n"
"                v0 = (lane & s) ? (p - v0) : (v0 + p);\n"
"            }\n"
"            my_sh[lt] = v0; __syncthreads();\n"
"            float p32 = my_sh[lt ^ 32]; v0 = (lt & 32) ? (p32 - v0) : (v0 + p32); __syncthreads();\n"
"            my_sh[lt] = v0; __syncthreads();\n"
"            float p64 = my_sh[lt ^ 64]; v0 = (lt & 64) ? (p64 - v0) : (v0 + p64);\n"
"            if (idx < D) ob[idx] = v0;\n"
"            __syncthreads();\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Tensor Core m16n8k16 QKV INT4_g32: 4 warps/block (64 rows), loads 128-col (4 groups) of bx into smem */\n"
"__global__ void k_batch_qkv_int4_g32(float *oq, float *ok, float *ov, const float * __restrict__ bx,\n"
"                                     const u8 * __restrict__ qq4, const u16 * __restrict__ qsc, const u16 * __restrict__ qbias,\n"
"                                     const u8 * __restrict__ kq4, const u16 * __restrict__ ksc, const u16 * __restrict__ kbias,\n"
"                                     const u8 * __restrict__ vq4, const u16 * __restrict__ vsc, const u16 * __restrict__ vbias,\n"
"                                     int q_dim, int kv_dim, int K, int B) {\n"
"    __shared__ u32 s_x[8][64];\n"
"    int tid = threadIdx.x;\n"
"    int warp = tid >> 5, lane = tid & 31;\n"
"    int gID = lane >> 2, tID = lane & 3;\n"
"    int tile_row = (blockIdx.x * 4 + warp) * 16;\n"
"    int tot = q_dim + 2 * kv_dim;\n"
"    float *out = NULL; const u8 *q4 = NULL; const u16 *q4_sc = NULL; const u16 *bias = NULL;\n"
"    int r_base = 0, out_stride = 0, valid = (tile_row < tot);\n"
"    if (valid) {\n"
"        if (tile_row < q_dim) { r_base = tile_row; out = oq; out_stride = q_dim; q4 = qq4; q4_sc = qsc; bias = qbias; }\n"
"        else if (tile_row < q_dim + kv_dim) { r_base = tile_row - q_dim; out = ok; out_stride = kv_dim; q4 = kq4; q4_sc = ksc; bias = kbias; }\n"
"        else { r_base = tile_row - q_dim - kv_dim; out = ov; out_stride = kv_dim; q4 = vq4; q4_sc = vsc; bias = vbias; }\n"
"    }\n"
"    int r0 = r_base + gID, r1 = r_base + gID + 8;\n"
"    int n_groups = K >> 5;\n"
"    const u8  *rq0 = q4 ? (q4 + (u64)r0 * (u64)(K >> 1)) : NULL;\n"
"    const u8  *rq1 = q4 ? (q4 + (u64)r1 * (u64)(K >> 1)) : NULL;\n"
"    const u16 *rs0 = q4_sc ? (q4_sc + (u64)r0 * (u64)n_groups) : NULL;\n"
"    const u16 *rs1 = q4_sc ? (q4_sc + (u64)r1 * (u64)n_groups) : NULL;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    for (int idx = tid; idx < 8 * 64; idx += 128) s_x[idx >> 6][idx & 63] = 0u;\n"
"    for (int g4 = 0; g4 < n_groups; g4 += 4) {\n"
"        int k_base = g4 * 32;\n"
"        for (int idx = tid; idx < B * 64; idx += 128) {\n"
"            int b = idx >> 6, j = idx & 63;\n"
"            const float *xp = bx + (u64)b * (u64)K + k_base + j * 2;\n"
"            s_x[b][j] = pack_f16x2(xp[0], xp[1]);\n"
"        }\n"
"        __syncthreads();\n"
"        if (valid) {\n"
"            #pragma unroll\n"
"            for (int dg = 0; dg < 4; dg++) {\n"
"                int g = g4 + dg;\n"
"                const u16 *p0 = (const u16 *)(rq0 + g * 16), *p1 = (const u16 *)(rq1 + g * 16);\n"
"                u32 lo0 = p0[tID], lo1 = p1[tID], hi0 = p0[tID + 4], hi1 = p1[tID + 4];\n"
"                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;\n"
"                u32 a0 = i4_pair_f16x2(lo0 & 15u, (lo0 >> 8) & 15u);\n"
"                u32 a1 = i4_pair_f16x2(lo1 & 15u, (lo1 >> 8) & 15u);\n"
"                u32 a2 = i4_pair_f16x2(hi0 & 15u, (hi0 >> 8) & 15u);\n"
"                u32 a3 = i4_pair_f16x2(hi1 & 15u, (hi1 >> 8) & 15u);\n"
"                u32 b0 = s_x[gID][dg * 16 + tID], b1 = s_x[gID][dg * 16 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, t0, t1, t2, t3);\n"
"                a0 = i4_pair_f16x2((lo0 >> 4) & 15u, lo0 >> 12);\n"
"                a1 = i4_pair_f16x2((lo1 >> 4) & 15u, lo1 >> 12);\n"
"                a2 = i4_pair_f16x2((hi0 >> 4) & 15u, hi0 >> 12);\n"
"                a3 = i4_pair_f16x2((hi1 >> 4) & 15u, hi1 >> 12);\n"
"                b0 = s_x[gID][dg * 16 + 8 + tID]; b1 = s_x[gID][dg * 16 + 8 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, t0, t1, t2, t3);\n"
"                float sc0 = fp16_to_fp32(rs0[g]), sc1 = fp16_to_fp32(rs1[g]);\n"
"                acc0 = fmaf(t0, sc0, acc0); acc1 = fmaf(t1, sc0, acc1);\n"
"                acc2 = fmaf(t2, sc1, acc2); acc3 = fmaf(t3, sc1, acc3);\n"
"            }\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    if (valid) {\n"
"        if (bias) {\n"
"            float b0v = fp16_to_fp32(bias[r0]), b1v = fp16_to_fp32(bias[r1]);\n"
"            acc0 += b0v; acc1 += b0v; acc2 += b1v; acc3 += b1v;\n"
"        }\n"
"        int c0 = 2 * tID, c1 = 2 * tID + 1;\n"
"        if (c0 < B) { out[(u64)c0 * (u64)out_stride + r0] = acc0; out[(u64)c0 * (u64)out_stride + r1] = acc2; }\n"
"        if (c1 < B) { out[(u64)c1 * (u64)out_stride + r0] = acc1; out[(u64)c1 * (u64)out_stride + r1] = acc3; }\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_batch_matvec_int4_g32(float *out, const float * __restrict__ bx, const u8 * __restrict__ q4,\n"
"                                        const u16 * __restrict__ q4_sc, const u16 * __restrict__ bias,\n"
"                                        int M, int K, int add_to_out, int B) {\n"
"    __shared__ u32 s_x[8][64];\n"
"    int tid = threadIdx.x;\n"
"    int warp = tid >> 5, lane = tid & 31;\n"
"    int gID = lane >> 2, tID = lane & 3;\n"
"    int r_base = (blockIdx.x * 4 + warp) * 16;\n"
"    int valid = (r_base < M);\n"
"    int r0 = r_base + gID, r1 = r_base + gID + 8;\n"
"    int n_groups = K >> 5;\n"
"    const u8  *rq0 = valid ? (q4 + (u64)r0 * (u64)(K >> 1)) : NULL;\n"
"    const u8  *rq1 = valid ? (q4 + (u64)r1 * (u64)(K >> 1)) : NULL;\n"
"    const u16 *rs0 = valid ? (q4_sc + (u64)r0 * (u64)n_groups) : NULL;\n"
"    const u16 *rs1 = valid ? (q4_sc + (u64)r1 * (u64)n_groups) : NULL;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    for (int idx = tid; idx < 8 * 64; idx += 128) s_x[idx >> 6][idx & 63] = 0u;\n"
"    for (int g4 = 0; g4 < n_groups; g4 += 4) {\n"
"        int k_base = g4 * 32;\n"
"        for (int idx = tid; idx < B * 64; idx += 128) {\n"
"            int b = idx >> 6, j = idx & 63;\n"
"            const float *xp = bx + (u64)b * (u64)K + k_base + j * 2;\n"
"            s_x[b][j] = pack_f16x2(xp[0], xp[1]);\n"
"        }\n"
"        __syncthreads();\n"
"        if (valid) {\n"
"            #pragma unroll\n"
"            for (int dg = 0; dg < 4; dg++) {\n"
"                int g = g4 + dg;\n"
"                const u16 *p0 = (const u16 *)(rq0 + g * 16), *p1 = (const u16 *)(rq1 + g * 16);\n"
"                u32 lo0 = p0[tID], lo1 = p1[tID], hi0 = p0[tID + 4], hi1 = p1[tID + 4];\n"
"                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;\n"
"                u32 a0 = i4_pair_f16x2(lo0 & 15u, (lo0 >> 8) & 15u);\n"
"                u32 a1 = i4_pair_f16x2(lo1 & 15u, (lo1 >> 8) & 15u);\n"
"                u32 a2 = i4_pair_f16x2(hi0 & 15u, (hi0 >> 8) & 15u);\n"
"                u32 a3 = i4_pair_f16x2(hi1 & 15u, (hi1 >> 8) & 15u);\n"
"                u32 b0 = s_x[gID][dg * 16 + tID], b1 = s_x[gID][dg * 16 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, t0, t1, t2, t3);\n"
"                a0 = i4_pair_f16x2((lo0 >> 4) & 15u, lo0 >> 12);\n"
"                a1 = i4_pair_f16x2((lo1 >> 4) & 15u, lo1 >> 12);\n"
"                a2 = i4_pair_f16x2((hi0 >> 4) & 15u, hi0 >> 12);\n"
"                a3 = i4_pair_f16x2((hi1 >> 4) & 15u, hi1 >> 12);\n"
"                b0 = s_x[gID][dg * 16 + 8 + tID]; b1 = s_x[gID][dg * 16 + 8 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, t0, t1, t2, t3);\n"
"                float sc0 = fp16_to_fp32(rs0[g]), sc1 = fp16_to_fp32(rs1[g]);\n"
"                acc0 = fmaf(t0, sc0, acc0); acc1 = fmaf(t1, sc0, acc1);\n"
"                acc2 = fmaf(t2, sc1, acc2); acc3 = fmaf(t3, sc1, acc3);\n"
"            }\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    if (valid) {\n"
"        if (bias) {\n"
"            float b0v = fp16_to_fp32(bias[r0]), b1v = fp16_to_fp32(bias[r1]);\n"
"            acc0 += b0v; acc1 += b0v; acc2 += b1v; acc3 += b1v;\n"
"        }\n"
"        int c0 = 2 * tID, c1 = 2 * tID + 1;\n"
"        if (add_to_out) {\n"
"            if (c0 < B) { out[(u64)c0 * (u64)M + r0] += acc0; out[(u64)c0 * (u64)M + r1] += acc2; }\n"
"            if (c1 < B) { out[(u64)c1 * (u64)M + r0] += acc1; out[(u64)c1 * (u64)M + r1] += acc3; }\n"
"        } else {\n"
"            if (c0 < B) { out[(u64)c0 * (u64)M + r0] = acc0; out[(u64)c0 * (u64)M + r1] = acc2; }\n"
"            if (c1 < B) { out[(u64)c1 * (u64)M + r0] = acc1; out[(u64)c1 * (u64)M + r1] = acc3; }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_batch_rope_kv_store(float *bq, float *bk, const float *bv,\n"
"                                      u16 *k_cache, u16 *v_cache,\n"
"                                      int n_heads, int n_kv_heads, int head_dim,\n"
"                                      const int *meta, int max_seq, float rope_theta, int B) {\n"
"    int b = blockIdx.y;\n"
"    int h = blockIdx.x;\n"
"    int i = threadIdx.x;\n"
"    int half = head_dim >> 1;\n"
"    if (b >= B || i >= half) return;\n"
"    int pos = meta[1] + b;\n"
"    int q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;\n"
"    float freq  = 1.0f / __powf(rope_theta, (float)(2 * i) / (float)head_dim);\n"
"    float angle = (float)pos * freq;\n"
"    float cs, sn;\n"
"    __sincosf(angle, &sn, &cs);\n"
"    if (h < n_heads) {\n"
"        float *qh = bq + (u64)b * (u64)q_dim + h * head_dim;\n"
"        float x1 = qh[i], x2 = qh[i + half];\n"
"        qh[i]        = x1 * cs - x2 * sn;\n"
"        qh[i + half] = x2 * cs + x1 * sn;\n"
"    }\n"
"    if (h < n_kv_heads) {\n"
"        float *kh = bk + (u64)b * (u64)kv_dim + h * head_dim;\n"
"        float x1 = kh[i], x2 = kh[i + half];\n"
"        float r1 = x1 * cs - x2 * sn;\n"
"        float r2 = x2 * cs + x1 * sn;\n"
"        kh[i] = r1; kh[i + half] = r2;\n"
"        u16 *kd = k_cache + (u64)pos * (u64)kv_dim + h * head_dim;\n"
"        u16 *vd = v_cache + (u64)pos * (u64)kv_dim + h * head_dim;\n"
"        const float *vh = bv + (u64)b * (u64)kv_dim + h * head_dim;\n"
"        kd[i]        = fp32_to_fp16(r1); kd[i + half] = fp32_to_fp16(r2);\n"
"        vd[i]        = fp32_to_fp16(vh[i]); vd[i + half] = fp32_to_fp16(vh[i + half]);\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_batch_gqa_attention(float *bout, const float * __restrict__ bq,\n"
"                                      const u16 * __restrict__ k_cache, const u16 * __restrict__ v_cache,\n"
"                                      int n_heads, int n_kv_heads, int head_dim,\n"
"                                      const int *meta, int max_seq, int B) {\n"
"    __shared__ float s_m[4], s_l[4], s_o[4][128];\n"
"    int b = blockIdx.y, h = blockIdx.x;\n"
"    if (b >= B || h >= n_heads) return;\n"
"    int pos = meta[1] + b;\n"
"    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n"
"    int kv_mul = n_heads / n_kv_heads, kvh = h / kv_mul;\n"
"    int q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;\n"
"    float inv_sqrt = rsqrtf((float)head_dim);\n"
"    const float *qh = bq + (u64)b * (u64)q_dim + h * head_dim;\n"
"    int is128 = (head_dim == 128);\n"
"    float q0 = qh[lane], q1 = qh[lane + 32];\n"
"    float q2 = is128 ? qh[lane + 64] : 0.0f, q3 = is128 ? qh[lane + 96] : 0.0f;\n"
"    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
"    float m = -1e30f, l = 0.0f;\n"
"    for (int t = warp; t <= pos; t += 4) {\n"
"        u64 off = (u64)t * (u64)kv_dim + (u64)(kvh * head_dim);\n"
"        const u16 *kh = k_cache + off;\n"
"        float dot = q0 * fp16_to_fp32(kh[lane]) + q1 * fp16_to_fp32(kh[lane + 32]);\n"
"        if (is128) dot += q2 * fp16_to_fp32(kh[lane + 64]) + q3 * fp16_to_fp32(kh[lane + 96]);\n"
"        float score = warp_sum(dot) * inv_sqrt;\n"
"        float m_new = fmaxf(m, score);\n"
"        float sc = __expf(m - m_new), p = __expf(score - m_new);\n"
"        l = l * sc + p; m = m_new;\n"
"        const u16 *vh = v_cache + off;\n"
"        o0 = fmaf(p, fp16_to_fp32(vh[lane]),      o0 * sc);\n"
"        o1 = fmaf(p, fp16_to_fp32(vh[lane + 32]), o1 * sc);\n"
"        if (is128) {\n"
"            o2 = fmaf(p, fp16_to_fp32(vh[lane + 64]), o2 * sc);\n"
"            o3 = fmaf(p, fp16_to_fp32(vh[lane + 96]), o3 * sc);\n"
"        }\n"
"    }\n"
"    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }\n"
"    s_o[warp][lane] = o0; s_o[warp][lane + 32] = o1;\n"
"    if (is128) { s_o[warp][lane + 64] = o2; s_o[warp][lane + 96] = o3; }\n"
"    __syncthreads();\n"
"    if (warp == 0) {\n"
"        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));\n"
"        float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;\n"
"        float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;\n"
"        float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;\n"
"        float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;\n"
"        float inv_l = 1.0f / (w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3]);\n"
"        float *oh = bout + (u64)b * (u64)q_dim + h * head_dim;\n"
"        oh[lane]      = (w0 * s_o[0][lane]      + w1 * s_o[1][lane]      + w2 * s_o[2][lane]      + w3 * s_o[3][lane])      * inv_l;\n"
"        oh[lane + 32] = (w0 * s_o[0][lane + 32] + w1 * s_o[1][lane + 32] + w2 * s_o[2][lane + 32] + w3 * s_o[3][lane + 32]) * inv_l;\n"
"        if (is128) {\n"
"            oh[lane + 64] = (w0 * s_o[0][lane + 64] + w1 * s_o[1][lane + 64] + w2 * s_o[2][lane + 64] + w3 * s_o[3][lane + 64]) * inv_l;\n"
"            oh[lane + 96] = (w0 * s_o[0][lane + 96] + w1 * s_o[1][lane + 96] + w2 * s_o[2][lane + 96] + w3 * s_o[3][lane + 96]) * inv_l;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Tensor Core m16n8k16 FFN gate+up+SwiGLU (bp3): 4 warps/block = 4 tiles (64 rows), 0 B spill */\n"
"__global__ void k_batch_fused_swiglu_bp3(float *bhb, const float * __restrict__ bx,\n"
"                                         const u8 * __restrict__ gp0, const u8 * __restrict__ gp12, const u16 * __restrict__ gsc,\n"
"                                         const u8 * __restrict__ up0, const u8 * __restrict__ up12, const u16 * __restrict__ usc,\n"
"                                         int F, int D, int B) {\n"
"    __shared__ u32 s_x[8][64];\n"
"    int tid = threadIdx.x;\n"
"    int warp = tid >> 5, lane = tid & 31;\n"
"    int gID = lane >> 2, tID = lane & 3;\n"
"    int t = blockIdx.x * 4 + warp;\n"
"    int n_tiles = F >> 4;\n"
"    int valid = (t < n_tiles);\n"
"    int n_groups = D >> 7;\n"
"    int r0 = gID, r1 = gID + 8;\n"
"    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;\n"
"    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;\n"
"    for (int idx = tid; idx < 8 * 64; idx += 128) s_x[idx >> 6][idx & 63] = 0u;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        for (int idx = tid; idx < B * 64; idx += 128) {\n"
"            int b = idx >> 6, j = idx & 63;\n"
"            const float *xp = bx + (u64)b * (u64)D + g * 128 + j * 2;\n"
"            s_x[b][j] = pack_f16x2(xp[0], xp[1]);\n"
"        }\n"
"        __syncthreads();\n"
"        if (valid) {\n"
"            u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"            float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;\n"
"            float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;\n"
"            const u32 *gp0_0 = (const u32 *)(gp0  + tg * 256 + r0 * 16);\n"
"            const u32 *gp0_1 = (const u32 *)(gp0  + tg * 256 + r1 * 16);\n"
"            const u32 *gp1_0 = (const u32 *)(gp12 + tg * 512 + r0 * 16);\n"
"            const u32 *gp1_1 = (const u32 *)(gp12 + tg * 512 + r1 * 16);\n"
"            const u32 *gp2_0 = (const u32 *)(gp12 + tg * 512 + 256 + r0 * 16);\n"
"            const u32 *gp2_1 = (const u32 *)(gp12 + tg * 512 + 256 + r1 * 16);\n"
"            #pragma unroll\n"
"            for (int c = 0; c < 4; c++) {\n"
"                u32 w00 = gp0_0[c], w10 = gp1_0[c], w20 = gp2_0[c];\n"
"                u32 w01 = gp0_1[c], w11 = gp1_1[c], w21 = gp2_1[c];\n"
"                int s0 = 2 * tID, s1 = 2 * tID + 8;\n"
"                u32 b0 = s_x[gID][c * 16 + tID], b1 = s_x[gID][c * 16 + tID + 4];\n"
"                mma_m16n8k16(tg0, tg1, tg2, tg3,\n"
"                             bp3_pair_f16x2(w00, w10, w20, s0), bp3_pair_f16x2(w01, w11, w21, s0),\n"
"                             bp3_pair_f16x2(w00, w10, w20, s1), bp3_pair_f16x2(w01, w11, w21, s1),\n"
"                             b0, b1, tg0, tg1, tg2, tg3);\n"
"                s0 += 16; s1 += 16;\n"
"                b0 = s_x[gID][c * 16 + 8 + tID]; b1 = s_x[gID][c * 16 + 8 + tID + 4];\n"
"                mma_m16n8k16(tg0, tg1, tg2, tg3,\n"
"                             bp3_pair_f16x2(w00, w10, w20, s0), bp3_pair_f16x2(w01, w11, w21, s0),\n"
"                             bp3_pair_f16x2(w00, w10, w20, s1), bp3_pair_f16x2(w01, w11, w21, s1),\n"
"                             b0, b1, tg0, tg1, tg2, tg3);\n"
"            }\n"
"            const u32 *up0_0 = (const u32 *)(up0  + tg * 256 + r0 * 16);\n"
"            const u32 *up0_1 = (const u32 *)(up0  + tg * 256 + r1 * 16);\n"
"            const u32 *up1_0 = (const u32 *)(up12 + tg * 512 + r0 * 16);\n"
"            const u32 *up1_1 = (const u32 *)(up12 + tg * 512 + r1 * 16);\n"
"            const u32 *up2_0 = (const u32 *)(up12 + tg * 512 + 256 + r0 * 16);\n"
"            const u32 *up2_1 = (const u32 *)(up12 + tg * 512 + 256 + r1 * 16);\n"
"            #pragma unroll\n"
"            for (int c = 0; c < 4; c++) {\n"
"                u32 u00 = up0_0[c], u10 = up1_0[c], u20 = up2_0[c];\n"
"                u32 u01 = up0_1[c], u11 = up1_1[c], u21 = up2_1[c];\n"
"                int s0 = 2 * tID, s1 = 2 * tID + 8;\n"
"                u32 b0 = s_x[gID][c * 16 + tID], b1 = s_x[gID][c * 16 + tID + 4];\n"
"                mma_m16n8k16(tu0, tu1, tu2, tu3,\n"
"                             bp3_pair_f16x2(u00, u10, u20, s0), bp3_pair_f16x2(u01, u11, u21, s0),\n"
"                             bp3_pair_f16x2(u00, u10, u20, s1), bp3_pair_f16x2(u01, u11, u21, s1),\n"
"                             b0, b1, tu0, tu1, tu2, tu3);\n"
"                s0 += 16; s1 += 16;\n"
"                b0 = s_x[gID][c * 16 + 8 + tID]; b1 = s_x[gID][c * 16 + 8 + tID + 4];\n"
"                mma_m16n8k16(tu0, tu1, tu2, tu3,\n"
"                             bp3_pair_f16x2(u00, u10, u20, s0), bp3_pair_f16x2(u01, u11, u21, s0),\n"
"                             bp3_pair_f16x2(u00, u10, u20, s1), bp3_pair_f16x2(u01, u11, u21, s1),\n"
"                             b0, b1, tu0, tu1, tu2, tu3);\n"
"            }\n"
"            float sg0 = fp16_to_fp32(gsc[tg * 16 + r0]), sg1 = fp16_to_fp32(gsc[tg * 16 + r1]);\n"
"            float su0 = fp16_to_fp32(usc[tg * 16 + r0]), su1 = fp16_to_fp32(usc[tg * 16 + r1]);\n"
"            ag0 = fmaf(tg0, sg0, ag0); ag1 = fmaf(tg1, sg0, ag1);\n"
"            ag2 = fmaf(tg2, sg1, ag2); ag3 = fmaf(tg3, sg1, ag3);\n"
"            au0 = fmaf(tu0, su0, au0); au1 = fmaf(tu1, su0, au1);\n"
"            au2 = fmaf(tu2, su1, au2); au3 = fmaf(tu3, su1, au3);\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    if (valid) {\n"
"        int c0 = 2 * tID, c1 = 2 * tID + 1;\n"
"        if (c0 < B) {\n"
"            bhb[(u64)c0 * (u64)F + t * 16 + r0] = (ag0 / (1.0f + __expf(-ag0))) * au0;\n"
"            bhb[(u64)c0 * (u64)F + t * 16 + r1] = (ag2 / (1.0f + __expf(-ag2))) * au2;\n"
"        }\n"
"        if (c1 < B) {\n"
"            bhb[(u64)c1 * (u64)F + t * 16 + r0] = (ag1 / (1.0f + __expf(-ag1))) * au1;\n"
"            bhb[(u64)c1 * (u64)F + t * 16 + r1] = (ag3 / (1.0f + __expf(-ag3))) * au3;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_batch_fwht_128(float *bx, int N, int B) {\n"
"    __shared__ float sh[128];\n"
"    int b = blockIdx.y, base = blockIdx.x * 128, tid = threadIdx.x;\n"
"    if (b >= B) return;\n"
"    float *xb = bx + (u64)b * (u64)N;\n"
"    if (base + tid < N) sh[tid] = xb[base + tid];\n"
"    __syncthreads();\n"
"    fwht_128_smem(sh, tid);\n"
"    if (base + tid < N) xb[base + tid] = sh[tid];\n"
"}\n"
"\n"
"/* Tensor Core m16n8k16 FFN down_proj (bp3): 4 warps/block = 4 tiles (64 rows), 4-way Split-K */\n"
"__global__ void k_batch_matvec_bp3_add(float *bx_out, const float * __restrict__ bhb,\n"
"                                       const u8 * __restrict__ dp0, const u8 * __restrict__ dp12, const u16 * __restrict__ dsc,\n"
"                                       int D, int F, int B) {\n"
"    __shared__ u32 s_h[8][64];\n"
"    int tid = threadIdx.x;\n"
"    int warp = tid >> 5, lane = tid & 31;\n"
"    int gID = lane >> 2, tID = lane & 3;\n"
"    int t = blockIdx.x * 4 + warp;\n"
"    int n_tiles = D >> 4;\n"
"    int valid = (t < n_tiles);\n"
"    int n_groups = F >> 7;\n"
"    int split = blockIdx.y, n_splits = gridDim.y;\n"
"    int g_start = (n_groups * split) / n_splits;\n"
"    int g_end   = (n_groups * (split + 1)) / n_splits;\n"
"    int r0 = gID, r1 = gID + 8;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    for (int idx = tid; idx < 8 * 64; idx += 128) s_h[idx >> 6][idx & 63] = 0u;\n"
"    for (int g = g_start; g < g_end; g++) {\n"
"        for (int idx = tid; idx < B * 64; idx += 128) {\n"
"            int b = idx >> 6, j = idx & 63;\n"
"            const float *hp = bhb + (u64)b * (u64)F + g * 128 + j * 2;\n"
"            s_h[b][j] = pack_f16x2(hp[0], hp[1]);\n"
"        }\n"
"        __syncthreads();\n"
"        if (valid) {\n"
"            u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;\n"
"            const u32 *p0_0 = (const u32 *)(dp0  + tg * 256 + r0 * 16);\n"
"            const u32 *p0_1 = (const u32 *)(dp0  + tg * 256 + r1 * 16);\n"
"            const u32 *p1_0 = (const u32 *)(dp12 + tg * 512 + r0 * 16);\n"
"            const u32 *p1_1 = (const u32 *)(dp12 + tg * 512 + r1 * 16);\n"
"            const u32 *p2_0 = (const u32 *)(dp12 + tg * 512 + 256 + r0 * 16);\n"
"            const u32 *p2_1 = (const u32 *)(dp12 + tg * 512 + 256 + r1 * 16);\n"
"            #pragma unroll\n"
"            for (int c = 0; c < 4; c++) {\n"
"                u32 w00 = p0_0[c], w10 = p1_0[c], w20 = p2_0[c];\n"
"                u32 w01 = p0_1[c], w11 = p1_1[c], w21 = p2_1[c];\n"
"                int s0 = 2 * tID, s1 = 2 * tID + 8;\n"
"                u32 b0 = s_h[gID][c * 16 + tID], b1 = s_h[gID][c * 16 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3,\n"
"                             bp3_pair_f16x2(w00, w10, w20, s0), bp3_pair_f16x2(w01, w11, w21, s0),\n"
"                             bp3_pair_f16x2(w00, w10, w20, s1), bp3_pair_f16x2(w01, w11, w21, s1),\n"
"                             b0, b1, t0, t1, t2, t3);\n"
"                s0 += 16; s1 += 16;\n"
"                b0 = s_h[gID][c * 16 + 8 + tID]; b1 = s_h[gID][c * 16 + 8 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3,\n"
"                             bp3_pair_f16x2(w00, w10, w20, s0), bp3_pair_f16x2(w01, w11, w21, s0),\n"
"                             bp3_pair_f16x2(w00, w10, w20, s1), bp3_pair_f16x2(w01, w11, w21, s1),\n"
"                             b0, b1, t0, t1, t2, t3);\n"
"            }\n"
"            float sc0 = fp16_to_fp32(dsc[tg * 16 + r0]), sc1 = fp16_to_fp32(dsc[tg * 16 + r1]);\n"
"            acc0 = fmaf(t0, sc0, acc0); acc1 = fmaf(t1, sc0, acc1);\n"
"            acc2 = fmaf(t2, sc1, acc2); acc3 = fmaf(t3, sc1, acc3);\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    if (valid) {\n"
"        int c0 = 2 * tID, c1 = 2 * tID + 1;\n"
"        if (c0 < B) {\n"
"            atomicAdd(&bx_out[(u64)c0 * (u64)D + t * 16 + r0], acc0);\n"
"            atomicAdd(&bx_out[(u64)c0 * (u64)D + t * 16 + r1], acc2);\n"
"        }\n"
"        if (c1 < B) {\n"
"            atomicAdd(&bx_out[(u64)c1 * (u64)D + t * 16 + r0], acc1);\n"
"            atomicAdd(&bx_out[(u64)c1 * (u64)D + t * 16 + r1], acc3);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Tensor Core m16n8k16 Batched Stage-1 Plane-0 lm_head Screening: reads 32 MiB ONCE for all B tokens! */\n"
"__global__ void k_batch_lm_screen_p0(float *tile_scores, const float * __restrict__ bx,\n"
"                                     const u8 * __restrict__ p0, const u16 * __restrict__ p0_sc,\n"
"                                     int n_tiles, int D, int B) {\n"
"    __shared__ u32 s_x[8][64];\n"
"    int tid = threadIdx.x;\n"
"    int warp = tid >> 5, lane = tid & 31;\n"
"    int gID = lane >> 2, tID = lane & 3;\n"
"    int t = blockIdx.x * 4 + warp;\n"
"    int valid = (t < n_tiles);\n"
"    int n_groups = D >> 7;\n"
"    int r0 = gID, r1 = gID + 8;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    for (int idx = tid; idx < 8 * 64; idx += 128) s_x[idx >> 6][idx & 63] = 0u;\n"
"    for (int g = 0; g < n_groups; g++) {\n"
"        for (int idx = tid; idx < B * 64; idx += 128) {\n"
"            int b = idx >> 6, j = idx & 63;\n"
"            const float *xp = bx + (u64)b * (u64)D + g * 128 + j * 2;\n"
"            s_x[b][j] = pack_f16x2(xp[0], xp[1]);\n"
"        }\n"
"        __syncthreads();\n"
"        if (valid) {\n"
"            u64 tg = (u64)t * (u64)n_groups + (u64)g;\n"
"            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;\n"
"            const u32 *p0_0 = (const u32 *)(p0 + tg * 256 + r0 * 16);\n"
"            const u32 *p0_1 = (const u32 *)(p0 + tg * 256 + r1 * 16);\n"
"            #pragma unroll\n"
"            for (int c = 0; c < 4; c++) {\n"
"                u32 w00 = p0_0[c], w01 = p0_1[c];\n"
"                int s0 = 2 * tID, s1 = 2 * tID + 8;\n"
"                u32 b0 = s_x[gID][c * 16 + tID], b1 = s_x[gID][c * 16 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3,\n"
"                             p0_pair_f16x2(w00, s0), p0_pair_f16x2(w01, s0),\n"
"                             p0_pair_f16x2(w00, s1), p0_pair_f16x2(w01, s1),\n"
"                             b0, b1, t0, t1, t2, t3);\n"
"                s0 += 16; s1 += 16;\n"
"                b0 = s_x[gID][c * 16 + 8 + tID]; b1 = s_x[gID][c * 16 + 8 + tID + 4];\n"
"                mma_m16n8k16(t0, t1, t2, t3,\n"
"                             p0_pair_f16x2(w00, s0), p0_pair_f16x2(w01, s0),\n"
"                             p0_pair_f16x2(w00, s1), p0_pair_f16x2(w01, s1),\n"
"                             b0, b1, t0, t1, t2, t3);\n"
"            }\n"
"            float sc0 = fp16_to_fp32(p0_sc[tg * 16 + r0]), sc1 = fp16_to_fp32(p0_sc[tg * 16 + r1]);\n"
"            acc0 = fmaf(t0, sc0, acc0); acc1 = fmaf(t1, sc0, acc1);\n"
"            acc2 = fmaf(t2, sc1, acc2); acc3 = fmaf(t3, sc1, acc3);\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    if (valid) {\n"
"        /* Max across all 16 rows per batch column using warp shuffles across gID (stride 4, 8, 16) */\n"
"        float m0 = fmaxf(acc0, acc2), m1 = fmaxf(acc1, acc3);\n"
"        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 4));\n"
"        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 8));\n"
"        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 16));\n"
"        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 4));\n"
"        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 8));\n"
"        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 16));\n"
"        if (gID == 0) {\n"
"            int c0 = 2 * tID, c1 = 2 * tID + 1;\n"
"            if (c0 < B) tile_scores[(u64)c0 * (u64)n_tiles + t] = m0;\n"
"            if (c1 < B) tile_scores[(u64)c1 * (u64)n_tiles + t] = m1;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_batch_lm_screen_thresh(float *out_thresh, const float *tile_scores, int n_tiles, int B) {\n"
"    int b = blockIdx.x;\n"
"    if (b >= B) return;\n"
"    const float *ts = tile_scores + (u64)b * (u64)n_tiles;\n"
"    float mx = -1e30f;\n"
"    for (int i = threadIdx.x; i < n_tiles; i += blockDim.x) if (ts[i] > mx) mx = ts[i];\n"
"    __shared__ float sm[8];\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));\n"
"    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));\n"
"    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;\n"
"    __syncthreads();\n"
"    if (threadIdx.x == 0) {\n"
"        float gmx = sm[0];\n"
"        for (int i = 1; i < 8; i++) if (sm[i] > gmx) gmx = sm[i];\n"
"        out_thresh[b] = gmx * 0.50f;\n"
"    }\n"
"}\n"
"\n"
"/* Batched Stage-2 INT8 lm_head Refinement: loads each needed INT8 row ONCE across all active B slots! */\n"
"__global__ void k_batch_lm_screen_refine(float *blk_val, int *blk_id, const float * __restrict__ bx,\n"
"                                         const i8 * __restrict__ q8, const u16 * __restrict__ sc,\n"
"                                         const float * __restrict__ tile_scores, const float * __restrict__ thresh_ptr,\n"
"                                         int V, int D, int pin_end, const int *brecent, const int *bmeta,\n"
"                                         float rep_penalty, int B) {\n"
"    __shared__ float sv[8][4];\n"
"    __shared__ int   si[8][4];\n"
"    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n"
"    int stride = gridDim.x * 4, r_start = blockIdx.x * 4 + warp;\n"
"    int n_tiles = V >> 4, D16 = D >> 4;\n"
"    float th[8];\n"
"    float bv[8]; int bi[8];\n"
"    #pragma unroll\n"
"    for (int b = 0; b < 8; b++) { th[b] = (b < B) ? thresh_ptr[b] : 1e30f; bv[b] = -1e30f; bi[b] = 0; }\n"
"    for (int r = r_start; r < V; r += stride) {\n"
"        u32 mask = 0u;\n"
"        if (r < pin_end || r >= V - 320) mask = (1u << B) - 1u;\n"
"        else {\n"
"            int ti = r >> 4;\n"
"            for (int b = 0; b < B; b++) if (tile_scores[(u64)b * (u64)n_tiles + ti] >= th[b]) mask |= (1u << b);\n"
"        }\n"
"        if (!mask) continue;\n"
"        const int4 *row16 = (const int4 *)(q8 + (u64)r * (u64)D);\n"
"        float acc[8];\n"
"        #pragma unroll\n"
"        for (int b = 0; b < 8; b++) acc[b] = 0.0f;\n"
"        for (int c = lane; c < D16; c += 32) {\n"
"            int4 v16 = row16[c];\n"
"            int k0 = c << 4;\n"
"            const i8 *w = (const i8 *)&v16;\n"
"            for (int b = 0; b < B; b++) {\n"
"                if (!(mask & (1u << b))) continue;\n"
"                const float *xb = bx + (u64)b * (u64)D + k0;\n"
"                float a = acc[b];\n"
"                #pragma unroll\n"
"                for (int m = 0; m < 16; m++) a = fmaf((float)w[m], xb[m], a);\n"
"                acc[b] = a;\n"
"            }\n"
"        }\n"
"        float rsc = fp16_to_fp32(sc[r]);\n"
"        for (int b = 0; b < B; b++) {\n"
"            if (!(mask & (1u << b))) continue;\n"
"            float val = warp_sum(acc[b]) * rsc;\n"
"            if (lane == 0) {\n"
"                if (rep_penalty > 1.0f) {\n"
"                    int n_rec = bmeta[b * 3 + 2];\n"
"                    const int *rec = brecent + b * 64;\n"
"                    for (int i = 0; i < n_rec; i++) {\n"
"                        if (rec[i] == r) { val = (val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty); break; }\n"
"                    }\n"
"                }\n"
"                if (val > bv[b]) { bv[b] = val; bi[b] = r; }\n"
"            }\n"
"        }\n"
"    }\n"
"    if (lane == 0) {\n"
"        for (int b = 0; b < B; b++) { sv[b][warp] = bv[b]; si[b][warp] = bi[b]; }\n"
"    }\n"
"    __syncthreads();\n"
"    if (threadIdx.x < B) {\n"
"        int b = threadIdx.x;\n"
"        float m = sv[b][0]; int id = si[b][0];\n"
"        for (int i = 1; i < 4; i++) if (sv[b][i] > m) { m = sv[b][i]; id = si[b][i]; }\n"
"        blk_val[(u64)b * (u64)gridDim.x + blockIdx.x] = m;\n"
"        blk_id[(u64)b * (u64)gridDim.x + blockIdx.x]  = id;\n"
"    }\n"
"}\n"
"\n"
"__global__ void k_batch_lm_argmax_s2(int *out_tok, const float *blk_val, const int *blk_id, int n_blocks, int B) {\n"
"    int b = threadIdx.x;\n"
"    if (b >= B) return;\n"
"    const float *bv = blk_val + (u64)b * (u64)n_blocks;\n"
"    const int   *bi = blk_id  + (u64)b * (u64)n_blocks;\n"
"    float m = -1e30f; int id = 0;\n"
"    for (int i = 0; i < n_blocks; i++) if (bv[i] > m) { m = bv[i]; id = bi[i]; }\n"
"    out_tok[b] = id;\n"
"}\n"
"#endif /* ZLLM_SM_ARCH >= 800 */\n"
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
    CUfunction  fn_matvec_int4, fn_matvec_int8, fn_qkv_int4;
    CUfunction  fn_rope_kv_store, fn_gqa_attention;
    CUfunction  fn_fused_swiglu_bp3, fn_matvec_bp3_add, fn_fwht_128;
    CUfunction  fn_lm_s1, fn_lm_s2;
    CUfunction  fn_lm_screen_p0, fn_lm_screen_thresh, fn_lm_screen_refine;
    CUfunction  fn_b_embed_int8, fn_b_rmsnorm, fn_b_qkv_int4, fn_b_matvec_int4;
    CUfunction  fn_b_rope_kv, fn_b_gqa, fn_b_swiglu_bp3, fn_b_fwht_128, fn_b_down_bp3;
    CUfunction  fn_b_lm_p0, fn_b_lm_thresh, fn_b_lm_refine, fn_b_lm_s2;

    CUdeviceptr d_embed_q8, d_embed_sc, d_embed_fp16;
    CUdeviceptr d_final_norm;
    CUdeviceptr d_lm_q8, d_lm_sc;
    CUdeviceptr d_lm_p0, d_lm_p0_sc, d_tile_scores, d_thresh;
    int         num_layers;
    CudaLayer  *layers;

    /* Activation & KV buffers */
    int         max_seq;
    CUdeviceptr d_x, d_xb, d_q, d_k, d_v, d_hb, d_att_scores;
    CUdeviceptr d_k_cache, d_v_cache;
    CUdeviceptr d_blk_val, d_blk_id, d_out_tok, d_recent, d_step_meta;
    CUdeviceptr d_bx, d_bxb, d_bq, d_bk, d_bv, d_bhb, d_btok, d_bout, d_brecent, d_bmeta;
    CUdeviceptr d_btile_scores, d_bthresh, d_bblk_val, d_bblk_id;
    int         batch_cap;
    CUstream    stream;
    CUgraph     decode_graph;
    CUgraphExec decode_graph_exec;
    int         graph_ready;
    CUgraph     verify_graph;
    CUgraphExec verify_graph_exec;
    int         verify_graph_B;
    int         gpu_profile;
    double      ev_ms[8]; /* 0:rmsnorm, 1:attn_lin, 2:rope_gqa, 3:ffn_gateup, 4:fwht_hb, 5:ffn_down, 6:lm_head, 7:embed */
    int         ev_tokens;
    CUevent     ev_pool[1024];
    int         ev_slot[512];
    int         ev_count;
} CudaRuntime;

static void zllm_cuda_print_kernel_regs(CudaRuntime *cr) {
    struct { const char *name; CUfunction fn; } list[] = {
        {"k_rmsnorm",           cr->fn_rmsnorm},
        {"k_qkv_int4_g32",      cr->fn_qkv_int4},
        {"k_matvec_int4_g32",   cr->fn_matvec_int4},
        {"k_rope_kv_store",     cr->fn_rope_kv_store},
        {"k_gqa_attention",     cr->fn_gqa_attention},
        {"k_fused_swiglu_bp3",  cr->fn_fused_swiglu_bp3},
        {"k_fwht_128",          cr->fn_fwht_128},
        {"k_matvec_bp3_add",    cr->fn_matvec_bp3_add},
        {"k_lm_screen_p0",      cr->fn_lm_screen_p0},
        {"k_lm_screen_refine",  cr->fn_lm_screen_refine},
        {"k_batch_qkv_int4",    cr->fn_b_qkv_int4},
        {"k_batch_o_int4",      cr->fn_b_matvec_int4},
        {"k_batch_swiglu_bp3",  cr->fn_b_swiglu_bp3},
        {"k_batch_down_bp3",    cr->fn_b_down_bp3},
        {"k_batch_lm_p0",       cr->fn_b_lm_p0},
        {"k_batch_lm_refine",   cr->fn_b_lm_refine},
    };
    printf("\n[gpu-regs] Kernel Register & Local-Memory (Spill) Report:\n");
    for (int i = 0; i < (int)(sizeof(list)/sizeof(list[0])); i++) {
        if (!list[i].fn) continue;
        int regs = 0, lmem = 0, smem = 0;
        cr->api.cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, list[i].fn);
        cr->api.cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, list[i].fn);
        cr->api.cuFuncGetAttribute(&smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, list[i].fn);
        printf("  %-22s | regs/thr=%2d | lmem(spill)=%3d B | smem=%4d B\n", list[i].name, regs, lmem, smem);
    }
}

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
    cr->api.cuStreamCreate(&cr->stream, 0);

    /* Compile embedded CUDA C++ kernels to native CUBIN via NVRTC */
    nvrtcProgram prog = NULL;
    if (cr->api.nvrtcCreateProgram(&prog, ZLLM_CUDA_KERNELS_SRC, "zllm_kernels.cu", 0, NULL, NULL) != NVRTC_SUCCESS) {
        fprintf(stderr, "zllm-cuda: nvrtcCreateProgram failed\n");
        return -5;
    }
    char arch_opt[64];
    char sm_def[64];
    int use_cubin = (cr->api.nvrtcGetCUBINSize && cr->api.nvrtcGetCUBIN);
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=%s_%d%d", use_cubin ? "sm" : "compute", cr->cc_major, cr->cc_minor);
    snprintf(sm_def, sizeof(sm_def), "-DZLLM_SM_ARCH=%d", cr->cc_major * 100 + cr->cc_minor * 10);
    const char *opts[] = { arch_opt, sm_def, "--use_fast_math" };
    nvrtcResult cres = cr->api.nvrtcCompileProgram(prog, 3, opts);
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
    GET_FN(fn_qkv_int4,         "k_qkv_int4_g32");
    GET_FN(fn_rope_kv_store,    "k_rope_kv_store");
    GET_FN(fn_gqa_attention,    "k_gqa_attention");
    GET_FN(fn_fused_swiglu_bp3, "k_fused_swiglu_bp3");
    GET_FN(fn_matvec_bp3_add,   "k_matvec_bp3_add");
    GET_FN(fn_fwht_128,         "k_fwht_128");
    GET_FN(fn_lm_s1,            "k_lm_head_argmax_s1");
    GET_FN(fn_lm_s2,            "k_lm_head_argmax_s2");
    GET_FN(fn_lm_screen_p0,     "k_lm_screen_p0");
    GET_FN(fn_lm_screen_thresh, "k_lm_screen_thresh");
    GET_FN(fn_lm_screen_refine, "k_lm_screen_refine");
    if (cr->cc_major >= 8) {
        GET_FN(fn_b_embed_int8,     "k_batch_embed_int8");
        GET_FN(fn_b_rmsnorm,        "k_batch_rmsnorm");
        GET_FN(fn_b_qkv_int4,       "k_batch_qkv_int4_g32");
        GET_FN(fn_b_matvec_int4,    "k_batch_matvec_int4_g32");
        GET_FN(fn_b_rope_kv,        "k_batch_rope_kv_store");
        GET_FN(fn_b_gqa,            "k_batch_gqa_attention");
        GET_FN(fn_b_swiglu_bp3,     "k_batch_fused_swiglu_bp3");
        GET_FN(fn_b_fwht_128,       "k_batch_fwht_128");
        GET_FN(fn_b_down_bp3,       "k_batch_matvec_bp3_add");
        GET_FN(fn_b_lm_p0,          "k_batch_lm_screen_p0");
        GET_FN(fn_b_lm_thresh,      "k_batch_lm_screen_thresh");
        GET_FN(fn_b_lm_refine,      "k_batch_lm_screen_refine");
        GET_FN(fn_b_lm_s2,          "k_batch_lm_argmax_s2");
    }
#undef GET_FN
    return 0;
}

/* Initialize a second CudaRuntime (e.g., Draft model) sharing the same CUDA context & compiled module! */
static int zllm_cuda_init_shared(CudaRuntime *dst, const CudaRuntime *src) {
    memset(dst, 0, sizeof(*dst));
    dst->api = src->api;
    dst->dev = src->dev;
    dst->ctx = src->ctx;
    dst->mod = src->mod;
    memcpy(dst->dev_name, src->dev_name, sizeof(dst->dev_name));
    dst->cc_major = src->cc_major;
    dst->cc_minor = src->cc_minor;
    dst->total_vram = src->total_vram;
    dst->stream = src->stream;
    dst->fn_embed_int8       = src->fn_embed_int8;
    dst->fn_embed_fp16       = src->fn_embed_fp16;
    dst->fn_rmsnorm          = src->fn_rmsnorm;
    dst->fn_matvec_int4      = src->fn_matvec_int4;
    dst->fn_matvec_int8      = src->fn_matvec_int8;
    dst->fn_qkv_int4         = src->fn_qkv_int4;
    dst->fn_rope_kv_store    = src->fn_rope_kv_store;
    dst->fn_gqa_attention    = src->fn_gqa_attention;
    dst->fn_fused_swiglu_bp3 = src->fn_fused_swiglu_bp3;
    dst->fn_matvec_bp3_add   = src->fn_matvec_bp3_add;
    dst->fn_fwht_128         = src->fn_fwht_128;
    dst->fn_lm_s1            = src->fn_lm_s1;
    dst->fn_lm_s2            = src->fn_lm_s2;
    dst->fn_lm_screen_p0     = src->fn_lm_screen_p0;
    dst->fn_lm_screen_thresh = src->fn_lm_screen_thresh;
    dst->fn_lm_screen_refine = src->fn_lm_screen_refine;
    dst->fn_b_embed_int8     = src->fn_b_embed_int8;
    dst->fn_b_rmsnorm        = src->fn_b_rmsnorm;
    dst->fn_b_qkv_int4       = src->fn_b_qkv_int4;
    dst->fn_b_matvec_int4    = src->fn_b_matvec_int4;
    dst->fn_b_rope_kv        = src->fn_b_rope_kv;
    dst->fn_b_gqa            = src->fn_b_gqa;
    dst->fn_b_swiglu_bp3     = src->fn_b_swiglu_bp3;
    dst->fn_b_fwht_128       = src->fn_b_fwht_128;
    dst->fn_b_down_bp3       = src->fn_b_down_bp3;
    dst->fn_b_lm_p0          = src->fn_b_lm_p0;
    dst->fn_b_lm_thresh      = src->fn_b_lm_thresh;
    dst->fn_b_lm_refine      = src->fn_b_lm_refine;
    dst->fn_b_lm_s2          = src->fn_b_lm_s2;
    return 0;
}

#endif /* ZLLM_CUDA_H */
