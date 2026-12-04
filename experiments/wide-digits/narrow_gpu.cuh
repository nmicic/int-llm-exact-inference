/*
 * narrow_gpu.cuh — shared pieces of the exact narrow GPU paths
 * (used by narrow_gemv.cu, the GEMV bench, and narrow_gpu_backend.cu, the C backend
 * that llama_narrow.c links for the full-model hybrid gate).
 *
 * Per-output arithmetic is written once as host/device inline functions, so the
 * same source runs inside the kernels and in the host self-test.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NARROW_GPU_CUH
#define NARROW_GPU_CUH

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>

#include "narrow.h"            /* nw_build(): the lossless split, shared with the CPU path */

#ifdef NW_NO_CUDA
#define HD
static inline int64_t mulhi_s64(int64_t a, int64_t b) { return (int64_t)(((__int128)a * b) >> 64); }
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#define HD __host__ __device__
HD static inline int64_t mulhi_s64(int64_t a, int64_t b) {
#ifdef __CUDA_ARCH__
    return __mul64hi(a, b);
#else
    return (int64_t)(((__int128)a * b) >> 64);
#endif
}
#endif

/* ------------------------------------------------------------------ */
/*  128-bit two's-complement helpers usable on host and device          */
/* ------------------------------------------------------------------ */
struct w128 { uint64_t lo, hi; };
HD static inline w128 w_from_i64(int64_t v) { w128 r; r.lo = (uint64_t)v; r.hi = v < 0 ? ~0ULL : 0ULL; return r; }
HD static inline w128 w_add(w128 a, w128 b) {
    w128 r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (r.lo < a.lo ? 1ULL : 0ULL); return r;
}
HD static inline w128 w_shl(w128 a, int s) {           /* 0 <= s < 128 */
    w128 r;
    if (s == 0) return a;
    if (s >= 64) { r.lo = 0; r.hi = a.lo << (s - 64); return r; }
    r.lo = a.lo << s; r.hi = (a.hi << s) | (a.lo >> (64 - s)); return r;
}
HD static inline w128 w_mul_i64(int64_t a, int64_t b) {
    w128 r; r.lo = (uint64_t)a * (uint64_t)b; r.hi = (uint64_t)mulhi_s64(a, b); return r;
}
HD static inline int64_t w_sar48(w128 a) { return (int64_t)((a.hi << 16) | (a.lo >> 48)); }

#define NDIG 10                 /* digit positions of n * x with balanced digits of x */

/* ------------------------------------------------------------------ */
/*  Per-output arithmetic, shared by the kernels and the host self-test */
/*  Weights for the CUDA-core kernels are stored transposed, [K][N],    */
/*  so neighbouring threads read neighbouring addresses.                */
/* ------------------------------------------------------------------ */

/* oracle: int64 weights, 128-bit accumulate */
HD static inline int64_t row_exact128(const int64_t *Wt, const int64_t *x, int K, int N, int n) {
    w128 acc; acc.lo = 0; acc.hi = 0;
    for (int k = 0; k < K; k++) acc = w_add(acc, w_mul_i64(x[k], Wt[(size_t)k * N + n]));
    return w_sar48(acc);
}

/* Split-K: the K loop cut into chunks that run in parallel.  Integer addition is
 * associative, so partial sums can be combined in any order and stay exact.  A partial
 * 128-bit sum is published as three 56/56/16-bit limbs added with 64-bit atomics
 * (no carries between atomics: up to 255 chunks cannot overflow a limb accumulator). */
HD static inline w128 part_exact128(const int64_t *Wt, const int64_t *x, int k0, int k1, int N, int n) {
    w128 acc; acc.lo = 0; acc.hi = 0;
    for (int k = k0; k < k1; k++) acc = w_add(acc, w_mul_i64(x[k], Wt[(size_t)k * N + n]));
    return acc;
}
HD static inline void limbs56(w128 s, uint64_t *l0, uint64_t *l1, uint64_t *l2) {
    const uint64_t M56 = (1ULL << 56) - 1;
    *l0 = s.lo & M56;
    *l1 = ((s.lo >> 56) | (s.hi << 8)) & M56;
    *l2 = s.hi >> 48;
}
HD static inline w128 unlimbs56(uint64_t L0, uint64_t L1, uint64_t L2) {
    w128 a, b, c;
    a.lo = L0; a.hi = 0; b.lo = L1; b.hi = 0; c.lo = L2; c.hi = 0;
    return w_add(a, w_add(w_shl(b, 56), w_shl(c, 112)));
}

/* grid shift + sparse tail + >> 48, shared by narrow16 and int8tc */
HD static inline int64_t row_finish(w128 over_grid, int n, const uint8_t *g, const uint32_t *tptr,
                                    const uint32_t *tcol, const int64_t *tval, const int64_t *x) {
    w128 S = w_shl(over_grid, g[n]);
    for (uint32_t e = tptr[n]; e < tptr[n + 1]; e++) S = w_add(S, w_mul_i64(tval[e], x[tcol[e]]));
    return w_sar48(S);
}

/* narrow, CUDA cores: x = xhi * 2^32 + xlo; two plain 64-bit MACs per weight, no carries.
 * |n| <= 32896 and xlo < 2^32, so each sum stays below 2^63 for K <= 32768. */
HD static inline int64_t row_narrow16(const int16_t *Wt16, const uint32_t *xlo, const int32_t *xhi,
                                      const int64_t *x, int K, int N, int n, const uint8_t *g,
                                      const uint32_t *tptr, const uint32_t *tcol, const int64_t *tval) {
    int64_t alo = 0, ahi = 0;
    for (int k = 0; k < K; k++) {
        int64_t w = Wt16[(size_t)k * N + n];
        alo += w * (int64_t)xlo[k];
        ahi += w * (int64_t)xhi[k];
    }
    w128 T = w_add(w_from_i64(alo), w_shl(w_from_i64(ahi), 32));
    return row_finish(T, n, g, tptr, tcol, tval, x);
}

/* Row kernel (k_narrow_rows) pieces.  The weights are the row-major (hi, lo) byte plane
 * [N][2K]; w points at row n.  Thread t of B takes weights t, t + B, t + 2B, ... and returns
 * its two 64-bit partial sums (x = xhi * 2^32 + xlo, split in-register).  |n| <= 32896, so
 * the totals over a row stay below 2^63 for K <= 32768 and any order of addition is exact. */
HD static inline void rows_part(const int8_t *w, const int64_t *x, int K, int t, int B,
                                long long *alo, long long *ahi) {
    long long lo = 0, hi = 0;
    for (int k = t; k < K; k += B) {
        long long nv = (long long)w[2 * k] * 256 + w[2 * k + 1], xv = x[k];
        lo += nv * (long long)(uint32_t)xv;
        hi += nv * (xv >> 32);
    }
    *alo = lo; *ahi = hi;
}
/* Lane l of 32 takes tail entries l, l + 32, ... of row n; its 128-bit partial sum leaves as
 * three limbs so that lanes can be added without carries. */
HD static inline void rows_tail_part(const uint32_t *tptr, const uint32_t *tcol, const int64_t *tval,
                                     const int64_t *x, int n, int lane, uint64_t *l0, uint64_t *l1,
                                     uint64_t *l2) {
    w128 t; t.lo = 0; t.hi = 0;
    for (uint32_t e = tptr[n] + (uint32_t)lane; e < tptr[n + 1]; e += 32)
        t = w_add(t, w_mul_i64(tval[e], x[tcol[e]]));
    limbs56(t, l0, l1, l2);
}
HD static inline int64_t rows_finish(long long tlo, long long thi, uint64_t u0, uint64_t u1, uint64_t u2,
                                     int gexp) {
    w128 T = w_add(w_from_i64((int64_t)tlo), w_shl(w_from_i64((int64_t)thi), 32));
    return w_sar48(w_add(w_shl(T, gexp), unlimbs56(u0, u1, u2)));
}

/* int8 tensor-core path, recombination: C holds NDIG exact int32 dot products per output */
HD static inline int64_t row_digits(const int32_t *C, int rowbase, int N, int n, const uint8_t *g,
                                    const uint32_t *tptr, const uint32_t *tcol, const int64_t *tval,
                                    const int64_t *x) {
    w128 T; T.lo = 0; T.hi = 0;
    for (int l = 0; l < NDIG; l++)
        T = w_add(T, w_shl(w_from_i64((int64_t)C[(size_t)(rowbase + l) * N + n]), 8 * l));
    return row_finish(T, n, g, tptr, tcol, tval, x);
}

/* balanced base-256 digits of a signed 64-bit value: x = sum_{t=0..8} d_t 256^t, d_t in [-128,127].
 * Writes the NDIG digit-pair rows for inner index j:  row l gets (d_{l-1}, d_l) at (2j, 2j+1),
 * pairing with the weight bytes (hi, lo). */
HD static inline void digit_rows(int64_t xv, int8_t *A, int rowbase, int K2, int j) {
    int8_t d[NDIG + 1];
    int64_t v = xv;
    for (int t = 0; t < 8; t++) { d[t] = (int8_t)(v & 0xff); v = (v >> 8) + (d[t] < 0 ? 1 : 0); }
    d[8] = (int8_t)v;
    d[9] = 0;
    for (int l = 0; l < NDIG; l++) {
        A[(size_t)(rowbase + l) * K2 + 2 * j]     = l == 0 ? (int8_t)0 : d[l - 1];
        A[(size_t)(rowbase + l) * K2 + 2 * j + 1] = d[l];
    }
}

#ifndef NW_NO_CUDA
/* ------------------------------------------------------------------ */
/*  Kernels                                                             */
/* ------------------------------------------------------------------ */
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__global__ void k_exact128(const int64_t *Wt, const int64_t *x, int64_t *out, int K, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) out[n] = row_exact128(Wt, x, K, N, n);
}
__global__ void k_narrow16(const int16_t *Wt16, const uint32_t *xlo, const int32_t *xhi,
                           const int64_t *x, int64_t *out, int K, int N, const uint8_t *g,
                           const uint32_t *tptr, const uint32_t *tcol, const int64_t *tval) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) out[n] = row_narrow16(Wt16, xlo, xhi, x, K, N, n, g, tptr, tcol, tval);
}
/* exact int64, split-K: grid (N / block, chunks).  L is [3][N] limb accumulators that are
 * zero between calls: allocate them zeroed, and k_combine128 clears what it reads. */
__global__ void k_exact128_splitk(const int64_t *Wt, const int64_t *x, unsigned long long *L,
                                  int K, int N, int kchunk) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int k0 = blockIdx.y * kchunk, k1 = k0 + kchunk;
    if (k1 > K) k1 = K;
    uint64_t l0, l1, l2;
    limbs56(part_exact128(Wt, x, k0, k1, N, n), &l0, &l1, &l2);
    atomicAdd(&L[n], (unsigned long long)l0);
    atomicAdd(&L[(size_t)N + n], (unsigned long long)l1);
    atomicAdd(&L[2 * (size_t)N + n], (unsigned long long)l2);
}
__global__ void k_combine128(unsigned long long *L, int64_t *out, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    out[n] = w_sar48(unlimbs56(L[n], L[(size_t)N + n], L[2 * (size_t)N + n]));
    L[n] = 0; L[(size_t)N + n] = 0; L[2 * (size_t)N + n] = 0;
}
/* narrow int16, split-K: x = xhi * 2^32 + xlo is split in-register; A is [2][N] int64
 * accumulators (lo part, hi part), zero between calls (k_narrow16_finish clears them).
 * Exact while K * 32896 * 2^32 < 2^63, i.e. K <= 32768. */
__global__ void k_narrow16_splitk(const int16_t *Wt16, const int64_t *x, unsigned long long *A,
                                  int K, int N, int kchunk) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int k0 = blockIdx.y * kchunk, k1 = k0 + kchunk;
    if (k1 > K) k1 = K;
    int64_t alo = 0, ahi = 0;
    for (int k = k0; k < k1; k++) {
        int64_t w = Wt16[(size_t)k * N + n], xv = x[k];
        alo += w * (int64_t)(uint32_t)xv;
        ahi += w * (xv >> 32);
    }
    atomicAdd(&A[n], (unsigned long long)alo);
    atomicAdd(&A[(size_t)N + n], (unsigned long long)ahi);
}
__global__ void k_narrow16_finish(unsigned long long *A, const int64_t *x, int64_t *out, int N,
                                  const uint8_t *g, const uint32_t *tptr, const uint32_t *tcol,
                                  const int64_t *tval) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    w128 T = w_add(w_from_i64((int64_t)A[n]), w_shl(w_from_i64((int64_t)A[(size_t)N + n]), 32));
    out[n] = row_finish(T, n, g, tptr, tcol, tval, x);
    A[n] = 0; A[(size_t)N + n] = 0;
}
/* narrow, CUDA cores, ONE launch per GEMV and no scratch: one block per output row over the
 * row-major (hi, lo) byte plane [N][2K] — the very array the INT8 GEMM reads.  Thread t takes
 * weights t, t + B, t + 2B, ... of the row (B = block size, a multiple of 32), so a warp reads
 * 64 consecutive bytes per step.  The per-thread sums meet through warp shuffles and shared
 * memory; the row's sparse tail is shared out over the lanes of warp 0; thread 0 applies the
 * grid shift and >> 48.  The arithmetic is rows_part / rows_tail_part / rows_finish above. */
__global__ void k_narrow_rows(const int8_t *Wd, const int64_t *x, int64_t *out, int K, int N,
                              const uint8_t *g, const uint32_t *tptr, const uint32_t *tcol,
                              const int64_t *tval) {
    __shared__ long long slo[32], shi[32];
    const int n = blockIdx.x;
    long long alo, ahi;
    rows_part(Wd + (size_t)n * 2 * K, x, K, threadIdx.x, blockDim.x, &alo, &ahi);
    for (int off = 16; off > 0; off >>= 1) {
        alo += __shfl_down_sync(0xffffffffu, alo, off);
        ahi += __shfl_down_sync(0xffffffffu, ahi, off);
    }
    if ((threadIdx.x & 31) == 0) { slo[threadIdx.x >> 5] = alo; shi[threadIdx.x >> 5] = ahi; }
    unsigned long long u0 = 0, u1 = 0, u2 = 0;
    if (threadIdx.x < 32) {
        uint64_t l0, l1, l2;
        rows_tail_part(tptr, tcol, tval, x, n, threadIdx.x, &l0, &l1, &l2);
        u0 = l0; u1 = l1; u2 = l2;
        for (int off = 16; off > 0; off >>= 1) {
            u0 += __shfl_down_sync(0xffffffffu, u0, off);
            u1 += __shfl_down_sync(0xffffffffu, u1, off);
            u2 += __shfl_down_sync(0xffffffffu, u2, off);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        long long tlo = 0, thi = 0;
        for (unsigned i = 0; i < blockDim.x / 32; i++) { tlo += slo[i]; thi += shi[i]; }
        out[n] = rows_finish(tlo, thi, u0, u1, u2, g[n]);
    }
}
__global__ void k_fp16twin(const half *Wth, const float *xf, float *out, int K, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += __half2float(Wth[(size_t)k * N + n]) * xf[k];
    out[n] = acc;
}
__global__ void k_split_x(const int64_t *x, uint32_t *xlo, int32_t *xhi, int K) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < K) { xlo[j] = (uint32_t)x[j]; xhi[j] = (int32_t)(x[j] >> 32); }
}
/* x is [M][K]; A is [Mpad*... rows][2K] */
__global__ void k_digits(const int64_t *x, int8_t *A, int K, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * M) return;
    int m = idx / K, j = idx % K;
    digit_rows(x[(size_t)m * K + j], A, m * NDIG, 2 * K, j);
}
/* C is [rows][N]; out is [M][N]; x is [M][K] */
__global__ void k_recombine(const int32_t *C, const int64_t *x, int64_t *out, int K, int N, int M,
                            const uint8_t *g, const uint32_t *tptr, const uint32_t *tcol,
                            const int64_t *tval) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;
    int m = idx / N, n = idx % N;
    out[(size_t)m * N + n] = row_digits(C, m * NDIG, N, n, g, tptr, tcol, tval, x + (size_t)m * K);
}

template <typename T> static T *up(const std::vector<T> &v) {
    T *d; CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct Timer { cudaEvent_t a, b; Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    void start() { CK(cudaEventRecord(a, 0)); }
    float stop_us(int iters) { CK(cudaEventRecord(b, 0)); CK(cudaEventSynchronize(b));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b)); return ms * 1000.0f / iters; } };

/* cuBLASLt int8 x int8 -> int32, laid out exactly like the repo's working INT8 call
 * (gpu/bench_int8_compare.cu): weights row-major [N][K2] = col-major K2 x N, TRANSA = T. */
struct I8Plan {
    cublasLtMatmulDesc_t desc; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulHeuristicResult_t heur;
    void *ws; int ok;
};
static void i8_plan(I8Plan *p, cublasLtHandle_t lt, int N, int K2, int rows) {
    p->ok = 0; p->ws = NULL;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p->desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS) return;
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&p->la, CUDA_R_8I, K2, N, K2);
    cublasLtMatrixLayoutCreate(&p->lb, CUDA_R_8I, K2, rows, K2);
    cublasLtMatrixLayoutCreate(&p->lc, CUDA_R_32I, N, rows, N);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = (size_t)64 << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    int nres = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p->desc, p->la, p->lb, p->lc, p->lc, pref, 1,
                                                       &p->heur, &nres);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || nres == 0) return;
    if (p->heur.workspaceSize) CK(cudaMalloc(&p->ws, p->heur.workspaceSize));
    p->ok = 1;
}
static int i8_run(I8Plan *p, cublasLtHandle_t lt, const int8_t *dWd, const int8_t *dA, int32_t *dC) {
    int32_t alpha = 1, beta = 0;
    return cublasLtMatmul(lt, p->desc, &alpha, dWd, p->la, dA, p->lb, &beta, dC, p->lc, dC, p->lc,
                          &p->heur.algo, p->ws, p->heur.workspaceSize, 0) == CUBLAS_STATUS_SUCCESS;
}
#endif /* !NW_NO_CUDA */

#endif /* NARROW_GPU_CUH */
