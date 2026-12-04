#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "spike.hpp"
#include <cstdio>

using namespace crt;

static void ck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
static void ck(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS error " + std::to_string(int(status)));
}

template<class T> struct Device {
    T *ptr = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(cudaMalloc(reinterpret_cast<void **>(&ptr), n*sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    void upload(const T *src) { ck(cudaMemcpy(ptr, src, n*sizeof(T), cudaMemcpyHostToDevice)); }
    void read(T *dst) const { ck(cudaMemcpy(dst, ptr, n*sizeof(T), cudaMemcpyDeviceToHost)); }
    void poison(int byte) { ck(cudaMemset(ptr, byte, n*sizeof(T))); }
};

static int blocks(int n) { return (n + 255) / 256; }

// A compact MGW weight stores an eight-bit magnitude, a six-bit left shift
// and a sign bit. The inference packer checks losslessness before using it.
__device__ inline int64_t wide_weight(int64_t value) { return value; }
__device__ inline int64_t wide_weight(uint16_t code) {
    uint64_t magnitude = uint64_t(code & 255) << ((code >> 8) & 63);
    return int64_t((code & 0x8000) ? uint64_t(0) - magnitude : magnitude);
}

// A warp handles one weight row and either one or four tokens. The latter
// loads each weight once for four independent signed 128-bit accumulators.
template<int Tokens, class Storage>
__global__ void wide_project(const Storage *w, const int64_t *x, int rows, int k, int batch,
                             uint64_t *out, Words *raw) {
    int thread = int(blockIdx.x)*blockDim.x+threadIdx.x;
    int warp = thread / 32, lane = thread % 32;
    int row = warp % rows, first = (warp / rows)*Tokens;
    if (first >= batch) return;
    Words sums[Tokens]{};
    for (int j = lane; j < k; j += 32) {
        long long a = wide_weight(w[row*k+j]);
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            // The input allocation has zero-padded token rows through a multiple of eight.
            long long b = x[(first+t)*k+j];
            sums[t] = add(sums[t], {uint64_t(a)*uint64_t(b), uint64_t(__mul64hi(a,b))});
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        Words sum = sums[t];
        for (int offset = 16; offset; offset /= 2) {
            Words other{__shfl_down_sync(0xffffffff, static_cast<unsigned long long>(sum.lo), offset),
                        __shfl_down_sync(0xffffffff, static_cast<unsigned long long>(sum.hi), offset)};
            sum = add(sum, other);
        }
        if (lane == 0 && first+t < batch) {
            int i = (first+t)*rows+row;
            out[i] = q48(sum);
            if (raw) raw[i] = sum;
        }
    }
}
