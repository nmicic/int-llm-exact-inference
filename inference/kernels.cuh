#pragma once
#include "fixed_ops.hpp"
#include "model.h"

template<class Weight, class T>
__global__ void embed(const int *ids, const Weight *table, int dim, int n, T *out, unsigned left = 0) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n * dim) out[i] = int64_t(uint64_t(table[size_t(ids[i / dim]) * dim + i % dim]) << left);
}

template<class Weight, class T>
__global__ void norm(const T *x, const Weight *weight, int dim, T *out, unsigned left = 0) {
    constexpr int lanes = 128;
    __shared__ fp_i128 terms[lanes];
    __shared__ T inverse;
    int lane = threadIdx.x, row = blockIdx.x * dim;
    fp_i128 sum = 0;
    for (int d = lane; d < dim; d += lanes) {
        T v = x[row + d];
        sum += fp_i128(v) * v;
    }
    terms[lane] = sum;
    __syncthreads();
    for (int step = lanes / 2; step; step /= 2) {
        if (lane < step) terms[lane] += terms[lane + step];
        __syncthreads();
    }
    if (!lane) inverse = FixedOps<T>::inverse(terms[0], dim);
    __syncthreads();
    for (int d = lane; d < dim; d += lanes)
        out[row + d] = FixedOps<T>::mul(FixedOps<T>::mul(x[row + d], inverse), T(uint64_t(weight[d]) << left));
}

template<class T>
__global__ void rotate(T *heads, int head_count, int dim, int n, int pos,
                       const T *cosines, const T *sines) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    int half = dim / 2, pairs = head_count * half;
    if (i >= n * pairs) return;
    int j = i % half, first = (i / half) * dim + j, angle = (pos + i / pairs) * half + j;
    T x = heads[first], y = heads[first + half], c = cosines[angle], s = sines[angle];
    heads[first] = FixedOps<T>::sub(FixedOps<T>::mul(x,c), FixedOps<T>::mul(y,s));
    heads[first + half] = FixedOps<T>::add(FixedOps<T>::mul(y,c), FixedOps<T>::mul(x,s));
}

// One block per token and query head. Every query may see only positions 0..pos+t.
template<class T>
__global__ void attend(const T *q, const T *keys, const T *values,
                       Shape shape, int pos, T scale, T *out) {
    extern __shared__ int64_t shared_words[];
    T *score = reinterpret_cast<T *>(shared_words);
    __shared__ int64_t reduction[128];
    int h = blockIdx.x % shape.heads, t = blockIdx.x / shape.heads;
    int hd = shape.head_dim, kv_width = hd * shape.kv_heads;
    int kv_head = h / (shape.heads / shape.kv_heads), len = pos + t + 1;
    const T *query = q + t * shape.dim + h * hd;
    int64_t maximum = INT64_MIN;
    for (int k = threadIdx.x; k < len; k += blockDim.x) {
        const T *key = keys + k * kv_width + kv_head * hd;
        fp_i128 dot = 0;
        for (int j = 0; j < hd; ++j) dot += fp_i128(query[j]) * key[j];
        score[k] = FixedOps<T>::mul(FixedOps<T>::dot(dot), scale);
        maximum = maximum > score[k] ? maximum : score[k];
    }
    reduction[threadIdx.x] = maximum;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (threadIdx.x < step) reduction[threadIdx.x] = max((long long)reduction[threadIdx.x],
                                                            (long long)reduction[threadIdx.x + step]);
        __syncthreads();
    }
    maximum = reduction[0];
    __syncthreads();
    fixed_t sum = 0;
    for (int k = threadIdx.x; k < len; k += blockDim.x) {
        score[k] = FixedOps<T>::exp_diff(score[k], T(maximum));
        sum += score[k];
    }
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (threadIdx.x < step) reduction[threadIdx.x] += reduction[threadIdx.x + step];
        __syncthreads();
    }
    sum = reduction[0];
    if (sum > 0) for (int k = threadIdx.x; k < len; k += blockDim.x) score[k] = FixedOps<T>::probability(score[k], sum);
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        fixed_t v = 0;
        for (int k = 0; k < len; ++k)
            v += FixedOps<T>::mul(score[k], values[k * kv_width + kv_head * hd + d]);
        out[t * shape.dim + h * hd + d] = FixedOps<T>::finish_value(v);
    }
}

template<class T>
__global__ void residual(T *x, const T *delta, int count) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = FixedOps<T>::add(x[i], delta[i]);
}

template<class T>
__global__ void swiglu(T *gate, const T *up, int count) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) gate[i] = FixedOps<T>::mul(FixedOps<T>::silu(gate[i]), up[i]);
}
