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

// The kernels below serve the Q16.16 state when INFER_FAST selects them. They
// compute the integers of norm<int32_t> and attend<int32_t> with shorter
// serial paths: every sum they reorder is an exact integer sum.

// One value per thread reduced over a block of whole warps: by shuffle within
// each warp, then by warp 0 over the per-warp results. Lane 0 of a warp ends
// with that warp's result.
template <bool Maximum> __device__ __forceinline__ long long warp_reduce(long long v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int step = 16; step; step /= 2) {
        long long other = __shfl_down_sync(0xffffffff, v, step);
        if (lane < step)
            v = Maximum ? (v > other ? v : other) : v + other;
    }
    return v;
}
template <bool Maximum>
__device__ __forceinline__ long long block_reduce(long long v, long long *per_warp, long long *result) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    v = warp_reduce<Maximum>(v);
    if (!lane)
        per_warp[warp] = v;
    __syncthreads();
    if (!warp) {
        v = warp_reduce<Maximum>(lane < warps ? per_warp[lane] : (Maximum ? INT64_MIN : 0));
        if (!lane)
            *result = v;
    }
    __syncthreads();
    return *result;
}

// One token per block of 1024 threads, two elements per thread. A square of an
// int32 fits 62 bits; its halves are summed apart so that no sum needs 128 bits.
// With delta, the residual addition x += delta happens here first, in place.
template <class Weight>
__global__ void norm_q16(int32_t *x, const int32_t *delta, const Weight *weight, int dim, int32_t *out,
                         unsigned left) {
    __shared__ long long per_warp[32], low_sum, high_sum;
    __shared__ int32_t inverse;
    const int row = blockIdx.x * dim;
    long long low = 0, high = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        if (delta)
            x[row + d] = FixedOps<int32_t>::add(x[row + d], delta[row + d]);
        long long v = x[row + d];
        unsigned long long square = (unsigned long long)(v * v);
        low += (long long)(square & 0xffffffffu);
        high += (long long)(square >> 32);
    }
    low = block_reduce<false>(low, per_warp, &low_sum);
    high = block_reduce<false>(high, per_warp, &high_sum);
    if (!threadIdx.x) {
        fp_i128 squares = (fp_i128(high) << 32) + low;
        int log_dim = 31 - __clz(dim);
        inverse = dim == 1 << log_dim ? FixedOps<int32_t>::inverse_shift(squares, log_dim)
                                      : FixedOps<int32_t>::inverse(squares, dim);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        out[row + d] = FixedOps<int32_t>::mul(FixedOps<int32_t>::mul(x[row + d], inverse),
                                              int32_t(uint64_t(weight[d]) << left));
}

// fp_math.h saturates exp and sigmoid beyond |x| = 10, so tables over that
// range hold every result that varies. The device functions themselves fill
// them, and any argument outside a table still calls the function.
constexpr int table_limit = 10 << 16;
__global__ void fill_tables(int32_t *silu, int32_t *exponential) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i <= 2 * table_limit)
        silu[i] = FixedOps<int32_t>::silu(i - table_limit);
    if (i <= table_limit)
        exponential[i] = FixedOps<int32_t>::exp_diff(-i, 0);
}
__global__ void swiglu_table(int32_t *gate, const int32_t *up, int count, const int32_t *silu) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int32_t x = gate[i];
    int32_t activated = x >= -table_limit && x <= table_limit ? silu[x + table_limit] : FixedOps<int32_t>::silu(x);
    gate[i] = FixedOps<int32_t>::mul(activated, up[i]);
}

// One token and query head per block, for 64-wide heads. The block holds 128,
// 256, 512 or 1024 threads. Eight threads add the 64 products of a score and
// blockDim/64 threads add the value terms of a dimension, where attend walks
// both serially. `exponential` is the table of fill_tables, or null.
__global__ void attend_q16(const int32_t *q, const int32_t *keys, const int32_t *values, Shape shape, int pos,
                           int32_t scale, const int32_t *exponential, int32_t *out) {
    extern __shared__ int32_t score[];
    __shared__ long long per_warp[32], reduced;
    const int h = blockIdx.x % shape.heads, t = blockIdx.x / shape.heads;
    const int hd = shape.head_dim, kv_width = hd * shape.kv_heads, len = pos + t + 1;
    const int kv_head = h / (shape.heads / shape.kv_heads);
    const int32_t *query = q + t * shape.dim + h * hd;
    const int32_t *key = keys + kv_head * hd, *value = values + kv_head * hd;

    // Scores. A product of two int32 fits 62 bits; its halves are summed apart.
    const int part = threadIdx.x % 8, slot = threadIdx.x / 8, slots = blockDim.x / 8;
    for (int base = 0; base < len; base += slots) {
        const int k = base + slot;
        long long low = 0, high = 0;
        if (k < len) {
            for (int j = part; j < hd; j += 8) {
                long long product = (long long)query[j] * key[k * kv_width + j];
                low += product & 0xffffffffLL;
                high += product >> 32;
            }
        }
#pragma unroll
        for (int step = 4; step; step /= 2) {
            low += __shfl_down_sync(0xffffffff, low, step);
            high += __shfl_down_sync(0xffffffff, high, step);
        }
        // (high * 2^32 + low) >> 16, the Q::dot of the signed-128 sum
        if (!part && k < len)
            score[k] = FixedOps<int32_t>::mul(clamp_q16(high * 65536 + (low >> 16)), scale);
    }
    __syncthreads();

    long long best = INT64_MIN;
    for (int k = threadIdx.x; k < len; k += blockDim.x)
        best = best > score[k] ? best : (long long)score[k];
    const int32_t maximum = int32_t(block_reduce<true>(best, per_warp, &reduced));

    long long sum = 0;
    for (int k = threadIdx.x; k < len; k += blockDim.x) {
        long long gap = (long long)maximum - score[k]; // exp_diff(score, maximum) = exp_diff(-gap, 0)
        score[k] = exponential && gap <= table_limit ? exponential[gap] : FixedOps<int32_t>::exp_diff(score[k], maximum);
        sum += score[k];
    }
    sum = block_reduce<false>(sum, per_warp, &reduced);
    if (sum > 0)
        for (int k = threadIdx.x; k < len; k += blockDim.x)
            score[k] = FixedOps<int32_t>::probability(score[k], sum);
    __syncthreads();

    // Values. Sixteen adjacent lanes share a dimension and split the positions.
    const int slices = blockDim.x / hd, d = threadIdx.x / slices, slice = threadIdx.x % slices;
    long long v = 0;
    for (int k = slice; k < len; k += slices)
        v += FixedOps<int32_t>::mul(score[k], value[k * kv_width + d]);
#pragma unroll
    for (int step = slices / 2; step; step /= 2)
        v += __shfl_down_sync(0xffffffff, v, step);
    if (!slice)
        out[t * shape.dim + h * hd + d] = FixedOps<int32_t>::finish_value(v);
}
