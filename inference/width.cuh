#pragma once
#include "gpu_common.cuh"
#include "q16_scale.hpp"
#include <memory>
#include <type_traits>
#include <variant>

template <class T> using Buffer = std::unique_ptr<Device<T>>;
template <class T> static Buffer<T> allocate(size_t n) {
    return std::make_unique<Device<T>>(n);
}
template <class T> static Buffer<T> upload(const T *host, size_t n) {
    auto buf = allocate<T>(n);
    buf->upload(host);
    return buf;
}

struct Parameter {
    unsigned fraction = 48;
    std::variant<Buffer<int64_t>, Buffer<int32_t>, Buffer<int16_t>> storage;

    template <class F> void visit(F f) const {
        std::visit([&](const auto &buffer) { f(buffer->ptr); }, storage);
    }
    template <class T> void load(const T *src, size_t n, unsigned bits) {
        fraction = bits;
        storage = upload(src, n);
    }
};

template <class F>
static void with_codes(const int64_t *host, size_t n, int fraction, bool q16_weights, F use) {
    if (fraction >= 0) {
        if (fraction > 31)
            throw std::runtime_error("packed fraction exceeds supported shift");
        use(reinterpret_cast<const int16_t *>(host), unsigned(fraction));
    } else if (q16_weights) {
        std::vector<int32_t> codes(n);
        std::transform(host, host + n, codes.begin(), to_q16);
        use(codes.data(), 16u);
    } else {
        use(host, 48u);
    }
}

// For x = int32(high)*2^32 + uint32(low), its dot with narrow weights
// equals H*2^32 + L. Signed 64-bit L and H suffice after the host row-L1
// check. Since F <= 31, the exact low 64 bits of floor(dot/2^F) follow
// directly. This avoids signed-128 multiplications in the direct control.
template <int Tokens, class T>
__global__ void narrow_direct(const T *w, const int64_t *x, int rows, int k, int batch, unsigned fraction,
                              int64_t *out) {
    int warp = (int(blockIdx.x) * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int row = warp % rows, first = (warp / rows) * Tokens;
    if (first >= batch)
        return;
    long long low[Tokens]{}, high[Tokens]{};
    for (int j = lane; j < k; j += 32) {
        int32_t a = w[size_t(row) * k + j];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            int64_t b = x[(first + t) * k + j];
            low[t] += (long long)a * uint32_t(b);
            high[t] += (long long)a * int32_t(b >> 32);
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int step = 16; step; step /= 2) {
            long long l = __shfl_down_sync(0xffffffff, low[t], step);
            long long h = __shfl_down_sync(0xffffffff, high[t], step);
            if (lane < step) {
                low[t] += l;
                high[t] += h;
            }
        }
        if (!lane && first + t < batch) {
            uint64_t word = uint64_t(low[t] >> fraction) + (uint64_t(high[t]) << (32 - fraction));
            out[(first + t) * rows + row] = int64_t(word);
        }
    }
}

// The row-L1 bound certifies all partial sums for any signed-int32 input.
template <int Tokens, class Weight>
__global__ void direct_q16(const Weight *w, const int32_t *x, int rows, int k, int batch, unsigned fraction,
                           int32_t *out) {
    int warp = (int(blockIdx.x) * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int row = warp % rows, first = (warp / rows) * Tokens;
    if (first >= batch)
        return;
    long long sums[Tokens]{};
    for (int j = lane; j < k; j += 32) {
        int32_t a = w[size_t(row) * k + j];
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
            sums[t] += (long long)a * x[(first + t) * k + j];
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int step = 16; step; step /= 2) {
            long long value = __shfl_down_sync(0xffffffff, sums[t], step);
            if (lane < step)
                sums[t] += value;
        }
        unsigned shift = sizeof(Weight) == 4 ? 16 : fraction;
        if (!lane && first + t < batch)
            out[(first + t) * rows + row] = clamp_q16(sums[t] >> shift);
    }
}
