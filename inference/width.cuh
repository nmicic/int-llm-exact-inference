#pragma once
#include "gpu_common.cuh"
#include "packed_dot.hpp"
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

// Rows as 32-bit words that each hold four 8-bit, three 10-bit or two 16-bit
// weights of one lane: word m of lane l holds columns l + 32*(count*m + i) for
// i = 0..count-1, and the 32 lanes' words m are adjacent. A lane then loads one
// word for up to four weights and extracts each with two constant shifts.
//
// Split warps of one block share a row: warp p takes words p, p + Split, ...
// Small matrices leave most of the device idle and are bound by the length of
// one lane's serial loop, which the split shortens. Split is a template
// argument because a run-time stride slows the loop down.
template <int Tokens, int Count, int Split>
__device__ __forceinline__ void words_dot(const uint32_t *w, const int32_t *x, int k, int lane, int first, int part,
                                          long long *sums) {
    constexpr int bits = Count == 4 ? 8 : Count == 3 ? 10 : 16;
    const int per_lane = k / 32;
    int n = Count * part;
    w += 32 * part;
    for (; n + Count <= per_lane; n += Count * Split, w += 32 * Split) {
        uint32_t word = *w;
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            int32_t a = int32_t(word << (32 - bits * (i + 1))) >> (32 - bits);
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                sums[t] += (long long)a * x[(first + t) * k + lane + 32 * (n + i)];
        }
    }
    if (n < per_lane) { // this warp owns the lane's partly filled last word
        uint32_t word = *w;
        for (int i = 0; n + i < per_lane; ++i) {
            int32_t a = int32_t(word << (32 - bits * (i + 1))) >> (32 - bits);
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                sums[t] += (long long)a * x[(first + t) * k + lane + 32 * (n + i)];
        }
    }
}

// Blocks hold eight warps, a multiple of every Split.
template <int Tokens, int Split>
__global__ void direct_words(const uint32_t *words, const uint32_t *offset, const uint8_t *count, const int32_t *x,
                             int rows, int k, int batch, unsigned fraction, int32_t *out) {
    __shared__ long long partial[8][Tokens];
    const int lane = threadIdx.x % 32, local = threadIdx.x / 32;
    const int warp = int(blockIdx.x) * (blockDim.x / 32) + local, part = warp % Split, group = warp / Split;
    const int row = group % rows, first = (group / rows) * Tokens;
    long long sums[Tokens]{};
    if (first < batch) {
        const uint32_t *w = words + offset[row] + lane;
        switch (count[row]) {
        case 4: words_dot<Tokens, 4, Split>(w, x, k, lane, first, part, sums); break;
        case 3: words_dot<Tokens, 3, Split>(w, x, k, lane, first, part, sums); break;
        default: words_dot<Tokens, 2, Split>(w, x, k, lane, first, part, sums);
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int step = 16; step; step /= 2) {
            long long value = __shfl_down_sync(0xffffffff, sums[t], step);
            if (lane < step)
                sums[t] += value;
        }
    }
    if (Split > 1) {
        if (!lane) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                partial[local][t] = sums[t];
        }
        __syncthreads();
        if (!lane && !part) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                sums[t] = 0;
#pragma unroll
                for (int p = 0; p < Split; ++p)
                    sums[t] += partial[local + p][t];
            }
        }
    }
    if (lane || part)
        return;
#pragma unroll
    for (int t = 0; t < Tokens; ++t)
        if (first + t < batch)
            out[(first + t) * rows + row] = clamp_q16(sums[t] >> fraction);
}

// Splits a row over as many warps (1, 2, 4 or 8) as keep the launch within `warps`.
template <int Tokens>
inline void launch_words(int warps, const uint32_t *words, const uint32_t *offset, const uint8_t *count,
                         const int32_t *x, int rows, int k, int batch, unsigned fraction, int32_t *out) {
    int groups = ((batch + Tokens - 1) / Tokens) * rows, split = 1;
    while (split < 8 && groups * split * 2 <= warps)
        split *= 2;
    int grid = (groups * split + 7) / 8;
    switch (split) {
    case 8: direct_words<Tokens, 8><<<grid, 256>>>(words, offset, count, x, rows, k, batch, fraction, out); break;
    case 4: direct_words<Tokens, 4><<<grid, 256>>>(words, offset, count, x, rows, k, batch, fraction, out); break;
    case 2: direct_words<Tokens, 2><<<grid, 256>>>(words, offset, count, x, rows, k, batch, fraction, out); break;
    default: direct_words<Tokens, 1><<<grid, 256>>>(words, offset, count, x, rows, k, batch, fraction, out);
    }
}

// Host side of direct_words: the words, each row's first word and its weights per word.
struct WordRows {
    std::vector<uint32_t> words, offset;
    std::vector<uint8_t> count;
};
inline WordRows word_rows(const int16_t *w, int rows, int k) {
    if (k % 32)
        throw std::runtime_error("word rows need k to be a multiple of 32");
    WordRows out;
    out.offset.resize(rows);
    out.count.resize(rows);
    const int per_lane = k / 32;
    for (int r = 0; r < rows; ++r) {
        const int16_t *row = w + size_t(r) * k;
        auto range = std::minmax_element(row, row + k);
        int width = packed::field_width(*range.first, *range.second);
        int count = width <= 8 ? 4 : width <= 10 ? 3 : 2, bits = count == 4 ? 8 : count == 3 ? 10 : 16;
        size_t base = out.words.size();
        out.offset[r] = uint32_t(base);
        out.count[r] = uint8_t(count);
        out.words.resize(base + size_t((per_lane + count - 1) / count) * 32, 0);
        for (int lane = 0; lane < 32; ++lane)
            for (int n = 0; n < per_lane; ++n)
                out.words[base + size_t(n / count) * 32 + lane] |=
                    (uint32_t(uint16_t(row[lane + 32 * n])) & ((uint32_t(1) << bits) - 1)) << (bits * (n % count));
    }
    return out;
}

// Byte limbs: an exact batched projection from one INT8 GEMM, with no residue
// planes. A weight is 256*w1 + w0 with signed bytes, which needs w <= 32639. An
// activation is sum_b 256^b * s_b + 0x808080, where s_b are the bytes of
// x ^ 0x00808080 read as signed. Stacking the two weight planes and the four
// activation planes makes one GEMM yield the eight products D[a][b], and
//   w . x = sum_{a,b} 256^(a+b) * D[a][b] + 0x808080 * (sum of the row's weights).
// Each D is at most k * 128 * 128 in magnitude, inside int32 for k < 131072.
__global__ void limb_weights(const int16_t *w, int count, int8_t *planes) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int low = int8_t(w[i]);
    planes[i] = int8_t(low);
    planes[count + i] = int8_t((w[i] - low) >> 8);
}
// The same two planes from word rows, one warp per row.
__global__ void limb_weights_words(const uint32_t *words, const uint32_t *offset, const uint8_t *count, int rows, int k,
                                   int8_t *planes) {
    int row = (int(blockIdx.x) * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const uint32_t *w = words + offset[row] + lane;
    const int fields = count[row], bits = fields == 4 ? 8 : fields == 3 ? 10 : 16, per_lane = k / 32;
    int8_t *low = planes + size_t(row) * k + lane, *high = low + size_t(rows) * k;
    for (int n = 0; n < per_lane; n += fields, w += 32) {
        uint32_t word = *w;
        for (int i = 0; i < fields && n + i < per_lane; ++i) {
            int a = int32_t(word << (32 - bits * (i + 1))) >> (32 - bits), byte = int8_t(a);
            low[32 * (n + i)] = int8_t(byte);
            high[32 * (n + i)] = int8_t((a - byte) >> 8);
        }
    }
}
__global__ void limb_inputs(const int32_t *x, int count, int8_t *planes) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    uint32_t v = uint32_t(x[i]) ^ 0x00808080u;
#pragma unroll
    for (int b = 0; b < 4; ++b)
        planes[size_t(b) * count + i] = int8_t(v >> (8 * b));
}
// dots is the (2*rows) x (4*padded) GEMM output: column b*padded + t, rows a*rows + r.
__global__ void limb_combine(const int32_t *dots, const int32_t *row_sum, int rows, int padded, int batch,
                             unsigned fraction, int32_t *out) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * batch)
        return;
    const int r = i % rows, t = i / rows;
    long long sum = (long long)row_sum[r] * 0x808080;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t *column = dots + size_t(b * padded + t) * (2 * rows);
        sum += (column[r] + column[rows + r] * 256LL) * (1LL << (8 * b));
    }
    out[i] = clamp_q16(sum >> fraction);
}
// Row sums for limb_combine; throws if a weight is too large for a signed high byte.
inline std::vector<int32_t> limb_row_sums(const int16_t *w, int rows, int k) {
    if (uint64_t(k) * 128 * 128 > INT32_MAX)
        throw std::runtime_error("INT32 limb dot may overflow");
    std::vector<int32_t> sums(rows);
    for (int r = 0; r < rows; ++r) {
        long long sum = 0;
        for (int j = 0; j < k; ++j) {
            int value = w[size_t(r) * k + j];
            if (value > 32639)
                throw std::runtime_error("a weight above 32639 does not split into two signed bytes");
            sum += value;
        }
        sums[r] = int32_t(sum);
    }
    return sums;
}
// weights: two planes of rows*k bytes. inputs: four planes of padded*k bytes. out[token * rows + row].
inline void limb_project(cublasHandle_t handle, const int8_t *weights, const int8_t *inputs, const int32_t *row_sum,
                         int rows, int k, int padded, int batch, unsigned fraction, int32_t *dots, int32_t *out) {
    const int alpha = 1, beta = 0;
    ck(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2 * rows, 4 * padded, k, &alpha, weights, CUDA_R_8I,
                                  k, (long long)2 * rows * k, inputs, CUDA_R_8I, k, (long long)4 * padded * k, &beta,
                                  dots, CUDA_R_32I, 2 * rows, (long long)8 * rows * padded, 1, CUBLAS_COMPUTE_32I,
                                  CUBLAS_GEMM_DEFAULT));
    limb_combine<<<blocks(rows * batch), 256>>>(dots, row_sum, rows, padded, batch, fraction, out);
}

// Byte limbs for the Q16.48 state. An activation is sum_{b<8} 256^b * s_b + bias, where s_b are
// the bytes of x ^ bias read as signed and bias = 0x0080808080808080. A weight is n * 2^g with a
// 16-bit n on its row's grid g; a weight that is not on the grid is kept whole in a sparse tail.
// The GEMM is taken with the tokens along its leading dimension, and the tail reads a copy of the
// activations with the tokens of one column together. A warp then recombines one row for 32
// tokens: every load is coalesced and the tail loop has the same length in every lane.
// One stacked GEMM gives the sixteen products D[a][b], and modulo 2^128, like the direct kernel,
//   w . x = 2^g * (sum_{a,b} 256^(a+b) * D[a][b] + bias * sum_j n_j) + sum_tail w_e * x_e.
// Every step is a ring operation on 128-bit words, so no range certificate is needed.
constexpr long long limb_bias = 0x0080808080808080ll;

// n = w / 2^g when w is a multiple of 2^g and n splits into two signed bytes; otherwise false.
__host__ __device__ inline bool on_grid(int64_t w, unsigned g, int64_t *n) {
    int64_t quotient = w >> g;
    *n = quotient;
    return int64_t(uint64_t(quotient) << g) == w && quotient >= -32768 && quotient <= 32639;
}

struct WideLimbRows {
    std::vector<uint8_t> grid;                      // per row
    std::vector<int64_t> sum;                       // per row: the sum of its n
    std::vector<uint32_t> tail_offset, tail_column; // rows + 1 offsets; one column per tail weight
    std::vector<int64_t> tail_value;
};
// Each row takes the grid that holds the most of its weights; the others go to the tail.
inline WideLimbRows wide_limb_rows(const int64_t *w, int rows, int k) {
    if (uint64_t(k) * 128 * 128 > INT32_MAX)
        throw std::runtime_error("INT32 limb dot may overflow");
    WideLimbRows m;
    m.grid.resize(rows);
    m.sum.resize(rows);
    m.tail_offset.resize(size_t(rows) + 1);
    for (int r = 0; r < rows; ++r) {
        const int64_t *row = w + size_t(r) * k;
        int change[66]{}; // a weight is on every grid from its lowest fitting one to its trailing zeros
        for (int j = 0; j < k; ++j) {
            int64_t value = row[j], n;
            if (!value)
                continue;
            uint64_t magnitude = value < 0 ? uint64_t(0) - uint64_t(value) : uint64_t(value);
            int zeros = __builtin_ctzll(magnitude), lowest = std::max(0, 64 - __builtin_clzll(magnitude) - 16);
            while (lowest <= zeros && !on_grid(value, unsigned(lowest), &n))
                ++lowest; // the quotient is still too large for two bytes
            if (lowest <= zeros) {
                ++change[lowest];
                --change[zeros + 1];
            }
        }
        int best = 0, held = 0, most = -1;
        for (int g = 0; g < 64; ++g) {
            held += change[g];
            if (held > most) {
                most = held;
                best = g;
            }
        }
        m.grid[r] = uint8_t(best);
        m.tail_offset[r] = uint32_t(m.tail_value.size());
        int64_t sum = 0;
        for (int j = 0; j < k; ++j) {
            int64_t n;
            if (on_grid(row[j], unsigned(best), &n)) {
                sum += n;
            } else {
                m.tail_column.push_back(uint32_t(j));
                m.tail_value.push_back(row[j]);
            }
        }
        m.sum[r] = sum;
    }
    if (m.tail_value.size() > UINT32_MAX)
        throw std::runtime_error("too many tail weights");
    m.tail_offset[rows] = uint32_t(m.tail_value.size());
    return m;
}

// The two byte planes of a matrix on its rows' grids; a tail weight contributes zero here.
template <class Storage>
__global__ void limb_weights_wide(const Storage *w, const uint8_t *grid, int rows, int k, int8_t *planes) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * k)
        return;
    int64_t n;
    if (!on_grid(wide_weight(w[i]), grid[i / k], &n))
        n = 0;
    int low = int8_t(n);
    planes[i] = int8_t(low);
    planes[size_t(rows) * k + i] = int8_t((n - low) >> 8);
}
// Eight byte planes of x[token * k + column], and transposed[column * padded + token] for the tail
// (null when the weights have no tail).
__global__ void limb_inputs_wide(const int64_t *x, int k, int padded, int8_t *planes, int64_t *transposed) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int count = k * padded;
    if (i >= count)
        return;
    if (transposed)
        transposed[size_t(i % k) * padded + i / k] = x[i];
    uint64_t v = uint64_t(x[i]) ^ uint64_t(limb_bias);
#pragma unroll
    for (int b = 0; b < 8; ++b)
        planes[size_t(b) * count + i] = int8_t(v >> (8 * b));
}
__device__ __forceinline__ Words shift_left(Words a, unsigned bits) { // bits < 64
    return bits ? Words{a.lo << bits, (a.hi << bits) | (a.lo >> (64 - bits))} : a;
}
__device__ __forceinline__ Words product128(long long a, long long b) {
    return {uint64_t(a) * uint64_t(b), uint64_t(__mul64hi(a, b))};
}
// dots is the (8*padded) x (2*rows) GEMM output: column a*rows + r, rows b*padded + t.
// A warp takes one row and 32 tokens, one token per lane.
// grid and the tail are null for int16 weights, which are their own plane.
__global__ void limb_combine_wide(const int32_t *dots, const int64_t *row_sum, const uint8_t *grid,
                                  const uint32_t *tail_offset, const uint32_t *tail_column, const int64_t *tail_value,
                                  const int64_t *transposed, int rows, int padded, int batch, unsigned fraction,
                                  int64_t *out) {
    const int thread = int(blockIdx.x) * blockDim.x + threadIdx.x, warp = thread / 32, lane = thread % 32;
    const int groups = (padded + 31) / 32, r = warp / groups, t = warp % groups * 32 + lane;
    if (r >= rows || t >= batch)
        return;
    const int32_t *low = dots + size_t(r) * (8 * padded) + t, *high = dots + size_t(rows + r) * (8 * padded) + t;
    Words sum = product128(limb_bias, row_sum[r]);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        long long v = low[b * padded] + high[b * padded] * 256LL;
        sum = add(sum, shift_left(Words{uint64_t(v), v < 0 ? ~uint64_t(0) : uint64_t(0)}, 8 * b));
    }
    if (grid)
        sum = shift_left(sum, grid[r]);
    if (tail_value)
        for (uint32_t e = tail_offset[r], end = tail_offset[r + 1]; e < end; ++e)
            sum = add(sum, product128(tail_value[e], transposed[size_t(tail_column[e]) * padded + t]));
    out[size_t(t) * rows + r] = int64_t(shifted_low(sum, fraction));
}
struct WideLimbs { // device pointers of one matrix; grid and the tail may be null
    const int64_t *row_sum;
    const uint8_t *grid;
    const uint32_t *tail_offset, *tail_column;
    const int64_t *tail_value;
};
// weights: two planes of rows*k bytes. inputs and transposed: from limb_inputs_wide. out[token * rows + row].
inline void limb_project_wide(cublasHandle_t handle, const int8_t *weights, const int8_t *inputs, WideLimbs m,
                              const int64_t *transposed, int rows, int k, int padded, int batch, unsigned fraction,
                              int32_t *dots, int64_t *out) {
    const int alpha = 1, beta = 0;
    ck(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 8 * padded, 2 * rows, k, &alpha, inputs, CUDA_R_8I,
                                  k, (long long)8 * padded * k, weights, CUDA_R_8I, k, (long long)2 * rows * k, &beta,
                                  dots, CUDA_R_32I, 8 * padded, (long long)16 * rows * padded, 1, CUBLAS_COMPUTE_32I,
                                  CUBLAS_GEMM_DEFAULT));
    limb_combine_wide<<<blocks(rows * ((padded + 31) / 32) * 32), 256>>>(
        dots, m.row_sum, m.grid, m.tail_offset, m.tail_column, m.tail_value, transposed, rows, padded, batch, fraction, out);
}
