#pragma once
// Exact projections for int16 weights and a Q16.16 state.
//
// Every output is clamp_q16((sum_j w[j] * x[j]) >> fraction): the integer that
// q16_reference.cpp and direct_q16 (width.cuh) produce. Only the traversal differs.
//
//   * A row is stored at its own field width, the fewest bits that hold its
//     weights, so a decode step reads fewer weight bytes.
//   * An int32 activation is split into two signed limbs, x = high * 2^s + low.
//     Each limb dot then fits VPDPWSSD's int32 lanes for a bounded number of
//     steps. The bound follows from the row's largest |weight| and the largest
//     |limb|; lanes are widened to int64 before it can be exceeded.
//   * A prompt is projected sixteen rows at a time, so the weights are read
//     once for all tokens.
//
// Inputs the limb kernels cannot certify use the plain int64 loop instead.
#include "q16_scale.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define PACKED_DOT_AVX512 1
#endif
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "packed rows are read as little-endian words"
#endif

namespace packed {

struct Release {
    void operator()(void *p) const { std::free(p); }
};
template <class T> using Owned = std::unique_ptr<T, Release>;
template <class T> inline Owned<T> aligned(size_t count, size_t alignment = 64) {
    void *p = nullptr;
    if (posix_memalign(&p, alignment, count ? count * sizeof(T) : alignment))
        throw std::bad_alloc();
    return Owned<T>(static_cast<T *>(p));
}

// Calls served by each kernel, for tests that must prove a path was exercised.
struct Counters {
    long rows = 0, tiles = 0, plain = 0;
};
inline Counters &counters() {
    static Counters totals;
    return totals;
}

struct Matrix {
    int rows = 0, k = 0;
    unsigned fraction = 0;
    std::vector<size_t> offset;   // byte offset of each row; offset[rows] is the total
    std::vector<uint8_t> width;   // bits per weight in the row: 1..14 or 16
    std::vector<int32_t> largest; // largest |weight| in the row
    const uint8_t *bits = nullptr; // fields in row order, least significant bit first
    Owned<uint8_t> storage;       // set when the matrix owns its bits
    size_t bytes() const { return offset.back(); }
};

// Two's-complement bits for [low, high]. A 15-bit field is stored as 16: its
// 16-bit windows would not fit one 64-bit shift lane.
inline int field_width(int low, int high) {
    int bits = 1;
    while (low < -(1 << (bits - 1)) || high >= (1 << (bits - 1)))
        ++bits;
    return bits == 15 ? 16 : bits;
}

// Row widths and offsets. plain = true keeps every row as int16, which is the
// unpacked control.
inline Matrix layout(const int16_t *w, int rows, int k, unsigned fraction, bool plain = false) {
    if (rows <= 0 || k <= 0 || k % 32 || k > 65536 || fraction > 31)
        throw std::runtime_error("unsupported packed matrix shape");
    Matrix m;
    m.rows = rows;
    m.k = k;
    m.fraction = fraction;
    m.offset.assign(rows + 1, 0);
    m.width.resize(rows);
    m.largest.resize(rows);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const int16_t *row = w + size_t(r) * k;
        auto range = std::minmax_element(row, row + k);
        m.width[r] = uint8_t(plain ? 16 : field_width(*range.first, *range.second));
        m.largest[r] = std::max(-int32_t(*range.first), int32_t(*range.second));
    }
    for (int r = 0; r < rows; ++r)
        m.offset[r + 1] = m.offset[r] + size_t(k / 8) * m.width[r];
    return m;
}

// Writes the rows to out. The kernels load whole vectors and words past a row's
// end, so 64 readable bytes must follow the m.bytes() written here.
inline void fill(Matrix &m, const int16_t *w, uint8_t *storage) {
    m.bits = storage;
    const int rows = m.rows, k = m.k;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const int16_t *row = w + size_t(r) * k;
        uint8_t *out = storage + m.offset[r];
        int bits = m.width[r];
        if (bits == 16) {
            std::memcpy(out, row, size_t(k) * 2);
            continue;
        }
        uint64_t word = 0;
        uint32_t mask = (uint32_t(1) << bits) - 1;
        int held = 0;
        for (int j = 0; j < k; ++j) {
            word |= uint64_t(uint16_t(row[j]) & mask) << held;
            for (held += bits; held >= 8; held -= 8, word >>= 8)
                *out++ = uint8_t(word);
        }
    }
}

inline Matrix pack(const int16_t *w, int rows, int k, unsigned fraction, bool plain = false) {
    Matrix m = layout(w, rows, k, fraction, plain);
    m.storage = aligned<uint8_t>(m.bytes() + 64);
    std::memset(m.storage.get() + m.bytes(), 0, 64);
    fill(m, w, m.storage.get());
    return m;
}

inline void unpack_row(const Matrix &m, int row, int16_t *out) {
    const uint8_t *p = m.bits + m.offset[row];
    int bits = m.width[row];
    if (bits == 16) {
        std::memcpy(out, p, size_t(m.k) * 2);
        return;
    }
    for (int j = 0; j < m.k; ++j) {
        size_t bit = size_t(j) * bits;
        uint32_t word;
        std::memcpy(&word, p + (bit >> 3), 4);
        out[j] = int16_t(int32_t(word << (32 - bits - int(bit & 7))) >> (32 - bits));
    }
}

const int group_tokens = 4; // tokens per pass over a tile; eight accumulators stay in registers

// One projection input, shared by the matrices that read it.
struct Input {
    const int32_t *x = nullptr; // [token][k]
    int tokens = 0, k = 0;
    int split = 16;             // x = high * 2^split + low, low in [-2^(split-1), 2^(split-1))
    int32_t limb = 0;           // largest |limb|
    bool narrow = false;        // both limbs fit int16, so the limb kernels apply
    std::vector<int16_t> limbs; // one token: low[k], then high[k]
    // Several tokens, in groups of four: [group][k/2][8] int16 pairs (even column |
    // odd column << 16). Entry 2*t is token t's low limb and 2*t+1 its high limb.
    // A short last group is padded with zero tokens.
    std::vector<int32_t> pairs;
};

inline Input prepare(const int32_t *x, int tokens, int k) {
    Input in;
    in.x = x;
    in.tokens = tokens;
    in.k = k;
#ifdef PACKED_DOT_AVX512
    if (k % 32)
        return in;
    int64_t largest = 0;
#pragma omp parallel for schedule(static) reduction(max : largest) if (tokens > 1)
    for (int t = 0; t < tokens; ++t) {
        const int32_t *row = x + size_t(t) * k;
        int32_t low = 0, high = 0;
        for (int j = 0; j < k; ++j) {
            low = std::min(low, row[j]);
            high = std::max(high, row[j]);
        }
        largest = std::max(largest, std::max<int64_t>(-int64_t(low), high));
    }
    int bits = 0;
    while (bits < 32 && (int64_t(1) << bits) <= largest)
        ++bits;
    // Balance the limbs: each takes about half of the activation's bits.
    in.split = std::clamp((bits + 2) / 2, 1, 16);
    const int64_t half = int64_t(1) << (in.split - 1), mask = 2 * half - 1;
    const int split = in.split;
    auto low = [=](int32_t v) { return ((int64_t(v) + half) & mask) - half; };
    auto high = [=](int32_t v) { return (int64_t(v) - low(v)) >> split; };
    int64_t top = (largest + half) >> split; // bounds |high| for every element
    if (top > INT16_MAX)
        return in;                           // only when split is 16 and x >= 2^31 - 2^15
    in.narrow = true;
    in.limb = int32_t(std::max(half, top));
    auto pair = [](int64_t even, int64_t odd) {
        return int32_t(uint32_t(uint16_t(even)) | uint32_t(uint16_t(odd)) << 16);
    };
    if (tokens == 1) {
        in.limbs.resize(size_t(2) * k);
        for (int j = 0; j < k; ++j) {
            in.limbs[j] = int16_t(low(x[j]));
            in.limbs[k + j] = int16_t(high(x[j]));
        }
        return in;
    }
    const int groups = (tokens + group_tokens - 1) / group_tokens;
    const size_t group_size = size_t(k / 2) * 2 * group_tokens;
    in.pairs.assign(groups * group_size, 0);
#pragma omp parallel for schedule(static)
    for (int g = 0; g < groups; ++g) {
        const int size = std::min(group_tokens, tokens - g * group_tokens);
        const int32_t *rows = x + size_t(g) * group_tokens * k;
        int32_t *out = in.pairs.data() + g * group_size;
        for (int p = 0; p < k / 2; ++p, out += 2 * group_tokens) {
            for (int t = 0; t < size; ++t) {
                const int32_t *v = rows + size_t(t) * k + 2 * p;
                out[2 * t] = pair(low(v[0]), low(v[1]));
                out[2 * t + 1] = pair(high(v[0]), high(v[1]));
            }
        }
    }
#endif
    return in;
}

inline int32_t plain_dot(const int16_t *w, const int32_t *x, int k, unsigned fraction) {
    int64_t sum = 0; // |sum| < 65536 * 2^15 * 2^31 = 2^62
    for (int j = 0; j < k; ++j)
        sum += int64_t(w[j]) * x[j];
    return clamp_q16(sum >> fraction);
}

// Rows [first, last) for every token with the int64 loop. Exact for any input.
inline void plain_rows(const Matrix &m, const Input &in, int32_t *out, int first, int last, int16_t *row) {
    for (int r = first; r < last; ++r) {
        unpack_row(m, r, row);
        for (int t = 0; t < in.tokens; ++t)
            out[size_t(t) * m.rows + r] = plain_dot(row, in.x + size_t(t) * m.k, m.k, m.fraction);
    }
}

inline void project_plain(const Matrix &m, const Input &in, int32_t *out) {
    ++counters().plain;
#pragma omp parallel
    {
        std::vector<int16_t> row(m.k);
#pragma omp for schedule(static)
        for (int r = 0; r < m.rows; ++r)
            plain_rows(m, in, out, r, r + 1, row.data());
    }
}

#ifdef PACKED_DOT_AVX512
// VPERMB brings the bytes that hold four fields into each 64-bit lane and
// VPMULTISHIFTQB takes a 16-bit window per field with the field in its top bits.
// The arithmetic shift then drops the bits below it and extends the sign.
struct Unpack {
    __m512i index, control;
    __m128i shift;
};
inline const Unpack &unpack_for(int bits) {
    static const struct Table {
        Unpack entry[17];
        Table() {
            for (int b = 1; b <= 16; ++b) {
                alignas(64) uint8_t index[64], control[64];
                for (int lane = 0; lane < 8; ++lane) {
                    int first = 4 * lane * b + b - 16; // bit where the lane's first window starts
                    int base = first >= 0 ? first / 8 : -((7 - first) / 8);
                    for (int byte = 0; byte < 8; ++byte)
                        index[8 * lane + byte] = uint8_t(std::max(base + byte, 0));
                    for (int field = 0; field < 4; ++field) {
                        int at = first + field * b - 8 * base;
                        control[8 * lane + 2 * field] = uint8_t(at & 63);
                        control[8 * lane + 2 * field + 1] = uint8_t((at + 8) & 63);
                    }
                }
                entry[b].index = _mm512_load_si512(index);
                entry[b].control = _mm512_load_si512(control);
                entry[b].shift = _mm_cvtsi32_si128(16 - b);
            }
        }
    } table;
    return table.entry[bits];
}
inline __m512i unpack32(const Unpack &u, const uint8_t *p) {
    __m512i bytes = _mm512_permutexvar_epi8(u.index, _mm512_loadu_si512(p));
    return _mm512_sra_epi16(_mm512_multishift_epi64_epi8(u.control, bytes), u.shift);
}
// Sixteen int32 lanes to eight int64 lanes.
inline __m512i widen_low(__m512i lanes) { return _mm512_cvtepi32_epi64(_mm512_castsi512_si256(lanes)); }
inline __m512i widen_high(__m512i lanes) { return _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(lanes, 1)); }

// How many VPDPWSSD steps keep an int32 lane exact. A step adds two products.
inline int exact_steps(int32_t weight, int32_t limb, int wanted) {
    int64_t step = int64_t(2) * weight * limb;
    return step ? int(std::min<int64_t>(INT32_MAX / step, wanted)) : wanted;
}

// One token: 32 weights per step straight from the packed row.
inline void project_rows(const Matrix &m, const Input &in, int32_t *out) {
    ++counters().rows;
    const int blocks = m.k / 32;
    const int16_t *low = in.limbs.data(), *high = low + m.k;
    const __m128i split = _mm_cvtsi32_si128(in.split);
#pragma omp parallel
    {
        std::vector<int16_t> row;
#pragma omp for schedule(static)
        for (int r = 0; r < m.rows; ++r) {
            int run = exact_steps(m.largest[r], in.limb, blocks);
            if (!run) {
                row.resize(m.k);
                plain_rows(m, in, out, r, r + 1, row.data());
                continue;
            }
            const uint8_t *p = m.bits + m.offset[r];
            const int bits = m.width[r], stride = 4 * bits;
            const Unpack &u = unpack_for(bits);
            __m512i total = _mm512_setzero_si512();
            for (int done = 0; done < blocks;) {
                int stop = std::min(blocks, done + run);
                __m512i a = _mm512_setzero_si512(), b = a;
                if (bits == 16) {
                    for (; done < stop; ++done, p += 64) {
                        __m512i w = _mm512_loadu_si512(p);
                        a = _mm512_dpwssd_epi32(a, w, _mm512_loadu_si512(low + 32 * done));
                        b = _mm512_dpwssd_epi32(b, w, _mm512_loadu_si512(high + 32 * done));
                    }
                } else {
                    for (; done < stop; ++done, p += stride) {
                        __m512i w = unpack32(u, p);
                        a = _mm512_dpwssd_epi32(a, w, _mm512_loadu_si512(low + 32 * done));
                        b = _mm512_dpwssd_epi32(b, w, _mm512_loadu_si512(high + 32 * done));
                    }
                }
                __m512i wide = _mm512_add_epi64(widen_low(b), widen_high(b));
                total = _mm512_add_epi64(total, _mm512_add_epi64(widen_low(a), widen_high(a)));
                total = _mm512_add_epi64(total, _mm512_sll_epi64(wide, split));
            }
            out[r] = clamp_q16(_mm512_reduce_add_epi64(total) >> m.fraction);
        }
    }
}

// in: 16 rows of 16 int32. out[c] holds element c of every row, row r in lane r.
inline void transpose16(const __m512i *in, __m512i *out) {
    __m512i t[16], u[16];
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_epi32(in[i], in[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(in[i], in[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        u[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
        u[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (int c = 0; c < 4; ++c) {
        __m512i a = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88), b = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xdd);
        __m512i d = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x88), e = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xdd);
        _mm512_store_si512(out + c, _mm512_shuffle_i32x4(a, d, 0x88));
        _mm512_store_si512(out + 4 + c, _mm512_shuffle_i32x4(b, e, 0x88));
        _mm512_store_si512(out + 8 + c, _mm512_shuffle_i32x4(a, d, 0xdd));
        _mm512_store_si512(out + 12 + c, _mm512_shuffle_i32x4(b, e, 0xdd));
    }
}

// Sixteen rows against four tokens. weights[p] holds column pair p of every
// row and x holds eight broadcast pairs per step. sums receives, for each of
// the eight accumulators, the int64 lanes of rows 0-7 and then of rows 8-15.
inline void tile_dots(const __m512i *weights, const int32_t *x, int pairs, int run, __m512i *sums) {
    for (int a = 0; a < 4 * group_tokens; ++a)
        sums[a] = _mm512_setzero_si512();
    for (int done = 0; done < pairs;) {
        int stop = std::min(pairs, done + run);
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (; done < stop; ++done, x += 8) {
            __m512i w = _mm512_load_si512(weights + done);
            a0 = _mm512_dpwssd_epi32(a0, w, _mm512_set1_epi32(x[0]));
            a1 = _mm512_dpwssd_epi32(a1, w, _mm512_set1_epi32(x[1]));
            a2 = _mm512_dpwssd_epi32(a2, w, _mm512_set1_epi32(x[2]));
            a3 = _mm512_dpwssd_epi32(a3, w, _mm512_set1_epi32(x[3]));
            a4 = _mm512_dpwssd_epi32(a4, w, _mm512_set1_epi32(x[4]));
            a5 = _mm512_dpwssd_epi32(a5, w, _mm512_set1_epi32(x[5]));
            a6 = _mm512_dpwssd_epi32(a6, w, _mm512_set1_epi32(x[6]));
            a7 = _mm512_dpwssd_epi32(a7, w, _mm512_set1_epi32(x[7]));
        }
        auto widen = [sums](int a, __m512i lanes) {
            sums[2 * a] = _mm512_add_epi64(sums[2 * a], widen_low(lanes));
            sums[2 * a + 1] = _mm512_add_epi64(sums[2 * a + 1], widen_high(lanes));
        };
        widen(0, a0), widen(1, a1), widen(2, a2), widen(3, a3);
        widen(4, a4), widen(5, a5), widen(6, a6), widen(7, a7);
    }
}

struct Scratch {
    Owned<__m512i> rows, weights;
    std::vector<int16_t> row;
    int k = 0;
    void fit(int width) {
        if (k >= width)
            return;
        k = width;
        rows = aligned<__m512i>(size_t(16) * (k / 32));
        weights = aligned<__m512i>(k / 2);
        row.resize(k);
    }
};

// Several tokens: unpack sixteen rows, turn them into column pairs, then run
// the tokens over them four at a time while they sit in cache.
inline void project_tiles(const Matrix &m, const Input &in, int32_t *out) {
    ++counters().tiles;
    const int pairs = m.k / 2, blocks = m.k / 32, tiles = m.rows / 16;
    const __m128i split = _mm_cvtsi32_si128(in.split), fraction = _mm_cvtsi32_si128(int(m.fraction));
#pragma omp parallel
    {
        static thread_local Scratch scratch;
        scratch.fit(m.k);
        __m512i *rows = scratch.rows.get(), *weights = scratch.weights.get();
        alignas(64) __m512i sums[4 * group_tokens];
#pragma omp for schedule(static) nowait
        for (int tile = 0; tile < tiles; ++tile) {
            const int r0 = 16 * tile;
            int run = exact_steps(*std::max_element(&m.largest[r0], &m.largest[r0] + 16), in.limb, pairs);
            if (!run) {
                plain_rows(m, in, out, r0, r0 + 16, scratch.row.data());
                continue;
            }
            for (int i = 0; i < 16; ++i) {
                const uint8_t *p = m.bits + m.offset[r0 + i];
                const int bits = m.width[r0 + i], stride = 4 * bits;
                const Unpack &u = unpack_for(bits);
                __m512i *row = rows + size_t(i) * blocks;
                if (bits == 16)
                    std::memcpy(row, p, size_t(m.k) * 2);
                else
                    for (int b = 0; b < blocks; ++b, p += stride)
                        _mm512_store_si512(row + b, unpack32(u, p));
            }
            for (int b = 0; b < blocks; ++b) {
                __m512i block[16];
                for (int i = 0; i < 16; ++i)
                    block[i] = rows[size_t(i) * blocks + b];
                transpose16(block, weights + 16 * b);
            }
            for (int first = 0; first < in.tokens; first += group_tokens) {
                tile_dots(weights, in.pairs.data() + size_t(first) * pairs * 2, pairs, run, sums);
                for (int t = 0; t < std::min(group_tokens, in.tokens - first); ++t) {
                    int32_t *dst = out + size_t(first + t) * m.rows + r0;
                    for (int half = 0; half < 2; ++half) {
                        __m512i sum = _mm512_add_epi64(sums[4 * t + half], _mm512_sll_epi64(sums[4 * t + 2 + half], split));
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 8 * half),
                                            _mm512_cvtsepi64_epi32(_mm512_sra_epi64(sum, fraction)));
                    }
                }
            }
        }
#pragma omp single
        plain_rows(m, in, out, 16 * tiles, m.rows, scratch.row.data());
    }
}
#endif

// out[token * rows + row]
inline void project(const Matrix &m, const Input &in, int32_t *out) {
    if (in.k != m.k)
        throw std::runtime_error("projection input has the wrong width");
#ifdef PACKED_DOT_AVX512
    if (in.narrow) {
        if (in.tokens == 1)
            project_rows(m, in, out);
        else
            project_tiles(m, in, out);
        return;
    }
#endif
    project_plain(m, in, out);
}

} // namespace packed
