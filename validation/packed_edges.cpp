// Adversarial self-test of inference/packed_dot.hpp against signed-128 arithmetic.
//
// It covers every field width, weights and activations at their signed limits,
// every token grouping, both limb kernels and the int64 fallback. Each packed
// row is also unpacked and compared with its source by the scalar reader and
// the AVX-512 reader. Exit status 0 means every value matched and every kernel
// was exercised.
#include "packed_dot.hpp"
#include <cstdio>
#include <random>
#include <vector>

using i128 = __int128;
static std::mt19937_64 rng(20261204);

static int64_t uniform(int64_t low, int64_t high) {
    return std::uniform_int_distribution<int64_t>(low, high)(rng);
}

// Weight modes 1..16 draw each row from the full b-bit range with both ends
// present. Mode 17 gives every row its own width, 18 is all INT16_MIN and 19
// all INT16_MAX.
static std::vector<int16_t> weights(int mode, int rows, int k) {
    std::vector<int16_t> w(size_t(rows) * k);
    for (int r = 0; r < rows; ++r) {
        int16_t *row = w.data() + size_t(r) * k;
        int bits = mode <= 16 ? mode : mode == 17 ? int(uniform(1, 16)) : 16;
        int64_t low = -(int64_t(1) << (bits - 1)), high = (int64_t(1) << (bits - 1)) - 1;
        for (int j = 0; j < k; ++j)
            row[j] = int16_t(mode == 18 ? INT16_MIN : mode == 19 ? INT16_MAX : uniform(low, high));
        if (mode <= 17) {
            row[uniform(0, k - 1)] = int16_t(high);
            row[uniform(0, k - 1)] = int16_t(low);
        }
    }
    return w;
}

// Activation modes 0..7 bound |x| by a power of two; the rest sit at the limits.
static const int magnitude_bits[] = {4, 12, 18, 22, 24, 27, 30, 31};
static const int activation_modes = 14;
static std::vector<int32_t> activations(int mode, int tokens, int k) {
    std::vector<int32_t> x(size_t(tokens) * k);
    const int64_t narrow = INT64_C(0x7FFF7FFF); // largest value whose high limb fits int16
    for (auto &v : x) {
        if (mode < 8) {
            int64_t top = (int64_t(1) << magnitude_bits[mode]) - 1;
            v = int32_t(uniform(-top, top));
        } else if (mode == 8) v = int32_t(uniform(INT32_MIN, INT32_MAX));
        else if (mode == 9) v = INT32_MAX;
        else if (mode == 10) v = INT32_MIN;
        else if (mode == 11) v = int32_t(uniform(0, 1) ? narrow : -narrow);
        else if (mode == 12) v = int32_t(narrow);
        else v = int32_t(uniform(0, 1) ? INT32_MAX : INT32_MIN);
    }
    return x;
}

int main() {
    const int shapes[][2] = {{48, 2048}, {35, 64}, {16, 5632}, {21, 96}};
    const int token_counts[] = {1, 2, 3, 5, 12, 13, 25, 1};
    const unsigned fractions[] = {12, 11, 0, 16, 31};
    long projections = 0, values = 0, mismatches = 0, unpacked = 0, turn = 0;
    for (auto &shape : shapes) {
        int rows = shape[0], k = shape[1];
        for (int mode = 1; mode <= 19; ++mode) {
            std::vector<int16_t> w = weights(mode, rows, k);
            for (int plain = 0; plain < 2; ++plain) {
                unsigned fraction = fractions[turn % 5];
                packed::Matrix m = packed::pack(w.data(), rows, k, fraction, plain);
                std::vector<int16_t> row(k);
                for (int r = 0; r < rows; ++r) {
                    packed::unpack_row(m, r, row.data());
                    if (!std::equal(row.begin(), row.end(), w.begin() + size_t(r) * k))
                        ++mismatches;
#ifdef PACKED_DOT_AVX512
                    const uint8_t *p = m.bits + m.offset[r];
                    for (int b = 0; b < k / 32; ++b, p += 4 * m.width[r]) {
                        alignas(64) int16_t block[32];
                        _mm512_store_si512(block, packed::unpack32(packed::unpack_for(m.width[r]), p));
                        if (!std::equal(block, block + 32, w.begin() + size_t(r) * k + 32 * b))
                            ++mismatches;
                    }
#endif
                    ++unpacked;
                }
                for (int amode = 0; amode < activation_modes; ++amode, ++turn) {
                    int tokens = token_counts[turn % 8];
                    std::vector<int32_t> x = activations(amode, tokens, k), out(size_t(tokens) * rows, 123456789);
                    packed::project(m, packed::prepare(x.data(), tokens, k), out.data());
                    ++projections;
#pragma omp parallel for schedule(static) reduction(+ : mismatches, values)
                    for (int r = 0; r < rows; ++r) {
                        for (int t = 0; t < tokens; ++t) {
                            i128 sum = 0;
                            for (int j = 0; j < k; ++j)
                                sum += i128(w[size_t(r) * k + j]) * x[size_t(t) * k + j];
                            mismatches += out[size_t(t) * rows + r] != clamp_q16(sum >> fraction);
                            ++values;
                        }
                    }
                }
            }
        }
    }
    const packed::Counters &used = packed::counters();
    std::printf("%ld projections, %ld outputs and %ld unpacked rows checked against signed-128 sums; %ld mismatches\n",
                projections, values, unpacked, mismatches);
    std::printf("kernels: one-token limb %ld, tiled limb %ld, int64 %ld\n", used.rows, used.tiles, used.plain);
#ifdef PACKED_DOT_AVX512
    bool exercised = used.rows && used.tiles && used.plain;
#else
    bool exercised = used.plain > 0;
    std::puts("AVX-512 VNNI/VBMI unavailable: only the int64 kernel was tested");
#endif
    return mismatches || !exercised;
}
