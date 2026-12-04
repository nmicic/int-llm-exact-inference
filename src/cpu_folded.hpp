#pragma once
#include "cpu_dot.hpp"
#include "spike.hpp"
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
#include <immintrin.h>
#define CRT_VNNI 1
#endif

namespace folded {
using namespace crt;

struct FoldC {
    uint32_t m, magic, inv, neg, half;
    uint32_t c[8];                       // 2^(16k) mod m
    u128 prefix;
};

// exact for t < 2^24, m <= 256, magic = floor(2^32/m)+1 (see gpu_folded.cuh for the bound)
static inline uint32_t reduce24(uint32_t t, uint32_t m, uint32_t magic) {
    return t - uint32_t((uint64_t(t) * magic) >> 32) * m;
}

static std::vector<FoldC> make_fold(const Plan &p) {
    std::vector<FoldC> out;
    for (auto &ch : p.channels) {
        FoldC f{};
        f.m = ch.m; f.magic = uint32_t((uint64_t(1) << 32) / ch.m + 1); f.inv = ch.inverse; f.half = (ch.m + 1) / 2;
        f.c[0] = 1 % ch.m;
        for (int k = 1; k < 8; ++k) f.c[k] = (f.c[k - 1] * (65536u % ch.m)) % ch.m;
        if (f.c[4] % ch.m != ch.radix64) throw std::runtime_error("radix table disagrees with the plan");
        f.neg = (ch.m - ch.radix64) % ch.m;
        f.prefix = (u128(ch.prefix.hi) << 64) | ch.prefix.lo;
        out.push_back(f);
    }
    return out;
}

// residues of (src >> shift) for one modulus; `flip` stores the value biased by +128 (x86 unsigned operand)
static void encode_plane(const int64_t *src, size_t n, unsigned shift, const FoldC &f, int8_t *out, bool flip) {
    const uint32_t m = f.m, c1 = f.c[1], c2 = f.c[2], c3 = f.c[3], neg = f.neg, magic = f.magic, half = f.half;
    const uint8_t bias = flip ? 0x80 : 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t v = src[i] >> shift;
        uint64_t u = uint64_t(v);
        uint32_t t = uint32_t(u & 0xffff) + uint32_t((u >> 16) & 0xffff) * c1 + uint32_t((u >> 32) & 0xffff) * c2
                   + uint32_t(u >> 48) * c3 + (v < 0 ? neg : 0u);
        t = (t >> 16) * c1 + (t & 0xffff);
        uint32_t r = reduce24(t, m, magic);
        out[i] = int8_t(uint8_t(int32_t(r) - (r >= half ? int32_t(m) : 0)) ^ bias);
    }
}

static inline u128 join_fold(u128 r, int32_t d, const FoldC &f) {
    uint64_t lo = uint64_t(r), hi = uint64_t(r >> 64);
    uint32_t t = uint32_t(lo & 0xffff) + uint32_t((lo >> 16) & 0xffff) * f.c[1] + uint32_t((lo >> 32) & 0xffff) * f.c[2]
               + uint32_t(lo >> 48) * f.c[3] + uint32_t(hi & 0xffff) * f.c[4] + uint32_t((hi >> 16) & 0xffff) * f.c[5]
               + uint32_t((hi >> 32) & 0xffff) * f.c[6] + uint32_t(hi >> 48) * f.c[7];
    t = (t >> 16) * f.c[1] + (t & 0xffff);
    uint32_t local = reduce24(t, f.m, f.magic);
    uint32_t a = d < 0 ? 0u - uint32_t(d) : uint32_t(d);
    a = (a >> 16) * f.c[1] + (a & 0xffff);
    uint32_t ra = reduce24(a, f.m, f.magic);
    uint32_t residue = d < 0 ? (ra ? f.m - ra : 0u) : ra;
    uint32_t digit = reduce24((residue + f.m - local) * f.inv, f.m, f.magic);
    return r + f.prefix * digit;
}

// ---- four weight rows against one activation row
#if defined(CRT_DOTPROD)
static const char *kernel_name = "NEON SDOT, 4 rows x 2 tokens (8 accumulators), 64-byte aligned planes";
static const bool biased_weights = false;
static inline void dot4(const int8_t *w, const int8_t *x, int k, int32_t, int32_t out[4]) {
    const int8_t *w0 = w, *w1 = w + k, *w2 = w + 2 * k, *w3 = w + 3 * k;
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int j = 0;
    for (; j + 31 < k; j += 32) {
        int8x16_t xa = vld1q_s8(x + j), xb = vld1q_s8(x + j + 16);
        a0 = vdotq_s32(a0, vld1q_s8(w0 + j), xa); b0 = vdotq_s32(b0, vld1q_s8(w0 + j + 16), xb);
        a1 = vdotq_s32(a1, vld1q_s8(w1 + j), xa); b1 = vdotq_s32(b1, vld1q_s8(w1 + j + 16), xb);
        a2 = vdotq_s32(a2, vld1q_s8(w2 + j), xa); b2 = vdotq_s32(b2, vld1q_s8(w2 + j + 16), xb);
        a3 = vdotq_s32(a3, vld1q_s8(w3 + j), xa); b3 = vdotq_s32(b3, vld1q_s8(w3 + j + 16), xb);
    }
    out[0] = vaddvq_s32(vaddq_s32(a0, b0)); out[1] = vaddvq_s32(vaddq_s32(a1, b1));
    out[2] = vaddvq_s32(vaddq_s32(a2, b2)); out[3] = vaddvq_s32(vaddq_s32(a3, b3));
    for (; j < k; ++j) {
        out[0] += int32_t(w0[j]) * x[j]; out[1] += int32_t(w1[j]) * x[j];
        out[2] += int32_t(w2[j]) * x[j]; out[3] += int32_t(w3[j]) * x[j];
    }
}
// four weight rows against TWO activation rows: 6 loads feed 8 SDOTs
static inline void dot4x2(const int8_t *w, const int8_t *xa, const int8_t *xb, int k, int32_t, int32_t, int32_t oa[4], int32_t ob[4]) {
    const int8_t *w0 = w, *w1 = w + k, *w2 = w + 2 * k, *w3 = w + 3 * k;
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int j = 0;
    for (; j + 15 < k; j += 16) {
        int8x16_t va = vld1q_s8(xa + j), vb = vld1q_s8(xb + j);
        int8x16_t r0 = vld1q_s8(w0 + j), r1 = vld1q_s8(w1 + j), r2 = vld1q_s8(w2 + j), r3 = vld1q_s8(w3 + j);
        a0 = vdotq_s32(a0, r0, va); b0 = vdotq_s32(b0, r0, vb);
        a1 = vdotq_s32(a1, r1, va); b1 = vdotq_s32(b1, r1, vb);
        a2 = vdotq_s32(a2, r2, va); b2 = vdotq_s32(b2, r2, vb);
        a3 = vdotq_s32(a3, r3, va); b3 = vdotq_s32(b3, r3, vb);
    }
    oa[0] = vaddvq_s32(a0); oa[1] = vaddvq_s32(a1); oa[2] = vaddvq_s32(a2); oa[3] = vaddvq_s32(a3);
    ob[0] = vaddvq_s32(b0); ob[1] = vaddvq_s32(b1); ob[2] = vaddvq_s32(b2); ob[3] = vaddvq_s32(b3);
    for (; j < k; ++j) {
        oa[0] += int32_t(w0[j]) * xa[j]; oa[1] += int32_t(w1[j]) * xa[j]; oa[2] += int32_t(w2[j]) * xa[j]; oa[3] += int32_t(w3[j]) * xa[j];
        ob[0] += int32_t(w0[j]) * xb[j]; ob[1] += int32_t(w1[j]) * xb[j]; ob[2] += int32_t(w2[j]) * xb[j]; ob[3] += int32_t(w3[j]) * xb[j];
    }
}
#elif defined(CRT_VNNI)
// vpdpbusd multiplies UNSIGNED bytes by signed bytes. Weights are stored as w+128 (0..255) and
// sum_j w_j x_j = sum_j (w_j+128) x_j - 128 * sum_j x_j ; each 4-term group is at most 4*255*128 < 2^31.
static const char *kernel_name = "AVX-512 VNNI vpdpbusd, 4 rows x 2 tokens (8 accumulators), biased weights, 64-byte aligned planes";
static const bool biased_weights = true;
static inline void dot4(const int8_t *w, const int8_t *x, int k, int32_t sumx, int32_t out[4]) {
    const int8_t *w0 = w, *w1 = w + k, *w2 = w + 2 * k, *w3 = w + 3 * k;
    __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int j = 0;
    for (; j + 127 < k; j += 128) {
        __m512i xa = _mm512_loadu_si512(x + j), xb = _mm512_loadu_si512(x + j + 64);
        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(w0 + j), xa); b0 = _mm512_dpbusd_epi32(b0, _mm512_loadu_si512(w0 + j + 64), xb);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(w1 + j), xa); b1 = _mm512_dpbusd_epi32(b1, _mm512_loadu_si512(w1 + j + 64), xb);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(w2 + j), xa); b2 = _mm512_dpbusd_epi32(b2, _mm512_loadu_si512(w2 + j + 64), xb);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(w3 + j), xa); b3 = _mm512_dpbusd_epi32(b3, _mm512_loadu_si512(w3 + j + 64), xb);
    }
    out[0] = _mm512_reduce_add_epi32(_mm512_add_epi32(a0, b0)); out[1] = _mm512_reduce_add_epi32(_mm512_add_epi32(a1, b1));
    out[2] = _mm512_reduce_add_epi32(_mm512_add_epi32(a2, b2)); out[3] = _mm512_reduce_add_epi32(_mm512_add_epi32(a3, b3));
    for (; j < k; ++j) {
        out[0] += int32_t(uint8_t(w0[j])) * x[j]; out[1] += int32_t(uint8_t(w1[j])) * x[j];
        out[2] += int32_t(uint8_t(w2[j])) * x[j]; out[3] += int32_t(uint8_t(w3[j])) * x[j];
    }
    for (int r = 0; r < 4; ++r) out[r] -= 128 * sumx;
}
static inline void dot4x2(const int8_t *w, const int8_t *xa, const int8_t *xb, int k, int32_t suma, int32_t sumb, int32_t oa[4], int32_t ob[4]) {
    const int8_t *w0 = w, *w1 = w + k, *w2 = w + 2 * k, *w3 = w + 3 * k;
    __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int j = 0;
    for (; j + 63 < k; j += 64) {
        __m512i va = _mm512_loadu_si512(xa + j), vb = _mm512_loadu_si512(xb + j);
        __m512i r0 = _mm512_loadu_si512(w0 + j), r1 = _mm512_loadu_si512(w1 + j), r2 = _mm512_loadu_si512(w2 + j), r3 = _mm512_loadu_si512(w3 + j);
        a0 = _mm512_dpbusd_epi32(a0, r0, va); b0 = _mm512_dpbusd_epi32(b0, r0, vb);
        a1 = _mm512_dpbusd_epi32(a1, r1, va); b1 = _mm512_dpbusd_epi32(b1, r1, vb);
        a2 = _mm512_dpbusd_epi32(a2, r2, va); b2 = _mm512_dpbusd_epi32(b2, r2, vb);
        a3 = _mm512_dpbusd_epi32(a3, r3, va); b3 = _mm512_dpbusd_epi32(b3, r3, vb);
    }
    oa[0] = _mm512_reduce_add_epi32(a0); oa[1] = _mm512_reduce_add_epi32(a1); oa[2] = _mm512_reduce_add_epi32(a2); oa[3] = _mm512_reduce_add_epi32(a3);
    ob[0] = _mm512_reduce_add_epi32(b0); ob[1] = _mm512_reduce_add_epi32(b1); ob[2] = _mm512_reduce_add_epi32(b2); ob[3] = _mm512_reduce_add_epi32(b3);
    for (; j < k; ++j) {
        oa[0] += int32_t(uint8_t(w0[j])) * xa[j]; oa[1] += int32_t(uint8_t(w1[j])) * xa[j]; oa[2] += int32_t(uint8_t(w2[j])) * xa[j]; oa[3] += int32_t(uint8_t(w3[j])) * xa[j];
        ob[0] += int32_t(uint8_t(w0[j])) * xb[j]; ob[1] += int32_t(uint8_t(w1[j])) * xb[j]; ob[2] += int32_t(uint8_t(w2[j])) * xb[j]; ob[3] += int32_t(uint8_t(w3[j])) * xb[j];
    }
    for (int r = 0; r < 4; ++r) { oa[r] -= 128 * suma; ob[r] -= 128 * sumb; }
}
#else
static const char *kernel_name = "portable 4-row loop";
static const bool biased_weights = false;
static inline void dot4(const int8_t *w, const int8_t *x, int k, int32_t, int32_t out[4]) {
    for (int r = 0; r < 4; ++r) {
        int32_t s = 0;
        for (int j = 0; j < k; ++j) s += int32_t(w[r * k + j]) * int32_t(x[j]);
        out[r] = s;
    }
}
static inline void dot4x2(const int8_t *w, const int8_t *xa, const int8_t *xb, int k, int32_t, int32_t, int32_t oa[4], int32_t ob[4]) {
    dot4(w, xa, k, 0, oa); dot4(w, xb, k, 0, ob);
}
#endif
} // namespace folded
