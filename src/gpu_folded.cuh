#pragma once
#include "gpu_common.cuh"

// Exact t mod m for t < 2^24 and m <= 256, with magic = floor(2^32/m)+1:
// t*magic/2^32 = t/m + t*e/(m*2^32) with 1 <= e <= m, and the excess is below 2^24/2^32 <= 1/m.
__device__ __forceinline__ uint32_t reduce24(uint32_t t, uint32_t m, uint32_t magic) {
    return t - __umulhi(t, magic) * m;
}

// Per-modulus constants, passed to the kernels by value. c[.][k] = 2^(16k) mod m.
struct Fold {
    uint32_t m[16], magic[16], inv[16], neg[16], c[16][8];
    uint64_t plo[16], phi[16];
};

// One thread per source value. Every residue comes from four 16-bit limbs:
//   t  = l0 + l1*c1 + l2*c2 + l3*c3 + [value<0]*(m - 2^64 mod m)  <= 65535*766 + 255 < 2^26
//   t' = (t>>16)*c1 + (t&0xffff)                                  <= 766*255 + 65535 < 2^18
template<class Storage>
__global__ void encode_folded(const Storage *src, int count, unsigned shift, Fold f, int passes, int8_t *planes) {
    int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    long long v = static_cast<long long>(src[i]) >> shift;
    unsigned long long u = static_cast<unsigned long long>(v);
    uint32_t l0 = uint32_t(u) & 0xffff, l1 = uint32_t(u >> 16) & 0xffff;
    uint32_t l2 = uint32_t(u >> 32) & 0xffff, l3 = uint32_t(u >> 48), negative = v < 0;
    for (int c = 0; c < passes; ++c) {
        uint32_t m = f.m[c];
        uint32_t r;
        if constexpr (sizeof(Storage) <= 4) {
            uint32_t a = negative ? 0u-uint32_t(v) : uint32_t(v);
            // 65535 + 65535*255 < 2^24, also valid for |INT32_MIN|.
            uint32_t t = (a & 0xffff) + (a >> 16)*f.c[c][1];
            r = reduce24(t, m, f.magic[c]);
            if (negative && r) r = m-r;
        } else {
            uint32_t t = l0 + l1*f.c[c][1] + l2*f.c[c][2] + l3*f.c[c][3] + negative*f.neg[c];
            t = (t >> 16)*f.c[c][1] + (t & 0xffff);
            r = reduce24(t, m, f.magic[c]);
        }
        planes[size_t(c)*count+i] = int8_t(int(r) - (r >= (m + 1) / 2 ? int(m) : 0));
    }
}

// The crt::join recurrence with the 128-bit remainder taken from eight 16-bit limbs:
//   t  = sum_k limb_k*c_k        <= 65535*(1 + 7*255) < 2^27
//   t' = (t>>16)*c1 + (t&0xffff) <= 1785*255 + 65535 < 2^19
//   |dot| <= 2^31: a' = (a>>16)*c1 + (a&0xffff) <= 32768*255 + 65535 < 2^24
template<bool OneLimb = false, class Output>
__global__ void reconstruct_folded(const int32_t *dots, int stride, Fold f, int passes,
                            Words product, unsigned shift, int count, Output *out, Words *raw, unsigned fraction = 48) {
    int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count) return;
    unsigned long long lo = 0, hi = 0;
    for (int c = 0; c < passes; ++c) {
        uint32_t m = f.m[c], magic = f.magic[c];
        uint32_t t = (uint32_t(lo) & 0xffff) + (uint32_t(lo >> 16) & 0xffff)*f.c[c][1]
                   + (uint32_t(lo >> 32) & 0xffff)*f.c[c][2] + uint32_t(lo >> 48)*f.c[c][3];
        if constexpr (!OneLimb) t += (uint32_t(hi) & 0xffff)*f.c[c][4] + (uint32_t(hi >> 16) & 0xffff)*f.c[c][5]
                   + (uint32_t(hi >> 32) & 0xffff)*f.c[c][6] + uint32_t(hi >> 48)*f.c[c][7];
        t = (t >> 16)*f.c[c][1] + (t & 0xffff);
        uint32_t local = reduce24(t, m, magic);
        int32_t d = dots[c*stride+i];
        uint32_t a = d < 0 ? 0u - uint32_t(d) : uint32_t(d);
        a = (a >> 16)*f.c[c][1] + (a & 0xffff);
        uint32_t ra = reduce24(a, m, magic);
        uint32_t residue = d < 0 ? (ra ? m - ra : 0u) : ra;
        uint32_t digit = reduce24((residue + m - local)*f.inv[c], m, magic);
        unsigned long long plo = f.plo[c], add_lo = plo*digit;
        unsigned long long sum_lo = lo + add_lo;
        if constexpr (!OneLimb)
            hi += f.phi[c]*digit + __umul64hi(plo, static_cast<unsigned long long>(digit)) + (sum_lo < lo);
        lo = sum_lo;
    }
    Words sum = restore(Words{uint64_t(lo), uint64_t(hi)}, product, shift);
    uint64_t word = shifted_low(sum, fraction);
    if constexpr (sizeof(Output) == 4) {
        int64_t signed_word = int64_t(word);
        out[i] = signed_word > INT32_MAX ? INT32_MAX : signed_word < INT32_MIN ? INT32_MIN : int32_t(signed_word);
    } else {
        out[i] = Output(word);
    }
    if (raw) raw[i] = sum;
}

static Fold make_fold(const Plan &p) {
    if (p.channels.size() > 16) throw std::runtime_error("more than 16 INT8 passes");
    Fold f{};
    for (size_t c = 0; c < p.channels.size(); ++c) {
        uint32_t m = p.channels[c].m;
        f.m[c] = m;
        f.magic[c] = uint32_t((uint64_t(1) << 32) / m + 1);
        f.inv[c] = p.channels[c].inverse;
        f.c[c][0] = 1 % m;
        for (int k = 1; k < 8; ++k) f.c[c][k] = (f.c[c][k-1] * (65536u % m)) % m;
        f.neg[c] = (m - f.c[c][4]) % m;
        f.plo[c] = p.channels[c].prefix.lo;
        f.phi[c] = p.channels[c].prefix.hi;
    }
    return f;
}
