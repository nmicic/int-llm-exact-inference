#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace crt {
using u128 = unsigned __int128;
using i128 = __int128;
struct Words { uint64_t lo, hi; };
static_assert(sizeof(Words) == 16);
inline Words words(u128 n) { return {uint64_t(n), uint64_t(n >> 64)}; }
inline bool operator==(Words a, Words b) { return a.lo == b.lo && a.hi == b.hi; }

struct Channel {
    Words prefix;
    uint32_t m, inverse, radix64;
};

#ifdef __CUDACC__
#define CRT_HD __host__ __device__
#else
#define CRT_HD
#endif

CRT_HD inline int8_t encode(int64_t value, unsigned shift, uint32_t m) {
    int r = int((value >> shift) % int64_t(m));
    if (r < 0) r += int(m);
    if (r >= int((m + 1) / 2)) r -= int(m);
    return int8_t(r);
}

CRT_HD inline Words add(Words a, Words b) {
    uint64_t lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + (lo < a.lo)};
}

// The Cunningham v34 crt_combine recurrence. Prefix products and their
// inverses are shared by every row and token. Each lift stays below prefix*m.
CRT_HD inline Words join(Words r, int32_t dot, Channel c) {
    uint32_t lo = uint32_t(r.lo % c.m), hi = uint32_t(r.hi % c.m);
    uint32_t local = (hi * c.radix64 + lo) % c.m;
    int residue = dot % int(c.m);
    if (residue < 0) residue += int(c.m);
    uint32_t digit = ((uint32_t(residue) + c.m - local) * c.inverse) % c.m;
#ifdef __CUDA_ARCH__
    uint64_t carry = __umul64hi(c.prefix.lo, uint64_t(digit));
#else
    uint64_t carry = uint64_t((u128(c.prefix.lo) * digit) >> 64);
#endif
    return add(r, {c.prefix.lo * digit, c.prefix.hi * digit + carry});
}

CRT_HD inline Words restore(Words r, Words product, unsigned shift) {
    Words half = {(product.lo >> 1) | (product.hi << 63), product.hi >> 1};
    if (r.hi > half.hi || (r.hi == half.hi && r.lo > half.lo)) {
        uint64_t borrow = r.lo < product.lo;
        r = {r.lo - product.lo, r.hi - product.hi - borrow};
    }
    if (shift == 0) return r;
    return {r.lo << shift, (r.hi << shift) | (r.lo >> (64 - shift))};
}

CRT_HD inline uint64_t shifted_low(Words raw, unsigned bits) {
    return bits ? (raw.lo >> bits) | (raw.hi << (64-bits)) : raw.lo;
}
CRT_HD inline uint64_t q48(Words raw) { return shifted_low(raw, 48); }
#undef CRT_HD

struct Fixture {
    int rows, k, tokens;
    std::vector<int64_t> w, x;
    std::vector<Words> raw;
    std::vector<uint64_t> oracle;
};

template<class T> inline void read_values(std::istream &in, T *out, size_t count) {
    if (!in.read(reinterpret_cast<char *>(out), std::streamsize(sizeof(T) * count)))
        throw std::runtime_error("incomplete fixture");
}

inline Fixture load_fixture(const char *path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot open fixture ") + path);
    char magic[8]; uint32_t dims[3];
    read_values(in, magic, 8);
    read_values(in, dims, 3);
    if (std::memcmp(magic, "Q48CRT01", 8) || dims[0] != 256 || dims[1] != 2048 || dims[2] != 6)
        throw std::runtime_error("expected the little-endian v1 TinyLlama K-projection fixture");
    Fixture f{int(dims[0]), int(dims[1]), int(dims[2]), {}, {}, {}, {}};
    f.w.resize(f.rows*f.k); f.x.resize(f.tokens*f.k);
    f.raw.resize(f.tokens*f.rows); f.oracle.resize(f.tokens*f.rows);
    read_values(in, f.w.data(), f.w.size());
    read_values(in, f.x.data(), f.x.size());
    read_values(in, f.raw.data(), f.raw.size());
    read_values(in, f.oracle.data(), f.oracle.size());
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing fixture data");
    return f;
}

enum class Bound { raw_max, shifted_max, shifted_l1 };
struct Plan {
    unsigned shift;
    u128 width, product;
    std::vector<Channel> channels;
};

inline uint64_t magnitude(int64_t x) {
    return x < 0 ? uint64_t(0) - uint64_t(x) : uint64_t(x);
}

inline Plan plan_for_window(unsigned shift, u128 width) {
    const u128 limit = ~u128(0);
    Plan p{shift, width, 1, {}};
    for (uint32_t m = 256; m >= 2; --m) {
        uint32_t local = uint32_t(p.product % m);
        if (std::gcd(local, m) != 1) continue;
        if (p.product > limit / m) throw std::runtime_error("CRT prefix exceeds 128 bits");
        uint32_t inverse = 1;
        while ((local * inverse) % m != 1) ++inverse;
        p.channels.push_back({words(p.product), m, inverse, uint32_t((u128(1) << 64) % m)});
        p.product *= m;
        if (p.product > p.width) return p;
    }
    throw std::runtime_error("exhausted coprime INT8 moduli");
}

inline Plan make_plan(const Fixture &f, Bound method, bool any_int64 = false) {
    if (uint64_t(f.k) * 128 * 128 > INT32_MAX)
        throw std::runtime_error("an INT8 channel could overflow INT32");
    uint64_t low_bits = 0, wmax = 0, xmax = 0;
    for (auto v : f.w) {
        low_bits |= uint64_t(v);
        wmax = std::max(wmax, magnitude(v));
    }
    for (auto v : f.x) xmax = std::max(xmax, magnitude(v));
    if (any_int64) xmax = uint64_t(1) << 63;
    unsigned shift = 0;
    if (method != Bound::raw_max && low_bits)
        shift = unsigned(__builtin_ctzll(low_bits));
    u128 weight_bound = u128(f.k) * (wmax >> shift);
    if (method == Bound::shifted_l1) {
        weight_bound = 0;
        for (int r = 0; r < f.rows; ++r) {
            u128 row = 0;
            for (int j = 0; j < f.k; ++j) row += magnitude(f.w[size_t(r)*f.k+j]) >> shift;
            weight_bound = std::max(weight_bound, row);
        }
    }
    const u128 limit = ~u128(0);
    if (xmax && weight_bound > limit / 2 / xmax)
        throw std::runtime_error("signed reconstruction window exceeds 128 bits");
    return plan_for_window(shift, 2 * weight_bound * xmax);
}

inline std::vector<int64_t> batch_inputs(const Fixture &f, int batch) {
    std::vector<int64_t> x(size_t(f.k)*batch);
    for (int t = 0; t < batch; ++t)
        std::copy_n(&f.x[(t % f.tokens)*f.k], f.k, x.data()+size_t(t)*f.k);
    return x;
}

inline void check_outputs(const Fixture &f, int batch, const std::vector<uint64_t> &out,
                          const std::vector<Words> *raw = nullptr) {
    for (int t = 0; t < batch; ++t) for (int r = 0; r < f.rows; ++r) {
        size_t i = size_t(t)*f.rows+r, ref = size_t(t % f.tokens)*f.rows+r;
        if (out[i] != f.oracle[ref] || (raw && !((*raw)[i] == f.raw[ref])))
            throw std::runtime_error("oracle mismatch at batch row " + std::to_string(t)
                                   + ", projection row " + std::to_string(r));
    }
}

inline int positive_arg(const char *arg, int max) {
    std::string s(arg); size_t n = 0;
    int x = std::stoi(s, &n);
    if (n != s.size() || x < 1 || x > max) throw std::runtime_error("invalid count: " + s);
    return x;
}

// Opening a requested sample file is part of the run. Fail visibly on I/O errors.
inline std::ofstream sample_file(const char *columns) {
    std::ofstream out;
    if (const char *path = std::getenv("CRT_SAMPLES")) {
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path);
        out << columns << '\n';
    }
    return out;
}

inline double median(std::vector<double> xs) {
    std::sort(xs.begin(), xs.end());
    return (xs[(xs.size()-1)/2] + xs[xs.size()/2]) * 0.5;
}
inline int bits(u128 n) {
    int b = 0;
    for (; n; n >>= 1) ++b;
    return b;
}
} // namespace crt
