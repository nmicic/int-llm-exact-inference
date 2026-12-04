// Exact Q16.16 CPU engine for the packed int16 checkpoint.
//
// Every operation is the integer operation q16_reference.cpp performs, so the
// logits are byte-identical. Only the traversal changes:
//   - all tokens of a call pass through a layer together, so a weight matrix is
//     read once per call instead of once per token;
//   - projections read bit-packed rows (packed_dot.hpp);
//   - attention heads and SwiGLU elements run on every thread, and attention
//     adds its int32 products in int64 lanes once a bound shows they fit;
//   - SiLU and the softmax exponential are read from tables that the same
//     fp_math.h functions fill at start-up.
// Q16_FAST_WIDTH=16 keeps the rows as int16, the control for the packing.
// Q16_FAST_PROFILE=1 prints the time spent per phase when the process exits.
#include "model.h"
#include "plan.hpp"
#include "fixed_ops.hpp"
#include "packed_dot.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

using Q = FixedOps<int32_t>;
using Row = std::vector<int32_t>;

namespace {
Shape shape;
std::vector<packed::Matrix> matrices; // seven per layer, then the head
packed::Owned<uint8_t> arena;
std::vector<Row> norms;
const int16_t *embedding;
int32_t embedding_scale;
Row cosine, sine, keys, values;
std::vector<int64_t> key_bound; // per layer, at least the largest |key| cached so far
int32_t scale;

// fp_math.h saturates exp and sigmoid beyond |x| = 10, so tables over that
// range hold every result that varies. Entries come from the functions
// themselves, and any other argument still calls them.
const int32_t table_limit = 10 << 16;
Row silu_table, exp_table;
inline int32_t silu(int32_t x) {
    return x >= -table_limit && x <= table_limit ? silu_table[x + table_limit] : Q::silu(x);
}
inline int32_t exp_diff(int32_t x, int32_t largest) {
    int64_t gap = int64_t(largest) - x;
    return gap >= 0 && gap <= table_limit ? exp_table[gap] : Q::exp_diff(x, largest);
}
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define Q16_FAST_AVX512 1
inline __m512i wide8(const int32_t *p) {
    return _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}
// Eight Q::mul results: clamp_q16((a * b) >> 16) in int64 lanes.
inline __m512i mul8(__m512i a, const int32_t *b) {
    __m512i product = _mm512_srai_epi64(_mm512_mul_epi32(a, wide8(b)), 16);
    return _mm512_max_epi64(_mm512_min_epi64(product, _mm512_set1_epi64(INT32_MAX)), _mm512_set1_epi64(INT32_MIN));
}
#endif

// Wall time per phase, split into calls with several tokens and with one.
enum Phase { NORM, QKV, ROTATE, ATTEND, OUT, FFN_IN, SILU, FFN_OUT, RESIDUAL, LOGITS, PHASES };
const char *const phase_names[PHASES] = {"norm", "qkv", "rotate", "attend", "out", "gate_up", "silu", "down", "residual", "head"};
struct Profile {
    bool enabled = std::getenv("Q16_FAST_PROFILE") != nullptr;
    double spent[2][PHASES] = {}, mark = 0;
    long calls[2] = {};
    static double now() {
        using namespace std::chrono;
        return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
    }
    void begin(bool many) {
        if (enabled) ++calls[many], mark = now();
    }
    void end(bool many, Phase phase) {
        if (!enabled)
            return;
        double t = now();
        spent[many][phase] += t - mark;
        mark = t;
    }
    ~Profile() {
        for (int many = 1; enabled && many >= 0; --many) {
            if (!calls[many])
                continue;
            std::printf("q16_fast_profile %s calls %ld ms_per_call", many ? "prompt" : "decode", calls[many]);
            for (int i = 0; i < PHASES; ++i)
                std::printf(" %s %.3f", phase_names[i], spent[many][i] / calls[many]);
            std::puts("");
        }
    }
} profile;

const int16_t *codes(const int64_t *host, int fraction) {
    if (fraction < 0 || fraction > 16)
        throw std::runtime_error("q16-fast needs the int16 checkpoint with at most 16 fraction bits");
    return reinterpret_cast<const int16_t *>(host);
}
Row widen(const int64_t *host, size_t count, int fraction) {
    const int16_t *packed = codes(host, fraction);
    Row out(count);
    for (size_t i = 0; i < count; ++i)
        out[i] = packed[i] * (int32_t(1) << (16 - fraction));
    return out;
}
Row rounded(const int64_t *host, size_t count) {
    Row out(count);
    std::transform(host, host + count, out.begin(), to_q16);
    return out;
}

void normalize(const int32_t *x, const Row &weights, int32_t *out) {
    fp_i128 squares = 0;
    for (int j = 0; j < shape.dim; ++j)
        squares += fp_i128(x[j]) * x[j];
    const int dim = shape.dim, log_dim = __builtin_ctz(unsigned(dim));
    int32_t inverse = dim == 1 << log_dim ? Q::inverse_shift(squares, log_dim) : Q::inverse(squares, dim);
    for (int j = 0; j < shape.dim; ++j)
        out[j] = Q::mul(Q::mul(x[j], inverse), weights[j]);
}
void rotate(int32_t *x, int width, int pos) {
    int half = shape.head_dim / 2;
    for (int h = 0; h < width; h += shape.head_dim) {
        for (int d = 0; d < half; ++d) {
            int32_t a = x[h + d], b = x[h + d + half], c = cosine[pos * half + d], s = sine[pos * half + d];
            x[h + d] = Q::sub(Q::mul(a, c), Q::mul(b, s));
            x[h + d + half] = Q::add(Q::mul(b, c), Q::mul(a, s));
        }
    }
}
// One query head against the cached positions 0..pos of its key-value head.
void attend(const int32_t *q, int layer, int pos, int head, Row &scores, int32_t *out) {
    const int hd = shape.head_dim, kv = shape.kv_heads * hd;
    const size_t start = size_t(layer) * shape.context * kv + head / (shape.heads / shape.kv_heads) * hd;
    const int32_t *key = &keys[start], *value = &values[start];
    scores.resize(pos + 1);
    bool lanes = false;
#ifdef Q16_FAST_AVX512
    int64_t largest_q = 0;
    for (int j = 0; j < hd; ++j)
        largest_q = std::max(largest_q, q[j] < 0 ? -int64_t(q[j]) : int64_t(q[j]));
    // Sixty-four products below this bound cannot overflow int64 in any order.
    lanes = hd == 64 && largest_q * key_bound[layer] <= INT64_MAX / 64;
    if (lanes) {
        const __m512i q0 = wide8(q), q1 = wide8(q + 8), q2 = wide8(q + 16), q3 = wide8(q + 24);
        const __m512i q4 = wide8(q + 32), q5 = wide8(q + 40), q6 = wide8(q + 48), q7 = wide8(q + 56);
        for (int t = 0; t <= pos; ++t) {
            const int32_t *k = key + size_t(t) * kv;
            __m512i a = _mm512_mul_epi32(q0, wide8(k)), b = _mm512_mul_epi32(q1, wide8(k + 8));
            a = _mm512_add_epi64(a, _mm512_mul_epi32(q2, wide8(k + 16)));
            b = _mm512_add_epi64(b, _mm512_mul_epi32(q3, wide8(k + 24)));
            a = _mm512_add_epi64(a, _mm512_mul_epi32(q4, wide8(k + 32)));
            b = _mm512_add_epi64(b, _mm512_mul_epi32(q5, wide8(k + 40)));
            a = _mm512_add_epi64(a, _mm512_mul_epi32(q6, wide8(k + 48)));
            b = _mm512_add_epi64(b, _mm512_mul_epi32(q7, wide8(k + 56)));
            scores[t] = Q::mul(clamp_q16(_mm512_reduce_add_epi64(_mm512_add_epi64(a, b)) >> 16), scale);
        }
    }
#endif
    if (!lanes) {
        for (int t = 0; t <= pos; ++t) {
            fp_i128 dot = 0;
            for (int j = 0; j < hd; ++j)
                dot += fp_i128(q[j]) * key[size_t(t) * kv + j];
            scores[t] = Q::mul(Q::dot(dot), scale);
        }
    }
    int32_t largest = *std::max_element(scores.begin(), scores.end());
    int64_t denominator = 0;
    for (auto &v : scores) {
        v = exp_diff(v, largest);
        denominator += v;
    }
    // A zero probability adds nothing to any value sum, so its position is skipped.
    for (auto &v : scores)
        v = v ? Q::probability(v, denominator) : 0;
#ifdef Q16_FAST_AVX512
    if (hd == 64) {
        __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        for (int t = 0; t <= pos; ++t) {
            if (!scores[t])
                continue;
            const int32_t *v = value + size_t(t) * kv;
            const __m512i w = _mm512_set1_epi64(scores[t]);
            s0 = _mm512_add_epi64(s0, mul8(w, v));
            s1 = _mm512_add_epi64(s1, mul8(w, v + 8));
            s2 = _mm512_add_epi64(s2, mul8(w, v + 16));
            s3 = _mm512_add_epi64(s3, mul8(w, v + 24));
            s4 = _mm512_add_epi64(s4, mul8(w, v + 32));
            s5 = _mm512_add_epi64(s5, mul8(w, v + 40));
            s6 = _mm512_add_epi64(s6, mul8(w, v + 48));
            s7 = _mm512_add_epi64(s7, mul8(w, v + 56));
        }
        auto finish = [out](int d, __m512i sum) { // Q::finish_value: saturate to int32
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + d), _mm512_cvtsepi64_epi32(sum));
        };
        finish(0, s0), finish(8, s1), finish(16, s2), finish(24, s3);
        finish(32, s4), finish(40, s5), finish(48, s6), finish(56, s7);
        return;
    }
#endif
    for (int d = 0; d < hd; ++d) {
        int64_t sum = 0;
        for (int t = 0; t <= pos; ++t)
            if (scores[t])
                sum += Q::mul(scores[t], value[size_t(t) * kv + d]);
        out[d] = Q::finish_value(sum);
    }
}
} // namespace

void q16_fast_init(Shape s) {
    shape = s;
    const char *policy = std::getenv("Q16_FAST_WIDTH");
    std::string width = policy ? policy : "row";
    if (width != "row" && width != "16")
        throw std::runtime_error("Q16_FAST_WIDTH must be row or 16");
    int fraction = model_embedding_fraction();
    embedding = codes(model_embedding(), fraction);
    embedding_scale = int32_t(1) << (16 - fraction);
    cosine = rounded(model_trig(0), size_t(s.context) * s.head_dim / 2);
    sine = rounded(model_trig(1), size_t(s.context) * s.head_dim / 2);
    scale = to_q16(model_attention_scale());
    keys.assign(size_t(s.layers) * s.context * s.kv_heads * s.head_dim, 0);
    values = keys;
    key_bound.assign(s.layers, 0);
    silu_table.resize(2 * size_t(table_limit) + 1);
    exp_table.resize(size_t(table_limit) + 1);
#pragma omp parallel for schedule(static)
    for (int i = 0; i <= 2 * table_limit; ++i)
        silu_table[i] = Q::silu(i - table_limit);
#pragma omp parallel for schedule(static)
    for (int i = 0; i <= table_limit; ++i)
        exp_table[i] = Q::exp_diff(-i, 0);

    std::vector<const int16_t *> sources;
    size_t total = 0, int16_bytes = 0;
    auto add = [&](int layer, Matrix which) {
        auto [rows, k] = crt::matrix_shape(s, which);
        int bits = model_projection_fraction(layer, which);
        sources.push_back(codes(model_weight(layer, which), bits));
        matrices.push_back(packed::layout(sources.back(), rows, k, unsigned(bits), width == "16"));
        total += matrices.back().bytes();
        int16_bytes += size_t(rows) * k * 2;
    };
    for (int l = 0; l < s.layers; ++l) {
        for (int post : {0, 1})
            norms.push_back(widen(model_norm(l, post), s.dim, model_norm_fraction(l, post)));
        for (int m = QUERY; m <= DOWN; ++m)
            add(l, Matrix(m));
    }
    norms.push_back(widen(model_norm(s.layers, 0), s.dim, model_norm_fraction(s.layers, 0)));
    add(0, HEAD);

    const size_t huge = size_t(1) << 21;
    arena = packed::aligned<uint8_t>(total + 64, huge);
#ifdef __linux__
    madvise(arena.get(), (total + 64 + huge - 1) / huge * huge, MADV_HUGEPAGE);
#endif
    std::memset(arena.get() + total, 0, 64);
    size_t at = 0;
    for (size_t i = 0; i < matrices.size(); ++i) {
        packed::fill(matrices[i], sources[i], arena.get() + at);
        at += matrices[i].bytes();
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
#ifdef PACKED_DOT_AVX512
    const char *kernel = "avx512-vnni";
#else
    const char *kernel = "int64";
#endif
    std::printf("q16_fast width %s kernel %s threads %d projection_bytes %zu int16_projection_bytes %zu ratio %.4f\n",
                width.c_str(), kernel, threads, total, int16_bytes, double(total) / double(int16_bytes));
}

void q16_fast(const int *ids, int count, int start, int64_t *last) {
    const int dim = shape.dim, hd = shape.head_dim, kv = shape.kv_heads * hd, inner = shape.intermediate;
    static Row hidden, x, q, k, v, mixed, delta, gate, up, logits;
    hidden.resize(size_t(count) * dim);
    x.resize(hidden.size());
    q.resize(hidden.size());
    mixed.resize(hidden.size());
    delta.resize(hidden.size());
    k.resize(size_t(count) * kv);
    v.resize(k.size());
    gate.resize(size_t(count) * inner);
    up.resize(gate.size());
    const bool many = count > 1;

    for (int t = 0; t < count; ++t)
        for (int d = 0; d < dim; ++d)
            hidden[size_t(t) * dim + d] = embedding[size_t(ids[t]) * dim + d] * embedding_scale;

    profile.begin(many);
    for (int l = 0; l < shape.layers; ++l) {
        const packed::Matrix *w = matrices.data() + 7 * l;
#pragma omp parallel for schedule(static) if (many)
        for (int t = 0; t < count; ++t)
            normalize(&hidden[size_t(t) * dim], norms[2 * l], &x[size_t(t) * dim]);
        profile.end(many, NORM);
        {
            packed::Input in = packed::prepare(x.data(), count, dim);
            packed::project(w[QUERY], in, q.data());
            packed::project(w[KEY], in, k.data());
            packed::project(w[VALUE], in, v.data());
        }
        profile.end(many, QKV);
#pragma omp parallel for schedule(static) if (many)
        for (int t = 0; t < count; ++t) {
            int pos = start + t;
            rotate(&q[size_t(t) * dim], dim, pos);
            rotate(&k[size_t(t) * kv], kv, pos);
            size_t offset = (size_t(l) * shape.context + pos) * kv;
            std::copy_n(&k[size_t(t) * kv], kv, keys.begin() + offset);
            std::copy_n(&v[size_t(t) * kv], kv, values.begin() + offset);
        }
        for (int32_t code : k)
            key_bound[l] = std::max(key_bound[l], code < 0 ? -int64_t(code) : int64_t(code));
        profile.end(many, ROTATE);
#pragma omp parallel
        {
            Row scores;
#pragma omp for collapse(2) schedule(dynamic, 4)
            for (int t = 0; t < count; ++t)
                for (int h = 0; h < shape.heads; ++h)
                    attend(&q[size_t(t) * dim + h * hd], l, start + t, h, scores, &mixed[size_t(t) * dim + h * hd]);
        }
        profile.end(many, ATTEND);
        packed::project(w[OUTPUT], packed::prepare(mixed.data(), count, dim), delta.data());
        profile.end(many, OUT);
#pragma omp parallel for schedule(static) if (many)
        for (int t = 0; t < count; ++t) {
            int32_t *h = &hidden[size_t(t) * dim];
            for (int d = 0; d < dim; ++d)
                h[d] = Q::add(h[d], delta[size_t(t) * dim + d]);
            normalize(h, norms[2 * l + 1], &x[size_t(t) * dim]);
        }
        profile.end(many, NORM);
        {
            packed::Input in = packed::prepare(x.data(), count, dim);
            packed::project(w[GATE], in, gate.data());
            packed::project(w[UP], in, up.data());
        }
        profile.end(many, FFN_IN);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = Q::mul(silu(gate[i]), up[i]);
        profile.end(many, SILU);
        packed::project(w[DOWN], packed::prepare(gate.data(), count, inner), delta.data());
        profile.end(many, FFN_OUT);
#pragma omp parallel for schedule(static) if (many)
        for (int t = 0; t < count; ++t)
            for (int d = 0; d < dim; ++d)
                hidden[size_t(t) * dim + d] = Q::add(hidden[size_t(t) * dim + d], delta[size_t(t) * dim + d]);
        profile.end(many, RESIDUAL);
    }

    normalize(&hidden[size_t(count - 1) * dim], norms.back(), x.data());
    logits.resize(shape.vocab);
    packed::project(matrices.back(), packed::prepare(x.data(), 1, dim), logits.data());
    std::transform(logits.begin(), logits.end(), last, widen_q16);
    profile.end(many, LOGITS);
}
