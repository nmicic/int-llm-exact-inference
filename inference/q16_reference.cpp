// Independent token-major CPU control for a model whose persistent state is Q16.16.
// All projection and attention dot products use signed 128-bit accumulators here.
#include "model.h"
#include "plan.hpp"
#include "fixed_ops.hpp"
#include <algorithm>
#include <vector>

using Q = FixedOps<int32_t>;
using Row = std::vector<int32_t>;
static Shape shape;
static std::vector<Row> matrices, norms;
static Row embedding, cosine, sine, keys, values;
static int32_t scale;

static Row convert(const int64_t *src, size_t count, int fraction = -1) {
    Row codes(count);
    if (fraction < 0)
        std::transform(src, src + count, codes.begin(), to_q16);
    else {
        if (fraction > 16)
            throw std::runtime_error("Q16.16 oracle needs exactly representable weights");
        const auto *packed = reinterpret_cast<const int16_t *>(src);
        int32_t scale = int32_t(1) << (16 - fraction);
        std::transform(packed, packed + count, codes.begin(), [scale](int16_t w) { return w * scale; });
    }
    return codes;
}
void q16_reference_init(Shape s) {
    shape = s;
    embedding = convert(model_embedding(), size_t(s.vocab) * s.dim, model_embedding_fraction());
    cosine = convert(model_trig(0), s.context * s.head_dim / 2);
    sine = convert(model_trig(1), s.context * s.head_dim / 2);
    scale = to_q16(model_attention_scale());
    keys.resize(size_t(s.layers) * s.context * s.kv_heads * s.head_dim);
    values.resize(keys.size());
    for (int l = 0; l < s.layers; ++l) {
        for (int post : {0, 1})
            norms.push_back(convert(model_norm(l, post), s.dim, model_norm_fraction(l, post)));
        for (int m = QUERY; m <= DOWN; ++m) {
            auto [rows, k] = crt::matrix_shape(s, Matrix(m));
            matrices.push_back(convert(model_weight(l, Matrix(m)), size_t(rows) * k,
                                       model_projection_fraction(l, Matrix(m))));
        }
    }
    norms.push_back(convert(model_norm(s.layers, 0), s.dim, model_norm_fraction(s.layers, 0)));
    matrices.push_back(
        convert(model_weight(0, HEAD), size_t(s.vocab) * s.dim, model_projection_fraction(0, HEAD)));
}

static Row project(const Row &w, const Row &x) {
    int k = int(x.size()), rows = int(w.size() / k);
    Row out(rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; ++r) {
        fp_i128 sum = 0;
        for (int j = 0; j < k; ++j)
            sum += fp_i128(w[size_t(r) * k + j]) * x[j];
        out[r] = Q::dot(sum);
    }
    return out;
}
static Row normalize(const Row &x, const Row &weights) {
    fp_i128 squares = 0;
    for (int32_t v : x)
        squares += fp_i128(v) * v;
    int32_t inverse = Q::inverse(squares, int(x.size()));
    Row out(x.size());
    for (size_t j = 0; j < x.size(); ++j)
        out[j] = Q::mul(Q::mul(x[j], inverse), weights[j]);
    return out;
}
static void rotate(Row &x, int pos) {
    int half = shape.head_dim / 2;
    for (size_t h = 0; h < x.size(); h += shape.head_dim) {
        for (int d = 0; d < half; ++d) {
            int32_t a = x[h + d], b = x[h + d + half], c = cosine[pos * half + d], s = sine[pos * half + d];
            x[h + d] = Q::sub(Q::mul(a, c), Q::mul(b, s));
            x[h + d + half] = Q::add(Q::mul(b, c), Q::mul(a, s));
        }
    }
}
static Row attention(const Row &q, int layer, int pos) {
    int hd = shape.head_dim, kv = shape.kv_heads * hd;
    Row out(q.size()), scores(pos + 1);
    for (int h = 0; h < shape.heads; ++h) {
        size_t start = size_t(layer) * shape.context * kv + h / (shape.heads / shape.kv_heads) * hd;
        for (int t = 0; t <= pos; ++t) {
            fp_i128 dot = 0;
            for (int j = 0; j < hd; ++j)
                dot += fp_i128(q[h * hd + j]) * keys[start + t * kv + j];
            scores[t] = Q::mul(Q::dot(dot), scale);
        }
        int32_t largest = *std::max_element(scores.begin(), scores.end());
        int64_t denominator = 0;
        for (auto &v : scores) {
            v = Q::exp_diff(v, largest);
            denominator += v;
        }
        for (auto &v : scores)
            v = Q::probability(v, denominator);
        for (int d = 0; d < hd; ++d) {
            int64_t sum = 0;
            for (int t = 0; t <= pos; ++t)
                sum += Q::mul(scores[t], values[start + t * kv + d]);
            out[h * hd + d] = Q::finish_value(sum);
        }
    }
    return out;
}
void q16_reference(const int *ids, int count, int start, int64_t *last) {
    for (int t = 0; t < count; ++t) {
        int pos = start + t, kv = shape.kv_heads * shape.head_dim;
        const int32_t *e = embedding.data() + size_t(ids[t]) * shape.dim;
        Row hidden(e, e + shape.dim);
        for (int l = 0; l < shape.layers; ++l) {
            const Row *w = matrices.data() + 7 * l;
            Row x = normalize(hidden, norms[2 * l]);
            Row q = project(w[QUERY], x), k = project(w[KEY], x), v = project(w[VALUE], x);
            rotate(q, pos);
            rotate(k, pos);
            size_t offset = (size_t(l) * shape.context + pos) * kv;
            std::copy(k.begin(), k.end(), keys.begin() + offset);
            std::copy(v.begin(), v.end(), values.begin() + offset);
            Row delta = project(w[OUTPUT], attention(q, l, pos));
            for (int d = 0; d < shape.dim; ++d)
                hidden[d] = Q::add(hidden[d], delta[d]);
            x = normalize(hidden, norms[2 * l + 1]);
            Row gate = project(w[GATE], x), up = project(w[UP], x);
            for (int j = 0; j < shape.intermediate; ++j)
                gate[j] = Q::mul(Q::silu(gate[j]), up[j]);
            delta = project(w[DOWN], gate);
            for (int d = 0; d < shape.dim; ++d)
                hidden[d] = Q::add(hidden[d], delta[d]);
        }
        if (t + 1 == count) {
            Row logits = project(matrices.back(), normalize(hidden, norms.back()));
            std::transform(logits.begin(), logits.end(), last, widen_q16);
        }
    }
}
