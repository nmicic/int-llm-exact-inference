#include "gpu_folded.cuh"
#include "plan.hpp"
#include "width.cuh"
#include <limits>

// Probe exact full sums, projected values, opposite signed limits, zero rows,
// a partial four-token tile and a common power of two in the weights.
template <class W, class X> static void check(unsigned factor) {
    constexpr int rows = 8, k = 32, batch = 5, padded = 8, count = rows * batch;
    constexpr unsigned fraction = sizeof(W) == 2 ? 11 : 16;
    std::vector<W> weights(rows * k);
    std::vector<X> inputs(padded * k);
    X hi = std::numeric_limits<X>::max(), lo = std::numeric_limits<X>::min();
    X extremes[] = {hi, lo, X(0), X(1), X(-1), X(65536), X(-65537), X(hi / 3)};
    for (int row = 0; row < rows; ++row)
        for (int j = 0; j < k; ++j) {
            int positive = sizeof(W) == 2 ? 32767 : 1048575;
            int value = row == 0   ? 0
                        : row == 1 ? positive
                        : row == 2 ? -positive - 1
                                   : (row * 967 + j * 531) % 3701 - 1850;
            weights[row * k + j] = W((value >> factor) * int(1u << factor));
        }
    for (int t = 0; t < batch; ++t)
        for (int j = 0; j < k; ++j)
            inputs[t * k + j] = t == 0 ? hi : t == 1 ? lo : extremes[(j + t) % 8];
    auto plan = full_plan(weights.data(), rows, k, 8 * sizeof(X));
    auto fold = make_fold(plan);
    int passes = int(plan.channels.size());
    auto w = upload(weights.data(), weights.size());
    auto x = upload(inputs.data(), inputs.size());
    auto wp = allocate<int8_t>(weights.size() * passes), xp = allocate<int8_t>(inputs.size() * passes);
    encode_folded<<<blocks(rows * k), 256>>>(w->ptr, rows * k, plan.shift, fold, passes, wp->ptr);
    encode_folded<<<blocks(padded * k), 256>>>(x->ptr, padded * k, 0, fold, passes, xp->ptr);
    std::vector<int8_t> a(wp->n), b(xp->n);
    wp->read(a.data());
    xp->read(b.data());
    std::vector<int32_t> dots(passes * count);
    for (int p = 0; p < passes; ++p)
        for (int t = 0; t < batch; ++t)
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < k; ++j)
                    dots[p * count + t * rows + r] +=
                        int(a[(p * rows + r) * k + j]) * b[(p * padded + t) * k + j];
    auto d = upload(dots.data(), dots.size());
    auto raw = allocate<Words>(count);
    auto out = allocate<X>(count), direct = allocate<X>(count);
    auto product = words(plan.product);
    if (!product.hi)
        reconstruct_folded<true><<<1, 256>>>(d->ptr, count, fold, passes, product, plan.shift, count,
                                             out->ptr, raw->ptr, fraction);
    else
        reconstruct_folded<<<1, 256>>>(d->ptr, count, fold, passes, product, plan.shift, count, out->ptr,
                                       raw->ptr, fraction);
    int grid = blocks(((batch + 3) / 4) * rows * 32);
    if constexpr (sizeof(X) == 4)
        direct_q16<4><<<grid, 256>>>(w->ptr, x->ptr, rows, k, batch, fraction, direct->ptr);
    else
        narrow_direct<4><<<grid, 256>>>(w->ptr, x->ptr, rows, k, batch, fraction, direct->ptr);
    std::vector<Words> sums(count);
    std::vector<X> got(count), control(count);
    raw->read(sums.data());
    out->read(got.data());
    direct->read(control.data());
    for (int i = 0; i < count; ++i) {
        __int128 full = 0;
        for (int j = 0; j < k; ++j)
            full += __int128(weights[(i % rows) * k + j]) * inputs[(i / rows) * k + j];
        __int128 code = full >> fraction;
        if constexpr (sizeof(X) == 4)
            code = std::clamp<__int128>(code, INT32_MIN, INT32_MAX);
        if (!(sums[i] == words(u128(full))) || got[i] != X(code) || control[i] != X(code))
            throw std::runtime_error("signed-limit projection disagrees with the host full sum");
    }
}

int main() {
    const int64_t half = INT64_C(1) << 31;
    if (to_q16(half - 1) != 0 || to_q16(half) != 1 || to_q16(-half + 1) != 0 || to_q16(-half) != -1 ||
        to_q16(INT64_MAX) != INT32_MAX || to_q16(INT64_MIN) != INT32_MIN ||
        widen_q16(INT32_MIN) != INT64_MIN || widen_q16(-1) != -2 * half)
        throw std::runtime_error("Q16.16 rounding or saturation boundary failed");
    for (unsigned factor : {0u, 3u}) {
        check<int16_t, int32_t>(factor);
        check<int32_t, int32_t>(factor);
        check<int16_t, int64_t>(factor);
        check<int32_t, int64_t>(factor);
    }
    std::puts("320 signed-limit dots matched in full, direct and CRT outputs");
}
