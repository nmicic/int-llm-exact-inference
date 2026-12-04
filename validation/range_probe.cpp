// Reviewer's boundary probes for the spike's OWN primitives (encode / join / restore / q48
// and make_plan from the pinned src/spike.hpp). Reference: signed __int128 sums.
//
//   c++ -std=c++17 -O2 -I<pinned>/src probe.cpp -o probe && ./probe kproj.bin
//
// The spike's check() probes the all-int64 window with two vectors (alternating
// extremes, and the sign pattern of row 0). Neither comes close to the bound
// (5.6% and 22.6% of it). These probes sit exactly on, or within one part in
// 2^63 of, each certified bound, and include a negative control.
#include "spike.hpp"
#include <cstdio>
#include <random>

using namespace crt;

struct Result { size_t total = 0, bad = 0; int first_token = -1, first_row = -1; };

// One projection through the spike's primitives, using only `passes` channels of the plan.
static Result run(const Fixture &f, const std::vector<int64_t> &x, int tokens, const Plan &plan, size_t passes) {
    Result res;
    u128 product = 1;
    for (size_t c = 0; c < passes; ++c) product *= plan.channels[c].m;
    std::vector<int8_t> wp(f.w.size()), xp(x.size());
    std::vector<Words> acc(size_t(tokens) * f.rows, Words{0, 0});
    for (size_t c = 0; c < passes; ++c) {
        Channel ch = plan.channels[c];
        for (size_t i = 0; i < f.w.size(); ++i) wp[i] = encode(f.w[i], plan.shift, ch.m);
        for (size_t i = 0; i < x.size(); ++i) xp[i] = encode(x[i], 0, ch.m);
        for (int t = 0; t < tokens; ++t) for (int r = 0; r < f.rows; ++r) {
            int64_t dot = 0;
            for (int j = 0; j < f.k; ++j) dot += int32_t(wp[size_t(r) * f.k + j]) * int32_t(xp[size_t(t) * f.k + j]);
            if (dot > INT32_MAX || dot < INT32_MIN) throw std::runtime_error("INT32 channel overflow");
            acc[size_t(t) * f.rows + r] = join(acc[size_t(t) * f.rows + r], int32_t(dot), ch);
        }
    }
    for (int t = 0; t < tokens; ++t) for (int r = 0; r < f.rows; ++r) {
        i128 sum = 0;
        for (int j = 0; j < f.k; ++j) sum += i128(f.w[size_t(r) * f.k + j]) * x[size_t(t) * f.k + j];
        Words got = restore(acc[size_t(t) * f.rows + r], words(product), plan.shift);
        bool ok = got == words(u128(sum)) && q48(got) == uint64_t(sum >> 48);
        ++res.total;
        if (!ok) { if (!res.bad) { res.first_token = t; res.first_row = r; } ++res.bad; }
    }
    return res;
}

int main(int argc, char **argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: probe FIXTURE\n"); return 2; }
    Fixture f = load_fixture(argv[1]);
    int failures = 0;
    auto report = [&](const char *name, Result r, bool expect_pass) {
        bool pass = r.bad == 0;
        std::printf("%-4s %-66s %zu/%zu match%s\n", pass == expect_pass ? "ok" : "FAIL", name, r.total - r.bad, r.total,
                    expect_pass ? "" : "  (negative control: mismatches expected)");
        if (!pass && expect_pass) std::printf("     first mismatch: probe token %d, row %d\n", r.first_token, r.first_row);
        failures += pass != expect_pass;
    };

    // the row with the largest sum_j |w'| defines both L1 certificates
    Plan narrow = make_plan(f, Bound::shifted_l1);          // six-token certificate (12 passes)
    Plan wide = make_plan(f, Bound::shifted_l1, true);      // all-int64 certificate (14 passes)
    int star = 0; u128 best = 0;
    for (int r = 0; r < f.rows; ++r) {
        u128 l1 = 0;
        for (int j = 0; j < f.k; ++j) l1 += magnitude(f.w[size_t(r) * f.k + j]) >> wide.shift;
        if (l1 > best) { best = l1; star = r; }
    }
    uint64_t xmax = 0;
    for (auto v : f.x) xmax = std::max(xmax, magnitude(v));
    std::printf("plans: narrow passes=%zu shift=%u window_bits=%d product_bits=%d | wide passes=%zu window_bits=%d product_bits=%d | "
                "max-L1 row=%d  observed xmax=%llu\n", narrow.channels.size(), narrow.shift, bits(narrow.width), bits(narrow.product),
                wide.channels.size(), bits(wide.width), bits(wide.product), star, (unsigned long long)xmax);

    const int K = f.k;
    auto wsign = [&](int j) { return f.w[size_t(star) * K + j]; };

    // --- all-int64 window: 8 probe tokens
    std::mt19937_64 rng(20261203);
    std::vector<int64_t> x(size_t(8) * K);
    for (int j = 0; j < K; ++j) {
        x[0 * K + j] = wsign(j) < 0 ? INT64_MIN : INT64_MAX;      // most positive sum for row star
        x[1 * K + j] = wsign(j) > 0 ? INT64_MIN : INT64_MAX;      // most negative sum for row star
        x[2 * K + j] = INT64_MIN;
        x[3 * K + j] = INT64_MAX;
        x[4 * K + j] = int64_t(rng());
        x[5 * K + j] = int64_t(rng());
        const int64_t pick[5] = {INT64_MIN, INT64_MAX, -1, 0, 1};
        x[6 * K + j] = pick[rng() % 5];
        x[7 * K + j] = j % 2 ? INT64_MIN : INT64_MAX;             // the author's first probe, for reference
    }
    report("all-int64 window, 14 passes: worst-case +/- on max-L1 row, extremes, random", run(f, x, 8, wide, wide.channels.size()), true);
    report("all-int64 window with only 13 passes on the same probes", run(f, x, 8, wide, wide.channels.size() - 1), false);

    // --- six-token window: activations with |x_j| == observed xmax exactly, aligned with the max-L1 row.
    // The true shifted sum equals +/-B exactly, i.e. the edge of the certified range.
    std::vector<int64_t> e(size_t(4) * K);
    for (int j = 0; j < K; ++j) {
        e[0 * K + j] = wsign(j) < 0 ? -int64_t(xmax) : int64_t(xmax);
        e[1 * K + j] = wsign(j) > 0 ? -int64_t(xmax) : int64_t(xmax);
        e[2 * K + j] = int64_t(rng() % (2 * xmax + 1)) - int64_t(xmax);
        e[3 * K + j] = (rng() & 1) ? int64_t(xmax) : -int64_t(xmax);
    }
    report("six-token window, 12 passes: |x| == xmax aligned with max-L1 row (sum == +/-bound), random in-range", run(f, e, 4, narrow, narrow.channels.size()), true);
    report("six-token window with only 11 passes on the same probes", run(f, e, 4, narrow, narrow.channels.size() - 1), false);

    // --- one step OUTSIDE the six-token certificate: the 12-pass plan is not claimed to cover this.
    std::vector<int64_t> o(size_t(1) * K);
    for (int j = 0; j < K; ++j) o[j] = wsign(j) < 0 ? INT64_MIN : INT64_MAX;
    report("12-pass plan fed full-range int64 activations (outside its certificate)", run(f, o, 1, narrow, narrow.channels.size()), false);

    // --- the fixture itself through the same harness
    report("fixture six tokens, 12 passes", run(f, f.x, f.tokens, narrow, narrow.channels.size()), true);
    report("fixture six tokens, 11 passes (uncertified: the true sums happen to need fewer bits)", run(f, f.x, f.tokens, narrow, narrow.channels.size() - 1), true);

    std::puts(failures ? "PROBE FAIL" : "PROBE PASS");
    return failures != 0;
}
