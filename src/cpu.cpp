#include "spike.hpp"
#include <chrono>
#include <cstdio>
#include "cpu_dot.hpp"

using namespace crt;
extern "C" void project(int64_t *, const int64_t *, const int64_t *, int, int);
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

static std::vector<int8_t> pack_weights(const Fixture &f, const Plan &plan) {
    std::vector<int8_t> planes(f.w.size()*plan.channels.size());
    for (size_t c = 0; c < plan.channels.size(); ++c)
        for (size_t i = 0; i < f.w.size(); ++i)
            planes[c*f.w.size()+i] = encode(f.w[i], plan.shift, plan.channels[c].m);
    return planes;
}

struct Scratch {
    std::vector<int8_t> plane;
    std::vector<Words> residues;
    Scratch(int batch, const Fixture &f) : plane(size_t(batch)*f.k), residues(size_t(batch)*f.rows) {}
};

static void modular_project(const Fixture &f, int batch, const std::vector<int64_t> &x,
                            const Plan &plan, const std::vector<int8_t> &weights, Scratch &s,
                            std::vector<uint64_t> &out, std::vector<Words> *raw = nullptr) {
    std::fill(s.residues.begin(), s.residues.end(), Words{0,0});
    for (size_t c = 0; c < plan.channels.size(); ++c) {
        Channel channel = plan.channels[c];
        for (size_t i = 0; i < x.size(); ++i) s.plane[i] = encode(x[i], 0, channel.m);
        for (int r = 0; r < f.rows; ++r) {
            const int8_t *w = &weights[c*f.w.size()+size_t(r)*f.k];
            for (int t = 0; t < batch; ++t) {
                size_t i = size_t(t)*f.rows+r;
                auto dot = dot8(w, &s.plane[size_t(t)*f.k], f.k);
                s.residues[i] = join(s.residues[i], dot, channel);
            }
        }
    }
    for (size_t i = 0; i < out.size(); ++i) {
        Words sum = restore(s.residues[i], words(plan.product), plan.shift);
        out[i] = q48(sum);
        if (raw) (*raw)[i] = sum;
    }
}

static void verify(const Fixture &f, const Plan &p) {
    auto w = pack_weights(f, p);
    Scratch s(f.tokens, f);
    std::vector<uint64_t> out(f.oracle.size());
    std::vector<Words> raw(f.raw.size());
    modular_project(f, f.tokens, f.x, p, w, s, out, &raw);
    check_outputs(f, f.tokens, out, &raw);
}

// Small, deliberately sign-sensitive inputs and full-range stress vectors
// for the real matrix. All these exact sums fit the signed 128-bit oracle.
static void reference_dots(Fixture &f) {
    f.raw.clear(); f.oracle.clear();
    for (int t = 0; t < f.tokens; ++t) for (int r = 0; r < f.rows; ++r) {
        i128 sum = 0;
        for (int j = 0; j < f.k; ++j) sum += i128(f.w[size_t(r)*f.k+j]) * f.x[size_t(t)*f.k+j];
        f.raw.push_back(words(u128(sum)));
        f.oracle.push_back(uint64_t(sum >> 48));
    }
}

static void self_test() {
    const int64_t unit = int64_t(1) << 48;
    Fixture e{3,4,3, {unit,-unit,-1,0, 0,0,0,0, -unit,1,unit,1},
                      {1,1,1,0, -3,7,-5,2, INT64_MIN,INT64_MAX,0,1}, {}, {}};
    reference_dots(e);
    verify(e, make_plan(e, Bound::shifted_l1));
    Fixture tie{1,1,1,{128},{-1},{},{}};
    reference_dots(tie);
    auto p = make_plan(tie, Bound::raw_max);
    if (p.channels.size() != 2) throw std::runtime_error("CRT window accepted a signed half-range tie");
    verify(tie, p);
    Fixture zero{1,2,1,{0,0},{INT64_MIN,INT64_MAX},{},{}};
    reference_dots(zero);
    verify(zero, make_plan(zero, Bound::shifted_l1));
    Fixture unsafe{1,131072,1,{}, {}, {}, {}};
    try { (void)make_plan(unsafe, Bound::raw_max); }
    catch (const std::runtime_error &) { return; }
    throw std::runtime_error("accepted an overflowing INT32 channel");
}

static void check(const Fixture &f) {
    self_test();
    const Bound methods[] = {Bound::raw_max, Bound::shifted_max, Bound::shifted_l1};
    const char *names[] = {"entry maxima", "factored entry maxima", "factored row L1"};
    const size_t expected[] = {15, 13, 12};
    for (int i = 0; i < 3; ++i) {
        auto p = make_plan(f, methods[i]);
        verify(f, p);
        if (p.channels.size() != expected[i] || p.shift != (i == 0 ? 0u : 14u))
            throw std::runtime_error("pinned fixture plan differs from the original experiment");
        std::printf("%-23s shift=%u  signed_window_bits=%d  product_bits=%d  passes=%zu  raw+Q48=%zu/%zu\n",
                    names[i], p.shift, bits(p.width), bits(p.product), p.channels.size(), f.raw.size(), f.raw.size());
    }
    auto wide = make_plan(f, Bound::shifted_l1, true);
    Fixture extreme = f;
    extreme.tokens = 2;
    extreme.x.resize(2*f.k);
    for (int j = 0; j < f.k; ++j) {
        extreme.x[j] = j % 2 ? INT64_MIN : INT64_MAX;
        extreme.x[f.k+j] = f.w[j] < 0 ? INT64_MIN : INT64_MAX;
    }
    reference_dots(extreme);
    verify(extreme, wide);
    std::printf("all-int64 input bound    shift=%u  signed_window_bits=%d  passes=%zu  extreme raw+Q48=%zu/%zu\n",
                wide.shift, bits(wide.width), wide.channels.size(), extreme.raw.size(), extreme.raw.size());
    std::puts("Edge checks passed (cancellation, signed half-window, zero weights, INT32 capacity).");
}

static void bench(const Fixture &f, int reps, const std::vector<int> &batches) {
    auto start = Clock::now();
    auto p = make_plan(f, Bound::shifted_l1);
    auto plan_ms = elapsed(start);
    start = Clock::now();
    auto w = pack_weights(f, p);
#ifdef CRT_DOTPROD
    const char *backend = "Arm NEON SDOT";
#else
    const char *backend = "portable C++ dot (compiler vectorization permitted)";
#endif
    std::printf("CPU %s; %zu passes; plan %.3f ms; weight pack %.3f ms; packed %zu B vs Q48 %zu B\n",
                backend, p.channels.size(), plan_ms, elapsed(start), w.size(), f.w.size()*sizeof(int64_t));
    std::printf("M  reps  upstream_Q48_ms  CRT_ms  upstream/CRT\n");
    auto samples = sample_file("batch,rep,upstream_ms,crt_ms");
    for (int batch : batches) {
        auto x = batch_inputs(f, batch);
        Scratch s(batch, f);
        std::vector<int64_t> direct(size_t(batch)*f.rows);
        std::vector<uint64_t> out(direct.size());
        std::vector<double> direct_ms, crt_ms;
        auto native = [&] {
            auto begin = Clock::now();
            for (int t = 0; t < batch; ++t)
                project(&direct[size_t(t)*f.rows], f.w.data(), &x[size_t(t)*f.k], f.rows, f.k);
            auto ms = elapsed(begin);
            for (size_t i = 0; i < direct.size(); ++i)
                if (uint64_t(direct[i]) != f.oracle[i % f.oracle.size()]) throw std::runtime_error("upstream mismatch");
            return ms;
        };
        auto residue = [&] {
            auto begin = Clock::now();
            modular_project(f, batch, x, p, w, s, out);
            auto ms = elapsed(begin);
            check_outputs(f, batch, out);
            return ms;
        };
        native(); residue();
        for (int n = 0; n < reps; ++n) {
            if (n % 2 == 0) { direct_ms.push_back(native()); crt_ms.push_back(residue()); }
            else { crt_ms.push_back(residue()); direct_ms.push_back(native()); }
        }
        if (samples.is_open()) {
            for (int n = 0; n < reps; ++n)
                samples << batch << ',' << n+1 << ',' << direct_ms[n] << ',' << crt_ms[n] << '\n';
            samples.flush();
        }
        double a = median(direct_ms), b = median(crt_ms);
        std::printf("%-3d %-5d %14.3f %7.3f %12.3f\n", batch, reps, a, b, a/b);
    }
}

#ifndef CRT_CPU_LIBRARY
int main(int argc, char **argv) {
    try {
        if (argc < 3) throw std::runtime_error("usage: cpu check FIXTURE | cpu bench FIXTURE [REPS [M ...]]");
        auto f = load_fixture(argv[2]);
        if (std::string(argv[1]) == "check" && argc == 3) check(f);
        else if (std::string(argv[1]) == "bench") {
            std::vector<int> batches;
            for (int i = 4; i < argc; ++i) batches.push_back(positive_arg(argv[i], 512));
            if (batches.empty()) batches = {1,6,32,128};
            bench(f, argc > 3 ? positive_arg(argv[3], 1000) : 9, batches);
        } else throw std::runtime_error("unknown command or incorrect arguments");
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
#endif
