// Fixture benchmarks for folded residues and two exact sparse splits.
#define CRT_CPU_LIBRARY
#include "cpu.cpp"
#include "cpu_folded.hpp"

namespace folded {
// A plan with an optional exact low-bit split:  W = 2^split * W_hi + W_lo.
struct FastPlan {
    Plan plan;                               // moduli for W_hi (plan.shift == split)
    std::vector<FoldC> fold;
    std::vector<int8_t> storage;             // resident residues of W_hi, [channel][row][k], 64-byte aligned
    size_t offset = 0;
    const int8_t *planes() const { return storage.data() + offset; }
    int8_t *planes() { return storage.data() + offset; }
    struct Entry { int col; int64_t lo; };   // sparse remainder, grouped by row
    std::vector<Entry> sparse;
    std::vector<int> row_start;
    const char *certificate;
};

static u128 isqrt_ceil(u128 n) {
    u128 lo = 0, hi = u128(1) << 64;
    while (lo < hi) { u128 mid = lo + (hi - lo) / 2; if (mid * mid >= n) hi = mid; else lo = mid + 1; }
    return lo;
}

static u128 add_square(u128 sum, int64_t value) {
    u128 term = u128(i128(value) * value);
    if (term > ~u128(0) - sum) throw std::runtime_error("row norm exceeds 128 bits");
    return sum + term;
}

// passes == 0: the baseline plan (row L1 x max|x|, exact common factor).
// otherwise: smallest split whose Cauchy-Schwarz window fits `passes` moduli; the bound is
//   |sum_j floor(w_j/2^s) x_j| <= max_r ||floor(W_r/2^s)||_2 * max_t ||x_t||_2
static FastPlan make_fast_plan(const Fixture &f, size_t passes) {
    FastPlan fp;
    if (passes == 0) {
        fp.plan = make_plan(f, Bound::shifted_l1);
        fp.certificate = "row L1 x max|x| (baseline)";
    } else {
        u128 xnorm = 0;
        for (int t = 0; t < f.tokens; ++t) {
            u128 s = 0;
            for (int j = 0; j < f.k; ++j) s = add_square(s, f.x[size_t(t) * f.k + j]);
            xnorm = std::max(xnorm, isqrt_ceil(s));
        }
        uint64_t low = 0;
        for (auto v : f.w) low |= uint64_t(v);
        unsigned base = low ? unsigned(__builtin_ctzll(low)) : 0;
        bool found = false;
        for (unsigned split = base; split < 40 && !found; ++split) {
            u128 wnorm = 0;
            for (int r = 0; r < f.rows; ++r) {
                u128 s = 0;
                for (int j = 0; j < f.k; ++j) s = add_square(s, f.w[size_t(r) * f.k + j] >> split);
                wnorm = std::max(wnorm, isqrt_ceil(s));
            }
            if (xnorm && wnorm > ~u128(0) / 2 / xnorm) continue;
            Plan p{split, 2 * wnorm * xnorm, 1, {}};
            for (uint32_t m = 256; m >= 2 && p.channels.size() < passes; --m) {
                uint32_t local = uint32_t(p.product % m);
                if (std::gcd(local, m) != 1) continue;
                uint32_t inverse = 1;
                while ((local * inverse) % m != 1) ++inverse;
                p.channels.push_back({words(p.product), m, inverse, uint32_t((u128(1) << 64) % m)});
                p.product *= m;
            }
            if (p.product > p.width) { fp.plan = p; found = true; }
        }
        if (!found) throw std::runtime_error("no split reaches the requested pass count");
        fp.certificate = "Cauchy-Schwarz row L2 x ||x||2, exact low-bit split";
    }
    fp.fold = make_fold(fp.plan);
    const unsigned s = fp.plan.shift;
    fp.storage.resize(f.w.size() * fp.plan.channels.size() + 64);
    fp.offset = (64 - reinterpret_cast<uintptr_t>(fp.storage.data()) % 64) % 64;
    std::vector<int64_t> hi(f.w.size());
    fp.row_start.assign(f.rows + 1, 0);
    for (int r = 0; r < f.rows; ++r) {
        fp.row_start[r] = int(fp.sparse.size());
        for (int j = 0; j < f.k; ++j) {
            int64_t v = f.w[size_t(r) * f.k + j];
            hi[size_t(r) * f.k + j] = v >> s;                      // floor
            int64_t lo = int64_t(uint64_t(v) & ((uint64_t(1) << s) - 1));                      // v mod 2^s, in [0, 2^s)
            if (lo) fp.sparse.push_back({j, lo});
        }
    }
    fp.row_start[f.rows] = int(fp.sparse.size());
    for (size_t c = 0; c < fp.plan.channels.size(); ++c)
        encode_plane(hi.data(), hi.size(), 0, fp.fold[c], fp.planes() + c * f.w.size(), biased_weights);
    return fp;
}

struct FastScratch {
    std::vector<int8_t> storage;
    int8_t *plane;
    size_t plane_size;
    std::vector<u128> residues;
    std::vector<int32_t> sumx;
    FastScratch(int batch, const Fixture &f) : storage(size_t(batch) * f.k + 64), plane_size(size_t(batch) * f.k),
                                               residues(size_t(batch) * f.rows), sumx(batch) {
        plane = storage.data() + (64 - reinterpret_cast<uintptr_t>(storage.data()) % 64) % 64;
    }
    FastScratch(const FastScratch &) = delete;
};

enum Stage { ALL, ENCODE_ONLY, DOTS_ONLY };

static int64_t fast_project(const Fixture &f, int batch, const std::vector<int64_t> &x, const FastPlan &fp, FastScratch &s,
                            std::vector<uint64_t> &out, std::vector<Words> *raw = nullptr, Stage stage = ALL) {
    const size_t nw = f.w.size();
    int64_t sink = 0;
    std::fill(s.residues.begin(), s.residues.end(), u128(0));
    for (size_t c = 0; c < fp.fold.size(); ++c) {
        const FoldC &fc = fp.fold[c];
        encode_plane(x.data(), x.size(), 0, fc, s.plane, false);
        if (stage == ENCODE_ONLY) { sink += s.plane[c % s.plane_size]; continue; }
        if (biased_weights)
            for (int t = 0; t < batch; ++t) {
                int32_t sum = 0;
                const int8_t *row = s.plane + size_t(t) * f.k;
                for (int j = 0; j < f.k; ++j) sum += row[j];
                s.sumx[t] = sum;
            }
        for (int r = 0; r + 3 < f.rows; r += 4) {
            const int8_t *w = fp.planes() + c * nw + size_t(r) * f.k;
            int t = 0;
            for (; t + 1 < batch; t += 2) {
                int32_t da[4], db[4];
                dot4x2(w, s.plane + size_t(t) * f.k, s.plane + size_t(t + 1) * f.k, f.k, s.sumx[t], s.sumx[t + 1], da, db);
                if (stage == DOTS_ONLY) { sink += da[0] ^ da[1] ^ da[2] ^ da[3] ^ db[0] ^ db[1] ^ db[2] ^ db[3]; continue; }
                u128 *ra = &s.residues[size_t(t) * f.rows + r], *rb = ra + f.rows;
                ra[0] = join_fold(ra[0], da[0], fc); ra[1] = join_fold(ra[1], da[1], fc);
                ra[2] = join_fold(ra[2], da[2], fc); ra[3] = join_fold(ra[3], da[3], fc);
                rb[0] = join_fold(rb[0], db[0], fc); rb[1] = join_fold(rb[1], db[1], fc);
                rb[2] = join_fold(rb[2], db[2], fc); rb[3] = join_fold(rb[3], db[3], fc);
            }
            for (; t < batch; ++t) {
                int32_t d[4];
                dot4(w, s.plane + size_t(t) * f.k, f.k, s.sumx[t], d);
                if (stage == DOTS_ONLY) { sink += d[0] ^ d[1] ^ d[2] ^ d[3]; continue; }
                u128 *res = &s.residues[size_t(t) * f.rows + r];
                res[0] = join_fold(res[0], d[0], fc); res[1] = join_fold(res[1], d[1], fc);
                res[2] = join_fold(res[2], d[2], fc); res[3] = join_fold(res[3], d[3], fc);
            }
        }
    }
    if (stage != ALL) return sink;
    const Words product = words(fp.plan.product);
    for (int t = 0; t < batch; ++t) {
        const int64_t *xt = &x[size_t(t) * f.k];
        for (int r = 0; r < f.rows; ++r) {
            size_t i = size_t(t) * f.rows + r;
            Words sum = restore(words(s.residues[i]), product, fp.plan.shift);
            if (!fp.sparse.empty()) {                              // exact remainder  W_lo . x
                i128 extra = 0;
                for (int e = fp.row_start[r]; e < fp.row_start[r + 1]; ++e) extra += i128(fp.sparse[e].lo) * xt[fp.sparse[e].col];
                sum = words((u128(sum.hi) << 64 | sum.lo) + u128(extra));
            }
            out[i] = q48(sum);
            if (raw) (*raw)[i] = sum;
        }
    }
    return 0;
}

// stage breakdown of the baseline path, mirroring modular_project's loops
static void baseline_stages(const Fixture &f, int batch, const std::vector<int64_t> &x, const Plan &plan,
                          const std::vector<int8_t> &weights, Scratch &s, double &enc_ms, double &dot_ms) {
    volatile int64_t sink = 0;
    auto t0 = Clock::now();
    for (size_t c = 0; c < plan.channels.size(); ++c) {
        for (size_t i = 0; i < x.size(); ++i) s.plane[i] = encode(x[i], 0, plan.channels[c].m);
        sink = sink + s.plane[c];
    }
    enc_ms = elapsed(t0);
    t0 = Clock::now();
    int64_t acc = 0;
    for (size_t c = 0; c < plan.channels.size(); ++c)
        for (int r = 0; r < f.rows; ++r) {
            const int8_t *w = &weights[c * f.w.size() + size_t(r) * f.k];
            for (int t = 0; t < batch; ++t) acc += dot8(w, &s.plane[size_t(t) * f.k], f.k);
        }
    sink = sink + acc;
    dot_ms = elapsed(t0);
}
} // namespace folded

int main(int argc, char **argv) {
    using namespace folded;
    try {
        if (argc < 4) throw std::runtime_error("usage: cpu-variants FIXTURE REPS M [M ...]");
        auto f = load_fixture(argv[1]);
        int reps = positive_arg(argv[2], 100000);
        std::vector<int> batches;
        for (int i = 3; i < argc; ++i) batches.push_back(positive_arg(argv[i], 512));
        if (f.rows % 4) throw std::runtime_error("row count must be a multiple of four");

        auto plan = make_plan(f, Bound::shifted_l1);
        auto baseline_w = pack_weights(f, plan);
        auto t0 = Clock::now();
        std::vector<FastPlan> fast;
        fast.push_back(make_fast_plan(f, 0));
        double pack_fast_ms = elapsed(t0);
        fast.push_back(make_fast_plan(f, plan.channels.size() - 1));
        fast.push_back(make_fast_plan(f, plan.channels.size() - 2));
        const char *names[5] = {"upstream", "crt_baseline", "crt_fast", "crt_fast-1", "crt_fast-2"};
#ifdef CRT_DOTPROD
        const char *baseline_backend = "Arm NEON SDOT (2 accumulators)";
#else
        const char *baseline_backend = "portable C++ dot";
#endif
        std::printf("baseline CRT backend: %s | folded kernel: %s\n", baseline_backend, kernel_name);
        std::printf("fast plan weight pack %.3f ms\n", pack_fast_ms);
        for (size_t i = 0; i < fast.size(); ++i)
            std::printf("  %-10s passes=%zu shift/split=%u window_bits=%d product_bits=%d sparse_remainder=%zu  certificate: %s\n",
                        names[2 + i], fast[i].plan.channels.size(), fast[i].plan.shift, bits(fast[i].plan.width),
                        bits(fast[i].plan.product), fast[i].sparse.size(), fast[i].certificate);
        auto samples = sample_file("batch,variant,rep,upstream_ms,crt_ms");
        std::printf("\n%-4s %-5s %12s %12s %10s %10s %10s | %s\n", "M", "reps", "upstream_ms", "crt_baseline", "crt_fast", "fast-1", "fast-2",
                    "upstream/baseline  upstream/fast  upstream/fast-1  upstream/fast-2");
        for (int batch : batches) {
            auto x = batch_inputs(f, batch);
            Scratch s(batch, f);
            FastScratch fs(batch, f);
            std::vector<int64_t> direct(size_t(batch) * f.rows);
            std::vector<uint64_t> out(direct.size());
            std::vector<Words> raw(direct.size());
            // raw-sum gate for every CRT variant
            modular_project(f, batch, x, plan, baseline_w, s, out, &raw);
            check_outputs(f, batch, out, &raw);
            for (auto &fp : fast) {
                std::fill(out.begin(), out.end(), 0xa5a5a5a5a5a5a5a5ull);
                std::fill(raw.begin(), raw.end(), Words{0x5a5a5a5a5a5a5a5aull, 0x5a5a5a5a5a5a5a5aull});
                fast_project(f, batch, x, fp, fs, out, &raw);
                check_outputs(f, batch, out, &raw);
            }
            auto run = [&](int method) {
                auto begin = Clock::now();
                if (method == 0) {
                    for (int t = 0; t < batch; ++t) project(&direct[size_t(t) * f.rows], f.w.data(), &x[size_t(t) * f.k], f.rows, f.k);
                } else if (method == 1) {
                    modular_project(f, batch, x, plan, baseline_w, s, out);
                } else {
                    fast_project(f, batch, x, fast[method - 2], fs, out);
                }
                double ms = elapsed(begin);
                if (method == 0) {
                    for (size_t i = 0; i < direct.size(); ++i)
                        if (uint64_t(direct[i]) != f.oracle[i % f.oracle.size()]) throw std::runtime_error("upstream mismatch");
                } else check_outputs(f, batch, out);
                return ms;
            };
            // The baseline protocol, once per CRT variant: upstream and that variant alternate order
            // for `reps` warmed observations, so each comparison has the same two-method cache footprint.
            const int nv = 4;
            double up[nv], crtm[nv];
            for (int v = 0; v < nv; ++v) {
                std::vector<double> a, b;
                run(0); run(1 + v);
                for (int n = 0; n < reps; ++n) {
                    if (n % 2 == 0) { a.push_back(run(0)); b.push_back(run(1 + v)); }
                    else { b.push_back(run(1 + v)); a.push_back(run(0)); }
                }
                if (samples.is_open()) {
                    for (int n = 0; n < reps; ++n)
                        samples << batch << ',' << names[1 + v] << ',' << n + 1 << ',' << a[n] << ',' << b[n] << '\n';
                    samples.flush();
                }
                up[v] = median(a); crtm[v] = median(b);
            }
            double a = crtm[0];
            std::printf("%-4d %-5d %12.4f %12.4f %10.4f %10.4f %10.4f | %15.3f %14.3f %16.3f %16.3f\n", batch, reps, up[0], crtm[0], crtm[1],
                        crtm[2], crtm[3], up[0] / crtm[0], up[1] / crtm[1], up[2] / crtm[2], up[3] / crtm[3]);
            // stage breakdown (medians of 9)
            std::vector<double> ae, ad, fe, fd, fa;
            for (int n = 0; n < 9; ++n) {
                double e = 0, dd = 0;
                baseline_stages(f, batch, x, plan, baseline_w, s, e, dd);
                ae.push_back(e); ad.push_back(dd);
                auto b0 = Clock::now(); volatile int64_t k1 = fast_project(f, batch, x, fast[0], fs, out, nullptr, ENCODE_ONLY); fe.push_back(elapsed(b0));
                b0 = Clock::now(); volatile int64_t k2 = fast_project(f, batch, x, fast[0], fs, out, nullptr, DOTS_ONLY); fd.push_back(elapsed(b0));
                b0 = Clock::now(); fast_project(f, batch, x, fast[0], fs, out); fa.push_back(elapsed(b0));
                (void)k1; (void)k2;
            }
            std::printf("     stages ms: baseline encode %.4f, dots %.4f, (merge+rest %.4f) | fast encode %.4f, encode+dots %.4f, all %.4f\n",
                        median(ae), median(ad), a - median(ae) - median(ad), median(fe), median(fd), median(fa));
            std::fflush(stdout);
        }
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
