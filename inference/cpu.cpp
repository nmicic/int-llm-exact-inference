#include "model.h"
#include "plan.hpp"
#include "cpu_folded.hpp"
#include <array>
#include <cstdio>
#include <memory>
#include <omp.h>
#include <unordered_map>

extern "C" void serial_matvec(int64_t *, const int64_t *, const int64_t *, int, int);
using namespace crt;

using Aligned = std::unique_ptr<int8_t, decltype(&std::free)>;
static Aligned buffer(size_t n) {
    void *p = nullptr;
    if (posix_memalign(&p, 64, n)) throw std::bad_alloc();
    return Aligned(static_cast<int8_t *>(p), &std::free);
}
struct Packed {
    Plan plan;
    std::vector<folded::FoldC> fold;
    Aligned planes{nullptr, &std::free};
};
static std::unordered_map<const int64_t *, Packed> matrices;
static Aligned inputs{nullptr, &std::free};
static bool enabled, use_crt;

extern "C" int parallel_active(void) { return enabled; }

void parallel_init(Shape s, bool crt_backend) {
    enabled = true;
    use_crt = crt_backend;
    std::printf("threads %d\n", omp_get_max_threads());
    if (!use_crt) return;
    size_t bytes = 0;
    for (int layer = 0; layer <= s.layers; ++layer) {
        for (int i = layer == s.layers ? HEAD : QUERY; i <= (layer == s.layers ? HEAD : DOWN); ++i) {
            const int64_t *host = model_weight(layer, Matrix(i));
            auto [rows, k] = matrix_shape(s, Matrix(i));
            auto &w = matrices[host];
            w.plan = full_plan(host, rows, k);
            w.fold = folded::make_fold(w.plan);
            size_t count = size_t(k) * rows;
            int passes = int(w.fold.size());
            w.planes = buffer(count * passes);
            bytes += count * passes;
            #pragma omp parallel for collapse(2) schedule(static)
            for (int c = 0; c < passes; ++c) {
                for (int row = 0; row < rows; row += 4) {
                    size_t start = size_t(row) * k;
                    folded::encode_plane(host + start, size_t(4)*k, w.plan.shift, w.fold[c],
                                         w.planes.get() + c * count + start, folded::biased_weights);
                }
            }
        }
    }
    inputs = buffer(size_t(16)*s.intermediate);
    std::printf("projections %zu resident_matrix_bytes %zu\n", matrices.size(), bytes);
}

extern "C" void parallel_matvec(int64_t *out, const int64_t *weights, const int64_t *x, int rows, int k) {
    if (!use_crt) {
        #pragma omp parallel
        {
            int workers = omp_get_num_threads(), rank = omp_get_thread_num();
            int first = (rows/4 * rank / workers) * 4, end = (rows/4 * (rank+1) / workers) * 4;
            if (first < end) serial_matvec(out + first, weights + size_t(first) * k, x, end-first, k);
        }
        return;
    }
    const auto &w = matrices.at(weights);
    int passes = int(w.fold.size());
    std::array<int32_t,16> sums{};
    for (int c = 0; c < passes; ++c) {
        int8_t *plane = inputs.get() + c*k;
        folded::encode_plane(x, k, 0, w.fold[c], plane, false);
        if (folded::biased_weights) sums[c] = std::accumulate(plane, plane+k, 0);
    }
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; row += 4) {
        std::array<u128,4> residue{};
        for (int c = 0; c < passes; ++c) {
            int32_t dots[4];
            folded::dot4(w.planes.get() + (size_t(c)*rows + row)*k, inputs.get()+c*k, k, sums[c], dots);
            for (int d = 0; d < 4; ++d) residue[d] = folded::join_fold(residue[d], dots[d], w.fold[c]);
        }
        for (int d = 0; d < 4; ++d)
            out[row+d] = int64_t(q48(restore(words(residue[d]), words(w.plan.product), w.plan.shift)));
    }
}
