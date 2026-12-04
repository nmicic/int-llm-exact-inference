#pragma once
#include "spike.hpp"
#include "model.h"
#include <utility>

namespace crt {
inline std::pair<int,int> matrix_shape(Shape shape, Matrix matrix) {
    switch (matrix) {
    case KEY: case VALUE: return {shape.kv_heads * shape.head_dim, shape.dim};
    case GATE: case UP: return {shape.intermediate, shape.dim};
    case DOWN: return {shape.dim, shape.intermediate};
    case HEAD: return {shape.vocab, shape.dim};
    default: return {shape.dim, shape.dim};
    }
}

// Any activation of the selected signed width is admissible. Scan for the common
// factor and the largest unshifted row L1. The factor divides every row sum.
template<class Storage>
inline Plan full_plan(const Storage *host, int rows, int k, unsigned input_bits = 64) {
    if (uint64_t(k) * 128 * 128 > INT32_MAX) throw std::runtime_error("INT32 residue dot may overflow");
    uint64_t low_bits = 0;
    u128 max_row = 0;
    for (int row = 0; row < rows; ++row) {
        u128 sum = 0;
        for (int j = 0; j < k; ++j) {
            int64_t w = host[size_t(row) * k + j];
            low_bits |= uint64_t(w);
            sum += magnitude(w);
        }
        max_row = std::max(max_row, sum);
    }
    unsigned shift = low_bits ? unsigned(__builtin_ctzll(low_bits)) : 0;
    if (max_row > UINT64_MAX) throw std::runtime_error("unshifted dot could exceed signed 128 bits");
    u128 bound = max_row >> shift;
    return plan_for_window(shift, bound << input_bits);
}
} // namespace crt
