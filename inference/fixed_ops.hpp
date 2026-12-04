#pragma once
#include "q16_scale.hpp"
#ifdef __CUDACC__
#include "device_math.cuh"
#define WIDTH_MATH __device__
#else
#include "fp_math.h"
#define WIDTH_MATH
#endif

// Both formats use the same integer transcendental primitives. Q16.16 keeps
// guard precision within rsqrt, exp and SiLU, then rounds their results.
template <class T> struct FixedOps;
template <> struct FixedOps<int64_t> {
    WIDTH_MATH static int64_t mul(int64_t a, int64_t b) { return fp_mul(a, b); }
    WIDTH_MATH static int64_t add(int64_t a, int64_t b) { return a + b; }
    WIDTH_MATH static int64_t sub(int64_t a, int64_t b) { return a - b; }
    WIDTH_MATH static int64_t dot(fp_i128 sum) { return int64_t(sum >> 48); }
    WIDTH_MATH static int64_t inverse(fp_i128 squares, int dim) {
        return fp_inv_sqrt(int64_t((squares >> 48) / dim) + INT64_C(2814749767));
    }
    WIDTH_MATH static int64_t exp_diff(int64_t x, int64_t maxval) { return fp_safe_exp(x - maxval); }
    WIDTH_MATH static int64_t probability(int64_t x, int64_t sum) { return fp_div(x, sum); }
    WIDTH_MATH static int64_t silu(int64_t x) { return fp_silu(x); }
    WIDTH_MATH static int64_t finish_value(int64_t sum) { return sum; }
};

template <> struct FixedOps<int32_t> {
    WIDTH_MATH static int32_t mul(int32_t a, int32_t b) { return clamp_q16((int64_t(a) * b) >> 16); }
    WIDTH_MATH static int32_t add(int32_t a, int32_t b) { return clamp_q16(int64_t(a) + b); }
    WIDTH_MATH static int32_t sub(int32_t a, int32_t b) { return clamp_q16(int64_t(a) - b); }
    WIDTH_MATH static int32_t dot(fp_i128 sum) { return clamp_q16(sum >> 16); }
    WIDTH_MATH static int32_t inverse(fp_i128 squares, int dim) {
        return inverse_of_mean((squares << 16) / dim);
    }
    // inverse() for dim = 2^log_dim. The sum of squares is nonnegative, so the
    // truncating quotient equals the shift and no 128-bit division is needed.
    WIDTH_MATH static int32_t inverse_shift(fp_i128 squares, int log_dim) {
        return inverse_of_mean((squares << 16) >> log_dim);
    }
    WIDTH_MATH static int32_t inverse_of_mean(fp_i128 mean) {
        mean += INT64_C(2814749767);
        int scale = 0;
        while (mean > INT64_MAX) {
            mean >>= 2;
            ++scale;
        }
        return to_q16(fp_inv_sqrt(int64_t(mean)) >> scale);
    }
    WIDTH_MATH static int32_t exp_diff(int32_t x, int32_t maxval) {
        return to_q16(fp_safe_exp(widen_q16(sub(x, maxval))));
    }
    WIDTH_MATH static int32_t probability(int32_t x, int64_t sum) {
        return int32_t((int64_t(x) << 16) / sum);
    }
    WIDTH_MATH static int32_t silu(int32_t x) { return to_q16(fp_silu(widen_q16(x))); }
    WIDTH_MATH static int32_t finish_value(int64_t sum) { return clamp_q16(sum); }
};
#undef WIDTH_MATH
