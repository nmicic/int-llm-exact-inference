#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define WIDTH_HD __host__ __device__
#else
#define WIDTH_HD
#endif

template <class Integer> WIDTH_HD inline int32_t clamp_q16(Integer value) {
    if (value > INT32_MAX)
        return INT32_MAX;
    if (value < INT32_MIN)
        return INT32_MIN;
    return int32_t(value);
}

// Nearest grid point, ties away from zero, signed-int32 saturation.
WIDTH_HD inline int32_t to_q16(int64_t value) {
    uint64_t mag = value < 0 ? uint64_t(0) - uint64_t(value) : uint64_t(value);
    int64_t code = int64_t((mag + (uint64_t(1) << 31)) >> 32);
    return clamp_q16(value < 0 ? -code : code);
}
WIDTH_HD inline int64_t widen_q16(int32_t value) {
    return int64_t(value) * INT64_C(4294967296);
}
#undef WIDTH_HD
