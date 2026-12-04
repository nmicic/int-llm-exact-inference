#pragma once
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(CRT_SCALAR)
#include <arm_neon.h>
#define CRT_DOTPROD 1
#endif

static int32_t dot8(const int8_t *w, const int8_t *x, int k) {
    int j = 0;
    int32_t s = 0;
#ifdef CRT_DOTPROD
    int32x4_t a = vdupq_n_s32(0), b = a;
    for (; j+31 < k; j+=32) {
        a = vdotq_s32(a, vld1q_s8(w+j), vld1q_s8(x+j));
        b = vdotq_s32(b, vld1q_s8(w+j+16), vld1q_s8(x+j+16));
    }
    s = vaddvq_s32(vaddq_s32(a,b));
#endif
    for (; j < k; ++j) s += int32_t(w[j]) * int32_t(x[j]);
    return s;
}
