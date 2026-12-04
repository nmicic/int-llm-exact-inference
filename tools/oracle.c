/* Use the upstream implementations, including their rounding and operation order. */
#define main int_llm_program_main
#include "llama_int.c"
#undef main

void convert_bf16(const uint16_t *src, fixed_t *out, int count) {
    for (int i = 0; i < count; ++i) out[i] = bfloat16_to_q1648(src[i]);
}

void normalize_embedding(fixed_t *out, const fixed_t *embedding,
                         const fixed_t *norm, int width) {
    rmsnorm(out, embedding, norm, width);
}

void project(fixed_t *out, const fixed_t *weights, const fixed_t *x,
             int rows, int width) {
    matmul_vec(out, weights, x, rows, width);
}
