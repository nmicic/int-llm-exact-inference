#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int dim, heads, kv_heads, head_dim, layers, intermediate, vocab, context;
} Shape;
enum Matrix { QUERY, KEY, VALUE, OUTPUT, GATE, UP, DOWN, HEAD };
Shape model_open(const char *file, int context);
const int64_t *model_weight(int layer, enum Matrix which);
const int64_t *model_norm(int layer, int post_attention);
const int64_t *model_embedding(void);
// Negative fraction denotes wide Q16.48 storage. Nonnegative fractions
// identify signed int16 codes provided by the native MGWI loader.
int model_projection_fraction(int layer, enum Matrix which);
int model_norm_fraction(int layer, int post_attention);
int model_embedding_fraction(void);
const int64_t *model_trig(int sine);
int64_t model_attention_scale(void);
void model_reference(const int *ids, int count, int start, int64_t *last);
void model_close(void);

#ifdef __cplusplus
}
#endif
