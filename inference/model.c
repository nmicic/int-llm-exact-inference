// Load the native layout and expose the pinned, unmodified serial forward as an oracle.
#define main int_llm_program_main
#include "llama_int.c"
#undef main
#include "model.h"

#ifdef INFERENCE_OMP
extern int parallel_active(void);
extern void parallel_matvec(int64_t *, const int64_t *, const int64_t *, int, int);
#define matmul_vec parallel_matvec
#define transformer_layer_forward parallel_layer
#define llama_forward parallel_forward
#include "parallel_forward.inc"
#undef llama_forward
#undef transformer_layer_forward
#undef matmul_vec
void serial_matvec(int64_t *out, const int64_t *w, const int64_t *x, int rows, int k) {
    matmul_vec(out, w, x, rows, k);
}
#endif

static llama_model_t model;

Shape model_open(const char *file, int context) {
    struct stat input;
    if (stat(file, &input)) { perror(file); exit(1); }
    int from_st = S_ISDIR(input.st_mode);
    if (from_st) {
        if (load_config_json(file, &model.cfg)) {
            fprintf(stderr, "expected config.json in the SafeTensors model directory\n");
            exit(1);
        }
    } else if (mgw_load(&model, file)) exit(1);
    llama_config_t *c = &model.cfg;
    if (c->hidden_dim != 2048 || c->num_layers != 22 || c->intermediate_dim != 5632 ||
        c->num_heads != 32 || c->num_kv_heads != 4 || c->head_dim != 64 ||
        c->vocab_size != 32000 || context <= 0 || context > c->max_seq_len) {
        fprintf(stderr, "expected TinyLlama 1.1B and a supported context length\n");
        exit(1);
    }
    if (from_st) {
        static const char tail[] = "/model.safetensors";
        size_t length = strlen(file) + sizeof(tail);
        char *path = checked_malloc(length, "SafeTensors filename");
        snprintf(path, length, "%s%s", file, tail);
        st_model_init(&model.st_model);
        if (st_model_load_shard(&model.st_model, path) || llama_load_global_weights(&model) ||
            llama_cache_all_layers(&model)) exit(1);
        free(path);
    }
    c->max_seq_len = context;
    rope_init(&model.rope, c);
    if (kv_cache_init(&model.kv, c) || llama_init_scratch(&model)) exit(1);
    return (Shape){c->hidden_dim, c->num_heads, c->num_kv_heads, c->head_dim,
                   c->num_layers, c->intermediate_dim, c->vocab_size, context};
}

const int64_t *model_weight(int layer, enum Matrix which) {
    if (which == HEAD) return model.lm_head;
    const layer_weights_t *w = model.cached_layers + layer;
    const int64_t *matrices[] = {w->q_proj, w->k_proj, w->v_proj, w->o_proj,
                                 w->gate_proj, w->up_proj, w->down_proj};
    return matrices[which];
}
const int64_t *model_norm(int layer, int post_attention) {
    if (layer == model.cfg.num_layers) return model.final_norm;
    return post_attention ? model.cached_layers[layer].post_attn_norm :
                            model.cached_layers[layer].input_layernorm;
}
const int64_t *model_embedding(void) { return model.embed_tokens; }
int model_projection_fraction(int layer, enum Matrix which) {
#ifdef INFERENCE_MGWI
    if (model.packed_int16) {
        if (which == HEAD) return model.lm_head_bits;
        const layer_weights_t *w = model.cached_layers + layer;
        const int fractions[] = {w->q_proj_bits, w->k_proj_bits, w->v_proj_bits, w->o_proj_bits,
                                  w->gate_proj_bits, w->up_proj_bits, w->down_proj_bits};
        return fractions[which];
    }
#endif
    return -1;
}
int model_norm_fraction(int layer, int post_attention) {
#ifdef INFERENCE_MGWI
    if (model.packed_int16) {
        if (layer == model.cfg.num_layers) return model.final_norm_bits;
        return post_attention ? model.cached_layers[layer].post_attn_norm_bits :
                                model.cached_layers[layer].input_layernorm_bits;
    }
#endif
    return -1;
}
int model_embedding_fraction(void) {
#ifdef INFERENCE_MGWI
    if (model.packed_int16) return model.embed_tokens_bits;
#endif
    return -1;
}
const int64_t *model_trig(int sine) { return sine ? model.rope.sin_table : model.rope.cos_table; }
int64_t model_attention_scale(void) { return fp_inv_sqrt(fp_from_int(model.cfg.head_dim)); }

void model_reference(const int *ids, int count, int start, int64_t *last) {
    for (int t = 0; t < count; ++t) {
#ifdef INFERENCE_OMP
        fixed_t *logits = (parallel_active() ? parallel_forward : llama_forward)(&model, ids[t], start + t);
#else
        fixed_t *logits = llama_forward(&model, ids[t], start + t);
#endif
        if (!logits) exit(1);
        if (t + 1 == count) memcpy(last, logits, model.cfg.vocab_size * sizeof(*last));
        free(logits);
    }
}
#ifdef INFERENCE_WIDE_DIGITS
#include "wide_cpu.inc"
#endif
void model_close(void) {
#ifdef INFERENCE_WIDE_DIGITS
    wide_digits_close();
#endif
    kv_cache_free(&model.kv);
    rope_free(&model.rope);
    free(model.scratch_buf);
    if (model.native_loaded) {
        munmap(model.native_mmap, model.native_mmap_size);
    } else {
        for (int l = 0; l < model.cfg.num_layers; ++l) free_layer_weights(&model.cached_layers[l]);
        if (!model.lm_head_tied) free(model.lm_head);
        free(model.embed_tokens);
        free(model.final_norm);
        st_model_free(&model.st_model);
    }
    free(model.cached_layers);
}
