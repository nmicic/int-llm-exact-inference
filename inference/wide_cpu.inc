// Q16.48 full-model CPU runner. Included beside the upstream loader so normalization,
// RoPE, softmax, and the KV layout use the same primitives as the serial reference.
#include "narrow.h"
#ifdef _OPENMP
#include <omp.h>
#endif

enum { DIGIT_TOKEN_TILE = 16, DIGIT_GROUP_TILE = 8 };
static struct {
    nw_matrix_t **matrices;
    int matrix_count, token_major;
    fixed_t *workspace, *hidden, *normalized, *query, *attention, *delta, *gate, *up, *scores;
    fixed_t scale;
#if NW_HAVE_VNNI
    uint8_t *planes;
    int64_t *partials;
#endif
} digits;

static int digit_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void wide_digits_init(Shape shape, int batch, int token_major) {
    digits.token_major = token_major;
    digits.matrix_count = shape.layers * 7 + 1;
    digits.matrices = checked_malloc((size_t)digits.matrix_count * sizeof(*digits.matrices), "digit matrices");
    unsigned long long bytes = 0, tail = 0, weights = 0;
    #pragma omp parallel for schedule(dynamic) reduction(+:bytes,tail,weights)
    for (int i = 0; i < digits.matrix_count; i++) {
        int layer = i / 7;
        enum Matrix kind = layer == shape.layers ? HEAD : (enum Matrix)(i % 7);
        int rows = kind == KEY || kind == VALUE ? shape.kv_heads * shape.head_dim :
                   kind == GATE || kind == UP ? shape.intermediate : kind == HEAD ? shape.vocab : shape.dim;
        int cols = kind == DOWN ? shape.intermediate : shape.dim;
        nw_matrix_t *matrix = nw_build(model_weight(layer, kind), rows, cols);
        if (!matrix) { fprintf(stderr, "unsupported wide digit matrix shape\n"); exit(1); }
        digits.matrices[i] = matrix;
        bytes += nw_bytes(matrix);
        tail += matrix->ntail;
        weights += (size_t)rows * cols;
    }
    const size_t width = (size_t)(token_major ? 1 : batch);
    const size_t hidden = width * shape.dim, inner = width * shape.intermediate;
    digits.workspace = checked_malloc((5 * hidden + 2 * inner) * sizeof(fixed_t), "digit forward workspace");
    digits.hidden = digits.workspace;
    digits.normalized = digits.hidden + hidden;
    digits.query = digits.normalized + hidden;
    digits.attention = digits.query + hidden;
    digits.delta = digits.attention + hidden;
    digits.gate = digits.delta + hidden;
    digits.up = digits.gate + inner;
    digits.scores = checked_malloc((size_t)digit_threads() * shape.context * sizeof(fixed_t), "digit attention scores");
    digits.scale = model_attention_scale();
#if NW_HAVE_VNNI
    size_t tokens = width < DIGIT_TOKEN_TILE ? width : DIGIT_TOKEN_TILE;
    size_t max_chunks = (shape.intermediate + NW_CHUNK - 1) / NW_CHUNK;
    digits.planes = nw_xalloc(64, tokens * max_chunks * NW_NPOS * 64);
    digits.partials = nw_xalloc(64, (size_t)(shape.vocab + NW_GROUP) * NW_NPART * sizeof(int64_t));
#endif
    printf("wide_digit_vnni %d threads %d projection_weights %llu tail_entries %llu projection_layout_bytes %llu\n",
           NW_HAVE_VNNI, digit_threads(), weights, tail, bytes);
}

static void digit_project(const nw_matrix_t *matrix, const fixed_t *x, int batch, fixed_t *out) {
#if NW_HAVE_VNNI
    const size_t stride = (size_t)matrix->nchunks * NW_NPOS * 64;
    if (batch == 1) {
        nw_make_planes(digits.planes, x, matrix->cols, matrix->nchunks);
        #pragma omp parallel
        {
            int rank = 0, workers = 1;
#ifdef _OPENMP
            rank = omp_get_thread_num();
            workers = omp_get_num_threads();
#endif
            int first = matrix->ngroups * rank / workers, end = matrix->ngroups * (rank + 1) / workers;
            if (first < end)
                nw_matvec_vnni_groups(out, matrix, x, digits.planes,
                    digits.partials + (size_t)first * NW_GROUP * NW_NPART, first, end);
        }
        return;
    }
    // A worker keeps its row tile hot while applying it to up to 16 prompt positions.
    #pragma omp parallel
    {
        for (int start = 0; start < batch; start += DIGIT_TOKEN_TILE) {
            int count = batch - start < DIGIT_TOKEN_TILE ? batch - start : DIGIT_TOKEN_TILE;
            #pragma omp for schedule(static)
            for (int t = 0; t < count; t++)
                nw_make_planes(digits.planes + (size_t)t * stride, x + (size_t)(start+t) * matrix->cols,
                               matrix->cols, matrix->nchunks);
            #pragma omp for schedule(static)
            for (int group = 0; group < matrix->ngroups; group += DIGIT_GROUP_TILE) {
                int end = group + DIGIT_GROUP_TILE < matrix->ngroups ? group + DIGIT_GROUP_TILE : matrix->ngroups;
                int64_t *part = digits.partials + (size_t)group * NW_GROUP * NW_NPART;
                for (int t = 0; t < count; t++)
                    nw_matvec_vnni_groups(out + (size_t)(start+t) * matrix->rows, matrix,
                        x + (size_t)(start+t) * matrix->cols, digits.planes + (size_t)t * stride, part, group, end);
            }
        }
    }
#else
    #pragma omp parallel for schedule(static) if(batch > 1)
    for (int t = 0; t < batch; t++)
        nw_matvec_scalar(out + (size_t)t * matrix->rows, matrix, x + (size_t)t * matrix->cols);
#endif
}

static void digit_attend(int layer, int pos, int batch) {
    const llama_config_t *c = &model.cfg;
    const int hd = c->head_dim, nh = c->num_heads, nkv = c->num_kv_heads;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < batch; t++) {
        for (int h = 0; h < nh; h++) {
            int rank = 0;
#ifdef _OPENMP
            rank = omp_get_thread_num();
#endif
            fixed_t *scores = digits.scores + (size_t)rank * c->max_seq_len;
            const fixed_t *q = digits.query + (size_t)t * c->hidden_dim + h * hd;
            fixed_t *out = digits.attention + (size_t)t * c->hidden_dim + h * hd;
            const int offset = (h / (nh / nkv)) * hd, count = pos + t + 1;
            for (int p = 0; p < count; p++) {
                const fixed_t *key = kv_key_at(&model.kv, layer, p) + offset;
                int128_t dot = 0;
                for (int j = 0; j < hd; j++) dot += (int128_t)q[j] * key[j];
                scores[p] = fp_mul((fixed_t)(dot >> FP_PRECISION), digits.scale);
            }
            softmax(scores, count);
            memset(out, 0, (size_t)hd * sizeof(*out));
            for (int p = 0; p < count; p++) {
                const fixed_t *value = kv_value_at(&model.kv, layer, p) + offset;
                for (int j = 0; j < hd; j++) out[j] += fp_mul(scores[p], value[j]);
            }
        }
    }
}

static void digit_forward_block(const int *ids, int batch, int pos, fixed_t *logits) {
    const llama_config_t *c = &model.cfg;
    const int dim = c->hidden_dim, inner = c->intermediate_dim, hd = c->head_dim;
    for (int t = 0; t < batch; t++)
        memcpy(digits.hidden + (size_t)t * dim, model.embed_tokens + (size_t)ids[t] * dim, dim * sizeof(fixed_t));
    for (int l = 0; l < c->num_layers; l++) {
        nw_matrix_t **w = digits.matrices + l * 7;
        #pragma omp parallel for if(batch > 1)
        for (int t = 0; t < batch; t++)
            rmsnorm(digits.normalized + (size_t)t * dim, digits.hidden + (size_t)t * dim, model_norm(l, 0), dim);
        digit_project(w[QUERY], digits.normalized, batch, digits.query);
        digit_project(w[KEY], digits.normalized, batch, kv_key_at(&model.kv, l, pos));
        digit_project(w[VALUE], digits.normalized, batch, kv_value_at(&model.kv, l, pos));
        #pragma omp parallel for if(batch > 1)
        for (int t = 0; t < batch; t++) {
            for (int h = 0; h < c->num_heads; h++)
                rope_apply(&model.rope, digits.query + (size_t)t * dim + h * hd, pos + t);
            for (int h = 0; h < c->num_kv_heads; h++)
                rope_apply(&model.rope, kv_key_at(&model.kv, l, pos+t) + h * hd, pos+t);
        }
        digit_attend(l, pos, batch);
        digit_project(w[OUTPUT], digits.attention, batch, digits.delta);
        #pragma omp parallel for if(batch > 1)
        for (int t = 0; t < batch; t++) {
            fixed_t *hidden = digits.hidden + (size_t)t * dim;
            for (int j = 0; j < dim; j++) hidden[j] += digits.delta[(size_t)t * dim + j];
            rmsnorm(digits.normalized + (size_t)t * dim, hidden, model_norm(l, 1), dim);
        }
        digit_project(w[GATE], digits.normalized, batch, digits.gate);
        digit_project(w[UP], digits.normalized, batch, digits.up);
        #pragma omp parallel for if(batch > 1)
        for (int i = 0; i < batch * inner; i++)
            digits.gate[i] = fp_mul(fp_silu(digits.gate[i]), digits.up[i]);
        digit_project(w[DOWN], digits.gate, batch, digits.delta);
        #pragma omp parallel for if(batch > 1)
        for (int i = 0; i < batch * dim; i++) digits.hidden[i] += digits.delta[i];
    }
    if (logits) {
        rmsnorm(digits.normalized, digits.hidden + (size_t)(batch-1) * dim, model.final_norm, dim);
        digit_project(digits.matrices[digits.matrix_count-1], digits.normalized, 1, logits);
    }
}

void wide_digits_forward(const int *ids, int count, int pos, int64_t *last) {
    if (digits.token_major) {
        // Both policies compute only the final vocabulary head.
        for (int t = 0; t < count; t++)
            digit_forward_block(ids+t, 1, pos+t, t+1 == count ? last : NULL);
    } else {
        digit_forward_block(ids, count, pos, last);
    }
}

static void wide_digits_close(void) {
    for (int i = 0; i < digits.matrix_count; i++) nw_free(digits.matrices[i]);
    free(digits.matrices);
    free(digits.workspace);
    free(digits.scores);
#if NW_HAVE_VNNI
    free(digits.planes);
    free(digits.partials);
#endif
    memset(&digits, 0, sizeof(digits));
}
