/*
 * llama_narrow.c — int-llm's llama_int with a switchable linear-layer kernel
 *
 * This file #includes the repo's llama_int.c after three mechanical hooks have
 * been applied to a COPY of it (patches/llama_int_hooks.patch; the repo itself is
 * never modified):
 *   1. the body of matmul_vec() is kept, renamed matmul_vec_oracle();
 *   2. main() is renamed llama_int_main();
 *   3. llama_forward() hands its raw logits to NW_LOGITS_HOOK.
 * Everything else — tokenizer, RMSNorm, RoPE, attention, SwiGLU, sampling, the
 * 80-token gate, the profiler — is the repo's code, unchanged.
 *
 * Environment:
 *   NW_MODE=oracle   matmul_vec -> the repo's own kernel (default)
 *   NW_MODE=vnni     matmul_vec -> narrow AVX-512 VNNI kernel (2 bytes/weight)
 *   NW_MODE=scalar   matmul_vec -> narrow portable scalar kernel
 *   NW_MODE=check    run oracle AND both narrow kernels on every call and abort on
 *                    the first output that differs by a single bit
 *   NW_MODE=gpu      (builds with -DNW_WITH_GPU, linked with gpu/narrow_gpu_backend.cu)
 *                    matmul_vec -> exact GEMV on INT8 tensor cores; the rest of the
 *                    forward pass stays on the CPU (a hybrid, one round trip per layer)
 *   NW_MODE=gpucheck run oracle AND the GPU path on every call, abort on any difference
 *   NW_GPU_KERNEL    int8gemm (default) or rows: which exact GPU kernel the backend uses
 *   NW_HASH_TRACE=f  write one FNV-1a-64 hash of the raw int64 logits per forward
 *                    call to file f (same hash function as the repo's determinism gate)
 *   NW_THREADS=n     (builds with -fopenmp only) split the rows of every matmul over
 *                    n threads, in oracle and vnni modes alike; default 1 = serial
 *
 * The narrow form of a weight matrix is built the first time the matrix is used
 * and cached by its address, so non-oracle modes are only allowed where weight
 * addresses are stable for the whole run: --native (mmap) with --benchmark or
 * --generate.  Anything else is refused rather than risk a stale cache.
 */
#define NW_MATMUL_PROTO \
    static void matmul_vec(fixed_t *out, const int64_t *weight, const fixed_t *in, int M, int N); \
    static void nw_logits_hook(const fixed_t *logits, int n);
#define NW_LOGITS_HOOK(l, n) nw_logits_hook((l), (n))

#include "llama_int_patched.c"

#include "narrow.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static int nwd_threads = 1;

#ifdef NW_WITH_GPU
int nwg_init(void);
const char *nwg_device_name(void);
const char *nwg_kernel_name(void);
void *nwg_upload(const int64_t *W, int rows, int cols, size_t *bytes_out, size_t *tail_out);
void nwg_matvec(void *handle, const int64_t *x, int64_t *out);
#endif

enum { NWM_ORACLE, NWM_SCALAR, NWM_VNNI, NWM_CHECK, NWM_GPU, NWM_GPUCHECK };
static int nwd_mode = NWM_ORACLE;
static const char *nwd_mode_name = "oracle";

/* ---- registry: weight address -> narrow matrix ------------------------- */
#define NWD_SLOTS 1024
typedef struct {
    const int64_t *W;
    int M, N;
    uint64_t fp;
    nw_matrix_t *nw;          /* host narrow form (scalar / vnni / check modes) */
    void *gh;                 /* device narrow form (gpu modes) */
} nwd_entry_t;
static nwd_entry_t nwd_tab[NWD_SLOTS];
static int nwd_count = 0;
static nw_scratch_t nwd_scratch __attribute__((unused));
static double nwd_t_build = 0, nwd_t_kernel = 0;
static long nwd_calls = 0, nwd_checked = 0;
static size_t nwd_weights = 0, nwd_bytes = 0, nwd_tail = 0, nwd_weights_per_call_total = 0;

static double nwd_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

/* 64 strided samples: catches a reused address holding different weights */
static uint64_t nwd_fingerprint(const int64_t *W, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    size_t step = n / 64 ? n / 64 : 1;
    for (size_t k = 0; k < n; k += step) { h ^= (uint64_t)W[k]; h *= 1099511628211ULL; }
    h ^= (uint64_t)W[n - 1]; h *= 1099511628211ULL;
    return h;
}

static nwd_entry_t *nwd_lookup(const int64_t *W, int M, int N) {
    size_t n = (size_t)M * N;
    unsigned slot = (unsigned)(((uintptr_t)W >> 6) * 2654435761u) % NWD_SLOTS;
    for (;;) {
        nwd_entry_t *e = &nwd_tab[slot];
        if (e->W == W) {
            if (e->M != M || e->N != N || e->fp != nwd_fingerprint(W, n)) {
                fprintf(stderr, "llama_narrow: weight address %p changed contents or shape; "
                        "refusing to use a stale narrow matrix\n", (const void *)W);
                exit(3);
            }
            return e;
        }
        if (e->W == NULL) {
            if (nwd_count >= NWD_SLOTS / 2) { fprintf(stderr, "llama_narrow: registry full\n"); exit(3); }
            double t0 = nwd_now();
            if (nwd_mode == NWM_GPU || nwd_mode == NWM_GPUCHECK) {
#ifdef NW_WITH_GPU
                size_t gb = 0, gt = 0;
                e->gh = nwg_upload(W, M, N, &gb, &gt);
                if (!e->gh) { fprintf(stderr, "llama_narrow: GPU upload of %dx%d failed\n", M, N); exit(3); }
                nwd_bytes += gb; nwd_tail += gt;
#endif
            } else {
                e->nw = nw_build(W, M, N);
                if (!e->nw) { fprintf(stderr, "llama_narrow: shape %dx%d unsupported\n", M, N); exit(3); }
                nwd_bytes += nw_bytes(e->nw); nwd_tail += e->nw->ntail;
            }
            nwd_t_build += nwd_now() - t0;
            e->W = W; e->M = M; e->N = N; e->fp = nwd_fingerprint(W, n);
            nwd_count++;
            nwd_weights += n;
            return e;
        }
        slot = (slot + 1) % NWD_SLOTS;
    }
}

static void matmul_vec(fixed_t *out, const int64_t *weight, const fixed_t *in, int M, int N) {
    if (nwd_mode == NWM_ORACLE) {
        double t0 = nwd_now();
#ifdef _OPENMP
        if (nwd_threads > 1) {
#pragma omp parallel num_threads(nwd_threads)
            {
                int t = omp_get_thread_num(), T = omp_get_num_threads();
                int r0 = (int)((long)M * t / T), r1 = (int)((long)M * (t + 1) / T);
                if (r1 > r0) matmul_vec_oracle(out + r0, weight + (size_t)r0 * N, in, r1 - r0, N);
            }
        } else
#endif
        matmul_vec_oracle(out, weight, in, M, N);
        nwd_t_kernel += nwd_now() - t0;
        nwd_calls++;
        nwd_weights_per_call_total += (size_t)M * N;
        return;
    }
    nwd_entry_t *e = nwd_lookup(weight, M, N);
    double t0 = nwd_now();
    if (nwd_mode == NWM_SCALAR) {
        nw_matvec_scalar(out, e->nw, in);
    } else if (nwd_mode == NWM_VNNI) {
#if NW_HAVE_VNNI
#ifdef _OPENMP
        if (nwd_threads > 1) {
            const nw_matrix_t *m = e->nw;
            nw_scratch_reserve(&nwd_scratch, m->nchunks, m->rows);
            nw_make_planes(nwd_scratch.planes, in, m->cols, m->nchunks);
#pragma omp parallel num_threads(nwd_threads)
            {
                int t = omp_get_thread_num(), T = omp_get_num_threads();
                int g0 = (int)((long)m->ngroups * t / T), g1 = (int)((long)m->ngroups * (t + 1) / T);
                if (g1 > g0)
                    nw_matvec_vnni_groups(out, m, in, nwd_scratch.planes,
                                          nwd_scratch.part + (size_t)g0 * NW_GROUP * NW_NPART, g0, g1);
            }
        } else
#endif
        nw_matvec_vnni(out, e->nw, in, &nwd_scratch);
#endif
    } else if (nwd_mode == NWM_GPU) {
#ifdef NW_WITH_GPU
        nwg_matvec(e->gh, in, out);
#endif
    } else if (nwd_mode == NWM_GPUCHECK) {
#ifdef NW_WITH_GPU
        fixed_t *ref = (fixed_t *)checked_malloc((size_t)M * sizeof(fixed_t), "nw_check_ref");
        matmul_vec_oracle(ref, weight, in, M, N);
        memset(out, 0x5a, (size_t)M * sizeof(fixed_t));
        nwg_matvec(e->gh, in, out);
        if (memcmp(ref, out, (size_t)M * sizeof(fixed_t)) != 0) {
            fprintf(stderr, "llama_narrow: CHECK FAILED (gpu) on %dx%d matmul #%ld\n", M, N, nwd_calls);
            exit(4);
        }
        free(ref);
        nwd_checked++;
#endif
    } else {
        fixed_t *ref = (fixed_t *)checked_malloc((size_t)M * sizeof(fixed_t), "nw_check_ref");
        matmul_vec_oracle(ref, weight, in, M, N);
        nw_matvec_scalar(out, e->nw, in);
        if (memcmp(ref, out, (size_t)M * sizeof(fixed_t)) != 0) {
            fprintf(stderr, "llama_narrow: CHECK FAILED (scalar) on %dx%d matmul #%ld\n", M, N, nwd_calls);
            exit(4);
        }
#if NW_HAVE_VNNI
        memset(out, 0x5a, (size_t)M * sizeof(fixed_t));
        nw_matvec_vnni(out, e->nw, in, &nwd_scratch);
        if (memcmp(ref, out, (size_t)M * sizeof(fixed_t)) != 0) {
            fprintf(stderr, "llama_narrow: CHECK FAILED (vnni) on %dx%d matmul #%ld\n", M, N, nwd_calls);
            exit(4);
        }
#endif
        free(ref);
        nwd_checked++;
    }
    nwd_t_kernel += nwd_now() - t0;
    nwd_calls++;
    nwd_weights_per_call_total += (size_t)M * N;
}

/* ---- logits hash (FNV-1a 64 over little-endian int64 bytes, as fp_determinism.c) ---- */
static FILE *nwd_trace = NULL;
static uint64_t nwd_hash_all = 1469598103934665603ULL;
static long nwd_forwards = 0;

static void nw_logits_hook(const fixed_t *logits, int n) {
    nwd_forwards++;
    if (!nwd_trace) return;
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++) {
        uint64_t u = (uint64_t)logits[i];
        for (int b = 0; b < 8; b++) { h ^= u & 0xff; h *= 1099511628211ULL; u >>= 8; }
    }
    fprintf(nwd_trace, "%ld %016llx\n", nwd_forwards, (unsigned long long)h);
    for (int b = 0; b < 8; b++) { nwd_hash_all ^= (h >> (8 * b)) & 0xff; nwd_hash_all *= 1099511628211ULL; }
}

int main(int argc, char **argv) {
    const char *mode = getenv("NW_MODE");
    if (mode && strcmp(mode, "oracle") != 0) {
        if (strcmp(mode, "scalar") == 0) nwd_mode = NWM_SCALAR;
        else if (strcmp(mode, "vnni") == 0) nwd_mode = NWM_VNNI;
        else if (strcmp(mode, "check") == 0) nwd_mode = NWM_CHECK;
        else if (strcmp(mode, "gpu") == 0) nwd_mode = NWM_GPU;
        else if (strcmp(mode, "gpucheck") == 0) nwd_mode = NWM_GPUCHECK;
        else { fprintf(stderr, "llama_narrow: unknown NW_MODE '%s'\n", mode); return 2; }
        nwd_mode_name = mode;
        if (nwd_mode == NWM_VNNI && !NW_HAVE_VNNI) {
            fprintf(stderr, "llama_narrow: this build has no AVX-512 VNNI kernel\n");
            return 2;
        }
        if (nwd_mode == NWM_GPU || nwd_mode == NWM_GPUCHECK) {
#ifdef NW_WITH_GPU
            if (nwg_init() != 0) { fprintf(stderr, "llama_narrow: no usable CUDA device\n"); return 2; }
#else
            fprintf(stderr, "llama_narrow: this build has no GPU backend (-DNW_WITH_GPU)\n");
            return 2;
#endif
        }
        int native = 0, okmode = 0;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--native") == 0) native = 1;
            if (strcmp(argv[i], "--benchmark") == 0 || strcmp(argv[i], "--generate") == 0 ||
                strcmp(argv[i], "--prompt") == 0) okmode = 1;
            if (strcmp(argv[i], "--verify") == 0) okmode = -100;
        }
        if (!native || okmode <= 0) {
            fprintf(stderr, "llama_narrow: NW_MODE=%s needs --native with --benchmark/--generate "
                    "(stable weight addresses); refusing\n", mode);
            return 2;
        }
    }
    const char *thr = getenv("NW_THREADS");
    if (thr && atoi(thr) > 1) {
#ifdef _OPENMP
        nwd_threads = atoi(thr);
#else
        fprintf(stderr, "llama_narrow: NW_THREADS needs a build with -fopenmp\n");
        return 2;
#endif
    }
    const char *trace = getenv("NW_HASH_TRACE");
    if (trace && *trace) {
        nwd_trace = fopen(trace, "w");
        if (!nwd_trace) { perror(trace); return 2; }
    }

    int rc = llama_int_main(argc, argv);

    printf("\nNW:mode=%s\n", nwd_mode_name);
    printf("NW:threads=%d\n", nwd_threads);
    printf("NW:vnni_compiled=%d\n", NW_HAVE_VNNI);
    printf("NW:forward_calls=%ld\n", nwd_forwards);
    printf("NW:matmul_calls=%ld\n", nwd_calls);
    printf("NW:matmul_seconds=%.4f\n", nwd_t_kernel);
    if (nwd_forwards > 0) {
        printf("NW:matmul_ms_per_forward=%.3f\n", 1e3 * nwd_t_kernel / nwd_forwards);
        printf("NW:weights_per_forward=%zu\n", nwd_weights_per_call_total / (size_t)nwd_forwards);
    }
    if (nwd_mode != NWM_ORACLE) {
        printf("NW:narrow_matrices=%d\n", nwd_count);
        printf("NW:narrow_build_seconds=%.3f\n", nwd_t_build);
        printf("NW:oracle_weight_bytes=%zu\n", nwd_weights * sizeof(int64_t));
        printf("NW:narrow_weight_bytes=%zu\n", nwd_bytes);
        printf("NW:tail_fraction=%.6f\n", nwd_weights ? (double)nwd_tail / nwd_weights : 0.0);
    }
    if (nwd_mode == NWM_CHECK)
        printf("NW:matmuls_checked_bit_for_bit=%ld (oracle vs narrow scalar%s; any mismatch aborts)\n",
               nwd_checked, NW_HAVE_VNNI ? " vs narrow VNNI" : "");
#ifdef NW_WITH_GPU
    if (nwd_mode == NWM_GPU || nwd_mode == NWM_GPUCHECK)
        printf("NW:gpu_device=%s\nNW:gpu_kernel=%s\n", nwg_device_name(), nwg_kernel_name());
    if (nwd_mode == NWM_GPUCHECK)
        printf("NW:matmuls_checked_bit_for_bit=%ld (CPU oracle vs the GPU kernel above; any mismatch aborts)\n",
               nwd_checked);
#endif
    if (nwd_trace) {
        fclose(nwd_trace);
        printf("LOGITS_HASH=%016llx forwards=%ld\n", (unsigned long long)nwd_hash_all, nwd_forwards);
    }
    return rc;
}
