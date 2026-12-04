/*
 * narrow_gemv.cu — exact Q16.48 linear layers on a GPU from 2-byte weights
 *
 * What it tests, on real TinyLlama matrices taken from the Q16.48 .mgw image:
 *
 *   exact128   the repo's exact kernel shape (gpu/bench_int64.cu kern_exact128):
 *              int64 weights, 128-bit accumulation, >> 48, one thread per output
 *              walking K serially.                                  8 bytes/weight
 *   narrow16   the same 64 output bits from an int16 main plane + per-row grid
 *              exponent + sparse tail (the lossless narrowing of narrow.h),
 *              same serial-K shape, CUDA cores.                     2 bytes/weight
 *   int8tc     the same 64 output bits from an INT8 GEMM (cuBLASLt, int8 x int8 ->
 *              int32): the weight's two balanced base-256 digits interleaved along
 *              the inner dimension, times the ten digit rows of x, then a small
 *              recombination kernel.                                2 bytes/weight
 *   fp16twin   a float kernel with the identical serial-K loop and half weights
 *              (what a non-exact kernel of the same shape costs)    2 bytes/weight
 *
 * and, in --sweep only (the decode measurement: every matrix of the model, cold):
 *
 *   split-K    exact128 and narrow16 with the K loop cut into parallel chunks that
 *              meet in 64-bit atomics (integer addition is associative)
 *   rows       the narrow product in ONE launch per GEMV: one block per output row
 *              over the INT8 GEMM's own byte plane (k_narrow_rows)
 *   hgemm      cublasHgemm called exactly as the repo's FP16 runtime calls it
 *              (gpu/llama_gpu.cuh lgpu_matmul: W row-major, OP_T)   2 bytes/weight
 *
 * Exactness gate (fail-closed): for every matrix and two input vectors (typical
 * range and full-range adversarial) the outputs of exact128, narrow16 and int8tc
 * must equal the host oracle  (int64)((sum_j (int128) x_j W_ij) >> 48)  bit for bit.
 *
 * Build:
 *   GPU :  nvcc -O3 -arch=sm_120 -I.. narrow_gemv.cu -o narrow_gemv -lcublas -lcublasLt
 *   host:  g++ -O2 -x c++ -DNW_NO_CUDA -I.. narrow_gemv.cu -o narrow_gemv_host
 *          (runs the same per-row arithmetic on the CPU; no CUDA needed)
 * Run:
 *   ./narrow_gemv <model.mgw> [--layer L] [--iters N] [--tokens Mmax]
 *   ./narrow_gemv <model.mgw> --sweep     (all 155 matrices, cold: one token of GEMVs)
 *
 * First GPU run: 2026-12-04 on the RTX 5090 (results/*-gpu-bench.txt).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "narrow_gpu.cuh"

/* ------------------------------------------------------------------ */
/*  .mgw reader (format documented in int-llm/llama_int.c)              */
/* ------------------------------------------------------------------ */
struct MgwHeader { char magic[4]; uint32_t version, endian_tag, num_tensors; uint64_t index_offset, data_offset; uint8_t reserved[32]; };
struct MgwIndex  { char name[64]; uint64_t num_elements, data_offset; uint32_t ndims, shape[2], reserved; };

struct Mgw { const uint8_t *base; size_t size; const MgwHeader *hdr; };

static int mgw_open(Mgw *m, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0) { close(fd); return -1; }
    void *p = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); return -1; }
    m->base = (const uint8_t *)p; m->size = (size_t)sb.st_size; m->hdr = (const MgwHeader *)p;
    if (memcmp(m->hdr->magic, "MGW\0", 4) != 0 || m->hdr->version != 1 || m->hdr->endian_tag != 0x01020304u) {
        fprintf(stderr, "%s: not a host-endian .mgw v1 file\n", path); return -1;
    }
    return 0;
}
static const int64_t *mgw_find(const Mgw *m, const char *name, int *rows, int *cols) {
    for (uint32_t i = 0; i < m->hdr->num_tensors; i++) {
        const MgwIndex *e = (const MgwIndex *)(m->base + m->hdr->index_offset + (size_t)i * 96);
        if (strncmp(e->name, name, 63) == 0 && e->ndims == 2) {
            *rows = (int)e->shape[0]; *cols = (int)e->shape[1];
            return (const int64_t *)(m->base + e->data_offset);
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/*  Host-side preparation of one matrix                                 */
/* ------------------------------------------------------------------ */
struct HostMat {
    const char *name; int N, K, mult;           /* N outputs, K inputs, uses per layer */
    const int64_t *W;                           /* [N][K] in the mmap */
    std::vector<int64_t> Wt;                    /* [K][N] */
    std::vector<int16_t> Wt16;                  /* [K][N] main plane */
    std::vector<int8_t>  Wd;                    /* [N][2K] (hi, lo) for the int8 GEMM */
    std::vector<uint8_t> g;
    std::vector<uint32_t> tptr, tcol;
    std::vector<int64_t> tval;
    double tail_frac;
};

static int prepare(HostMat *h) {
    nw_matrix_t *m = nw_build(h->W, h->N, h->K);
    if (!m) return -1;
    size_t n = (size_t)h->N * h->K;
    h->Wt.resize(n); h->Wt16.resize(n); h->Wd.resize(2 * n);
    for (int i = 0; i < h->N; i++)
        for (int j = 0; j < h->K; j++) {
            const int8_t *p = nw_wptr(m, i, j);
            h->Wt[(size_t)j * h->N + i] = h->W[(size_t)i * h->K + j];
            int nv = (int)p[0] * 256 + p[1];
            if (nv < -32768 || nv > 32767) {
                /* balanced digit pairs reach -32896; an int16 plane does not.  bfloat16-derived
                 * weights never get there (|n| <= 255*128), so this demo simply refuses. */
                fprintf(stderr, "prepare: main-plane value %d does not fit int16\n", nv);
                nw_free(m);
                return -1;
            }
            h->Wt16[(size_t)j * h->N + i] = (int16_t)nv;
            h->Wd[(size_t)i * 2 * h->K + 2 * j] = p[0];
            h->Wd[(size_t)i * 2 * h->K + 2 * j + 1] = p[1];
        }
    h->g.assign(m->g, m->g + h->N);
    h->tptr.assign(m->tail_ptr, m->tail_ptr + h->N + 1);
    h->tcol.assign(m->tail_col, m->tail_col + m->ntail);
    h->tval.assign(m->tail_val, m->tail_val + m->ntail);
    if (h->tcol.empty()) { h->tcol.push_back(0); h->tval.push_back(0); }
    h->tail_frac = (double)m->ntail / (double)n;
    nw_free(m);
    return 0;
}

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ULL; }
static void fill_x(std::vector<int64_t> &x, int kind) {
    for (size_t j = 0; j < x.size(); j++) {
        uint64_t r = rnd();
        x[j] = kind == 0 ? (int64_t)r >> 10                               /* typical: |value| < 32 */
             : (r % 5 == 0 ? INT64_MIN : (r % 5 == 1 ? INT64_MAX : (int64_t)r));   /* adversarial */
    }
}
static void host_oracle(const HostMat *h, const int64_t *x, int64_t *out) {
    for (int i = 0; i < h->N; i++) {
        __int128 acc = 0;
        const int64_t *row = h->W + (size_t)i * h->K;
        for (int j = 0; j < h->K; j++) acc += (__int128)x[j] * row[j];
        out[i] = (int64_t)(acc >> 48);
    }
}
__attribute__((unused))             /* host self-test only */
static void split_x(const std::vector<int64_t> &x, std::vector<uint32_t> &lo, std::vector<int32_t> &hi) {
    lo.resize(x.size()); hi.resize(x.size());
    for (size_t j = 0; j < x.size(); j++) { lo[j] = (uint32_t)x[j]; hi[j] = (int32_t)(x[j] >> 32); }
}

/* host emulation of the int8 GEMM (plain int32 dot products) + recombination (self-test only) */
__attribute__((unused))
static void host_digit_path(const HostMat *h, const int64_t *x, int64_t *out) {
    int K2 = 2 * h->K;
    std::vector<int8_t> A((size_t)NDIG * K2);
    for (int j = 0; j < h->K; j++) digit_rows(x[j], A.data(), 0, K2, j);
    std::vector<int32_t> C((size_t)NDIG * h->N);
    for (int l = 0; l < NDIG; l++)
        for (int i = 0; i < h->N; i++) {
            int32_t s = 0;
            const int8_t *w = h->Wd.data() + (size_t)i * K2;
            const int8_t *a = A.data() + (size_t)l * K2;
            for (int k = 0; k < K2; k++) s += (int32_t)w[k] * a[k];
            C[(size_t)l * h->N + i] = s;
        }
    for (int i = 0; i < h->N; i++)
        out[i] = row_digits(C.data(), 0, h->N, i, h->g.data(), h->tptr.data(), h->tcol.data(),
                            h->tval.data(), x);
}

static int cmp_out(const char *what, const HostMat *h, const int64_t *ref, const int64_t *got) {
    for (int i = 0; i < h->N; i++)
        if (ref[i] != got[i]) {
            printf("  MISMATCH %s %s row %d: ref %lld got %lld\n", h->name, what, i,
                   (long long)ref[i], (long long)got[i]);
            return 1;
        }
    return 0;
}



#ifndef NW_NO_CUDA
/* ------------------------------------------------------------------ */
/*  --sweep: one decoded token of GEMVs, cold                           */
/*  Every per-matrix table above re-runs one matrix, so its weights sit */
/*  in the GPU's caches.  Real decode touches each of the 155 matrices  */
/*  once per token (8.3 GB as int64, 2.1 GB narrow).  This mode uploads */
/*  ALL of them in every representation and times whole passes.         */
/* ------------------------------------------------------------------ */
struct DevMat {
    int N, K, sh;
    int64_t *Wt; int16_t *Wt16; int8_t *Wd;
    half *Whr;                      /* [N][K] row-major: the layout of the repo's FP16 runtime */
    half *Wh;                       /* [K][N]: the other orientation, for comparison */
    uint8_t *g; uint32_t *tp, *tc; int64_t *tv;
    const int64_t *hostW;
};
struct ShapeCtx {
    int N, K, xi;
    I8Plan plan; int8_t *dA; int32_t *dC; unsigned long long *dL; int64_t *dout; half *douth;
    int e_split, e_bs, n_split, n_bs, r_bs;
};
struct XCtx {                       /* one input per inner dimension K */
    int K;
    int64_t *dx, *dxa;              /* typical activations; adversarial (INT64_MIN / INT64_MAX / random) */
    half *dxh;
    std::vector<int64_t> hx, hxa;
};

/* the exact kernels first (SW_EXACT .. SW_INT8TC), then the float baselines */
enum { SW_EXACT, SW_EXACT_SK, SW_NARROW_SK, SW_NARROW_ROWS, SW_INT8TC, SW_HGEMM, SW_HGEMM_CM, SW_N };

static void sweep_launch(int which, const DevMat &m, ShapeCtx &c, const XCtx &x, int adv,
                         cublasHandle_t cb, cublasLtHandle_t lt) {
    const int N = m.N, K = m.K, bs = 128;
    const int64_t *dx = adv ? x.dxa : x.dx;
    dim3 gN((N + bs - 1) / bs), gK((K + bs - 1) / bs);
    switch (which) {
    case SW_EXACT:
        k_exact128<<<gN, bs>>>(m.Wt, dx, c.dout, K, N);
        break;
    case SW_EXACT_SK: {
        int kchunk = (K + c.e_split - 1) / c.e_split, ny = (K + kchunk - 1) / kchunk;
        k_exact128_splitk<<<dim3((N + c.e_bs - 1) / c.e_bs, ny), c.e_bs>>>(m.Wt, dx, c.dL, K, N, kchunk);
        k_combine128<<<gN, bs>>>(c.dL, c.dout, N);
        break;
    }
    case SW_NARROW_SK: {
        int kchunk = (K + c.n_split - 1) / c.n_split, ny = (K + kchunk - 1) / kchunk;
        k_narrow16_splitk<<<dim3((N + c.n_bs - 1) / c.n_bs, ny), c.n_bs>>>(m.Wt16, dx, c.dL, K, N, kchunk);
        k_narrow16_finish<<<gN, bs>>>(c.dL, dx, c.dout, N, m.g, m.tp, m.tc, m.tv);
        break;
    }
    case SW_NARROW_ROWS:
        k_narrow_rows<<<N, c.r_bs>>>(m.Wd, dx, c.dout, K, N, m.g, m.tp, m.tc, m.tv);
        break;
    case SW_INT8TC:
        k_digits<<<gK, bs>>>(dx, c.dA, K, 1);
        i8_run(&c.plan, lt, m.Wd, c.dA, c.dC);
        k_recombine<<<gN, bs>>>(c.dC, dx, c.dout, K, N, 1, m.g, m.tp, m.tc, m.tv);
        break;
    case SW_HGEMM: {                /* the repo's call: lgpu_matmul in gpu/llama_gpu.cuh */
        __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
        cublasHgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, 1, K, &alpha, m.Whr, K, x.dxh, K, &beta, c.douth, N);
        break;
    }
    default: {                      /* same GEMV with W stored [K][N] and no transpose */
        __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
        cublasHgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, K, &alpha, m.Wh, N, x.dxh, K, &beta, c.douth, N);
    }
    }
}

static int cold_sweep(Mgw *mg, int reps) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (%d SMs, compute %d.%d)\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);
    cublasHandle_t cb; cublasCreate(&cb);
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    const char *suffix[7] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    std::vector<DevMat> mats;
    std::vector<ShapeCtx> shapes;
    std::vector<XCtx> xs;
    size_t nweights = 0, bytes64 = 0, bytesn = 0;
    int fails = 0;
    for (int L = 0; ; L++) {
        int found = 0;
        for (int q = 0; q < 8; q++) {
            char name[96];
            if (q < 7) snprintf(name, sizeof(name), "model.layers.%d.%s.weight", L, suffix[q]);
            else if (L == 0) snprintf(name, sizeof(name), "lm_head.weight");
            else continue;
            HostMat h;
            h.name = "sweep"; h.mult = 0;
            h.W = mgw_find(mg, name, &h.N, &h.K);
            if (!h.W) continue;
            found++;
            if (prepare(&h) != 0) { fprintf(stderr, "prepare failed for %s\n", name); return 1; }
            DevMat d;
            d.N = h.N; d.K = h.K; d.hostW = h.W;
            std::vector<half> wh((size_t)h.N * h.K), whr((size_t)h.N * h.K);
            for (int i = 0; i < h.N; i++)
                for (int j = 0; j < h.K; j++) {
                    half v = __float2half((float)((double)h.W[(size_t)i * h.K + j] / 281474976710656.0));
                    wh[(size_t)j * h.N + i] = v;
                    whr[(size_t)i * h.K + j] = v;
                }
            d.Wt = up(h.Wt); d.Wt16 = up(h.Wt16); d.Wd = up(h.Wd); d.Wh = up(wh); d.Whr = up(whr);
            d.g = up(h.g); d.tp = up(h.tptr); d.tc = up(h.tcol); d.tv = up(h.tval);
            d.sh = -1;
            for (size_t k = 0; k < shapes.size(); k++) if (shapes[k].N == d.N && shapes[k].K == d.K) d.sh = (int)k;
            if (d.sh < 0) {
                ShapeCtx c;
                c.N = d.N; c.K = d.K; c.xi = -1;
                for (size_t k = 0; k < xs.size(); k++) if (xs[k].K == d.K) c.xi = (int)k;
                if (c.xi < 0) {
                    XCtx x; x.K = d.K; x.hx.resize((size_t)d.K); fill_x(x.hx, 0);
                    x.hxa.resize((size_t)d.K); fill_x(x.hxa, 1);
                    std::vector<half> xh((size_t)d.K);
                    for (int j = 0; j < d.K; j++) xh[j] = __float2half((float)((double)x.hx[j] / 281474976710656.0));
                    x.dx = up(x.hx); x.dxa = up(x.hxa); x.dxh = up(xh);
                    xs.push_back(x); c.xi = (int)xs.size() - 1;
                }
                int rows1 = (NDIG + 3) / 4 * 4;
                i8_plan(&c.plan, lt, d.N, 2 * d.K, rows1);
                if (!c.plan.ok) { printf("no cuBLASLt int8 plan for %dx%d\n", d.N, d.K); return 1; }
                CK(cudaMalloc(&c.dA, (size_t)rows1 * 2 * d.K)); CK(cudaMemset(c.dA, 0, (size_t)rows1 * 2 * d.K));
                CK(cudaMalloc(&c.dC, (size_t)rows1 * d.N * 4));
                CK(cudaMalloc(&c.dL, (size_t)3 * d.N * 8));
                CK(cudaMemset(c.dL, 0, (size_t)3 * d.N * 8));      /* split-K accumulators start at zero */
                CK(cudaMalloc(&c.dout, (size_t)d.N * 8)); CK(cudaMalloc(&c.douth, (size_t)d.N * 2));
                c.e_split = 16; c.e_bs = 64; c.n_split = 16; c.n_bs = 64; c.r_bs = 128;
                shapes.push_back(c); d.sh = (int)shapes.size() - 1;
            }
            mats.push_back(d);
            nweights += (size_t)h.N * h.K; bytes64 += (size_t)h.N * h.K * 8;
            bytesn += (size_t)h.N * h.K * 2 + h.tval.size() * 12 + (size_t)h.N * 5;
        }
        if (!found) break;
    }
    printf("uploaded %zu matrices, %zu weights: int64 %.2f GB, narrow %.2f GB (plus an int16 and two FP16 copies)\n",
           mats.size(), nweights, bytes64 / 1e9, bytesn / 1e9);

    /* Tune the launch shapes per (N, K), cold: each candidate is timed on a pass over every
     * matrix of that shape (22 or 44 different matrices, or the one 131 MB lm_head plane),
     * best of 3.  Tuning on one re-run matrix (warm) picks shapes that are too small for the
     * memory-bound case. */
    Timer T;
    double rows_fixed[4] = {0, 0, 0, 0};
    for (size_t si = 0; si < shapes.size(); si++) {
        ShapeCtx &c = shapes[si];
        float rows_us[4] = {0, 0, 0, 0};
        for (int which = SW_EXACT_SK; which <= SW_NARROW_ROWS; which++) {
            /* split-K: at most 255 chunks (the 56-bit limb accumulators of the int64 kernel have
             * 8 spare bits) x block size; row kernel: threads per output row */
            static const int SPL[7] = {8, 16, 32, 64, 128, 192, 250}, BSS[3] = {32, 64, 128};
            static const int RBS[4] = {64, 128, 256, 512};
            const int na = which == SW_NARROW_ROWS ? 4 : 7, nb = which == SW_NARROW_ROWS ? 1 : 3;
            float best = 1e30f; int ba = 0, bb = 0;
            for (int a = 0; a < na; a++)
                for (int b = 0; b < nb; b++) {
                    if (which == SW_EXACT_SK) { c.e_split = SPL[a]; c.e_bs = BSS[b]; }
                    else if (which == SW_NARROW_SK) { c.n_split = SPL[a]; c.n_bs = BSS[b]; }
                    else c.r_bs = RBS[a];
                    float cand = 1e30f;
                    for (int r = 0; r < 3; r++) {
                        CK(cudaDeviceSynchronize());
                        T.start();
                        for (size_t k = 0; k < mats.size(); k++)
                            if (mats[k].sh == (int)si) sweep_launch(which, mats[k], c, xs[c.xi], 0, cb, lt);
                        float t = T.stop_us(1);
                        if (t < cand) cand = t;
                    }
                    if (cand < best) { best = cand; ba = a; bb = b; }
                    if (which == SW_NARROW_ROWS) rows_us[a] = cand;
                }
            if (which == SW_EXACT_SK) { c.e_split = SPL[ba]; c.e_bs = BSS[bb]; }
            else if (which == SW_NARROW_SK) { c.n_split = SPL[ba]; c.n_bs = BSS[bb]; }
            else c.r_bs = RBS[ba];
        }
        printf("  shape %5d x %-5d launch shapes: int64 split-K %d chunks x block %d, narrow split-K %d chunks x block %d, "
               "narrow rows %d threads per row\n", c.N, c.K, c.e_split, c.e_bs, c.n_split, c.n_bs, c.r_bs);
        printf("      row kernel, us per pass over this shape's matrices at 64/128/256/512 threads per row: "
               "%.0f / %.0f / %.0f / %.0f\n", rows_us[0], rows_us[1], rows_us[2], rows_us[3]);
        for (int a = 0; a < 4; a++) { rows_fixed[a] += rows_us[a]; }
    }
    printf("  row kernel with ONE block size for every shape, sum of the per-shape passes: "
           "64 -> %.3f ms, 128 -> %.3f ms, 256 -> %.3f ms, 512 -> %.3f ms\n",
           rows_fixed[0] / 1000.0, rows_fixed[1] / 1000.0, rows_fixed[2] / 1000.0, rows_fixed[3] / 1000.0);

    /* exactness, for a typical and an adversarial input: on every matrix, every exact kernel
     * must equal the serial exact128 kernel; on every 8th matrix that reference is itself
     * compared with the host oracle */
    std::vector<int64_t> ref, got;
    size_t host_checked = 0, compared = 0;
    for (int adv = 0; adv < 2; adv++)
        for (size_t k = 0; k < mats.size(); k++) {
            const DevMat &m = mats[k];
            ShapeCtx &c = shapes[m.sh];
            ref.resize((size_t)m.N); got.resize((size_t)m.N);
            sweep_launch(SW_EXACT, m, c, xs[c.xi], adv, cb, lt);
            CK(cudaMemcpy(ref.data(), c.dout, (size_t)m.N * 8, cudaMemcpyDeviceToHost));
            if (k % 8 == 0) {
                HostMat h; h.N = m.N; h.K = m.K; h.W = m.hostW; h.name = "sweep";
                host_oracle(&h, adv ? xs[c.xi].hxa.data() : xs[c.xi].hx.data(), got.data());
                if (memcmp(ref.data(), got.data(), (size_t)m.N * 8) != 0) {
                    fails++; printf("  MISMATCH host oracle, matrix %zu, input %d\n", k, adv);
                }
                host_checked++;
            }
            for (int which = SW_EXACT_SK; which <= SW_INT8TC; which++) {
                sweep_launch(which, m, c, xs[c.xi], adv, cb, lt);
                CK(cudaMemcpy(got.data(), c.dout, (size_t)m.N * 8, cudaMemcpyDeviceToHost));
                if (memcmp(ref.data(), got.data(), (size_t)m.N * 8) != 0) {
                    fails++; printf("  MISMATCH kernel %d, matrix %zu, input %d\n", which, k, adv);
                }
                compared += (size_t)m.N;
            }
        }
    printf("exactness: %zu matrices x 2 inputs (typical, adversarial) x {int64 split-K, narrow split-K, narrow rows, "
           "INT8 GEMM} vs serial exact128: %s (%zu outputs compared); serial exact128 vs host oracle in %zu cases: %s\n",
           mats.size(), fails ? "MISMATCH" : "bit-identical", compared, host_checked, fails ? "see above" : "bit-identical");

    const char *nm[SW_N] = {"exact int64, serial K (repo's exact128 shape)", "exact int64, split-K",
                            "exact narrow, split-K (CUDA cores, 2 launches)",
                            "exact narrow, row kernel (CUDA cores, 1 launch)",
                            "exact narrow, INT8 GEMM (cuBLASLt, 3 launches)",
                            "FP16 cublasHgemm, repo's call (float)", "FP16 cublasHgemm, W as [K][N] (float)"};
    const char *key[SW_N] = {"int64_serial", "int64_splitk", "narrow_splitk", "narrow_rows", "narrow_int8gemm",
                             "fp16_repo_call", "fp16_kn"};
    const double nb = (double)bytesn / nweights;
    const double bpw[SW_N] = {8.0, 8.0, nb, nb, nb, 2.0, 2.0};
    double best[SW_N];
    printf("\none token = one pass over all %zu GEMVs, on-device, %d passes each (best pass):\n", mats.size(), reps);
    printf("  %-48s %8s %10s %10s %10s\n", "kernel", "B/weight", "ms/token", "tok/s", "GB/s read");
    for (int which = 0; which < SW_N; which++) {
        best[which] = 1e30;
        for (int r = -1; r < reps; r++) {
            CK(cudaDeviceSynchronize());
            T.start();
            for (size_t k = 0; k < mats.size(); k++)
                sweep_launch(which, mats[k], shapes[mats[k].sh], xs[shapes[mats[k].sh].xi], 0, cb, lt);
            double ms = T.stop_us(1) / 1000.0;
            if (r >= 0 && ms < best[which]) best[which] = ms;
        }
        printf("  %-48s %8.2f %10.3f %10.0f %10.0f\n", nm[which], bpw[which], best[which], 1000.0 / best[which],
               bpw[which] * nweights / (best[which] * 1e-3) / 1e9);
        printf("COLD:%s_ms=%.4f\n", key[which], best[which]);
    }
    {   /* The paper's scheme at this shape, as a lower bound: 14 int8 GEMMs per matrix over 14
         * one-byte residue planes (dummy data, drawn from a 4 GB pool so they are cold too);
         * no Reduce of x, no epilogue, no CRT reconstruction. */
        const int Q = 14;
        const size_t pool_bytes = (size_t)4 << 30;
        int8_t *pool;
        CK(cudaMalloc(&pool, pool_bytes));
        CK(cudaMemset(pool, 1, pool_bytes));
        std::vector<I8Plan> pc(shapes.size());
        std::vector<int8_t *> dAc(shapes.size());
        std::vector<int32_t *> dCc(shapes.size());
        int okc = 1;
        for (size_t si = 0; si < shapes.size(); si++) {
            i8_plan(&pc[si], lt, shapes[si].N, shapes[si].K, 4);
            okc &= pc[si].ok;
            CK(cudaMalloc(&dAc[si], (size_t)4 * shapes[si].K)); CK(cudaMemset(dAc[si], 1, (size_t)4 * shapes[si].K));
            CK(cudaMalloc(&dCc[si], (size_t)4 * shapes[si].N * 4));
        }
        if (okc) {
            double bc = 1e30;
            size_t off = 0;
            for (int r = -1; r < reps; r++) {
                CK(cudaDeviceSynchronize());
                T.start();
                for (size_t k = 0; k < mats.size(); k++) {
                    size_t sz = (size_t)mats[k].N * mats[k].K;
                    for (int q = 0; q < Q; q++) {
                        if (off + sz > pool_bytes) off = 0;
                        i8_run(&pc[mats[k].sh], lt, pool + off, dAc[mats[k].sh], dCc[mats[k].sh]);
                        off += sz;
                    }
                }
                double ms = T.stop_us(1) / 1000.0;
                if (r >= 0 && ms < bc) bc = ms;
            }
            printf("  %-48s %8.2f %10.3f %10.0f %10.0f\n", "14 residue GEMMs (CRT lower bound, dummy data)", 14.0,
                   bc, 1000.0 / bc, 14.0 * nweights / (bc * 1e-3) / 1e9);
            printf("COLD:crt14_gemms_only_ms=%.4f\n", bc);
            printf("COLD:crt14_vs_int8gemm=%.2f\n", bc / best[SW_INT8TC]);
        }
        cudaFree(pool);
    }
    printf("COLD:int8gemm_vs_int64_serial=%.2f\n", best[SW_EXACT] / best[SW_INT8TC]);
    printf("COLD:int8gemm_vs_int64_splitk=%.2f\n", best[SW_EXACT_SK] / best[SW_INT8TC]);
    {
        double be = best[SW_NARROW_SK];
        if (best[SW_NARROW_ROWS] < be) be = best[SW_NARROW_ROWS];
        if (best[SW_INT8TC] < be) be = best[SW_INT8TC];
        double bf = best[SW_HGEMM] < best[SW_HGEMM_CM] ? best[SW_HGEMM] : best[SW_HGEMM_CM];
        printf("COLD:best_narrow_exact_ms=%.4f\n", be);
        printf("COLD:best_fp16_ms=%.4f\n", bf);
        printf("COLD:best_narrow_exact_vs_best_fp16=%.2f\n", be / bf);
        printf("COLD:best_narrow_exact_vs_int64_splitk=%.2f\n", best[SW_EXACT_SK] / be);
        printf("COLD:int64_splitk_vs_best_fp16=%.2f\n", best[SW_EXACT_SK] / bf);
    }
    if (fails) { printf("\nnarrow_gemv --sweep: FAIL\n"); return 1; }
    printf("\nnarrow_gemv --sweep: PASS (all exact kernels bit-identical on every matrix)\n");
    return 0;
}
#endif

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.mgw> [--layer L] [--iters N] [--tokens M]\n", argv[0]); return 2; }
    int layer = 10, iters = 50, tokens = 1024;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--layer") && i + 1 < argc) layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens = atoi(argv[++i]);
    }
    Mgw mg;
    if (mgw_open(&mg, argv[1]) != 0) return 1;
#ifndef NW_NO_CUDA
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--sweep")) return cold_sweep(&mg, 5);
#endif

    struct { const char *label, *fmt; int mult; } want[] = {
        {"q_o_proj", "model.layers.%d.self_attn.q_proj.weight", 2},
        {"kv_proj", "model.layers.%d.self_attn.k_proj.weight", 2},
        {"gate_up", "model.layers.%d.mlp.gate_proj.weight", 2},
        {"down_proj", "model.layers.%d.mlp.down_proj.weight", 1},
        {"lm_head", "lm_head.weight", 0},
    };
    int fails = 0;
#ifdef NW_NO_CUDA
    printf("HOST SELF-TEST (no GPU): the per-row arithmetic of every kernel, on the CPU\n");
    (void)iters; (void)tokens;
#else
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (%d SMs, compute %d.%d)\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);
    cublasHandle_t cb; cublasCreate(&cb);
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    double tok_us[6] = {0, 0, 0, 0, 0, 0};
    printf("\n%-10s %6s %6s %6s | %9s %9s %9s %9s | %9s %9s | %s\n", "matrix", "N", "K", "tail%",
           "exact128", "narrow16", "int8tc", "rows", "fp16twin", "hgemm", "us per GEMV (M=1, warm), exactness");
#endif

    for (size_t wi = 0; wi < sizeof(want) / sizeof(want[0]); wi++) {
        char name[96];
        snprintf(name, sizeof(name), want[wi].fmt, layer);
        HostMat h;
        h.name = want[wi].label; h.mult = want[wi].mult;
        h.W = mgw_find(&mg, name, &h.N, &h.K);
        if (!h.W) { fprintf(stderr, "tensor %s not found\n", name); return 1; }
        if (prepare(&h) != 0) { fprintf(stderr, "prepare failed for %s\n", name); return 1; }
        std::vector<int64_t> x[2], ref[2];
        for (int k = 0; k < 2; k++) {
            x[k].resize((size_t)h.K); ref[k].resize((size_t)h.N);
            fill_x(x[k], k);
            host_oracle(&h, x[k].data(), ref[k].data());
        }
#ifdef NW_NO_CUDA
        int f0 = fails;
        std::vector<int64_t> got((size_t)h.N);
        for (int k = 0; k < 2; k++) {
            std::vector<uint32_t> xlo; std::vector<int32_t> xhi;
            split_x(x[k], xlo, xhi);
            for (int n = 0; n < h.N; n++) got[n] = row_exact128(h.Wt.data(), x[k].data(), h.K, h.N, n);
            fails += cmp_out("exact128", &h, ref[k].data(), got.data());
            for (int n = 0; n < h.N; n++)
                got[n] = row_narrow16(h.Wt16.data(), xlo.data(), xhi.data(), x[k].data(), h.K, h.N, n,
                                      h.g.data(), h.tptr.data(), h.tcol.data(), h.tval.data());
            fails += cmp_out("narrow16", &h, ref[k].data(), got.data());
            host_digit_path(&h, x[k].data(), got.data());
            fails += cmp_out("int8tc(emulated)", &h, ref[k].data(), got.data());
            for (int n = 0; n < h.N; n++) {                    /* split-K limb arithmetic */
                uint64_t L0 = 0, L1 = 0, L2 = 0, l0, l1, l2;
                for (int k0 = 0; k0 < h.K; k0 += 128) {
                    int k1 = k0 + 128 < h.K ? k0 + 128 : h.K;
                    limbs56(part_exact128(h.Wt.data(), x[k].data(), k0, k1, h.N, n), &l0, &l1, &l2);
                    L0 += l0; L1 += l1; L2 += l2;
                }
                got[n] = w_sar48(unlimbs56(L0, L1, L2));
            }
            fails += cmp_out("exact128 split-K(emulated)", &h, ref[k].data(), got.data());
            for (int n = 0; n < h.N; n++) {                    /* row kernel: 128 threads, 32 tail lanes */
                long long tlo = 0, thi = 0, alo, ahi;
                uint64_t u0 = 0, u1 = 0, u2 = 0, l0, l1, l2;
                for (int t = 0; t < 128; t++) {
                    rows_part(h.Wd.data() + (size_t)n * 2 * h.K, x[k].data(), h.K, t, 128, &alo, &ahi);
                    tlo += alo; thi += ahi;
                }
                for (int lane = 0; lane < 32; lane++) {
                    rows_tail_part(h.tptr.data(), h.tcol.data(), h.tval.data(), x[k].data(), n, lane, &l0, &l1, &l2);
                    u0 += l0; u1 += l1; u2 += l2;
                }
                got[n] = rows_finish(tlo, thi, u0, u1, u2, h.g[n]);
            }
            fails += cmp_out("narrow rows(emulated)", &h, ref[k].data(), got.data());
        }
        printf("  %-10s %6d x %-6d tail %.3f%%  exact128, its split-K limbs, narrow16, narrow rows, int8 digit path: %s\n", h.name,
               h.N, h.K, 100.0 * h.tail_frac, fails == f0 ? "bit-identical to the host oracle" : "MISMATCH");
#else
        int N = h.N, K = h.K, K2 = 2 * K;
        std::vector<half> wh((size_t)N * K);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < K; j++)
                wh[(size_t)j * N + i] = __float2half((float)((double)h.W[(size_t)i * K + j] / 281474976710656.0));
        std::vector<half> whr((size_t)N * K);                 /* row-major, as the repo stores FP16 weights */
        for (int i = 0; i < N; i++)
            for (int j = 0; j < K; j++) whr[(size_t)i * K + j] = wh[(size_t)j * N + i];
        int64_t *dWt = up(h.Wt); int16_t *dWt16 = up(h.Wt16); int8_t *dWd = up(h.Wd);
        half *dWh = up(wh), *dWhr = up(whr);
        uint8_t *dg = up(h.g); uint32_t *dtp = up(h.tptr), *dtc = up(h.tcol); int64_t *dtv = up(h.tval);
        int64_t *dx, *dout; uint32_t *dxlo; int32_t *dxhi; float *dxf, *doutf; half *dxh, *douth;
        int rows1 = (NDIG + 3) / 4 * 4;                       /* digit rows for one token, padded */
        int8_t *dA; int32_t *dC;
        CK(cudaMalloc(&dx, (size_t)K * 8)); CK(cudaMalloc(&dout, (size_t)N * 8));
        CK(cudaMalloc(&dxlo, (size_t)K * 4)); CK(cudaMalloc(&dxhi, (size_t)K * 4));
        CK(cudaMalloc(&dxf, (size_t)K * 4)); CK(cudaMalloc(&doutf, (size_t)N * 4));
        CK(cudaMalloc(&dxh, (size_t)K * 2)); CK(cudaMalloc(&douth, (size_t)N * 2));
        CK(cudaMalloc(&dA, (size_t)rows1 * K2)); CK(cudaMemset(dA, 0, (size_t)rows1 * K2));
        CK(cudaMalloc(&dC, (size_t)rows1 * N * 4));
        I8Plan plan; i8_plan(&plan, lt, N, K2, rows1);
        if (plan.ok) {
            int algo_id = -1; size_t wr = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&plan.heur.algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                                 sizeof(algo_id), &wr);
            printf("  [%s] cuBLASLt int8 plan: algo id %d, workspace %zu bytes\n", h.name, algo_id,
                   (size_t)plan.heur.workspaceSize);
        }
        std::vector<int64_t> got((size_t)N);
        int f0 = fails, bs = 128;
        dim3 gridN((N + bs - 1) / bs), gridK((K + bs - 1) / bs);

        for (int k = 0; k < 2; k++) {                          /* exactness on device */
            CK(cudaMemcpy(dx, x[k].data(), (size_t)K * 8, cudaMemcpyHostToDevice));
            k_exact128<<<gridN, bs>>>(dWt, dx, dout, K, N);
            CK(cudaMemcpy(got.data(), dout, (size_t)N * 8, cudaMemcpyDeviceToHost));
            fails += cmp_out("exact128", &h, ref[k].data(), got.data());
            k_split_x<<<gridK, bs>>>(dx, dxlo, dxhi, K);
            k_narrow16<<<gridN, bs>>>(dWt16, dxlo, dxhi, dx, dout, K, N, dg, dtp, dtc, dtv);
            CK(cudaMemcpy(got.data(), dout, (size_t)N * 8, cudaMemcpyDeviceToHost));
            fails += cmp_out("narrow16", &h, ref[k].data(), got.data());
            if (plan.ok) {
                k_digits<<<gridK, bs>>>(dx, dA, K, 1);
                if (!i8_run(&plan, lt, dWd, dA, dC)) { printf("  cuBLASLt int8 matmul failed\n"); fails++; }
                k_recombine<<<gridN, bs>>>(dC, dx, dout, K, N, 1, dg, dtp, dtc, dtv);
                CK(cudaMemcpy(got.data(), dout, (size_t)N * 8, cudaMemcpyDeviceToHost));
                fails += cmp_out("int8tc", &h, ref[k].data(), got.data());
            }
            k_narrow_rows<<<N, 128>>>(dWd, dx, dout, K, N, dg, dtp, dtc, dtv);
            CK(cudaMemcpy(got.data(), dout, (size_t)N * 8, cudaMemcpyDeviceToHost));
            fails += cmp_out("rows", &h, ref[k].data(), got.data());
        }
        /* timing, typical x */
        CK(cudaMemcpy(dx, x[0].data(), (size_t)K * 8, cudaMemcpyHostToDevice));
        std::vector<float> xf((size_t)K); std::vector<half> xh((size_t)K);
        for (int j = 0; j < K; j++) { xf[j] = (float)((double)x[0][j] / 281474976710656.0); xh[j] = __float2half(xf[j]); }
        CK(cudaMemcpy(dxf, xf.data(), (size_t)K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dxh, xh.data(), (size_t)K * 2, cudaMemcpyHostToDevice));
        Timer T; float us[6] = {0, 0, 0, 0, 0, 0};
        float best;
        for (int which = 0; which < 3; which++) {             /* custom kernels: best of 3 block sizes */
            best = 1e30f;
            for (int b2 = 64; b2 <= 256; b2 *= 2) {
                dim3 gn((N + b2 - 1) / b2), gk((K + b2 - 1) / b2);
                for (int it = -10; it < iters; it++) {
                    if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                    if (which == 0) k_exact128<<<gn, b2>>>(dWt, dx, dout, K, N);
                    else if (which == 1) { k_split_x<<<gk, b2>>>(dx, dxlo, dxhi, K);
                                           k_narrow16<<<gn, b2>>>(dWt16, dxlo, dxhi, dx, dout, K, N, dg, dtp, dtc, dtv); }
                    else k_fp16twin<<<gn, b2>>>(dWh, dxf, doutf, K, N);
                }
                float t = T.stop_us(iters);
                if (t < best) best = t;
            }
            us[which == 2 ? 3 : which] = best;
        }
        if (plan.ok) {
            for (int it = -10; it < iters; it++) {
                if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                k_digits<<<gridK, bs>>>(dx, dA, K, 1);
                i8_run(&plan, lt, dWd, dA, dC);
                k_recombine<<<gridN, bs>>>(dC, dx, dout, K, N, 1, dg, dtp, dtc, dtv);
            }
            us[2] = T.stop_us(iters);
        }
        {   /* cublasHgemm exactly as the repo's FP16 runtime calls it (gpu/llama_gpu.cuh, lgpu_matmul) */
            __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
            for (int it = -10; it < iters; it++) {
                if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                cublasHgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, 1, K, &alpha, dWhr, K, dxh, K, &beta, douth, N);
            }
            us[4] = T.stop_us(iters);
        }
        best = 1e30f;                                         /* row kernel: best of four block sizes */
        for (int b2 = 64; b2 <= 512; b2 *= 2) {
            for (int it = -10; it < iters; it++) {
                if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                k_narrow_rows<<<N, b2>>>(dWd, dx, dout, K, N, dg, dtp, dtc, dtv);
            }
            float t = T.stop_us(iters);
            if (t < best) best = t;
        }
        us[5] = best;
        printf("%-10s %6d %6d %6.3f | %9.1f %9.1f %9.1f %9.1f | %9.1f %9.1f | %s\n", h.name, N, K,
               100.0 * h.tail_frac, us[0], us[1], us[2], us[5], us[3], us[4],
               fails == f0 ? (plan.ok ? "all exact paths bit-identical" : "exact128/narrow16/rows bit-identical; int8tc unavailable")
                           : "MISMATCH");
        int per_tok = h.mult ? 22 * h.mult : 1;
        for (int q = 0; q < 6; q++) tok_us[q] += per_tok * us[q];

        /* Batched tokens (prefill / several sequences): M tokens at once.
         *   int8tc   one int8 GEMM with NDIG*M digit rows (exact, checked for every token)
         *   hgemm    cublasHgemm with M rows, the call of the repo's gpu/bench_int64.cu (float)
         *   CRT-eq   what the residue GEMMs of a one-limb Ozaki-II scheme would cost here:
         *            Q int8 GEMMs of M rows over Q one-byte residue planes of N x K
         *            (timed on dummy residues: no Reduce, no reconstruction -> a lower bound) */
        if (plan.ok && (wi == 0 || wi == 2 || wi == 3)) {
            static const int MS[5] = {1, 8, 64, 256, 1024};
            std::vector<int8_t> dummy((size_t)N * K, 1);
            int8_t *dPlane = up(dummy);
            printf("    %5s | %10s %10s %10s | %10s %10s | %9s %9s  %s\n", "M", "int8tc", "(GEMM)",
                   "hgemm", "CRT-eq x14", "CRT-eq x12", "exact/fp16", "CRT14/dig", "us per call; exactness");
            for (int mi = 0; mi < 5; mi++) {
                int M = MS[mi];
                if (M > tokens) break;
                int rowsM = (NDIG * M + 3) / 4 * 4, rowsC = (M + 3) / 4 * 4;
                std::vector<int64_t> xm((size_t)M * K), refm((size_t)M * N), gotm((size_t)M * N);
                std::vector<half> xmh((size_t)M * K);
                for (int m2 = 0; m2 < M; m2++) {
                    std::vector<int64_t> xv((size_t)K); fill_x(xv, 0);
                    memcpy(&xm[(size_t)m2 * K], xv.data(), (size_t)K * 8);
                    host_oracle(&h, xv.data(), &refm[(size_t)m2 * N]);
                    for (int j = 0; j < K; j++)
                        xmh[(size_t)m2 * K + j] = __float2half((float)((double)xv[j] / 281474976710656.0));
                }
                int64_t *dxm = up(xm), *doutm; int8_t *dAm, *dAc; int32_t *dCm, *dCc; half *dxmh = up(xmh), *dom;
                CK(cudaMalloc(&doutm, (size_t)M * N * 8));
                CK(cudaMalloc(&dAm, (size_t)rowsM * K2)); CK(cudaMemset(dAm, 0, (size_t)rowsM * K2));
                CK(cudaMalloc(&dCm, (size_t)rowsM * N * 4));
                CK(cudaMalloc(&dAc, (size_t)rowsC * K)); CK(cudaMemset(dAc, 1, (size_t)rowsC * K));
                CK(cudaMalloc(&dCc, (size_t)rowsC * N * 4));
                CK(cudaMalloc(&dom, (size_t)M * N * 2));
                I8Plan pm, pc; i8_plan(&pm, lt, N, K2, rowsM); i8_plan(&pc, lt, N, K, rowsC);
                if (pm.ok && pc.ok) {
                    dim3 gkm((unsigned)(((size_t)K * M + bs - 1) / bs)), gnm((unsigned)(((size_t)N * M + bs - 1) / bs));
                    int it_n = M >= 256 ? iters / 5 + 1 : iters;
                    for (int it = -3; it < it_n; it++) {
                        if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                        k_digits<<<gkm, bs>>>(dxm, dAm, K, M);
                        i8_run(&pm, lt, dWd, dAm, dCm);
                        k_recombine<<<gnm, bs>>>(dCm, dxm, doutm, K, N, M, dg, dtp, dtc, dtv);
                    }
                    float t_all = T.stop_us(it_n);
                    CK(cudaMemcpy(gotm.data(), doutm, (size_t)M * N * 8, cudaMemcpyDeviceToHost));
                    int bad = memcmp(gotm.data(), refm.data(), (size_t)M * N * 8) != 0;
                    fails += bad;
                    for (int it = -3; it < it_n; it++) {
                        if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                        i8_run(&pm, lt, dWd, dAm, dCm);
                    }
                    float t_gemm = T.stop_us(it_n);
                    __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
                    for (int it = -3; it < it_n; it++) {
                        if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                        cublasHgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, dWhr, K, dxmh, K, &beta, dom, N);
                    }
                    float t_h = T.stop_us(it_n);
                    for (int it = -3; it < it_n; it++) {
                        if (it == 0) { CK(cudaDeviceSynchronize()); T.start(); }
                        i8_run(&pc, lt, dPlane, dAc, dCc);
                    }
                    float t_c = T.stop_us(it_n);
                    printf("    %5d | %10.1f %10.1f %10.1f | %10.1f %10.1f | %9.2f %9.2f  %s\n", M, t_all,
                           t_gemm, t_h, 14 * t_c, 12 * t_c, t_all / t_h, 14 * t_c / t_all,
                           bad ? "MISMATCH" : "all tokens bit-identical");
                    printf("SWEEP:%s M=%d int8tc_us=%.2f gemm_us=%.2f hgemm_us=%.2f crt14_us=%.2f\n", h.name, M,
                           t_all, t_gemm, t_h, 14 * t_c);
                }
                cudaFree(dxm); cudaFree(doutm); cudaFree(dAm); cudaFree(dCm); cudaFree(dAc); cudaFree(dCc);
                cudaFree(dxmh); cudaFree(dom);
            }
            cudaFree(dPlane);
        }
        cudaFree(dWt); cudaFree(dWt16); cudaFree(dWd); cudaFree(dWh); cudaFree(dWhr); cudaFree(dg); cudaFree(dtp);
        cudaFree(dtc); cudaFree(dtv); cudaFree(dx); cudaFree(dout); cudaFree(dxlo); cudaFree(dxhi);
        cudaFree(dxf); cudaFree(doutf); cudaFree(dxh); cudaFree(douth); cudaFree(dA); cudaFree(dC);
#endif
    }

#ifndef NW_NO_CUDA
    printf("\nSum over one token's GEMVs (22 layers x 7 projections + lm_head) of the per-matrix times above.\n"
           "Each matrix was re-run with its weights cached on the device, so this is NOT the decode cost\n"
           "(--sweep measures that); it is kept for the shape of the kernels and for the batch table.\n");
    const char *nm[6] = {"exact128 (int64, 8 B/w)", "narrow16 (exact, 2 B/w)", "int8tc (exact, 2 B/w)",
                         "fp16twin (float, 2 B/w)", "hgemm (float, 2 B/w)", "rows (exact, 2 B/w)"};
    for (int q = 0; q < 6; q++) printf("RESULT:%-26s %8.3f ms (warm)\n", nm[q], tok_us[q] / 1000.0);
    printf("RESULT:serialK_narrow16_vs_exact128_speedup %.2f\n", tok_us[0] / tok_us[1]);
    printf("RESULT:serialK_narrow16_vs_fp16twin_ratio %.2f   (two serial-K kernels of identical shape, int vs float)\n", tok_us[1] / tok_us[3]);
#endif
    if (fails) { printf("\nnarrow_gemv: FAIL (%d mismatches)\n", fails); return 1; }
    printf("\nnarrow_gemv: PASS (every exact path bit-identical to the host oracle)\n");
    return 0;
}
