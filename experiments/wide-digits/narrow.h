/*
 * narrow.h — lossless narrowing of Q16.48 weight matrices, and exact kernels on it
 *
 * The int-llm oracle (llama_int.c) computes, for every linear layer,
 *
 *     out[i] = (int64)( ( sum_j (int128) x[j] * W[i][j] ) >> 48 )
 *
 * with W stored as int64 Q16.48 (8 bytes per weight).  This header computes the
 * SAME 64 output bits from a 2-byte-per-weight representation.
 *
 * Representation (per row i of W):
 *   - a grid exponent g_i;
 *   - a "main plane": every weight that is n * 2^g_i with n in [-32896, 32639]
 *     is stored as two balanced base-256 digits (hi, lo), n = 256*hi + lo,
 *     hi, lo in [-128, 127]  -> 2 signed bytes per weight;
 *   - a sparse "tail": every other weight is kept verbatim as (column, int64).
 *   The split is lossless for ANY int64 matrix (worst case everything is tail).
 *   For bfloat16-derived weights (8-bit significands) almost everything is main.
 *
 * Exact kernel on an INT8 dot-product unit with INT32 accumulation
 * (AVX-512 VNNI vpdpbusd here; an INT8 tensor-core GEMM is the same scheme):
 *   x' = x + 2^63 (unsigned 64-bit) has 8 unsigned base-256 digits b_0..b_7.
 *       n * x' = sum_{l=0..8} 256^l * ( lo*b_l + hi*b_{l-1} )        (b_-1 = b_8 = 0)
 *   so nine u8 x s8 dot products c_l = sum_j ( lo_j*b_{l,j} + hi_j*b_{l-1,j} )
 *   give  sum_j n_j x_j = sum_l 256^l c_l - 2^63 * sum_j n_j   exactly.
 *   Exactness condition (the accumulator bound, eq. (8) of arXiv:2609.37693):
 *   a 32-bit lane adds 4 products of magnitude <= 255*128 per 32 columns and is
 *   emptied after every column block of 512 columns, so it never exceeds
 *   16 * 4 * 255 * 128 = 2,088,960 < 2^31.  The per-row sums are then carried in
 *   int64 (|c_l| <= cols * 65,280 < 2^36 for cols <= 526,336, the supported limit).
 *
 * All arithmetic after the dot products is done modulo 2^128, exactly like the
 * oracle's __int128 accumulator under -fwrapv, so the result is bit-identical
 * for every input, including inputs that overflow the oracle's accumulator.
 *
 * Memory layout of the main plane (chosen from measurements, see results/):
 *   columns are cut into blocks of NW_CB chunks (512 columns); inside a block the
 *   rows are stored three at a time, interleaved per 32-column chunk
 *   ([row0 chunk][row1 chunk][row2 chunk], 64 bytes each).  A kernel that walks
 *   block by block, three rows at a time, therefore reads the whole matrix as ONE
 *   sequential stream, and the digit planes of the active column block (9 KiB)
 *   stay in the L1 cache.  Both properties matter: with whole rows per pass the
 *   36 KiB of digit planes miss L1 on every pass, the hardware stream prefetcher
 *   loses the weight stream, and the same loop runs at 72 instead of 33 cycles
 *   per 96 weights.
 *
 * C11 + __int128.  The VNNI kernel needs x86-64 with AVX-512 F/BW/VNNI and a
 * GNU-style assembler; without them only the portable scalar kernel is compiled.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NARROW_H
#define NARROW_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__x86_64__) && defined(__GNUC__) && defined(__AVX512F__) && \
    defined(__AVX512BW__) && defined(__AVX512VNNI__)
#include <immintrin.h>
#define NW_HAVE_VNNI 1
#else
#define NW_HAVE_VNNI 0
#endif

typedef __int128          nw_i128;
typedef unsigned __int128 nw_u128;

#define NW_N_MIN      (-32896)     /* -128*256 - 128 */
#define NW_N_MAX      ( 32639)     /*  127*256 + 127 */
#define NW_CHUNK      32           /* weights per 64-byte chunk */
#define NW_GROUP      3            /* rows interleaved per group */
#ifndef NW_CB
#define NW_CB         16           /* chunks per column block (512 columns); any value up to
                                    * NW_MAX_CHUNKS is exact, 16 keeps the digit planes in L1 */
#endif
#define NW_NPOS       9            /* digit positions of n * x' */
#define NW_MAX_CHUNKS 16448        /* 4*255*128*chunks <= 2^31-1 */
#define NW_MAX_G      62

typedef struct {
    int       rows, cols;      /* W is rows x cols: out[rows] = W * x[cols] */
    int       cols_pad;        /* cols rounded up to a multiple of NW_CHUNK */
    int       nchunks;         /* cols_pad / NW_CHUNK */
    int       ngroups;         /* ceil(rows / NW_GROUP) */
    int       nblocks;         /* ceil(nchunks / NW_CB) */
    size_t    block_bytes;     /* bytes of one full column block: ngroups * NW_CB * 192 */
    size_t    wb_bytes;        /* ngroups * nchunks * 192 */
    int8_t   *wb;              /* 64-byte aligned: (hi, lo) per weight, see layout above */
    uint8_t  *g;               /* [rows] grid exponent */
    int64_t  *bsum;            /* [rows] sum_j n_ij over the main plane */
    uint32_t *tail_ptr;        /* [rows + 1] */
    uint32_t *tail_col;        /* [ntail] */
    int64_t  *tail_val;        /* [ntail] verbatim Q16.48 weight */
    size_t    ntail;
    size_t    nnz;             /* nonzero weights in W */
} nw_matrix_t;

/* chunks in column block b (only the last block can be short) */
static inline int nw_block_len(const nw_matrix_t *m, int b) {
    int rem = m->nchunks - b * NW_CB;
    return rem < NW_CB ? rem : NW_CB;
}

/* start of group gi inside column block b */
static inline int8_t *nw_block_group(const nw_matrix_t *m, int b, int gi) {
    return m->wb + (size_t)b * m->block_bytes
                 + (size_t)gi * (size_t)nw_block_len(m, b) * (NW_GROUP * 64);
}

/* address of the (hi, lo) byte pair of weight (i, j) */
static inline int8_t *nw_wptr(const nw_matrix_t *m, int i, int j) {
    int ch = j / NW_CHUNK;
    return nw_block_group(m, ch / NW_CB, i / NW_GROUP)
         + (size_t)(ch % NW_CB) * (NW_GROUP * 64)
         + (size_t)(i % NW_GROUP) * 64 + 2 * (size_t)(j % NW_CHUNK);
}

/* ------------------------------------------------------------------ */
/*  Building                                                           */
/* ------------------------------------------------------------------ */

static inline int nw_fits(int64_t w, int g) {
    if (g > 0 && (w & ((INT64_C(1) << g) - 1)) != 0) return 0;
    int64_t n = w >> g;                       /* exact: low g bits are zero */
    return n >= NW_N_MIN && n <= NW_N_MAX;
}

/* Interval [lo, hi] of grid exponents at which w is representable; lo > hi if none.
 * Fitting is monotone in g (while g <= ctz(w)), so the set is an interval. */
static inline void nw_fit_interval(int64_t w, int *lo, int *hi) {
    uint64_t a = w < 0 ? (uint64_t)0 - (uint64_t)w : (uint64_t)w;
    int tz = __builtin_ctzll((unsigned long long)w);
    int bl = 64 - __builtin_clzll((unsigned long long)a);
    int h = tz < NW_MAX_G ? tz : NW_MAX_G;
    int l = bl - 16; if (l < 0) l = 0;
    while (l <= h && !nw_fits(w, l)) l++;
    *lo = l; *hi = h;
}

static void *nw_xalloc(size_t align, size_t n) {
    if (n == 0) n = align;
    n = (n + align - 1) / align * align;
    void *p = aligned_alloc(align, n);
    if (!p) { abort(); }
    return p;
}

static int nw_hugepages = 1;        /* ask for transparent huge pages for big planes */

/* Big allocations: 2 MiB aligned and marked MADV_HUGEPAGE where available.
 * Purely a memory-system hint; has no effect on results. */
static void *nw_big_alloc(size_t n) {
    const size_t huge = (size_t)2 << 20;
    if (n < 2 * huge || !nw_hugepages) return nw_xalloc(64, n);
    void *p = nw_xalloc(huge, n);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(p, (n + huge - 1) / huge * huge, MADV_HUGEPAGE);
#endif
    return p;
}

static void nw_free(nw_matrix_t *m) {
    if (!m) return;
    free(m->wb); free(m->g); free(m->bsum);
    free(m->tail_ptr); free(m->tail_col); free(m->tail_val);
    free(m);
}

/* Returns NULL if the shape is outside what the kernels guarantee. */
static nw_matrix_t *nw_build(const int64_t *W, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return NULL;
    int cols_pad = (cols + NW_CHUNK - 1) / NW_CHUNK * NW_CHUNK;
    if (cols_pad / NW_CHUNK > NW_MAX_CHUNKS) return NULL;

    nw_matrix_t *m = (nw_matrix_t *)calloc(1, sizeof(*m));
    if (!m) abort();
    m->rows = rows; m->cols = cols; m->cols_pad = cols_pad;
    m->nchunks = cols_pad / NW_CHUNK;
    m->ngroups = (rows + NW_GROUP - 1) / NW_GROUP;
    m->nblocks = (m->nchunks + NW_CB - 1) / NW_CB;
    m->block_bytes = (size_t)m->ngroups * NW_CB * (NW_GROUP * 64);
    m->wb_bytes = (size_t)m->ngroups * m->nchunks * (NW_GROUP * 64);
    size_t wb_bytes = m->wb_bytes;
    m->wb   = (int8_t *)nw_big_alloc(wb_bytes);
    m->g    = (uint8_t *)nw_xalloc(64, (size_t)rows);
    m->bsum = (int64_t *)nw_xalloc(64, (size_t)rows * sizeof(int64_t));
    m->tail_ptr = (uint32_t *)nw_xalloc(64, ((size_t)rows + 1) * sizeof(uint32_t));
    memset(m->wb, 0, wb_bytes);

    size_t cap = 1024, nt = 0;
    uint32_t *tcol = (uint32_t *)malloc(cap * sizeof(uint32_t));
    int64_t  *tval = (int64_t *)malloc(cap * sizeof(int64_t));
    if (!tcol || !tval) abort();

    for (int i = 0; i < rows; i++) {
        const int64_t *row = W + (size_t)i * cols;
        int diff[NW_MAX_G + 2];
        memset(diff, 0, sizeof(diff));
        for (int j = 0; j < cols; j++) {
            int64_t w = row[j];
            if (w == 0) continue;
            int lo, hi;
            nw_fit_interval(w, &lo, &hi);
            if (lo <= hi) { diff[lo]++; diff[hi + 1]--; }
        }
        int best_g = 0, best = -1, run = 0;
        for (int gg = 0; gg <= NW_MAX_G; gg++) {
            run += diff[gg];
            if (run > best) { best = run; best_g = gg; }
        }
        int64_t bs = 0;
        m->tail_ptr[i] = (uint32_t)nt;
        for (int j = 0; j < cols; j++) {
            int64_t w = row[j];
            if (w == 0) continue;
            m->nnz++;
            if (nw_fits(w, best_g)) {
                int32_t n  = (int32_t)(w >> best_g);
                int8_t  lo = (int8_t)(n & 0xff);
                int32_t hi = (n - (int32_t)lo) >> 8;
                int8_t *p = nw_wptr(m, i, j);
                p[0] = (int8_t)hi;
                p[1] = lo;
                bs += n;
            } else {
                if (nt == cap) {
                    cap *= 2;
                    tcol = (uint32_t *)realloc(tcol, cap * sizeof(uint32_t));
                    tval = (int64_t *)realloc(tval, cap * sizeof(int64_t));
                    if (!tcol || !tval) abort();
                }
                tcol[nt] = (uint32_t)j; tval[nt] = w; nt++;
            }
        }
        m->g[i] = (uint8_t)best_g;
        m->bsum[i] = bs;
    }
    m->tail_ptr[rows] = (uint32_t)nt;
    m->tail_col = tcol; m->tail_val = tval; m->ntail = nt;
    return m;
}

/* Bytes the kernels read per matvec (the memory-traffic figure). */
static size_t nw_bytes(const nw_matrix_t *m) {
    return m->wb_bytes
         + (size_t)m->rows * (1 + sizeof(int64_t) + sizeof(uint32_t))
         + m->ntail * (sizeof(uint32_t) + sizeof(int64_t));
}

/* ------------------------------------------------------------------ */
/*  Epilogue shared by both kernels (all modulo 2^128)                 */
/* ------------------------------------------------------------------ */

static inline int64_t nw_finish(const nw_matrix_t *m, int i, nw_u128 main_over_grid,
                                const int64_t *x) {
    nw_u128 S = main_over_grid << m->g[i];
    for (uint32_t e = m->tail_ptr[i]; e < m->tail_ptr[i + 1]; e++)
        S += (nw_u128)((nw_i128)m->tail_val[e] * x[m->tail_col[e]]);
    return (int64_t)((nw_i128)S >> 48);
}

/* ------------------------------------------------------------------ */
/*  Portable scalar kernel: 2 bytes/weight, one int128 MAC per weight  */
/* ------------------------------------------------------------------ */

static void nw_matvec_scalar(int64_t *out, const nw_matrix_t *m, const int64_t *x) {
    for (int gi = 0; gi < m->ngroups; gi++) {
        nw_i128 a0 = 0, a1 = 0, a2 = 0;
        for (int b = 0; b < m->nblocks; b++) {
            const int8_t *q = nw_block_group(m, b, gi);
            int len = nw_block_len(m, b);
            const int64_t *xb = x + (size_t)b * NW_CB * NW_CHUNK;
            int left = m->cols - b * NW_CB * NW_CHUNK;
            for (int c = 0; c < len; c++, q += NW_GROUP * 64, xb += NW_CHUNK, left -= NW_CHUNK) {
                int nt = left < NW_CHUNK ? left : NW_CHUNK;
                for (int t = 0; t < nt; t++) {
                    nw_i128 v = (nw_i128)xb[t];
                    a0 += v * ((int32_t)q[2 * t]       * 256 + q[2 * t + 1]);
                    a1 += v * ((int32_t)q[2 * t + 64]  * 256 + q[2 * t + 65]);
                    a2 += v * ((int32_t)q[2 * t + 128] * 256 + q[2 * t + 129]);
                }
            }
        }
        int i = gi * NW_GROUP;
        out[i] = nw_finish(m, i, (nw_u128)a0, x);
        if (i + 1 < m->rows) out[i + 1] = nw_finish(m, i + 1, (nw_u128)a1, x);
        if (i + 2 < m->rows) out[i + 2] = nw_finish(m, i + 2, (nw_u128)a2, x);
    }
}

/* ------------------------------------------------------------------ */
/*  AVX-512 VNNI kernel                                                */
/* ------------------------------------------------------------------ */

#define NW_NPART 3        /* per-row partial sums carried across column blocks */

typedef struct {
    uint8_t *planes;      /* nchunks * NW_NPOS * 64 bytes, 64-aligned */
    size_t   cap;
    int64_t *part;        /* rows * NW_NPART partial sums */
    size_t   part_cap;
} nw_scratch_t;

static void nw_scratch_reserve(nw_scratch_t *s, int nchunks, int rows) {
    size_t need = (size_t)nchunks * NW_NPOS * 64;
    if (need > s->cap) {
        free(s->planes);
        s->planes = (uint8_t *)nw_xalloc(64, need);
        s->cap = need;
    }
    size_t np = ((size_t)rows + NW_GROUP) * NW_NPART;
    if (np > s->part_cap) {
        free(s->part);
        s->part = (int64_t *)nw_xalloc(64, np * sizeof(int64_t));
        s->part_cap = np;
    }
}

/* Row total from its partial sums.  The nine exact dot products c_0..c_8 are
 * carried as three int64 partials P_k = c_{3k} + 2^8 c_{3k+1} + 2^16 c_{3k+2}
 * (|c_l| <= cols * 2 * 255 * 128 < 2^36 for every supported shape, so |P_k| < 2^53):
 *   sum_l 256^l c_l - 2^63 * bsum  =  P_0 + 2^24 P_1 + 2^48 P_2 - 2^63 * bsum. */
static inline nw_u128 nw_combine(const int64_t part[NW_NPART], int64_t bsum) {
    nw_u128 T = (nw_u128)(nw_i128)part[0]
              + ((nw_u128)(nw_i128)part[1] << 24)
              + ((nw_u128)(nw_i128)part[2] << 48);
    T -= (nw_u128)(nw_i128)bsum << 63;
    return T;
}

/* Digit planes of x' = x + 2^63, interleaved per chunk:
 * planes[(ch*9 + l)*64 + 2t .. +1] = bytes (b_{l-1}, b_l) of x'[ch*32 + t]. */
static void nw_make_planes_ref(uint8_t *planes, const int64_t *x, int cols, int nchunks) {
    for (int ch = 0; ch < nchunks; ch++) {
        for (int t = 0; t < NW_CHUNK; t++) {
            int j = ch * NW_CHUNK + t;
            uint64_t u = j < cols ? (uint64_t)x[j] ^ UINT64_C(0x8000000000000000) : 0;
            for (int l = 0; l < NW_NPOS; l++) {
                uint16_t p = l == 0 ? (uint16_t)(u << 8) : (uint16_t)(u >> (8 * l - 8));
                uint8_t *d = planes + ((size_t)ch * NW_NPOS + l) * 64 + 2 * t;
                d[0] = (uint8_t)(p & 0xff);
                d[1] = (uint8_t)(p >> 8);
            }
        }
    }
}

#if NW_HAVE_VNNI

static void nw_make_planes(uint8_t *planes, const int64_t *x, int cols, int nchunks) {
    const __m512i sign = _mm512_set1_epi64((long long)UINT64_C(0x8000000000000000));
    int full = cols / NW_CHUNK;
    for (int ch = 0; ch < full; ch++) {
        uint8_t *base = planes + (size_t)ch * NW_NPOS * 64;
        for (int q = 0; q < 4; q++) {
            __m512i u = _mm512_xor_si512(
                _mm512_loadu_si512((const void *)(x + ch * NW_CHUNK + q * 8)), sign);
            _mm_storeu_si128((__m128i *)(base + 0 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_slli_epi64(u, 8)));
            _mm_storeu_si128((__m128i *)(base + 1 * 64 + q * 16), _mm512_cvtepi64_epi16(u));
            _mm_storeu_si128((__m128i *)(base + 2 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 8)));
            _mm_storeu_si128((__m128i *)(base + 3 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 16)));
            _mm_storeu_si128((__m128i *)(base + 4 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 24)));
            _mm_storeu_si128((__m128i *)(base + 5 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 32)));
            _mm_storeu_si128((__m128i *)(base + 6 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 40)));
            _mm_storeu_si128((__m128i *)(base + 7 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 48)));
            _mm_storeu_si128((__m128i *)(base + 8 * 64 + q * 16),
                             _mm512_cvtepi64_epi16(_mm512_srli_epi64(u, 56)));
        }
    }
    if (full < nchunks) {            /* ragged last chunk: zero-padded */
        int64_t tmp[NW_CHUNK];
        int rem = cols - full * NW_CHUNK;
        /* padded columns must give x' = 0, i.e. x = -2^63 before the sign flip */
        for (int t = 0; t < NW_CHUNK; t++)
            tmp[t] = t < rem ? x[full * NW_CHUNK + t] : INT64_MIN;
        nw_make_planes_ref(planes + (size_t)full * NW_NPOS * 64, tmp, NW_CHUNK, 1);
    }
}

static inline int64_t nw_hsum(__m512i a) {
    __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a));
    __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a, 1));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
}

static long nw_prefetch_bytes = 0;  /* optional software prefetch distance (0 = off) */

/* One group of three rows.  27 accumulators (zmm0..26), three weight registers
 * (zmm27..29) and one digit-plane register (zmm30): 31 of the 32 zmm registers.
 * Written as one asm block because gcc 13 spills accumulators to the stack when
 * given the same loop as intrinsics (seen during development: the kernel was about
 * 1.7x slower on a cache-resident slice).  The loop is bounded by the single
 * 512-bit multiply per cycle: 27 vpdpbusd per 96 weights.
 * acc receives the 27 accumulators, [row][position] order, 64 bytes each. */
#define NW_Z(n)  "vpxord %%zmm" #n ",%%zmm" #n ",%%zmm" #n "\n\t"
#define NW_P(off, a, b, c) \
    "vmovdqa64 " #off "(%[xp]),%%zmm30\n\t" \
    "vpdpbusd %%zmm27,%%zmm30,%%zmm" #a "\n\t" \
    "vpdpbusd %%zmm28,%%zmm30,%%zmm" #b "\n\t" \
    "vpdpbusd %%zmm29,%%zmm30,%%zmm" #c "\n\t"
#define NW_S(n, off) "vmovdqa64 %%zmm" #n "," #off "(%[acc])\n\t"

static inline void nw_kern3(const int8_t *w, const uint8_t *planes, long nchunks,
                            int32_t *acc, long pf) {
    __asm__ volatile(
        NW_Z(0) NW_Z(1) NW_Z(2) NW_Z(3) NW_Z(4) NW_Z(5) NW_Z(6) NW_Z(7) NW_Z(8)
        NW_Z(9) NW_Z(10) NW_Z(11) NW_Z(12) NW_Z(13) NW_Z(14) NW_Z(15) NW_Z(16) NW_Z(17)
        NW_Z(18) NW_Z(19) NW_Z(20) NW_Z(21) NW_Z(22) NW_Z(23) NW_Z(24) NW_Z(25) NW_Z(26)
        ".p2align 5\n"
        "1:\n\t"
        "vmovdqa64 (%[w]),%%zmm27\n\t"
        "vmovdqa64 64(%[w]),%%zmm28\n\t"
        "vmovdqa64 128(%[w]),%%zmm29\n\t"
        "prefetcht0 (%[w],%[pf])\n\t"
        "prefetcht0 64(%[w],%[pf])\n\t"
        "prefetcht0 128(%[w],%[pf])\n\t"
        NW_P(0, 0, 9, 18)   NW_P(64, 1, 10, 19)  NW_P(128, 2, 11, 20)
        NW_P(192, 3, 12, 21) NW_P(256, 4, 13, 22) NW_P(320, 5, 14, 23)
        NW_P(384, 6, 15, 24) NW_P(448, 7, 16, 25) NW_P(512, 8, 17, 26)
        "add $192,%[w]\n\t"
        "add $576,%[xp]\n\t"
        "dec %[n]\n\t"
        "jnz 1b\n\t"
        NW_S(0, 0)     NW_S(1, 64)    NW_S(2, 128)   NW_S(3, 192)   NW_S(4, 256)
        NW_S(5, 320)   NW_S(6, 384)   NW_S(7, 448)   NW_S(8, 512)
        NW_S(9, 576)   NW_S(10, 640)  NW_S(11, 704)  NW_S(12, 768)  NW_S(13, 832)
        NW_S(14, 896)  NW_S(15, 960)  NW_S(16, 1024) NW_S(17, 1088)
        NW_S(18, 1152) NW_S(19, 1216) NW_S(20, 1280) NW_S(21, 1344) NW_S(22, 1408)
        NW_S(23, 1472) NW_S(24, 1536) NW_S(25, 1600) NW_S(26, 1664)
        : [w] "+r"(w), [xp] "+r"(planes), [n] "+r"(nchunks)
        : [acc] "r"(acc), [pf] "r"(pf)
        : "cc", "memory",
          "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9",
          "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18",
          "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27",
          "zmm28", "zmm29", "zmm30");
}
#undef NW_Z
#undef NW_P
#undef NW_S

/* fold one row's nine accumulators (each: 16 int32 lanes, exact) into its partials */
static inline void nw_fold(const int32_t *acc, int64_t part[NW_NPART]) {
    int64_t c[NW_NPOS];
    for (int l = 0; l < NW_NPOS; l++)
        c[l] = nw_hsum(_mm512_load_si512((const void *)(acc + 16 * l)));
    part[0] += c[0] + c[1] * 256 + c[2] * 65536;
    part[1] += c[3] + c[4] * 256 + c[5] * 65536;
    part[2] += c[6] + c[7] * 256 + c[8] * 65536;
}

/* Row groups [g0, g1) of out = W x, given the digit planes of x.
 * part: caller-provided zeroed scratch, NW_NPART int64 per row of the range. */
static void nw_matvec_vnni_groups(int64_t *out, const nw_matrix_t *m, const int64_t *x,
                                  const uint8_t *planes, int64_t *part, int g0, int g1) {
    int32_t acc[NW_GROUP * NW_NPOS * 16] __attribute__((aligned(64)));
    memset(part, 0, (size_t)(g1 - g0) * NW_GROUP * NW_NPART * sizeof(int64_t));
    for (int b = 0; b < m->nblocks; b++) {
        int len = nw_block_len(m, b);
        const uint8_t *pl = planes + (size_t)b * NW_CB * NW_NPOS * 64;
        const int8_t *w = nw_block_group(m, b, g0);
        int64_t *pp = part;
        for (int gi = g0; gi < g1; gi++) {
            nw_kern3(w, pl, len, acc, nw_prefetch_bytes);
            nw_fold(acc, pp);
            nw_fold(acc + NW_NPOS * 16, pp + NW_NPART);
            nw_fold(acc + 2 * NW_NPOS * 16, pp + 2 * NW_NPART);
            w += (size_t)len * (NW_GROUP * 64);
            pp += NW_GROUP * NW_NPART;
        }
    }
    int i1 = g1 * NW_GROUP < m->rows ? g1 * NW_GROUP : m->rows;
    for (int i = g0 * NW_GROUP; i < i1; i++)
        out[i] = nw_finish(m, i, nw_combine(part + (size_t)(i - g0 * NW_GROUP) * NW_NPART,
                                            m->bsum[i]), x);
}

static void nw_matvec_vnni(int64_t *out, const nw_matrix_t *m, const int64_t *x,
                           nw_scratch_t *s) {
    nw_scratch_reserve(s, m->nchunks, m->rows);
    nw_make_planes(s->planes, x, m->cols, m->nchunks);
    nw_matvec_vnni_groups(out, m, x, s->planes, s->part, 0, m->ngroups);
}

#endif /* NW_HAVE_VNNI */

#endif /* NARROW_H */
