// Memory read bandwidth of this host: every OpenMP thread sums its own slice
// of a large buffer with 64-byte loads. A bandwidth-bound kernel can be judged
// against the best rate printed here.
//
// Usage: read-bandwidth [GIB=2] [REPS=5] [PREFETCH_BYTES=0]
// Run with OMP_NUM_THREADS, OMP_PROC_BIND=close and OMP_PLACES=cores as the kernel under study.
#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
    size_t huge = (size_t)1 << 21;
    size_t bytes = (size_t)((argc > 1 ? atof(argv[1]) : 2.0) * (1u << 30)) & ~(huge - 1);
    int reps = argc > 2 ? atoi(argv[2]) : 5, ahead = argc > 3 ? atoi(argv[3]) : 0;
    uint8_t *buffer = aligned_alloc(huge, bytes);
    if (!buffer || bytes < huge) return 1;
    madvise(buffer, bytes, MADV_HUGEPAGE);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < bytes; i += 4096) memset(buffer + i, (int)(i >> 12), 4096);
    double best = 0;
    uint64_t checksum = 0;
    for (int r = 0; r < reps; ++r) {
        uint64_t total = 0;
        double start = now();
#pragma omp parallel reduction(+ : total)
        {
            int threads = omp_get_num_threads(), me = omp_get_thread_num();
            size_t low = bytes / threads * me & ~(size_t)127;
            size_t high = me + 1 == threads ? bytes : bytes / threads * (me + 1) & ~(size_t)127;
#ifdef __AVX512F__
            __m512i a = _mm512_setzero_si512(), b = a;
            for (size_t i = low; i + 128 <= high; i += 128) {
                if (ahead) _mm_prefetch((const char *)buffer + i + ahead, _MM_HINT_T0);
                a = _mm512_add_epi64(a, _mm512_load_si512(buffer + i));
                b = _mm512_add_epi64(b, _mm512_load_si512(buffer + i + 64));
            }
            total += _mm512_reduce_add_epi64(_mm512_add_epi64(a, b));
#else
            for (size_t i = low; i + 8 <= high; i += 8) {
                uint64_t word;
                memcpy(&word, buffer + i, 8);
                total += word;
            }
#endif
        }
        double rate = bytes / (now() - start) / 1e9;
        if (rate > best) best = rate;
        checksum = total;
    }
    printf("threads %d bytes %zu prefetch %d checksum %llu best_GB_per_s %.2f\n", omp_get_max_threads(), bytes, ahead,
           (unsigned long long)checksum, best);
    return 0;
}
