#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define CLEAR_STDIN() do { int ch; while ((ch = getchar()) != '\n' && ch != EOF); } while(0)

#ifdef _WIN32
#define ALIGNED_MALLOC(size, align) _aligned_malloc((size), (align))
#define ALIGNED_FREE(p) _aligned_free(p)
#else
static inline void *aligned_malloc_shim(size_t size, size_t align) {
    void *p;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    return p;
}
#define ALIGNED_MALLOC(size, align) aligned_malloc_shim((size), (align))
#define ALIGNED_FREE(p) free(p)
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#else
static inline int    omp_get_max_threads(void) { return 1; }
static inline int    omp_get_num_procs(void)   { return 1; }
static inline void   omp_set_num_threads(int n) { (void)n; }
static inline double omp_get_wtime(void) { return (double)clock() / CLOCKS_PER_SEC; }
#endif

/*
 * PH5-Mac: on macOS/POSIX, clock() returns process CPU time summed across
 * ALL threads (POSIX semantics), not wall-clock elapsed time -- confirmed
 * empirically before this run (a 4-thread parallel workload showed clock()
 * report ~4x the 1-thread value while omp_get_wtime() stayed flat). On
 * Windows/MinGW, clock() behaves like wall-clock time instead, which is why
 * the Windows session's clock()-based numbers show real speedups. To get
 * valid wall-clock timings on this Mac, every clock()/CLOCKS_PER_SEC pair
 * inside the PH5 multi-core experiment block below (only) has been replaced
 * with omp_get_wtime(); nothing else in this file -- including the three
 * new OpenMP functions themselves -- was changed from the original
 * matrix_mult_v2.c. See phase5_results_mac.md for the full writeup.
 */

void fill(double* x, int n) {

    int i;
    for (i=0, n=n*n; i<n; i++, x++)
        *x = ((double) (1 + rand() % 12345)) / ((double) (1 + rand() % 6789));
}

int compare_matrices(const double *c1, const double *c2, int count) {
    int i;
    for (i = 0; i < count; i++)
        if (fabs((c1[i] - c2[i]) / c1[i]) > 1E-9)
            return 0;
    return 1;
}

void matrix_mult_index (int n, double* a, double* b, double* c) {
  int i, j, k;
  for (i=0; i<n; i++)
    for (j=0; j<n; j++) {
      c[i*n+j] =0;
      for(k = 0; k < n; k++)
        c[i*n+j] += a[i*n+k] * b[k*n+j];
    }
}

void matrix_mult_ptr_reg (int n, double* a, double* b, double* c) {
    register double cij;
    register double *at, *bt;
    register int i, j, k;
    for (i=0; i<n; i++, a+=n)
        for (j = 0; j < n; j++, c++) {
            cij = 0;
            for(k = 0, at = a, bt = &b[j]; k < n; k++, at++, bt+=n)
                cij += *at * *bt;
            *c = cij;
        }
}

void matrix_mult_ptr_no_reg (int n, double* a, double* b, double* c) {
    double cij;
    double *at, *bt;
    int i, j, k;
    for (i=0; i<n; i++, a+=n)
        for (j = 0; j < n; j++, c++) {
            cij = 0;
            for(k = 0, at = a, bt = &b[j]; k < n; k++, at++, bt+=n)
                cij += *at * *bt;
            *c = cij;
        }
}


void matrix_mult_transpose(int n, double *a, double *b, double *c)
{
    register int i, j, k;
    register double cij;
    register double *at, *bt;
    register double *bT = (double *)ALIGNED_MALLOC(n * n * sizeof(double), 64 /*sizeof(double)*/);
    if (bT == NULL)
    {
        printf("Memory Allocation Error\n\n");
        return;
    }

    // transpose
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (i = 0; i < n; i++, a += n)
        for (j = 0; j < n; j++, c++)
        {
            cij = 0;
            for (k = 0, at = a, bt = &bT[j * n]; k < n; k++, at++, bt++)
                cij += *at * *bt;
            *c = cij;
        }

    ALIGNED_FREE(bT);
}

void matrix_mult_block(int n, int block_size, double *a, double *b, double *c)
{
    register int i, j, k, ii, jj, kk;
    register double cij;
    register double *at, *bt;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            c[i * n + j] = 0;

    for (ii = 0; ii < n; ii += block_size)         // A block row
        for (jj = 0; jj < n; jj += block_size)     // B block column
            for (kk = 0; kk < n; kk += block_size) // A block column and B block row
                                                   // inside block iteration
                for (i = ii; i < ii + block_size && i < n; i++)
                    for (j = jj; j < jj + block_size && j < n; j++)
                    {
                        // load cij into register to avoid multiple memory access
                        cij = c[i * n + j];
                        for (k = kk, at = &a[i * n + kk], bt = &b[kk * n + j]; k < kk + block_size && k < n; k++, at++, bt += n)
                            cij += *at * *bt;
                        // store cij back to memory after the block is done
                        c[i * n + j] = cij;
                    }
}

void matrix_mult_unroll_1(int n, double *a, double *b, double *c) {
    register double cij0;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)ALIGNED_MALLOC(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];
    for (i = 0; i < n; i++, a += n)
        for (j = 0; j < n; j++, c++) {
            cij0 = 0;
            for (k = 0, at = a, bt = &bT[j * n]; k < n; k++, at++, bt++)
                cij0 += *at * *bt;
            *c = cij0;
        }
    ALIGNED_FREE(bT);
}

void matrix_mult_unroll_2(int n, double *a, double *b, double *c) {
    register double cij0, cij1;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)ALIGNED_MALLOC(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];
    for (i = 0; i < n; i++, a += n)
        for (j = 0; j < n; j++, c++) {
            cij0 = 0; cij1 = 0;
            for (k = 0, at = a, bt = &bT[j * n]; k <= n - 2; k += 2, at += 2, bt += 2) {
                cij0 += at[0] * bt[0];
                cij1 += at[1] * bt[1];
            }
            for (; k < n; k++, at++, bt++)
                cij0 += *at * *bt;
            *c = cij0 + cij1;
        }
    ALIGNED_FREE(bT);
}

void matrix_mult_unroll_4(int n, double *a, double *b, double *c) {
    register double cij0, cij1, cij2, cij3;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)ALIGNED_MALLOC(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];
    for (i = 0; i < n; i++, a += n)
        for (j = 0; j < n; j++, c++) {
            cij0 = 0; cij1 = 0; cij2 = 0; cij3 = 0;
            for (k = 0, at = a, bt = &bT[j * n]; k <= n - 4; k += 4, at += 4, bt += 4) {
                cij0 += at[0] * bt[0];
                cij1 += at[1] * bt[1];
                cij2 += at[2] * bt[2];
                cij3 += at[3] * bt[3];
            }
            for (; k < n; k++, at++, bt++)
                cij0 += *at * *bt;
            *c = cij0 + cij1 + cij2 + cij3;
        }
    ALIGNED_FREE(bT);
}

void matrix_mult_unroll_8(int n, double *a, double *b, double *c) {
    register double cij0, cij1, cij2, cij3, cij4, cij5, cij6, cij7;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)ALIGNED_MALLOC(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];
    for (i = 0; i < n; i++, a += n)
        for (j = 0; j < n; j++, c++) {
            cij0 = 0; cij1 = 0; cij2 = 0; cij3 = 0;
            cij4 = 0; cij5 = 0; cij6 = 0; cij7 = 0;
            for (k = 0, at = a, bt = &bT[j * n]; k <= n - 8; k += 8, at += 8, bt += 8) {
                cij0 += at[0] * bt[0];
                cij1 += at[1] * bt[1];
                cij2 += at[2] * bt[2];
                cij3 += at[3] * bt[3];
                cij4 += at[4] * bt[4];
                cij5 += at[5] * bt[5];
                cij6 += at[6] * bt[6];
                cij7 += at[7] * bt[7];
            }
            for (; k < n; k++, at++, bt++)
                cij0 += *at * *bt;
            *c = cij0 + cij1 + cij2 + cij3 + cij4 + cij5 + cij6 + cij7;
        }
    ALIGNED_FREE(bT);
}

void matrix_mult_unroll_16(int n, double *a, double *b, double *c) {
    register double cij0,  cij1,  cij2,  cij3,  cij4,  cij5,  cij6,  cij7;
    register double cij8,  cij9,  cij10, cij11, cij12, cij13, cij14, cij15;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)ALIGNED_MALLOC(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];
    for (i = 0; i < n; i++, a += n)
        for (j = 0; j < n; j++, c++) {
            cij0  = 0; cij1  = 0; cij2  = 0; cij3  = 0;
            cij4  = 0; cij5  = 0; cij6  = 0; cij7  = 0;
            cij8  = 0; cij9  = 0; cij10 = 0; cij11 = 0;
            cij12 = 0; cij13 = 0; cij14 = 0; cij15 = 0;
            for (k = 0, at = a, bt = &bT[j * n]; k <= n - 16; k += 16, at += 16, bt += 16) {
                cij0  += at[0]  * bt[0];
                cij1  += at[1]  * bt[1];
                cij2  += at[2]  * bt[2];
                cij3  += at[3]  * bt[3];
                cij4  += at[4]  * bt[4];
                cij5  += at[5]  * bt[5];
                cij6  += at[6]  * bt[6];
                cij7  += at[7]  * bt[7];
                cij8  += at[8]  * bt[8];
                cij9  += at[9]  * bt[9];
                cij10 += at[10] * bt[10];
                cij11 += at[11] * bt[11];
                cij12 += at[12] * bt[12];
                cij13 += at[13] * bt[13];
                cij14 += at[14] * bt[14];
                cij15 += at[15] * bt[15];
            }
            for (; k < n; k++, at++, bt++)
                cij0 += *at * *bt;
            *c = cij0  + cij1  + cij2  + cij3  + cij4  + cij5  + cij6  + cij7
               + cij8  + cij9  + cij10 + cij11 + cij12 + cij13 + cij14 + cij15;
        }
    ALIGNED_FREE(bT);
}

void matrix_mult_cache_friendly(int n, int block_size, double *a, double *b, double *c)
{
    register int i, j, k, jj;
    register double cij0, cij1, cij2, cij3, cij4, cij5, cij6, cij7;
    register double *at, *bt;
    double *bT = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (jj = 0; jj < n; jj += block_size)
        for (i = 0; i < n; i++)
            for (j = jj; j < jj + block_size && j < n; j++) {
                cij0 = 0; cij1 = 0; cij2 = 0; cij3 = 0;
                cij4 = 0; cij5 = 0; cij6 = 0; cij7 = 0;
                for (k = 0, at = &a[i * n], bt = &bT[j * n]; k <= n - 8; k += 8, at += 8, bt += 8) {
                    cij0 += at[0] * bt[0];
                    cij1 += at[1] * bt[1];
                    cij2 += at[2] * bt[2];
                    cij3 += at[3] * bt[3];
                    cij4 += at[4] * bt[4];
                    cij5 += at[5] * bt[5];
                    cij6 += at[6] * bt[6];
                    cij7 += at[7] * bt[7];
                }
                for (; k < n; k++, at++, bt++)
                    cij0 += *at * *bt;
                c[i * n + j] = cij0 + cij1 + cij2 + cij3 + cij4 + cij5 + cij6 + cij7;
            }

    ALIGNED_FREE(bT);
}

#if defined(__AVX2__) && defined(__FMA__)

static inline double hsum_pd(__m256d v) {
    __m256d vsum = _mm256_hadd_pd(v, v);
    __m128d lo = _mm256_castpd256_pd128(vsum);
    __m128d hi = _mm256_extractf128_pd(vsum, 1);
    __m128d sum = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(sum);
}

void matrix_mult_vector(int n, int block_size, double *a, double *b, double *c)
{
    register int i, j, k, jj;
    double *at, *bt;
    double *bT = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (jj = 0; jj < n; jj += block_size)
        for (i = 0; i < n; i++)
            for (j = jj; j < jj + block_size && j < n; j++) {
                __m256d acc0 = _mm256_setzero_pd();
                __m256d acc1 = _mm256_setzero_pd();
                at = &a[i * n];
                bt = &bT[j * n];
                for (k = 0; k <= n - 8; k += 8, at += 8, bt += 8) {
                    __m256d va0 = _mm256_loadu_pd(at);
                    __m256d vb0 = _mm256_loadu_pd(bt);
                    acc0 = _mm256_fmadd_pd(va0, vb0, acc0);

                    __m256d va1 = _mm256_loadu_pd(at + 4);
                    __m256d vb1 = _mm256_loadu_pd(bt + 4);
                    acc1 = _mm256_fmadd_pd(va1, vb1, acc1);
                }
                double cij = hsum_pd(acc0) + hsum_pd(acc1);
                for (; k < n; k++, at++, bt++)
                    cij += *at * *bt;
                c[i * n + j] = cij;
            }

    ALIGNED_FREE(bT);
}

#endif

typedef double v4df_u __attribute__((vector_size(32), aligned(8)));

void matrix_mult_transpose_vector(int n, double *a, double *b, double *c)
{
    register int i, j, k;
    double *at, *bt;
    double *bT = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            v4df_u acc = {0.0, 0.0, 0.0, 0.0};
            at = &a[i * n];
            bt = &bT[j * n];
            for (k = 0; k <= n - 4; k += 4, at += 4, bt += 4) {
                v4df_u va = *(v4df_u *)at;
                v4df_u vb = *(v4df_u *)bt;
                acc += va * vb;
            }
            double cij = acc[0] + acc[1] + acc[2] + acc[3];
            for (; k < n; k++, at++, bt++)
                cij += *at * *bt;
            c[i * n + j] = cij;
        }

    ALIGNED_FREE(bT);
}

#if defined(__AVX2__) && defined(__FMA__)
/*
 * PH5: OpenMP counterpart to matrix_mult_vector (transpose + blocking +
 * AVX2/FMA). This problem is embarrassingly parallel at row granularity:
 * c[i*n+j] is written by exactly one (i,j) pair, and bT is read-only during
 * the multiply, so no reduction/critical/atomic is needed -- unlike a
 * shared running-sum accumulator, where concurrent unsynchronized writes
 * from multiple threads would race and produce wrong, nondeterministic
 * results.
 *
 * The thread team is created ONCE via a single "#pragma omp parallel"
 * wrapping the whole jj/i/j nest, rather than opened/closed inside the jj
 * block loop (which would recreate the team n/block_size times, each
 * recreation costing far more than the work it protects). "#pragma omp for"
 * is placed on the i loop only, so loop order (jj outer, i, j inner) is
 * unchanged from matrix_mult_vector: every thread still executes every jj
 * iteration, but the i-range within each jj is work-shared across threads,
 * with a cheap implicit barrier (not a full team teardown/recreation) at
 * the end of each such "omp for".
 *
 * False sharing: consecutive rows of c are n*sizeof(double) = n*8 bytes
 * apart. At the tested sizes (n=1024,2048,4096) that's >=8KB between rows,
 * far more than a 64-byte cache line, so two threads writing to different
 * i's never touch the same cache line. Not an issue at these sizes.
 *
 * schedule(static): every i does the same amount of work (one full
 * dot-product per (i,j), same block width for every row), so the iteration
 * space is already load-balanced; static partitioning gives threads
 * contiguous chunks with zero runtime scheduling overhead. schedule(dynamic)
 * would only help if rows had unequal cost, which they don't here.
 *
 * All loop indices, accumulators, and pointers used inside the parallel
 * region are declared inside that region, so each thread gets its own
 * private copies automatically -- not shared, and not `register` (OpenMP
 * does not reliably handle register-qualified loop variables).
 */
void matrix_mult_omp(int n, int block_size, double *a, double *b, double *c)
{
    double *bT = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    {
        int i, j;
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
                bT[j * n + i] = b[i * n + j];
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int i, j, jj, k;
        double *at, *bt;
        for (jj = 0; jj < n; jj += block_size) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (i = 0; i < n; i++) {
                for (j = jj; j < jj + block_size && j < n; j++) {
                    __m256d acc0 = _mm256_setzero_pd();
                    __m256d acc1 = _mm256_setzero_pd();
                    at = &a[i * n];
                    bt = &bT[j * n];
                    for (k = 0; k <= n - 8; k += 8, at += 8, bt += 8) {
                        __m256d va0 = _mm256_loadu_pd(at);
                        __m256d vb0 = _mm256_loadu_pd(bt);
                        acc0 = _mm256_fmadd_pd(va0, vb0, acc0);

                        __m256d va1 = _mm256_loadu_pd(at + 4);
                        __m256d vb1 = _mm256_loadu_pd(bt + 4);
                        acc1 = _mm256_fmadd_pd(va1, vb1, acc1);
                    }
                    double cij = hsum_pd(acc0) + hsum_pd(acc1);
                    for (; k < n; k++, at++, bt++)
                        cij += *at * *bt;
                    c[i * n + j] = cij;
                }
            }
        }
    }

    ALIGNED_FREE(bT);
}
#endif

/*
 * PH5: OpenMP counterpart to matrix_mult_cache_friendly (transpose +
 * blocking, 8-way scalar accumulators, no AVX2 dependency) -- the portable
 * counterpart to matrix_mult_omp, the same way matrix_mult_transpose_vector
 * is the portable counterpart to matrix_mult_vector. Parallelization
 * strategy, false-sharing analysis, and schedule choice are identical to
 * matrix_mult_omp above (see that comment); `register` is likewise dropped
 * from the per-thread loop variables/accumulators for the same reason.
 */
void matrix_mult_omp_portable(int n, int block_size, double *a, double *b, double *c)
{
    double *bT = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    {
        int i, j;
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
                bT[j * n + i] = b[i * n + j];
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int i, j, jj, k;
        double cij0, cij1, cij2, cij3, cij4, cij5, cij6, cij7;
        double *at, *bt;
        for (jj = 0; jj < n; jj += block_size) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (i = 0; i < n; i++) {
                for (j = jj; j < jj + block_size && j < n; j++) {
                    cij0 = 0; cij1 = 0; cij2 = 0; cij3 = 0;
                    cij4 = 0; cij5 = 0; cij6 = 0; cij7 = 0;
                    for (k = 0, at = &a[i * n], bt = &bT[j * n]; k <= n - 8; k += 8, at += 8, bt += 8) {
                        cij0 += at[0] * bt[0];
                        cij1 += at[1] * bt[1];
                        cij2 += at[2] * bt[2];
                        cij3 += at[3] * bt[3];
                        cij4 += at[4] * bt[4];
                        cij5 += at[5] * bt[5];
                        cij6 += at[6] * bt[6];
                        cij7 += at[7] * bt[7];
                    }
                    for (; k < n; k++, at++, bt++)
                        cij0 += *at * *bt;
                    c[i * n + j] = cij0 + cij1 + cij2 + cij3 + cij4 + cij5 + cij6 + cij7;
                }
            }
        }
    }

    ALIGNED_FREE(bT);
}

/*
 * PH5: OpenMP applied directly to matrix_mult_unroll_8, without any cache
 * blocking. This isolates how much of the multi-core speedup comes from
 * threading alone vs. from the cache-blocking layered on in
 * matrix_mult_omp / matrix_mult_omp_portable above -- the same
 * "isolate one variable" method this project already used to compare
 * matrix_mult_transpose_vector against matrix_mult_vector to isolate
 * blocking's contribution in PH4. There is no jj block loop here, so a
 * single combined parallel region + "omp for" on the i loop is enough --
 * still only one thread-team creation. Same false-sharing/schedule(static)
 * reasoning as matrix_mult_omp applies.
 */
void matrix_mult_omp_unroll8(int n, double *a, double *b, double *c)
{
    double *bT = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    {
        int i, j;
        for (i = 0; i < n; i++)
            for (j = 0; j < n; j++)
                bT[j * n + i] = b[i * n + j];
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int i, j, k;
        double cij0, cij1, cij2, cij3, cij4, cij5, cij6, cij7;
        double *at, *bt;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                cij0 = 0; cij1 = 0; cij2 = 0; cij3 = 0;
                cij4 = 0; cij5 = 0; cij6 = 0; cij7 = 0;
                for (k = 0, at = &a[i * n], bt = &bT[j * n]; k <= n - 8; k += 8, at += 8, bt += 8) {
                    cij0 += at[0] * bt[0];
                    cij1 += at[1] * bt[1];
                    cij2 += at[2] * bt[2];
                    cij3 += at[3] * bt[3];
                    cij4 += at[4] * bt[4];
                    cij5 += at[5] * bt[5];
                    cij6 += at[6] * bt[6];
                    cij7 += at[7] * bt[7];
                }
                for (; k < n; k++, at++, bt++)
                    cij0 += *at * *bt;
                c[i * n + j] = cij0 + cij1 + cij2 + cij3 + cij4 + cij5 + cij6 + cij7;
            }
        }
    }

    ALIGNED_FREE(bT);
}

int main()
{
    clock_t t0, t1;
    int n, ref;

    do{
        printf("Input size of matrix, n = ");
        scanf("%d", &n);

        ref = 0;

        double *A  = (double*)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64); //  64 is cache line size
        double *B  = (double*)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
        double *C1 = (double*)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
        double *C2 = (double*)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);

        if(A == NULL || B == NULL || C1 == NULL || C2 == NULL){
            printf("Memory Allocation Error\n\n");
            return(-1);
        }

        unsigned int seed = time(NULL);
        printf("\nseed = %u\n", seed);

        srand(seed);
        fill(A, n);
        fill(B, n);

        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_index (y/n)? ");
        if(getchar() == 'y'){
            ref = 1;
            t0 = clock();
            matrix_mult_index(n, A, B, C1);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_index = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }

        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_ptr_reg (y/n)? ");
        if(getchar() == 'y'){
            ref++;
            t0 = clock();
            matrix_mult_ptr_reg(n, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_ptr_reg = %0.2f s\n", (float)(t1-t0)/CLOCKS_PER_SEC);
        }

        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_ptr_no_reg (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_ptr_no_reg(n, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_ptr_no_reg = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_transpose (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_transpose(n, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_transpose = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_block (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;

            int block_size;
            printf("\n\tInput size of block = ");
            scanf("%d", &block_size);

            t0 = clock();
            matrix_mult_block(n, block_size, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_block = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        CLEAR_STDIN();
        printf("\n\nDo you want to run unrolling experiments (y/n)? ");
        if (getchar() == 'y') {
            double unroll_times[5];
            int unroll_pass[5];
            int unroll_factors[5] = {1, 2, 4, 8, 16};
            int nn2 = n * n;
            int f, i2, ok, sat_factor;
            double *c1p, *c2p, speedup, prev_speedup, improvement;

            if (ref == 0) {
                matrix_mult_unroll_1(n, A, B, C1);
                ref = 1;
            }

            t0 = clock(); matrix_mult_unroll_1(n, A, B, C2);  t1 = clock();
            unroll_times[0] = (double)(t1 - t0) / CLOCKS_PER_SEC;
            for (ok = 1, i2 = 0, c1p = C1, c2p = C2; i2 < nn2; i2++, c1p++, c2p++)
                if (fabs((*c1p - *c2p) / *c1p) > 1E-10) { ok = 0; break; }
            unroll_pass[0] = ok;

            t0 = clock(); matrix_mult_unroll_2(n, A, B, C2);  t1 = clock();
            unroll_times[1] = (double)(t1 - t0) / CLOCKS_PER_SEC;
            for (ok = 1, i2 = 0, c1p = C1, c2p = C2; i2 < nn2; i2++, c1p++, c2p++)
                if (fabs((*c1p - *c2p) / *c1p) > 1E-10) { ok = 0; break; }
            unroll_pass[1] = ok;

            t0 = clock(); matrix_mult_unroll_4(n, A, B, C2);  t1 = clock();
            unroll_times[2] = (double)(t1 - t0) / CLOCKS_PER_SEC;
            for (ok = 1, i2 = 0, c1p = C1, c2p = C2; i2 < nn2; i2++, c1p++, c2p++)
                if (fabs((*c1p - *c2p) / *c1p) > 1E-10) { ok = 0; break; }
            unroll_pass[2] = ok;

            t0 = clock(); matrix_mult_unroll_8(n, A, B, C2);  t1 = clock();
            unroll_times[3] = (double)(t1 - t0) / CLOCKS_PER_SEC;
            for (ok = 1, i2 = 0, c1p = C1, c2p = C2; i2 < nn2; i2++, c1p++, c2p++)
                if (fabs((*c1p - *c2p) / *c1p) > 1E-10) { ok = 0; break; }
            unroll_pass[3] = ok;

            t0 = clock(); matrix_mult_unroll_16(n, A, B, C2); t1 = clock();
            unroll_times[4] = (double)(t1 - t0) / CLOCKS_PER_SEC;
            for (ok = 1, i2 = 0, c1p = C1, c2p = C2; i2 < nn2; i2++, c1p++, c2p++)
                if (fabs((*c1p - *c2p) / *c1p) > 1E-10) { ok = 0; break; }
            unroll_pass[4] = ok;

            printf("\n\n  === Loop Unrolling Experiment Results (n=%d) ===\n", n);
            printf("  Unroll Factor |   Time (s)  | Speedup vs unroll_1 | Result\n");
            printf("  --------------|-------------|---------------------|-------\n");
            sat_factor = -1;
            for (f = 0; f < 5; f++) {
                speedup = (unroll_times[0] > 0.0) ? (unroll_times[0] / unroll_times[f]) : 0.0;
                printf("  %13d | %11.2f | %19.2fx | %s\n",
                       unroll_factors[f], unroll_times[f], speedup,
                       unroll_pass[f] ? "PASS" : "FAIL");
                if (sat_factor == -1 && f > 0) {
                    prev_speedup = (unroll_times[0] > 0.0) ? (unroll_times[0] / unroll_times[f-1]) : 0.0;
                    improvement  = (prev_speedup > 0.0)    ? (speedup - prev_speedup) / prev_speedup : 0.0;
                    if (improvement < 0.20)
                        sat_factor = unroll_factors[f];
                }
            }
            if (sat_factor == -1)
                printf("\n  Estimated FP pipeline saturation point: not reached within tested range\n");
            else
                printf("\n  Estimated FP pipeline saturation point: unroll factor %d\n", sat_factor);
        }

        CLEAR_STDIN();
        printf("\n\nDo you want to run PH4 cache-friendly / vectorization experiments (y/n)? ");
        if (getchar() == 'y') {
            int sizes[3] = {1024, 2048, 4096};
            const int BS = 64;
            int avx2_supported = 0;
            int s;

#if defined(__AVX2__) && defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
            avx2_supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
            printf("\n  AVX2+FMA support: %s\n",
                   avx2_supported ? "yes" : "no (matrix_mult_vector skipped)");

            for (s = 0; s < 3; s++) {
                int n2 = sizes[s];
                int nn2 = n2 * n2;
                double t_unroll8, t_cf, t_tv;

                double *a2    = (double*)ALIGNED_MALLOC((size_t)nn2 * sizeof(double), 64);
                double *b2    = (double*)ALIGNED_MALLOC((size_t)nn2 * sizeof(double), 64);
                double *cref  = (double*)ALIGNED_MALLOC((size_t)nn2 * sizeof(double), 64);
                double *ctmp  = (double*)ALIGNED_MALLOC((size_t)nn2 * sizeof(double), 64);
                if (!a2 || !b2 || !cref || !ctmp) { printf("Memory Allocation Error\n\n"); return -1; }

                unsigned int seed2 = (unsigned int)time(NULL) + (unsigned int)s;
                srand(seed2);
                fill(a2, n2);
                fill(b2, n2);

                printf("\n\n  === PH4 Experiment Results (n=%d, BS=%d, seed=%u) ===\n", n2, BS, seed2);
                printf("  %-22s | %11s | %12s | %s\n", "Method", "Time (s)", "Speedup", "Result");
                printf("  -----------------------|-------------|--------------|-------\n");

                t0 = clock(); matrix_mult_unroll_8(n2, a2, b2, cref); t1 = clock();
                t_unroll8 = (double)(t1 - t0) / CLOCKS_PER_SEC;
                printf("  %-22s | %11.3f | %11s  | %s\n", "unroll_8 (baseline)", t_unroll8, "1.00x", "REF");

                t0 = clock(); matrix_mult_cache_friendly(n2, BS, a2, b2, ctmp); t1 = clock();
                t_cf = (double)(t1 - t0) / CLOCKS_PER_SEC;
                printf("  %-22s | %11.3f | %11.2fx | %s\n", "cache_friendly", t_cf,
                       (t_cf > 0.0) ? t_unroll8 / t_cf : 0.0,
                       compare_matrices(cref, ctmp, nn2) ? "PASS" : "FAIL");

                t0 = clock(); matrix_mult_transpose_vector(n2, a2, b2, ctmp); t1 = clock();
                t_tv = (double)(t1 - t0) / CLOCKS_PER_SEC;
                printf("  %-22s | %11.3f | %11.2fx | %s\n", "transpose_vector", t_tv,
                       (t_tv > 0.0) ? t_unroll8 / t_tv : 0.0,
                       compare_matrices(cref, ctmp, nn2) ? "PASS" : "FAIL");

#if defined(__AVX2__) && defined(__FMA__)
                if (avx2_supported) {
                    double t_v;
                    t0 = clock(); matrix_mult_vector(n2, BS, a2, b2, ctmp); t1 = clock();
                    t_v = (double)(t1 - t0) / CLOCKS_PER_SEC;
                    printf("  %-22s | %11.3f | %11.2fx | %s\n", "vector (AVX2+FMA)", t_v,
                           (t_v > 0.0) ? t_unroll8 / t_v : 0.0,
                           compare_matrices(cref, ctmp, nn2) ? "PASS" : "FAIL");
                } else {
                    printf("  %-22s | %11s | %12s | %s\n", "vector (AVX2+FMA)", "n/a", "n/a", "SKIPPED");
                }
#else
                printf("  %-22s | %11s | %12s | %s\n", "vector (AVX2+FMA)", "n/a", "n/a", "NOT COMPILED");
#endif

                ALIGNED_FREE(a2);
                ALIGNED_FREE(b2);
                ALIGNED_FREE(cref);
                ALIGNED_FREE(ctmp);
            }
        }

        CLEAR_STDIN();
        printf("\n\nDo you want to run PH5 multi-core (OpenMP) experiments (y/n)? ");
        if (getchar() == 'y') {
            int sizes5[3] = {1024, 2048, 4096};
            const int BS5 = 64;
            int avx2_supported5 = 0;
            int s5;
            int num_procs5 = omp_get_num_procs();
            int max_threads5 = omp_get_max_threads();
            int thread_counts5[5] = {1, 2, 4, 8, max_threads5};
            int tc_dedup5[5];
            int nthreads5 = 0;
            int ti, tj, dup5;

            for (ti = 0; ti < 5; ti++) {
                dup5 = 0;
                for (tj = 0; tj < nthreads5; tj++)
                    if (tc_dedup5[tj] == thread_counts5[ti]) { dup5 = 1; break; }
                if (!dup5)
                    tc_dedup5[nthreads5++] = thread_counts5[ti];
            }

#if defined(__AVX2__) && defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
            avx2_supported5 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
            printf("\n  omp_get_num_procs() = %d\n", num_procs5);
            printf("  omp_get_max_threads() = %d\n", max_threads5);
            printf("  AVX2+FMA support: %s\n",
                   avx2_supported5 ? "yes" : "no (matrix_mult_omp skipped)");
            printf("  Thread counts to sweep (deduped): ");
            for (ti = 0; ti < nthreads5; ti++) printf("%d ", tc_dedup5[ti]);
            printf("\n");

            for (s5 = 0; s5 < 3; s5++) {
                int n5 = sizes5[s5];
                int nn5 = n5 * n5;
                double t_unroll8_5, t_best_seq5;
                const char *best_seq_name5;
                double wt0, wt1; /* PH5-Mac: wall-clock via omp_get_wtime(), see note near top of file */

                double *a5    = (double*)ALIGNED_MALLOC((size_t)nn5 * sizeof(double), 64);
                double *b5    = (double*)ALIGNED_MALLOC((size_t)nn5 * sizeof(double), 64);
                double *cref5 = (double*)ALIGNED_MALLOC((size_t)nn5 * sizeof(double), 64);
                double *ctmp5 = (double*)ALIGNED_MALLOC((size_t)nn5 * sizeof(double), 64);
                if (!a5 || !b5 || !cref5 || !ctmp5) { printf("Memory Allocation Error\n\n"); return -1; }

                unsigned int seed5 = (unsigned int)time(NULL) + (unsigned int)s5 + 100u;
                srand(seed5);
                fill(a5, n5);
                fill(b5, n5);

                printf("\n\n  === PH5 Experiment (n=%d, BS=%d, seed=%u) ===\n", n5, BS5, seed5);

                wt0 = omp_get_wtime(); matrix_mult_unroll_8(n5, a5, b5, cref5); wt1 = omp_get_wtime();
                t_unroll8_5 = wt1 - wt0;
                printf("  Reference matrix_mult_unroll_8 time: %.4f s\n", t_unroll8_5);

                /* Best Phase-4 sequential baseline, computed fresh here since
                   the user may not have run the PH4 block in this session. */
                {
                    double t_cf5, t_tv5;

                    wt0 = omp_get_wtime(); matrix_mult_cache_friendly(n5, BS5, a5, b5, ctmp5); wt1 = omp_get_wtime();
                    t_cf5 = wt1 - wt0;
                    if (!compare_matrices(cref5, ctmp5, nn5))
                        printf("  WARNING: matrix_mult_cache_friendly mismatch vs reference at n=%d\n", n5);

                    wt0 = omp_get_wtime(); matrix_mult_transpose_vector(n5, a5, b5, ctmp5); wt1 = omp_get_wtime();
                    t_tv5 = wt1 - wt0;
                    if (!compare_matrices(cref5, ctmp5, nn5))
                        printf("  WARNING: matrix_mult_transpose_vector mismatch vs reference at n=%d\n", n5);

                    t_best_seq5 = t_cf5;
                    best_seq_name5 = "cache_friendly";
                    if (t_tv5 < t_best_seq5) { t_best_seq5 = t_tv5; best_seq_name5 = "transpose_vector"; }

#if defined(__AVX2__) && defined(__FMA__)
                    if (avx2_supported5) {
                        double t_v5;
                        wt0 = omp_get_wtime(); matrix_mult_vector(n5, BS5, a5, b5, ctmp5); wt1 = omp_get_wtime();
                        t_v5 = wt1 - wt0;
                        if (!compare_matrices(cref5, ctmp5, nn5))
                            printf("  WARNING: matrix_mult_vector mismatch vs reference at n=%d\n", n5);
                        if (t_v5 < t_best_seq5) { t_best_seq5 = t_v5; best_seq_name5 = "vector (AVX2+FMA)"; }
                    }
#endif
                    printf("  Best Phase-4 sequential method: %s (%.4f s)\n", best_seq_name5, t_best_seq5);
                }

                printf("\n  %6s | %7s | %-16s | %10s | %8s | %8s | %s\n",
                       "n", "threads", "method", "time (s)", "vs_unr8", "vs_bseq", "result");
                printf("  -------|---------|------------------|------------|----------|----------|-------------\n");

                for (ti = 0; ti < nthreads5; ti++) {
                    int th5 = tc_dedup5[ti];
                    omp_set_num_threads(th5);

#if defined(__AVX2__) && defined(__FMA__)
                    if (avx2_supported5) {
                        double times3[3]; int r, passcount = 0;
                        for (r = 0; r < 3; r++) {
                            wt0 = omp_get_wtime(); matrix_mult_omp(n5, BS5, a5, b5, ctmp5); wt1 = omp_get_wtime();
                            times3[r] = wt1 - wt0;
                            if (compare_matrices(cref5, ctmp5, nn5)) passcount++;
                        }
                        double avgt = (times3[0] + times3[1] + times3[2]) / 3.0;
                        const char *result5 = passcount == 3 ? "PASS" : (passcount == 0 ? "FAIL" : "FAIL (race?)");
                        printf("  %6d | %7d | %-16s | %10.4f | %7.2fx | %7.2fx | %s\n",
                               n5, th5, "omp (AVX2+FMA)", avgt,
                               avgt > 0.0 ? t_unroll8_5 / avgt : 0.0,
                               avgt > 0.0 ? t_best_seq5 / avgt : 0.0,
                               result5);
                        if (passcount != 3 && passcount != 0)
                            printf("    -> RACE CONDITION SUSPECTED: n=%d threads=%d method=omp (AVX2+FMA): %d/3 runs matched reference\n",
                                   n5, th5, passcount);
                    }
#endif
                    {
                        double times3[3]; int r, passcount = 0;
                        for (r = 0; r < 3; r++) {
                            wt0 = omp_get_wtime(); matrix_mult_omp_portable(n5, BS5, a5, b5, ctmp5); wt1 = omp_get_wtime();
                            times3[r] = wt1 - wt0;
                            if (compare_matrices(cref5, ctmp5, nn5)) passcount++;
                        }
                        double avgt = (times3[0] + times3[1] + times3[2]) / 3.0;
                        const char *result5 = passcount == 3 ? "PASS" : (passcount == 0 ? "FAIL" : "FAIL (race?)");
                        printf("  %6d | %7d | %-16s | %10.4f | %7.2fx | %7.2fx | %s\n",
                               n5, th5, "omp_portable", avgt,
                               avgt > 0.0 ? t_unroll8_5 / avgt : 0.0,
                               avgt > 0.0 ? t_best_seq5 / avgt : 0.0,
                               result5);
                        if (passcount != 3 && passcount != 0)
                            printf("    -> RACE CONDITION SUSPECTED: n=%d threads=%d method=omp_portable: %d/3 runs matched reference\n",
                                   n5, th5, passcount);
                    }

                    {
                        double times3[3]; int r, passcount = 0;
                        for (r = 0; r < 3; r++) {
                            wt0 = omp_get_wtime(); matrix_mult_omp_unroll8(n5, a5, b5, ctmp5); wt1 = omp_get_wtime();
                            times3[r] = wt1 - wt0;
                            if (compare_matrices(cref5, ctmp5, nn5)) passcount++;
                        }
                        double avgt = (times3[0] + times3[1] + times3[2]) / 3.0;
                        const char *result5 = passcount == 3 ? "PASS" : (passcount == 0 ? "FAIL" : "FAIL (race?)");
                        printf("  %6d | %7d | %-16s | %10.4f | %7.2fx | %7.2fx | %s\n",
                               n5, th5, "omp_unroll8", avgt,
                               avgt > 0.0 ? t_unroll8_5 / avgt : 0.0,
                               avgt > 0.0 ? t_best_seq5 / avgt : 0.0,
                               result5);
                        if (passcount != 3 && passcount != 0)
                            printf("    -> RACE CONDITION SUSPECTED: n=%d threads=%d method=omp_unroll8: %d/3 runs matched reference\n",
                                   n5, th5, passcount);
                    }
                }

                ALIGNED_FREE(a5);
                ALIGNED_FREE(b5);
                ALIGNED_FREE(cref5);
                ALIGNED_FREE(ctmp5);
            }
        }

        printf("\n\n\nEnd Of Execution\n\n");

        if(ref == 2){
            int i;
            double *c1, *c2;
            printf("\n\nStart of Compare: ");
            for(i=0, c1=C1, c2=C2, n=n*n; i<n; i++, c1++, c2++){
                if(fabs((*c1 - *c2) / *c1) > 1E-10)
                    break;
                if(i % (n/20) == 0)
                    printf(".");
            }

            if(i != n)
                printf(" Ooops, Error Found @ %d: %0.3f vs %0.3f\n\n",i, *c1, *c2);
            else
                printf(" OK, OK, Matrixes are equivalent.\n\n");
        }
        else
            printf("\n\nNo Compare due to No Reference or No Data.\n\n");

        ALIGNED_FREE(A);
        ALIGNED_FREE(B);
        ALIGNED_FREE(C1);
        ALIGNED_FREE(C2);

        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to continue (y/n)? ");

    } while(getchar() == 'y');

    return 0;
}
