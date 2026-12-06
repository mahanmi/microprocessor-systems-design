#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// for _aligned_malloc / _aligned_free
#include <malloc.h>

// OpenMP: omp_set_num_threads() to choose the team size and omp_get_wtime() to
// measure WALL time. clock() must not be used to time the OpenMP methods: it
// returns the processor time summed over all threads, so an N-thread run reports
// roughly N times the CPU time even when it finishes N times sooner. The stubs
// below keep the program building and running sequentially when it is compiled
// without -fopenmp.
#ifdef _OPENMP
#include <omp.h>
#else
static inline void   omp_set_num_threads(int nt) { (void)nt; }
static inline double omp_get_wtime(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }
#endif

#define CLEAR_STDIN() do { int ch; while ((ch = getchar()) != '\n' && ch != EOF); } while(0)

void fill(double* x, int n) {

    int i;
    for (i=0, n=n*n; i<n; i++, x++)
        *x = ((double) (1 + rand() % 12345)) / ((double) (1 + rand() % 6789));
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
    register double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64 /*sizeof(double)*/);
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

    _aligned_free(bT);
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
    register double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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
    _aligned_free(bT);
}

void matrix_mult_unroll_2(int n, double *a, double *b, double *c) {
    register double cij0, cij1;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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
    _aligned_free(bT);
}

void matrix_mult_unroll_4(int n, double *a, double *b, double *c) {
    register double cij0, cij1, cij2, cij3;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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
    _aligned_free(bT);
}

void matrix_mult_unroll_8(int n, double *a, double *b, double *c) {
    register double cij0, cij1, cij2, cij3, cij4, cij5, cij6, cij7;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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
    _aligned_free(bT);
}

void matrix_mult_unroll_16(int n, double *a, double *b, double *c) {
    register double cij0,  cij1,  cij2,  cij3,  cij4,  cij5,  cij6,  cij7;
    register double cij8,  cij9,  cij10, cij11, cij12, cij13, cij14, cij15;
    register double *at, *bt;
    register int i, j, k;
    register double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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
    _aligned_free(bT);
}

// ---------------------------------------------------------------------------
//  PH4 - part (b): cache friendly version of matrix_mult_unroll_8
//
//  In matrix_mult_unroll_8 the whole bT (n*n*8 bytes) is swept again for every
//  row i of A, so for large n every element of bT is re-fetched from main
//  memory n times. Here the j loop (columns of C = rows of bT) is blocked:
//  for one strip of block_size rows of bT the i loop runs over all rows of A,
//  so the strip (block_size * n * 8 bytes) stays resident in cache and is
//  loaded from memory only once instead of n times. The inner product keeps
//  the 8 independent accumulators of matrix_mult_unroll_8.
// ---------------------------------------------------------------------------
void matrix_mult_cache_friendly(int n, int block_size, double *a, double *b, double *c)
{
    register int i, j, k, jj;
    register double cij0, cij1, cij2, cij3, cij4, cij5, cij6, cij7;
    register double *at, *bt;
    double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    // transpose
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (jj = 0; jj < n; jj += block_size)                  // strip of bT rows
        for (i = 0; i < n; i++)                             // all rows of A
            for (j = jj; j < jj + block_size && j < n; j++) // inside the strip
            {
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
                for (; k < n; k++, at++, bt++)              // remainder of n % 8
                    cij0 += *at * *bt;
                c[i * n + j] = cij0 + cij1 + cij2 + cij3 + cij4 + cij5 + cij6 + cij7;
            }

    _aligned_free(bT);
}

// ---------------------------------------------------------------------------
//  PH4 - part (c): vectorized version of matrix_mult_cache_friendly
//
//  GNU vector extension: v4df_u holds 4 doubles (32 bytes = one AVX register
//  on x86 when compiled with -mavx2 -mfma). "aligned(8)" tells the compiler
//  that a v4df_u may sit on any 8 byte boundary, so it emits unaligned loads
//  and the code stays correct for every n and every row offset.
//
//  The loop nest is exactly the one of matrix_mult_cache_friendly; only the 8
//  scalar accumulators are replaced by 2 vector accumulators of 4 lanes each,
//  so one iteration still consumes 8 doubles but with 1/4 of the instructions.
// ---------------------------------------------------------------------------
typedef double v4df_u __attribute__((vector_size(32), aligned(8)));

void matrix_mult_vector(int n, int block_size, double *a, double *b, double *c)
{
    register int i, j, k, jj;
    double *at, *bt;
    double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    // transpose
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (jj = 0; jj < n; jj += block_size)                  // strip of bT rows
        for (i = 0; i < n; i++)                             // all rows of A
            for (j = jj; j < jj + block_size && j < n; j++) // inside the strip
            {
                v4df_u acc0 = {0.0, 0.0, 0.0, 0.0};
                v4df_u acc1 = {0.0, 0.0, 0.0, 0.0};
                double cij;

                at = &a[i * n];
                bt = &bT[j * n];
                for (k = 0; k <= n - 8; k += 8, at += 8, bt += 8) {
                    acc0 += *(v4df_u *)(at)     * *(v4df_u *)(bt);
                    acc1 += *(v4df_u *)(at + 4) * *(v4df_u *)(bt + 4);
                }
                // horizontal sum of the 8 lanes
                cij = acc0[0] + acc0[1] + acc0[2] + acc0[3]
                    + acc1[0] + acc1[1] + acc1[2] + acc1[3];

                for (; k < n; k++, at++, bt++)              // remainder of n % 8
                    cij += *at * *bt;
                c[i * n + j] = cij;
            }

    _aligned_free(bT);
}

// ---------------------------------------------------------------------------
//  PH4 - control experiment: vectorization WITHOUT blocking
//
//  Same vector kernel as matrix_mult_vector but with the plain transpose loop
//  nest, to show how much of the improvement comes from blocking and how much
//  from the vector unit.
// ---------------------------------------------------------------------------
void matrix_mult_transpose_vector(int n, double *a, double *b, double *c)
{
    register int i, j, k;
    double *at, *bt;
    double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
    if (bT == NULL) { printf("Memory Allocation Error\n\n"); return; }

    // transpose
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            bT[j * n + i] = b[i * n + j];

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            v4df_u acc = {0.0, 0.0, 0.0, 0.0};
            double cij;

            at = &a[i * n];
            bt = &bT[j * n];
            for (k = 0; k <= n - 4; k += 4, at += 4, bt += 4)
                acc += *(v4df_u *)(at) * *(v4df_u *)(bt);

            cij = acc[0] + acc[1] + acc[2] + acc[3];

            for (; k < n; k++, at++, bt++)                  // remainder of n % 4
                cij += *at * *bt;
            c[i * n + j] = cij;
        }

    _aligned_free(bT);
}

// ---------------------------------------------------------------------------
//  PH5 - multi core: OpenMP counterpart of matrix_mult_vector (transpose +
//  blocking + GNU vector extensions).
//
//  This problem is embarrassingly parallel at row granularity: c[i*n+j] is
//  written by exactly one (i,j) pair, and bT is read-only during the multiply,
//  so no reduction/critical/atomic is needed -- unlike a shared running-sum
//  accumulator, where concurrent unsynchronized writes from multiple threads
//  would race and produce wrong, nondeterministic results.
//
//  The thread team is created ONCE via a single "#pragma omp parallel" wrapping
//  the whole jj/i/j nest, rather than opened/closed inside the jj block loop
//  (which would recreate the team n/block_size times, each recreation costing
//  far more than the work it protects). "#pragma omp for" is placed on the i
//  loop only, so loop order (jj outer, i, j inner) is unchanged from
//  matrix_mult_vector: every thread still executes every jj iteration, but the
//  i-range within each jj is work-shared across threads, with a cheap implicit
//  barrier (not a full team teardown/recreation) at the end of each "omp for".
//
//  False sharing: consecutive rows of c are n*sizeof(double) = n*8 bytes apart.
//  At the tested sizes (n=1024,2048,4096) that is >=8KB between rows, far more
//  than a 64-byte cache line, so two threads writing to different i's never
//  touch the same cache line. Not an issue at these sizes.
//
//  schedule(static): every i does the same amount of work (one full dot-product
//  per (i,j), same block width for every row), so the iteration space is already
//  load-balanced; static partitioning gives threads contiguous chunks with zero
//  runtime scheduling overhead. schedule(dynamic) would only help if rows had
//  unequal cost, which they do not here.
//
//  All loop indices, accumulators, and pointers used inside the parallel region
//  are declared inside that region, so each thread gets its own private copies
//  automatically -- not shared, and not `register` (OpenMP does not reliably
//  handle register-qualified loop variables).
// ---------------------------------------------------------------------------
void matrix_mult_omp(int n, int block_size, double *a, double *b, double *c)
{
    double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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
                    v4df_u acc0 = {0.0, 0.0, 0.0, 0.0};
                    v4df_u acc1 = {0.0, 0.0, 0.0, 0.0};
                    double cij;

                    at = &a[i * n];
                    bt = &bT[j * n];
                    for (k = 0; k <= n - 8; k += 8, at += 8, bt += 8) {
                        acc0 += *(v4df_u *)(at)     * *(v4df_u *)(bt);
                        acc1 += *(v4df_u *)(at + 4) * *(v4df_u *)(bt + 4);
                    }
                    cij = acc0[0] + acc0[1] + acc0[2] + acc0[3]
                        + acc1[0] + acc1[1] + acc1[2] + acc1[3];

                    for (; k < n; k++, at++, bt++)
                        cij += *at * *bt;
                    c[i * n + j] = cij;
                }
            }
        }
    }

    _aligned_free(bT);
}

// ---------------------------------------------------------------------------
//  PH5 - multi core: OpenMP counterpart of matrix_mult_cache_friendly
//  (transpose + blocking, 8-way scalar accumulators, no vector types) -- the
//  scalar counterpart to matrix_mult_omp, the same way
//  matrix_mult_cache_friendly is the scalar counterpart to matrix_mult_vector.
//  Parallelization strategy, false-sharing analysis and schedule choice are
//  identical to matrix_mult_omp above (see that comment).
// ---------------------------------------------------------------------------
void matrix_mult_omp_portable(int n, int block_size, double *a, double *b, double *c)
{
    double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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

    _aligned_free(bT);
}

// ---------------------------------------------------------------------------
//  PH5 - control experiment: OpenMP applied directly to matrix_mult_unroll_8,
//  without any cache blocking. This isolates how much of the multi-core speedup
//  comes from threading alone vs. from the cache blocking layered on in
//  matrix_mult_omp / matrix_mult_omp_portable -- the same "isolate one
//  variable" method PH4 used when it compared matrix_mult_transpose_vector
//  against matrix_mult_vector. There is no jj block loop here, so a single
//  parallel region + "omp for" on the i loop is enough -- still only one
//  thread-team creation. Same false-sharing / schedule(static) reasoning as
//  matrix_mult_omp applies.
// ---------------------------------------------------------------------------
void matrix_mult_omp_unroll8(int n, double *a, double *b, double *c)
{
    double *bT = (double *)_aligned_malloc(n * n * sizeof(double), 64);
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

    _aligned_free(bT);
}

int main()
{
    clock_t t0, t1;
    int n, ref;

    do{
        printf("Input size of matrix, n = ");
        scanf("%d", &n);

        ref = 0;

        double *A  = (double*)_aligned_malloc(n * n * sizeof(double), 64 /*sizeof(double)*/); //  64 is cache line size
        double *B  = (double*)_aligned_malloc(n * n * sizeof(double), 64 /*sizeof(double)*/);
        double *C1 = (double*)_aligned_malloc(n * n * sizeof(double), 64 /*sizeof(double)*/);
        double *C2 = (double*)_aligned_malloc(n * n * sizeof(double), 64 /*sizeof(double)*/);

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


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_unroll_8 (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_unroll_8(n, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_unroll_8 = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_cache_friendly (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;

            int block_size;
            printf("\n\tInput size of block = ");
            scanf("%d", &block_size);

            t0 = clock();
            matrix_mult_cache_friendly(n, block_size, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_cache_friendly = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_vector (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;

            int block_size;
            printf("\n\tInput size of block = ");
            scanf("%d", &block_size);

            t0 = clock();
            matrix_mult_vector(n, block_size, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_vector = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_transpose_vector (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_transpose_vector(n, A, B, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_transpose_vector = %0.2f s", (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_omp (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;

            int block_size, num_threads;
            double w0, w1;
            printf("\n\tInput size of block = ");
            scanf("%d", &block_size);
            printf("\n\tInput number of threads = ");
            scanf("%d", &num_threads);
            omp_set_num_threads(num_threads);

            w0 = omp_get_wtime();
            matrix_mult_omp(n, block_size, A, B, ref == 1 ? C1 : C2);
            w1 = omp_get_wtime();
            printf("\n\t\t\tExecution time of matrix_mult_omp = %0.2f s", (float)(w1-w0));
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_omp_portable (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;

            int block_size, num_threads;
            double w0, w1;
            printf("\n\tInput size of block = ");
            scanf("%d", &block_size);
            printf("\n\tInput number of threads = ");
            scanf("%d", &num_threads);
            omp_set_num_threads(num_threads);

            w0 = omp_get_wtime();
            matrix_mult_omp_portable(n, block_size, A, B, ref == 1 ? C1 : C2);
            w1 = omp_get_wtime();
            printf("\n\t\t\tExecution time of matrix_mult_omp_portable = %0.2f s", (float)(w1-w0));
        }


        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_omp_unroll8 (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;

            int num_threads;
            double w0, w1;
            printf("\n\tInput number of threads = ");
            scanf("%d", &num_threads);
            omp_set_num_threads(num_threads);

            w0 = omp_get_wtime();
            matrix_mult_omp_unroll8(n, A, B, ref == 1 ? C1 : C2);
            w1 = omp_get_wtime();
            printf("\n\t\t\tExecution time of matrix_mult_omp_unroll8 = %0.2f s", (float)(w1-w0));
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

        _aligned_free(A);
        _aligned_free(B);
        _aligned_free(C1);
        _aligned_free(C2);

        //fflush(stdin);
        CLEAR_STDIN();
        printf("\n\nDo you want to continue (y/n)? ");

    } while(getchar() == 'y');

    return 0;
}
