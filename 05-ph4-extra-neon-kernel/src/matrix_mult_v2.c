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

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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

/* ==================================================================== */
/* ============ PH4-extra: optimizing matrix_mult_vector_4x32 ========= */
/* ==================================================================== */

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

/*
 * Faithful clang/macOS port of the professor's matrix_mult_vector_4x32
 * (see matrix_mult_vector_4x32.c) - this is the BASELINE all PH4-extra
 * speedups are measured against. The original relies on GCC-only behavior:
 * pinned-register variables (ymm4-15, r10-r12) plus bare asm() statements
 * with hard-coded registers and no operands/clobbers. Under clang the
 * accumulator-zeroing C statements are dead stores that may be deleted and
 * pinned registers are not guaranteed outside asm operands, so this port
 * keeps the professor's instruction stream verbatim (9x prefetcht0,
 * 4x vbroadcastsd, 32x vfmadd231pd at B-panel offsets 0x000-0x3e0,
 * 8x vmovapd stores per k-iteration) inside ONE asm volatile block per
 * (j,i) so the compiler cannot reorder, delete, or spill any of it.
 * Loop control (at += 4 doubles = 0x20, bt += 32 v4df = 0x400) matches the
 * original's k-loop increments; _aligned_malloc is mapped to the portable
 * ALIGNED_MALLOC shim.
 */
int matrix_mult_vector_4x32_ported(int n, double *A, double *b, double *C)
{
    int i, j, k;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }

    double *B = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (B == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    /* pack B into 32-wide column panels, exactly like the original */
    double *bb = B;
    for (j = 0; j < n; j += 32)
        for (i = 0; i < n; i++)
            for (k = 0; k < 32; k++)
                *bb++ = b[(size_t)i * n + j + k];

    for (j = 0; j < n; j += 32) {
        for (i = 0; i < n; i++) {
            const double *at = A + (size_t)i * n;
            const double *at_end = at + n;
            const double *bt = B + (size_t)j * n;
            double *cp = C + (size_t)i * n + j;

            asm volatile(
                "vxorpd %%ymm8,  %%ymm8,  %%ymm8            \n\t"
                "vxorpd %%ymm9,  %%ymm9,  %%ymm9            \n\t"
                "vxorpd %%ymm10, %%ymm10, %%ymm10           \n\t"
                "vxorpd %%ymm11, %%ymm11, %%ymm11           \n\t"
                "vxorpd %%ymm12, %%ymm12, %%ymm12           \n\t"
                "vxorpd %%ymm13, %%ymm13, %%ymm13           \n\t"
                "vxorpd %%ymm14, %%ymm14, %%ymm14           \n\t"
                "vxorpd %%ymm15, %%ymm15, %%ymm15           \n\t"
                "1:                                         \n\t"
                "prefetcht0 (%[at])                         \n\t"
                "prefetcht0 0x000(%[bt])                    \n\t"
                "prefetcht0 0x080(%[bt])                    \n\t"
                "prefetcht0 0x100(%[bt])                    \n\t"
                "prefetcht0 0x180(%[bt])                    \n\t"
                "prefetcht0 0x200(%[bt])                    \n\t"
                "prefetcht0 0x280(%[bt])                    \n\t"
                "prefetcht0 0x300(%[bt])                    \n\t"
                "prefetcht0 0x380(%[bt])                    \n\t"
                "vbroadcastsd 0x00(%[at]), %%ymm4           \n\t"
                "vbroadcastsd 0x08(%[at]), %%ymm5           \n\t"
                "vbroadcastsd 0x10(%[at]), %%ymm6           \n\t"
                "vbroadcastsd 0x18(%[at]), %%ymm7           \n\t"
                "vfmadd231pd 0x000(%[bt]), %%ymm4, %%ymm8   \n\t"
                "vfmadd231pd 0x020(%[bt]), %%ymm4, %%ymm9   \n\t"
                "vfmadd231pd 0x040(%[bt]), %%ymm4, %%ymm10  \n\t"
                "vfmadd231pd 0x060(%[bt]), %%ymm4, %%ymm11  \n\t"
                "vfmadd231pd 0x080(%[bt]), %%ymm4, %%ymm12  \n\t"
                "vfmadd231pd 0x0a0(%[bt]), %%ymm4, %%ymm13  \n\t"
                "vfmadd231pd 0x0c0(%[bt]), %%ymm4, %%ymm14  \n\t"
                "vfmadd231pd 0x0e0(%[bt]), %%ymm4, %%ymm15  \n\t"
                "vfmadd231pd 0x100(%[bt]), %%ymm5, %%ymm8   \n\t"
                "vfmadd231pd 0x120(%[bt]), %%ymm5, %%ymm9   \n\t"
                "vfmadd231pd 0x140(%[bt]), %%ymm5, %%ymm10  \n\t"
                "vfmadd231pd 0x160(%[bt]), %%ymm5, %%ymm11  \n\t"
                "vfmadd231pd 0x180(%[bt]), %%ymm5, %%ymm12  \n\t"
                "vfmadd231pd 0x1a0(%[bt]), %%ymm5, %%ymm13  \n\t"
                "vfmadd231pd 0x1c0(%[bt]), %%ymm5, %%ymm14  \n\t"
                "vfmadd231pd 0x1e0(%[bt]), %%ymm5, %%ymm15  \n\t"
                "vfmadd231pd 0x200(%[bt]), %%ymm6, %%ymm8   \n\t"
                "vfmadd231pd 0x220(%[bt]), %%ymm6, %%ymm9   \n\t"
                "vfmadd231pd 0x240(%[bt]), %%ymm6, %%ymm10  \n\t"
                "vfmadd231pd 0x260(%[bt]), %%ymm6, %%ymm11  \n\t"
                "vfmadd231pd 0x280(%[bt]), %%ymm6, %%ymm12  \n\t"
                "vfmadd231pd 0x2a0(%[bt]), %%ymm6, %%ymm13  \n\t"
                "vfmadd231pd 0x2c0(%[bt]), %%ymm6, %%ymm14  \n\t"
                "vfmadd231pd 0x2e0(%[bt]), %%ymm6, %%ymm15  \n\t"
                "vfmadd231pd 0x300(%[bt]), %%ymm7, %%ymm8   \n\t"
                "vfmadd231pd 0x320(%[bt]), %%ymm7, %%ymm9   \n\t"
                "vfmadd231pd 0x340(%[bt]), %%ymm7, %%ymm10  \n\t"
                "vfmadd231pd 0x360(%[bt]), %%ymm7, %%ymm11  \n\t"
                "vfmadd231pd 0x380(%[bt]), %%ymm7, %%ymm12  \n\t"
                "vfmadd231pd 0x3a0(%[bt]), %%ymm7, %%ymm13  \n\t"
                "vfmadd231pd 0x3c0(%[bt]), %%ymm7, %%ymm14  \n\t"
                "vfmadd231pd 0x3e0(%[bt]), %%ymm7, %%ymm15  \n\t"
                "add $0x20,  %[at]                          \n\t"
                "add $0x400, %[bt]                          \n\t"
                "cmp %[aend], %[at]                         \n\t"
                "jb 1b                                      \n\t"
                "vmovapd %%ymm8,  0x00(%[cp])               \n\t"
                "vmovapd %%ymm9,  0x20(%[cp])               \n\t"
                "vmovapd %%ymm10, 0x40(%[cp])               \n\t"
                "vmovapd %%ymm11, 0x60(%[cp])               \n\t"
                "vmovapd %%ymm12, 0x80(%[cp])               \n\t"
                "vmovapd %%ymm13, 0xA0(%[cp])               \n\t"
                "vmovapd %%ymm14, 0xC0(%[cp])               \n\t"
                "vmovapd %%ymm15, 0xE0(%[cp])               \n\t"
                : [at] "+r"(at), [bt] "+r"(bt)
                : [aend] "r"(at_end), [cp] "r"(cp)
                : "xmm4", "xmm5", "xmm6", "xmm7",
                  "xmm8", "xmm9", "xmm10", "xmm11",
                  "xmm12", "xmm13", "xmm14", "xmm15",
                  "memory", "cc");
        }
    }
    ALIGNED_FREE(B);
    return 0;
}

/* Ablation: identical to matrix_mult_vector_4x32_ported minus the nine
 * prefetcht0 instructions per k-iteration (the M2's hardware prefetchers
 * already track these sequential streams, so the hints only cost slots). */
int matrix_mult_vector_4x32_ported_nopf(int n, double *A, double *b, double *C)
{
    int i, j, k;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }

    double *B = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (B == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    double *bb = B;
    for (j = 0; j < n; j += 32)
        for (i = 0; i < n; i++)
            for (k = 0; k < 32; k++)
                *bb++ = b[(size_t)i * n + j + k];

    for (j = 0; j < n; j += 32) {
        for (i = 0; i < n; i++) {
            const double *at = A + (size_t)i * n;
            const double *at_end = at + n;
            const double *bt = B + (size_t)j * n;
            double *cp = C + (size_t)i * n + j;

            asm volatile(
                "vxorpd %%ymm8,  %%ymm8,  %%ymm8            \n\t"
                "vxorpd %%ymm9,  %%ymm9,  %%ymm9            \n\t"
                "vxorpd %%ymm10, %%ymm10, %%ymm10           \n\t"
                "vxorpd %%ymm11, %%ymm11, %%ymm11           \n\t"
                "vxorpd %%ymm12, %%ymm12, %%ymm12           \n\t"
                "vxorpd %%ymm13, %%ymm13, %%ymm13           \n\t"
                "vxorpd %%ymm14, %%ymm14, %%ymm14           \n\t"
                "vxorpd %%ymm15, %%ymm15, %%ymm15           \n\t"
                "1:                                         \n\t"
                "vbroadcastsd 0x00(%[at]), %%ymm4           \n\t"
                "vbroadcastsd 0x08(%[at]), %%ymm5           \n\t"
                "vbroadcastsd 0x10(%[at]), %%ymm6           \n\t"
                "vbroadcastsd 0x18(%[at]), %%ymm7           \n\t"
                "vfmadd231pd 0x000(%[bt]), %%ymm4, %%ymm8   \n\t"
                "vfmadd231pd 0x020(%[bt]), %%ymm4, %%ymm9   \n\t"
                "vfmadd231pd 0x040(%[bt]), %%ymm4, %%ymm10  \n\t"
                "vfmadd231pd 0x060(%[bt]), %%ymm4, %%ymm11  \n\t"
                "vfmadd231pd 0x080(%[bt]), %%ymm4, %%ymm12  \n\t"
                "vfmadd231pd 0x0a0(%[bt]), %%ymm4, %%ymm13  \n\t"
                "vfmadd231pd 0x0c0(%[bt]), %%ymm4, %%ymm14  \n\t"
                "vfmadd231pd 0x0e0(%[bt]), %%ymm4, %%ymm15  \n\t"
                "vfmadd231pd 0x100(%[bt]), %%ymm5, %%ymm8   \n\t"
                "vfmadd231pd 0x120(%[bt]), %%ymm5, %%ymm9   \n\t"
                "vfmadd231pd 0x140(%[bt]), %%ymm5, %%ymm10  \n\t"
                "vfmadd231pd 0x160(%[bt]), %%ymm5, %%ymm11  \n\t"
                "vfmadd231pd 0x180(%[bt]), %%ymm5, %%ymm12  \n\t"
                "vfmadd231pd 0x1a0(%[bt]), %%ymm5, %%ymm13  \n\t"
                "vfmadd231pd 0x1c0(%[bt]), %%ymm5, %%ymm14  \n\t"
                "vfmadd231pd 0x1e0(%[bt]), %%ymm5, %%ymm15  \n\t"
                "vfmadd231pd 0x200(%[bt]), %%ymm6, %%ymm8   \n\t"
                "vfmadd231pd 0x220(%[bt]), %%ymm6, %%ymm9   \n\t"
                "vfmadd231pd 0x240(%[bt]), %%ymm6, %%ymm10  \n\t"
                "vfmadd231pd 0x260(%[bt]), %%ymm6, %%ymm11  \n\t"
                "vfmadd231pd 0x280(%[bt]), %%ymm6, %%ymm12  \n\t"
                "vfmadd231pd 0x2a0(%[bt]), %%ymm6, %%ymm13  \n\t"
                "vfmadd231pd 0x2c0(%[bt]), %%ymm6, %%ymm14  \n\t"
                "vfmadd231pd 0x2e0(%[bt]), %%ymm6, %%ymm15  \n\t"
                "vfmadd231pd 0x300(%[bt]), %%ymm7, %%ymm8   \n\t"
                "vfmadd231pd 0x320(%[bt]), %%ymm7, %%ymm9   \n\t"
                "vfmadd231pd 0x340(%[bt]), %%ymm7, %%ymm10  \n\t"
                "vfmadd231pd 0x360(%[bt]), %%ymm7, %%ymm11  \n\t"
                "vfmadd231pd 0x380(%[bt]), %%ymm7, %%ymm12  \n\t"
                "vfmadd231pd 0x3a0(%[bt]), %%ymm7, %%ymm13  \n\t"
                "vfmadd231pd 0x3c0(%[bt]), %%ymm7, %%ymm14  \n\t"
                "vfmadd231pd 0x3e0(%[bt]), %%ymm7, %%ymm15  \n\t"
                "add $0x20,  %[at]                          \n\t"
                "add $0x400, %[bt]                          \n\t"
                "cmp %[aend], %[at]                         \n\t"
                "jb 1b                                      \n\t"
                "vmovapd %%ymm8,  0x00(%[cp])               \n\t"
                "vmovapd %%ymm9,  0x20(%[cp])               \n\t"
                "vmovapd %%ymm10, 0x40(%[cp])               \n\t"
                "vmovapd %%ymm11, 0x60(%[cp])               \n\t"
                "vmovapd %%ymm12, 0x80(%[cp])               \n\t"
                "vmovapd %%ymm13, 0xA0(%[cp])               \n\t"
                "vmovapd %%ymm14, 0xC0(%[cp])               \n\t"
                "vmovapd %%ymm15, 0xE0(%[cp])               \n\t"
                : [at] "+r"(at), [bt] "+r"(bt)
                : [aend] "r"(at_end), [cp] "r"(cp)
                : "xmm4", "xmm5", "xmm6", "xmm7",
                  "xmm8", "xmm9", "xmm10", "xmm11",
                  "xmm12", "xmm13", "xmm14", "xmm15",
                  "memory", "cc");
        }
    }
    ALIGNED_FREE(B);
    return 0;
}

/*
 * k-blocked variant of the (prefetch-free) 4x32 kernel: the k loop consumes
 * the B panel in kc-row chunks of 32*kc*8 bytes so the streamed chunk stays
 * L1-resident while being reused across all n rows of A. C is zeroed once,
 * then each k-chunk loads/accumulates/stores the eight ymm accumulators
 * (16 extra ops per 8*kc FMAs). Same 4x vbroadcastsd + 32x memory-operand
 * vfmadd231pd instruction stream inside the loop.
 */
static int matrix_mult_vector_4x32_kb(int n, int kc, double *A, double *b, double *C)
{
    int i, j, k, kb;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }
    if (kc > n) kc = n;

    double *B = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (B == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    double *bb = B;
    for (j = 0; j < n; j += 32)
        for (i = 0; i < n; i++)
            for (k = 0; k < 32; k++)
                *bb++ = b[(size_t)i * n + j + k];

    {   /* C accumulates across k-chunks, so start from zero */
        size_t x, nn = (size_t)n * n;
        for (x = 0; x < nn; x++) C[x] = 0.0;
    }

    for (j = 0; j < n; j += 32) {
        for (kb = 0; kb < n; kb += kc) {
            const int kend = (kb + kc < n) ? kb + kc : n;
            for (i = 0; i < n; i++) {
                const double *at = A + (size_t)i * n + kb;
                const double *at_end = A + (size_t)i * n + kend;
                const double *bt = B + (size_t)j * n + (size_t)kb * 32;
                double *cp = C + (size_t)i * n + j;

                asm volatile(
                    "vmovapd 0x00(%[cp]), %%ymm8                \n\t"
                    "vmovapd 0x20(%[cp]), %%ymm9                \n\t"
                    "vmovapd 0x40(%[cp]), %%ymm10               \n\t"
                    "vmovapd 0x60(%[cp]), %%ymm11               \n\t"
                    "vmovapd 0x80(%[cp]), %%ymm12               \n\t"
                    "vmovapd 0xA0(%[cp]), %%ymm13               \n\t"
                    "vmovapd 0xC0(%[cp]), %%ymm14               \n\t"
                    "vmovapd 0xE0(%[cp]), %%ymm15               \n\t"
                    "1:                                         \n\t"
                    "vbroadcastsd 0x00(%[at]), %%ymm4           \n\t"
                    "vbroadcastsd 0x08(%[at]), %%ymm5           \n\t"
                    "vbroadcastsd 0x10(%[at]), %%ymm6           \n\t"
                    "vbroadcastsd 0x18(%[at]), %%ymm7           \n\t"
                    "vfmadd231pd 0x000(%[bt]), %%ymm4, %%ymm8   \n\t"
                    "vfmadd231pd 0x020(%[bt]), %%ymm4, %%ymm9   \n\t"
                    "vfmadd231pd 0x040(%[bt]), %%ymm4, %%ymm10  \n\t"
                    "vfmadd231pd 0x060(%[bt]), %%ymm4, %%ymm11  \n\t"
                    "vfmadd231pd 0x080(%[bt]), %%ymm4, %%ymm12  \n\t"
                    "vfmadd231pd 0x0a0(%[bt]), %%ymm4, %%ymm13  \n\t"
                    "vfmadd231pd 0x0c0(%[bt]), %%ymm4, %%ymm14  \n\t"
                    "vfmadd231pd 0x0e0(%[bt]), %%ymm4, %%ymm15  \n\t"
                    "vfmadd231pd 0x100(%[bt]), %%ymm5, %%ymm8   \n\t"
                    "vfmadd231pd 0x120(%[bt]), %%ymm5, %%ymm9   \n\t"
                    "vfmadd231pd 0x140(%[bt]), %%ymm5, %%ymm10  \n\t"
                    "vfmadd231pd 0x160(%[bt]), %%ymm5, %%ymm11  \n\t"
                    "vfmadd231pd 0x180(%[bt]), %%ymm5, %%ymm12  \n\t"
                    "vfmadd231pd 0x1a0(%[bt]), %%ymm5, %%ymm13  \n\t"
                    "vfmadd231pd 0x1c0(%[bt]), %%ymm5, %%ymm14  \n\t"
                    "vfmadd231pd 0x1e0(%[bt]), %%ymm5, %%ymm15  \n\t"
                    "vfmadd231pd 0x200(%[bt]), %%ymm6, %%ymm8   \n\t"
                    "vfmadd231pd 0x220(%[bt]), %%ymm6, %%ymm9   \n\t"
                    "vfmadd231pd 0x240(%[bt]), %%ymm6, %%ymm10  \n\t"
                    "vfmadd231pd 0x260(%[bt]), %%ymm6, %%ymm11  \n\t"
                    "vfmadd231pd 0x280(%[bt]), %%ymm6, %%ymm12  \n\t"
                    "vfmadd231pd 0x2a0(%[bt]), %%ymm6, %%ymm13  \n\t"
                    "vfmadd231pd 0x2c0(%[bt]), %%ymm6, %%ymm14  \n\t"
                    "vfmadd231pd 0x2e0(%[bt]), %%ymm6, %%ymm15  \n\t"
                    "vfmadd231pd 0x300(%[bt]), %%ymm7, %%ymm8   \n\t"
                    "vfmadd231pd 0x320(%[bt]), %%ymm7, %%ymm9   \n\t"
                    "vfmadd231pd 0x340(%[bt]), %%ymm7, %%ymm10  \n\t"
                    "vfmadd231pd 0x360(%[bt]), %%ymm7, %%ymm11  \n\t"
                    "vfmadd231pd 0x380(%[bt]), %%ymm7, %%ymm12  \n\t"
                    "vfmadd231pd 0x3a0(%[bt]), %%ymm7, %%ymm13  \n\t"
                    "vfmadd231pd 0x3c0(%[bt]), %%ymm7, %%ymm14  \n\t"
                    "vfmadd231pd 0x3e0(%[bt]), %%ymm7, %%ymm15  \n\t"
                    "add $0x20,  %[at]                          \n\t"
                    "add $0x400, %[bt]                          \n\t"
                    "cmp %[aend], %[at]                         \n\t"
                    "jb 1b                                      \n\t"
                    "vmovapd %%ymm8,  0x00(%[cp])               \n\t"
                    "vmovapd %%ymm9,  0x20(%[cp])               \n\t"
                    "vmovapd %%ymm10, 0x40(%[cp])               \n\t"
                    "vmovapd %%ymm11, 0x60(%[cp])               \n\t"
                    "vmovapd %%ymm12, 0x80(%[cp])               \n\t"
                    "vmovapd %%ymm13, 0xA0(%[cp])               \n\t"
                    "vmovapd %%ymm14, 0xC0(%[cp])               \n\t"
                    "vmovapd %%ymm15, 0xE0(%[cp])               \n\t"
                    : [at] "+r"(at), [bt] "+r"(bt)
                    : [aend] "r"(at_end), [cp] "r"(cp)
                    : "xmm4", "xmm5", "xmm6", "xmm7",
                      "xmm8", "xmm9", "xmm10", "xmm11",
                      "xmm12", "xmm13", "xmm14", "xmm15",
                      "memory", "cc");
            }
        }
    }
    ALIGNED_FREE(B);
    return 0;
}

int matrix_mult_vector_4x32_kb256(int n, double *A, double *b, double *C)
{ return matrix_mult_vector_4x32_kb(n, 256, A, b, C); }

/*
 * Register-blocked micro-kernel: a 4-row x 8-column block of C is held in
 * 8 ymm accumulators. B is packed into 8-wide column panels so the two
 * panel loads per k are shared by all four A rows: 6 loads per 8 FMAs
 * (0.75 loads/FMA) vs the original's 36 loads per 32 FMAs (1.125), and the
 * B panel is streamed once per 4 rows of A instead of once per row (4x less
 * cache traffic on B). On native AVX2 hardware this is the classic win; the
 * PH4-extra report discusses why Rosetta's translation cost model (memory-
 * operand FMA cheaper than separate load + register FMA) neutralizes it.
 */
int matrix_mult_vector_opt_4x8(int n, double *A, double *b, double *C)
{
    int i, jp, k, t;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }

    double *Bp = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (Bp == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    /* pack B into 8-wide column panels: panel jp, row k -> B[k][jp..jp+7] */
    double *bb = Bp;
    for (jp = 0; jp < n; jp += 8)
        for (k = 0; k < n; k++)
            for (t = 0; t < 8; t++)
                *bb++ = b[(size_t)k * n + jp + t];

    for (jp = 0; jp < n; jp += 8) {
        const double *bpanel = Bp + (size_t)jp * n;
        for (i = 0; i < n; i += 4) {
            const double *a0 = A + (size_t)i * n;
            const double *a1 = a0 + n;
            const double *a2 = a1 + n;
            const double *a3 = a2 + n;
            const double *bp = bpanel;

            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
            __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();

            for (k = 0; k < n; k++, bp += 8) {
                __m256d b0 = _mm256_loadu_pd(bp);
                __m256d b1 = _mm256_loadu_pd(bp + 4);
                __m256d av;
                av  = _mm256_broadcast_sd(a0 + k);
                c00 = _mm256_fmadd_pd(av, b0, c00);
                c01 = _mm256_fmadd_pd(av, b1, c01);
                av  = _mm256_broadcast_sd(a1 + k);
                c10 = _mm256_fmadd_pd(av, b0, c10);
                c11 = _mm256_fmadd_pd(av, b1, c11);
                av  = _mm256_broadcast_sd(a2 + k);
                c20 = _mm256_fmadd_pd(av, b0, c20);
                c21 = _mm256_fmadd_pd(av, b1, c21);
                av  = _mm256_broadcast_sd(a3 + k);
                c30 = _mm256_fmadd_pd(av, b0, c30);
                c31 = _mm256_fmadd_pd(av, b1, c31);
            }

            double *cp = C + (size_t)i * n + jp;
            _mm256_storeu_pd(cp,                    c00);
            _mm256_storeu_pd(cp + 4,                c01);
            _mm256_storeu_pd(cp + (size_t)n,        c10);
            _mm256_storeu_pd(cp + (size_t)n + 4,    c11);
            _mm256_storeu_pd(cp + 2 * (size_t)n,     c20);
            _mm256_storeu_pd(cp + 2 * (size_t)n + 4, c21);
            _mm256_storeu_pd(cp + 3 * (size_t)n,     c30);
            _mm256_storeu_pd(cp + 3 * (size_t)n + 4, c31);
        }
    }
    ALIGNED_FREE(Bp);
    return 0;
}

/*
 * Design-space variant: 2 rows x 16 columns (8 accumulators, 4 B loads +
 * 2 broadcasts per k = 0.75 loads/FMA, but only 2x B-panel reuse).
 */
int matrix_mult_vector_opt_2x16(int n, double *A, double *b, double *C)
{
    int i, jp, k, t;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }

    double *Bp = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (Bp == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    double *bb = Bp;
    for (jp = 0; jp < n; jp += 16)
        for (k = 0; k < n; k++)
            for (t = 0; t < 16; t++)
                *bb++ = b[(size_t)k * n + jp + t];

    for (jp = 0; jp < n; jp += 16) {
        const double *bpanel = Bp + (size_t)jp * n;
        for (i = 0; i < n; i += 2) {
            const double *a0 = A + (size_t)i * n;
            const double *a1 = a0 + n;
            const double *bp = bpanel;

            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
            __m256d c02 = _mm256_setzero_pd(), c03 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c12 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();

            for (k = 0; k < n; k++, bp += 16) {
                __m256d b0 = _mm256_loadu_pd(bp);
                __m256d b1 = _mm256_loadu_pd(bp + 4);
                __m256d b2 = _mm256_loadu_pd(bp + 8);
                __m256d b3 = _mm256_loadu_pd(bp + 12);
                __m256d av;
                av  = _mm256_broadcast_sd(a0 + k);
                c00 = _mm256_fmadd_pd(av, b0, c00);
                c01 = _mm256_fmadd_pd(av, b1, c01);
                c02 = _mm256_fmadd_pd(av, b2, c02);
                c03 = _mm256_fmadd_pd(av, b3, c03);
                av  = _mm256_broadcast_sd(a1 + k);
                c10 = _mm256_fmadd_pd(av, b0, c10);
                c11 = _mm256_fmadd_pd(av, b1, c11);
                c12 = _mm256_fmadd_pd(av, b2, c12);
                c13 = _mm256_fmadd_pd(av, b3, c13);
            }

            double *cp = C + (size_t)i * n + jp;
            _mm256_storeu_pd(cp,      c00);
            _mm256_storeu_pd(cp + 4,  c01);
            _mm256_storeu_pd(cp + 8,  c02);
            _mm256_storeu_pd(cp + 12, c03);
            cp += n;
            _mm256_storeu_pd(cp,      c10);
            _mm256_storeu_pd(cp + 4,  c11);
            _mm256_storeu_pd(cp + 8,  c12);
            _mm256_storeu_pd(cp + 12, c13);
        }
    }
    ALIGNED_FREE(Bp);
    return 0;
}

/*
 * Design-space variant: 4 rows x 12 columns = 12 accumulators + 3 B loads +
 * 1 broadcast = exactly 16 ymm registers; 7 loads per 12 FMAs
 * (0.583 loads/FMA). Since n is a multiple of 32 but not of 12, B is packed
 * into 12-wide panels plus one remainder panel of width n%12 (4 or 8 for
 * n = 1024/2048/4096), handled by narrower 4x8 / 4x4 kernel bodies.
 */
int matrix_mult_vector_opt_4x12(int n, double *A, double *b, double *C)
{
    int i, jp, k, t;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }

    const int rem = n % 12;          /* 0, 4 or 8 (n is a multiple of 4) */
    const int n12 = n - rem;         /* columns covered by 12-wide panels */

    double *Bp = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (Bp == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    /* pack: 12-wide panels, then one rem-wide panel (base = Bp + jp*n) */
    double *bb = Bp;
    for (jp = 0; jp < n12; jp += 12)
        for (k = 0; k < n; k++)
            for (t = 0; t < 12; t++)
                *bb++ = b[(size_t)k * n + jp + t];
    for (k = 0; k < n; k++)
        for (t = 0; t < rem; t++)
            *bb++ = b[(size_t)k * n + n12 + t];

    for (jp = 0; jp < n12; jp += 12) {
        const double *bpanel = Bp + (size_t)jp * n;
        for (i = 0; i < n; i += 4) {
            const double *a0 = A + (size_t)i * n;
            const double *a1 = a0 + n;
            const double *a2 = a1 + n;
            const double *a3 = a2 + n;
            const double *bp = bpanel;

            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(), c02 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
            __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd(), c22 = _mm256_setzero_pd();
            __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd(), c32 = _mm256_setzero_pd();

            for (k = 0; k < n; k++, bp += 12) {
                __m256d b0 = _mm256_loadu_pd(bp);
                __m256d b1 = _mm256_loadu_pd(bp + 4);
                __m256d b2 = _mm256_loadu_pd(bp + 8);
                __m256d av;
                av  = _mm256_broadcast_sd(a0 + k);
                c00 = _mm256_fmadd_pd(av, b0, c00);
                c01 = _mm256_fmadd_pd(av, b1, c01);
                c02 = _mm256_fmadd_pd(av, b2, c02);
                av  = _mm256_broadcast_sd(a1 + k);
                c10 = _mm256_fmadd_pd(av, b0, c10);
                c11 = _mm256_fmadd_pd(av, b1, c11);
                c12 = _mm256_fmadd_pd(av, b2, c12);
                av  = _mm256_broadcast_sd(a2 + k);
                c20 = _mm256_fmadd_pd(av, b0, c20);
                c21 = _mm256_fmadd_pd(av, b1, c21);
                c22 = _mm256_fmadd_pd(av, b2, c22);
                av  = _mm256_broadcast_sd(a3 + k);
                c30 = _mm256_fmadd_pd(av, b0, c30);
                c31 = _mm256_fmadd_pd(av, b1, c31);
                c32 = _mm256_fmadd_pd(av, b2, c32);
            }

            double *cp = C + (size_t)i * n + jp;
            _mm256_storeu_pd(cp,      c00);
            _mm256_storeu_pd(cp + 4,  c01);
            _mm256_storeu_pd(cp + 8,  c02);
            cp += n;
            _mm256_storeu_pd(cp,      c10);
            _mm256_storeu_pd(cp + 4,  c11);
            _mm256_storeu_pd(cp + 8,  c12);
            cp += n;
            _mm256_storeu_pd(cp,      c20);
            _mm256_storeu_pd(cp + 4,  c21);
            _mm256_storeu_pd(cp + 8,  c22);
            cp += n;
            _mm256_storeu_pd(cp,      c30);
            _mm256_storeu_pd(cp + 4,  c31);
            _mm256_storeu_pd(cp + 8,  c32);
        }
    }

    if (rem == 8) {
        const double *bpanel = Bp + (size_t)n12 * n;
        for (i = 0; i < n; i += 4) {
            const double *a0 = A + (size_t)i * n;
            const double *a1 = a0 + n;
            const double *a2 = a1 + n;
            const double *a3 = a2 + n;
            const double *bp = bpanel;

            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
            __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();

            for (k = 0; k < n; k++, bp += 8) {
                __m256d b0 = _mm256_loadu_pd(bp);
                __m256d b1 = _mm256_loadu_pd(bp + 4);
                __m256d av;
                av  = _mm256_broadcast_sd(a0 + k);
                c00 = _mm256_fmadd_pd(av, b0, c00);
                c01 = _mm256_fmadd_pd(av, b1, c01);
                av  = _mm256_broadcast_sd(a1 + k);
                c10 = _mm256_fmadd_pd(av, b0, c10);
                c11 = _mm256_fmadd_pd(av, b1, c11);
                av  = _mm256_broadcast_sd(a2 + k);
                c20 = _mm256_fmadd_pd(av, b0, c20);
                c21 = _mm256_fmadd_pd(av, b1, c21);
                av  = _mm256_broadcast_sd(a3 + k);
                c30 = _mm256_fmadd_pd(av, b0, c30);
                c31 = _mm256_fmadd_pd(av, b1, c31);
            }

            double *cp = C + (size_t)i * n + n12;
            _mm256_storeu_pd(cp,                    c00);
            _mm256_storeu_pd(cp + 4,                c01);
            _mm256_storeu_pd(cp + (size_t)n,        c10);
            _mm256_storeu_pd(cp + (size_t)n + 4,    c11);
            _mm256_storeu_pd(cp + 2 * (size_t)n,     c20);
            _mm256_storeu_pd(cp + 2 * (size_t)n + 4, c21);
            _mm256_storeu_pd(cp + 3 * (size_t)n,     c30);
            _mm256_storeu_pd(cp + 3 * (size_t)n + 4, c31);
        }
    } else if (rem == 4) {
        const double *bpanel = Bp + (size_t)n12 * n;
        for (i = 0; i < n; i += 4) {
            const double *a0 = A + (size_t)i * n;
            const double *a1 = a0 + n;
            const double *a2 = a1 + n;
            const double *a3 = a2 + n;
            const double *bp = bpanel;

            __m256d c0 = _mm256_setzero_pd();
            __m256d c1 = _mm256_setzero_pd();
            __m256d c2 = _mm256_setzero_pd();
            __m256d c3 = _mm256_setzero_pd();

            for (k = 0; k < n; k++, bp += 4) {
                __m256d b0 = _mm256_loadu_pd(bp);
                c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(a0 + k), b0, c0);
                c1 = _mm256_fmadd_pd(_mm256_broadcast_sd(a1 + k), b0, c1);
                c2 = _mm256_fmadd_pd(_mm256_broadcast_sd(a2 + k), b0, c2);
                c3 = _mm256_fmadd_pd(_mm256_broadcast_sd(a3 + k), b0, c3);
            }

            double *cp = C + (size_t)i * n + n12;
            _mm256_storeu_pd(cp,                 c0);
            _mm256_storeu_pd(cp + (size_t)n,     c1);
            _mm256_storeu_pd(cp + 2 * (size_t)n, c2);
            _mm256_storeu_pd(cp + 3 * (size_t)n, c3);
        }
    }

    ALIGNED_FREE(Bp);
    return 0;
}

#endif /* __x86_64__ && __AVX2__ && __FMA__ */

#if defined(__aarch64__)

/*
 * PH4-extra optimized kernel: native arm64 NEON reimplementation of the
 * 4x32 kernel's algorithm for the machine the benchmark actually runs on
 * (Apple M2 Pro). The professor's kernel is x86-only and can execute on
 * this machine only through Rosetta 2 binary translation, which caps its
 * translated SIMD streams at ~1.5 instructions/cycle; this kernel runs on
 * the same P-core natively.
 *
 * Same idea as the original (pack B into column panels, broadcast A
 * elements, FMA into C accumulators), re-expressed for NEON: a 4-row x
 * 8-column block of C lives in 16 float64x2 accumulators, A elements are
 * consumed pairwise with lane-indexed FMLA (vfmaq_laneq_f64) so no separate
 * broadcast instruction is ever issued, and each packed B row is loaded
 * once per k and reused by all four rows. Per 2 k-steps: 8 B loads +
 * 4 A loads + 32 FMLA (the 16 independent accumulator chains cover the
 * FMLA latency x 4-pipe product of the M2 P-core).
 */
int matrix_mult_vector_neon_4x8(int n, double *A, double *b, double *C)
{
    int i, jp, k, t;

    if (n % 32) {
        printf("\n\n\tMatrix size (%0d) should be a multiple of %0d\n\n\tExiting...\n", n, 32);
        exit(-1);
    }

    double *Bp = (double *)ALIGNED_MALLOC((size_t)n * n * sizeof(double), 64);
    if (Bp == NULL) {
        printf("Memory Allocation Error\n\n");
        exit(-1);
    }

    /* pack B into 8-wide column panels: panel jp, row k -> B[k][jp..jp+7] */
    double *bb = Bp;
    for (jp = 0; jp < n; jp += 8)
        for (k = 0; k < n; k++)
            for (t = 0; t < 8; t++)
                *bb++ = b[(size_t)k * n + jp + t];

    for (jp = 0; jp < n; jp += 8) {
        const double *bpanel = Bp + (size_t)jp * n;
        for (i = 0; i < n; i += 4) {
            const double *a0 = A + (size_t)i * n;
            const double *a1 = a0 + n;
            const double *a2 = a1 + n;
            const double *a3 = a2 + n;
            const double *bp = bpanel;

            float64x2_t c00 = vdupq_n_f64(0.0), c01 = c00, c02 = c00, c03 = c00;
            float64x2_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
            float64x2_t c20 = c00, c21 = c00, c22 = c00, c23 = c00;
            float64x2_t c30 = c00, c31 = c00, c32 = c00, c33 = c00;

            for (k = 0; k < n; k += 2, bp += 16) {
                float64x2_t va0 = vld1q_f64(a0 + k);
                float64x2_t va1 = vld1q_f64(a1 + k);
                float64x2_t va2 = vld1q_f64(a2 + k);
                float64x2_t va3 = vld1q_f64(a3 + k);

                float64x2_t b0 = vld1q_f64(bp);
                float64x2_t b1 = vld1q_f64(bp + 2);
                float64x2_t b2 = vld1q_f64(bp + 4);
                float64x2_t b3 = vld1q_f64(bp + 6);

                c00 = vfmaq_laneq_f64(c00, b0, va0, 0);
                c01 = vfmaq_laneq_f64(c01, b1, va0, 0);
                c02 = vfmaq_laneq_f64(c02, b2, va0, 0);
                c03 = vfmaq_laneq_f64(c03, b3, va0, 0);
                c10 = vfmaq_laneq_f64(c10, b0, va1, 0);
                c11 = vfmaq_laneq_f64(c11, b1, va1, 0);
                c12 = vfmaq_laneq_f64(c12, b2, va1, 0);
                c13 = vfmaq_laneq_f64(c13, b3, va1, 0);
                c20 = vfmaq_laneq_f64(c20, b0, va2, 0);
                c21 = vfmaq_laneq_f64(c21, b1, va2, 0);
                c22 = vfmaq_laneq_f64(c22, b2, va2, 0);
                c23 = vfmaq_laneq_f64(c23, b3, va2, 0);
                c30 = vfmaq_laneq_f64(c30, b0, va3, 0);
                c31 = vfmaq_laneq_f64(c31, b1, va3, 0);
                c32 = vfmaq_laneq_f64(c32, b2, va3, 0);
                c33 = vfmaq_laneq_f64(c33, b3, va3, 0);

                b0 = vld1q_f64(bp + 8);
                b1 = vld1q_f64(bp + 10);
                b2 = vld1q_f64(bp + 12);
                b3 = vld1q_f64(bp + 14);

                c00 = vfmaq_laneq_f64(c00, b0, va0, 1);
                c01 = vfmaq_laneq_f64(c01, b1, va0, 1);
                c02 = vfmaq_laneq_f64(c02, b2, va0, 1);
                c03 = vfmaq_laneq_f64(c03, b3, va0, 1);
                c10 = vfmaq_laneq_f64(c10, b0, va1, 1);
                c11 = vfmaq_laneq_f64(c11, b1, va1, 1);
                c12 = vfmaq_laneq_f64(c12, b2, va1, 1);
                c13 = vfmaq_laneq_f64(c13, b3, va1, 1);
                c20 = vfmaq_laneq_f64(c20, b0, va2, 1);
                c21 = vfmaq_laneq_f64(c21, b1, va2, 1);
                c22 = vfmaq_laneq_f64(c22, b2, va2, 1);
                c23 = vfmaq_laneq_f64(c23, b3, va2, 1);
                c30 = vfmaq_laneq_f64(c30, b0, va3, 1);
                c31 = vfmaq_laneq_f64(c31, b1, va3, 1);
                c32 = vfmaq_laneq_f64(c32, b2, va3, 1);
                c33 = vfmaq_laneq_f64(c33, b3, va3, 1);
            }

            double *cp = C + (size_t)i * n + jp;
            vst1q_f64(cp,     c00); vst1q_f64(cp + 2, c01);
            vst1q_f64(cp + 4, c02); vst1q_f64(cp + 6, c03);
            cp += n;
            vst1q_f64(cp,     c10); vst1q_f64(cp + 2, c11);
            vst1q_f64(cp + 4, c12); vst1q_f64(cp + 6, c13);
            cp += n;
            vst1q_f64(cp,     c20); vst1q_f64(cp + 2, c21);
            vst1q_f64(cp + 4, c22); vst1q_f64(cp + 6, c23);
            cp += n;
            vst1q_f64(cp,     c30); vst1q_f64(cp + 2, c31);
            vst1q_f64(cp + 4, c32); vst1q_f64(cp + 6, c33);
        }
    }
    ALIGNED_FREE(Bp);
    return 0;
}

#endif /* __aarch64__ */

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
        printf("\n\nDo you want to run PH4-extra 4x32 optimization experiments (y/n)? ");
        if (getchar() == 'y') {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
            if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))) {
                printf("\n  CPU does not report AVX2+FMA - section skipped.\n");
                printf("  (Under Rosetta 2 run:  ROSETTA_ADVERTISE_AVX=1 arch -x86_64 ./matrix_mult_v2_x86)\n");
            } else {
                static const char *xtra_names[6] = {
                    "4x32_ported (base)", "4x32_no_prefetch", "4x32_kblock256",
                    "opt_4x8", "opt_2x16", "opt_4x12"
                };
                static int (*const xtra_fns[6])(int, double *, double *, double *) = {
                    matrix_mult_vector_4x32_ported,
                    matrix_mult_vector_4x32_ported_nopf,
                    matrix_mult_vector_4x32_kb256,
                    matrix_mult_vector_opt_4x8,
                    matrix_mult_vector_opt_2x16,
                    matrix_mult_vector_opt_4x12
                };
                int xsizes[3] = {1024, 2048, 4096};
                int s, f, r;

                printf("\n  x86 build: professor's 4x32 kernel (faithful port) vs x86-side variants.");
                printf("\n  Warming up (binary translation + allocation)...\n");
                {
                    int nw = 256;
                    size_t nnw = (size_t)nw * nw;
                    double *wa = (double *)ALIGNED_MALLOC(nnw * sizeof(double), 64);
                    double *wb = (double *)ALIGNED_MALLOC(nnw * sizeof(double), 64);
                    double *wc = (double *)ALIGNED_MALLOC(nnw * sizeof(double), 64);
                    if (!wa || !wb || !wc) { printf("Memory Allocation Error\n\n"); return -1; }
                    fill(wa, nw);
                    fill(wb, nw);
                    for (f = 0; f < 6; f++)
                        xtra_fns[f](nw, wa, wb, wc);
                    ALIGNED_FREE(wa); ALIGNED_FREE(wb); ALIGNED_FREE(wc);
                }

                for (s = 0; s < 3; s++) {
                    int n3 = xsizes[s];
                    int nn3 = n3 * n3;
                    double t_ref, t_base = 0.0, t_best = 1e30, tmin;
                    int f_best = -1;

                    double *a3   = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    double *b3   = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    double *cref = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    double *ctmp = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    if (!a3 || !b3 || !cref || !ctmp) { printf("Memory Allocation Error\n\n"); return -1; }

                    unsigned int seed3 = (unsigned int)time(NULL) + (unsigned int)s;
                    srand(seed3);
                    fill(a3, n3);
                    fill(b3, n3);

                    printf("\n\n  === PH4-extra x86 Results (n=%d, seed=%u, min of 3 runs) ===\n", n3, seed3);
                    printf("  %-20s | %10s | %14s | %11s | %s\n",
                           "Method", "Time (s)", "vs 4x32_ported", "vs unroll_8", "Result");
                    printf("  ---------------------|------------|----------------|-------------|-------\n");

                    t0 = clock(); matrix_mult_unroll_8(n3, a3, b3, cref); t1 = clock();
                    t_ref = (double)(t1 - t0) / CLOCKS_PER_SEC;
                    printf("  %-20s | %10.3f | %14s | %10s  | %s\n",
                           "unroll_8", t_ref, "-", "1.00x", "REF");

                    for (f = 0; f < 6; f++) {
                        tmin = 1e30;
                        for (r = 0; r < 3; r++) {
                            double tr;
                            t0 = clock(); xtra_fns[f](n3, a3, b3, ctmp); t1 = clock();
                            tr = (double)(t1 - t0) / CLOCKS_PER_SEC;
                            if (tr < tmin) tmin = tr;
                        }
                        if (f == 0) t_base = tmin;
                        if (f > 0 && tmin < t_best) { t_best = tmin; f_best = f; }
                        printf("  %-20s | %10.3f | %13.2fx | %10.2fx | %s\n",
                               xtra_names[f], tmin,
                               (tmin > 0.0) ? t_base / tmin : 0.0,
                               (tmin > 0.0) ? t_ref / tmin : 0.0,
                               compare_matrices(cref, ctmp, nn3) ? "PASS" : "FAIL");
                    }

                    printf("\n  best x86-side variant vs professor 4x32: %s = %.2fx\n",
                           xtra_names[f_best], t_base / t_best);

                    ALIGNED_FREE(a3); ALIGNED_FREE(b3); ALIGNED_FREE(cref); ALIGNED_FREE(ctmp);
                }
                printf("\n  NOTE: the PH4-extra optimized kernel is the native arm64 build's\n");
                printf("        matrix_mult_vector_neon_4x8 - run ./run_extra.sh for the\n");
                printf("        combined comparison against 4x32_ported above.\n");
            }
#elif defined(__aarch64__)
            {
                int xsizes[3] = {1024, 2048, 4096};
                int s, r;

                printf("\n  Native arm64 build: NEON reimplementation of the 4x32 kernel.\n");
                printf("  Compare against 4x32_ported from the x86 (Rosetta) build - ./run_extra.sh does this.\n");

                for (s = 0; s < 3; s++) {
                    int n3 = xsizes[s];
                    int nn3 = n3 * n3;
                    double t_ref, tmin;

                    double *a3   = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    double *b3   = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    double *cref = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    double *ctmp = (double *)ALIGNED_MALLOC((size_t)nn3 * sizeof(double), 64);
                    if (!a3 || !b3 || !cref || !ctmp) { printf("Memory Allocation Error\n\n"); return -1; }

                    unsigned int seed3 = (unsigned int)time(NULL) + (unsigned int)s;
                    srand(seed3);
                    fill(a3, n3);
                    fill(b3, n3);

                    printf("\n\n  === PH4-extra native Results (n=%d, seed=%u, min of 3 runs) ===\n", n3, seed3);
                    printf("  %-20s | %10s | %9s | %11s | %s\n",
                           "Method", "Time (s)", "GFLOP/s", "vs unroll_8", "Result");
                    printf("  ---------------------|------------|-----------|-------------|-------\n");

                    t0 = clock(); matrix_mult_unroll_8(n3, a3, b3, cref); t1 = clock();
                    t_ref = (double)(t1 - t0) / CLOCKS_PER_SEC;
                    printf("  %-20s | %10.3f | %9.1f | %10s  | %s\n",
                           "unroll_8", t_ref,
                           2.0 * n3 * (double)n3 * n3 / t_ref / 1e9, "1.00x", "REF");

                    tmin = 1e30;
                    for (r = 0; r < 3; r++) {
                        double tr;
                        t0 = clock(); matrix_mult_vector_neon_4x8(n3, a3, b3, ctmp); t1 = clock();
                        tr = (double)(t1 - t0) / CLOCKS_PER_SEC;
                        if (tr < tmin) tmin = tr;
                    }
                    printf("  %-20s | %10.3f | %9.1f | %10.2fx | %s\n",
                           "neon_4x8", tmin,
                           2.0 * n3 * (double)n3 * n3 / tmin / 1e9,
                           (tmin > 0.0) ? t_ref / tmin : 0.0,
                           compare_matrices(cref, ctmp, nn3) ? "PASS" : "FAIL");

                    ALIGNED_FREE(a3); ALIGNED_FREE(b3); ALIGNED_FREE(cref); ALIGNED_FREE(ctmp);
                }
            }
#else
            printf("\n  This section requires an x86_64 build with -mavx2 -mfma, or a native arm64 build.\n");
#endif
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
