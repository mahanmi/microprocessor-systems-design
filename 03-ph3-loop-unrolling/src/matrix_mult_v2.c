#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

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
