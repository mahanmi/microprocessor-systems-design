#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

// در صورت نیاز برای _aligned_malloc در ویندوز
#include <malloc.h>

#define CLEAR_STDIN() do { int ch; while ((ch = getchar()) != '\n' && ch != EOF); } while(0)

void fill(double* x, int n) {
    int i;
    for (i = 0, n = n * n; i < n; i++, x++)
        *x = ((double)(1 + rand() % 12345)) / ((double)(1 + rand() % 6789));
}

void matrix_mult_simple (int n, double* a, double* b, double* c) {
    int i, j, k;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            c[i * n + j] = 0;
            for (k = 0; k < n; k++)
                c[i * n + j] += a[i * n + k] * b[k * n + j];
        }
}

void matrix_mult_index (int n, double* a, double* b, double* c) {
    int i, j, k;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            c[i * n + j] = 0;
            for (k = 0; k < n; k++)
                c[i * n + j] += a[i * n + k] * b[k * n + j];
        }
}

void matrix_mult_transpos_4_loop_unrolling (int n, double* a, double* b, double* d , double* c) {
    register double cij1 , cij2 , cij3 , cij4;
    register double *at1 ,*at2 ,*at3 , *at4,
           *bt1 ,*bt2 ,*bt3 , *bt4;
    register double *dt;
    register int k;
    register int i, j;
    const int x = n / 4;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            d[j * n + i] = b[i * n + j];
        }

    for (i = 0; i < n; i++, a += n) {
        dt = d;
        for (j = 0; j < n; j++, dt += n , c++) {
            cij1 = 0; cij2 = 0; cij3 = 0; cij4 = 0;
            for (k = 0, at1 = a , at2 = a + x , at3 = at2 + x , at4 = at3 + x,
                        bt1 = dt , bt2 = dt + x , bt3 = bt2 + x , bt4 = bt3 + x;
                    k < x; k++, at1++, bt1++ , at2++, bt2++ , at3++, bt3++ , at4++, bt4++) {
                cij1 += *at1 * *bt1;
                cij2 += *at2 * *bt2;
                cij3 += *at3 * *bt3;
                cij4 += *at4 * *bt4;
            }
            *c = cij1 + cij2 + cij3 + cij4 ;
        }
    }
}

void matrix_mult_transpos_4_loop_unrolling_cash_friendly (int n, double* a, double* b, double* d , double* c) {
     register double cij1 , cij2 , cij3 , cij4;
     register double *at1 ,*at2 ,*at3 , *at4,
           *bt1 ,*bt2 ,*bt3 , *bt4;
    register double *dt , *ax ,*ct;
    register int k;
    register int i, j , jj , l;
    const int x = n / 4;
    const int bs = 64;

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            d[j * n + i] = b[i * n + j];
        }
    }

    for (jj = 0 ; jj < n ; jj += bs) {
        ax = a;
        for (i = 0 , l = 0; i < n; i++, ax += n , l += n) {
            dt = d + jj * n;
            ct = c + l + jj;
            for (j = jj;  j < jj + bs && j < n; j++, dt += n , ct++) {
                cij1 = 0; cij2 = 0; cij3 = 0; cij4 = 0;
                for (k = 0, at1 = ax , at2 = ax + x , at3 = at2 + x , at4 = at3 + x,
                            bt1 = dt , bt2 = dt + x , bt3 = bt2 + x , bt4 = bt3 + x;
                        k < x;
                        k++, at1++, bt1++ , at2++, bt2++ , at3++, bt3++ , at4++, bt4++) {
                    cij1 += *at1 * *bt1;
                    cij2 += *at2 * *bt2;
                    cij3 += *at3 * *bt3;
                    cij4 += *at4 * *bt4;
                }
                *ct = cij1 + cij2 + cij3 + cij4;
            }
        }
    }
}

void matrix_mult_transpos_4_loop_unrolling_cash_friendly_vector (int n, double* a, double* b, double* d , double* c) {

    typedef double v4df __attribute__ ((vector_size(32)));

    register v4df cij1, cij2, cij3, cij4;

    register v4df *at1, *at2, *at3, *at4,

         *bt1, *bt2, *bt3, *bt4;

    double *dt, *ax, *ct;

    int k;

    int i, j, jj, l, jj_n;

    const int x = n / 4;
    const int s = x / 4;
    const int y = 64 * n;



    for (i = 0; i < n; i++) {

        for (j = 0; j < n; j++) {

            d[j * n + i] = b[i * n + j];

        }

    }



    for (jj = 0, jj_n = 0; jj < n; jj += 64, jj_n += y) {

        ax = a;

        for (i = 0, l = 0; i < n; i++, ax += n, l += n) {

            dt = d + jj_n;

            ct = c + l + jj;

            for (j = jj; j < jj + 64 && j < n; j++, dt += n, ct++) {



                cij1 = (v4df) {0.0, 0.0, 0.0, 0.0};

                cij2 = (v4df) {0.0, 0.0, 0.0, 0.0};

                cij3 = (v4df) {0.0, 0.0, 0.0, 0.0};

                cij4 = (v4df) {0.0, 0.0, 0.0, 0.0};



                for (k = 0, at1 = (v4df *) ax, at2 = (v4df *) (at1 + s), at3 = (v4df *) (at2 + s), at4 = (v4df *) (at3 + s),

                             bt1 = (v4df *) dt, bt2 = (v4df *) (bt1 + s), bt3 = (v4df *) (bt2 + s), bt4 = (v4df *) (bt3 + s);

                     k < s;

                     k++, at1++, bt1++, at2++, bt2++, at3++, bt3++, at4++, bt4++) {



                    cij1 += *at1 * *bt1;

                    cij2 += *at2 * *bt2;

                    cij3 += *at3 * *bt3;

                    cij4 += *at4 * *bt4;

                }
                v4df c_vector = cij1 + cij2 + cij3 + cij4;
                *ct = c_vector[0] + c_vector[1] + c_vector[2] + c_vector[3];

            }

        }

    }

}


void matrix_mult_transpos_2_loop_unrolling_cash_friendly_vector (int n, double* a, double* b, double* d , double* c) {

    typedef double v4df __attribute__ ((vector_size(32)));

    register v4df cij1, cij2;

    register v4df *at1, *at2,
                  *bt1, *bt2;

    double *dt, *ax, *ct;

    int k;

    int i, j, jj, l, jj_n;

    // در حالت ۲ تایی، سطر به جای ۴ قسمت، به ۲ قسمت مساوی تقسیم می‌شود
    const int x = n / 2;
    const int s = x / 4;
    const int y = 64 * n;

    for (i = 0; i < n; i++) {

        for (j = 0; j < n; j++) {

            d[j * n + i] = b[i * n + j];

        }

    }

    for (jj = 0, jj_n = 0; jj < n; jj += 64, jj_n += y) {

        ax = a;

        for (i = 0, l = 0; i < n; i++, ax += n, l += n) {

            dt = d + jj_n;

            ct = c + l + jj;

            for (j = jj; j < jj + 64 && j < n; j++, dt += n, ct++) {

                cij1 = (v4df) {0.0, 0.0, 0.0, 0.0};

                cij2 = (v4df) {0.0, 0.0, 0.0, 0.0};

                // پوینترها با فاصله s از هم حرکت می‌کنند
                for (k = 0, at1 = (v4df *) ax, at2 = (v4df *) (at1 + s),
                            bt1 = (v4df *) dt, bt2 = (v4df *) (bt1 + s);

                     k < s;

                     k++, at1++, bt1++, at2++, bt2++) {


                    cij1 += *at1 * *bt1;

                    cij2 += *at2 * *bt2;

                }

                v4df c_vector = cij1 + cij2;
                *ct = c_vector[0] + c_vector[1] + c_vector[2] + c_vector[3];

            }

        }

    }

}

int main()
{
    clock_t t0, t1;
    int n, ref;

    do{
        printf("Input size of matrix, n = ");
        scanf("%d", &n);

        ref = 0;

        double *A  = (double*)_aligned_malloc(n * n * sizeof(double), 64);
        double *B  = (double*)_aligned_malloc(n * n * sizeof(double), 64);
        double *C1 = (double*)_aligned_malloc(n * n * sizeof(double), 64);
        double *C2 = (double*)_aligned_malloc(n * n * sizeof(double), 64);
        double *D  = (double*)_aligned_malloc(n * n * sizeof(double), 64);

        double *C_ref  = (double*)_aligned_malloc(n * n * sizeof(double), 64);

        if(A == NULL || B == NULL || C1 == NULL || C2 == NULL || D == NULL || C_ref == NULL){
            printf("Memory Allocation Error\n\n");
            return(-1);
        }

        unsigned int seed = time(NULL);
        printf("\nseed = %u\n", seed);

        srand(seed);
        fill(A, n);
        fill(B, n);

        //  t0 = clock();
        //  matrix_mult_simple(n, A, B, C_ref);
        //  t1 = clock();
        //  printf("\n\t\t\tExecution time of matrix_mult_simple = %0.2f s",
        //         (float)(t1 - t0) / CLOCKS_PER_SEC);

        // CLEAR_STDIN();
        // printf("\n\nDo you want to run matrix_mult_index (y/n)? ");
        // if(getchar() == 'y'){
        //     ref = 1;
        //     t0 = clock();
        //     matrix_mult_index(n, A, B, C1);
        //     t1 = clock();
        //     printf("\n\t\t\tExecution time of matrix_mult_index = %0.2f s",
        //            (float)(t1-t0)/CLOCKS_PER_SEC);
        //}

        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_transpos_4_loop_unrolling (y/n)? ");
        if(getchar() == 'y'){
            ref++;
            t0 = clock();
            matrix_mult_transpos_4_loop_unrolling(n, A, B, D, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_transpos_4_loop_unrolling = %0.2f s\n",
                   (float)(t1-t0)/CLOCKS_PER_SEC);
        }

        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_transpos_4_loop_unrolling_cash_friendly (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_transpos_4_loop_unrolling_cash_friendly(n, A, B, D, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_transpos_4_loop_unrolling_cash_friendly = %0.2f s",
                   (float)(t1-t0)/CLOCKS_PER_SEC);
        }


        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_transpos_2_loop_unrolling_cash_friendly_vector (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_transpos_2_loop_unrolling_cash_friendly_vector(n, A, B, D, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_transpos_2_loop_unrolling_cash_friendly_vector = %0.2f s",
                   (float)(t1-t0)/CLOCKS_PER_SEC);
            // int ok = 1;
            // for(int i = 0; i < n*n; i++)
            //     if(fabs(C1[i] - C_ref[i]) > 1e-7) { ok = 0; break; }

            // printf("\nResult: %s", ok ? "CORRECT" : "WRONG");
        }


        CLEAR_STDIN();
        printf("\n\nDo you want to run matrix_mult_transpos_4_loop_unrolling_cash_friendly_vector (y/n)? ");
        if(getchar() == 'y'){
            if(++ref > 2) ref = 2;
            t0 = clock();
            matrix_mult_transpos_4_loop_unrolling_cash_friendly_vector(n, A, B, D, ref == 1 ? C1 : C2);
            t1 = clock();
            printf("\n\t\t\tExecution time of matrix_mult_transpos_4_loop_unrolling_cash_friendly_vector = %0.2f s",
                   (float)(t1-t0)/CLOCKS_PER_SEC);
            // int ok = 1;
            // for(int i = 0; i < n*n; i++)
            //     if(fabs(C1[i] - C_ref[i]) > 1e-7) { ok = 0; break; }

            // printf("\nResult: %s", ok ? "CORRECT" : "WRONG");
        }



        printf("\n\n\nEnd Of Execution\n\n");

        _aligned_free(A);
        _aligned_free(B);
        _aligned_free(C1);
        _aligned_free(C2);
        _aligned_free(C_ref);
        _aligned_free(D);

        CLEAR_STDIN();
        printf("\n\nDo you want to continue (y/n)? ");

    } while(getchar() == 'y');

    return 0;
}
