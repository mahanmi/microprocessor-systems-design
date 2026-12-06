
#include <stdio.h>
#include <omp.h>
#include <immintrin.h>

static __m256 iv[50]; // iv[i] = 1/(i+1), so the Horner loop below walks k = 50..1

void my_q2(long int n, float * A, float K){

    printf("\n### Mahan Majlesi & 402170516 ###\n");

    for(int i=0; i<50; i++) iv[i] = _mm256_set1_ps(1.0f / (i+1));

    __m256 one = _mm256_set1_ps(1.0f);

    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        long int c = (n / 4) & ~7L;      // multiple of 8, keeps stores 32B aligned
        long int s = tid * c;
        long int e = (tid == 3) ? n : s + c;

        __m256 kv = _mm256_set1_ps(K);
        __m256 nv = _mm256_set1_ps((float)n);

        long int idx;
        for(idx = s; idx + 32 <= e; idx += 32){
            __m256 x0 = _mm256_div_ps(_mm256_mul_ps(_mm256_set_ps(idx+7,idx+6,idx+5,idx+4,idx+3,idx+2,idx+1,idx+0), kv), nv);
            __m256 x1 = _mm256_div_ps(_mm256_mul_ps(_mm256_set_ps(idx+15,idx+14,idx+13,idx+12,idx+11,idx+10,idx+9,idx+8), kv), nv);
            __m256 x2 = _mm256_div_ps(_mm256_mul_ps(_mm256_set_ps(idx+23,idx+22,idx+21,idx+20,idx+19,idx+18,idx+17,idx+16), kv), nv);
            __m256 x3 = _mm256_div_ps(_mm256_mul_ps(_mm256_set_ps(idx+31,idx+30,idx+29,idx+28,idx+27,idx+26,idx+25,idx+24), kv), nv);

            __m256 p0 = one, p1 = one, p2 = one, p3 = one;

            // Horner form: p = 1 + (x/k)*p, k going 50 down to 1. Same 51-term
            // polynomial as the forward loop, but p never shrinks toward 0 like
            // y does there, so it never hits the denormal-float slow path.
            for(int i=49; i>=0; i--){
                __m256 t0 = _mm256_mul_ps(x0, iv[i]);
                __m256 t1 = _mm256_mul_ps(x1, iv[i]);
                __m256 t2 = _mm256_mul_ps(x2, iv[i]);
                __m256 t3 = _mm256_mul_ps(x3, iv[i]);
                p0 = _mm256_fmadd_ps(t0, p0, one);
                p1 = _mm256_fmadd_ps(t1, p1, one);
                p2 = _mm256_fmadd_ps(t2, p2, one);
                p3 = _mm256_fmadd_ps(t3, p3, one);
            }

            _mm256_store_ps(A+idx,    p0);
            _mm256_store_ps(A+idx+8,  p1);
            _mm256_store_ps(A+idx+16, p2);
            _mm256_store_ps(A+idx+24, p3);
        }

        for(; idx + 8 <= e; idx += 8){
            __m256 x = _mm256_div_ps(_mm256_mul_ps(_mm256_set_ps(idx+7,idx+6,idx+5,idx+4,idx+3,idx+2,idx+1,idx+0), kv), nv);
            __m256 p = one;
            for(int i=49; i>=0; i--){
                __m256 t = _mm256_mul_ps(x, iv[i]);
                p = _mm256_fmadd_ps(t, p, one);
            }
            _mm256_store_ps(A+idx, p);
        }

        for(; idx < e; idx++){
            float x = (float)idx * K / n;
            float p = 1.0f;
            for(int i=49; i>=0; i--)
                p = 1.0f + (x/(i+1)) * p;
            A[idx] = p;
        }
    }
}
