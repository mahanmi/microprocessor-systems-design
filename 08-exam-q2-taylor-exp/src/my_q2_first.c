
#include <omp.h>

typedef float v8sf __attribute__((vector_size(32)));

void my_q2(long int n, float * A, float K){

    printf("\n### Mahan Majlesi & 402170516 ###\n");

    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        long int nt = omp_get_num_threads();
        long int c = (n / nt) & ~7L;          // multiple of 8, keeps stores 32B aligned
        long int s = id * c;
        long int e = (id == nt - 1) ? n : s + c;

        long int idx;
        for(idx = s; idx + 8 <= e; idx += 8){
            v8sf iv = { (float)idx, (float)(idx+1), (float)(idx+2), (float)(idx+3),
                        (float)(idx+4), (float)(idx+5), (float)(idx+6), (float)(idx+7) };
            v8sf x = (iv * K) / (float)n;
            v8sf y = x;
            v8sf ex = { 1,1,1,1,1,1,1,1 };

            for(int i=0; i<50; i++){
                ex += y;
                y  *= (x / (float)(i+2));
            }
            *(v8sf*)(A + idx) = ex;
        }

        for(; idx < e; idx++){
            float x = (float)idx * K / n;
            float y = x, ex = 1.0;
            for(int i=0; i<50; i++){
                ex += y;
                y  *= (x / (i+2));
            }
            A[idx] = ex;
        }
    }
}
