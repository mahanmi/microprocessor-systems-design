# Q2 Benchmark Report Data — Vectorized Taylor-Series exp() on AVX2 + OpenMP

Course: Microprocessor Systems (Sharif) — x86 SIMD extensions, GNU C vector
extensions / intrinsics, OpenMP.

## 1. Problem

`final_q2.c` (given, unmodified) computes, for `i = 0..n-1`:

```
A[i] = fx(i * K / n)
```

where `fx(x)` evaluates `e^x` via a 51-term Taylor polynomial:

```c
float fx(float x){
    float y = x, ex = 1.0;
    for(int i=0; i<50; i++){ ex += y; y *= (x / (i+2)); }
    return ex;
}
```

`ref_q2` runs this as a plain scalar loop over `n = 0x10000000` (2^28 =
268,435,456) floats. The task: implement `my_q2` with the identical signature
and output (within 1e-5 of `ref_q2`, checked element-by-element), as fast as
possible on 4 physical cores with AVX2.

## 2. Implementation summary (`my_q2.c`)

- **SIMD width:** AVX2, 8 floats/vector (`__m256`), via `<immintrin.h>`
  intrinsics (`_mm256_mul_ps`, `_mm256_div_ps`, `_mm256_fmadd_ps`,
  `_mm256_store_ps`, ...).
- **Threading:** OpenMP, hardcoded to 4 threads (`#pragma omp parallel
  num_threads(4)`, per the assignment's "assume 4 physical cores"). Each
  thread gets a contiguous slice of the array, chunk size rounded down to a
  multiple of 8 so every store stays 32-byte aligned (the harness allocates
  `A`/`B` with 64-byte alignment via `_aligned_malloc`).
- **Unrolling:** 4 independent 8-lane groups processed per outer iteration
  (32 elements/iteration) to expose instruction-level parallelism.
- **Algorithmic reformation — Horner's method instead of forward
  accumulation.** The original loop's forward recurrence (`ex+=y; y*=x/(i+2)`)
  makes `y` decay geometrically (`y ≈ xᵏ/k!`), and for most elements (`x`
  ranges continuously from 0 to `K` across the array) `y` decays into
  **subnormal (denormal) float range** for a large fraction of the 50
  iterations. Subnormal float ops trigger a microcode slow path on x86 that
  can be an order of magnitude slower than normal float ops — this affects
  the reference implementation too, since it uses the same forward
  recurrence.

  `my_q2` instead evaluates the *same* 51-term truncated series via Horner's
  rule:

  ```
  p = 1,  then for k = 50 down to 1:  p = 1 + (x/k) * p
  ```

  computed with a precomputed reciprocal table (`iv[i] = 1/(i+1)`) and a
  single fused multiply-add (`_mm256_fmadd_ps`) per step. `p` stays bounded
  near `[1, eˣ]` the entire time and never touches subnormal range, which
  eliminates the slow path entirely. This was verified empirically: forcing
  flush-to-zero/denormals-as-zero mode on the *original* forward-recurrence
  vectorized code (no other change) gave a 3x speedup by itself, confirming
  the denormal path as the dominant cost, not instruction count or division
  throughput.
- Scalar tail loop (elements left over after the last full 8-wide group)
  uses the same Horner recurrence element-by-element.

### Full source

```c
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
```

## 3. Build

```
gcc -O2 -mavx2 -mfma -fopenmp final_q2.c -o final_q2.exe -lm
```

## 4. Environment

- OS: Windows 11, MinGW/MSYS2 toolchain
- Compiler: `gcc (Rev4, Built by MSYS2 project) 13.2.0`
- Test machine reports `omp_get_max_threads() == 12` logical threads
  (hardware has more threads available than the assignment's stated 4
  physical cores; `my_q2` hardcodes `num_threads(4)` per the assignment spec
  regardless of what the hardware reports)

## 5. Benchmark results — real N = 0x10000000 (268,435,456 elements), K = 3.0

| Run | `ref_q2` time | `my_q2` time | Speed-up (Ref / Mine) | Correctness check |
|---|---|---|---|---|
| 1 | 72.09 s | 0.20 s | 360.5x | `OK, OK, Your & Ref. arrays are equivalent.` (0 mismatches) |
| 2 | 62.36 s | 0.20 s | 311.8x | `OK, OK, Your & Ref. arrays are equivalent.` (0 mismatches) |
| 3 | 65.51 s | 0.20 s | 327.6x | `OK, OK, Your & Ref. arrays are equivalent.` (0 mismatches) |

Average speed-up across the 3 runs: **≈ 333x**. Zero data mismatches on
every run, checked element-by-element across all 268,435,456 outputs at a
1e-5 absolute tolerance.

### Raw terminal output (run 1, representative)

```
                Ref. array calculation in 72.09 secs

### Mahan Majlesi & 402170516 ###

                Your array calculation in 0.20 secs

Start of Compare: ..................... OK, OK, Your & Ref. arrays are equivalent.
```

## 6. Notes / talking points for the report

- The dominant win is **not** raw vectorization or threading — it's the
  algorithmic reformation from forward term-by-term accumulation to Horner's
  method, which sidesteps an x86-specific subnormal-float performance
  penalty that the scalar reference implementation also silently pays.
- Horner's method evaluates the mathematically identical 51-term truncated
  Taylor polynomial as the original recurrence; it does not call
  `expf()`/`exp()` and does not change what is being computed, only the
  order of floating-point operations used to compute it.
- Secondary contributors, in order of importance after the Horner reform:
  AVX2 8-wide SIMD (~8x theoretical), 4-way manual unrolling for ILP, FMA
  fusion (fewer instructions per step), and OpenMP across 4 threads (~4x).
- Memory alignment: `A`/`B` are 64-byte aligned; keeping every store on an
  8-element (32-byte) boundary means every `_mm256_store_ps` is a fully
  aligned store, avoiding split-line penalties.
- Verified correctness at the full problem size (n = 2^28), not a shrunk
  test size — smaller `n` would not have caught precision issues (division
  vs. reciprocal-table tradeoffs were tested and found safe within 1e-5 at
  this scale).
