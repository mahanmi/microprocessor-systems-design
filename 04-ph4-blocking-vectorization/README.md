# PH4 — Cache-friendly blocking and SIMD vectorization

**Goal.** Start from the best PH3 kernel (`unroll_8`) and add blocking and vectorization.

**Task.** (a) choose a baseline, (b) make it cache-friendly, (c) vectorize it, and compare with the reference table from the course slides.

**Implementation** (`src/matrix_mult_v2.c`) — adds:
- `matrix_mult_cache_friendly` — blocks over rows of the transposed B (block size 64) so the active data set shrinks from n×n to BS×n
- `matrix_mult_vector` — AVX2 + FMA intrinsics on the blocked kernel
- `matrix_mult_transpose_vector` — GNU C vector extensions, no blocking/FMA

`src/phaz4.c` is an earlier working version of the same program (it also contains a plain `matrix_mult_simple`).

**Tools/system.** gcc 13.3.0, `-O3 -mavx2 -mfma`, Intel Core Ultra 7 155H on Linux (per the report). Build: `gcc -O3 -mavx2 -mfma -Wall -o matrix_mult_v2 matrix_mult_v2.c -lm`.

**Report topics.** Blocking gives most of the improvement; AVX2+FMA adds a smaller gain on top of blocking; `transpose_vector` is roughly equal to `unroll_8`.

The report is written in Persian (XeLaTeX + `xepersian`). `docs/report.pdf` is the compiled version; `report/` holds the LaTeX sources (the Vazirmatn fonts expected in `report/styles/fonts/` are not included — see the root README).
