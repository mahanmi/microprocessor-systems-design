# PH1 — Matrix multiplication baselines

**Goal.** Establish a baseline for dense `double` matrix multiplication and measure how much pointer arithmetic and the `register` keyword matter.

**Task.** Benchmark three C implementations for several matrix sizes (128–2048) and explain the differences.

**Implementation** (`src/matrix_mult_v2.c`) — interactive benchmark program (asks for `n`, then which variants to run; times with `clock()`; 64-byte aligned buffers):
- `matrix_mult_index` — naive triple loop with index arithmetic
- `matrix_mult_ptr_reg` — pointer arithmetic, hot variables declared `register`
- `matrix_mult_ptr_no_reg` — same without `register`

**Report topics.** Timing table per `n`, why `ptr_reg` is fastest (accumulator kept in a register), why time grows faster than O(n³) at large `n` (cache effects), role of alignment. The report cites an Apple M2 Pro for the cache hierarchy.

**Build/run.** `gcc -O2 -o matrix_mult_v2 matrix_mult_v2.c -lm` — the source uses `_aligned_malloc` (MSVC/MinGW), so on Linux/macOS replace it with `aligned_alloc`/`posix_memalign` (and `free`).

The report is written in Persian (XeLaTeX + `xepersian`). `docs/report.pdf` is the compiled version; `report/` holds the LaTeX sources (the Vazirmatn fonts expected in `report/styles/fonts/` are not included — see the root README).
