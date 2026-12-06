# PH2 — Transpose and cache blocking

**Goal.** Reduce the cache misses of the PH1 kernels by changing the memory access pattern.

**Task.** Add two new variants and compare them with the PH1 ones across sizes up to 4096, including the effect of block size.

**Implementation** (`src/matrix_mult_v2.c`) — PH1 variants plus:
- `matrix_mult_transpose` — transpose B first so the inner loop reads both operands sequentially
- `matrix_mult_block` — cache blocking (tiling) with a configurable block size

**Report topics.** Five-way comparison per `n`, block-size sweep, behaviour change at n = 4096 (working-set size vs cache).

**Build/run.** As in PH1 (`_aligned_malloc` needs replacing on Linux/macOS).

The report is written in Persian (XeLaTeX + `xepersian`). `docs/report.pdf` is the compiled version; `report/` holds the LaTeX sources (the Vazirmatn fonts expected in `report/styles/fonts/` are not included — see the root README).
