# PH5 — Multi-threading with OpenMP

**Goal.** Add multi-core parallelism on top of the PH4 kernels and separate the gain from threading from the gain from blocking.

**Implementation** (`src/matrix_mult_v2.c`) — adds three OpenMP (`#pragma omp parallel` + `#pragma omp for schedule(static)`) versions:
- `matrix_mult_omp` — parallel `matrix_mult_vector` (threads + AVX2/FMA + blocking); compiled only when AVX2/FMA are available
- `matrix_mult_omp_portable` — parallel `matrix_mult_cache_friendly`; no AVX2 needed
- `matrix_mult_omp_unroll8` — parallel `unroll_8` without blocking, to isolate the threading contribution

`src/matrix_mult_v2_mac.c` is the variant used on the Apple M2 Pro (clang/macOS).

**Systems.** Per the report: a Windows session with AVX2/FMA (virtual machine) and the same code run natively on an Apple M2 Pro.

**Notes.** `report/chapters/context.tex` is only a short stub, so the LaTeX sources do not reproduce the PDF; `docs/report.pdf` is the authoritative report.

Report language: Persian.
