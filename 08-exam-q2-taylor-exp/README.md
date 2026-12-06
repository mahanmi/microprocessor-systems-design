# Final exam, Q2 — Vectorized Taylor-series exp()

**Goal.** Fill an array with e^x computed by a 51-term Taylor polynomial, as fast as possible on 4 cores with AVX2, matching a scalar reference within 1e-5.

**Approach** (`src/my_q2.c`): AVX2 intrinsics (8 floats/vector), 4-way unrolling, OpenMP with 4 threads on aligned slices, and Horner evaluation with FMA instead of the forward recurrence — the forward recurrence drives intermediate terms into subnormal floats, which are slow on x86. `src/my_q2_first.c` is the earlier version.

**Results.** `docs/report_data.md` records three runs (gcc 13.2 / MSYS2) with 0 mismatches and speed-ups in the 300–360× range over the reference.

**Not included.** The instructor's harness (`final_q2.c`).

The report is written in Persian (XeLaTeX + `xepersian`). `docs/report.pdf` is the compiled version; `report/` holds the LaTeX sources (the Vazirmatn fonts expected in `report/styles/fonts/` are not included — see the root README).
