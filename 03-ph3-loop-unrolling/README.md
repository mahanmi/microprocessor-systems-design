# PH3 — Loop unrolling

**Goal.** Exploit instruction-level parallelism / out-of-order execution on top of the transpose kernel.

**Task.** Unroll the inner loop by several factors and analyse the speed-up.

**Implementation** (`src/matrix_mult_v2.c`) — adds `matrix_mult_unroll_1/2/4/8/16`: the transposed kernel with 1…16 independent accumulators.

**Report topics.** Speed-up vs unroll factor, an estimate of FP pipeline depth / number of FP units from the trend, the drop at factor 16 (register pressure), comparison with PH2.

**Build/run.** As in PH1.

The report is written in Persian (XeLaTeX + `xepersian`). `docs/report.pdf` is the compiled version; `report/` holds the LaTeX sources (the Vazirmatn fonts expected in `report/styles/fonts/` are not included — see the root README).
