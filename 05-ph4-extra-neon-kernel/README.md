# PH4-extra — Porting and tuning a 4×32 AVX2 kernel

**Goal.** Extra-credit task on top of PH4: compare an x86 AVX2 `matrix_mult_vector_4x32` kernel (instructor-supplied, not included here) against kernels tuned for the author's Apple M2 Pro.

**Implementation** (`src/matrix_mult_v2.c`) — the PH4 program extended with: a port of the 4×32 kernel to clang/macOS (`..._4x32_ported`, `..._ported_nopf`, `..._kb` variants), further x86 variants (`opt_2x16`, `opt_4x8`, `opt_4x12`), a native ARM64 NEON kernel (`neon_4x8`), and a `compare_matrices` correctness check.

**How it was run.** `src/run_extra.sh` builds an x86_64 binary (run under Rosetta 2) and a native arm64 binary, runs the PH4-extra section of each for n = 1024/2048/4096, and compares them (target stated in the script: ≥ 1.20×). Raw outputs: `results/`. The script is described from reading it; it was not re-run for this repository.

**Report.** The compiled PH4 report PDF is byte-identical to the PH4-extra one, so it lives only in `../04-ph4-blocking-vectorization/docs/`.
