# Microprocessor Systems Design (25-771)

| | |
|---|---|
| **University** | Sharif University of Technology |
| **Department** | Electrical Engineering |
| **Course no.** | 25-771 |
| **Semester** | Spring 2025–2026 |
| **Instructor** | MohammadReza Movahhedin |
| **Student** | Mahan Majlesi (402170516) |

## About the course

The course covers how microprocessor architecture features — caches, instruction-level parallelism, SIMD extensions and multi-core execution — affect software performance. The assignments take one workload, dense matrix multiplication, through five optimization phases, followed by two optimization problems in the final exam.

## Projects

| # | Project | Goal |
|---|---|---|
| 01 | [PH1 — Matmul baselines](01-ph1-matmul-baselines) | Benchmark naive, pointer-based and `register` matrix multiplication |
| 02 | [PH2 — Transpose & blocking](02-ph2-transpose-blocking) | Improve cache behaviour via transposing B and tiling |
| 03 | [PH3 — Loop unrolling](03-ph3-loop-unrolling) | Use instruction-level parallelism with 1–16 accumulators |
| 04 | [PH4 — Blocking & vectorization](04-ph4-blocking-vectorization) | Cache-friendly blocking plus AVX2/FMA and GNU vector extensions |
| 05 | [PH4-extra — NEON kernel](05-ph4-extra-neon-kernel) | Port a 4×32 AVX2 kernel and compare with an ARM64 NEON kernel |
| 06 | [PH5 — OpenMP](06-ph5-openmp) | Multi-threaded versions of the blocked and vectorized kernels |
| 07 | [Exam Q1 — ln(2)](07-exam-q1-ln2-asm) | Speed up a series computation with vector code and inline assembly |
| 08 | [Exam Q2 — exp()](08-exam-q2-taylor-exp) | AVX2 + OpenMP Taylor-series exp() with Horner evaluation |

Each project folder has `src/` (code), `docs/` (compiled report, notes), and where applicable `report/` (LaTeX source) and `results/` (logged output). Reports are written in Persian; each project README is in English.

## Tools and technologies

C (gcc, clang), AVX2/FMA intrinsics, GNU C vector extensions, ARM NEON, inline x86 assembly, OpenMP; LaTeX (XeLaTeX, `xepersian`) for the reports. Measurements were taken on a mix of machines (Apple M2 Pro, Intel Core Ultra 7 155H, Windows/MSYS2) — see each report for the system used.

### Building the LaTeX reports

Compile `Main.tex` (or `report_phase5.tex`) in a project's `report/` folder with XeLaTeX. The reports expect the [Vazirmatn](https://github.com/rastikerdar/vazirmatn) font family in `report/styles/fonts/`; it is not included in this repository.

## Note

This repository contains only my own work. Course materials (slides, handouts, assignment documents and the instructor-provided exam harness and kernel code) are not included.
