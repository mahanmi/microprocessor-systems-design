# Final exam, Q1 — Fast ln(2) series

**Goal.** Compute ln 2 = 1 − 1/2 + 1/3 − … (n = 2³⁶ terms) much faster than a scalar reference, `-O0`, single thread.

**Approach** (`src/`, three stages matching the report):
1. `my_ln2_first.c` — plain GNU C vector extensions
2. `my_ln2_second.c` — merge divisions algebraically (1/a + 1/b = (a+b)/(ab)) to cut the number of divides
3. `my_ln2.c` — pin vector registers and use inline assembly to avoid `-O0` spills

Consecutive terms are paired: 1/(2m−1) − 1/(2m) = 1/((2m−1)(2m)).

**Results.** `results/output.txt` is one logged run (speed-up 32.71× over the reference, ln 2 matching to ~9 digits). `docs/OPTIMIZATION_LOG.md` are my working notes, including dead ends.

**Not included.** The instructor's benchmark harness (`final_q1.c`) — the files here need it to run (`gcc -O0 -mavx2 -mfma`, per the log).

The report is written in Persian (XeLaTeX + `xepersian`). `docs/report.pdf` is the compiled version; `report/` holds the LaTeX sources (the Vazirmatn fonts expected in `report/styles/fonts/` are not included — see the root README).
