# `my_ln2` Optimization Log

Working notes from the process of optimizing `my_ln2(long long int n)` in `final_q1.c`'s
benchmark harness. Intended as raw material for writing up the report, not as the report
itself — numbers, dead ends, and reasoning are kept in here even where they didn't pan out,
since that's usually what a report needs to justify.

## Problem statement

`final_q1.c` calls `my_ln2(n)` with `n = 0x1000000000` (2^36) and compares its time against
a naive scalar `basic_ln2` computing the alternating harmonic series directly:

```
ln(2) = 1 - 1/2 + 1/3 - 1/4 + ...
```

`my_ln2` needed to reproduce the same result to ~9 decimal digits while beating
`basic_ln2` by a required **Speed-Up factor**, printed by the harness as
`(t_basic * 64) / t_mine` (the `* 64` corrects for `basic_ln2` only running 1/64th of the
iterations as a faster reference measurement).

Two separate targets were pursued in sequence, under different constraints:

1. **≥20x**, compiled with `-O0` (all compiler optimizations off), single-threaded.
2. **≥40x** (stretch goal), same constraints, after 20x was already achieved.

## Core algorithm (unchanged throughout)

Pairing consecutive terms of the series avoids alternating sign handling and halves the
term count:

```
1/(2m-1) - 1/(2m) = 1/((2m-1)(2m))
```

so `ln(2) = sum_{m=1}^{n/2} 1/((2m-1)(2m))`, plus a leftover `1/n` term if `n` is odd. This
reduction was kept fixed for the whole exercise — everything below is about how fast the
summation itself runs, not about changing the math.

## Phase 0: diagnosing why the starting point was slow

The original `my_ln2.c` used plain GNU C vector extensions (`typedef double v4d
__attribute__((vector_size(32)))`) with 8 independent accumulator vectors and 8 independent
`m`-vectors — 16+ live 256-bit vector locals across the loop body, none of them
register-pinned.

- **Baseline measurement**: 1.85x speedup (96.14s vs `basic_ln2`'s ~4s at full `n`).
- **Root cause**: at `-O0`, GCC performs *no* register allocation across statements — every
  local, including 32-byte vector locals, is spilled to the stack and reloaded on every
  single statement. With that many live vectors, almost every arithmetic op in the hot loop
  was preceded/followed by a 32-byte stack round-trip.
- Confirmed via generated assembly (`gcc -O0 -S`): the hot loop was full of
  `vmovupd YMMWORD PTR N[rsp], ymmK` spill/reload pairs.

**Lesson carried forward**: at `-O0`, the compiler will not save you from register
pressure. Anything living across loop iterations needs either (a) very few live values, or
(b) explicit hardware register pinning.

## Phase 1: hand-pinned inline assembly (target: ≥20x)

### Register pinning technique

```c
register v4d K0 asm("ymm0") = (v4d){1.0, 2.0, 3.0, 4.0};
```

binds a C-level vector local to a specific physical YMM register for its entire lifetime,
regardless of optimization level, since it's a hard constraint the compiler must honor. On
the Win64 ABI, `xmm0`–`xmm5` are caller-saved (volatile) and `xmm6`–`xmm15` are
callee-saved (nonvolatile) — using only the first six for persistent state avoids any
prologue/epilogue save overhead.

### Division-count reduction (the actual lever)

Naive vectorization gives 1 division per 4 series terms (one `vdivpd` per 4-lane group).
The identity

```
1/a + 1/b = (a+b)/(a*b)
```

lets you carry a numerator/denominator pair symbolically through *multiple* additions with
zero division cost, and pay for exactly one division at the very end. Applied twice (merging
4 leaf denominators into 1 division via 2 tree levels) turns 4 divisions into 1 for the same
16 lane-values processed — a 4x reduction in the division instruction count, which matters
because `vdivpd` (256-bit double-precision divide) has high latency relative to
add/sub/multiply.

### Result

A 4-persistent-register design (`K0`, `SUM`, plus merge constants), unrolled 4x via `.rept`
inside the inline-asm block, hit a stable **30–31x** speedup across repeated runs —
comfortably past the 20x requirement. Verified correct against a `long double` reference
across ~20 edge-case `n` values (small n, odd/even, values straddling the unroll-width loop
boundary).

## Phase 2: (aborted detour) OpenMP multi-threading

A follow-up request asked for a plain-C (no asm), OpenMP-parallelized version targeting
≥20x under `-O2`, splitting `m` across `omp_get_max_threads()` threads with per-thread
partial sums. This was interrupted mid-implementation — the user clarified the actual
constraint was **single-thread only, no OpenMP, ever**. Nothing from this detour carried
forward except the clarified constraint.

## Phase 3: plain GNU C vector extensions, single-threaded (target: ≥20x, no asm)

A separate constraint set was then explored: same ≥20x target, but *forbidding* inline
asm/register pinning, restricted to plain `+ - * /` operators on `v4d`, built with
`-O2 -mavx2` (optimizations allowed, unlike Phase 1/4's `-O0`).

### Key finding: `-O2` raises the bar on both sides

`-O2` doesn't just speed up `my_ln2` — it auto-optimizes `basic_ln2`'s simple scalar loop
too. Baseline `basic_ln2` time dropped from ~4s (`-O0`) to ~1.1s (`-O2`), meaning the
Speed-Up ratio needed to clear was effectively the same relative bar, just measured against
a faster denominator. This was true across `-O0`/`-O1`/`-Og`/`-O2`/`-O3` — all of them
sped up `basic_ln2` roughly proportionally to how they sped up `my_ln2`, so switching
optimization level didn't change the achievable ratio much (~9–10x regardless of level,
once other issues were fixed).

### What was tried

| Approach | Result |
|---|---|
| Naive vectorization, reconstructing `m`-vectors via `(double)(m+k)` int→double casts every iteration | ~4.0x — casts were expensive per-iteration overhead |
| Same, but with persistent vector counters incremented via `v4d +=` instead of reconstructing | No change (~4.0x) — the real bottleneck was elsewhere |
| 4/8 independent accumulator chains, no division-merging | Flat ~3.3–4.0x regardless of chain count |
| 2-fold merge (1 division per 2 leaves) | ~8.0x |
| **4-fold merge, 4 parallel units** | **~9.57x (best plain-C result)** |
| 8-fold merge, 1–3 units | ~9.1–9.4x (no better than 4-fold) |
| 16-fold merge | **Broken** — denominator product overflows `double`'s exponent range for large `m`, produces `NaN` |
| `-O3 -mfma -funroll-loops` on best config | 9.90x (negligible change) |
| `-O0` on best config (to keep `basic_ln2` slow, per a later user suggestion) | 10.23x (still ~10x — both sides scale down together) |

### Root cause of the plain-C ceiling

Checked the generated assembly directly: even at `-O2`, once enough live vector temporaries
were in play (persistent `m`-counters + accumulators + division-merge-tree intermediates),
the register allocator ran out of the 16 available YMM registers and began spilling
**accumulators** to the stack every iteration (`vaddpd ymm, ymm, YMMWORD PTR [rsp]` /
`vmovupd YMMWORD PTR [rsp], ymm`). Reducing live-register count (deriving lane offsets from
2 base registers instead of carrying 8 independent counters) barely moved the needle,
suggesting the compiler's default heuristics — not pure division throughput — were the
binding constraint. A direct microbenchmark of raw `vdivpd` throughput (8 independent
chains, minimal surrounding work) showed the divider itself is *not* the bottleneck on this
CPU (~0.159 ns/instruction, i.e. well-pipelined) — confirming the plain-C ceiling was a
compiler/register-allocation artifact, not a hardware limit.

**Conclusion for this phase**: plain C vector extensions plateaued around **9.6–10.2x**,
well short of 20x, regardless of optimization flags, accumulator count, or merge depth.
Register pinning (i.e., dropping back to inline asm) was the only lever that actually broke
through this ceiling.

## Phase 4: back to inline asm, pushing 30x → 40x

With the 20x requirement already exceeded via Phase 1's asm kernel (~30–31x), a stretch
target of ≥40x was set. Three further ideas were tried, each properly correctness-verified
before benchmarking:

### Attempt 1 — deeper merge (8 leaves → 1 division), fixed offset-derivation

The original Phase-1 kernel merges 4 leaves per division. Going to 8 (3 merge-tree levels)
halves the division count again. The *first* attempt at this (used earlier, during Phase 1's
own tuning) had derived the 8 lane-offsets via a **serial chain** of 8 sequential adds — a
long, ~32-cycle dependency prefix before the leaf computation could even start — and that
version measured *worse* (21.78x) than the 4-fold baseline.

This time, the offsets were derived via a **short balanced doubling tree** (`off8 =
4+4`, `off16 = off8+off8`, `off12 = off8+4`, etc. — depth ~3 instead of depth ~8) to shorten
the critical path. Result: **27.84x** — still worse than the ~31x baseline, though better
than the naive-serial-chain version. Conclusion: the extra multiply/add instructions needed
to build and merge 8 symbolic fractions cost more than the second `vdivpd` they save, on
this hardware, regardless of how well the offset derivation is scheduled.

### Attempt 2 — two fully independent chains (base A / base B)

Hypothesis: maybe the single-chain design isn't exposing enough independent divisions for
the CPU to overlap. Implemented two completely separate register-pinned accumulator chains
(no shared registers, genuinely zero cross-dependency, unlike the `.rept`-unrolled version
which reuses the same physical registers relying on renaming).

- With each chain internally `.rept`-unrolled 2x (4 divisions/iteration total): **29.45x** —
  statistically indistinguishable from the single-chain baseline.
- With each chain used once per iteration, no internal unrolling (2 divisions/iteration):
  **32.68x** — matched, but did not exceed, the eventual single-chain best (see below).

Conclusion: the CPU already had enough independent work to overlap from a single chain;
doubling the number of independent chains didn't help further.

### Attempt 3 — the actual winning changes

Two smaller, unrelated fixes stacked together:

1. **Made a `SIXTEEN` constant genuinely persistent** instead of recomputing it
   (`EIGHT + EIGHT`) inside every rep — removes one instruction from the critical path per
   iteration, at the cost of one more persistent register (still fits in the caller-saved
   `ymm0`–`ymm6` range plus one callee-saved register).
2. **Swept the `.rept` unroll factor** (1, 2, 3, 4, 6, 8) and discovered `.rept 1` — i.e.
   *no* text-duplication of the asm block, letting the natural C `for` loop provide
   iteration — was the actual winner:

   | `.rept` factor | Speed-Up |
   |---|---|
   | 1 | **33.65x (best)** |
   | 2 | 33.36x |
   | 3 | 32.54x |
   | 4 (original Phase-1 choice) | 32.10x (was ~30-31x before the `SIXTEEN` fix) |
   | 6 | 32.69x |
   | 8 | 32.64x |

   This was the counter-intuitive finding of the whole exercise: unrolling via `.rept` had
   been assumed to help ILP by giving the CPU more independent work per asm block, but the
   real `for` loop already provides that via out-of-order execution and register renaming
   across genuine iterations — the `.rept` copies were pure overhead (larger code, and a
   contiguous single dependency chain through the persistent `K0` register spanning all
   copies within one block) without adding real parallelism.

### Final result

Three consecutive full-scale (`n = 0x1000000000`) runs, single-threaded,
`-O0 -mavx2 -mfma`, pinned to one core:

| Run | `basic_ln2` | `my_ln2` | Speed-Up |
|---|---|---|---|
| 1 | 3.95s | 7.69s | 32.88x |
| 2 | 4.00s | 7.64s | 33.50x |
| 3 | 3.95s | 7.73s | 32.71x |

**~33x**, up from 30–31x, but short of the 40x stretch goal. This was reported to the user
as a genuine plateau rather than pushed further speculatively — deeper merging and wider
parallelism had both been tried and both failed to improve on it, which is reasonably strong
evidence (though not proof) that further gains within "single-threaded, this algorithm,
this hardware" would need either a second thread or a different reciprocal strategy
(e.g. hardware approximate-reciprocal + Newton-Raphson refinement), neither of which was in
scope.

## Build & run commands (final state)

```
gcc -O0 -mavx2 -mfma final_q1.c -o final_q1.exe -lm
```

`-mavx2 -mfma` are ISA-target flags (tell the compiler these instructions exist), not
optimization flags — required for `register v4d x asm("ymmN")` to bind to a real hardware
register at all; without them, `-O0` alone fails to compile the register-pinned declarations.

```
start /affinity 1 /b /wait final_q1.exe > output.log 2>&1
```

Pins the process to a single logical core for consistent, reproducible single-threaded
timing.

## Summary table: every configuration measured, in order

| # | Configuration | Constraint set | Result |
|---|---|---|---|
| 0 | Plain C, 8 acc + 8 m-vectors, no pinning | `-O0` | 1.85x |
| 1 | Asm, register-pinned, 2-level merge, `.rept 4` | `-O0`, ≥20x target | 30–31x |
| 3a | Plain C, naive vectorization | `-O2`, no-asm, ≥20x target | ~4.0x |
| 3b | Plain C, 4-fold merge, 4 units | `-O2`, no-asm | 9.57x (plain-C best) |
| 3c | Plain C, 16-fold merge | `-O2`, no-asm | broken (NaN, overflow) |
| 4a | Asm, 8-fold merge, serial offsets | `-O0`, ≥40x stretch | 21.78x |
| 4b | Asm, 8-fold merge, balanced-tree offsets | `-O0` | 27.84x |
| 4c | Asm, dual independent chains, unrolled | `-O0` | 29.45x |
| 4d | Asm, dual independent chains, no unroll | `-O0` | 32.68x |
| 4e | Asm, single chain + persistent `SIXTEEN`, `.rept 1` | `-O0` | **33.5x (final)** |
