# Tried and dropped

Ideas for the fixed-effects solver that were prototyped and measured, and did
not pay off. Kept here so they are not re-tried without new evidence. Not
part of the package or the website. The prototype branches named below were
deleted on 2026-11-29; their commits survive only in the local reflog of the
machine they were made on, until git prunes it.

## Eliminating low-degree levels before the solve (2026-11-29)

**Idea.** Remove levels with one or two neighbours in the reduced system
R = A − N' D⁻¹ N exactly before the iterations (a partial Cholesky, as
Laplacian solvers do: Kyng–Sachdeva, Laplacians.jl), solve the smaller system,
back-substitute.

**Result.** Exact (coefficients within 2e-14, fitted values within 1.3e-11),
but no speedup.

- On the four benchmark processes (balanced, random, round robin, low
  mobility) R has no level of degree ≤ 2: the year fixed effect connects every
  group to many others (median degree 23 to 438), so nothing is eliminated.
- On a process built with chains of moves (moves only to firm g+1), 6% to 21%
  of the levels were eliminated, but PCG took as many iterations (13 → 13):
  IC(0) is already exact on tree-like parts. With Jacobi forced, 137 → 134–140
  iterations.
- The solve is 2% to 7% of the time of a fit with 1e6 rows; the passes over
  the rows dominate.
- The matrix-free path, where it could matter most, cannot use it: R is left
  unformed exactly when it is dense, so low-degree levels are rare.

**Prototype.** Branch `worktree-agent-a40220df6ae417ca7`, commit fda7ab9
(`src/fe_prune.c`, option `xtx.fe_prune`), not merged; local branch only.

**Side finding, not yet tested.** The formed R stores exact zeros (28% of
entries on the chain process: workers who never move cancel exactly).
Dropping them might make IC(0) and each PCG step cheaper.

## Block conjugate gradients (2026-11-29)

**Idea.** Share one Krylov space across all right-hand sides (one per
regressor plus the response) instead of independent CG recurrences per
column (O'Leary 1980; breakdown-free variant of Ji & Li 2017).

**Result.** Not worth it. Prototype: `bpcg_block()` in `src/fe_solver.c`,
option `xtx.fe_bcg`, branch `worktree-agent-af540b9827698c2a7`, commit
17c2735, not merged. n = 1e6, one thread, PCG forced.

- Healthy systems (random, low mobility) already converge in 10–25
  iterations with no cluster of extreme eigenvalues to capture: block CG
  saves 10–30% of column-products, mostly by dropping dependent columns, not
  by cutting iterations. Coefficients within 1e-13.
- One real win: random with IC(0), all columns in one block, solve about 2x
  faster (fewer triangular solves). Narrow, and those fits are dominated by
  building the IC(0) factor.
- Round robin with Jacobi: up to 13x slower, and with all 11 columns in one
  block it did not converge (10,000 iterations). The block loses rank and
  orthogonality as all residuals collapse onto the slow subspace; very
  sensitive to the dependency cutoff.
- Breaks the block-size invariance that `test_absorb_pcg.R` checks.

**Cheaper route to the one win.** Skip converged columns in the current
blocks of four (they keep costing products and preconditioner applications).

**Side finding, worth a follow-up.** The round-robin reduced system is
singular: groups assigned in turn are collinear with the year effects
((10i + t) mod 435 has period 5). Per-column CG grinds through about 820
iterations without ever seeing a direction below `null_tol` (Ritz values
1e-7 to 1e-8). Detecting such collinearities upstream would likely help
more than any change to CG. (Followed up, and wrong: see the next section.
The singularity is real but is not what slows CG.)

## Warm starts and adaptive tolerances in GLM iterations (2026-11-29)

**Idea.** In IRLS, start each PCG solve from the previous iteration's
fixed-effect values instead of zero, and loosen the PCG tolerance in early
iterations, tightening as the deviance converges (Correia, Guimarães &
Zylkin, ppmlhdfe, 2020; inexact Newton). Optionally reuse the preconditioner.

**Result.** Fewer PCG iterations, no faster fits. `glm_xtx()`, Poisson and
logit, 1e6 rows, three fixed effects, one thread:

- Total PCG iterations per fit: 35–84 with the current code; about 10% fewer
  with warm starts, about 25% fewer with adaptive tolerances, 35–55% fewer
  with both (e.g. round robin Poisson 57 → 27).
- Fit time unchanged within noise (1.6–2.9 s): the solves take 0.03–0.7 s
  of a fit; the passes over the rows dominate.
- IRLS always took 4 (logit) or 6 (Poisson) iterations, so there is little
  to carry across iterations.

**Prototype.** Uncommitted changes to `R/absorb.R`, `R/fe_glm.R`, `R/glm.R`
and scripts in `spike/` of the worktree
`.claude/worktrees/agent-a66c82f9bd5a05795` (branch
`worktree-agent-a66c82f9bd5a05795`); the agent was stopped before its final
report and correctness check. Might matter only where the solve dominates
(large, poorly connected systems without IC(0)).

## Detecting the extra rank deficiency of round robin up front (2026-11-29)

**Idea.** The round-robin reduced system (group = (10 i + t) mod G) is
singular beyond the component references when gcd(10, G) > 1: rank
deficiency 4 at n = 1e5 (G = 435), 1 at n = 1e6 (G = 4348), none at n = 1e4
(G = 43). Find the null space up front (Ritz harvesting, a structural check,
or a rank-revealing factorization) and project it out, so that Jacobi PCG
stops grinding (~820 iterations at 1e6).

**Result.** Not implemented: the null space is not what slows CG. Dense R
from the dummies, eigenvalues of D^-1/2 R D^-1/2, CG in R with Jacobi on a
consistent right-hand side, stopping rule of xf_fe_pcg():

| n    | G    | null dim | smallest nonzero eigenvalues | CG | CG, null space projected out |
|------|------|----------|------------------------------|----|------------------------------|
| 1e4  | 43   | 0        | 2e-2, 0.11                   | 16 | -                            |
| 1e5  | 435  | 4        | 5.0e-4, 1.5e-3, 3.2e-3       | 100 | 102                         |
| 1e6  | 4348 | 1        | 5.8e-6, 1.9e-5, 4.3e-5       | 811 | 830                         |

A null component of 1e-14 ||b|| added to the right-hand side: 99 and 812
iterations, unchanged. The package's own fits match (Jacobi forced: 16, 100,
813 iterations; zero deflations, rightly: the null directions never enter
the Krylov space). The iterations grow like G, whatever the null dimension:
each individual meets ten consecutive groups, so the group block of R is
the Laplacian of a ring with bandwidth 10, whose smallest eigenvalue falls
like 1 / G^2. IC(0) is exact enough on such banded graphs (8 to 9
iterations), and the auto rule already picks it on these systems; the
dense path (n = 1e5) already reports rank 439 = 443 - 4.

Deflating the smallest nonzero eigenvectors, computed exactly (the upper
bound on what harvesting Ritz vectors from the first column could give
the other columns): k = 4, 8, 16, 32 vectors took 80, 58, 37, 20
iterations at 1e5 and 570, 383, 230, 133 at 1e6. The small end of the
spectrum is a continuum, not a few outliers: no small k pays.

**What up-front detection would still buy:** the exact rank (fe_dof_exact,
NA today for PCG with three FE) and a unique normalization of the FE values
where they are not identified. Coefficients and vcov are already right
(1.5e-14 from feols). Not worth a factorization or a design-specific check
on its own.

**Scripts.** `/tmp/xtxsing/scripts/eig.R` and `probe.R` (not kept).

## Memory of remote FE fits: what did not pay off (2026-11-29)

Context: remote `lm_xtx()` with FE peaked above the in-memory fit (1e7
rows, random matching, 2.7 GB RSS). Kept: N1 without the FE with few
levels, read in chunks into one allocation, and the opt-in
`xtx.malloc_mmap_threshold` (absorb_db.R, utils.R). Not kept:

- **`malloc_trim(0)` after DuckDB scans.** A scan of a 1e7-row Parquet file
  left 680 MB resident (glibc heap, 7 MB in use); `malloc_trim()` gave
  back 260 MB of it, and the peak is reached before any trim anyway. Fixing
  the mmap threshold (mallopt) removes it: 54 MB peak over the start for
  the same scan.
- **DuckDB `memory_limit` alone.** At 1e7 rows DuckDB itself held 0.5 to
  0.7 GB (the crosstab table and the hash table that builds it), under
  a 1 GB limit, so the limit changed nothing; the rest outside R was glibc
  (above) and R. With the changes above, a 400 MB limit gives a 0.96 GB
  peak (0.71 GB over the start) at 1e7 rows.
- **Not tried for lack of time: keeping N1 in the database** and applying
  R v by two SQL aggregates per conjugate-gradient iteration (R memory
  then O(levels of the other FE)). Estimated at 1 to 3 s per iteration at
  1e7 rows against 0.05 s in R; worth it only beyond what R can hold.
