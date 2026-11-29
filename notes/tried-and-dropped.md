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
more than any change to CG.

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
