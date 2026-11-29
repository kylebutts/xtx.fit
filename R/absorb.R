## Absorbed fixed effects: the estimator of lm_xtx(y ~ x | fe1 + fe2) and of
## the weighted least squares steps of glm_xtx() with fixed effects. Fits
## without fixed effects run on the same estimator (xf_fe_core()), with
## none to absorb (xf_wls(), wls.R).
##
## Frisch-Waugh-Lovell on aggregates instead of demeaning. Model:
## y = X b + F a + e, weights w, F = [F_1 ... F_K] the dummies of K fixed
## effects (FE). With S = F'WX, s = F'Wy and K = F'WF (diagonal blocks
## diag(n_k), off-diagonal blocks the weighted crosstabs N_kl),
##
##   X'MX = X'WX - S' K^- S,   X'My = X'Wy - S' K^- s,
##
## for any generalized inverse K^- (the columns of S and s lie in the range
## of K). Every input is a sum over rows: X'WX and X'Wy are products with
## the design, S and s grouped sums, K counts and crosstabs; the rows are
## never demeaned and the dense design is never formed. The same estimator
## (xf_fe_core()) runs on data in memory and on remote data; the sums come
## through an absorption operator. In memory it is xf_absorb(): C kernels,
## one pass for all grouped sums and the small crosstabs
## (xtx_fe_struct_gsum() in src/fe.c of xtx) and one for the crosstabs of
## the largest FE with the others (xtx_fe_crosstabs()), on several threads
## with design_threads(). On remote data, for linear models and GLMs, it
## is xf_absorb_db() (absorb_db.R), which keeps the largest FE in the
## database. Fits without FE, in memory or remote, take the operator of
## xf_absorb() with nothing to absorb.
##
## The solve with K eliminates the largest FE (diagonal block D_1)
## analytically and works on the Schur complement over the other FEs,
##
##   R = blockdiag(n_2, ..., n_K) + offdiag(N_kl) - N_1' D_1^-1 N_1,
##
## (G_2 + ... + G_K square, sparse), with right-hand sides
## B_r - N_1' D_1^-1 B_1, B = [S, s]. R is singular: one level per connected
## component of the (FE_1, FE_k) graph is redundant and set to zero (a valid
## normalization, since shifting FE_k and FE_1 in opposite directions within
## such a component leaves the fit unchanged). Each diagonal block of R is a
## weighted graph Laplacian (its rows sum to zero before the reference
## levels are removed), so the reduced system is a symmetric M-matrix. With
## three or more FE, R can be singular even so (FE collinear beyond the
## pairwise graphs, such as firms assigned round robin over years, or an
## FE nested in another): the dense factorization then sets the levels of
## its pivots at rounding level to zero, and conjugate gradients solve for
## the part of the right-hand side in the range of R (xf_fe_solve(); both
## are solutions K^- B, for different generalized inverses).
##
## A level of another FE whose diagonal entry of R is at rounding level
## (all its weight sits in levels of the largest FE that see no other level
## of its FE: with weights many orders of magnitude apart, since otherwise
## it is a reference level) is redundant at working precision and set to
## zero too (xf_fe_reduced()).
##
## How R is solved is decided once, when the system is set up, from costs
## counted in operations (xf_fe_reduced()):
##
## * Matrix-free: R v = A v - N_1' D_1^-1 (N_1 v), two passes over the
##   sparse crosstab N_1 per product, by conjugate gradients preconditioned
##   by the diagonal of R (computed without forming R). Nothing to set up;
##   2 nnz(N_1) operations per product and right-hand side. With high
##   mobility between the levels of the other FE (R near dense) it
##   converges in about 10 to 15 iterations; with low mobility (workers
##   who rarely change firms) it needs hundreds.
## * Formed (xf_fe_schur() in src/fe_solver.c, the lower triangle by
##   Gustavson's product): P = sum_j c_j (c_j + 1) / 2 operations, c_j the
##   levels of the other FE that level j of the largest FE meets, known
##   before the product starts. Then either
##   - a dense pivoted Cholesky factorization, m^3 / 3 operations for m
##     levels, which sets the levels of pivots at rounding level to zero
##     and gives the rank of the FE; or
##   - conjugate gradients preconditioned by the incomplete Cholesky factor
##     IC(0) of R (two FE) or of its block diagonal (three or more: block
##     Jacobi over the FEs, each block a Laplacian), W operations, the sum
##     of the squared column counts of R. On low-mobility panels IC(0)
##     needs about ten iterations where Jacobi needs hundreds.
##
## Setting up the formed system may cost at most form_max times nnz(N_1)
## operations (option xtx.fe_form_max, default 25): a dozen products with
## N_1, about what conjugate gradients take at best, so that forming is
## never the larger part of a solve, while not forming can cost tens of
## times more (low mobility). The rule, in this order:
##
## 1. P above the bound: matrix-free. (Long panels: a level of the largest
##    FE that meets c levels of the others costs c (c + 1) / 2 operations,
##    for 2 c per product without forming.)
## 2. P + (m^3 / 3) / 10 within the bound: formed, dense Cholesky. (An
##    operation of the dense factorization costs about a tenth of one on
##    sparse entries, see below.)
## 3. Otherwise R is formed, and solved by conjugate gradients with IC(0),
##    when P + W is within the bound and R has no more nonzeros than N_1
##    (a product with R then costs no more than one without forming it);
##    forming gives up as soon as either fails, and R is applied
##    matrix-free.
##
## The two constants, measured on one core (13th Gen Intel Core i9, the
## reference BLAS; whole fits, with one and with ten regressors):
## * form_max = 25. Worker x firm panels of 6e5 to 6e6 rows whose mobility
##   varies (the second firm of a worker within a window of 3 to 400
##   firms; W far above P): formed, 0.15 to 3.8 s against 0.16 to 6.4 s
##   matrix-free at (P + W) / nnz(N_1) = 14 to 18; within 15% of each other
##   at 23; 0.17 to 0.42 s against 0.13 to 0.40 s at 30 to 35. Balanced
##   panels (two FE: P alone): the same time at 24.5 with ten regressors
##   (1e5 x 50, 0.82 s) and 0.43 against 0.38 s with one; 0.18 against
##   0.15 s at 49.5 (2e4 x 100, one regressor); 1.4 to 1.7 s against 0.35 to
##   0.74 s at 250 (1e4 x 500). The rule does not know the number of
##   right-hand sides: on long worker x firm panels (40 and 100 periods,
##   (P + W) / nnz(N_1) of 28 and 66, above the bound) forming took 0.39
##   and 0.42 s against 0.50 and 0.47 s with ten regressors, and 0.20 and
##   0.24 s against 0.20 and 0.19 s with one.
## * A tenth for the dense factorization: 0.03 ns per operation at 1,000 to
##   4,000 levels, 0.11 ns at 300, against 0.35 to 1.1 ns per operation of
##   IC(0) and 1 ns per entry of N_1 and product. With random matching, ten
##   rows per worker and ten regressors, the dense path and the matrix-free
##   one take the same time near 500 firms at 2e5 rows (42 against 43 ms;
##   58 against 44 ms at 900) and near 1,100 at 2e6 rows (0.38 s both; 0.52
##   against 0.40 s at 2,000); the rule switches at 489 and 1,055.
##
## The stopping rule of conjugate gradients is a normwise backward error
## below 1e-12 (see xf_fe_pcg() in src/fe_solver.c), with the norm of the
## right-hand side floored at that of the first solve of the system (a
## refinement step's right-hand side is at rounding level). Each solve
## starts from zero: starting the steps of a GLM from the solution of the
## previous step saved 1 to 13% of the iterations and no time (the first
## residual costs a product: 0.85 to 1.33 s with it against 0.80 to 1.25 s
## without, for Poisson and logit fits of 1e6 rows).
##
## A = K^- B gives the FE coefficients without another solve: a = A_y - A_x b.
## The coefficients are refined from the residuals (computed row by row):
## the normal equations X'M e = 0 correct the rounding of the one-pass
## aggregates. Numeric variables far from zero are centered first when that
## is an exact linear transform of the design (as for remote fits, see
## xtx_center() in qr.R), which keeps X'MX, hence the covariance
## matrix, accurate.
##
## With FE, the score of cluster c is
## sum_{i in c} w_i e_i (MX)_i = colSums(w e X, group = cl)_c
## - sum_k E_ck Gamma_k, Gamma = K^- S and E_ck the crosstab of w e over
## (cluster, FE_k); the correction vanishes for FEs nested in the clusters
## (their normal equations make each level's sum of w e zero).
##
## Degrees of freedom and small sample corrections follow fixest's defaults
## (ssc(K.adj = TRUE, K.fixef = "nonnested", K.exact = FALSE, G.adj = TRUE),
## t(G - 1) for clustered tests), and singletons are dropped iteratively as
## feols() does by default.

## ---------------------------------------------------------------------------
## The estimator, on the primitives
##
## One implementation for designs in memory and remote designs: every sum
## is a primitive of xtx (its primitives.R, primitives_lookup.R,
## primitives_fused.R): X'WX and X'Wz (xtx_p_crossprod), the moments of z
## (xtx_c_moments), F_k'WX, F_k'W1 and F_k'Wz for all FE and the crosstabs
## N_kl (xtx_p_fe_sums, two passes in memory), the residuals, F_k'We and
## the rss (xf_mult and xf_c_fe_resid, one pass in memory).
##
## Arguments of xf_fe_core(): the design x, and `cols`, the columns of the
## problem for that design: z (response), w (weights or NULL), codes (per
## FE, a xtx_c_codes() grouping) and, for clustered standard errors, cl (a
## xtx_c_codes() grouping of the clusters). With resid_final = FALSE, the
## residuals after the last refinement are not computed (no rss, `we`; for
## the steps of a GLM, which need them only for the last step: see
## xf_fe_glm_estimate()).
## The fit keeps its absorption operator (`absorb`), for the cluster scores
## (xf_fe_cluster()).
##
## Steps: project (the moments, the FE absorbed) -> pivoted Cholesky ->
## solve -> refine (from the residuals) -> degrees of freedom.

## The settings of the FE solver. The defaults are what a fit uses; the
## options are hooks for the tests, which force each path in turn, and are
## not documented:
##  * solver: "auto" (the rule of the header), "dense" (the reduced system
##    always formed and factored) or "pcg" (conjugate gradients, never the
##    dense factorization);
##  * precond (of conjugate gradients): "auto" (incomplete Cholesky when
##    the reduced system is formed, Jacobi when it is applied without being
##    formed), "jacobi", or "ichol" (which always forms it);
##  * form_max: the bound on the cost of forming the reduced system, in
##    operations per nonzero of the crosstab (0 never formed, Inf always);
##  * refine: refinement steps: "auto" (one step, whose final pass over the
##    residuals is skipped when its correction is negligible) or a count of
##    steps, each followed by that pass;
##  * center: fit on the design with numeric variables centered, when that
##    is an exact transform (xtx::design_center()).
## Not options: dense_ops, the operations of the dense factorization that
## cost as much as one on sparse entries (see the header), and null_tol,
## what is at rounding level in the reduced system, relative to its scale
## (the pivots of the dense factorization, the diagonal entries of
## xf_fe_reduced(), the curvature of a search direction of conjugate
## gradients).
xf_fe_control <- function(solver = getOption("xtx.fe_solver", "auto"),
                          precond = getOption("xtx.fe_precond", "auto"),
                          form_max = getOption("xtx.fe_form_max", 25),
                          refine = getOption("xtx.fe_refine", "auto"),
                          center = getOption("xtx.fe_center", TRUE)) {
    if (!checkmate::test_choice(solver, c("auto", "dense", "pcg")))
        stop("Option `xtx.fe_solver` must be \"auto\", \"dense\" or \"pcg\".", call. = FALSE)
    if (!checkmate::test_choice(precond, c("auto", "ichol", "jacobi")))
        stop("Option `xtx.fe_precond` must be \"auto\", \"ichol\" or \"jacobi\".", call. = FALSE)
    if (!checkmate::test_number(form_max, lower = 0))
        stop("Option `xtx.fe_form_max` must be a non-negative number.", call. = FALSE)
    auto <- identical(refine, "auto")
    if (!auto && !checkmate::test_count(refine))
        stop("Option `xtx.fe_refine` must be \"auto\" or a count.", call. = FALSE)
    list(solver = solver, precond = precond, pcg_tol = 1e-12, pcg_maxit = 10000L,
         refine = if (auto) 1L else as.integer(refine), refine_auto = auto, form_max = form_max,
         dense_ops = 10, null_tol = 1e-11, center = isTRUE(center))
}

## The columns of a design that a fit estimates: with FE all but the
## intercept, which the FE absorb; without, all of them.
xf_xcols <- function(x, fe = TRUE) {
    if (!fe) return(seq_len(ncol(x)))
    setdiff(seq_len(ncol(x)), which(colnames(x) == "(Intercept)"))
}

## Component of each level of b in the bipartite graph of t(N_ab), whose
## edges are its nonzero entries (an entry of exactly zero, from rows of
## zero weight only, couples nothing: see xf_fe_components() in
## src/fe_solver.c).
xf_fe_components <- function(Nt) {
    i <- rep.int(seq_len(ncol(Nt)) - 1L, diff(Nt@p))
    .Call(C_xf_fe_components, i, Nt@i, as.double(Nt@x), ncol(Nt), nrow(Nt))
}

## Conjugate gradients for R Z = B, preconditioned by IC(0) of the block
## diagonal of R (blocks: the FEs; the whole of R with two FE), or by its
## diagonal when IC(0) breaks down or with precond = "jacobi". R: a sparse
## symmetric matrix (formed), or a "xtx_fe_op" (R = A - N diag(d) N',
## applied without being formed, the rows of N mapped to those of R by
## `map`, with `diag`, the diagonal of R when xf_fe_reduced() computed it:
## Jacobi only). bmin: a floor for the norm of the right-hand sides
## in the stopping rule. The solution starts from zero. null_tol: the
## curvature, relative to that of the diagonal of R, below which a search
## direction is a null direction of R (R singular: see xf_fe_pcg() in
## src/fe_solver.c). The
## preconditioner is built once per `cache`. nthreads: threads for the
## products and sums of the recursion (identical results for a given
## number; one thread is the single-threaded code; small systems run on one
## thread; a negative count -T forces T threads, for the tests).
xf_fe_pcg <- function(R, B, tol, maxit, block, precond = "jacobi", cache = new.env(), bmin = 0,
                      null_tol = 1e-11, nthreads = design_threads()) {
    if (is.null(cache$A)) {
        if (inherits(R, "xtx_fe_op")) {
            cache$A <- R$A
            cache$N <- R$N
            cache$map <- R$map
            cache$d <- R$d
            cache$diag <- R$diag
            precond <- "jacobi"
        } else {
            cache$A <- xf_fe_lower(R)
        }
        cache$precond <- if (precond == "ichol") "ichol" else "jacobi"
        if (precond == "ichol") {
            A <- cache$A
            P <- list(p = A@p, i = A@i, x = A@x)
            if (length(unique(block)) > 1L) {
                ## block diagonal: the entries within an FE
                j <- rep.int(seq_len(ncol(A)), diff(A@p))
                same <- block[A@i + 1L] == block[j]
                P <- list(p = c(0L, cumsum(tabulate(j[same], ncol(A)))), i = A@i[same], x = A@x[same])
            }
            ## plain IC(0): the modified factor (MIC, omega > 0) took 2.5 to 5
            ## times as many iterations on worker x firm graphs
            Lx <- .Call(C_xf_fe_ichol, P$p, P$i, P$x, ncol(A), 0)
            if (!is.null(Lx)) {
                cache$L <- list(p = P$p, i = P$i, x = Lx)
            } else {
                cache$precond <- "jacobi"
            }
        }
    }
    A <- cache$A
    N <- cache$N
    L <- cache$L
    if (!is.matrix(B)) B <- as.matrix(B)
    storage.mode(B) <- "double"
    ## The columns of B advance together, interleaved, in blocks of four:
    ## the products gather and scatter the rows of the vectors at random,
    ## the kernels have the columns of a block as a constant up to four (the
    ## sums of a product stay in registers), and a row of x and y of four
    ## columns is one cache line (fe_op() in src/fe_solver.c). Each column
    ## has its own recursion, so the results are those of all the columns
    ## together. Blocks of four were the fastest at every size, with 11
    ## columns on one thread. Applied without being formed (random
    ## matching): 0.11 s against 0.14 s for all the columns together at
    ## 4,000 levels, 1.25 against 1.5 s at 43,000, 8.9 against 10.4 s at
    ## 217,000, where the vectors of 11 columns no longer fit the cache;
    ## blocks of two took 0.16, 1.9 and 14.7 s (twice the passes over N).
    ## Formed (low mobility): 0.23 against 0.28 s at 43,000 levels, 21
    ## against 18 ms at 4,000. On 8 threads, not formed, at 43,000 levels:
    ## 0.34 against 0.56 s.
    rs <- .Call(C_xf_fe_pcg, A@p, A@i, A@x, if (!is.null(N)) N@p, if (!is.null(N)) N@i,
                if (!is.null(N)) N@x, cache$map, cache$d, cache$diag, L$p, L$i, L$x, B,
                as.double(bmin), as.double(tol), as.double(null_tol), as.integer(maxit), as.integer(nthreads),
                xf_pcg_block())
    resid <- rs[[3L]]
    ## (a backward error that is not a number is not converged; deflated:
    ## the null directions of R removed from the residuals)
    list(x = rs[[1L]], iter = rs[[2L]], resid = resid, converged = isTRUE(resid <= tol),
         deflated = rs[[4L]], precond = cache$precond)
}

## Columns per block in xf_fe_pcg(). Option xtx.fe_pcg_block (internal: for
## the tests).
xf_pcg_block <- function() max(1L, as.integer(getOption("xtx.fe_pcg_block", 4L)))

## The lower triangle of a symmetric sparse matrix, as a dgCMatrix.
xf_fe_lower <- function(R) {
    if (methods::is(R, "symmetricMatrix") && R@uplo == "U") R <- Matrix::t(R)
    R <- methods::as(methods::as(R, "generalMatrix"), "CsparseMatrix")
    if (!methods::is(R, "dsparseMatrix")) R <- methods::as(R, "dMatrix")
    Matrix::tril(R)
}

## Solve the reduced system R Z = B (R symmetric positive definite after the
## reference levels are removed, or semidefinite with a consistent
## right-hand side) by `method`, as xf_fe_reduced() decided it: "dense" (R
## formed: a pivoted Cholesky factorization, computed at the first solve
## and kept in `cache`), or conjugate gradients, preconditioned by "ichol"
## (R formed) or "jacobi" (R formed, or a "xtx_fe_op": not formed). bmin: a
## floor for the norm of the right-hand sides in the stopping rule of
## conjugate gradients; by default the largest norm of the right-hand
## sides solved before with the same `cache` (a refinement step's
## right-hand side is at rounding level: its solution is needed to the
## accuracy of the first solve, not to tol relative to itself).
## A right-hand side that is not finite (sums that overflow) is an error,
## whatever the method. Returns Z and solver details.
xf_fe_solve <- function(R, B, method, opts, block, cache = new.env(), bmin = NULL) {
    m <- if (inherits(R, "xtx_fe_op")) R$m else nrow(R)
    if (m == 0L) return(list(z = B, solver = "none"))
    if (!all(is.finite(B)))
        stop("NA/NaN/Inf in the sums within fixed-effect levels (weights or variables whose sums overflow).", call. = FALSE)
    if (method == "dense") {
        ## pivoted Cholesky: R can be singular with three or more FE (FE
        ## collinear beyond the references removed); the levels of pivots
        ## at rounding level are set to zero too (a valid normalization),
        ## all of them when the rank is zero
        ch <- cache$chol
        if (is.null(ch)) {
            M <- as.matrix(R)
            f <- suppressWarnings(chol(M, pivot = TRUE, tol = opts$null_tol * max(diag(M))))
            rk <- attr(f, "rank")
            ch <- cache$chol <- list(rank = rk, pivot = attr(f, "pivot")[seq_len(rk)],
                                     R = f[seq_len(rk), seq_len(rk), drop = FALSE])
        }
        z <- matrix(0, m, ncol(B))
        if (ch$rank > 0L)
            z[ch$pivot, ] <- backsolve(ch$R, backsolve(ch$R, B[ch$pivot, , drop = FALSE], transpose = TRUE))
        if (!all(is.finite(z)))
            stop("The solution of the fixed-effect system is not finite (sums that overflow).", call. = FALSE)
        return(list(z = z, solver = "dense", rank = ch$rank))
    }
    ## (R singular: FE collinear beyond the references removed, which with
    ## three or more FE the components of the pairwise graphs do not all
    ## find. Conjugate gradients then solve for the part of the right-hand
    ## side in the range of R, see xf_fe_pcg() in src/fe_solver.c: a valid
    ## solution, K^- B for another generalized inverse.)
    if (is.null(bmin)) bmin <- cache$bnorm %||% 0
    cache$bnorm <- max(cache$bnorm, sqrt(colSums(B^2)))
    if (is.null(cache$pc)) cache$pc <- new.env(parent = emptyenv())
    sol <- xf_fe_pcg(R, B, opts$pcg_tol, opts$pcg_maxit, block, method, cache$pc, bmin = bmin,
                     null_tol = opts$null_tol)
    if (!sol$converged)
        warning(sprintf("Conjugate gradients did not converge in %d iterations (relative residual %.2g).",
                        sol$iter, sol$resid), call. = FALSE)
    list(z = sol$x, solver = "pcg", precond = sol$precond, iter = sol$iter, resid = sol$resid,
         deflated = sol$deflated)
}

## The crosstabs that xf_fe_system() takes, as pairs c(a, b) (crosstab(a,
## b) = t(N_ab)): the largest FE with each other, then the pairs of the
## others.
xf_fe_pairs <- function(G) {
    o <- order(G, decreasing = TRUE)
    rest <- o[-1L]
    pairs <- lapply(rest, function(k) c(o[1L], k))
    if (length(rest) > 1L)
        for (r in seq_along(rest)[-length(rest)]) for (s in (r + 1L):length(rest))
            pairs <- c(pairs, list(c(rest[r], rest[s])))
    pairs
}

## The FE system K = F'WF, reduced by eliminating the largest FE.
## G: levels per FE; nk: weighted counts per level; crosstab(a, b): t(N_ab)
## (called once per pair of xf_fe_pairs()).
##
## R = A - N_1' D_1^-1 N_1 with A = blockdiag(n_k) + offdiag(N_kl), formed
## or not, and how it is solved (`method`): xf_fe_reduced().
xf_fe_system <- function(G, nk, crosstab, opts) {
    nfe <- length(G)
    o <- order(G, decreasing = TRUE)
    sys <- list(nfe = nfe, f1 = o[1L], D1 = nk[[o[1L]]], rest = o[-1L], opts = opts)
    ## The levels of the largest FE whose weight is zero (demean_xtx(); the
    ## fits drop rows of zero weight before coding the FE, so they have
    ## none). Such a level has a zero row and column in K (its crosstab
    ## entries are sums of zero weights): its value does not enter the
    ## normal equations, and any value solves them. It is set to 0: of all
    ## the solutions, which differ only in that value, the one of minimum
    ## norm. That is 1/D1 taken as 0 for the level wherever the solver
    ## divides by D1: the level drops out of the elimination of the largest
    ## FE (its column of N_1 is zero anyway), and its value is 0 where it
    ## would be 0 / 0 (xf_fe_apply()). A zero-weight level of another FE is
    ## an isolated vertex of the graphs of the references, hence a reference
    ## itself, set to 0 too (xf_fe_components()); no threshold is involved,
    ## the weights being exactly zero.
    sys$z1 <- which(sys$D1 == 0)
    if (nfe == 1L) return(sys)
    rest <- sys$rest
    sys$Gr <- G[rest]
    sys$off <- off <- c(0L, cumsum(sys$Gr))
    m <- off[length(off)]
    ## t(N_1k) for each other FE, and references from the (FE_1, FE_k) graphs
    Nt <- lapply(rest, function(k) crosstab(sys$f1, k))
    ncomp <- integer(length(rest))
    ref <- integer(0)
    for (r in seq_along(rest)) {
        comp <- xf_fe_components(Nt[[r]])
        ncomp[r] <- max(comp)
        ref <- c(ref, off[r] + which(!duplicated(comp)))
    }
    sys$Ntr <- if (length(Nt) == 1L) Nt[[1L]] else do.call(rbind, Nt)
    ## (stacked: the crosstabs themselves are not kept)
    Nt <- NULL
    keep <- setdiff(seq_len(m), ref)
    mk <- length(keep)
    map <- rep(-1L, m)
    map[keep] <- seq_len(mk) - 1L
    ## A = blockdiag(n_k) + offdiag(N_kl), lower triangle, on the levels kept:
    ## its entries (each cell once: the diagonal, and the crosstabs of the
    ## pairs of FE, G_s x G_r below the diagonal), sorted into columns
    ii <- jj <- seq_len(m)
    xx <- unlist(nk[rest], use.names = FALSE)
    if (length(rest) > 1L) {
        for (r in seq_along(rest)[-length(rest)]) for (s in (r + 1L):length(rest)) {
            Ts <- xf_csc_of(crosstab(rest[r], rest[s])) # G_s x G_r
            ii <- c(ii, Ts@i + 1L + off[s])
            jj <- c(jj, rep.int(seq_len(ncol(Ts)), diff(Ts@p)) + off[r])
            xx <- c(xx, Ts@x)
        }
    }
    kept <- which(map[ii] >= 0L & map[jj] >= 0L)
    kept <- kept[order(jj[kept], ii[kept])]
    A <- xf_csc(c(0L, cumsum(tabulate(map[jj[kept]] + 1L, mk))), map[ii[kept]], as.double(xx[kept]), c(mk, mk))
    ## N_1' (rows: the levels of the other FE), its rows mapped to those of R
    N <- xf_csc_of(sys$Ntr)
    d1 <- 1 / sys$D1
    d1[sys$z1] <- 0
    rs <- xf_fe_reduced(A, N, map, d1, mk, opts)
    sys$R <- rs$R
    sys$method <- rs$method
    ## (less the levels at rounding level)
    sys$keep <- keep[rs$use]
    sys$cache <- new.env(parent = emptyenv()) # the factor or the preconditioner, built once
    sys$block <- rep(seq_along(rest), sys$Gr)[sys$keep]
    sys$m <- m
    sys$info <- c(rs$info, list(nnz_N = length(N@x), ncomp = ncomp))
    sys
}

## The reduced system R = A - N diag(d) N' on the mk levels kept (A: lower
## triangle on those levels; N: the crosstab, its rows mapped to those of R
## by `map`, -1 for a reference), and how it is solved: the one decision
## of the solver, by the rule of the header of this file. Shared by the
## fits in memory and on remote data (absorb_db.R), which may have part of
## N diag(d) N' in A already: then `dA`, the diagonal of A before (the
## weights of the levels), and `nnz`, the entries of the whole of N, which
## the rule takes.
##
## Returns list(R, method, use, info): R formed (a dsCMatrix,
## xf_fe_schur()) or not (a "xtx_fe_op"); method "dense", "ichol" or
## "jacobi" (xf_fe_solve()), or "none" without a level to solve for; `use`,
## the levels solved for among the mk given: all but those at rounding
## level; info: list(m, nnz_R, formed).
##
## A level whose diagonal entry of R, n_j - sum_i N_ij^2 / n_i (n_j the
## weight of the level, the diagonal of A), is below null_tol times n_j is
## at the rounding level of that difference: its row of R is zero at
## working precision (a diagonal block of R is a Laplacian: its
## off-diagonal entries are no larger), so the level is redundant given
## the largest FE and is set to zero, as the dense factorization does with
## a pivot at that level. Entries that are not finite (sums of weights
## that overflow) are an error.
xf_fe_reduced <- function(A, N, map, d, mk, opts, dA = NULL, nnz = length(N@x)) {
    none <- function(use) list(R = xf_csc(0L, integer(0), numeric(0), c(0L, 0L), "dsCMatrix"), method = "none",
                               use = use, info = list(m = 0L, nnz_R = 0L, formed = TRUE))
    if (mk == 0L) return(none(integer(0)))
    ## (one pass over N: the diagonal of R, and P, the operations of
    ## Gustavson's product)
    sc <- .Call(C_xf_fe_scan, A@p, A@i, A@x, N@p, N@i, N@x, map, d)
    ## (the diagonal of A: the first entry of each column of its lower
    ## triangle; or `dA`, the weights of the levels, when A has had part of
    ## N diag(d) N' subtracted already: absorb_db.R)
    if (is.null(dA)) dA <- A@x[A@p[seq_len(mk)] + 1L]
    if (!all(is.finite(sc[[1L]])) || !all(is.finite(dA)))
        stop("NA/NaN/Inf in the sums within fixed-effect levels (weights or variables whose sums overflow).", call. = FALSE)
    use <- seq_len(mk)
    null <- sc[[1L]] <= opts$null_tol * dA
    if (any(null)) {
        use <- which(!null)
        if (!length(use)) return(none(use))
        A <- A[use, use, drop = FALSE]
        mp <- match(map + 1L, use) - 1L
        mp[is.na(mp)] <- -1L
        map <- mp
        mk <- length(use)
        sc <- .Call(C_xf_fe_scan, A@p, A@i, A@x, N@p, N@i, N@x, map, d)
    }
    P <- sc[[2L]]
    nnzN <- max(nnz, mk)
    bound <- opts$form_max * nnzN
    ## (form_max = Inf: R always formed, for conjugate gradients)
    dense <- opts$solver == "dense" ||
        (opts$solver == "auto" && is.finite(bound) && P + mk^3 / 3 / opts$dense_ops <= bound)
    ## (the dense factorization and precond = "ichol" always form R too;
    ## otherwise forming gives up at the bound: at once when P exceeds it)
    always <- dense || opts$precond == "ichol" || is.infinite(bound)
    S <- .Call(C_xf_fe_schur, A@p, A@i, A@x, N@p, N@i, N@x, map, d,
               as.double(if (always) Inf else min(opts$form_max, 1) * nnzN), as.double(if (always) Inf else bound),
               as.double(P))
    formed <- !is.null(S)
    ## (not formed: with its diagonal, which the Jacobi preconditioner takes
    ## without another pass over N)
    R <- if (formed) xf_csc(S[[1L]], S[[2L]], S[[3L]], c(mk, mk), "dsCMatrix")
         else structure(list(A = A, N = N, map = map, d = d, m = mk, diag = sc[[1L]]), class = "xtx_fe_op")
    method <- if (dense) "dense" else if (formed && opts$precond != "jacobi") "ichol" else "jacobi"
    list(R = R, method = method, use = use,
         info = list(m = mk, nnz_R = if (formed) length(S[[3L]]) else NA_integer_, formed = formed))
}

## A sparse matrix of Matrix from its compressed columns (p, i, x: rows in
## order within columns, no duplicates), a dgCMatrix or the lower triangle
## of a dsCMatrix. The slots of an empty matrix are set, without the
## initialize and validity methods that new() runs with slots: the callers
## build valid columns, and new() took 0.18 ms per matrix, a tenth of a fit
## on 1,000 rows for the matrices of its reduced system.
xf_csc <- function(p, i, x, dim, class = "dgCMatrix") {
    M <- xf_csc_empty[[class]]
    if (is.null(M)) {
        M <- if (class == "dsCMatrix") methods::new(class, uplo = "L") else methods::new(class)
        xf_csc_empty[[class]] <- M
    }
    M@p <- p
    M@i <- i
    M@x <- x
    M@Dim <- as.integer(dim)
    M
}
xf_csc_empty <- new.env(parent = emptyenv())

## A sparse matrix as a dgCMatrix (the crosstabs of 'xtx' are).
xf_csc_of <- function(M) {
    if (inherits(M, "dgCMatrix")) return(M)
    M <- methods::as(methods::as(M, "generalMatrix"), "CsparseMatrix")
    if (!inherits(M, "dgCMatrix")) M <- methods::as(M, "dMatrix")
    M
}

## A = K^- B (split by FE) and Q = B' K^- B, for B a list of G_k x q
## matrices (grouped sums by FE). bmin: the floor of the stopping rule of
## conjugate gradients (xf_fe_solve(); by default the largest norm solved
## before with this system).
xf_fe_apply <- function(sys, B, bmin = NULL) {
    f1 <- sys$f1
    A1p <- B[[f1]] / sys$D1
    ## (levels of zero weight: 0, not 0 / 0; see xf_fe_system())
    if (length(sys$z1)) A1p[sys$z1, ] <- 0
    Q <- crossprod(B[[f1]], A1p)
    A <- vector("list", sys$nfe)
    if (sys$nfe == 1L) {
        A[[f1]] <- A1p
        return(list(Q = Q, A = A, info = list(solver = "direct", m = 0L)))
    }
    rest <- sys$rest
    Brr <- do.call(rbind, B[rest]) - as.matrix(sys$Ntr %*% A1p)
    ## (G_1 x q: not held during the solve)
    A1p <- NULL
    sol <- xf_fe_solve(sys$R, Brr[sys$keep, , drop = FALSE], sys$method, sys$opts, sys$block, sys$cache,
                       bmin = bmin)
    Z <- matrix(0, sys$m, ncol(Brr))
    Z[sys$keep, ] <- sol$z
    sol$z <- NULL
    Q <- Q + crossprod(Brr, Z)
    A[[f1]] <- (B[[f1]] - as.matrix(Matrix::crossprod(sys$Ntr, Z))) / sys$D1
    if (length(sys$z1)) A[[f1]][sys$z1, ] <- 0
    for (r in seq_along(rest)) A[[rest[r]]] <- Z[sys$off[r] + seq_len(sys$Gr[r]), , drop = FALSE]
    info <- c(sol, sys$info)
    ## (factored densely: m, the rank of the reduced system)
    if (!is.null(sol$rank)) info$m <- sol$rank
    info$rank <- NULL
    list(Q = Q, A = A, info = info)
}

## The kept columns and the factor of the FWL moments X'MX (fixest's rule:
## a column is aliased when its residual variance after the FE and the
## earlier kept columns is below tol times `scale`, its variance before
## the FE are absorbed), by the pivoted Cholesky kernel of qr()
## (pivoted_chol(), ties drop the column). `band` and `recheck`: suspect
## columns, see pivoted_chol(). Returns the kept columns and the upper factor
## of M[keep, keep].
xf_fe_pivchol <- function(M, scale, tol, band = NULL, recheck = NULL) {
    ch <- pivoted_chol(M, scale, tol, "drop", band = band, recheck = recheck)
    k <- ch$rank
    list(keep = ch$pivot[seq_len(k)], R = ch$R[seq_len(k), seq_len(k), drop = FALSE])
}

## ---------------------------------------------------------------------------
## The absorption operator
##
## The FE of a fit, absorbed from sums over rows. xf_absorb() builds it from
## the one fused pass of xtx_p_fe_sums() (F_k'W[X z] and F_k'W1 for every FE
## and the crosstabs N_kl: the pass must see x and z, so the operator is
## built for them), and reduces and sets up the FE system K = F'WF for
## solves once (xf_fe_system()). It is a list of functions:
##
##   solve(B)          K^- B (split by FE) and Q = B'K^-B, for B a list of
##                     G_k x q matrices (xf_fe_apply())
##   project(M)        the FWL moments M - Q of [X z] (M = [X z]'W[X z] on
##                     the columns xcols and z, B = F'W[X z]): list(M,
##                     info); keeps Gamma = K^-B for the functions below
##   effects(b, j)     the FE values of column j of [X z] (default: z) less
##                     those of X b: Gamma_j - Gamma_X b, one vector per FE
##   update(fe, Ae, kp, delta)  FE values after a refinement step: fe +
##                     Ae - Gamma_X[, kp] delta
##   cross(g, Ae)      g - sum_k S_k' Ae_k (S_k = F_k'WX): X'M v from X'W v
##                     and Ae = K^- F'W v
##   variance(dxx)     the variances of the columns of X before absorption
##                     (sums of squares around the weighted mean), from
##                     their sums of squares dxx
##   scores(we, cl)    the raw cluster scores sum_{i in c} we_i (MX)_i (no
##                     small sample correction), corrected for FE not nested
##                     in the clusters (cl: a grouping; see the header):
##                     list(U, nested)
##
## and G, the levels per FE. `codes`: one grouping per FE (those of
## xf_fe_rows(), or of xtx::design_groups()); `xcols`: the columns of x
## fitted.
xf_absorb <- function(x, z, w, codes, opts, xcols = xf_xcols(x)) {
    G <- vapply(codes, function(g) g$G, 1L)
    px <- length(xcols)
    xi <- seq_len(px)
    if (!length(codes)) {
        ## no FE: nothing to absorb, the moments are those of the design
        return(list(G = G, solve = function(B) list(A = list()),
                    project = function(M) list(M = M, info = list(solver = "none", m = 0L)),
                    effects = function(b, j = NULL) list(), update = function(fe, Ae, kp, delta) fe,
                    cross = function(g, Ae) g, correct = function(Be) list(),
                    resid = function(b, fe, resp = px + 1L, sums = TRUE) xf_fe_resid(x, z, w, list(), xcols, b, fe, resp, sums),
                    ## the variance of a column around the weighted mean when the
                    ## design has an intercept (which is to these columns what an
                    ## FE is), else its sum of squares; the intercept: its own
                    variance = function(dxx, M) {
                        ic <- match("(Intercept)", colnames(x)[xcols])
                        if (is.na(ic)) return(dxx)
                        v <- dxx - M[ic, xi]^2 / M[ic, ic]
                        v[ic] <- dxx[ic]
                        v
                    }))
    }
    pairs <- xf_fe_pairs(G)
    ## (with the crosstabs of the FE system: one or two passes in memory)
    fs <- design_group_sums(x, codes, w, extra = z, pairs = pairs)
    nk <- lapply(fs$gs, `[[`, "n")
    if (any(vapply(nk, function(v) any(!(v > 0)), NA)))
        stop("internal error: a fixed-effect level without weight", call. = FALSE)
    if (!all(vapply(nk, function(v) all(is.finite(v)), NA)))
        stop("NA/NaN/Inf in the sums of the weights within fixed-effect levels.", call. = FALSE)
    B <- lapply(fs$gs, function(g) cbind(g$S[, xcols, drop = FALSE], g$extra[, 1L]))
    ## t(N_ab), G_b x G_a. The sums of the pass are released once B has
    ## them, and each crosstab is handed over once: the system then holds
    ## the only copy of those it keeps (a crosstab of the largest FE has an
    ## entry per level of that FE and level of the other it meets: 600 MB
    ## at 5e7 rows).
    pkey <- vapply(pairs, paste, "", collapse = ",")
    ct <- fs$ct
    fs <- NULL
    crosstab <- function(a, b) {
        q <- match(paste(a, b, sep = ","), pkey)
        N <- ct[[q]]
        ct[q] <<- list(NULL)
        N
    }
    sys <- xf_fe_system(G, nk, crosstab, opts)
    Gam <- NULL
    solve <- function(B) xf_fe_apply(sys, B)
    project <- function(M) {
        ab <- solve(B)
        Gam <<- ab$A
        list(M = M - ab$Q, info = ab$info)
    }
    effects <- function(b, j = px + 1L) lapply(Gam, function(Ak) drop(Ak[, j] - Ak[, xi, drop = FALSE] %*% b))
    update <- function(fe, Ae, kp, delta) {
        for (k in seq_along(fe)) fe[[k]] <- fe[[k]] + Ae[[k]][, 1L] - drop(Gam[[k]][, kp, drop = FALSE] %*% delta)
        fe
    }
    cross <- function(g, Ae) {
        for (k in seq_along(B)) g <- g - drop(crossprod(B[[k]][, xi, drop = FALSE], Ae[[k]]))
        g
    }
    variance <- function(dxx, M) dxx - colSums(B[[1L]])[xi]^2 / sum(nk[[1L]])
    scores <- function(we, cl) {
        U <- design_group_sums(x, list(cl), w = we)[[1L]]$S[, xcols, drop = FALSE]
        ## an FE is nested in the clusters when each of its levels is in
        ## one cluster; otherwise its scores need a correction
        nested <- vapply(seq_along(codes), function(k) group_nested(codes[[k]], cl), NA)
        for (k in which(!nested)) {
            E <- group_crosstab(codes[[k]], cl, we) # G_k x Gc
            U <- U - as.matrix(Matrix::crossprod(E, Gam[[k]][, xi, drop = FALSE]))
        }
        list(U = U, nested = nested)
    }
    resid <- function(b, fe, resp = px + 1L, sums = TRUE) xf_fe_resid(x, z, w, codes, xcols, b, fe, resp, sums)
    correct <- function(Be) solve(lapply(Be, function(v) matrix(v, ncol = 1L)))$A
    list(G = G, solve = solve, project = project, effects = effects, update = update, cross = cross,
         variance = variance, scores = scores, resid = resid, correct = correct)
}

## The residuals of the operator of xf_absorb() (a design in memory, or a
## remote design without FE): e = r - X b - sum_k fe_k[code_k],
## with r the response z (resp = px + 1) or column `resp` of X (b then has
## no coefficient for it), and their sums: list(rss = sum(w e^2), xte = X'We
## on the columns xcols, Be = F_k'We per FE, we = w e); with sums = FALSE,
## rss only.
xf_fe_resid <- function(x, z, w, codes, xcols, b, fe, resp, sums) {
    beta <- numeric(ncol(x))
    beta[xcols] <- b
    if (resp <= length(xcols)) {
        ## e = 0 - (X b - x_resp) - F f
        beta[xcols[resp]] <- -1
        z <- col_const(z, 0)
    }
    ## (remotely, without FE, the product binds on the frame of z and w, at
    ## the sum of xf_c_fe_resid())
    r <- xf_c_fe_resid(z, xf_mult(x, beta), w, fe, codes)
    if (!sums) return(list(rss = r[[3L]]))
    xte <- xf_crossprod_rows(x, r[[1L]])
    list(xte = unname(xte)[xcols, 1L], Be = lapply(r[[2L]], function(m) m[, 1L]), rss = r[[3L]], we = drop(r[[1L]]))
}

## The weighted least squares fit of z on the columns of x (but the
## intercept, absorbed) and the FE: see the header of this section for the
## arguments and the steps. Returns a list: `b` (the coefficients of the
## columns `xcols` of x, NA for collinear ones), `kp` (the columns kept),
## `bread` (the inverse of X'MX on the kept columns, NA elsewhere), `rss`,
## `fe` (the FE values, one vector per FE), `rank`, `G`, `fe_dof` and
## `fe_dof_exact` (xf_fe_dof()), `df.residual`, `nobs`, `tss` (of z around
## its weighted mean), `tss_within` (after the FE), `info` (solver details),
## `we` (the weighted residuals) and `absorb` (the operator).
xf_fe_core <- function(x, cols, tol, opts, resid_final = TRUE, fe_read = TRUE, mo = NULL) {
    ## (the FE: codes, or keys when the largest FE stays in the database)
    nofe <- !length(cols$codes) && !length(cols$keys)
    xcols <- xf_xcols(x, !nofe)
    px <- length(xcols)
    xi <- seq_len(px)
    n <- NROW(x)
    mo <- xf_fe_moments(mo %||% xf_fe_design_moments(x, cols), xcols)
    ## (remote data whose rows came without codes: the largest FE stays in
    ## the database, absorb_db.R)
    A <- if (!is.null(cols$keys)) xf_absorb_db(x, cols$z, cols$w, cols$keys, opts, xcols)
         else xf_absorb(x, cols$z, cols$w, cols$codes, opts, xcols)
    pj <- A$project(mo$M)
    M <- pj$M
    dxx <- diag(mo$M)[xi]
    scale <- A$variance(dxx, mo$M)
    su <- xf_fe_suspects(x, cols, A, xcols, M, scale, dxx, tol)
    pc <- xf_fe_pivchol(M[xi, xi, drop = FALSE], scale, tol, band = su$band, recheck = su$recheck)
    kp <- pc$keep
    b0 <- numeric(px)
    if (length(kp)) b0[kp] <- backsolve(pc$R, backsolve(pc$R, M[kp, px + 1L], transpose = TRUE))
    ## Without FE the moments are sums over the rows, not differences of
    ## them: the solution of the normal equations is accurate to about
    ## kappa^2 eps (kappa: the condition number of the kept columns scaled
    ## to unit norm, on the centered design when that is the one fitted),
    ## so that up to kappa^2 = 1e4 (1e-12) it needs no refinement, and its
    ## residual sum of squares is z'Wz - b'h unless that cancels (below
    ## 1e-6 of z'Wz). Then no pass over the rows is made. The rule is the
    ## same in memory and remotely: what decides is the design.
    rf <- NULL
    if (nofe && isTRUE(opts$refine_auto) && (!length(kp) || xf_kappa2(pc$R) <= 1e4)) {
        zz <- M[[px + 1L, px + 1L]]
        rss_m <- zz - sum(b0[kp] * M[kp, px + 1L])
        if (!resid_final || isTRUE(rss_m > 1e-6 * zz))
            rf <- list(b = b0, fe = list(), r = list(rss = if (resid_final) rss_m else NA_real_, we = NULL),
                       info = "moments")
    }
    ## (then the explained sum of squares is that of the moments too: b'h,
    ## around the weighted mean of the fitted values with an intercept)
    mss <- NULL
    if (!is.null(rf) && resid_final) {
        bh <- sum(b0[kp] * M[kp, px + 1L])
        ic <- match("(Intercept)", colnames(x)[xcols])
        mss <- if (is.na(ic)) bh else if (ic %in% kp) bh - sum(b0[kp] * M[ic, kp])^2 / M[[ic, ic]]
    }
    if (is.null(rf)) rf <- xf_fe_refine(x, cols, A, xcols, pc, b0, A$effects(b0), opts, resid_final)
    b <- rep(NA_real_, px)
    b[kp] <- rf$b[kp]
    bread <- matrix(NA_real_, px, px)
    if (length(kp)) bread[kp, kp] <- chol2inv(pc$R)
    ## without FE, a basis of the null space of a rank deficient design, for
    ## the predictions that are not estimable: an aliased column less its
    ## projection on the kept ones
    al <- setdiff(xi, kp)
    nullspace <- NULL
    if (nofe && length(al)) {
        nullspace <- matrix(0, px, length(al))
        nullspace[cbind(al, seq_along(al))] <- 1
        if (length(kp))
            nullspace[kp, ] <- -backsolve(pc$R, backsolve(pc$R, mo$M[kp, al, drop = FALSE], transpose = TRUE))
    }
    dof <- xf_fe_dof(A$G, pj$info)
    ## (an operator in the database gives the values as tables: read now,
    ## with the levels, unless they are to stay there: `fe_read`, and
    ## xf_fe_values())
    vals <- if (is.null(A$tables)) list(fe = rf$fe)
            else if (fe_read) xf_fe_values(A$tables(rf$b, rf$fe))
            else list(fe = A$tables(rf$b, rf$fe))
    out <- list(b = b, kp = kp, xcols = xcols, bread = bread, rss = rf$r$rss, fe = vals$fe, levels = vals$levels,
                rank = length(kp), G = A$G, fe_dof = dof$fe_dof, fe_dof_exact = dof$fe_dof_exact,
                df.residual = n - length(kp) - dof$fe_dof, nobs = n, tss = mo$tss, yty = mo$M[[px + 1L, px + 1L]],
                mss = mss, nullspace = nullspace,
                tss_within = max(M[px + 1L, px + 1L], 0), info = c(pj$info, list(resid_pass = rf$info)),
                we = rf$r$we, absorb = A)
    out
}

## kappa^2 of the columns of a triangular factor scaled to unit norm (an
## estimate, from rcond()).
xf_kappa2 <- function(R) {
    k <- ncol(R)
    (1 / rcond(R / rep(sqrt(colSums(R^2)), each = k), triangular = TRUE))^2
}

## The suspect band of the pivoted Cholesky of a fit with FE (pivoted_chol()):
## the residual variance d of a column after the FE and the earlier kept
## columns comes from the aggregates, X'WX - S'K^-S, accurate only to about
## c eps diag(X'WX). A column with |d - tol * scale| <= c eps diag(X'WX)
## cannot be judged from them: its d is computed again from the data, the
## sum of w e^2 of its residual e = x_j - X_K c - F f (c from the factor of
## the columns K kept before it, f = Gamma_j - Gamma_K c), one pass over
## the rows per suspect (xf_c_fe_resid()). That residual is not refined, but
## the error of c and f from the aggregates changes its sum of squares only
## to second order, far below the band.
##
## c = 1e4 (c eps ~ 2.2e-12): the aggregates are one-pass sums (rounding of
## order eps each), their difference cancels (absolute error of order eps
## diag(X'WX)), and with conjugate gradients K^-S is accurate only to the
## stopping rule, a normwise backward error of 1e-12 (~4500 eps), which
## enters S'K^-S at that order relative to diag(X'WX); c covers that with a
## margin of 2. With centered columns and tol = 1e-10, a column is a
## suspect only when its residual variance is within about 2% of the
## threshold: rare, so the extra passes cost nothing in general. Without
## a positive scale a column is never taken, nor a suspect.
## Returns list(band (lo, hi), recheck) for xf_fe_pivchol().
xf_fe_suspects <- function(x, cols, A, xcols, M, scale, dxx, tol) {
    width <- 1e4 * .Machine$double.eps * abs(dxx)
    ok <- is.finite(scale) & scale > 0 & is.finite(width)
    thr <- tol * scale
    band <- list(lo = ifelse(ok, thr - width, Inf), hi = ifelse(ok, thr + width, -Inf))
    px <- length(xcols)
    recheck <- function(ch, sus) {
        acc <- ch$pivot[seq_len(ch$rank)]
        d <- vapply(sus, function(j) {
            K <- acc[acc < j]
            a <- length(K)
            Ra <- ch$R[seq_len(a), seq_len(a), drop = FALSE]
            bk <- numeric(px)
            if (a) bk[K] <- backsolve(Ra, backsolve(Ra, M[K, j], transpose = TRUE))
            ## e = x_j - X_K c - F f
            A$resid(bk, A$effects(bk, j), resp = j, sums = FALSE)$rss
        }, 0)
        list(dres = d, taken = is.finite(d) & d > 0 & d > thr[sus])
    }
    list(band = band, recheck = recheck)
}

## The moments of the design x of a fit with FE (xtx::design_moments()):
## those of its response z and weights w (`cols`, w NULL for none) on all
## its columns and, with FE, the total sum of squares of z around its
## weighted mean (remotely one more scan: fits without FE take their sums
## of squares from the moments).
xf_fe_design_moments <- function(x, cols) {
    nofe <- !length(cols$codes) && !length(cols$keys)
    design_moments(x, cols$z, cols$w, NROW(x), centered = !nofe)
}

## The moments of a fit with FE: M = [X z]'W[X z] on the columns xcols of
## x, from those of xf_fe_design_moments() (`mo`), and the total sum of
## squares `tss`.
xf_fe_moments <- function(mo, xcols) {
    xtx <- unname(mo$xtx)
    xty <- unname(mo$xty)[, 1L]
    if (!all(is.finite(xtx)) || !all(is.finite(xty))) stop("NA/NaN/Inf in 'x'", call. = FALSE)
    XtX <- xtx[xcols, xcols, drop = FALSE]
    Xty <- xty[xcols]
    list(M = rbind(cbind(XtX, Xty), c(Xty, mo$yty)), tss = mo$tss)
}

## Iterative refinement of a fit with FE: the normal
## equations X'M e = 0 from residuals computed row by row correct the
## rounding of the one-pass aggregates. b, fe: the solution from the
## aggregates (b zero for aliased columns), pc its pivoted factor, A the
## absorption operator. Stopping rule: opts$refine steps; with fe_refine =
## "auto", the pass over the rows after the last step is skipped when the
## step's correction is negligible (xf_fe_negligible()), and the residuals
## of the last pass stand for those after the step. Returns list(b, fe, r
## (the residuals; with resid_final = FALSE, after at least one step, rss
## NA and no `we`), info).
xf_fe_refine <- function(x, cols, A, xcols, pc, b, fe, opts, resid_final) {
    kp <- pc$keep
    resid <- function(s) A$resid(s$b, s$fe)
    correct <- function(s, r) {
        ## (its right-hand side is at rounding level: the solver floors its
        ## norm at that of the first solve with the system, see
        ## xf_fe_solve())
        Ae <- A$correct(r$Be)
        b <- s$b
        delta <- numeric(0)
        if (length(kp)) {
            g <- A$cross(r$xte, Ae)
            delta <- backsolve(pc$R, backsolve(pc$R, g[kp], transpose = TRUE))
            b[kp] <- b[kp] + delta
        }
        list(sol = list(b = b, fe = A$update(s$fe, Ae, kp, delta)), Ae = Ae, delta = delta)
    }
    sol <- list(b = b, fe = fe)
    r <- NULL
    skip <- FALSE
    for (it in seq_len(opts$refine)) {
        r <- resid(sol)
        step <- correct(sol, r)
        sol <- step$sol
        skip <- it == opts$refine && isTRUE(opts$refine_auto) && xf_fe_negligible(r, step$Ae, step$delta, pc$R)
    }
    if (!skip) r <- if (resid_final || opts$refine == 0L) resid(sol) else list(rss = NA_real_, we = NULL)
    list(b = sol$b, fe = sol$fe, r = r, info = if (skip) "skipped" else "done")
}

## Degrees of freedom of the FE (fixest: K.fixef = "nonnested", K.exact =
## FALSE), and the exact rank of K (fixest's K.exact = TRUE): with two FE,
## one level per connected component is redundant; with more, the count is
## exact when the reduced system was factored (a pivoted dense Cholesky,
## which gives its rank: when that factorization is the cheapest solver,
## xf_fe_reduced()) or has no level left to solve for; otherwise NA: the
## rank of a system solved by conjugate gradients is not known, and
## factoring it for the count alone would cost more than the fit.
## info: the solver details of the absorption.
xf_fe_dof <- function(G, info) {
    nfe <- length(G)
    if (nfe == 0L) return(list(fe_dof = 0L, fe_dof_exact = 0L))
    exact <- if (nfe == 1L) {
        G
    } else if (nfe == 2L || info$solver %in% c("dense", "none")) {
        max(G) + info$m
    } else {
        NA_integer_
    }
    list(fe_dof = sum(G) - (nfe - 1L), fe_dof_exact = exact)
}

## Is the correction of a refinement step negligible for the residuals,
## so that the pass over the rows that recomputes them can be skipped?
## The step moves the residuals e by d = F Ae + X delta (Ae = K^- F'We,
## delta the change of b, `Rc` the Cholesky factor of X'MX on the kept
## columns), which lowers sum(w e^2) by Be'Ae + delta' X'MX delta to first
## order (Be = F'We: e is orthogonal to the columns of [X F] at the
## solution) and changes e by about the square root of that, relative to
## the residuals. Negligible: that decrease is below 1e-20 times the
## residual sum of squares (residuals, hence sigma and the clustered
## scores, accurate to 1e-10, the rss to 1e-20); otherwise (ill
## conditioned or near collinear systems, uncentered variables, which the
## step corrects) the residuals are recomputed. The coefficients and FE
## values are those of the step either way.
## (The pass saved: on DuckDB a scan of the rows joined to the FE values,
## 4 to 12% of a fit, 0.03 to 0.1 s at 1e6 rows and 0.7 to 1.1 s at 1e7,
## with ten regressors; in memory 0.02 s at 1e6 rows, within the noise of
## the timings.)
xf_fe_negligible <- function(r, Ae, delta, Rc) {
    if (!is.finite(r$rss) || !(r$rss > 0)) return(FALSE)
    q <- sum(vapply(seq_along(Ae), function(k) sum(r$Be[[k]] * Ae[[k]][, 1L]), 0))
    if (length(delta)) q <- q + sum(drop(Rc %*% delta)^2)
    is.finite(q) && abs(q) <= 1e-20 * r$rss
}

## X beta plus the FE values of the rows' levels, as a column (codes: per
## FE, integer codes, or, with `levels`, key columns matched to levels).
## With beta a p x k matrix and each fe[[k]] a G_k x k matrix, k columns.
xf_fe_fitted <- function(x, beta, fe, codes) {
    xf_c_fe_add(xf_mult(x, beta), fe, codes)
}

## Map a fit of xf_fe_core() on the centered design X~ = X T (`center`: the
## result of xtx::design_center()) back to X: b = T b~ (but the intercept
## column, absorbed by the FE, which take the constant t0'b~), bread and
## vcov_cluster T V T'. NULL when the aliased columns do not allow it (a
## kept column of X~ uses an aliased column of X): then fit the design
## itself.
xf_fe_uncenter <- function(est, center) {
    Tm <- center$T
    icol <- which(colnames(center$x) == "(Intercept)")
    xc <- est$xcols
    Tx <- Tm[xc, xc, drop = FALSE]
    kp <- est$kp
    al <- setdiff(seq_along(xc), kp)
    if (length(al) && length(kp) && any(Tx[al, kp] != 0)) return(NULL)
    bt <- est$b
    bt[is.na(bt)] <- 0
    b <- drop(Tx %*% bt)
    b[al] <- NA_real_
    est$b <- b
    if (!is.null(est$nullspace)) est$nullspace <- Tx %*% est$nullspace
    if (length(kp)) {
        Tk <- Tx[kp, kp, drop = FALSE]
        est$bread[kp, kp] <- Tk %*% est$bread[kp, kp, drop = FALSE] %*% t(Tk)
        if (!is.null(est$vcov_cluster))
            est$vcov_cluster[kp, kp] <- Tk %*% est$vcov_cluster[kp, kp, drop = FALSE] %*% t(Tk)
    }
    ## X~ b~ = X b + (t0'b~) 1: the constant goes to the first FE
    if (length(icol) && length(est$fe)) {
        const <- sum(Tm[icol, xc] * bt)
        est$fe[[1L]] <- if (is.numeric(est$fe[[1L]])) est$fe[[1L]] + const else xf_fe_table_shift(est$fe[[1L]], const)
    }
    est
}

## The rows of a fit with fixed effects (FE) on data in memory, and the FE
## coded on them (remote data: xf_fe_rows_db(), absorb_db.R, which drops the
## same rows in the database). Rows with a missing or
## non-finite response or weight, a zero weight, or a missing FE or cluster
## value are dropped; then, iteratively until none is left, rows in a level
## of some FE that the FE fit perfectly: levels with one row (singletons),
## and levels whose response is all 0 or all 1, whose FE would be infinite
## in a GLM (fixest's `fixef.rm`).
##
## `problem`: the input stage of the fit (xf_problem() with `fe`): its
## design `x`, the columns of its rows `cols` (the response, the weights `w`
## and the others, which all follow the rows kept; elements that are not
## columns of the rows, such as flags, are returned as they are), rows
## `rows` and FE and cluster keys `keys`. `finite`: the column whose rows
## must be finite, when it is not the response `y` (a linear model with an
## offset: the response less the offset). `fixef.rm`: as parsed by
## xf_fe_rm_arg().
## `bounds` (GLMs): whether levels with an all-0 or all-1 response have an
## infinite FE (xf_fe_bounds()).
##
## Returns a list: `x` (the design of the rows kept), `cols` (those of the
## problem on these rows, with `codes`, the FE groupings, one per FE, and
## `cl`, the cluster grouping or NULL), `levels` (per FE, a data frame of
## the levels in code order), `nsingle` and `nperfect` (the rows dropped as
## singletons and as perfectly fit), `rows` (the rows of the model frame
## kept) and `frame` (the model frame of those rows). `g$G` is the number
## of levels of grouping `g`.
xf_fe_rows <- function(problem, fixef.rm, bounds = list(), finite = NULL) {
    singletons <- fixef.rm %in% c("singleton", "perfect_fit")
    zero <- isTRUE(bounds$zero) && fixef.rm %in% c("infinite_coef", "perfect_fit")
    one <- isTRUE(bounds$one) && fixef.rm %in% c("infinite_coef", "perfect_fit")
    clv <- problem$cluster
    fe_names <- names(problem$keys$fe)
    x <- problem$x
    cols <- problem$cols
    ## the columns of the rows
    rc <- Filter(Negate(is.null), cols[intersect(xf_row_columns, names(cols))])
    z <- rc$y
    w <- rc$w
    rows <- problem$rows
    keys <- problem$keys$fe
    clkey <- problem$keys$cl
    ## keep the rows where `keep` is TRUE (never missing: the logical columns
    ## are NA-safe); `nd`: how many are dropped
    restrict <- function(keep, nd = xf_sums(!keep)) {
        if (nd == 0) return(0)
        s <- design_subset(x, keep, list(rc = rc, rows = rows, keys = keys, clkey = clkey))
        rc <<- s$cols$rc
        z <<- rc$y
        rows <<- s$cols$rows
        keys <<- s$cols$keys
        clkey <<- s$cols$clkey
        x <<- s$x
        if (NROW(x) == 0) stop("0 (non-NA) cases", call. = FALSE)
        nd
    }
    if (NROW(x) == 0) stop("0 (non-NA) cases", call. = FALSE)
    keep <- is.finite(finite %||% z)
    if (!is.null(w)) keep <- keep & is.finite(w) & w != 0
    for (k in c(keys, list(clkey))) if (!is.null(k)) keep <- keep & xf_key_complete(k)
    ## one pass: the negative weights, an error (is.finite() is never NA: the
    ## sum counts them), and the rows to drop
    s <- xf_sums(if (is.null(w)) 0 else is.finite(w) & w < 0, !keep)
    if (s[1L] > 0) stop(xf_weights_msg, call. = FALSE)
    restrict(keep, s[2L])
    rm_single <- singletons
    rm0 <- zero
    rm1 <- one
    nsingle <- nperfect <- 0
    repeat {
        cds <- unname(lapply(keys, key_codes))
        if (!rm_single && !rm0 && !rm1) break
        ## per level: rows, rows with a response not 0, not 1 (without
        ## bounds, the rows per level: no columns to form; they come with
        ## the codes, xtx_fe_code(), or are counted from them)
        if (!rm0 && !rm1) {
            cnt <- lapply(cds, function(cd) {
                m <- xf_p_groupcount(cd$codes, cd$n)
                matrix(m, length(m), 3L)
            })
        } else {
            one <- col_const(z, 1)
            counted <- cbind(one, if (rm0) xf_count(z != 0) else one, if (rm1) xf_count(z != 1) else one,
                             deparse.level = 0)
            cnt <- lapply(cds, function(cd) group_sums(counted, cd$codes))
        }
        ## per level, once: perfectly fit (counted as such when it is also
        ## a singleton), or a singleton
        masks <- lapply(cnt, function(m) {
            pf_k <- (rm0 & m[, 2L] == 0) | (rm1 & m[, 3L] == 0)
            cbind(pf_k, rm_single & m[, 1L] == 1 & !pf_k)
        })
        ## no level to drop (no lookup of the rows' levels)
        if (!any(vapply(masks, any, NA))) break
        single <- perfect <- NULL
        for (k in seq_along(keys)) {
            ## (the flags of the rows' levels)
            cd <- cds[[k]]$codes$codes
            p1 <- masks[[k]][, 1L][cd]
            s1 <- masks[[k]][, 2L][cd]
            perfect <- if (is.null(perfect)) p1 else perfect | p1
            single <- if (is.null(single)) s1 else single | s1
        }
        drop <- perfect | single
        s <- xf_sums(xf_count(perfect), xf_count(drop))
        nd <- restrict(!drop)
        if (nd == 0) break
        nperfect <- nperfect + s[1L]
        nsingle <- nsingle + (s[2L] - s[1L])
    }
    cl <- NULL
    if (!is.null(clv)) {
        m <- match(clv, fe_names)
        if (is.na(m)) {
            cl <- key_codes(clkey)$codes
        } else {
            cl <- cds[[m]]$codes
        }
        if (cl$G < 2L) stop("Clustered standard errors need at least two clusters.", call. = FALSE)
    }
    ## (the design and its columns combine as they are: nothing to align)
    cols[names(rc)] <- rc
    cols$codes <- lapply(cds, `[[`, "codes")
    cols["cl"] <- list(cl)
    list(x = x, cols = cols, levels = lapply(cds, `[[`, "levels"), nsingle = as.integer(nsingle),
         nperfect = as.integer(nperfect), rows = rows, frame = x$vars)
}

## The names, in the `cols` of a problem, of the columns of its rows: the
## response `y`, the weights `w`, the offset `off` and, for a GLM, the
## trials `n`, the two columns `a` and `b` of a two-column response and the
## response as given `y0`.
xf_row_columns <- c("y", "w", "off", "n", "a", "b", "y0")


## TRUE on the rows where no variable of a key (xtx::design_key()) is
## missing: in memory a data frame (complete.cases()); remotely a column
## with one SQL column per variable, of any type, whose is.na() is taken
## variable by variable.
xf_key_complete <- function(key) {
    if (!xf_is_column(key)) return(if (anyNA(key)) stats::complete.cases(key) else rep(TRUE, NROW(key)))
    na <- is.na(key)
    ok <- !na[, 1L]
    for (j in seq_len(ncol(na))[-1L]) ok <- ok & !na[, j]
    ok
}
