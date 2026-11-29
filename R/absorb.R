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
## (xf_fe_core()) runs on data in memory (C kernels: one pass for all
## grouped sums and the small crosstabs, xtx_fe_struct_gsum() in src/fe.c of xtx,
## and one for the crosstabs of the largest FE with the others,
## xtx_fe_crosstabs(); on several threads with design_threads()) and on
## remote data: one code path, see xf_fe_core(). The sums come through an
## absorption operator (xf_absorb()); for linear models on remote data it
## is xf_absorb_db() (absorb_db.R), which keeps the largest FE in the
## database, and for GLMs the remote methods of the same primitives.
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
## pairwise graphs, such as firms assigned round robin over years); the
## solver then drops a further level (xf_fe_solve()).
##
## R is solved densely when small (at most 1000 levels: beyond, the dense
## factorization costs more than conjugate gradients), by a pivoted
## Cholesky factorization that sets the levels of pivots at rounding level
## to zero (and gives the rank of the FE), otherwise by
## conjugate gradients, on R formed or applied without forming it:
##
## * Formed (xf_fe_schur() in src/fe_solver.c, the lower triangle by Gustavson's
##   product): when R is sparse (low mobility between the levels of the
##   other FE, as on worker x firm panels where workers rarely change
##   firms), preconditioned by the incomplete Cholesky factor IC(0) of R
##   (two FE) or of its block diagonal (three or more: block Jacobi over
##   the FEs, each block a Laplacian). On such panels Jacobi needs hundreds
##   of iterations where IC(0) needs about ten.
## * Matrix-free: when forming R would cost more than applying it (high
##   mobility: R near dense), R v = A v - N_1' D_1^-1 (N_1 v), two passes
##   over the sparse crosstab N_1 per product, preconditioned by the
##   diagonal of R (computed without forming R); there it converges in
##   about 15 iterations. Forming gives up as soon as R has more nonzeros
##   than N_1 or the cost of IC(0) (the sum of the squared column counts
##   of R) exceeds form_max (option xtx.fe_form_max, default 25,
##   calibrated on worker x firm panels: the two paths take the same time
##   near 20 to 40) times nnz(N_1); a probe of 64 columns estimates both
##   first, so that giving up is cheap.
##
## The stopping rule is a normwise backward error below 1e-12 (see
## xf_fe_pcg() in src/fe_solver.c), with the norm of the right-hand side floored
## at that of the first solve of the system (a refinement step's right-hand
## side is at rounding level), and a warm start (Z0) is accepted, for
## sequences of nearby systems (the steps of a GLM).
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
## xtx_c_codes() grouping of the clusters). `warm`: NULL, or an environment
## that keeps the solution of the reduced system from one call to the next
## (the weighted least squares steps of a GLM, whose solutions change
## little: a warm start for the solver of the reduced system) and the
## numbers of iterations. With resid_final = FALSE, the residuals after the
## last refinement are not computed (no rss, `we`; for the steps of a GLM,
## which need them only for the last step: see xf_fe_glm_estimate()).
## The fit keeps its absorption operator (`absorb`), for the cluster scores
## (xf_fe_cluster()).
##
## Steps: project (the moments, the FE absorbed) -> pivoted Cholesky ->
## solve -> refine (from the residuals) -> degrees of freedom.

## The settings of the FE solver. The defaults are what a fit uses; the
## options are hooks for the tests, which force each path in turn, and are
## not documented:
##  * solver: "auto" (dense up to dense_max levels, else conjugate
##    gradients), "dense" or "pcg";
##  * precond: "auto" (incomplete Cholesky when the reduced system is
##    formed, Jacobi when it is applied without being formed), "jacobi", or
##    "ichol" (which always forms it);
##  * form_max: when to form the reduced system (0 never, Inf always);
##  * refine: refinement steps: "auto" (one step, whose final pass over the
##    residuals is skipped when its correction is negligible) or a count of
##    steps, each followed by that pass;
##  * center: fit on the design with numeric variables centered, when that
##    is an exact transform (xtx::design_center()).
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
         dense_max = 1000L, center = isTRUE(center))
}

## The columns of a design that a fit estimates: with FE all but the
## intercept, which the FE absorb; without, all of them.
xf_xcols <- function(x, fe = TRUE) {
    if (!fe) return(seq_len(ncol(x)))
    setdiff(seq_len(ncol(x)), which(colnames(x) == "(Intercept)"))
}

## Component of each level of b in the bipartite graph of t(N_ab).
xf_fe_components <- function(Nt) {
    i <- rep.int(seq_len(ncol(Nt)) - 1L, diff(Nt@p))
    .Call(C_xf_fe_components, i, Nt@i, ncol(Nt), nrow(Nt))
}

## Conjugate gradients for R Z = B, preconditioned by IC(0) of the block
## diagonal of R (blocks: the FEs; the whole of R with two FE), or by its
## diagonal when IC(0) breaks down or with precond = "jacobi". R: a sparse
## symmetric matrix (formed), or a "xtx_fe_op" (R = A - N diag(d) N',
## applied without being formed, the rows of N mapped to those of R by
## `map`: Jacobi only). Z0: a starting value (a warm
## start; dropped for columns where it is worse than zero) or NULL. bmin: a
## floor for the norm of the right-hand sides in the stopping rule. The
## preconditioner is built once per `cache`. nthreads: threads for the
## products and sums of the recursion (identical results for a given
## number; one thread is the single-threaded code; small systems run on one
## thread; a negative count -T forces T threads, for the tests).
xf_fe_pcg <- function(R, B, tol, maxit, block, precond = "jacobi", cache = new.env(), Z0 = NULL,
                      bmin = 0, nthreads = design_threads()) {
    if (is.null(cache$A)) {
        if (inherits(R, "xtx_fe_op")) {
            cache$A <- R$A
            cache$N <- R$N
            cache$map <- R$map
            cache$d <- R$d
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
    if (!is.null(Z0)) {
        Z0 <- as.matrix(Z0)
        storage.mode(Z0) <- "double"
        if (!identical(dim(Z0), dim(B))) Z0 <- NULL
    }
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
                if (!is.null(N)) N@x, cache$map, cache$d, L$p, L$i, L$x, B, Z0,
                as.double(bmin), as.double(tol), as.integer(maxit), as.integer(nthreads), xf_pcg_block())
    resid <- rs[[3L]]
    ## (nullv: on a breakdown, a direction close to a null vector of R)
    list(x = rs[[1L]], iter = rs[[2L]], resid = resid, converged = resid <= tol,
         nullv = rs[[4L]], precond = cache$precond)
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
## right-hand side). R: a sparse matrix, or a "xtx_fe_op" (not formed: by
## conjugate gradients with the Jacobi preconditioner). Z0: a starting
## value for conjugate gradients (a warm start: the solution of a nearby
## system), or NULL. bmin: a floor for the norm of the right-hand sides in
## the stopping rule of conjugate gradients; by default the largest norm of
## the right-hand sides solved before with the same `cache` (a refinement
## step's right-hand side is at rounding level: its solution is needed to
## the accuracy of the first solve, not to tol relative to itself).
## Returns Z and solver details.
xf_fe_solve <- function(R, B, opts, block, cache = new.env(), dense_max = opts$dense_max %||% 1000L,
                        Z0 = NULL, bmin = NULL) {
    m <- if (inherits(R, "xtx_fe_op")) R$m else nrow(R)
    if (m == 0L) return(list(z = B, solver = "none"))
    solver <- opts$solver
    if (solver == "auto") solver <- if (m <= dense_max) "dense" else "pcg"
    if (inherits(R, "xtx_fe_op")) solver <- "pcg"
    if (solver == "dense") {
        ## pivoted Cholesky: R can be singular with three or more FE (FE
        ## collinear beyond the references removed); the levels of pivots
        ## below rounding are set to zero too (a valid normalization)
        M <- as.matrix(R)
        ch <- tryCatch(suppressWarnings(chol(M, pivot = TRUE, tol = 1e-11 * max(diag(M)))),
                       error = function(e) NULL)
        if (!is.null(ch)) {
            rk <- attr(ch, "rank")
            pv <- attr(ch, "pivot")[seq_len(rk)]
            Rk <- ch[seq_len(rk), seq_len(rk), drop = FALSE]
            z <- matrix(0, m, ncol(B))
            z[pv, ] <- backsolve(Rk, backsolve(Rk, B[pv, , drop = FALSE], transpose = TRUE))
            if (all(is.finite(z))) return(list(z = z, solver = "dense", rank = rk))
        }
        solver <- "pcg"
    }
    precond <- opts$precond
    if (precond == "auto") precond <- if (inherits(R, "xtx_fe_op")) "jacobi" else "ichol"
    ## R singular (FE collinear beyond the references removed: with three
    ## or more FE, the components of the pairwise graphs do not find every
    ## redundant level): conjugate gradients break down once rounding
    ## excites the null direction. The level with the largest entry of the
    ## direction of the breakdown (close to a null vector) is then set to
    ## zero too, a valid normalization, and the system solved again; the
    ## levels dropped are kept in the cache for later solves.
    if (is.null(bmin)) bmin <- cache$bnorm %||% 0
    cache$bnorm <- max(cache$bnorm, sqrt(colSums(B^2)))
    drop <- cache$drop
    repeat {
        if (is.null(cache$pc)) cache$pc <- new.env(parent = emptyenv())
        use <- if (length(drop)) seq_len(m)[-drop] else seq_len(m)
        sol <- xf_fe_pcg(xf_fe_sub(R, use), B[use, , drop = FALSE], opts$pcg_tol, opts$pcg_maxit,
                         block[use], precond, cache$pc,
                         Z0 = if (!is.null(Z0) && nrow(Z0) == m) Z0[use, , drop = FALSE], bmin = bmin)
        if (sol$converged || is.null(sol$nullv) || length(drop) >= 20L) break
        drop <- sort(c(drop, use[which.max(abs(sol$nullv))]))
        cache$drop <- drop
        cache$pc <- NULL
    }
    if (!sol$converged)
        warning(sprintf("Conjugate gradients did not converge in %d iterations (relative residual %.2g).",
                        sol$iter, sol$resid), call. = FALSE)
    z <- matrix(0, m, ncol(B))
    z[use, ] <- sol$x
    list(z = z, solver = "pcg", precond = sol$precond, iter = sol$iter, resid = sol$resid,
         ndrop = length(drop))
}

## The rows and columns `use` of the reduced system (a sparse matrix or a
## "xtx_fe_op").
xf_fe_sub <- function(R, use) {
    m <- if (inherits(R, "xtx_fe_op")) R$m else nrow(R)
    if (length(use) == m) return(R)
    if (!inherits(R, "xtx_fe_op")) return(R[use, use, drop = FALSE])
    R$A <- R$A[use, use, drop = FALSE]
    mp <- match(R$map + 1L, use) - 1L
    mp[is.na(mp)] <- -1L
    R$map <- mp
    R$m <- length(use)
    R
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
## R = A - N_1' D_1^-1 N_1 with A = blockdiag(n_k) + offdiag(N_kl) is formed
## (xf_fe_schur(), lower triangle) unless forming it would cost more than
## applying it: forming gives up as soon as R has more nonzeros than N_1
## (min(form_max, 1) times), or the cost of its IC(0) factor (the sum of
## its squared column counts) exceeds form_max times nnz(N_1). R is then
## applied matrix-free (a "xtx_fe_op"), two passes over N_1 per product.
## R is always formed for the dense solver (m <= dense_max) and for
## precond = "ichol".
xf_fe_system <- function(G, nk, crosstab, opts) {
    nfe <- length(G)
    o <- order(G, decreasing = TRUE)
    sys <- list(nfe = nfe, f1 = o[1L], D1 = nk[[o[1L]]], rest = o[-1L], opts = opts)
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
    sys$R <- xf_fe_reduced(A, N, map, 1 / sys$D1, mk, opts)
    sys$keep <- keep
    sys$cache <- new.env(parent = emptyenv()) # the preconditioner, built once
    sys$block <- rep(seq_along(rest), sys$Gr)[keep]
    sys$m <- m
    formed <- !inherits(sys$R, "xtx_fe_op")
    sys$info <- list(m = mk, nnz_R = if (formed) length(sys$R@x) else NA_integer_,
                     nnz_N = length(N@x), formed = formed, ncomp = ncomp)
    sys
}

## The reduced system R = A - N diag(d) N' on the mk levels kept (A: lower
## triangle on those levels; N: the crosstab, its rows mapped to those of R
## by `map`, -1 for a reference): formed (a dsCMatrix, xf_fe_schur()) or
## not (a "xtx_fe_op"), by the rule of xf_fe_system(). Shared by the fits in
## memory and on remote data (absorb_db.R).
xf_fe_reduced <- function(A, N, map, d, mk, opts) {
    nnzN <- max(length(N@x), mk)
    form <- opts$solver == "dense" || opts$precond == "ichol" ||
        (opts$solver == "auto" && mk <= (opts$dense_max %||% 1000L))
    fm <- if (form) Inf else opts$form_max %||% 25
    S <- .Call(C_xf_fe_schur, A@p, A@i, A@x, N@p, N@i, N@x, map, d,
               as.double(if (is.finite(fm)) min(fm, 1) * nnzN else Inf), as.double(fm * nnzN))
    if (is.null(S)) return(structure(list(A = A, N = N, map = map, d = d, m = mk), class = "xtx_fe_op"))
    xf_csc(S[[1L]], S[[2L]], S[[3L]], c(mk, mk), "dsCMatrix")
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
## matrices (grouped sums by FE). `Z0`: a starting value of the solution of
## the reduced system (`Z`, returned, of an earlier call: a warm start), or
## NULL.
xf_fe_apply <- function(sys, B, Z0 = NULL) {
    f1 <- sys$f1
    A1p <- B[[f1]] / sys$D1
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
    sol <- xf_fe_solve(sys$R, Brr[sys$keep, , drop = FALSE], sys$opts, sys$block, sys$cache, Z0 = Z0)
    Z <- matrix(0, sys$m, ncol(Brr))
    Z[sys$keep, ] <- sol$z
    Zk <- sol$z
    sol$z <- NULL
    Q <- Q + crossprod(Brr, Z)
    A[[f1]] <- (B[[f1]] - as.matrix(Matrix::crossprod(sys$Ntr, Z))) / sys$D1
    for (r in seq_along(rest)) A[[rest[r]]] <- Z[sys$off[r] + seq_len(sys$Gr[r]), , drop = FALSE]
    info <- c(sol, sys$info)
    ## (factored densely: m, the rank of the reduced system)
    if (!is.null(sol$rank)) info$m <- sol$rank
    info$rank <- NULL
    list(Q = Q, A = A, info = info, Z = Zk)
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
##   solve(B, warm)    K^- B (split by FE) and Q = B'K^-B, for B a list of
##                     G_k x q matrices (xf_fe_apply(); warm: a starting
##                     value of the reduced solve, the `Z` of an earlier
##                     call, or NULL)
##   project(M, warm)  the FWL moments M - Q of [X z] (M = [X z]'W[X z] on
##                     the columns xcols and z, B = F'W[X z]): list(M, info,
##                     Z); keeps Gamma = K^-B for the functions below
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
        return(list(G = G, solve = function(B, warm = NULL) list(A = list()),
                    project = function(M, warm = NULL) list(M = M, info = list(solver = "none", m = 0L)),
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
                    },
                    scores = function(we, cl) {
                        list(U = design_group_sums(x, list(cl), w = we)[[1L]]$S[, xcols, drop = FALSE], nested = logical(0))
                    }))
    }
    pairs <- xf_fe_pairs(G)
    ## (with the crosstabs of the FE system: one or two passes in memory)
    fs <- design_group_sums(x, codes, w, extra = z, pairs = pairs)
    nk <- lapply(fs$gs, `[[`, "n")
    if (any(vapply(nk, function(v) any(!(v > 0)), NA)))
        stop("internal error: a fixed-effect level without weight", call. = FALSE)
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
    solve <- function(B, warm = NULL) xf_fe_apply(sys, B, Z0 = warm)
    project <- function(M, warm = NULL) {
        ab <- solve(B, warm)
        Gam <<- ab$A
        list(M = M - ab$Q, info = ab$info, Z = ab$Z)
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

## The residuals of a design in memory (or of the remote operator that
## reads the levels, see xf_absorb()): e = r - X b - sum_k fe_k[code_k],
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
    ## (remotely the product and the lookups of the FE bind on the frame of
    ## z and w, at the sums of xf_c_fe_resid())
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
xf_fe_core <- function(x, cols, tol, opts, warm = NULL, resid_final = TRUE, fe_read = TRUE) {
    ## (the FE: codes, or keys when the largest FE stays in the database)
    nofe <- !length(cols$codes) && !length(cols$keys)
    xcols <- xf_xcols(x, !nofe)
    px <- length(xcols)
    xi <- seq_len(px)
    n <- NROW(x)
    mo <- xf_fe_moments(x, cols$z, cols$w, xcols, n, centered = !nofe)
    ## (remote data whose rows came without codes: the largest FE stays in
    ## the database, absorb_db.R)
    A <- if (!is.null(cols$keys)) xf_absorb_db(x, cols$z, cols$w, cols$keys, opts, xcols)
         else xf_absorb(x, cols$z, cols$w, cols$codes, opts, xcols)
    pj <- A$project(mo$M, warm = if (!is.null(warm)) warm$Z)
    if (!is.null(warm)) {
        warm$Z <- pj$Z
        warm$iter <- c(warm$iter, pj$info$iter %||% 0L)
    }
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

## The moments of a fit with FE: M = [X z]'W[X z] on the columns xcols of
## x and the response z (weights w, NULL for none; n rows), and, with
## `centered`, the total sum of squares of z around its weighted mean
## (remotely one more scan: fits without FE take their sums of squares from
## M).
xf_fe_moments <- function(x, z, w, xcols, n, centered = TRUE) {
    mo <- design_moments(x, z, w, n, centered = centered)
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
## which gives its rank); otherwise NA.
## info: the solver details of the absorption.
xf_fe_dof <- function(G, info) {
    nfe <- length(G)
    if (nfe == 0L) return(list(fe_dof = 0L, fe_dof_exact = 0L))
    exact <- if (nfe == 1L) {
        G
    } else if (nfe == 2L || identical(info$solver, "dense")) {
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

## The rows of a fit with fixed effects (FE), and the FE coded on them, with
## one code path for data in memory and remote data. Rows with a missing or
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
## singletons and as perfectly fit), `rows` (in memory, the rows of the
## model frame kept) and `frame` (in memory, the model frame of those rows;
## NULL remotely). `g$G` is the number of levels of grouping `g`.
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
        ## bounds, the rows per level: no columns to form; in memory they
        ## come with the codes, xtx_fe_code())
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
            lk <- xf_c_lookup_flags(masks[[k]], cds[[k]]$codes)
            p1 <- lk[[1L]]
            s1 <- lk[[2L]]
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
         nperfect = as.integer(nperfect), rows = rows, frame = if (!inherits(x, "xtx_remote")) x$vars)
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
