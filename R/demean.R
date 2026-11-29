## Demeaning: the columns of a matrix less their projection on the dummies
## of fixed effects (FE), E = X - F a with a = K^- F'WX, K = F'WF, by the
## solver of the fits with FE (absorb.R) instead of alternating projections.
##
## The fits never demean: they take X'MX from sums. But the solve of the FE
## system gives, for every column, the values a of its FE (xf_fe_apply()),
## so the demeaned columns cost passes over the rows, not iterations:
##
##  1. sums: B = F'WX for every FE (one pass, xf_demean_pass()), the weights
##     per level and the crosstabs of the FE (xtx::group_crosstab());
##  2. solve: a = K^- B (xf_fe_system(), xf_fe_apply(): the largest FE
##     eliminated, the others by a dense Cholesky factorization or
##     conjugate gradients, as xf_fe_reduced() decides);
##  3. demean: E = X - F a, and in the same pass r = F'WE.
##
## r would be zero in exact arithmetic. It is not: the sums of step 1 are
## rounded, and conjugate gradients stop at a backward error, which on a
## badly conditioned system (workers who rarely change firms) leaves a
## forward error many times larger. Since E - E* = F (a - a*) and F'WE* = 0
## (E*, a*: exact), r = K (a - a*): the error of a solves the same system,
## d = K^- r, and its size in the columns' own norm is known,
##
##   sum(w (E - E*)^2) = r' K^- r = r'd.
##
## That is the stopping rule (a measured error, not the size of the last
## step, as alternating projections have it), and d is the correction:
##
##  4. refine: d = K^- r, by the system and the factor or preconditioner of
##     step 2; a column is done when sqrt(r'd / sum(w)) <= tol times its
##     size (below); otherwise E <- E - F d, r = F'WE (one pass, in place),
##     and again. Each round is one pass and one solve; the error reported
##     is always the one measured on the columns returned.
##
## Two cases where r'd does not measure the error, both found without a
## constant to tune:
##
## * Sums at their rounding. The sum of w e over a level is rounded by
##   about eps sum(|w e|) <= eps sqrt(W sum(w e^2)) (Cauchy-Schwarz; W the
##   weight of the level), so the norm of all the sums of a column is at
##   its rounding below eps sqrt(K max W) times the root of its sum of
##   squares (K FE). Such sums measure only their rounding, and their
##   "correction" would add it to E: the column is done, and not solved
##   for (its right-hand side is set to zero). With eps for the rounding of
##   a sum, not the worst case (n - 1) eps, the bound is low: a column is
##   declared at rounding only when it surely is.
## * Columns that the FE absorb (E* = 0: a constant, a dummy of a level).
##   E is then all error, in the span of the dummies, and the error relative
##   to E is 1 whatever E is. The size a column is measured against is
##   max(rms(E), eps rms(X)): the rounding of the values of X is the
##   smallest change of X that means anything, so such a column is done
##   when its error is below tol times that rounding (one correction
##   typically divides it by about 1e-12 times the condition number).
##
## A correction divides the error by about the accuracy of a solve, down
## to the rounding of E, not of X: the corrections are subtracted from E,
## so the values of the FE are in effect held to more digits than a double
## (a column of 1e8 plus noise comes out accurate relative to the noise).
## The loop stops without convergence when `iter` corrections are spent or
## when a correction did not reduce the error of any column left (tol is
## then below what the solver reaches).
##
## Conjugate gradients on a singular system (FE assigned round robin)
## remove the part of a right-hand side outside the range of K
## (pcg_deflate() in src/fe_solver.c), so the refinement needs no special
## case for it. The solves of the refinement have no floor in the stopping
## rule of conjugate gradients (bmin = 0): the fits floor a correction at
## the norm of the first right-hand side, since they need it only to the
## accuracy of the first solve, while here each correction must be
## accurate relative to itself.

#' Demean variables on fixed effects
#'
#' `demean_xtx()` centers the columns of `X` on the fixed effects `f`: it
#' returns the residuals of the (weighted) least squares projection of each
#' column on the dummies of all the fixed effects, as [fixest::demean()]
#' does, by the direct solver of the fits with fixed effects of this
#' package instead of alternating projections. [demean_coded()] is the
#' same computation on fixed effects already coded as integers, without
#' checks of missing values, for other packages.
#'
#' **Method.** One pass over the rows sums the columns within the levels of
#' each fixed effect; the system of the fixed effects is solved for all the
#' columns at once (the largest fixed effect is eliminated, the others are
#' solved by a Cholesky factorization or by preconditioned conjugate
#' gradients, as in [lm_xtx()]); a second pass subtracts the values of the
#' fixed effects from the columns and, at the same time, sums the result
#' within levels. Those sums would be zero in exact arithmetic. They
#' measure the error left by rounding and by the solver: one more solve,
#' with the same factorization or preconditioner, turns them into the
#' size of the error and into its correction, subtracted in a further pass
#' when the error is above `tol` (and then measured again). The time
#' depends little on how the fixed effects are connected, where
#' alternating projections can take hundreds of iterations.
#'
#' **Accuracy.** `tol` bounds the error of the result, not the size of the
#' last step: a column is done when the root mean square of its measured
#' error is below `tol` times the root mean square of the demeaned column,
#' or when its sums within levels are zero up to rounding (there is then
#' nothing left to measure). A column that the fixed effects absorb (its
#' exact demeaned values are zero) is measured against the rounding of its
#' values instead. The corrections are subtracted from the demeaned values,
#' so the accuracy is relative to the demeaned column even when the column
#' is far from zero or its fixed effects are much larger than what is left.
#' In `fixest::demean()`, `tol` bounds the change of the fixed-effect
#' coefficients in the last iteration, which can be far from the error
#' when convergence is slow.
#'
#' **Differences with `fixest::demean()`.** Varying slopes (`slope.vars`,
#' `slope.flag`), a formula or a fitted model as `X`, and the settings of
#' the iterations (`fixef.algo`, `fixef.reorder`, `im_confident`) are not
#' supported. Rows with a zero weight are treated as missing (`fixest`
#' keeps them; [demean_coded()] keeps them too). No message reports the
#' rows removed. The number of threads is that of 'xtx' (option
#' `xtx.threads`). As in `fixest`, singletons are kept (their demeaned
#' values are zero).
#'
#' @param X A numeric vector or matrix, or a data frame or list of numeric
#'   vectors: the variables to demean.
#' @param f A vector, matrix, data frame or list: the fixed effects, one
#'   per column or element, with one value per row of `X`.
#' @param weights `NULL` or a numeric vector of non-negative weights, one
#'   per row.
#' @param tol The relative accuracy of the demeaned columns (see
#'   *Accuracy*).
#' @param iter The maximal number of correction passes. With `iter = 0`
#'   the columns are those of the first solve and their error is not
#'   measured (two passes over the rows and one solve; `tol` is not used).
#' @param na.rm Rows with a missing or non-finite value in `X`, a missing
#'   value in `f`, or a missing or zero weight are removed from the result
#'   (`TRUE`, the default) or kept as rows of `NA` (`FALSE`).
#' @param as.matrix Return a matrix (the default when `X` is a vector or a
#'   matrix), or an object like `X` (a data frame or a list).
#' @param ... Not used: an error, so that arguments of `fixest::demean()`
#'   that are not supported do not pass silently.
#' @return A matrix with one column per variable of `X`, with its names, or
#'   with `as.matrix = FALSE` a data frame (a list when `X` is a plain list).
#' @seealso [demean_coded()]
#' @examples
#' set.seed(1)
#' d <- data.frame(x = rnorm(200), y = rnorm(200),
#'                 firm = sample(20, 200, TRUE), year = sample(5, 200, TRUE))
#' E <- demean_xtx(d[c("x", "y")], d[c("firm", "year")], as.matrix = TRUE)
#' ## the residuals of the regressions on the dummies
#' all.equal(E[, "x"], unname(resid(lm(x ~ factor(firm) + factor(year), d))))
#' ## Frisch-Waugh-Lovell: the within estimator
#' coef(lm(E[, "y"] ~ 0 + E[, "x"]))
#' coef(lm_xtx(y ~ x | firm + year, d))
#' @export
demean_xtx <- function(X, f, weights = NULL, tol = 1e-10, iter = 10L, na.rm = TRUE,
                       as.matrix = is.atomic(X), ...) {
    if (...length()) {
        if (any(c("slope.vars", "slope.flag") %in% ...names()))
            stop("Varying slopes are not supported.", call. = FALSE)
        stop("Unknown arguments: ", paste(...names(), collapse = ", "), call. = FALSE)
    }
    as_matrix <- isTRUE(as.matrix)
    cls <- NULL
    ## xs: the inputs of the core, never bound into one matrix (a list of
    ## columns, or the matrix or vector itself)
    if (is.list(X) && !inherits(X, c("formula", "fixest"))) {
        cls <- oldClass(X) %||% character(0)
        X <- unclass(X)
        if (!length(X) || !all(vapply(X, function(v) is.numeric(v) && is.null(dim(v)), NA)) ||
            length(unique(lengths(X))) != 1L)
            stop("`X` must be a list of numeric vectors of the same length.", call. = FALSE)
        nms <- names(X)
        xs <- lapply(X, function(v) if (is.double(v)) v else as.double(v))
        names(xs) <- NULL
        n <- length(xs[[1L]])
    } else if (is.numeric(X) && length(dim(X)) <= 2L) {
        nms <- colnames(X)
        if (!is.double(X)) storage.mode(X) <- "double"
        n <- NROW(X)
        if (!is.null(dim(X)) && !is.matrix(X)) dim(X) <- c(n, 1L)
        xs <- list(X)
    } else {
        stop("`X` must be a numeric vector or matrix, or a data frame or list of numeric vectors ",
             "(formulas and fitted models are not supported).", call. = FALSE)
    }
    X <- NULL
    f <- if (is.list(f)) unclass(f) else if (is.matrix(f)) unclass(as.data.frame(f)) else list(f)
    if (!length(f) || any(lengths(f) != n))
        stop("`f` must hold fixed effects with one value per row of `X`.", call. = FALSE)
    if (!checkmate::test_numeric(weights, len = n, null.ok = TRUE))
        stop(sprintf("`weights` must be NULL or a numeric vector with one value per row of `X` (%d).", n),
             call. = FALSE)
    xf_check_tol_iter(tol, iter)
    ## the rows kept: NULL for all
    keep <- NULL
    drop <- function(bad) if (any(bad)) keep <<- if (is.null(keep)) !bad else keep & !bad
    for (v in f) if (anyNA(v)) drop(is.na(v))
    if (!is.null(weights)) {
        if (any(weights < 0, na.rm = TRUE)) stop(xf_weights_msg, call. = FALSE)
        drop(!is.finite(weights) | weights == 0)
        weights <- as.double(weights)
    }
    rows <- function(v) if (is.matrix(v)) v[keep, , drop = FALSE] else v[keep]
    run <- function() {
        if (!is.null(keep) && !any(keep)) stop("0 (non-NA) cases", call. = FALSE)
        cds <- lapply(f, function(v) {
            if (!is.null(keep)) v <- v[keep]
            key_codes(structure(list(v = v), class = "data.frame", row.names = .set_row_names(length(v))))
        })
        xf_demean(if (is.null(keep)) xs else lapply(xs, rows), lapply(cds, `[[`, "codes"),
                  if (is.null(keep)) weights else weights[keep], tol, iter, counts = lapply(cds, `[[`, "n"))
    }
    ## Non-finite values of X show in the sums of the first pass (NULL):
    ## their rows are then found and dropped, and the levels coded again.
    ## X without them is never scanned for them.
    res <- run()
    if (is.null(res)) {
        drop(Reduce(`|`, lapply(xs, function(v) !is.finite(if (is.matrix(v)) rowSums(v) else v))))
        res <- run()
    }
    if (is.null(res)) stop("The sums of squares of `X` overflow.", call. = FALSE)
    if (isFALSE(res$info$converged))
        warning(sprintf("The demeaning did not reach `tol` in %d passes (relative error %.2g).",
                        res$info$passes, max(res$info$error)), call. = FALSE)
    ## the result: a list of columns, or one matrix or vector (the column
    ## names of a matrix from the pass that wrote it)
    E <- res$x
    res <- NULL
    if (!is.null(keep) && !isTRUE(na.rm)) {
        E <- lapply(E, function(v) {
            out <- if (is.matrix(v)) matrix(NA_real_, n, ncol(v), dimnames = dimnames(v)) else rep(NA_real_, n)
            if (is.matrix(v)) out[keep, ] <- v else out[keep] <- v
            out
        })
    }
    if (is.null(cls)) {
        E <- E[[1L]]
        if (!is.matrix(E)) dim(E) <- c(length(E), 1L)
        if (as_matrix) return(E)
        E <- lapply(seq_len(ncol(E)), function(j) E[, j])
    } else if (as_matrix) {
        E <- do.call(cbind, E)
        colnames(E) <- nms
        return(E)
    }
    names(E) <- nms
    if (is.null(cls) || length(cls)) {
        attr(E, "row.names") <- .set_row_names(length(E[[1L]]))
        oldClass(E) <- cls %||% "data.frame"
    }
    E
}

#' Demean on fixed effects coded as integers (for packages)
#'
#' `demean_coded()` is the computation of [demean_xtx()] on fixed effects
#' already coded as integers, for packages that demean many times or have
#' coded their fixed effects already (as `fixest` has). It is a stable,
#' low-level contract: the fixed effects are not coded again, missing
#' values are not looked for, several inputs (a response and a matrix of
#' regressors, say) are demeaned together without being bound into one
#' matrix, and the result has a fixed form.
#'
#' The caller guarantees complete rows: `x` and `weights` must not hold
#' missing or infinite values (`demean_coded()` stops when the sums of
#' squares of the inputs are not finite, but does not say which rows), and
#' the codes must not be `NA` (an error). Rows with a zero weight are kept:
#' their demeaned values are their values less the fixed effects estimated
#' on the other rows, as in `fixest`. Every level `1..G_k` of every fixed
#' effect must have at least one row (with a positive weight): an error
#' otherwise.
#'
#' The checks are those that cost no more than a pass over the codes: the
#' lengths, the range of the codes (one pass in C over each fixed effect),
#' the sum of `counts`, and the sign of the weights.
#'
#' @param x The inputs: a double vector, a double matrix, or a list of
#'   double vectors and matrices, all with the same number of rows
#'   (integer inputs are converted, a copy).
#' @param codes A list of integer vectors, one per fixed effect, each with
#'   one code per row of `x`, in `1..G_k`. (One integer vector for one
#'   fixed effect.)
#' @param weights `NULL`, or a numeric vector of non-negative weights, one
#'   per row.
#' @param counts `NULL`, or a list with, for each fixed effect, the number
#'   of rows of each of its levels (a vector of length `G_k`, whose sum is
#'   the number of rows). When given, `G_k` is its length (else the largest
#'   code), and the rows per level are not counted again (unweighted only:
#'   with `weights`, the weights per level are summed whatever `counts`).
#' @param tol,iter As in [demean_xtx()].
#' @param nthreads `NULL` for the threads of 'xtx' (option `xtx.threads`),
#'   or a number of threads for this call, as in [xtx::design_threads()].
#' @return A list:
#'   * `x`: the demeaned inputs, in the shapes of `x` (a vector for a
#'     vector; a matrix, with the column names, for a matrix; a list, with
#'     the names, for a list);
#'   * `passes`: the passes over the rows (the sums, and each write of the
#'     demeaned values);
#'   * `solves`: the solves of the system of the fixed effects;
#'   * `converged`: `TRUE` when every column reached `tol` (`NA` with
#'     `iter = 0`);
#'   * `error`: for each column of the inputs, in order, the root mean
#'     square of its measured error relative to the root mean square of the
#'     demeaned column (or to the rounding of the column, when the fixed
#'     effects absorb it); 0 when its sums are at their rounding; `NA` with
#'     `iter = 0`.
#' @seealso [demean_xtx()]
#' @examples
#' set.seed(1)
#' n <- 1000
#' firm <- sample(50L, n, TRUE)
#' year <- sample(10L, n, TRUE)
#' y <- rnorm(n)
#' X <- cbind(a = rnorm(n), b = rnorm(n))
#' r <- demean_coded(list(y = y, X = X), list(firm, year))
#' str(r)
#' ## as demean_xtx()
#' all.equal(r$x$X, demean_xtx(X, list(firm, year)))
#' @export
demean_coded <- function(x, codes, weights = NULL, counts = NULL, tol = 1e-10, iter = 10L, nthreads = NULL) {
    if (is.object(x)) stop("`x` must be a double vector or matrix, or a list of them.", call. = FALSE)
    single <- !is.list(x)
    xs <- if (single) list(x) else x
    n <- NA_integer_
    for (b in seq_along(xs)) {
        v <- xs[[b]]
        if (!is.numeric(v) || length(dim(v)) > 2L || is.object(v))
            stop("`x` must be a double vector or matrix, or a list of them.", call. = FALSE)
        if (!is.double(v)) {
            storage.mode(v) <- "double"
            xs[b] <- list(v)
        }
        nb <- NROW(v)
        if (is.na(n)) n <- nb
        if (nb != n) stop("The inputs of `x` must have the same number of rows.", call. = FALSE)
    }
    if (!length(xs) || !(n > 0L)) stop("`x` must have rows.", call. = FALSE)
    if (!is.list(codes)) codes <- list(codes)
    K <- length(codes)
    if (!K || !all(vapply(codes, is.integer, NA)) || any(lengths(codes) != n))
        stop(sprintf("`codes` must be a list of integer vectors with one code per row of `x` (%d).", n),
             call. = FALSE)
    rg <- .Call(C_xf_codes_range, codes)
    if (!isTRUE(all(rg[1L, ] >= 1L))) stop("The codes must be in 1..G, without NA.", call. = FALSE)
    G <- rg[2L, ]
    if (!is.null(counts)) {
        if (!is.list(counts) || length(counts) != K || !all(vapply(counts, is.numeric, NA)))
            stop("`counts` must be NULL or a list of numeric vectors, one per fixed effect.", call. = FALSE)
        if (any(G > lengths(counts)))
            stop("The codes must be in 1..G, G the length of `counts`.", call. = FALSE)
        if (any(vapply(counts, sum, 0) != n))
            stop(sprintf("The counts of each fixed effect must sum to the number of rows (%d).", n), call. = FALSE)
        G <- lengths(counts)
    }
    if (!is.null(weights)) {
        if (!is.numeric(weights) || length(weights) != n || !isTRUE(min(weights) >= 0))
            stop(sprintf("`weights` must be NULL or a numeric vector of %d non-negative weights.", n),
                 call. = FALSE)
        if (!is.double(weights)) weights <- as.double(weights)
    }
    xf_check_tol_iter(tol, iter)
    if (!is.null(nthreads)) {
        op <- options(xtx.threads = nthreads)
        on.exit(options(op))
    }
    cds <- lapply(seq_len(K), function(k) structure(list(codes = codes[[k]], G = as.integer(G[k])), class = "xtx_codes"))
    res <- xf_demean(xs, cds, weights, tol, iter, counts = counts)
    if (is.null(res))
        stop("The sums of squares of `x` are not finite: missing or infinite values, which demean_coded() ",
             "does not remove, or values that overflow.", call. = FALSE)
    list(x = if (single) res$x[[1L]] else res$x, passes = res$info$passes, solves = res$info$solves,
         converged = res$info$converged, error = res$info$error)
}

xf_check_tol_iter <- function(tol, iter) {
    if (!checkmate::test_number(tol, lower = 0)) stop("`tol` must be a non-negative number.", call. = FALSE)
    if (!checkmate::test_count(iter)) stop("`iter` must be a count.", call. = FALSE)
}

## The demeaning on coded FE: the core of demean_xtx() and demean_coded().
## X: the inputs, a list of double vectors and matrices with n rows (their
## columns, in order, are the p columns demeaned), or one double matrix;
## codes: one xtx_c_codes() grouping per FE; w: the weights (a double
## vector) or NULL; counts: the rows per level of each FE when known
## (key_codes()), else NULL; tol, iter: as in demean_xtx(). Returns NULL
## when X has a value that is not finite, else list(x: E, in the shapes of
## X (a matrix with its column names, a vector for a vector, a list for a
## list); fe: the FE values of the columns, one G_k x p matrix per FE (X =
## E + sum_k fe_k[codes_k, ]; one level per connected component is the
## reference, at zero); info: `passes` over the rows (the sums and each
## write of E), `solves`, `error` (per column, the root mean square error
## of E relative to max(rms(E), eps rms(X)), measured by the last solve; 0
## when the sums of the column are at their rounding; NA with iter = 0),
## `converged` (NA with iter = 0) and the details of the first solve).
xf_demean <- function(X, codes, w = NULL, tol = 1e-10, iter = 10L, counts = NULL,
                      opts = xf_fe_control(), nthreads = design_threads()) {
    one <- !is.list(X)
    if (one) X <- list(X)
    G <- vapply(codes, function(g) g$G, 1L)
    cd <- lapply(codes, `[[`, "codes")
    pass <- function(M, fe, write) .Call(C_xf_demean_pass, M, fe, w, cd, G, write, as.integer(nthreads))
    s <- pass(X, NULL, 0L)
    ## (the sums of squares see every value: a pass saved on the check)
    if (!all(is.finite(s[[3L]]))) return(NULL)
    nk <- lapply(seq_along(codes), function(k) {
        if (is.null(w)) xf_p_groupcount(codes[[k]], counts[[k]]) else group_sums(w, codes[[k]])[, 1L]
    })
    if (any(vapply(nk, function(v) any(!(v > 0)), NA)))
        stop("A fixed-effect level has no row (or only rows of zero weight).", call. = FALSE)
    sw <- sum(nk[[1L]])
    ## t(N_ab), as xf_absorb() hands them to the system; built once, with
    ## its factor or preconditioner, for every solve below
    sys <- xf_fe_system(G, nk, function(a, b) group_crosstab(codes[[b]], codes[[a]], w), opts)
    solve <- function(B) xf_fe_apply(sys, B, bmin = 0)
    sol <- solve(s[[2L]])
    ## the root mean square of the columns of X: their rounding, eps times
    ## it, is the size a column that the FE absorb is measured against
    eps <- .Machine$double.eps
    floor <- eps * sqrt(s[[3L]] / sw)
    s <- NULL
    fe <- sol$A
    r <- pass(X, fe, 1L)
    E <- r[[1L]]
    ## the sums of a column at their rounding below `noise` times the root
    ## of its sum of squares (see the header)
    noise <- eps * sqrt(length(codes) * max(vapply(nk, max, 0)))
    steps <- 0L
    solves <- 1L
    done <- err <- size <- NA
    prev <- Inf
    ## (iter = 0: the columns of the first solve, their error not measured)
    while (iter > 0L) {
        size <- pmax(sqrt(r[[3L]] / sw), floor)
        quiet <- sqrt(r[[4L]]) <= noise * sqrt(r[[3L]])
        if (all(quiet)) {
            err <- numeric(length(quiet))
            done <- quiet
            break
        }
        B <- r[[2L]]
        if (any(quiet)) for (k in seq_along(B)) B[[k]][, quiet] <- 0
        d <- solve(B)
        B <- NULL
        solves <- solves + 1L
        err <- sqrt(pmax(diag(d$Q), 0) / sw)
        done <- quiet | err <= tol * size
        ## (a correction that did not reduce the error of any column left:
        ## tol is out of reach)
        if (all(done) || steps >= iter || all(done | err >= prev)) break
        prev <- err
        ## E <- E - F d, in place (E is this function's own list)
        r <- pass(E, d$A, 2L)
        steps <- steps + 1L
        for (k in seq_along(fe)) fe[[k]] <- fe[[k]] + d$A[[k]]
    }
    list(x = if (one) E[[1L]] else E, fe = fe,
         info = c(list(passes = 2L + steps, solves = solves,
                       error = if (iter > 0L) ifelse(size > 0, err / size, 0) else NA_real_,
                       converged = if (iter > 0L) all(done) else NA), sol$info))
}
