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
##     conjugate gradients);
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
##  4. refine: d = K^- r; stop when sqrt(r'd / sum(w)) <= tol times the root
##     mean square of the column of E; otherwise E <- E - F d, r = F'WE
##     (one pass, in place), and again. A column is done without a solve
##     when its sums r are at their rounding (nothing left to measure), or
##     when it is rounding itself (the FE absorb it).
##
## A step divides the error by about the accuracy of a solve (1e-12 times
## the condition number), down to the rounding of E, not of X: the
## corrections are subtracted from E, so the values of the FE are in effect
## held to more digits than a double (a column of 1e8 plus noise comes out
## accurate relative to the noise). At most one correction in practice:
## two passes over the rows and two solves when the first solve is within
## tol, three passes and two solves otherwise (after a correction the sums
## are at their rounding, or the error predicted from the accuracy of the
## solves is far below tol: no third solve).

#' Demean variables on fixed effects
#'
#' `demean_xtx()` centers the columns of `X` on the fixed effects `f`: it
#' returns the residuals of the (weighted) least squares projection of each
#' column on the dummies of all the fixed effects, as [fixest::demean()]
#' does, by the direct solver of the fits with fixed effects of this
#' package instead of alternating projections.
#'
#' **Method.** One pass over the rows sums the columns within the levels of
#' each fixed effect; the system of the fixed effects is solved for all the
#' columns at once (the largest fixed effect is eliminated, the others are
#' solved by a Cholesky factorization or by preconditioned conjugate
#' gradients, as in [lm_xtx()]); a second pass subtracts the values of the
#' fixed effects from the columns and, at the same time, sums the result
#' within levels. Those sums would be zero in exact arithmetic. They
#' measure the error left by rounding and by the solver, and one more solve
#' turns them into its correction, subtracted in a further pass when it is
#' needed. The time depends little on how the fixed effects are connected,
#' where alternating projections can take hundreds of iterations.
#'
#' **Accuracy.** `tol` bounds the error of the result, not the size of the
#' last step: a column is done when the root mean square of its estimated
#' error is below `tol` times the root mean square of the demeaned column,
#' or when its sums within levels are zero up to rounding (a column that
#' the fixed effects absorb, whose demeaned values are rounding, is left
#' as it is). The corrections are subtracted from the
#' demeaned values, so the accuracy is relative to the demeaned column
#' even when the column is far from zero or its fixed effects are much
#' larger than what is left. In `fixest::demean()`, `tol` bounds the
#' change of the fixed-effect coefficients in the last iteration, which
#' can be far from the error when convergence is slow.
#'
#' **Differences with `fixest::demean()`.** Varying slopes (`slope.vars`,
#' `slope.flag`), a formula or a fitted model as `X`, and the settings of
#' the iterations (`fixef.algo`, `fixef.reorder`, `im_confident`) are not
#' supported. Rows with a zero weight are treated as missing (`fixest`
#' keeps them). No message reports the rows removed. The number of threads
#' is that of 'xtx' (option `xtx.threads`). As in `fixest`, singletons are
#' kept (their demeaned values are zero).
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
    if (is.list(X) && !inherits(X, c("formula", "fixest"))) {
        cls <- oldClass(X) %||% character(0)
        X <- unclass(X)
        if (!length(X) || !all(vapply(X, function(v) is.numeric(v) && is.null(dim(v)), NA)) ||
            length(unique(lengths(X))) != 1L)
            stop("`X` must be a list of numeric vectors of the same length.", call. = FALSE)
        nms <- names(X)
        X <- do.call(cbind, X)
    } else if (is.numeric(X) && length(dim(X)) <= 2L) {
        nms <- colnames(X)
        if (!is.matrix(X)) X <- matrix(X, ncol = 1L)
    } else {
        stop("`X` must be a numeric vector or matrix, or a data frame or list of numeric vectors ",
             "(formulas and fitted models are not supported).", call. = FALSE)
    }
    if (!is.double(X)) storage.mode(X) <- "double"
    n <- nrow(X)
    f <- if (is.list(f)) unclass(f) else if (is.matrix(f)) unclass(as.data.frame(f)) else list(f)
    if (!length(f) || any(lengths(f) != n))
        stop("`f` must hold fixed effects with one value per row of `X`.", call. = FALSE)
    if (!checkmate::test_numeric(weights, len = n, null.ok = TRUE))
        stop(sprintf("`weights` must be NULL or a numeric vector with one value per row of `X` (%d).", n),
             call. = FALSE)
    if (!checkmate::test_number(tol, lower = 0)) stop("`tol` must be a non-negative number.", call. = FALSE)
    if (!checkmate::test_count(iter)) stop("`iter` must be a count.", call. = FALSE)
    ## the rows kept: NULL for all
    keep <- NULL
    drop <- function(bad) if (any(bad)) keep <<- if (is.null(keep)) !bad else keep & !bad
    for (v in f) if (anyNA(v)) drop(is.na(v))
    if (!is.null(weights)) {
        if (any(weights < 0, na.rm = TRUE)) stop(xf_weights_msg, call. = FALSE)
        drop(!is.finite(weights) | weights == 0)
        weights <- as.double(weights)
    }
    run <- function() {
        if (!is.null(keep) && !any(keep)) stop("0 (non-NA) cases", call. = FALSE)
        cds <- lapply(f, function(v) {
            if (!is.null(keep)) v <- v[keep]
            key_codes(structure(list(v = v), class = "data.frame", row.names = .set_row_names(length(v))))
        })
        xf_demean(if (is.null(keep)) X else X[keep, , drop = FALSE], lapply(cds, `[[`, "codes"),
                  if (is.null(keep)) weights else weights[keep], tol, iter, counts = lapply(cds, `[[`, "n"))
    }
    ## Non-finite values of X show in the sums of the first pass (NULL):
    ## their rows are then found and dropped, and the levels coded again.
    ## X without them is never scanned for them.
    res <- run()
    if (is.null(res)) {
        drop(!is.finite(rowSums(X)))
        res <- run()
    }
    if (is.null(res)) stop("The sums of squares of `X` overflow.", call. = FALSE)
    if (isFALSE(res$info$converged))
        warning(sprintf("The demeaning did not reach `tol` in %d passes (relative error %.2g).",
                        res$info$passes, max(res$info$error)), call. = FALSE)
    ## (E has the column names of X, from the pass that wrote it)
    E <- res$x
    if (!is.null(keep) && !isTRUE(na.rm)) {
        E <- matrix(NA_real_, n, ncol(X), dimnames = dimnames(E))
        E[keep, ] <- res$x
    }
    if (as_matrix) return(E)
    out <- lapply(seq_len(ncol(E)), function(j) E[, j])
    names(out) <- nms
    if (is.null(cls) || length(cls)) {
        attr(out, "row.names") <- .set_row_names(nrow(E))
        oldClass(out) <- cls %||% "data.frame"
    }
    out
}

## The demeaning on coded FE. X: a double matrix (n x p); codes: one
## xtx_c_codes() grouping per FE; w: the weights (a double vector) or NULL;
## counts: the rows per level of each FE when known (key_codes()), else
## NULL; tol, iter: as in demean_xtx(). Returns NULL when X has a value
## that is not finite, else list(x: E, with the column names of X; fe: the
## FE values of the columns, one G_k x p matrix per FE (X = E + sum_k
## fe_k[codes_k, ]; one level per connected component is the reference, at
## zero); info: `passes` over the rows (the sums and each write of E),
## `solves`, `error` (per column, the root mean square error of E relative
## to the root mean square of E: measured by the last solve, predicted
## when that solve was skipped, 0 when the sums of the column are at their
## rounding; NA with iter = 0), `converged` (NA with iter = 0) and the
## details of the first solve).
xf_demean <- function(X, codes, w = NULL, tol = 1e-10, iter = 10L, counts = NULL,
                      opts = xf_fe_control(), nthreads = design_threads()) {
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
        stop("internal error: a fixed-effect level without weight", call. = FALSE)
    sw <- sum(nk[[1L]])
    ## t(N_ab), as xf_absorb() hands them to the system
    sys <- xf_fe_system(G, nk, function(a, b) group_crosstab(codes[[b]], codes[[a]], w), opts)
    ## A refinement solves for its own right-hand side: the floor of the
    ## stopping rule of conjugate gradients (the norm of the first
    ## right-hand side, xf_fe_solve()), which makes the corrections of a
    ## fit cheap, would stop these solves at the accuracy of the first.
    solve <- function(B) {
        sys$cache$bnorm <- NULL
        xf_fe_apply(sys, B)
    }
    sol <- solve(s[[2L]])
    ss <- s[[3L]]
    s <- NULL
    fe <- sol$A
    eps <- .Machine$double.eps
    ## the root mean square of the projections F a: the size of the first
    ## solution, which its error is relative to
    last <- sqrt(pmax(diag(sol$Q), 0) / sw)
    r <- pass(X, fe, 1L)
    E <- r[[1L]]
    ## Sums at their rounding measure nothing, and conjugate gradients
    ## must not solve for them (rounding is not in the range of a singular
    ## system, such as that of FE assigned round robin: the iterations
    ## would break down). The sum of w e over a level is rounded by about
    ## eps sum(|w e|) <= eps sqrt(W sum(w e^2)), W the weight of the
    ## level: the norm of the sums of a column is at its rounding below
    ## `noise` times the root of its sum of squares.
    noise <- eps * sqrt(length(codes) * max(vapply(nk, max, 0)))
    steps <- 0L
    solves <- 1L
    rho <- 0
    done <- scale <- err <- NA
    ## (iter = 0: the columns of the first solve, their error not measured)
    while (iter > 0L) {
        scale <- sqrt(r[[3L]] / sw)
        ## (a column that the FE absorb is rounding: nothing to correct)
        quiet <- sqrt(r[[4L]]) <= noise * sqrt(r[[3L]]) | scale <= 64 * eps * sqrt(ss / sw)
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
        done <- quiet | (!is.na(err) & err <= tol * scale)
        ## the relative accuracy of a solve: the error of a solution
        ## relative to its size (`rho`: the largest seen)
        gain <- ifelse(last > 0 & !is.na(err), err / last, Inf)
        rho <- pmax(rho, gain)
        ## (a correction that did not halve the error: tol is out of reach)
        if (all(done) || steps >= iter || (steps > 0L && all(done | gain > 0.5))) break
        ## E <- E - F d, in place (E is this function's own matrix)
        r <- pass(E, d$A, 2L)
        steps <- steps + 1L
        for (k in seq_along(fe)) fe[[k]] <- fe[[k]] + d$A[[k]]
        ## The solve of the correction has the relative accuracy of those
        ## before it: the error left is about rho err (a margin of 1e4 for
        ## what the solves do not share), and the rounding of the pass.
        ## Below tol: the solve that would measure it is skipped.
        last <- err
        scale <- sqrt(r[[3L]] / sw)
        left <- 1e4 * rho * err + 16 * eps * scale
        if (all(done | left <= tol * scale)) {
            err[!done] <- left[!done]
            done[] <- TRUE
            break
        }
    }
    list(x = E, fe = fe,
         info = c(list(passes = 2L + steps, solves = solves,
                       error = if (iter > 0L) ifelse(scale > 0, err / scale, 0) else NA_real_,
                       converged = all(done)), sol$info))
}
