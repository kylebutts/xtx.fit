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
#' package instead of alternating projections. The same function serves
#' users (fixed effects of any type, missing values removed) and packages
#' (`coded = TRUE`: fixed effects already coded as integers, no checks
#' beyond those that cost no more than a pass over the codes; `details =
#' TRUE`: a list of fixed form with the number of passes, the measured
#' error of each column and, with `fixef = TRUE`, the values of the fixed
#' effects).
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
#' values instead: `tol` times `max(rms(E), eps * rms(X))`, `E` the
#' demeaned column and `X` the column. The corrections are subtracted from
#' the demeaned values, so the accuracy is relative to the demeaned column
#' even when the column is far from zero or its fixed effects are much
#' larger than what is left. In `fixest::demean()`, `tol` bounds the
#' change of the fixed-effect coefficients in the last iteration, which can
#' be far from the error when convergence is slow. When `tol` is not
#' reached, `demean_xtx()` warns, unless `details = TRUE` (the result then
#' says so in `converged` and `error`).
#'
#' **The shape of the result.** It follows `X` and `as.matrix`, never
#' anything else. With `as.matrix = FALSE` the result has the shape of `X`:
#' a vector for a vector, a matrix (with the column names) for a matrix, a
#' data frame for a data frame, a list (with the names, each element a
#' vector or a matrix as in `X`) for a list. With `as.matrix = TRUE` it is
#' one matrix with a column per column of `X`, in order, named as
#' [cbind()] names them: the names of the vectors and the column names of
#' the matrices of a list or data frame (a vector `X` gives one column
#' without a name). The default, `as.matrix = is.atomic(X)`, is that of
#' `fixest::demean()`: a matrix for a vector or a matrix, a data frame or
#' list for a data frame or list. A package that demeans a response and
#' regressors together passes `X = list(y, X)`, without a copy into one
#' matrix, and gets back a list of a vector and a matrix (with `as.matrix =
#' FALSE`, or by default).
#'
#' **Rows, missing values and weights.** With `coded = FALSE`, rows with a
#' missing or non-finite value in `X`, a missing value in `f`, or a missing
#' or infinite weight are removed (`na.rm = TRUE`) or returned as rows of
#' `NA` (`na.rm = FALSE`). Rows with a zero weight are kept, as in `fixest`:
#' their demeaned values are their values less the fixed effects estimated
#' on the other rows. With `coded = TRUE` the caller guarantees complete
#' rows: `X` and `weights` must not hold missing or infinite values (an
#' error when the sums of squares of `X` are not finite, without saying
#' which rows), no row is removed, and rows with a zero weight are kept.
#'
#' **Levels without weight.** In both modes, a level of a fixed effect
#' whose weights are all zero (or, with `coded = TRUE`, a level `1..G_k`
#' without a row) is kept, as in `fixest` (whose `feglm()` can give such
#' levels to `demean()`). Its fixed effect is not defined: it does not
#' enter the weighted normal equations, which any value solves. It is set
#' to 0, as `fixest` sets it, and the demeaned values of its rows are their
#' values less the fixed effects of their other levels (with one fixed
#' effect, their values). With two or more fixed effects, those other
#' fixed effects are known only up to the normalization (see *The values
#' of the fixed effects*), and so are the demeaned values of these rows:
#' they differ from those of `fixest`, whose normalization is another, by
#' a constant within each connected component (the difference of the two
#' normalizations of the fixed effect of the level without weight). The
#' demeaned values of the other rows do not depend on the normalization.
#'
#' **The values of the fixed effects** (`fixef = TRUE`) are, for each fixed
#' effect, a `G_k x p` matrix `A_k` (`p` the columns of `X`) such that, on
#' the rows used, `X - E = sum_k A_k[codes_k, ]` for every column (`E` the
#' demeaned values; rows of zero weight included). They are not unique:
#' the normalization is that of the solver. The fixed effect with the most
#' levels (the first of them on ties) has no reference; for each other
#' fixed effect, the first level (the lowest code) of each connected
#' component of its graph with the largest fixed effect is set to zero
#' (two levels are connected when rows of positive weight link them). A
#' level without weight is set to zero, whatever its fixed effect.
#' With three or more fixed effects whose system is singular beyond those
#' references (firms assigned round robin over years, a fixed effect nested
#' in another), the Cholesky factorization sets the levels of its
#' redundant pivots to zero, and conjugate gradients return a solution
#' without a further reference. In every case the sums over the fixed
#' effects of each row, and the differences that the data identify (two
#' levels of a fixed effect in the same component, with two fixed effects),
#' are unique, up to `tol`. With `coded = FALSE` the rows of `A_k` are
#' named by the levels of the fixed effect among the rows used.
#'
#' **Differences with `fixest::demean()`.** Varying slopes (`slope.vars`,
#' `slope.flag`), a formula or a fitted model as `X`, and the settings of
#' the iterations (`fixef.algo`, `fixef.reorder`, `im_confident`) are not
#' supported (an error). No message reports the rows removed (`removed`,
#' with `details = TRUE`). There is no warm start (the starting values of
#' the fixed effects that `fixest` takes in the loop of `feglm()`): the
#' direct solver needs its pass of sums, its solve and its pass of
#' differences whatever the start, so a start would save at most one
#' correction. A caller with values `S0` in the span of the dummies (the
#' fixed effects of the previous iteration, `X - E`) can demean `X - S0`
#' instead: the demeaned values are the same. As in `fixest`, singletons
#' are kept (their demeaned values are zero).
#'
#' @param X The variables to demean: a numeric vector or matrix, or a data
#'   frame or list of numeric vectors and matrices with the same number of
#'   rows (integer inputs are converted to double, a copy).
#' @param f The fixed effects, one value per row of `X`. With `coded =
#'   FALSE`: a vector, matrix, data frame or list, one fixed effect per
#'   column or element, of any type. With `coded = TRUE`: an integer vector
#'   or a list of integer vectors, one per fixed effect, with codes in
#'   `1..G_k` and no `NA` (an error otherwise).
#' @param weights `NULL` or a numeric vector of non-negative weights, one
#'   per row.
#' @param tol The relative accuracy of the demeaned columns (see
#'   *Accuracy*).
#' @param iter The maximal number of correction passes. With `iter = 0`
#'   the columns are those of the first solve and their error is not
#'   measured (two passes over the rows and one solve; `tol` is not used).
#' @param na.rm With `coded = FALSE`: rows that cannot be used (see *Rows*)
#'   are removed from the result (`TRUE`) or kept as rows of `NA`
#'   (`FALSE`). Not used with `coded = TRUE`.
#' @param as.matrix Return one matrix (`TRUE`) or a result with the shape
#'   of `X` (`FALSE`); see *The shape of the result*.
#' @param coded `FALSE` (the default): `f` holds fixed effects of any type,
#'   coded here, and rows with missing values are looked for. `TRUE`: `f`
#'   holds integer codes and the caller guarantees complete rows.
#' @param counts With `coded = TRUE`: `NULL`, or a list with, for each
#'   fixed effect, the number of rows of each of its levels (a vector of
#'   length `G_k`, whose sum is the number of rows). When given, `G_k` is
#'   its length (else the largest code), and the rows per level are not
#'   counted again (unweighted only: with `weights`, the weights per level
#'   are summed whatever `counts`). Must be `NULL` with `coded = FALSE`.
#' @param fixef Return the values of the fixed effects (see *The values of
#'   the fixed effects*). Needs `details = TRUE`.
#' @param details `FALSE` (the default): the demeaned values alone. `TRUE`:
#'   a list of fixed form (see *Value*).
#' @param nthreads `NULL` for the threads of 'xtx' (option `xtx.threads`),
#'   or a number of threads for this call, as in [xtx::design_threads()].
#'   The columns are independent: the result does not depend on it.
#' @param ... Not used: an error, so that arguments of `fixest::demean()`
#'   that are not supported do not pass silently.
#' @return With `details = FALSE`, the demeaned values (see *The shape of
#'   the result*). With `details = TRUE`, a list with, always, the elements
#'   * `x`: the demeaned values, as with `details = FALSE`;
#'   * `fixef`: `NULL`, or with `fixef = TRUE` a list with one `G_k x p`
#'     matrix per fixed effect (named as `f`), its columns named as those of
#'     `x` with `as.matrix = TRUE`;
#'   * `passes`: the passes over the rows (the sums, and each write of the
#'     demeaned values), the same for every column (they are solved
#'     together);
#'   * `solves`: the solves of the system of the fixed effects;
#'   * `converged`: `TRUE` when every column reached `tol` (`NA` with
#'     `iter = 0`);
#'   * `error`: for each column, in order, the root mean square of its
#'     measured error relative to the root mean square of the demeaned
#'     column (or to the rounding of the column, when the fixed effects
#'     absorb it); 0 when its sums are at their rounding; `NA` with `iter =
#'     0`;
#'   * `removed`: the indices of the rows of `X` not used (`integer(0)`
#'     with `coded = TRUE`).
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
#'
#' ## For packages: coded fixed effects, a response and regressors without
#' ## cbind(), the values of the fixed effects
#' firm <- match(d$firm, sort(unique(d$firm)))
#' year <- d$year
#' r <- demean_xtx(list(y = d$y, X = cbind(x = d$x)), list(firm = firm, year = year),
#'                 coded = TRUE, fixef = TRUE, details = TRUE)
#' str(r)
#' ## the fixed effects give back the columns
#' all.equal(d$y - r$x$y, r$fixef$firm[firm, "y"] + r$fixef$year[year, "y"])
#' @export
demean_xtx <- function(X, f, weights = NULL, tol = 1e-10, iter = 10L, na.rm = TRUE,
                       as.matrix = is.atomic(X), coded = FALSE, counts = NULL, fixef = FALSE,
                       details = FALSE, nthreads = NULL, ...) {
    if (...length()) {
        if (any(c("slope.vars", "slope.flag") %in% ...names()))
            stop("Varying slopes are not supported.", call. = FALSE)
        stop("Unknown arguments: ", paste(...names(), collapse = ", "), call. = FALSE)
    }
    flag <- function(v, nm) {
        if (!(isTRUE(v) || isFALSE(v))) stop(sprintf("`%s` must be TRUE or FALSE.", nm), call. = FALSE)
        v
    }
    ## (forced before X is released)
    as_matrix <- flag(as.matrix, "as.matrix")
    coded <- flag(coded, "coded")
    fixef <- flag(fixef, "fixef")
    details <- flag(details, "details")
    if (fixef && !details) stop("`fixef = TRUE` needs `details = TRUE`.", call. = FALSE)
    ## xs: the inputs of the core, never bound into one matrix (the
    ## elements of a list or data frame, or the vector or matrix itself)
    inp <- xf_demean_inputs(X)
    X <- NULL
    xs <- inp$xs
    n <- inp$n
    xf_check_tol_iter(tol, iter)
    if (!is.null(nthreads)) {
        if (!checkmate::test_int(nthreads))
            stop("`nthreads` must be NULL or a number of threads.", call. = FALSE)
        op <- options(xtx.threads = nthreads)
        on.exit(options(op))
    }
    removed <- integer(0)
    levels <- NULL
    if (coded) {
        cds <- xf_demean_codes(f, counts, n)
        if (!is.null(weights)) {
            if (!is.numeric(weights) || length(weights) != n || !isTRUE(min(weights) >= 0))
                stop(sprintf("`weights` must be NULL or a numeric vector of %d non-negative weights.", n),
                     call. = FALSE)
            if (!is.double(weights)) weights <- as.double(weights)
        }
        res <- xf_demean(xs, cds, weights, tol, iter, counts = counts)
        if (is.null(res))
            stop("The sums of squares of `X` are not finite: missing or infinite values, which `coded = TRUE` ",
                 "does not remove, or values that overflow.", call. = FALSE)
    } else {
        if (!is.null(counts)) stop("`counts` is for `coded = TRUE`.", call. = FALSE)
        na_rm <- flag(na.rm, "na.rm")
        f <- if (is.list(f)) unclass(f) else if (is.matrix(f)) unclass(as.data.frame(f)) else list(f)
        if (!length(f) || any(lengths(f) != n))
            stop("`f` must hold fixed effects with one value per row of `X`.", call. = FALSE)
        if (!checkmate::test_numeric(weights, len = n, null.ok = TRUE))
            stop(sprintf("`weights` must be NULL or a numeric vector with one value per row of `X` (%d).", n),
                 call. = FALSE)
        ## the rows kept: NULL for all
        keep <- NULL
        drop <- function(bad) if (any(bad)) keep <<- if (is.null(keep)) !bad else keep & !bad
        for (v in f) if (anyNA(v)) drop(is.na(v))
        if (!is.null(weights)) {
            if (any(weights < 0, na.rm = TRUE)) stop(xf_weights_msg, call. = FALSE)
            weights <- as.double(weights)
            drop(!is.finite(weights))
        }
        rows <- function(v) if (is.matrix(v)) v[keep, , drop = FALSE] else v[keep]
        ## (levels whose weights are all zero are kept, as in fixest: their
        ## value is 0, see xf_fe_system())
        run <- function() {
            if (!is.null(keep) && !any(keep)) stop("0 (non-NA) cases", call. = FALSE)
            cds <- lapply(f, function(v) {
                if (!is.null(keep)) v <- v[keep]
                key_codes(structure(list(v = v), class = "data.frame", row.names = .set_row_names(length(v))))
            })
            res <- xf_demean(if (is.null(keep)) xs else lapply(xs, rows), lapply(cds, `[[`, "codes"),
                             if (is.null(keep)) weights else weights[keep], tol, iter,
                             counts = lapply(cds, `[[`, "n"))
            if (!is.null(res)) res$levels <- lapply(cds, function(cd) cd$levels[[1L]])
            res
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
        levels <- res$levels
        if (!is.null(keep)) {
            removed <- which(!keep)
            if (!na_rm) {
                res$x <- lapply(res$x, function(v) {
                    out <- if (is.matrix(v)) matrix(NA_real_, n, ncol(v), dimnames = dimnames(v)) else rep(NA_real_, n)
                    if (is.matrix(v)) out[keep, ] <- v else out[keep] <- v
                    out
                })
            }
        }
    }
    info <- res$info
    if (!details) {
        if (isFALSE(info$converged))
            warning(sprintf("The demeaning did not reach `tol` in %d passes (relative error %.2g).",
                            info$passes, max(info$error)), call. = FALSE)
        return(xf_demean_shape(res$x, inp, as_matrix))
    }
    cn <- xf_demean_colnames(res$x, inp$names)
    err <- info$error
    names(err) <- cn
    fe <- NULL
    if (fixef) {
        fe <- res$fe
        for (k in seq_along(fe)) dimnames(fe[[k]]) <- list(levels[[k]], cn)
        names(fe) <- names(f)
    }
    list(x = xf_demean_shape(res$x, inp, as_matrix), fixef = fe, passes = info$passes, solves = info$solves,
         converged = info$converged, error = err, removed = removed)
}

## The inputs of demean_xtx(): list(xs: a list of double vectors and
## matrices with n rows (the elements of a list or data frame, or the
## vector or matrix itself), n, kind ("vector", "matrix", "list" or
## "data.frame"), names (of the elements of a list), cls (its class)).
xf_demean_inputs <- function(X) {
    bad <- function() stop("`X` must be a numeric vector or matrix, or a data frame or list of numeric vectors ",
                           "and matrices with the same number of rows (formulas and fitted models are not ",
                           "supported).", call. = FALSE)
    if (is.list(X) && !inherits(X, c("formula", "fixest"))) {
        kind <- if (is.data.frame(X)) "data.frame" else "list"
        cls <- oldClass(X)
        nms <- names(X)
        xs <- unclass(X)
        attributes(xs) <- NULL
        if (!length(xs)) bad()
    } else {
        kind <- if (is.null(dim(X))) "vector" else "matrix"
        cls <- nms <- NULL
        xs <- list(X)
    }
    n <- NROW(xs[[1L]])
    for (b in seq_along(xs)) {
        v <- xs[[b]]
        if (!is.numeric(v) || length(dim(v)) > 2L || NROW(v) != n) bad()
        if (is.object(v) || !is.double(v) || (!is.null(dim(v)) && !is.matrix(v))) {
            if (is.object(v)) {
                if (!inherits(v, "AsIs")) bad()
                v <- unclass(v)
            }
            if (!is.double(v)) storage.mode(v) <- "double"
            if (!is.null(dim(v)) && !is.matrix(v)) dim(v) <- c(n, 1L)
            xs[b] <- list(v)
        }
    }
    if (!(n > 0L)) stop("`X` must have rows.", call. = FALSE)
    list(xs = xs, n = n, kind = kind, names = nms, cls = cls)
}

## The coded FE of demean_xtx(coded = TRUE): one "xtx_codes" grouping per
## FE, after the checks that cost no more than a pass over the codes (their
## range, in C) and those of `counts`.
xf_demean_codes <- function(codes, counts, n) {
    if (!is.list(codes)) codes <- list(codes)
    K <- length(codes)
    if (!K || !all(vapply(codes, is.integer, NA)) || any(lengths(codes) != n))
        stop(sprintf("With `coded = TRUE`, `f` must be a list of integer vectors with one code per row of `X` (%d).",
                     n), call. = FALSE)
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
    lapply(seq_len(K), function(k) structure(list(codes = codes[[k]], G = as.integer(G[k])), class = "xtx_codes"))
}

## The names of the columns of the demeaned values E (a list of vectors and
## matrices) bound into one matrix, as cbind() names them: the names of the
## vectors (nms) and the column names of the matrices; NULL when none has
## a name.
xf_demean_colnames <- function(E, nms) {
    cn <- unlist(lapply(seq_along(E), function(b) {
        v <- E[[b]]
        if (is.matrix(v)) colnames(v) %||% character(ncol(v)) else if (is.null(nms)) "" else nms[b]
    }), use.names = FALSE)
    if (all(cn == "")) NULL else cn
}

## The demeaned values E (a list of vectors and matrices, as the inputs
## xs) in the shape of the result of demean_xtx(): one matrix (as_matrix),
## or the shape of X.
xf_demean_shape <- function(E, inp, as_matrix) {
    kind <- inp$kind
    if (kind %in% c("vector", "matrix")) {
        E <- E[[1L]]
        if (as_matrix && !is.matrix(E)) dim(E) <- c(length(E), 1L)
        return(E)
    }
    if (as_matrix) {
        if (length(E) == 1L && is.matrix(E[[1L]])) return(E[[1L]])
        names(E) <- inp$names
        E <- do.call(cbind, E)
        if (!is.null(colnames(E)) && all(colnames(E) == "")) colnames(E) <- NULL
        return(E)
    }
    names(E) <- inp$names
    if (kind == "data.frame") {
        attr(E, "row.names") <- .set_row_names(NROW(E[[1L]]))
        oldClass(E) <- inp$cls
    } else if (!is.null(inp$cls)) {
        oldClass(E) <- inp$cls
    }
    E
}

xf_check_tol_iter <- function(tol, iter) {
    if (!checkmate::test_number(tol, lower = 0)) stop("`tol` must be a non-negative number.", call. = FALSE)
    if (!checkmate::test_count(iter)) stop("`iter` must be a count.", call. = FALSE)
}

## The demeaning on coded FE: the core of demean_xtx().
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
## when the sums of the column are at their rounding; NA for each column
## with iter = 0),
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
    ## (a level without weight, no row or only rows of zero weight, has an
    ## undefined value: the solver sets it to 0, see xf_fe_system())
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
    ## (err = 0 with size NaN: every weight zero, X returned as it is)
    list(x = if (one) E[[1L]] else E, fe = fe,
         info = c(list(passes = 2L + steps, solves = solves,
                       error = if (iter > 0L) ifelse(size > 0 & err > 0, err / size, 0) else rep(NA_real_, length(floor)),
                       converged = if (iter > 0L) all(done) else NA), sol$info))
}
