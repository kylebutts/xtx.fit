## Generalized linear models fitted by iteratively reweighted least squares
## (IRLS) on a design, in memory or remote, with one implementation on the
## exports of xtx: the response, weights, linear predictor, fitted means and
## working weights are columns (numeric vectors in memory, SQL expressions
## remotely), the family is xf_column_family(), and the sums over rows are
## col_sums().
##
## One loop (xf_irls()) fits every model. It runs on "units", which give it
## the two operations that differ between models: the linear predictor at
## parameters, and the weighted least squares step. The units are
##  * the rows of a design (xf_glm_units(): steps by xf_wls(), qr() of the
##    scaled design with lm()'s pivoting and glm.fit()'s tolerance);
##  * the patterns of rows that share their design inputs and their offset
##    (the same, on the design of the patterns);
##  * the rows of a design with fixed effects (xf_fe_units(), fe_glm.R:
##    steps by xf_fe_core(), with the slopes and the FE values as
##    parameters).
##
## The loop is that of glm.fit(): starting values from family$initialize or
## `start`, step halving, the deviance convergence rule and the warnings.
## On rows its steps are those of glm.fit(); on patterns it starts from the
## starting values of the patterns and reaches the same optimum.
##
## Compression. Rows that share a design pattern and an offset share eta
## and mu. For every supported family the deviance has the form
## dev(y, mu, w) = w (sat(y) + y h(mu) + k(mu)), so at fixed eta the working
## weights and responses of a pattern depend on its rows only through the
## sum of the prior weights W and the weighted mean response ybar: a step on
## the patterns, with weights W and response ybar, is the step on the rows,
## and the deviance of the rows is that of the patterns plus
## C = sum_i w_i sat(y_i) - sum_g W_g sat(ybar_g) (for the Gaussian, the
## within-pattern sum of squares). The AIC, the dispersion and the null
## deviance are sums over the rows, computed once at the end.

#' Generalized linear models without the model matrix
#'
#' `glm_xtx()` fits a generalized linear model by iteratively reweighted
#' least squares (IRLS), like [stats::glm()], without forming the dense
#' model matrix. It takes a formula and a data frame, a [xtx::design_matrix()]
#' and a response `y` (like [stats::glm.fit()]), or remote data (see
#' *Remote data* below).
#'
#' **Method.** The iterations are those of [glm.fit()]: starting values
#' from `family$initialize` or `start`, a weighted least squares problem at
#' each iteration, solved with [qr()][xtx::design_qr] on the scaled design
#' (columns pivoted, and aliased columns detected, as in `glm.fit()`, with
#' its tolerance `min(1e-7, epsilon / 1000)`), step halving when the
#' deviance is not finite or the fitted values are invalid, the convergence
#' rule `|dev - dev_old| / (|dev| + 0.1) < epsilon`, and the same warnings
#' (non-convergence, boundary, fitted probabilities numerically 0 or 1).
#' The fit reaches the optimum of `glm()`, with the same aliased
#' coefficients and degrees of freedom. Both stop within `epsilon` of it,
#' not at the same point: at the default `epsilon` coefficients agree to
#' about `1e-4` standard errors, and to rounding as `epsilon` gets smaller.
#'
#' **Compression.** Rows with the same design pattern and the same offset
#' have the same fitted value. For every family that `glm_xtx()`
#' supports, the deviance has the form
#' `w * (a(y) + y * h(mu) + k(mu))`, so at fixed coefficients a pattern
#' contributes to each iteration only through the sum of its prior weights
#' and its weighted mean response, and to the deviance through a constant
#' that is computed once. The fit then runs on the patterns, from their
#' starting values, and reaches the optimum of the fit on every row (it
#' runs on the rows when the starting values of the patterns are not valid
#' and those of the rows are). The AIC, the dispersion and the null deviance
#' are computed from the rows. `compress` works as in [lm_xtx()].
#'
#' **Families.** The families of [stats::family]: `binomial`, `poisson`,
#' `gaussian`, `Gamma`, `inverse.gaussian`, `quasibinomial`, `quasipoisson`
#' and `quasi` (with variance `"constant"`, `"mu(1-mu)"`, `"mu"`, `"mu^2"`
#' or `"mu^3"`), with the links `identity`, `log`, `logit`, `probit`,
#' `cloglog`, `cauchit`, `inverse`, `sqrt` and `1/mu^2`. These are the
#' families and links that also have a SQL translation, so that every fit
#' works in memory and on remote data alike; other family objects are an
#' error.
#'
#' **Remote data.** `data` can be a DuckDB connection (with `table` or
#' `sql`) or Parquet paths (see [xtx::design_remote]); `weights` and `offset`
#' are then column names, `DBI::SQL()` or R expressions over the columns.
#' The fit is the same code as in memory: its columns (response, weights,
#' linear predictor, working weights) are SQL expressions, and its products
#' with the design run in the database. See the section
#' *GLMs* of [remote_fits].
#'
#' **Fixed effects.** A formula `y ~ x | fe1 + fe2` absorbs fixed effects
#' (FE), as [fixest::feglm()] and [fixest::fepois()]: each FE is a variable
#' or an interaction `a^b`. The iterations are the same (starting values,
#' step halving, deviance convergence rule and warnings), with the slopes
#' and the FE values as parameters; the weighted least squares step of each
#' iteration is the estimator of linear models with FE of [lm_xtx()] (sums
#' over rows, the largest FE eliminated exactly, the others solved densely
#' or by conjugate gradients), so the dummies are never formed. The same
#' code fits data in memory and remote data.
#' * Rows: rows with a missing value in the model, FE or cluster variables,
#'   or a zero weight, are dropped; then, iteratively, rows whose FE level
#'   the FE fit perfectly, as fixest's `fixef.rm`: `"perfect_fit"`
#'   (default) drops singletons and, when the inverse link maps onto
#'   (0, Inf) or (0, 1) (fixest's rule: log, logit, probit, cloglog links),
#'   levels whose response is all 0 or all 1 (their FE would be infinite);
#'   `"singleton"`, `"infinite_coef"` and `"none"` drop only the first, only
#'   the second, or nothing. `fit$nsingletons` and `fit$nperfect` count the
#'   rows dropped.
#' * Coefficients: the intercept is absorbed; a column collinear with the
#'   FE or earlier columns is `NA` (fixest's rule, `collin.tol = 1e-9`).
#' * Standard errors: `vcov = "iid"` (default: the inverse information of
#'   the last weighted least squares step, times the dispersion) or
#'   `vcov = ~cl` (clustered by one variable), with fixest's default small
#'   sample corrections, `(n - 1) / (n - K)` with `K` the number of slopes
#'   and FE parameters, and `G / (G - 1)` for clusters (FE nested in the
#'   clusters not counted in `K`).
#' * Methods: those of a `glm_xtx` fit (class `c("xtx_glm_fe",
#'   "xtx_glm")`); `logLik()`, `AIC()` and `BIC()` count the FE
#'   parameters; `fixef()` (the generic of fixest or nlme, when loaded)
#'   returns the FE values, also in `fit$fixef`, normalized as for
#'   [lm_xtx()]; `predict()` gives the link or the response (`NA` for
#'   levels not in the fit); remotely, per-row results are tables. The in-sample
#'   methods read the training source when called.
#'   `fit$fe_iter` holds the iterations of conjugate gradients of each
#'   step (0 for a direct solve).
#' * Not supported with FE: `start`, `compress = TRUE` (compression is
#'   turned off), `na.action` other than `na.omit` and `na.exclude`, `.`
#'   in the formula, clustering by more than one variable, a design matrix
#'   as first argument.
#'
#' **What is kept.** As in [lm_xtx()]: the coefficients, the factor `R`
#' of the last weighted least squares problem (which gives the covariance
#' matrix, as in [summary.glm()]), the deviances, AIC, degrees of freedom,
#' the number of iterations, and, with `model = TRUE`, the model frame and
#' design, from which [residuals()], [fitted()] and [predict()] are
#' recomputed.
#'
#' **Methods.** [coef()], [vcov()] (`NA` for aliased coefficients, scaled
#' by the dispersion), [summary()] (coefficient table, dispersion, null and
#' residual deviance, AIC, iterations), [predict()] (`type = "link"` or
#' `"response"`), [residuals()] (types `"deviance"`,
#' `"pearson"`, `"working"` and `"response"`), [fitted()], [deviance()],
#' [df.residual()], [nobs()], [logLik()] (hence [AIC()] and [BIC()]),
#' [family()], [formula()], [terms()], [model.frame()] and `print()`.
#'
#' **Differences with `glm()`.** The result is not a `glm` object: it has
#' no `qr`, `effects`, `residuals`, `fitted.values` or `weights`
#' components, so functions that expect those (such as `anova.glm()` or
#' `plot.lm()`) do not apply. Every option works in memory and on remote
#' data alike; so `subset`, `etastart`, `mustart`, `method`, `x`,
#' `singular.ok = FALSE`, `na.action` other than `na.omit`, `na.exclude` and
#' `na.fail`, and `se.fit` and `type = "terms"` in `predict()` are not
#' supported. The null deviance of a
#' fit with an offset and an intercept is refitted, as `glm()` does (also
#' for a design matrix, where `glm.fit()` would not). Extra arguments do not
#' go to [glm.control()]: give `control = list(maxit = 50)`.
#'
#' @param formula A model formula, as in [stats::glm()], or a
#'   [xtx::design_matrix()] (then give the response as `y`).
#' @param family A family object, function or name, as in [stats::glm()].
#' @param data,weights,na.action,start,offset,contrasts
#'   As in [stats::glm()] (`na.action`: `na.omit`, `na.exclude` or
#'   `na.fail`; with fixed effects `na.omit` or `na.exclude`). With a design matrix, `weights` and `offset` are numeric
#'   vectors with one value per row, and `data`, `na.action` and `contrasts`
#'   do not apply. For remote data, `weights` and `offset` are column
#'   names, `DBI::SQL()` expressions or R expressions over the columns
#'   (evaluated in batches when they have no SQL translation), as in
#'   [lm_xtx()].
#' @param control A list of arguments of [stats::glm.control()].
#' @param compress `"auto"`, `TRUE` or `FALSE`: fit on the design patterns
#'   (see Details).
#' @param model Keep the model frame and its design matrix, for
#'   [residuals()], [fitted()] and [predict()] without `newdata`.
#' @param y With a design matrix as first argument, the response: a numeric
#'   vector, a factor, or a two-column matrix of successes and failures (as
#'   in [glm.fit()]).
#' @param vcov With fixed effects: `"iid"` or a one-sided formula naming a
#'   cluster variable (`~firm`). Without fixed effects only `"iid"`.
#' @param fixef.rm With fixed effects: `"perfect_fit"` (default),
#'   `"singleton"`, `"infinite_coef"` or `"none"`; see *Fixed effects*.
#' @param ... For remote data: `table`, `sql`, `engine` and `chunk_size`; see
#'   [xtx::design_remote]. Otherwise not used.
#' @return An object of class `"xtx_glm"`: a list with, among others,
#'   `coefficients`, `deviance`, `null.deviance`, `aic`, `iter`, `converged`,
#'   `boundary`, `df.residual`, `df.null`, `nobs`, `rank`, `pivot`, `R`,
#'   `family`, `compressed`, `patterns`, `rows`, `spec`, `call` and `terms`.
#' @examples
#' set.seed(1)
#' n <- 2000
#' d <- data.frame(x = rnorm(n), f = factor(sample(letters[1:4], n, TRUE)),
#'                 g = factor(sample(1:3, n, TRUE)))
#' d$y <- rbinom(n, 1, plogis(d$x + as.integer(d$f) / 4))
#' fit <- glm_xtx(y ~ x * f, binomial, d)
#' all.equal(coef(fit), coef(glm(y ~ x * f, binomial, d)))
#' all.equal(vcov(fit), vcov(glm(y ~ x * f, binomial, d)))
#' summary(fit)
#'
#' ## factors only: fitted on 12 patterns instead of 2000 rows
#' d$k <- rpois(n, exp(0.5 + as.integer(d$g) / 3))
#' fit <- glm_xtx(k ~ f * g, poisson, d)
#' fit$patterns
#' all.equal(deviance(fit), deviance(glm(k ~ f * g, poisson, d)))
#'
#' predict(fit, newdata = d[1:3, ], type = "response")
#'
#' ## fixed effects
#' panel <- data.frame(id = rep(1:100, each = 10), t = rep(1:10, 100), x = rnorm(1000))
#' panel$y <- rpois(1000, exp(0.5 * panel$x + panel$id / 100))
#' fe <- glm_xtx(y ~ x | id + t, poisson, panel, vcov = ~id)
#' summary(fe)
#' @export
glm_xtx <- function(formula, family = stats::gaussian, data, weights, na.action,
                    start = NULL, offset, control = list(),
                    contrasts = NULL, compress = "auto", model = TRUE, y = NULL,
                    vcov = "iid", fixef.rm = "perfect_fit", ...) {
    family <- xf_glm_family(family, parent.frame())
    ## (the supported families: an error otherwise)
    cf <- xf_column_family(family)
    control <- do.call(stats::glm.control, as.list(control))
    cl <- match.call()
    ## argument checks (checks.R)
    design <- xf_is_design(formula)
    fe <- !design && xf_fe_has_bar(formula)
    xf_check_call(design, c(data = !missing(data), na.action = !missing(na.action), contrasts = !is.null(contrasts)),
                  y, ...)
    if (!design && !missing(na.action)) xf_check_na(na.action, fe, glm = TRUE)
    xf_check_fit_args(compress, model, vcov = vcov, fe = fe, start = start)
    data <- if (missing(data)) NULL else data
    ## fixed effects (fe_glm.R)
    if (fe)
        return(xf_fe_glm(cl, parent.frame(), formula, family, data, start, control, contrasts, compress, model,
                         vcov, fixef.rm, xf_dots(...)))
    ## the design and the columns of a data frame, remote data or a design
    ## matrix (problem.R)
    P <- xf_problem(cl, parent.frame(), formula, data, contrasts, xf_dots(...), family = cf, frame = environment())
    fit <- xf_glm_fit(P$x, P$cols, family, start, control, P$intercept, compress)
    fit$call <- cl
    fit$terms <- P$terms
    fit$formula <- P$formula
    fit$contrasts <- P$contrasts
    fit$xlevels <- P$xlevels
    fit$na.action <- xf_na_result(P)
    fit$offset_call <- P$offset_call
    fit$env <- P$env
    ## (the data of a remote fit or a fit on a design: always kept)
    if (model) fit$model <- P$frame else if (!is.null(P$frame)) fit$data <- NULL
    fit
}

## The family, as glm() resolves it.
xf_glm_family <- function(family, env) {
    if (is.character(family)) family <- get(family, mode = "function", envir = env)
    if (is.function(family)) family <- family()
    if (is.null(family$family)) {
        print(family)
        stop("'family' not recognized", call. = FALSE)
    }
    family
}

## ---- checks ------------------------------------------------------------------

## The rows where a logical column is TRUE, as a logical column that is
## never NA (NA counts as FALSE): its sum counts them.
xf_true <- function(cond) cond & !is.na(cond)

## X b: a vector for a vector b (in memory, a matrix for a matrix b), a
## column remotely.
xf_mult <- function(x, b) if (is.matrix(b)) x %*% b else drop(x %*% b)

## The checks of glm() and of the family's initialize, and the sums every
## fit needs, in one pass over the rows. `cf`: the family on columns
## (xf_column_family()).
xf_glm_checks <- function(cols, cf, start) {
    y <- cols$y
    w <- cols$w
    one <- 0 * y + 1
    zero <- 0 * y
    count <- xf_true
    sums <- list(n = one, nz = count(w != 0), sw = w, swy = w * y,
                 maxn = if (cf$binomial) count(cols$n > 1) else zero,
                 slw = if (cf$aic == "gaussian") col_ifelse(w > 0, log(w), 0) else zero,
                 nzero = count(w == 0), neg = count(w < 0), infw = count(abs(w) == Inf),
                 ly = if (cf$aic == "inverse.gaussian") col_ifelse(y > 0, w * log(y), 0) else zero,
                 nonint = if (cf$aic == "poisson") count(y != round(y)) else zero)
    chk <- list()
    add <- function(cond, msg, type = "error") chk[[length(chk) + 1L]] <<- list(cond = cond, msg = msg, type = type)
    fam <- cf$family
    if (cf$binomial && !cols$cbind) add(y < 0 | y > 1, "y values must be 0 <= y <= 1")
    if (fam == "binomial" && !cols$cbind)
        add(abs(w * y - round(w * y)) > 0.001, "non-integer #successes in a binomial glm!", "warning")
    if (fam == "binomial" && cols$cbind)
        add(abs(cols$a - round(cols$a)) > 0.001 | abs(cols$b - round(cols$b)) > 0.001,
            "non-integer counts in a binomial glm!", "warning")
    if (fam == "poisson") add(y < 0, "negative values not allowed for the 'Poisson' family")
    if (fam == "quasipoisson") add(y < 0, "negative values not allowed for the 'quasiPoisson' family")
    if (fam == "Gamma") add(y <= 0, "non-positive values not allowed for the 'Gamma' family")
    if (fam == "inverse.gaussian") add(y <= 0, "positive values only are allowed for the 'inverse.gaussian' family")
    if (fam == "gaussian" && is.null(start) && cf$link %in% c("inverse", "log"))
        add(if (cf$link == "inverse") y == 0 else y <= 0, xf_start_msg)
    all_cols <- c(sums, lapply(chk, function(x) count(x$cond)))
    s <- unname(do.call(col_sums, unname(all_cols)))
    ck <- stats::setNames(as.list(s[seq_along(sums)]), names(sums))
    if (ck$n == 0) stop("0 (non-NA) cases", call. = FALSE)
    if (ck$neg > 0) stop(xf_weights_msg, call. = FALSE)
    if (ck$infw > 0) stop("NA/NaN/Inf in 'weights'", call. = FALSE)
    for (j in seq_along(chk)) {
        v <- s[length(sums) + j]
        if (is.na(v) || v > 0) {
            if (chk[[j]]$type == "error") stop(chk[[j]]$msg, call. = FALSE) else warning(chk[[j]]$msg, call. = FALSE)
        }
    }
    ck
}

xf_start_msg <- "cannot find valid starting values: please specify some"

## ---- the fit ------------------------------------------------------------------

## The fit of a design without fixed effects: on its patterns when rows
## share them, else on its rows.
xf_glm_fit <- function(x, cols, family, start, control, intercept, compress) {
    cf <- xf_column_family(family)
    ck <- xf_glm_checks(cols, cf, start)
    tol <- min(1e-07, control$epsilon / 1000)
    p <- ncol(x)
    if (!is.null(start) && length(start) != p)
        stop(gettextf("length of 'start' should equal %d and correspond to initial coefs for %s",
                      p, paste(deparse(colnames(x)), collapse = ", ")), call. = FALSE)
    y <- cols$y
    w <- cols$w
    pt <- if (p > 0L && !isFALSE(compress))
        xf_patterns(x, y, if (isTRUE(cols$weighted)) w, compress, keys = cols$off, fit = "glm")
    res <- NULL
    if (!is.null(pt)) {
        W <- pt$w %||% rep(1, length(pt$z))
        C <- if (is.null(cf$sat)) pt$within else sum(w * cf$sat(y)) - sum(W * cf$sat(pt$z))
        u <- xf_glm_units(pt$x, pt$z, W, if (!is.null(pt$keys)) pt$keys[, 1L], tol, C)
        ## (NULL: the starting values of the patterns are not valid, as the
        ## mean of responses that are; the fit is then on the rows)
        if (is.finite(C)) res <- xf_irls(u, cf, control, ck$n, start)
    }
    compressed <- !is.null(res)
    if (!compressed) {
        u <- xf_glm_units(x, y, w, cols$off, tol, n = cols$n, cbind = cols$cbind)
        res <- xf_irls(u, cf, control, ck$n, start)
        if (is.null(res)) stop(xf_start_msg, call. = FALSE)
    }
    ## the linear predictor and the fitted means of the rows
    rows <- res
    if (compressed) {
        eta <- xf_mult(x, res$theta)
        if (!is.null(cols$off)) eta <- eta + cols$off
        rows <- list(eta = eta, mu = col_compute(cf$linkinv(eta), table = FALSE))
    }
    coef <- res$theta
    coef[res$fit$aliased] <- NA
    out <- c(list(coefficients = stats::setNames(coef, colnames(x)), pivot = res$fit$pivot, R = res$fit$R, tol = tol),
             xf_glm_result(res, u, rows, cols, family, cf, ck, control, intercept),
             list(compressed = compressed, patterns = if (compressed) length(u$W) else ck$n, spec = xf_spec(x),
                  method = if (compressed) "patterns" else if (inherits(x, "xtx_remote")) "SQL iterations",
                  data = list(design = x, y = y, weights = w, offset = cols$off)))
    class(out) <- "xtx_glm"
    out
}

## The units of a design for the loop, its rows or its patterns: the
## response `y`, the prior weights `W`, the offset `off` (NULL for none),
## `C`, the part of the deviance of the rows that the units leave out, and,
## for the starting values of a binomial family, the trials `n` and whether
## the response had two columns (patterns: their weights are their trials).
## The steps are those of xf_wls() (qr() of the scaled design, lm()'s
## pivoting) at tolerance `tol`.
xf_glm_units <- function(x, y, W, off, tol, C = 0, n = W, cbind = FALSE) {
    p <- ncol(x)
    list(y = y, W = W, off = off %||% 0, C = C, n = n, cbind = cbind, np = p,
         lin = function(theta) xf_mult(x, theta),
         wls = function(w2, z) {
             f <- xf_wls(x, z, w2, tol, FALSE, sums = FALSE)
             aliased <- !(seq_len(p) %in% f$pivot[seq_len(f$rank)])
             theta <- unname(f$coefficients)
             theta[aliased] <- 0
             list(theta = theta, rank = f$rank, aliased = aliased, pivot = f$pivot, R = unname(f$R))
         })
}

## Iteratively reweighted least squares, the loop of glm.fit(): its step
## halving, convergence rule and warnings.
##
## `u`: the units of the fit, a list with the columns `y` (response), `W`
## (prior weights) and `off` (offset, or 0), the constant `C` added to
## their deviance, `n` and `cbind` (the trials of a binomial response and
## whether it had two columns, for the starting values), `np` (the number
## of parameters), and the two operations that differ between models:
## lin(theta), the linear predictor at parameters theta, without the
## offset, and wls(w2, z), the weighted least squares fit of the working
## responses z with working weights w2: list(theta (the parameters, zero
## where aliased), rank, aliased, ...). `table`: remotely, keep the working
## columns in a table (for steps that read them many times).
## `cf`: the family on columns. `nobs`: the number of rows. `start`:
## starting parameters, or NULL; `eta`: a starting linear predictor, or
## NULL (then that of `start`, or of the family's starting means).
##
## The loop holds few columns at a time (those of one state, and the
## working columns only during the step): garbage collection is a third of
## the time of a fit in memory, and what stays reachable makes it slower.
##
## Returns NULL when the starting values are not valid, else a list:
## `theta` (the parameters), `fit` (the last weighted least squares fit),
## `iter`, `conv`, `boundary`, and `eta`, `mu` and `dev` at theta.
xf_irls <- function(u, cf, control, nobs, start = NULL, eta = NULL) {
    offset <- function(eta) if (identical(u$off, 0)) eta else eta + u$off
    ## the fitted means and the deviance at a linear predictor; `valid`: no
    ## value that the family or the link refuse; `ok`: also a finite
    ## deviance; `extreme`: means numerically at the boundary (the sums count
    ## rows: valid() and boundary() are never NA)
    at <- function(eta) {
        mu <- col_compute(cf$linkinv(eta), table = FALSE)
        v <- cf$valid(eta, mu)
        bd <- if (!is.null(cf$boundary)) cf$boundary(mu)
        s <- unname(col_sums(cf$dev(u$y, mu, u$W), if (is.null(v)) 0 else !v, if (is.null(bd)) 0 else bd))
        dev <- s[1L] + u$C
        list(eta = eta, mu = mu, dev = dev, valid = isTRUE(s[2L] == 0), ok = is.finite(dev) && isTRUE(s[2L] == 0),
             extreme = isTRUE(s[3L] > 0))
    }
    move <- function(theta) at(offset(u$lin(theta)))
    if (u$np == 0L) {
        cur <- at(0 * u$y + u$off)
        if (!cur$valid) return(NULL)
        return(c(cur, list(theta = numeric(0), iter = 0L, conv = TRUE, boundary = TRUE,
                           fit = list(rank = 0L, aliased = logical(0), pivot = integer(0), R = matrix(0, 0, 0)))))
    }
    if (is.null(eta))
        eta <- if (is.null(start)) cf$linkfun(cf$mustart(u$y, u$W, u$n, u$cbind)) else offset(u$lin(start))
    cur <- at(col_compute(eta, table = FALSE))
    eta <- NULL
    if (!cur$valid) return(NULL)
    theta <- start
    fit <- NULL
    conv <- boundary <- FALSE
    for (iter in seq_len(control$maxit)) {
        wk <- xf_irls_working(u, cur, cf)
        if (is.null(wk)) {
            warning(gettextf("no observations informative at iteration %d", iter), call. = FALSE)
            break
        }
        f <- if (wk$finite) u$wls(wk$w2, wk$z)
        wk <- NULL
        if (is.null(f) || any(!is.finite(f$theta))) {
            warning(gettextf("non-finite coefficients at iteration %d", iter), call. = FALSE)
            break
        }
        if (nobs < f$rank)
            stop(sprintf(ngettext(nobs, "X matrix has rank %d, but only %d observation",
                                  "X matrix has rank %d, but only %d observations"), f$rank, nobs), call. = FALSE)
        ## (the fit of the last iteration is released before the next state
        ## is computed)
        fit <- f
        f <- NULL
        new <- fit$theta
        nxt <- move(new)
        if (control$trace) cat("Deviance = ", nxt$dev, " Iterations - ", iter, "\n", sep = "")
        ## step halving, towards the parameters of the last iteration
        boundary <- !nxt$ok
        if (boundary) {
            if (is.null(theta))
                stop("no valid set of coefficients has been found: please supply starting values", call. = FALSE)
            warning(if (is.finite(nxt$dev)) "step size truncated: out of bounds"
                    else "step size truncated due to divergence", call. = FALSE)
            for (ii in seq_len(control$maxit)) {
                new <- (new + theta) / 2
                nxt <- move(new)
                if (nxt$ok) break
            }
            if (!nxt$ok) stop("cannot correct step size", call. = FALSE)
            if (control$trace) cat("Step halved: new deviance = ", nxt$dev, "\n", sep = "")
        }
        conv <- abs(nxt$dev - cur$dev) / (0.1 + abs(nxt$dev)) < control$epsilon
        theta <- new
        cur <- nxt
        if (conv) break
    }
    if (is.null(fit)) stop("The fit failed: no valid coefficients were found.", call. = FALSE)
    if (!conv) warning("glm.fit: algorithm did not converge", call. = FALSE)
    if (boundary) warning("glm.fit: algorithm stopped at boundary value", call. = FALSE)
    if (cur$extreme)
        warning(if (cf$family == "binomial") "glm.fit: fitted probabilities numerically 0 or 1 occurred"
                else "glm.fit: fitted rates numerically 0 occurred", call. = FALSE)
    c(cur, list(theta = theta, fit = fit, iter = iter, conv = conv, boundary = boundary))
}

## The working weights and responses of the units `u` at a state `s` of the
## loop (eta, mu), with glm.fit()'s checks: list(w2, z, finite); NULL when
## no observation is informative. (kernels.R: in memory one pass in C.)
xf_irls_working <- function(u, s, cf) {
    r <- xf_c_irls_working(u$W, s$eta, s$mu, u$y, u$off, cf$variance(s$mu), cf$mu_eta(s$eta, s$mu),
                           table = isTRUE(u$table))
    n <- r[[3L]]
    if (isTRUE(is.na(n[1L]) || n[1L] > 0)) stop("NAs in V(mu)", call. = FALSE)
    if (isTRUE(n[2L] > 0)) stop("0s in V(mu)", call. = FALSE)
    if (isTRUE(is.na(n[3L]) || n[3L] > 0)) stop("NAs in d(mu)/d(eta)", call. = FALSE)
    if (!isTRUE(n[4L] > 0)) return(NULL)
    list(w2 = r[[1L]], z = r[[2L]], finite = isTRUE(n[5L] == 0))
}

## The fields of a fit that every GLM shares, from the result `res` of the
## loop on units `u`: the deviances, AIC and degrees of freedom, and the
## sums of the dispersion. `rows`: the linear predictor `eta` and the fitted
## means `mu` of the rows (those of `res` unless the units are patterns).
xf_glm_result <- function(res, u, rows, cols, family, cf, ck, control, intercept) {
    rank <- res$fit$rank
    fin <- xf_glm_final(cols, cf, ck, rows$eta, rows$mu, res$dev, intercept)
    if (!is.null(cols$off) && intercept && u$np > 0L) fin$nulldev <- xf_glm_null(u, cf, control, ck$n, res$mu)
    nobs <- ck$nz
    if (nobs < .Machine$integer.max) nobs <- as.integer(nobs)
    list(rank = rank, deviance = res$dev, null.deviance = fin$nulldev,
         aic = xf_glm_aic(cf, ck, res$dev, fin$ll) + 2 * rank, iter = res$iter, converged = res$conv,
         boundary = res$boundary, df.residual = nobs - rank, df.null = nobs - as.integer(intercept),
         nobs = nobs, rows = ck$n, pearson = fin$pearson, zero_weights = fin$zero, family = family,
         intercept = intercept, control = control)
}

## The sums over the rows of a fit, at its linear predictor eta and fitted
## means mu: the Pearson statistic of the dispersion (over the rows with a
## weight, where d mu / d eta is not zero; `zero`: whether some rows are left
## out), the null deviance (without the refit) and the sum of weighted log
## densities of the AIC.
xf_glm_final <- function(cols, cf, ck, eta, mu, dev, intercept) {
    y <- cols$y
    w <- cols$w
    good <- (w > 0) & (cf$mu_eta(eta, mu) != 0)
    wtd <- if (intercept) ck$swy / ck$sw else cf$linkinv(0 * y + (cols$off %||% 0))
    ## (the weighted log densities of binomial, poisson and Gamma; zero for
    ## the others)
    ll <- cf$loglik(y, mu, w, m = if (cf$aic == "binomial" && ck$maxn > 0) cols$n else w, disp = dev / ck$sw)
    s <- unname(col_sums(col_ifelse(good, w * (y - mu)^2 / cf$variance(mu), 0), !xf_true(good),
                         cf$dev(y, wtd, w), ll))
    list(pearson = s[1L], zero = isTRUE(s[2L] > 0), nulldev = s[3L], ll = s[4L])
}

## The AIC of glm.fit() (without 2 * rank) from sums over rows: `ll` is the
## sum of weighted log densities for binomial, poisson and Gamma.
xf_glm_aic <- function(cf, ck, dev, ll) {
    switch(cf$aic,
           gaussian = {
               nobs <- ck$n
               if (ck$nzero > 0) Inf else nobs * (log(dev / nobs * 2 * pi) + 1) + 2 - ck$slw
           },
           binomial = -2 * ll,
           poisson = if (ck$nonint > 0) Inf else -2 * ll,
           Gamma = -2 * ll + 2,
           inverse.gaussian = ck$sw * (1 + log(dev / ck$sw * 2 * pi)) + 3 * ck$ly + 2,
           NA_real_)
}

## The null deviance of a fit with an offset and an intercept, refitted as
## glm() does: the intercept alone on the units `u` of the fit (its rows or
## patterns), starting from its fitted means `mu`.
xf_glm_null <- function(u, cf, control, nobs, mu) {
    u$np <- 1L
    u$lin <- function(theta) theta
    u$wls <- function(w2, z) {
        s <- unname(col_sums(w2, w2 * z))
        if (!all(is.finite(s))) return(NULL)
        list(theta = if (s[1L] > 0) s[2L] / s[1L] else 0, rank = as.integer(s[1L] > 0))
    }
    res <- xf_irls(u, cf, control, nobs, eta = cf$linkfun(mu))
    if (is.null(res)) stop(xf_start_msg, call. = FALSE)
    if (!res$conv)
        warning("fitting to calculate the null deviance did not converge -- increase 'maxit'?", call. = FALSE)
    res$dev
}

## The dispersion, as summary.glm() computes it (with its warning).
xf_glm_dispersion <- function(object, warn = TRUE) {
    fam <- object$family
    if (!is.null(fam$dispersion) && !is.na(fam$dispersion)) return(list(value = fam$dispersion, est = FALSE))
    if (fam$family %in% c("poisson", "binomial")) return(list(value = 1, est = FALSE))
    df.r <- object$df.residual
    if (df.r > 0) {
        if (warn && isTRUE(object$zero_weights))
            warning("observations with zero weight not used for calculating dispersion", call. = FALSE)
        return(list(value = object$pearson / df.r, est = TRUE))
    }
    list(value = NaN, est = TRUE)
}

## ---- row-wise results ------------------------------------------------------

## The kept rows of a fit: design and columns.
xf_glm_rows <- function(object, what) {
    if (is.null(object$data)) {
        stop(sprintf("%s needs the fit's data: refit with `model = TRUE`, or use `predict(fit, newdata)`.", what),
             call. = FALSE)
    }
    object$data
}

## Row-wise results: a vector in memory (the last column, named, padded by
## pad(na.action)), a remote table remotely (design_output()).
xf_glm_output <- function(x, cols, na_act, pad = stats::napredict) {
    design_output(x, cols, na = na_act, memory = function(d) xf_na_pad(na_act, d[[ncol(d)]], x, pad))
}

## A linear predictor (with its NAs kept as NA by the inverse link).
xf_glm_response <- function(cf, eta) col_ifelse(!is.na(eta), cf$linkinv(eta), eta)

#' @export
fitted.xtx_glm <- function(object, ...) {
    d <- xf_glm_rows(object, "fitted()")
    cf <- xf_column_family(object$family)
    eta <- xf_glm_eta(object, d$design, d$offset, d$codes)
    xf_glm_output(d$design, list(.fitted = cf$linkinv(eta)), object$na.action)
}

#' @export
residuals.xtx_glm <- function(object, type = c("deviance", "pearson", "working", "response"), ...) {
    type <- match.arg(type)
    d <- xf_glm_rows(object, "residuals()")
    cf <- xf_column_family(object$family)
    eta <- xf_glm_eta(object, d$design, d$offset, d$codes)
    mu <- cf$linkinv(eta)
    y <- d$y
    w <- d$weights
    res <- switch(type,
                  deviance = if (object$df.residual > 0) {
                      ## (a NaN deviance stays NaN, as in R)
                      dd <- sqrt(col_pmax(cf$dev(y, mu, w), 0))
                      col_ifelse(y > mu, dd, -dd)
                  } else 0 * mu,
                  pearson = (y - mu) * sqrt(w) / sqrt(cf$variance(mu)),
                  working = (y - mu) / cf$mu.eta(eta),
                  response = y - mu)
    xf_glm_output(d$design, list(.fitted = mu, .resid = res), object$na.action, pad = stats::naresid)
}

#' @param object A `"xtx_glm"` object.
#' @param newdata A data frame of new observations, or remote data (a DuckDB
#'   connection with `table` or `sql`, or Parquet paths). Omitted,
#'   predictions are those of the fit's rows (which need `model = TRUE`).
#' @param type `"link"` (the linear predictor) or `"response"` (the fitted
#'   means).
#' @rdname glm_xtx
#' @export
predict.xtx_glm <- function(object, newdata = NULL, type = c("link", "response"),
                               na.action = stats::na.pass, ...) {
    type <- match.arg(type)
    cf <- xf_column_family(object$family)
    if (is.null(newdata)) {
        if (...length()) stop("Unknown arguments: ", paste(names(list(...)), collapse = ", "), call. = FALSE)
        d <- xf_glm_rows(object, "predict() without `newdata`")
        x <- d$design
        off <- d$offset
        keys <- d$codes
        na_act <- object$na.action
    } else {
        ## (with fixed effects, every row of newdata is kept)
        if (!is.null(object$fixef) && !identical(na.action, stats::na.pass))
            stop("With fixed effects, predict() keeps every row of `newdata` (na.action = na.pass).", call. = FALSE)
        nd <- xf_newdata(object, newdata, na.action, list(...))
        x <- nd$D
        off <- nd$off
        ## (the FE levels of the new rows, coded against those of the fit)
        keys <- if (!is.null(object$fixef)) xf_fe_new_keys(object, x, newdata)
        na_act <- NULL
        if (object$rank < length(object$coefficients))
            warning("prediction from rank-deficient fit; consider predict(., rankdeficient=\"NA\")", call. = FALSE)
    }
    eta <- xf_glm_eta(object, x, off, keys)
    xf_glm_output(x, list(.fitted = if (type == "response") xf_glm_response(cf, eta) else eta), na_act)
}

#' @export
print.xtx_glm <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
    cat("\nCall:  ", paste(deparse(x$call), sep = "\n", collapse = "\n"), "\n", sep = "")
    xf_print_rows(x)
    xf_print_coef(x, digits, none = "\nNo coefficients\n\n")
    cat("\nDegrees of Freedom:", x$df.null, "Total (i.e. Null); ", x$df.residual, "Residual\n")
    if (nzchar(mess <- stats::naprint(x$na.action))) cat("  (", mess, ")\n", sep = "")
    cat("Null Deviance:\t   ", format(signif(x$null.deviance, digits)),
        "\nResidual Deviance:", format(signif(x$deviance, digits)), "\tAIC:",
        format(signif(x$aic, digits)))
    cat("\n")
    invisible(x)
}

#' @export
coef.xtx_glm <- function(object, ...) object$coefficients

#' @export
vcov.xtx_glm <- function(object, complete = TRUE, ...) {
    V <- xf_vcov(object, xf_glm_dispersion(object)$value)
    if (!complete) {
        keep <- !is.na(object$coefficients)
        V <- V[keep, keep, drop = FALSE]
    }
    V
}

#' @export
nobs.xtx_glm <- function(object, ...) object$nobs

#' @export
deviance.xtx_glm <- function(object, ...) object$deviance

#' @export
df.residual.xtx_glm <- function(object, ...) object$df.residual

#' @export
family.xtx_glm <- function(object, ...) object$family

#' @export
formula.xtx_glm <- function(x, ...) {
    if (!is.null(x$formula)) return(x$formula)
    if (is.null(x$terms)) return(NULL)
    stats::formula(x$terms)
}

#' @export
terms.xtx_glm <- function(x, ...) {
    if (is.null(x$terms)) stop("The fit has no terms: it was not fitted from a formula.", call. = FALSE)
    x$terms
}

#' @export
model.frame.xtx_glm <- function(formula, ...) {
    if (is.null(formula$model))
        stop("The fit has no model frame: refit `glm_xtx()` with `model = TRUE`.", call. = FALSE)
    formula$model
}

#' @export
logLik.xtx_glm <- function(object, ...) {
    fam <- object$family$family
    dispersion <- object$family$dispersion
    p <- object$rank
    if (!is.null(dispersion)) {
        if (is.na(dispersion)) p <- p + 1L
    } else if (fam %in% c("gaussian", "Gamma", "inverse.gaussian")) {
        p <- p + 1L
    }
    structure(p - object$aic / 2, nobs = object$rows, df = p, class = "logLik")
}

#' @export
summary.xtx_glm <- function(object, dispersion = NULL, ...) {
    if (is.null(dispersion)) {
        d <- xf_glm_dispersion(object)
        dispersion <- d$value
        est.disp <- d$est
    } else {
        est.disp <- FALSE
    }
    df.r <- object$df.residual
    aliased <- is.na(object$coefficients)
    p <- object$rank
    if (p > 0) {
        keep <- object$pivot[seq_len(p)]
        coef.p <- object$coefficients[keep]
        covmat.unscaled <- chol2inv(object$R[seq_len(p), seq_len(p), drop = FALSE])
        dimnames(covmat.unscaled) <- list(names(coef.p), names(coef.p))
        covmat <- dispersion * covmat.unscaled
        s.err <- sqrt(diag(covmat))
        tvalue <- coef.p / s.err
        dn <- c("Estimate", "Std. Error")
        if (!est.disp) {
            coef.table <- cbind(coef.p, s.err, tvalue, 2 * stats::pnorm(-abs(tvalue)))
            dimnames(coef.table) <- list(names(coef.p), c(dn, "z value", "Pr(>|z|)"))
        } else if (df.r > 0) {
            coef.table <- cbind(coef.p, s.err, tvalue, 2 * stats::pt(-abs(tvalue), df.r))
            dimnames(coef.table) <- list(names(coef.p), c(dn, "t value", "Pr(>|t|)"))
        } else {
            coef.table <- cbind(coef.p, NaN, NaN, NaN)
            dimnames(coef.table) <- list(names(coef.p), c(dn, "t value", "Pr(>|t|)"))
        }
    } else {
        coef.table <- matrix(NA_real_, 0L, 4L, dimnames = list(NULL, c("Estimate", "Std. Error", "t value", "Pr(>|t|)")))
        covmat.unscaled <- covmat <- matrix(NA_real_, 0L, 0L)
    }
    ans <- c(object[c("call", "terms", "family", "deviance", "aic", "contrasts", "df.residual",
                      "null.deviance", "df.null", "iter", "na.action", "compressed", "patterns",
                      "rows", "method")],
             list(coefficients = coef.table, aliased = aliased, dispersion = dispersion,
                  df = c(object$rank, df.r, length(aliased)), cov.unscaled = covmat.unscaled,
                  cov.scaled = covmat))
    class(ans) <- "summary.xtx_glm"
    ans
}

#' @export
print.summary.xtx_glm <- function(x, digits = max(3L, getOption("digits") - 3L),
                                     signif.stars = getOption("show.signif.stars"), ...) {
    cat("\nCall:\n", paste(deparse(x$call), sep = "\n", collapse = "\n"), "\n", sep = "")
    xf_print_rows(x)
    xf_print_coefmat(x, digits, signif.stars, ...)
    cat("\n(Dispersion parameter for ", x$family$family, " family taken to be ", format(x$dispersion),
        ")\n\n", apply(cbind(paste(format(c("Null", "Residual"), justify = "right"), "deviance:"),
                             format(unlist(x[c("null.deviance", "deviance")]), digits = max(5L, digits + 1L)),
                             " on", format(unlist(x[c("df.null", "df.residual")])), " degrees of freedom\n"),
                       1L, paste, collapse = " "), sep = "")
    if (nzchar(mess <- stats::naprint(x$na.action))) cat("  (", mess, ")\n", sep = "")
    cat("AIC: ", format(x$aic, digits = max(4L, digits + 1L)), "\n\n",
        "Number of Fisher Scoring iterations: ", x$iter, "\n\n", sep = "")
    invisible(x)
}
