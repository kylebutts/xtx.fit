## Linear models fitted on a design_matrix, without the dense matrix.
##
## The fitting code uses xtx only through its exports: base generics on
## designs and columns (`%*%`, arithmetic, sum(), is.finite(), ...), the
## column helpers (col_sums(), col_ifelse(), col_const(), ...) and the
## layers of the input stage and the least squares:
##
##  * xf_problem():        design, response, weights and offset, as lm()
##                         and glm() extract them;
##  * xf_check():          checks of the response, weights and offset;
##  * design_patterns():   the rows that share a design pattern and their
##                         sufficient statistics (compression);
##  * xf_wls():            a weighted least squares fit, on rows or on
##                         patterns: the core of the fits with fixed
##                         effects (xf_fe_core()), with none;
##  * xf_fit():            the fit object, for the methods (methods.R);
##  * xf_spec():           the design specification kept for predictions.

#' Linear models without the model matrix
#'
#' `lm_xtx()` fits a linear model by least squares, like [stats::lm()],
#' without forming the dense model matrix. Given a [xtx::design_matrix()] and a
#' response `y` instead of a formula and data, it fits that design, like
#' [stats::lm.fit()].
#'
#' **Method.** The fit solves the normal equations from the moments `X'WX`
#' and `X'Wy`, computed from factor codes and numeric variables, by a
#' pivoted Cholesky factorization, on the design with numeric variables far
#' from zero centered (an exact transform of the design, mapped back). It
#' is the estimator of fits with fixed effects, with none to absorb, in
#' memory and on remote data alike. When the design is badly conditioned,
#' or the residual sum of squares would lose digits to cancellation, the
#' coefficients are refined and the sums of squares computed from the
#' residuals (one more pass over the rows). Results agree with those of
#' `lm()` up to floating point rounding.
#'
#' **Aliased columns.** Columns are taken in order; a column is aliased
#' (its coefficient is `NA`) when its residual variance after the columns
#' kept before it is below `tol` times its variance, the rule of fits with
#' fixed effects (and of [fixest::feols()]). An exactly collinear column is
#' aliased as in `lm()`. The rule differs from that of `lm()` for columns
#' that are collinear only numerically: it is applied to the centered
#' design, so an interaction of variables far from zero, which `lm()` drops
#' because their offsets dominate its norm, is kept.
#'
#' **Compression.** When many rows share a design pattern (the same factor
#' levels and numeric values in every variable of the design), the fit only
#' needs, for each pattern, the sum of the weights, the weighted mean of the
#' response (minus the offset) and the weighted sum of squares around that
#' mean. The coefficients, residual sum of squares and covariance matrix
#' computed from these sufficient statistics are those of the fit on every
#' row, so a fit on millions of rows of categorical data costs about as
#' much as one on its distinct patterns. Patterns are found by the
#' deduplication machinery of the products (see [xtx::design_algebra] and the
#' option `xtx.dedup`). With `compress = "auto"`, the fit is
#' compressed when at most half the rows are distinct patterns, and the
#' search for patterns gives up as soon as that is exceeded; the search is
#' skipped when the option `xtx.dedup` is `FALSE`. `compress =
#' TRUE` always compresses (unless every row is distinct) and `FALSE` never
#' does.
#'
#' **What is kept.** The fit keeps the coefficients, their unscaled
#' covariance, the
#' residual and explained sums of squares, and the design specification,
#' which [predict()] applies to `newdata` with `design_matrix(spec,
#' newdata)`. Per-row residuals and fitted values are not stored: with
#' `model = TRUE` (the default, as in [lm()]) the fit keeps the model frame
#' and its design matrix, which share memory with the frame, and
#' [residuals()], [fitted()] and `predict()` without `newdata` recompute
#' them (one product with the design). With `model = FALSE` these need
#' `newdata`.
#'
#' **Methods.** [coef()], [vcov()] (with `NA` rows and columns for aliased
#' coefficients, as `vcov(lm_fit)`), [sigma()], [df.residual()], [nobs()],
#' [deviance()] (the weighted residual sum of squares), [logLik()] (hence
#' [AIC()] and [BIC()]), [formula()], [terms()], [model.frame()],
#' [residuals()], [fitted()], [predict()], `print()` and [summary()] (a
#' coefficient table, R-squared and F statistic, as `summary.lm()`).
#'
#' **Differences with `lm()`.** Multivariate responses and `method =
#' "model.frame"` are not supported. The result is not an `lm` object: it
#' has no `qr`, `effects`, `assign` or `residuals` components, so functions
#' that expect those (such as `plot.lm()` or `anova.lm()`) do not apply.
#' In `predict()`, aliased coefficients count as zero, and predictions on
#' new data that are not estimable from a rank-deficient fit are `NA`, with
#' a warning (`rankdeficient = "NAwarn"` of `predict.lm()`). Prediction
#' intervals use the variance `sigma^2 / w` at the training rows of a
#' weighted fit and `sigma^2` for new observations, with the warnings of
#' `predict.lm()`; its `weights`, `pred.var` and `scale` arguments are not
#' supported. With `na.action = na.omit`, offsets of `newdata` are taken
#' for the rows kept (`predict.lm()` would recycle them).
#'
#' **Remote data.** `lm_xtx()` also fits remote data (a DuckDB table or
#' query, or Parquet files), with the same arguments and methods; see the
#' *Linear models* section of [remote_fits] for how, and for the differences
#' from in-memory fits.
#'
#' @param formula A model formula, as in [stats::lm()], or a
#'   [xtx::design_matrix()] (then give the response as `y`).
#' @param data,subset,weights,na.action,offset,contrasts As in [stats::lm()]
#'   (`na.action`: `na.omit`, `na.exclude`, `na.fail` or `na.pass`, those
#'   remote data can apply, in memory too; with fixed effects `na.omit` or
#'   `na.exclude`). With a design matrix, `weights` and `offset` are numeric vectors with one
#'   value per row, and `data`, `subset`, `na.action` and `contrasts` do not
#'   apply. `data` can also be remote (a DuckDB connection with `table` or
#'   `sql`, or Parquet paths; see [xtx::design_remote]); `weights`, `offset` and
#'   `subset` are then columns, `DBI::SQL()` or R expressions over the
#'   columns (see [remote_fits]).
#' @param y With a design matrix as first argument, the numeric response,
#'   one value per row.
#' @param compress `"auto"`, `TRUE` or `FALSE`: fit on the sufficient
#'   statistics of rows that share a design pattern (see Details).
#' @param tol The tolerance for detecting aliased columns (see *Aliased
#'   columns*).
#' @param model Keep the model frame and its design matrix, for
#'   [residuals()], [fitted()] and [model.frame()].
#' @param ... For remote data (a DuckDB connection or Parquet paths as
#'   `data`, or as `newdata` in `predict()`): `table`, `sql`, `engine` and
#'   `chunk_size`; see [xtx::design_remote]. Otherwise not used.
#' @return An object of class `c("xtx_lm", "xtx_fit")` (with fixed effects,
#'   `"xtx_lm_fe"` first): a list with, among others,
#'   `coefficients`, `sigma`, `df.residual`, `nobs`, `rank`, `cov.unscaled`
#'   (the inverse of `X'WX` on the columns kept, `NA` for aliased columns),
#'   `rss`, `compressed` (whether the fit was compressed) and `patterns`
#'   (the number of rows or patterns the fit was computed on), `spec` (the
#'   design specification), `call` and `terms`.
#' @examples
#' set.seed(1)
#' d <- data.frame(y = rnorm(1000), x = rnorm(1000),
#'                 f = factor(sample(letters[1:5], 1000, TRUE)),
#'                 g = factor(sample(1:3, 1000, TRUE)))
#' fit <- lm_xtx(y ~ x * f, d)
#' all.equal(coef(fit), coef(lm(y ~ x * f, d)))
#' all.equal(vcov(fit), vcov(lm(y ~ x * f, d)))
#' summary(fit)
#'
#' ## factors only: fitted on 15 patterns instead of 1000 rows
#' fit <- lm_xtx(y ~ f * g, d)
#' fit$patterns
#' all.equal(sigma(fit), sigma(lm(y ~ f * g, d)))
#'
#' predict(fit, newdata = d[1:3, ])
#'
#' ## a design matrix and a response, as lm.fit()
#' X <- xtx::design_matrix(~ x * f, d)
#' fit <- lm_xtx(X, y = d$y)
#' all.equal(coef(fit), coef(lm(y ~ x * f, d)))
#' @export
lm_xtx <- function(formula, data, subset, weights, na.action, offset,
                   contrasts = NULL, compress = "auto", tol = 1e-10,
                   model = TRUE, y = NULL, vcov = "iid", fixef.rm = "singleton", ...) {
    ## argument checks (checks.R)
    design <- xf_is_design(formula)
    fe <- !design && xf_fe_has_bar(formula)
    xf_check_call(design, c(data = !missing(data), subset = !missing(subset), na.action = !missing(na.action),
                            contrasts = !is.null(contrasts)), y, ...)
    if (!design && !missing(na.action)) xf_check_na(na.action, fe)
    xf_check_fit_args(compress, model, tol, vcov, fe = fe, subset = !missing(subset))
    cl <- match.call()
    data <- if (missing(data)) NULL else data
    ## fixed effects (fe.R)
    if (fe)
        return(xf_fe_lm(cl, parent.frame(), formula, data, contrasts, tol, model, vcov, fixef.rm, xf_dots(...)))
    ## the design and the columns of a data frame, remote data or a design
    ## matrix (problem.R)
    P <- xf_problem(cl, parent.frame(), formula, data, contrasts, xf_dots(...), frame = environment())
    cols <- P$cols
    xf_fit(xf_lm(P$x, cols$y, cols$w, cols$off, compress, tol, intercept = P$intercept), P, cl, model, "xtx_lm",
           "SQL moments")
}

## The fit object of lm_xtx() and glm_xtx(), with or without fixed effects:
## the fields of its estimator (`est`) and what every fit keeps from its
## input stage P (xf_problem()), for its methods (methods.R): the call, the
## terms, contrasts and factor levels, the environment of the formula and
## the `offset` argument (for the offsets of new data), the design
## specification (for the design of new data), the na.action, how a remote
## fit was computed (`method`: "patterns", or `sql`) and, with `model`, the
## model frame.
##
## `data`, the rows of the fit: its design and, as columns, the response,
## weights, offset and FE codes. A fit in memory keeps them with `model`;
## the data of a remote fit stay in the database, and a design given as
## such has no model frame: those are always kept. `rows`: with fixed
## effects, the rows of the fit (xf_fe_rows()), not all those of P.
xf_fit <- function(est, P, call, model, class, sql, rows = NULL) {
    x <- rows$x %||% P$x
    cols <- rows$cols %||% P$cols
    frame <- if (is.null(rows)) P$frame else rows$frame
    kept <- list(call = call, terms = P$terms, contrasts = P$contrasts, xlevels = P$xlevels, env = P$env,
                 offset_call = P$offset_call, spec = xf_spec(P$x), na.action = xf_na_result(P, rows$rows, x),
                 method = if (inherits(x, "xtx_remote")) { if (isTRUE(est$compressed)) "patterns" else sql },
                 model = if (model) frame)
    fit <- c(est, Filter(Negate(is.null), kept))
    if (model || is.null(frame)) {
        fit$data <- list(design = x, y = cols$y, weights = cols$w, offset = cols$off)
        fit$data$codes <- cols$codes
    }
    class(fit) <- c(class, "xtx_fit")
    fit
}

## The error of a weight that is missing or negative, for every kind of
## fit, in memory and remotely (also that of xtx::design_frame() on remote
## data); a weight that is infinite is "NA/NaN/Inf in 'weights'".
xf_weights_msg <- "missing or negative weights not allowed"

## The checks of the response, weights and offset, as lm.wfit() makes them,
## and the sums a fit needs, in one pass (one query remotely): list(z, the
## response minus the offset; nobs, the number of observations: the rows
## with a weight that is not zero; sumlogw, the sum of their log weights).
## Columns: numeric vectors in memory, remote columns (design_column()).
xf_check <- function(n, y, weights, offset) {
    if (n == 0L) stop("0 (non-NA) cases", call. = FALSE)
    z <- if (is.null(offset)) y else y - offset
    w <- weights
    weighted <- !is.null(w)
    ## (logical columns that are never NA count their TRUE rows; the last
    ## two are read only once no weight is missing or negative: a negative
    ## weight is an error, without the warning of its logarithm before it)
    s <- xf_sums(!is.finite(z),
                 if (weighted) !(!is.na(w) & w >= 0) else 0,
                 if (weighted) is.infinite(w) else 0,
                 if (weighted) w != 0 else 1,
                 if (weighted) col_ifelse(w != 0, suppressWarnings(log(w)), 0) else 0)
    if (s[1L] > 0) stop("NA/NaN/Inf in 'y'", call. = FALSE)
    if (s[2L] > 0) stop(xf_weights_msg, call. = FALSE)
    if (s[3L] > 0) stop("NA/NaN/Inf in 'weights'", call. = FALSE)
    if (s[4L] == 0) stop("0 (non-NA) cases", call. = FALSE)
    list(z = z, nobs = if (weighted) s[4L] else n, sumlogw = if (weighted) s[5L] else 0)
}

## The patterns of a fit (design_patterns() on the columns of x, already
## checked), with the weights NULL for an unweighted fit whose patterns all
## have weight 1; NULL without compression.
xf_patterns <- function(x, z, w, compress, keys = NULL, fit = "lm") {
    g <- design_patterns(x, z, w, keys = keys, compress = compress, fit = fit, check = FALSE)
    if (is.null(g)) return(NULL)
    if (is.null(w) && all(g$w == 1)) g["w"] <- list(NULL)
    g
}

## A least squares fit of z (response minus offset) on x with weights w,
## compressed to patterns when design_patterns() finds them.
xf_lm <- function(x, y, weights = NULL, offset = NULL, compress = "auto",
                     tol = 1e-10, intercept = TRUE) {
    n <- nrow(x)
    ck <- xf_check(n, y, weights, offset)
    z <- ck$z
    nobs <- ck$nobs
    ## integers, as in lm() (remote counts are doubles)
    if (is.double(nobs) && nobs < .Machine$integer.max) nobs <- as.integer(nobs)
    sumlogw <- ck$sumlogw
    g <- xf_patterns(x, z, weights, compress)
    if (!is.null(g)) {
        xs <- g$x
        zs <- g$z
        ws <- g$w
        within <- g$within
        ## (an integer in memory, as nrow())
        n <- if (is.integer(n)) as.integer(g$rows) else g$rows
    } else {
        xs <- x
        zs <- z
        ws <- weights
        ## (rows with zero weight count for nothing in the sums)
        within <- 0
    }
    out <- xf_wls(xs, zs, ws, tol, intercept)
    out$rss <- out$rss + within
    out$df.residual <- nobs - out$rank
    ## as many observations as coefficients: the fit is exact, and what is
    ## left of the residuals is rounding (lm() gives exact zeros)
    if (out$df.residual == 0L) out$rss <- 0
    out$sigma <- sqrt(out$rss / out$df.residual)
    out$nobs <- nobs
    out$sumlogw <- sumlogw
    out$weighted <- !is.null(weights)
    out$compressed <- !is.null(g)
    out$patterns <- nrow(xs)
    out$rows <- n
    out
}

## The design specification for predictions on new data (NULL when the
## design cannot be reused, such as a dense design from a fitted model).
xf_spec <- function(x) {
    tryCatch(design_matrix(x, output = "plan"), error = function(e) NULL)
}
