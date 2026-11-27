## The methods of the fits, written once for linear models and GLMs, with or
## without fixed effects (FE).
##
## A fit is a list of class "xtx_lm" or "xtx_glm" (before it, with FE,
## "xtx_lm_fe" or "xtx_glm_fe"; after it "xtx_fit", on which most methods
## dispatch), built by xf_fit() (lm.R). What the methods read:
##  * `coefficients` (named by the columns of the design; NA where aliased),
##    `rank`, `df.residual`, `nobs` (the observations) and `rows` (the rows
##    of the data the fit started from);
##  * the covariance: the factor `R` and the `pivot` of the last least
##    squares problem or, with FE, `cov.unscaled`; `vcov_type` ("cluster":
##    the covariance is `vcov_cluster`);
##  * a linear model: `rss`, `sigma`, `sumlogw` and `mss` (with FE, `tss`
##    and `tss_within`); a GLM: `family`, `deviance`, `null.deviance`, `aic`,
##    `pearson` and `iter`;
##  * with FE: `fixef` (the FE values), `fe_sizes`, `fe_dof`, `fe_levels`
##    and `fe_vars`;
##  * `data`: the rows of the fit (its design and, as columns, the response,
##    the weights, the offset and, with FE, the FE codes), for results with
##    one value per row; `spec`, the design specification, for new data.

## ---- accessors ---------------------------------------------------------------

#' @export
coef.xtx_fit <- function(object, ...) object$coefficients

#' @export
nobs.xtx_fit <- function(object, ...) object$nobs

#' @export
df.residual.xtx_fit <- function(object, ...) object$df.residual

## (a linear model: the weighted residual sum of squares)
#' @export
deviance.xtx_fit <- function(object, ...) object$deviance %||% object$rss

#' @export
sigma.xtx_lm <- function(object, ...) object$sigma

#' @export
family.xtx_glm <- function(object, ...) object$family

#' @export
formula.xtx_fit <- function(x, ...) x$formula %||% if (!is.null(x$terms)) stats::formula(x$terms)

#' @export
terms.xtx_fit <- function(x, ...) {
    if (is.null(x$terms)) stop("The fit has no terms: it was not fitted from a formula.", call. = FALSE)
    x$terms
}

#' @export
model.frame.xtx_fit <- function(formula, ...) {
    if (is.null(formula$model)) stop("The fit has no model frame: refit with `model = TRUE`.", call. = FALSE)
    formula$model
}

## fixef(): the FE values, a list with one named vector per FE, normalized
## with one level per connected set of levels at zero in every FE but the
## largest (fixest's normalization differs: compare sums over FE, or
## differences within a connected set of levels). The method is registered
## for fixest's and nlme's fixef() generics when those packages are loaded,
## without a dependency on them; the values are also `fit$fixef`.
#' @rawNamespace S3method(fixest::fixef, xtx_lm_fe)
#' @rawNamespace S3method(fixest::fixef, xtx_glm_fe)
#' @rawNamespace S3method(nlme::fixef, xtx_lm_fe)
#' @rawNamespace S3method(nlme::fixef, xtx_glm_fe)
fixef.xtx_lm_fe <- fixef.xtx_glm_fe <- function(object, ...) object$fixef

## ---- covariance ----------------------------------------------------------------

## The unscaled covariance of the coefficients, in the order of the columns,
## NA for aliased coefficients: with FE, as the fit keeps it (the inverse of
## X'MX); otherwise (R11' R11)^-1 from the factor of the last least squares
## problem.
xf_cov_unscaled <- function(object) {
    if (!is.null(object$cov.unscaled)) return(object$cov.unscaled)
    p <- length(object$coefficients)
    if (p == 0L) return(matrix(numeric(0), 0L, 0L))
    nm <- names(object$coefficients)
    V <- matrix(NA_real_, p, p, dimnames = list(nm, nm))
    k <- object$rank
    if (k > 0L) {
        keep <- object$pivot[seq_len(k)]
        V[keep, keep] <- chol2inv(unname(object$R[seq_len(k), seq_len(k), drop = FALSE]))
    }
    V
}

## The dispersion of a GLM, as summary.glm() computes it (with its
## warning): list(value, est (whether it is estimated)).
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

## The scale of the covariance of a fit: list(value (the residual variance
## of a linear model; the dispersion of a GLM, or `dispersion` when given),
## est (whether it is estimated: tests are then t tests), adj (for a GLM
## with FE, fixest's small sample correction of the iid covariance,
## (n - 1) / (n - K) with K the slopes and the FE parameters)).
xf_dispersion <- function(object, dispersion = NULL) {
    if (is.null(object$family)) return(list(value = object$sigma^2, est = TRUE, adj = 1))
    d <- if (is.null(dispersion)) xf_glm_dispersion(object) else list(value = dispersion, est = FALSE)
    n <- object$nobs
    d$adj <- if (is.null(object$fixef)) 1 else (n - 1) / (n - object$rank - object$fe_dof)
    d
}

## The covariance of the coefficients: clustered when the fit is, else the
## unscaled covariance `U` times the scale `d` (xf_dispersion()).
xf_vcov <- function(object, d = xf_dispersion(object), U = xf_cov_unscaled(object)) {
    if (identical(object$vcov_type, "cluster")) return(object$vcov_cluster)
    U * (d$value * d$adj)
}

#' @export
vcov.xtx_fit <- function(object, complete = TRUE, ...) {
    V <- xf_vcov(object)
    if (!complete) {
        keep <- !is.na(object$coefficients)
        V <- V[keep, keep, drop = FALSE]
    }
    V
}

## (the FE parameters count; so does a dispersion that is estimated)
#' @export
logLik.xtx_fit <- function(object, ...) {
    k <- object$rank + (object$fe_dof %||% 0L)
    if (is.null(object$family)) {
        N <- object$nobs
        val <- 0.5 * (object$sumlogw - N * (log(2 * pi) + 1 - log(N) + log(object$rss)))
        return(structure(val, nall = N, nobs = N, df = k + 1L, class = "logLik"))
    }
    d <- object$family$dispersion
    if (if (is.null(d)) object$family$family %in% c("gaussian", "Gamma", "inverse.gaussian") else is.na(d)) k <- k + 1L
    structure(k - object$aic / 2, nobs = if (is.null(object$fixef)) object$rows else object$nobs, df = k,
              class = "logLik")
}

## ---- summary and print -----------------------------------------------------------

## The coefficient table (t tests when the scale is estimated, with
## t(G - 1) for clustered fits, as fixest; z tests otherwise), with what
## print() shows around it: for a linear model the R-squared of summary.lm()
## (with FE those of fixest: also within the FE), for a GLM the dispersion.
#' @export
summary.xtx_fit <- function(object, dispersion = NULL, ...) {
    est <- object$coefficients
    aliased <- is.na(est)
    d <- xf_dispersion(object, dispersion)
    U <- xf_cov_unscaled(object)
    V <- xf_vcov(object, d, U)
    se <- sqrt(diag(V)[!aliased])
    stat <- est[!aliased] / se
    df <- if (identical(object$vcov_type, "cluster")) object$G_cluster - 1L else object$df.residual
    coefs <- cbind(est[!aliased], se, stat, if (d$est) 2 * stats::pt(-abs(stat), df) else 2 * stats::pnorm(-abs(stat)))
    colnames(coefs) <- c("Estimate", "Std. Error", if (d$est) c("t value", "Pr(>|t|)") else c("z value", "Pr(>|z|)"))
    kept <- c("call", "terms", "family", "deviance", "aic", "contrasts", "df.residual", "null.deviance", "df.null",
              "iter", "na.action", "compressed", "patterns", "rows", "method", "nobs", "sigma", "fe_sizes",
              "nsingletons", "nperfect", "vcov_type", "cluster", "G_cluster")
    ans <- c(object[intersect(kept, names(object))],
             list(coefficients = coefs, aliased = aliased, df = c(object$rank, object$df.residual, length(est)),
                  cov.unscaled = U, cov.scaled = V),
             if (is.null(object$family)) xf_r2(object) else list(dispersion = d$value))
    class(ans) <- paste0("summary.", class(object))
    ans
}

## The R-squared of a linear model: as summary.lm(), with the F statistic;
## with FE, as fixest (around the mean, and within the FE).
xf_r2 <- function(object) {
    rss <- object$rss
    n <- object$nobs
    rdf <- object$df.residual
    if (!is.null(object$fixef)) {
        r2 <- 1 - rss / object$tss
        return(list(r.squared = r2, adj.r.squared = 1 - (1 - r2) * (n - 1) / rdf,
                    within.r.squared = if (object$tss_within > 0) 1 - rss / object$tss_within else NA_real_))
    }
    int <- as.integer(object$intercept)
    p <- object$rank
    if (p == int) return(list(r.squared = 0, adj.r.squared = 0))
    mss <- object$mss
    r2 <- mss / (mss + rss)
    list(r.squared = r2, adj.r.squared = 1 - (1 - r2) * ((n - int) / rdf),
         fstatistic = c(value = (mss / (p - int)) / (rss / rdf), numdf = p - int, dendf = rdf))
}

## 1234567 as "1,234,567" (counts in printed output)
xf_fmt_count <- function(n) format(n, big.mark = ",", scientific = FALSE, trim = TRUE)

## What a fit or its summary ran on, under its call: with FE, the
## observations (with the rows removed), the FE and the standard errors;
## otherwise the rows deleted for missing values; then the patterns of a
## compressed fit, or how a remote fit was computed (`method`).
xf_print_header <- function(x) {
    if (!is.null(x$call)) cat("\nCall:\n", paste(deparse(x$call), sep = "\n", collapse = "\n"), "\n", sep = "")
    cat("\n")
    if (!is.null(x$fe_sizes)) {
        rm <- c(if (isTRUE(x$nsingletons > 0)) sprintf("%s singletons", xf_fmt_count(x$nsingletons)),
                if (isTRUE(x$nperfect > 0)) sprintf("%s perfectly fit by the fixed effects", xf_fmt_count(x$nperfect)))
        cat("Observations: ", xf_fmt_count(x$nobs), if (length(rm)) sprintf(" (removed: %s)", paste(rm, collapse = ", ")),
            "\n", sep = "")
        cat("Fixed effects: ", paste(sprintf("%s (%s)", names(x$fe_sizes), xf_fmt_count(x$fe_sizes)), collapse = ", "),
            "\n", sep = "")
        cat("Standard errors: ", if (identical(x$vcov_type, "cluster"))
            sprintf("clustered by %s (%s clusters)", x$cluster, xf_fmt_count(x$G_cluster)) else "iid", "\n", sep = "")
    } else if (nzchar(mess <- stats::naprint(x$na.action))) {
        cat("(", mess, ")\n", sep = "")
    }
    if (isTRUE(x$compressed)) {
        cat(sprintf("Fitted on %s design patterns of %s rows.\n", xf_fmt_count(x$patterns), xf_fmt_count(x$rows)))
    } else if (!is.null(x$method)) {
        cat(sprintf("Fitted from %s of %s rows.\n", x$method, xf_fmt_count(x$rows)))
    }
}

#' @export
print.xtx_fit <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
    xf_print_header(x)
    if (length(x$coefficients)) {
        cat("\nCoefficients:\n")
        print.default(format(x$coefficients, digits = digits), print.gap = 2L, quote = FALSE)
    } else {
        cat("\nNo coefficients\n")
    }
    if (!is.null(x$family)) {
        cat("\nDegrees of Freedom:", x$df.null, "Total (i.e. Null); ", x$df.residual, "Residual\n")
        cat("Null Deviance:\t   ", format(signif(x$null.deviance, digits)),
            "\nResidual Deviance:", format(signif(x$deviance, digits)), "\tAIC:", format(signif(x$aic, digits)))
    }
    cat("\n")
    invisible(x)
}

#' @export
print.summary.xtx_fit <- function(x, digits = max(3L, getOption("digits") - 3L),
                                  signif.stars = getOption("show.signif.stars"), ...) {
    xf_print_header(x)
    ## the coefficient table, with rows of NA for aliased coefficients, as
    ## print.summary.lm() prints it
    nsing <- sum(x$aliased)
    coefs <- x$coefficients
    if (length(x$aliased) == 0L) {
        cat("\nNo Coefficients\n")
    } else {
        if (nsing > 0L) {
            cn <- names(x$aliased)
            coefs <- matrix(NA_real_, length(cn), 4L, dimnames = list(cn, colnames(x$coefficients)))
            coefs[!x$aliased, ] <- x$coefficients
        }
        cat("\nCoefficients:", if (nsing > 0L) sprintf(" (%d not defined because of singularities)", nsing), "\n", sep = "")
        stats::printCoefmat(coefs, digits = digits, signif.stars = signif.stars, na.print = "NA", ...)
    }
    if (is.null(x$family)) {
        cat("\nResidual standard error:", format(signif(x$sigma, digits)), "on", x$df[2L], "degrees of freedom\n")
        within <- x$within.r.squared
        f <- x$fstatistic
        if (!is.null(within) || !is.null(f))
            cat("Multiple R-squared: ", formatC(x$r.squared, digits = digits),
                if (is.null(within)) ",\tAdjusted R-squared: " else ",\tWithin R-squared: ",
                formatC(within %||% x$adj.r.squared, digits = digits))
        if (!is.null(f))
            cat("\nF-statistic:", formatC(f[1L], digits = digits), "on", f[2L], "and", f[3L], "DF,  p-value:",
                format.pval(stats::pf(f[1L], f[2L], f[3L], lower.tail = FALSE), digits = digits))
        cat("\n")
    } else {
        cat("\n(Dispersion parameter for ", x$family$family, " family taken to be ", format(x$dispersion), ")\n\n",
            apply(cbind(paste(format(c("Null", "Residual"), justify = "right"), "deviance:"),
                        format(unlist(x[c("null.deviance", "deviance")]), digits = max(5L, digits + 1L)),
                        " on", format(unlist(x[c("df.null", "df.residual")])), " degrees of freedom\n"),
                  1L, paste, collapse = " "),
            "AIC: ", format(x$aic, digits = max(4L, digits + 1L)), "\n\n",
            "Number of Fisher Scoring iterations: ", x$iter, "\n", sep = "")
    }
    cat("\n")
    invisible(x)
}

## ---- results with one value per row -------------------------------------------------

## The linear predictor of a fit on the rows of design x, without the
## offset: X b (aliased coefficients count as zero; with FE the intercept is
## absorbed), plus the FE values of the rows' levels (`keys`: per FE, codes,
## or key columns matched to the levels of the fit).
xf_eta <- function(object, x, keys = NULL) {
    b <- object$coefficients
    b[is.na(b)] <- 0
    beta <- unname(b)
    if (!is.null(object$fixef)) {
        beta <- numeric(ncol(x))
        beta[match(names(b), colnames(x))] <- b
    }
    eta <- if (ncol(x) == 0L) col_const(x, 0) else xf_mult(x, beta)
    if (is.null(object$fixef)) eta else xf_c_fe_add(eta, object$fixef, keys)
}

## The rows a method works on, with their linear predictor: those of the
## fit (`newdata` NULL: the data it kept, with the response `y` and the
## weights `w`) or those of new data (a data frame, or remote data with the
## `table`, `sql`, `engine` and `chunk_size` of `dots`). Returns list(x
## (the design), xb (the linear predictor without the offset), eta (with
## it), off, y, w, na_act). `what`: the caller, for the error of a fit
## without its data. One description for both backends.
xf_rows <- function(object, newdata = NULL, na.action = stats::na.pass, dots = list(), what) {
    fe <- !is.null(object$fixef)
    if (is.null(newdata)) {
        if (length(dots)) stop("Unknown arguments: ", paste(names(dots), collapse = ", "), call. = FALSE)
        d <- object$data
        if (is.null(d))
            stop(sprintf("%s needs the fit's data: refit with `model = TRUE`, or use `predict(fit, newdata)`.", what),
                 call. = FALSE)
        r <- list(x = d$design, off = d$offset, y = d$y, w = d$weights, na_act = object$na.action)
        r$xb <- xf_eta(object, r$x, d$codes)
    } else {
        if (fe && !identical(na.action, stats::na.pass))
            stop("With fixed effects, predict() keeps every row of `newdata` (na.action = na.pass).", call. = FALSE)
        nd <- xf_newdata(object, newdata, na.action, dots)
        r <- list(x = nd$D, off = nd$off)
        ## (the FE levels of the new rows, coded against those of the fit;
        ## as predict.lm(), only predictions on new data are checked)
        r$xb <- xf_estimable(object, r$x, xf_eta(object, r$x, if (fe) xf_fe_new_keys(object, r$x, newdata)))
    }
    r$eta <- if (is.null(r$off)) r$xb else r$xb + r$off
    r
}

## A result with one value per row of the rows `r` (xf_rows()): in memory
## the column `value` of `cols`, named by the rows of the design and padded
## by pad(na.action) (napredict(), or naresid() for residuals); remotely a
## table of the columns (design_output()) or, with `design`, the remote
## design with them.
xf_output <- function(r, cols, value = ".fitted", pad = stats::napredict, design = FALSE) {
    design_output(r$x, cols, na = r$na_act, design = design,
                  memory = function(d) xf_na_pad(r$na_act, d[[value]], r$x, pad))
}

## The residuals of a linear model on the rows `r`: the response less the
## offset, less the linear predictor without it (an offset far from zero
## then costs the residuals no accuracy).
xf_lm_resid <- function(r) (if (is.null(r$off)) r$y else r$y - r$off) - r$xb

## The design of new data for the predictions of a fit, with its offset
## (offset() terms and the `offset` argument of the fit, evaluated on the
## new rows, as predict.lm() evaluates them): list(D, off).
xf_newdata <- function(object, newdata, na.action = stats::na.pass, dots = list()) {
    if (is.null(object$spec)) stop("This design cannot be applied to new data.", call. = FALSE)
    if (xf_is_remote_data(newdata))
        return(xf_remote_new_offset(object, do.call(design_matrix, c(list(object$spec, newdata, na.action = na.action), dots))))
    if (length(dots)) stop("Unknown arguments: ", paste(names(dots), collapse = ", "), call. = FALSE)
    D <- design_matrix(object$spec, newdata, na.action = na.action)
    list(D = D, off = xf_new_offset(object, newdata, D))
}

## The offset of new data: offset() terms of the formula and the `offset`
## argument of the call, evaluated on `newdata` as predict.lm() evaluates
## them, for the rows of `D`, the design of `newdata` (which can omit rows
## with missing values).
xf_new_offset <- function(object, newdata, D) {
    tt <- object$terms
    if (is.null(tt)) return(NULL)
    off <- NULL
    env <- environment(tt)
    vars <- attr(tt, "variables")
    for (i in attr(tt, "offset")) {
        o <- eval(vars[[i + 1L]], newdata, env)
        off <- if (is.null(off)) o else off + o
    }
    if (!is.null(object$offset_call)) {
        o <- eval(object$offset_call, newdata, object$env %||% env)
        off <- if (is.null(off)) o else off + o
    }
    if (is.null(off)) return(NULL)
    off <- as.vector(off)
    n <- nrow(D)
    if (length(off) != n) {
        ## rows omitted by na.action: keep the offsets of the rows of D,
        ## which carry the row names of newdata
        rn <- if (is.data.frame(newdata)) row.names(newdata) else as.character(seq_along(off))
        if (length(rn) != length(off))
            stop(gettextf("number of offsets is %d, should equal %d (number of observations)",
                          length(off), n), call. = FALSE)
        off <- off[match(dimnames(D)[[1L]], rn)]
    }
    off
}

## The FE of a fit over the rows of a new design Dn: groupings coded
## against the levels of the fit (NA for levels not in the fit).
xf_fe_new_keys <- function(object, Dn, newdata) {
    lapply(seq_along(object$fe_vars), function(j) {
        vars <- object$fe_vars[[j]]
        ## (in memory the values of newdata; remotely its columns)
        key <- if (is.data.frame(newdata)) tryCatch(newdata[vars], error = function(e) NULL) else vars
        k <- if (!is.null(key)) tryCatch(design_groups(Dn, key, levels = object$fe_levels[[j]]),
                                         error = function(e) NULL)
        if (is.null(k))
            stop(sprintf("`newdata` has no fixed-effect variable among `%s`.", paste(vars, collapse = "`, `")),
                 call. = FALSE)
        k
    })
}

## Predictions `eta` on the rows of a new design x from a rank-deficient
## fit: NA, with one warning, where they are not estimable: the rows with a
## component, relative to their norm, in the null space of the design (as
## predict.lm() determines them, with its tolerance). A fit with FE keeps
## no factor of its design: its predictions are left as they are.
xf_estimable <- function(object, x, eta, tol = 1e-06) {
    p <- length(object$coefficients)
    k <- object$rank
    if (k == p || is.null(object$R)) return(eta)
    tR <- t(object$R)
    tR[cbind(seq_len(p), seq_len(p))[seq_len(p) > k, , drop = FALSE]] <- 1
    B <- matrix(0, p, p - k)
    B[object$pivot, ] <- qr.Q(base::qr(tR))[, (k + 1L):p, drop = FALSE]
    ## (a logical vector in memory, a logical column remotely, where both
    ## products bind together at the first use of the result)
    Xb <- x %*% B
    nonest <- tol * sqrt(quadratic_diagonal(x, diag(1, p))) <= sqrt(rowSums(Xb * Xb))
    if (sum(nonest, na.rm = TRUE) > 0)
        warning("prediction from rank-deficient fit: NAs produced for non-estimable cases", call. = FALSE)
    col_ifelse(nonest, NA_real_, eta)
}

## (remotely a table: of a linear model, with .fitted and .resid)
#' @export
fitted.xtx_fit <- function(object, ...) {
    r <- xf_rows(object, what = "fitted()")
    if (is.null(object$family)) return(xf_output(r, list(.fitted = r$eta, .resid = xf_lm_resid(r))))
    xf_output(r, list(.fitted = xf_column_family(object$family)$linkinv(r$eta)))
}

## (remotely the remote design with the columns .fitted and .resid, which
## can scale its rows)
#' @export
residuals.xtx_lm <- function(object, ...) {
    r <- xf_rows(object, what = "residuals()")
    xf_output(r, list(.fitted = r$eta, .resid = xf_lm_resid(r)), ".resid", stats::naresid, design = TRUE)
}

#' @export
residuals.xtx_glm <- function(object, type = c("deviance", "pearson", "working", "response"), ...) {
    type <- match.arg(type)
    r <- xf_rows(object, what = "residuals()")
    cf <- xf_column_family(object$family)
    y <- r$y
    w <- r$w
    mu <- cf$linkinv(r$eta)
    res <- switch(type,
                  deviance = if (object$df.residual > 0) {
                      ## (a NaN deviance stays NaN, as in R)
                      dd <- sqrt(col_pmax(cf$dev(y, mu, w), 0))
                      col_ifelse(y > mu, dd, -dd)
                  } else 0 * mu,
                  pearson = (y - mu) * sqrt(w) / sqrt(cf$variance(mu)),
                  working = (y - mu) / cf$mu.eta(r$eta),
                  response = y - mu)
    xf_output(r, list(.fitted = mu, .resid = res), ".resid", stats::naresid)
}

#' @param object A fit of `lm_xtx()`.
#' @param newdata A data frame of new observations, or remote data (a DuckDB
#'   connection with `table` or `sql`, or Parquet paths). Omitted,
#'   predictions are those of the fit's rows (which need `model = TRUE`).
#'   From a rank-deficient fit, predictions on new data that are not
#'   estimable are `NA`, with a warning.
#' @param se.fit Return standard errors of the predictions?
#' @param interval Type of interval: `"none"`, `"confidence"` or
#'   `"prediction"`.
#' @param level Confidence level of the intervals.
#' @rdname lm_xtx
#' @export
predict.xtx_lm <- function(object, newdata = NULL, se.fit = FALSE,
                           interval = c("none", "confidence", "prediction"), level = 0.95,
                           na.action = stats::na.pass, ...) {
    interval <- match.arg(interval)
    checkmate::assert_flag(se.fit)
    checkmate::assert_number(level, lower = 0, upper = 1)
    if ((se.fit || interval != "none") && !is.null(object$fixef))
        stop("With fixed effects, predict() gives the fit only (no `se.fit` or intervals).", call. = FALSE)
    r <- xf_rows(object, newdata, na.action, list(...), "predict() without `newdata`")
    fit <- r$eta
    cols <- list(.fitted = fit)
    if (!se.fit && interval == "none") return(xf_output(r, cols))
    ## the unscaled covariance with aliased rows and columns zeroed, then the
    ## residual variance (NaN for a saturated fit, as in predict.lm())
    x <- r$x
    res_var <- object$sigma^2
    V <- xf_cov_unscaled(object)
    V[is.na(V)] <- 0
    se <- sqrt((if (ncol(x) == 0L) col_const(fit, 0) else quadratic_diagonal(x, V)) * res_var)
    if (se.fit) cols$.se.fit <- se
    if (interval != "none") {
        pred_var <- res_var
        if (interval == "prediction") {
            ## the warnings and weights of predict.lm()
            if (is.null(newdata)) {
                warning("predictions on current data refer to _future_ responses\n", call. = FALSE)
                if (!is.null(r$w)) {
                    pred_var <- res_var / r$w
                    warning("assuming prediction variance inversely proportional to weights used for fitting\n",
                            call. = FALSE)
                }
            } else if (object$weighted) {
                warning("Assuming constant prediction variance even though model fit is weighted\n", call. = FALSE)
            }
        }
        hw <- stats::qt((1 - level) / 2, object$df.residual) * if (interval == "confidence") se else sqrt(se^2 + pred_var)
        cols$.lwr <- fit + hw
        cols$.upr <- fit - hw
    }
    ## remotely a table; in memory, the values of predict.lm()
    na_act <- r$na_act
    scale <- list(df = object$df.residual, residual.scale = object$sigma)
    design_output(x, cols, na = na_act, attrs = if (se.fit) scale, memory = function(d) {
        named <- function(v) stats::setNames(v, dimnames(x)[[1L]])
        fit <- named(d$.fitted)
        res <- stats::napredict(na_act, if (interval != "none") cbind(fit = fit, lwr = d$.lwr, upr = d$.upr) else fit)
        if (!se.fit) return(res)
        c(list(fit = res, se.fit = stats::napredict(na_act, named(d$.se.fit))), scale)
    })
}

#' @param object A fit of `glm_xtx()`.
#' @param newdata A data frame of new observations, or remote data (a DuckDB
#'   connection with `table` or `sql`, or Parquet paths). Omitted,
#'   predictions are those of the fit's rows (which need `model = TRUE`).
#'   From a rank-deficient fit, predictions on new data that are not
#'   estimable are `NA`, with a warning.
#' @param type `"link"` (the linear predictor) or `"response"` (the fitted
#'   means).
#' @rdname glm_xtx
#' @export
predict.xtx_glm <- function(object, newdata = NULL, type = c("link", "response"),
                            na.action = stats::na.pass, ...) {
    type <- match.arg(type)
    r <- xf_rows(object, newdata, na.action, list(...), "predict() without `newdata`")
    eta <- r$eta
    ## (a linear predictor that is NA stays NA under the inverse link)
    if (type == "response") eta <- col_ifelse(!is.na(eta), xf_column_family(object$family)$linkinv(eta), eta)
    xf_output(r, list(.fitted = eta))
}
