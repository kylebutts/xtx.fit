## Generalized linear models with absorbed fixed effects:
## glm_xtx(y ~ x | fe1 + fe2, family, data).
##
## The loop of every GLM (xf_irls(), glm.R) on the rows of the design, with
## the estimator of linear models with fixed effects (xf_fe_core()) as its
## weighted least squares step: the working response on the design, with the
## working weights, absorbing the FE. The parameters of the loop are the
## slopes and the FE values together (theta = c(b, fe_1, ..., fe_K)), so
## that its step halving, convergence rule (the deviance criterion of
## glm.fit()) and warnings are those of glm(); the linear predictor is
## X b + sum_k fe_k[code_k] + offset, a product with the design and lookups
## of the FE values (xf_fe_fitted()). Everything runs on the primitives, so
## the same code fits data in memory and remote data.
##
## The reduced system of the FE changes with the working weights at each
## iteration; conjugate gradients start from the solution of the previous
## iteration (warm start), and the numbers of iterations are kept
## (fit$fe_iter).
##
## Before the fit, rows whose FE level the FE fit perfectly are dropped
## iteratively (fixest's fixef.rm = "perfect_fit"): singletons and, when the
## link maps the real line onto (0, Inf) or (0, 1) (fixest's rule:
## linkinv(-100) ~ 0, linkinv(100) ~ 1), levels whose response is all 0 or
## all 1, whose FE would be infinite.
##
## Covariance: the inverse of X'MWX from the last weighted least squares
## step (as glm()), times the dispersion, with fixest's small sample
## correction (n - 1) / (n - K), K the number of parameters with the FE
## (fixest's ssc() defaults); clustered by one variable as for linear
## models (scores w e (MX), corrected for FE not nested in the clusters).

## The units of a GLM with FE for the loop (see xf_irls()): the rows of
## the design x, with parameters theta = c(b, fe_1, ..., fe_K), b the
## coefficients of the columns of x but the intercept (absorbed). `cols`:
## the columns of the rows, with the FE groupings `codes`. Also: split(theta)
## (the coefficients of every column of x, `beta`, and the FE values, `fe`),
## we(theta) (the weighted residuals of the last step at its solution theta,
## for the cluster scores) and `warm` (the state the steps keep: the
## solution of the reduced system, a warm start for the next one, and the
## iterations of conjugate gradients).
xf_fe_units <- function(x, cols, tol, opts) {
    codes <- cols$codes
    xcols <- xf_xcols(x)
    px <- length(xcols)
    G <- vapply(codes, function(g) g$G, 1L)
    offs <- c(0L, cumsum(G))
    warm <- new.env(parent = emptyenv())
    split <- function(theta) {
        beta <- numeric(ncol(x))
        beta[xcols] <- theta[seq_len(px)]
        list(beta = beta, fe = lapply(seq_along(G), function(k) theta[px + offs[k] + seq_len(G[k])]))
    }
    lin <- function(theta) {
        s <- split(theta)
        xf_fe_fitted(x, s$beta, s$fe, codes)
    }
    wls <- function(w2, z) {
        ## (the residuals, for clustered standard errors, only for the last
        ## step: see we())
        est <- xf_fe_core(x, list(z = z, w = w2, codes = codes), tol, opts, warm = warm, resid_final = FALSE)
        warm$w2 <- w2
        warm$z <- z
        aliased <- c(is.na(est$b), rep(FALSE, sum(G)))
        theta <- c(est$b, unlist(est$fe, use.names = FALSE))
        theta[aliased] <- 0
        list(theta = theta, rank = est$rank + est$fe_dof, aliased = aliased, est = est)
    }
    ## (remotely the fitted values bind on the frame of z and w2, with which
    ## they combine)
    we <- function(theta) warm$w2 * (warm$z - lin(theta))
    list(y = cols$y, W = cols$w, off = cols$off %||% 0, C = 0, n = cols$n, cbind = cols$cbind, np = px + sum(G),
         table = TRUE, lin = lin, wls = wls, split = split, we = we, warm = warm)
}

## Does the link give infinite FE for levels with an all-0 (all-1)
## response? fixest's rule.
xf_fe_bounds <- function(family) {
    list(zero = isTRUE(abs(family$linkinv(-100)) < 1e-15),
         one = isTRUE(abs(family$linkinv(100) - 1) < 1e-15))
}

## Entry point from glm_xtx(): `call` is its matched call, `env` its
## parent frame.
xf_fe_glm <- function(call, env, formula, family, data, start, control, contrasts, compress, model,
                      vcov, fixef.rm, dots) {
    cf <- xf_column_family(family)
    ## (arguments checked by glm_xtx(): checks.R)
    pf <- xf_fe_parse(formula)
    clv <- xf_fe_vcov_arg(vcov)
    fixef.rm <- xf_fe_rm_arg(fixef.rm, glm = TRUE)
    ## the design of the rows with complete variables, and the columns of the
    ## response, weights and offset (remote_fit.R)
    base <- xf_problem(call, env, pf$main, data, contrasts, dots, family = cf, fe = pf$fe, cluster = clv)
    prob <- xf_fe_rows(base, fixef.rm, xf_fe_bounds(family))
    x <- prob$x
    cols <- prob$cols
    res <- xf_fe_glm_estimate(x, cols, family, cf, control)
    sh <- xf_fe_fields(res$est, colnames(x), pf, prob$levels, clv)
    fit <- res$fit
    fit[names(sh$fields)] <- sh$fields
    fit$compressed <- FALSE
    fit$patterns <- fit$rows
    fit$nsingletons <- prob$nsingle
    fit$nperfect <- prob$nperfect
    fit$fixef.rm <- fixef.rm
    fit$fe_iter <- res$fe_iter
    fit[names(sh$inference)] <- sh$inference
    ## clustered: kept beside the iid covariance (vcov() chooses)
    if (!is.null(clv)) fit$vcov_cluster <- sh$vcov_cluster
    ## the rows of the fit: the design (not centered) and its columns
    fit$data <- list(design = x, y = cols$y, weights = cols$w, offset = cols$off, codes = cols$codes)
    fit$call <- call
    fit$terms <- base$terms
    fit$formula <- formula
    fit$contrasts <- base$contrasts
    fit$xlevels <- base$xlevels
    fit$spec <- xf_spec(base$x)
    fit$offset_call <- call$offset
    fit$env <- base$env
    fit$rows <- base$nall
    ## (remotely, na.exclude pads the results with every row not used:
    ## na_action.R)
    fit$na.action <- xf_na_result(base, prob$rows, x)
    fit$method <- if (inherits(x, "xtx_remote")) "SQL iterations"
    ## (the data of a remote fit stay in the database: always kept)
    if (!model && is.null(fit$method)) fit$data <- NULL
    class(fit) <- c("xtx_glm_fe", "xtx_glm")
    fit
}

## The fit (xf_fe_centered(): on the centered design when that is exact).
## Returns list(fit (the fields every GLM shares, xf_glm_result()), est
## (the last weighted least squares fit, of xf_fe_core(), with the slopes b
## and the FE values fe of the fit, and the cluster covariance), fe_iter).
xf_fe_glm_estimate <- function(x, cols, family, cf, control) {
    opts <- xf_fe_control()
    xf_fe_centered(x, cols, opts$center, function(x, cols) {
        ck <- xf_glm_checks(cols, cf, NULL)
        ## aliasing: fixest's criterion, with feglm()'s collin.tol = 1e-9
        u <- xf_fe_units(x, cols, 1e-9, opts)
        res <- xf_irls(u, cf, control, ck$n)
        if (is.null(res)) stop(xf_start_msg, call. = FALSE)
        est <- res$fit$est
        ## (the scores from the absorption operator of the last step)
        if (!is.null(cols$cl)) est <- xf_fe_cluster(est, cols$cl, u$we(res$fit$theta))
        est$b <- replace(res$theta[seq_along(est$b)], is.na(est$b), NA_real_)
        est$fe <- u$split(res$theta)$fe
        est$we <- est$absorb <- NULL
        list(fit = xf_glm_result(res, u, res, cols, family, cf, ck, control, TRUE), est = est, fe_iter = u$warm$iter)
    })
}

## The linear predictor of a GLM fit on the rows of design x: X b, plus the
## FE values of the rows' levels (keys: codes, or key columns matched to
## `levels`), plus the offset.
xf_glm_eta <- function(object, x, off = NULL, keys = NULL) {
    eta <- if (is.null(object$fixef)) xf_mult(x, xf_beta(object))
           else xf_fe_fitted(x, xf_fe_beta(object, x), object$fixef, keys)
    if (is.null(off)) eta else eta + off
}

## ---------------------------------------------------------------------------
## Methods

## fixest's small sample correction of the iid covariance: (n - 1) / (n - K).
xf_fe_glm_adj <- function(object) {
    n <- object$nobs
    (n - 1) / (n - object$rank - object$fe_dof)
}

#' @export
vcov.xtx_glm_fe <- function(object, complete = TRUE, ...) {
    V <- if (identical(object$vcov_type, "cluster")) object$vcov_cluster
         else object$cov.unscaled * xf_glm_dispersion(object)$value * xf_fe_glm_adj(object)
    if (!complete) {
        keep <- !is.na(object$coefficients)
        V <- V[keep, keep, drop = FALSE]
    }
    V
}

#' @export
logLik.xtx_glm_fe <- function(object, ...) {
    ll <- NextMethod()
    df <- attr(ll, "df") + object$fe_dof
    structure(as.vector(ll) + object$fe_dof, nobs = object$nobs, df = df, class = "logLik")
}

#' @export
summary.xtx_glm_fe <- function(object, ...) {
    est <- object$coefficients
    aliased <- is.na(est)
    keep <- !aliased
    disp <- xf_glm_dispersion(object)
    V <- vcov(object)
    se <- sqrt(diag(V)[keep])
    tval <- est[keep] / se
    cluster <- identical(object$vcov_type, "cluster")
    if (!disp$est) {
        coefs <- cbind(est[keep], se, tval, 2 * stats::pnorm(-abs(tval)))
        colnames(coefs) <- c("Estimate", "Std. Error", "z value", "Pr(>|z|)")
    } else {
        tdf <- if (cluster) object$G_cluster - 1L else object$df.residual
        coefs <- cbind(est[keep], se, tval, 2 * stats::pt(-abs(tval), tdf))
        colnames(coefs) <- c("Estimate", "Std. Error", "t value", "Pr(>|t|)")
    }
    ans <- c(object[c("call", "terms", "family", "deviance", "aic", "contrasts", "df.residual",
                      "null.deviance", "df.null", "iter", "na.action", "compressed", "patterns",
                      "rows", "method", "nobs", "fe_sizes", "nsingletons", "nperfect", "vcov_type",
                      "cluster", "G_cluster")],
             list(coefficients = coefs, aliased = aliased, dispersion = disp$value,
                  df = c(object$rank, object$df.residual, length(aliased)), cov.scaled = V))
    class(ans) <- c("summary.xtx_glm_fe", "summary.xtx_glm")
    ans
}

#' @export
print.summary.xtx_glm_fe <- function(x, digits = max(3L, getOption("digits") - 3L),
                                        signif.stars = getOption("show.signif.stars"), ...) {
    cat("\nCall:\n", paste(deparse(x$call), sep = "\n", collapse = "\n"), "\n", sep = "")
    xf_fe_glm_print_rows(x)
    cat("Standard errors: ", if (identical(x$vcov_type, "cluster"))
        sprintf("clustered by %s (%s clusters)", x$cluster, xf_fmt_count(x$G_cluster)) else "iid",
        "\n", sep = "")
    xf_print_coefmat(x, digits, signif.stars, ...)
    cat("\n(Dispersion parameter for ", x$family$family, " family taken to be ", format(x$dispersion),
        ")\n\n", apply(cbind(paste(format(c("Null", "Residual"), justify = "right"), "deviance:"),
                             format(unlist(x[c("null.deviance", "deviance")]), digits = max(5L, digits + 1L)),
                             " on", format(unlist(x[c("df.null", "df.residual")])), " degrees of freedom\n"),
                       1L, paste, collapse = " "), sep = "")
    cat("AIC: ", format(x$aic, digits = max(4L, digits + 1L)), "\n\n",
        "Number of Fisher Scoring iterations: ", x$iter, "\n\n", sep = "")
    invisible(x)
}

## Observations, rows removed and fixed effects of a fit or its summary.
xf_fe_glm_print_rows <- function(x) {
    rm <- c(if (x$nsingletons) sprintf("%s singletons", xf_fmt_count(x$nsingletons)),
            if (x$nperfect) sprintf("%s perfectly fit by the fixed effects", xf_fmt_count(x$nperfect)))
    cat("\nObservations: ", xf_fmt_count(x$nobs),
        if (length(rm)) sprintf(" (removed: %s)", paste(rm, collapse = ", ")), "\n", sep = "")
    if (!is.null(x$method)) cat("Method: ", x$method, "\n", sep = "")
    cat("Fixed effects: ", paste(sprintf("%s (%s)", names(x$fe_sizes), xf_fmt_count(x$fe_sizes)),
                                 collapse = ", "), "\n", sep = "")
}

#' @export
print.xtx_glm_fe <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
    cat("\nCall:  ", paste(deparse(x$call), sep = "\n", collapse = "\n"), "\n", sep = "")
    xf_fe_glm_print_rows(x)
    xf_print_coef(x, digits, none = "\nNo coefficients\n\n")
    cat("\nDegrees of Freedom:", x$df.null, "Total (i.e. Null); ", x$df.residual, "Residual\n")
    cat("Null Deviance:\t   ", format(signif(x$null.deviance, digits)),
        "\nResidual Deviance:", format(signif(x$deviance, digits)), "\tAIC:",
        format(signif(x$aic, digits)), "\n")
    invisible(x)
}

## fixef(): the FE values, one named vector per FE (normalized as for
## linear models: see fixef.xtx_lm_fe()).
#' @rawNamespace S3method(fixest::fixef, xtx_glm_fe)
#' @rawNamespace S3method(nlme::fixef, xtx_glm_fe)
fixef.xtx_glm_fe <- function(object, ...) object$fixef
