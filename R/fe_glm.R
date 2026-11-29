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
## iteration: it is set up and solved anew at each (absorb.R); the numbers
## of iterations of conjugate gradients are kept (fit$fe_iter).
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
## for the cluster scores) and `steps` (what the steps keep: the working
## weights and responses of the last one, and the iterations of conjugate
## gradients of each).
xf_fe_units <- function(x, cols, tol, opts) {
    codes <- cols$codes
    xcols <- xf_xcols(x)
    px <- length(xcols)
    G <- vapply(codes, function(g) g$G, 1L)
    offs <- c(0L, cumsum(G))
    steps <- new.env(parent = emptyenv())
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
        est <- xf_fe_core(x, list(z = z, w = w2, codes = codes), tol, opts, resid_final = FALSE)
        steps$w2 <- w2
        steps$z <- z
        steps$iter <- c(steps$iter, est$info$iter %||% 0L)
        aliased <- c(is.na(est$b), rep(FALSE, sum(G)))
        theta <- c(est$b, unlist(est$fe, use.names = FALSE))
        theta[aliased] <- 0
        list(theta = theta, rank = est$rank + est$fe_dof, aliased = aliased, est = est)
    }
    ## (remotely the fitted values bind on the frame of z and w2, with which
    ## they combine)
    we <- function(theta) steps$w2 * (steps$z - lin(theta))
    list(y = cols$y, W = cols$w, off = cols$off %||% 0, C = 0, n = cols$n, cbind = cols$cbind, np = px + sum(G),
         lin = lin, wls = wls, split = split, we = we, steps = steps)
}

## The units of a GLM with FE on remote data (see xf_fe_units()): the values
## of the FE stay in the database during the iterations. The parameters are
## list(b, fe): the coefficients and, per FE, a table of its values
## (xf_fe_table(); the weighted least squares step leaves them there,
## xf_fe_core(fe_read = FALSE)). The linear predictor looks the values up at
## the rows' levels (xf_fe_lookup()); step halving averages the tables.
xf_fe_units_db <- function(x, cols, tol, opts) {
    keys <- cols$keys
    xcols <- xf_xcols(x)
    px <- length(xcols)
    steps <- new.env(parent = emptyenv())
    lin <- function(theta) {
        beta <- numeric(ncol(x))
        beta[xcols] <- theta$b
        eta <- if (ncol(x)) xf_mult(x, beta) else col_const(x, 0)
        for (k in seq_along(keys)) eta <- eta + xf_fe_lookup(x, keys[[k]], theta$fe[[k]])
        ## (computed once in the queries that read it: the inverse links
        ## name their argument several times, and each lookup is a subquery)
        col_compute(eta, table = FALSE)
    }
    wls <- function(w2, z) {
        est <- xf_fe_core(x, list(z = z, w = w2, keys = keys), tol, opts, resid_final = FALSE, fe_read = FALSE)
        steps$iter <- c(steps$iter, est$info$iter %||% 0L)
        b <- est$b
        aliased <- is.na(b)
        b[aliased] <- 0
        list(theta = list(b = b, fe = est$fe), rank = est$rank + est$fe_dof, aliased = aliased, est = est)
    }
    list(y = cols$y, W = cols$w, off = cols$off %||% 0, C = 0, n = cols$n, cbind = cols$cbind, np = px + length(keys),
         table = TRUE, lin = lin, wls = wls, steps = steps,
         finite = function(theta) all(is.finite(theta$b)),
         mix = function(a, b) list(b = (a$b + b$b) / 2, fe = Map(xf_fe_table_mix, a$fe, b$fe)))
}

## Does the link give infinite FE for levels with an all-0 (all-1)
## response? fixest's rule.
xf_fe_bounds <- function(family) {
    list(zero = isTRUE(abs(family$linkinv(-100)) < 1e-15),
         one = isTRUE(abs(family$linkinv(100) - 1) < 1e-15))
}

## Entry point from glm_xtx(): `call` is its matched call, `env` its
## parent frame.
xf_fe_glm <- function(call, env, formula, family, data, control, contrasts, model, vcov, fixef.rm, dots) {
    cf <- xf_column_family(family)
    ## (arguments checked by glm_xtx(): checks.R)
    pf <- xf_fe_parse(formula)
    clv <- xf_fe_vcov_arg(vcov)
    fixef.rm <- xf_fe_rm_arg(fixef.rm, glm = TRUE)
    ## the design of the rows with complete variables, and the columns of the
    ## response, weights and offset (problem.R)
    P <- xf_problem(call, env, pf$main, data, contrasts, dots, family = cf, fe = pf$fe, cluster = clv)
    ## (remote data: the rows are selected in the database, where the
    ## values of the FE stay during the iterations: absorb_db.R)
    db <- inherits(P$x, "xtx_remote")
    rows <- if (db) xf_fe_rows_db(P, fixef.rm, xf_fe_bounds(family)) else xf_fe_rows(P, fixef.rm, xf_fe_bounds(family))
    res <- xf_fe_glm_estimate(rows$x, rows$cols, family, cf, control)
    if (db) {
        ## the values of the FE are read now (those of an FE with too many
        ## levels stay a table), with the levels; the codes of the rows, for
        ## the methods, are their keys matched to the levels
        vals <- xf_fe_values(res$est$fe)
        res$est$fe <- vals$fe
        rows$levels <- vals$levels
        rows$cols$codes <- lapply(seq_along(pf$fe), function(k) {
            if (is.numeric(vals$fe[[k]])) design_groups(rows$x, pf$fe[[k]], levels = vals$levels[[k]])
        })
    }
    ## (the fields of every GLM, then those of a fit with FE: its rank is
    ## that of the slopes, its rows those of the input stage)
    fit <- res$fit
    fe <- c(xf_fe_fields(res$est, pf, rows, clv, P$nall),
            list(nperfect = rows$nperfect, fixef.rm = fixef.rm, fe_iter = res$fe_iter, formula = formula))
    fit[names(fe)] <- fe
    xf_fit(fit, P, call, model, c("xtx_glm_fe", "xtx_glm"), "SQL iterations", rows)
}

## The fit (xf_fe_centered(): on the centered design when that is exact).
## Returns list(fit (the fields every GLM shares, xf_glm_result()), est
## (the last weighted least squares fit, of xf_fe_core(), with the slopes b
## and the FE values fe of the fit, and the cluster covariance), fe_iter).
xf_fe_glm_estimate <- function(x, cols, family, cf, control) {
    opts <- xf_fe_control()
    xf_fe_centered(x, cols, opts$center, function(x, cols, mo = NULL) {
        ck <- xf_glm_checks(cols, cf, NULL)
        ## aliasing: fixest's criterion, with feglm()'s collin.tol = 1e-9
        db <- !is.null(cols$keys)
        u <- if (db) xf_fe_units_db(x, cols, 1e-9, opts) else xf_fe_units(x, cols, 1e-9, opts)
        res <- xf_irls(u, cf, control, ck$n)
        if (is.null(res)) stop(xf_start_msg, call. = FALSE)
        est <- res$fit$est
        ## (the scores from the absorption operator of the last step)
        if (!is.null(cols$cl)) est <- xf_fe_cluster(est, cols$cl, if (!db) u$we(res$fit$theta))
        est$b <- replace(if (db) res$theta$b else res$theta[seq_along(est$b)], is.na(est$b), NA_real_)
        est$fe <- if (db) res$theta$fe else u$split(res$theta)$fe
        est$we <- est$absorb <- NULL
        list(fit = xf_glm_result(res, u, res, cols, family, cf, ck, control, TRUE), est = est, fe_iter = u$steps$iter)
    })
}
