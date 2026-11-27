## Fused primitives of the fitting code: each computes, from columns, what
## the fit needs in one call. In memory, on plain double vectors (no
## attributes), one pass in C (src/kernels.c, whose arithmetic is that of
## the R code below, to the last bit); otherwise (other vectors in memory,
## remote columns) the primitives of 'xtx', which build SQL remotely. The
## fits call these and contain no branch on the backend.
##
## Tests: test_alloc.R (in memory and remote, against the generic code).

## The residual and explained sums of squares of a least squares fit, from
## the response z, the fitted values f and the weights w (NULL for none):
## rss = sum(w r^2) with r = z - f (0 for rows with zero weight, whose
## squares can overflow), mss = sum(w (f - fbar)^2) with fbar the weighted
## mean of f with an intercept, sum(w f^2) without one. c(rss, mss).
xf_c_ls_sums <- function(z, f, w, intercept) {
    if (xf_plain(z) && xf_plain(f) && (is.null(w) || xf_plain(w))) {
        ## (the kernel checks the lengths: one value per row)
        return(.Call(C_xf_ls_sums, z, f, w, isTRUE(intercept)))
    }
    ww <- if (is.null(w)) 1 else w
    wsq <- function(v) if (is.null(w)) v^2 else col_ifelse(w > 0, w * v^2, 0)
    r <- z - f
    rss <- xf_sum(wsq(r))
    mss <- if (intercept) {
        fbar <- if (is.null(w)) xf_c_mean(f) else xf_sum(w * f) / xf_sum(w)
        xf_sum(ww * (f - fbar)^2)
    } else {
        xf_sum(ww * f^2)
    }
    c(rss, mss)
}

#' The working weights and responses of IRLS
#'
#' `col_irls_working()` computes, from columns, the working weights and
#' responses of an iteration of iteratively reweighted least squares, with
#' the checks of [stats::glm.fit()], in one call: in memory one pass in C
#' over plain double vectors (the arithmetic of `glm.fit()`, to the last
#' bit), remotely SQL expressions and one query for the checks. With
#' `good = W > 0 & me != 0`, the working weights are `W me^2 / v` and the
#' working responses `(eta - off) + (y - mu) / me` where `good`, 0
#' elsewhere.
#'
#' Names may change before the first release.
#'
#' @param W The prior weights.
#' @param eta The linear predictor (with the offset).
#' @param mu The fitted means.
#' @param y The response.
#' @param off The offset (a column, or a number such as 0).
#' @param v The variance at `mu`.
#' @param me `d mu / d eta` at `eta`.
#' @param table Remotely, store the two columns in a temporary table (for
#'   columns that many queries read, such as those of a fit with fixed
#'   effects); otherwise they are computed once in a projection (see
#'   [xtx::col_compute()]).
#' @return A list: the working weights, the working responses (columns),
#'   and the counts of rows where `W > 0` and `v` is missing, `W > 0` and
#'   `v == 0`, `W > 0` and `me` is missing, `good`, and where a working weight
#'   or response is not finite.
#' @examples
#' cf <- column_family(poisson())
#' y <- c(0, 2, 5); eta <- log(c(1, 2, 4)); mu <- cf$linkinv(eta)
#' col_irls_working(1, eta, mu, y, 0, cf$variance(mu), cf$mu_eta(eta, mu))
#' @noRd
col_irls_working <- function(W, eta, mu, y, off, v, me, table = FALSE) {
    if (xf_plain(W) && xf_plain(eta) && xf_plain(mu) && xf_plain(y) && xf_plain(off) &&
        xf_plain(v) && xf_plain(me)) {
        ## (the kernel checks the lengths: 1 or length(eta))
        return(.Call(C_xf_glm_working, W, eta, mu, y, off, v, me))
    }
    good <- (W > 0) & (me != 0)
    wz <- xf_freeze(xf_cbind(col_ifelse(good, W * me * me / v, 0),
                               col_ifelse(good, (eta - off) + (y - mu) / me, 0)),
                     table = isTRUE(table))
    w2 <- xf_col(wz, 1L)
    z <- xf_col(wz, 2L)
    s <- xf_c_sums(xf_count((W > 0) & !xf_present(v)), xf_count((W > 0) & v == 0),
                  xf_count((W > 0) & !xf_present(me)), xf_count(good),
                  xf_count(is.finite(w2) & is.finite(z), negate = TRUE))
    list(w2, z, s)
}

## The deviance residuals of poisson(): 2 w (y log(y / m) - (y - m)) where
## y > 0, 2 m w elsewhere (`positive`: m > 0 by construction, so that the
## logarithm, reached only for y > 0, takes the fast ln of xf_log_positive()).
xf_c_poisson_dev <- function(y, m, w, positive = FALSE) {
    if (xf_plain(y) && xf_plain(m) && xf_plain(w)) {
        ## (the kernel checks the lengths: 1 or the longest)
        return(.Call(C_xf_poisson_dev, y, m, w))
    }
    lg <- if (positive) xf_log_positive else log
    col_ifelse(y > 0, 2 * w * (y * lg(y / m) - (y - m)), 2 * m * w)
}

## The weighted binomial log densities of the AIC (as binomial()$aic): m
## trials, y the proportion of successes, w the prior weights, mu the
## means.
xf_c_binomial_ll <- function(m, y, w, mu) {
    if (xf_plain(m) && xf_plain(y) && xf_plain(w) && xf_plain(mu)) {
        ## (the kernel checks the lengths: 1 or the longest)
        return(.Call(C_xf_binomial_ll, m, y, w, mu))
    }
    kk <- round(m * y)
    mm <- round(m)
    col_ifelse(m > 0, w / m, 0) *
        (xf_lgamma_positive(mm + 1) - xf_lgamma_positive(kk + 1) - xf_lgamma_positive(mm - kk + 1) +
         col_ifelse(kk > 0, kk * log(mu), 0) + col_ifelse(mm - kk > 0, (mm - kk) * log(1 - mu), 0))
}

## The column f plus the values of the fixed effects at the rows' levels:
## f + fe_1[codes_1] + ... + fe_K[codes_K] (codes: per FE, a xtx_c_codes()
## grouping, or, with `levels`, key columns matched to levels, as
## xtx_c_lookup() takes them; NA for a level out of range). With f an n x k
## column and each fe[[k]] a G_k x k matrix, k columns.
xf_c_fe_add <- function(f, fe, codes) {
    if (length(fe) && xf_plain(f) && all(vapply(fe, xf_plain, NA)) &&
        all(vapply(codes, xf_plain_codes, NA))) {
        ## (the kernel checks the lengths: one code per row)
        return(.Call(C_xf_fe_fitted_add, f, fe, lapply(codes, `[[`, "codes")))
    }
    for (k in seq_along(fe))
        f <- f + group_lookup(fe[[k]], codes[[k]])
    f
}

## The residuals of a fit with fixed effects and their sums, from the
## response z, the fitted values of the design xb, the weights w (NULL for
## none), the FE values fe and codes (per FE, a xtx_c_codes() grouping):
## with e = z - xf_c_fe_add(xb, fe, codes) and we = w e (e without
## weights), list(we, the sums of we within the levels of each FE (one
## G_k x 1 matrix per FE, as group_sums()), sum(we e)). In memory one
## pass (we comes as an n x 1 matrix, which products take without a copy);
## remotely one query for the sums (group_sums()).
xf_c_fe_resid <- function(z, xb, w, fe, codes) {
    if (xf_plain(z) && xf_plain(xb) && (is.null(w) || xf_plain(w)) && all(vapply(fe, xf_plain, NA)) &&
        all(vapply(codes, xf_plain_codes, NA))) {
        ## (the kernel checks the lengths and the codes)
        return(.Call(C_xf_fe_resid, z, xb, w, fe, lapply(codes, `[[`, "codes"),
                     vapply(codes, function(g) g$G, 1L)))
    }
    e <- z - xf_c_fe_add(xb, fe, codes)
    we <- if (is.null(w)) e else w * e
    gs <- group_sums(we, codes, total = we * e)
    list(we, gs$groups, gs$total)
}

## The rows per level of a xtx_c_codes() grouping, as doubles (`n`: those
## counts when known, as xtx_c_dense_codes() gives them in memory).
xf_p_groupcount <- function(group, n = NULL) {
    if (!is.null(n)) return(as.double(n))
    if (xf_plain_codes(group)) return(as.double(tabulate(group$codes, nbins = group$G)))
    group_sums(col_const(group$codes, 1), group)[, 1L]
}

## Columns computed once, together (xf_freeze() of their xf_cbind(): one
## frame remotely, so that they combine with each other): a list of the
## columns. In memory, the columns themselves (no copy).
xf_c_freeze_all <- function(..., table = FALSE) {
    a <- list(...)
    if (!any(vapply(a, xf_is_column, NA))) return(a)
    m <- xf_freeze(do.call(xf_cbind, a), table = table)
    lapply(seq_along(a), function(j) xf_col(m, j))
}

## Sums and lookups built on the primitives of 'xtx'.

## The mean of a column (in memory as mean() computes it).
xf_c_mean <- function(x) if (xf_is_column(x)) xf_sum(x) / NROW(x) else mean(x)

xf_c_lookup_flags <- function(flags, key) {
    if (xf_plain_codes(key)) return(lapply(seq_len(ncol(flags)), function(j) flags[, j][key$codes]))
    storage.mode(flags) <- "double"
    lk <- group_lookup(flags, key)
    lapply(seq_len(ncol(flags)), function(j) xf_col(lk, j) == 1)
}

## Sums over rows of several columns (vectors or numbers in memory; one
## query remotely): a number per argument.
xf_c_sums <- function(...) {
    a <- list(...)
    if (any(vapply(a, xf_is_column, NA))) return(unname(col_sums(...)))
    vapply(a, function(v) sum(v), 0)
}

