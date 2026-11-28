## Fused primitives of the fitting code: each computes, from columns, what
## the fit needs in one call. In memory, on plain double vectors (no
## attributes), one pass in C (src/kernels.c, whose arithmetic is that of
## the R code below, to the last bit); otherwise (other vectors in memory,
## remote columns) the primitives of 'xtx', which build SQL remotely. The
## fits call these and contain no branch on the backend.
##
## Tests: test_kernels.R (in memory and remote, against the generic code).

## The working weights and responses of an iteration of iteratively
## reweighted least squares, with the checks of glm.fit(), in one call: in
## memory one pass in C over plain double vectors, remotely SQL expressions
## and one query for the checks. With good = W > 0 & me != 0, the working
## weights are W me^2 / v and the working responses (eta - off) + (y - mu) /
## me where `good`, 0 elsewhere.
##
## W: the prior weights; eta: the linear predictor (with the offset); mu:
## the fitted means; y: the response; off: the offset (a column, or a
## number such as 0); v: the variance at mu; me: d mu / d eta at eta.
## `table`: remotely, store the two columns in a temporary table (for
## columns that many queries read, such as those of a fit with fixed
## effects); otherwise they are computed once in a projection.
##
## Returns a list: the working weights, the working responses (columns),
## and the counts of rows where W > 0 and v is missing, W > 0 and v == 0,
## W > 0 and me is missing, `good`, and where a working weight or response
## is not finite.
xf_c_irls_working <- function(W, eta, mu, y, off, v, me, table = FALSE) {
    if (xf_plain(W) && xf_plain(eta) && xf_plain(mu) && xf_plain(y) && xf_plain(off) &&
        xf_plain(v) && xf_plain(me)) {
        ## (the kernel checks the lengths: 1 or length(eta))
        return(.Call(C_xf_glm_working, W, eta, mu, y, off, v, me))
    }
    good <- (W > 0) & (me != 0)
    wz <- col_compute(cbind(col_ifelse(good, W * me * me / v, 0), col_ifelse(good, (eta - off) + (y - mu) / me, 0),
                            deparse.level = 0),
                      table = isTRUE(table))
    w2 <- wz[, 1L]
    z <- wz[, 2L]
    s <- xf_sums(xf_count((W > 0) & is.na(v)), xf_count((W > 0) & v == 0),
                 xf_count((W > 0) & is.na(me)), xf_count(good),
                 xf_count(is.finite(w2) & is.finite(z), negate = TRUE))
    list(w2, z, s)
}

## The deviance residuals of poisson(): 2 w (y log(y / m) - (y - m)) where
## y > 0, 2 m w elsewhere (`positive`: m > 0 by construction, so that the
## logarithm, reached only for y > 0, takes the fast ln of col_math()).
xf_c_poisson_dev <- function(y, m, w, positive = FALSE) {
    if (xf_plain(y) && xf_plain(m) && xf_plain(w)) {
        ## (the kernel checks the lengths: 1 or the longest)
        return(.Call(C_xf_poisson_dev, y, m, w))
    }
    lg <- if (positive) function(x) col_math(x, "log_positive") else log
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
    if (!length(codes)) return(list(we, list(), xf_sums(we * e)))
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

## Sums and lookups built on the primitives of 'xtx'.

xf_c_lookup_flags <- function(flags, key) {
    if (xf_plain_codes(key)) return(lapply(seq_len(ncol(flags)), function(j) flags[, j][key$codes]))
    storage.mode(flags) <- "double"
    lk <- group_lookup(flags, key)
    lapply(seq_len(ncol(flags)), function(j) lk[, j] == 1)
}

