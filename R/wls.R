## Weighted least squares on a design (in memory or remote): the least
## squares of the fits without fixed effects (xf_wls()), on the core of the
## fits with them (xf_fe_core(), absorb.R) with no FE to absorb.

## xf_wls() fits `z` on the columns of a design by weighted least squares,
## without forming the dense matrix: the moments X'WX and X'Wz, a pivoted
## Cholesky factor of them with the rule for aliased columns of the fits
## with fixed effects (a column is aliased when its residual variance after
## the columns kept before it is below `tol` times its variance), on the
## design with numeric variables centered when that is an exact transform
## of it. The same call works on a design in memory (columns are numeric
## vectors) and on a remote design (columns are xtx::design_column()s of
## it), with the same passes over the rows: none after the moments unless
## the design is badly conditioned or the residual sum of squares would
## cancel (see xf_fe_core()).
##
## `x`: a design (in memory or remote), unscaled. `z`: the response, one
## finite value per row. `w`: weights in the same form (finite and
## non-negative; rows with zero weight do not enter the fit), or NULL.
## `tol`: the tolerance for aliased columns. `intercept`: whether the model
## has one (the explained sum of squares `mss` is then around the weighted
## mean, as in summary.lm(), otherwise around zero). `sums`: also compute
## the residual and explained sums of squares (FALSE: the solution only, as
## the steps of a GLM need it). `center`: FALSE when the design is centered
## already (the steps of a GLM, centered once for the fit).
##
## Returns a list: `coefficients` (named by the columns, NA for aliased
## columns), `rank`, `cov.unscaled` (the inverse of X'WX on the kept
## columns, NA elsewhere), `nullspace` (for a rank deficient design, a
## basis of the null space of X, one column per aliased column; else NULL),
## `tol` and, with `sums`, `rss` (the weighted residual sum of squares),
## `mss` and `intercept`.
xf_wls <- function(x, z, w = NULL, tol = 1e-10, intercept = TRUE, sums = TRUE, center = TRUE) {
    p <- ncol(x)
    cn <- colnames(x)
    if (p == 0L) {
        rss <- xf_sums(if (is.null(w)) z^2 else col_ifelse(w > 0, w * z^2, 0))
        return(list(coefficients = numeric(0), rank = 0L, cov.unscaled = matrix(0, 0, 0), tol = tol, rss = rss,
                    mss = 0, intercept = intercept))
    }
    opts <- xf_fe_control()
    est <- xf_fe_centered(x, list(z = z, w = w, codes = list()), center && opts$center, function(x, cols, mo = NULL) {
        list(est = xf_fe_core(x, cols, tol, opts, resid_final = sums, mo = mo))
    }, moments = TRUE)$est
    V <- est$bread
    dimnames(V) <- list(cn, cn)
    out <- list(coefficients = stats::setNames(est$b, cn), rank = est$rank, cov.unscaled = V, tol = tol)
    out$nullspace <- est$nullspace
    if (!sums) return(out)
    ## the explained sum of squares: that of the moments, or, when the fit
    ## made a pass over the rows, the total (around the weighted mean with
    ## an intercept, around zero without) less the residual sum of squares
    mss <- est$mss %||% ((if (intercept) xf_tss(z, w) else est$yty) - est$rss)
    c(out, list(rss = est$rss, mss = max(mss, 0), intercept = intercept))
}

## The sum of squares of z around its weighted mean (weights w, or NULL).
xf_tss <- function(z, w) {
    s <- xf_sums(if (is.null(w)) z else w * z, if (is.null(w)) 0 * z + 1 else w)
    d2 <- (z - s[1L] / s[2L])^2
    xf_sums(if (is.null(w)) d2 else col_ifelse(w > 0, w * d2, 0))
}
