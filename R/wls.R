## Weighted least squares on a design (in memory or remote) with lm()'s
## pivoting: the least squares core of the fits (design_wls()), on the
## least squares solve of 'xtx' (its qr() of a design).

#' Weighted least squares on a design
#'
#' `design_wls()` fits `z` on the columns of a design by weighted least
#' squares, with the pivoting and the rule for aliased columns of
#' [stats::lm.fit()] (same tolerance, same `NA` pattern in the
#' coefficients), without forming the dense matrix: the factor comes from
#' [qr()][xtx::design_qr] of the scaled design (`sqrt(w) * x`), and the
#' coefficients are refined from the residuals. The same call works on a
#' design in memory (columns are numeric vectors) and on a remote design
#' (columns are [xtx::design_column()]s of it). This is the least squares core of
#' [lm_xtx()] and of the iterations of [glm_xtx()].
#'
#' Names may change before the first release.
#'
#' @param x A design: a `design_matrix`, or a remote design (see
#'   [xtx::design_remote]), unscaled.
#' @param z The response: a numeric vector with one value per row of `x`
#'   in memory, a [xtx::design_column()] of `x` for a remote design. Finite.
#' @param w Optional weights, in the same form as `z`: finite and
#'   non-negative; rows with zero weight do not enter the fit. `NULL` for
#'   none.
#' @param tol The tolerance for aliased columns, as in [stats::lm.fit()].
#' @param intercept Whether the model has an intercept: the explained sum
#'   of squares `mss` is then around the weighted mean (as in
#'   [summary.lm()]), otherwise around zero.
#' @param sums Also compute the residual and explained sums of squares
#'   (`FALSE`: the solution only, as the steps of a GLM need it).
#' @return A list: `coefficients` (named by the columns, `NA` for aliased
#'   columns), `rank`, `pivot`, `R` (the `p x p` upper factor of `X'WX`,
#'   columns in pivoted order), `tol` and, with `sums = TRUE`, `rss` (the
#'   weighted residual sum of squares), `mss` and `intercept`.
#' @examples
#' d <- data.frame(y = rnorm(50), x = rnorm(50), w = runif(50), f = gl(5, 10))
#' D <- xtx::design_matrix(y ~ x + f, d)
#' fit <- design_wls(D, d$y, d$w)
#' all.equal(fit$coefficients, coef(lm(y ~ x + f, d, weights = w)))
#' @export
design_wls <- function(x, z, w = NULL, tol = 1e-07, intercept = TRUE, sums = TRUE) {
    p <- ncol(x)
    cn <- colnames(x)
    if (p == 0L) {
        rss <- xf_sum(if (is.null(w)) z^2 else col_ifelse(w > 0, w * z^2, 0))
        return(list(coefficients = numeric(0),
                    rank = 0L, pivot = integer(0), R = matrix(0, 0, 0),
                    tol = tol, rss = rss, mss = 0, intercept = intercept))
    }
    ## (the primitives of xtx: columns are numeric vectors in
    ## memory, remote columns for a remote design)
    sw <- if (is.null(w)) NULL else sqrt(w)
    Y <- if (is.null(sw)) z else sw * z
    ## (remotely X'Y comes from the scan that computes X'X)
    q <- qr(xf_scale(x, sw), tol = tol, y = if (xf_is_column(Y)) Y)
    b <- xtx::qr.coef(q, Y)
    beta <- unname(b)
    attributes(beta) <- NULL
    beta[setdiff(seq_len(p), q$pivot[seq_len(q$rank)])] <- 0
    coef <- beta
    coef[setdiff(seq_len(p), q$pivot[seq_len(q$rank)])] <- NA_real_
    names(coef) <- cn
    ## (the weighted least squares steps of a GLM need only the solution)
    if (!sums) return(list(coefficients = coef, rank = q$rank, pivot = q$pivot, R = q$R, tol = tol))
    ## (remotely pending: its view is made only if xf_c_ls_sums() reads it,
    ## on the frame of z and w)
    f <- xf_mult(x, beta)
    ww <- if (is.null(w)) 1 else w
    ## w v^2, 0 for rows with zero weight (whose squares can overflow)
    wsq <- function(v) if (is.null(w)) v^2 else col_ifelse(w > 0, w * v^2, 0)
    mo <- attr(b, "moments")
    rss <- NULL
    if (!is.null(mo)) {
        ## from the moments of the solution, when the factorization has them
        ## (a remote design: no pass over its products): rss = z'Wz - b.h,
        ## mss = b'Gb - (sum w f)^2 / sum w, with the intercept column of G
        ## giving sum w f; xf_c_ls_sums() below when cancellation would
        ## cost accuracy
        zz <- if (is.null(w) && length(q$response_ss) == 1L) {
            c(q$response_ss, q$weight_sum)
        } else {
            xf_c_sums(wsq(z), ww + 0 * z)
        }
        bh <- sum(mo$b * mo$h)
        rss_m <- zz[1L] - bh
        ic <- match(which(colnames(x) == "(Intercept)"), q$pivot[seq_len(q$rank)])
        if (rss_m > 1e-6 * zz[1L] && (!intercept || !is.na(ic))) {
            rss <- rss_m
            mss <- if (intercept) bh - sum(mo$b * mo$G[, ic])^2 / zz[2L] else bh
            mss <- max(mss, 0)
        }
    }
    if (is.null(rss)) {
        ## (kernels.R: in memory one pass in C)
        s <- xf_c_ls_sums(z, f, w, intercept)
        rss <- s[1L]
        mss <- s[2L]
    }
    R <- q$R
    list(coefficients = coef, rank = q$rank, pivot = q$pivot, R = R, tol = tol,
         rss = rss, mss = mss, intercept = intercept)
}

