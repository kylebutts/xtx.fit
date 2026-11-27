#' xtx.fit: linear and generalized linear models on 'xtx' design matrices
#'
#' [lm_xtx()] and [glm_xtx()] fit linear and generalized linear models, with
#' or without absorbed fixed effects (`y ~ x | fe1 + fe2`), from the
#' products of the design matrices of 'xtx' ([xtx::design_matrix()]),
#' without forming the dense model matrix. Results match [stats::lm()],
#' [stats::glm()], [fixest::feols()] and [fixest::feglm()] up to rounding.
#' The same code fits data frames, design matrices and remote data (DuckDB
#' tables or queries, Parquet files; see [remote_fits]).
#'
#' The package holds everything that is about fitting: the input stage,
#' weighted least squares, the absorption of fixed effects, GLM families as
#' functions of columns and the fits themselves. It reaches 'xtx' only
#' through its documented, exported functions: the design matrices, their
#' products and decompositions, the columns and groupings, the model frames
#' ([xtx::design_frame()]) and the compression of rows that share a design
#' pattern ([xtx::design_patterns()]).
#' @useDynLib xtx.fit, .registration = TRUE, .fixes = "C_"
#' @keywords internal
"_PACKAGE"

#' @importFrom xtx col_compute col_const col_ifelse col_math col_pmax
#'   col_pmin col_sums design_center design_column design_group_sums
#'   design_groups design_key design_matrix design_moments design_output
#'   design_patterns design_resolve design_subset design_threads
#'   group_crosstab group_lookup group_nested group_sums key_codes
#'   pivoted_chol quadratic_diagonal
#' @importMethodsFrom xtx rowSums
#' @import stats
NULL

## Small helpers that 'xtx' has under the same names (xtx_*): tests of the
## kinds of columns and groupings, and messages.

## a column of a remote design
xf_is_column <- function(x) inherits(x, "xtx_column")

## a grouping as integer codes (those of design_absorb_rows())
xf_is_codes <- function(x) inherits(x, "xtx_codes")

## a plain double vector: the kernels read it directly, without coercion
xf_plain <- function(x) is.double(x) && is.null(attributes(x))

## a grouping in memory whose codes the kernels read directly (an integer
## vector without attributes; the kernels that index by code check that the
## codes are in 1..G)
xf_plain_codes <- function(g) xf_is_codes(g) && is.integer(g$codes) && is.null(attributes(g$codes))

## Whether a fit on the centered design X T maps back to X: no kept column
## of X T uses an aliased column of X.
xf_uncenter_ok <- function(Tm, keep, al) !(length(al) && length(keep) && any(Tm[al, keep] != 0))

## The covariance T V T' of the coefficients mapped back.
xf_uncenter_cov <- function(Tk, V) Tk %*% V %*% t(Tk)

xf_scale_length_msg <- function(n) {
    sprintf("A design matrix can only be scaled by a number or a numeric vector of length %d (one value per row).", n)
}
