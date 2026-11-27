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
#' The fits reach 'xtx' only through its exported functions: the input
#' stage ([xtx::design_problem()]), the compression of rows that share a
#' design pattern ([xtx::design_patterns()]), weighted least squares
#' ([xtx::design_wls()]), the absorption of fixed effects
#' ([xtx::design_absorb()]) and the column helpers ([xtx::col_sums()], ...).
#' @keywords internal
"_PACKAGE"

#' @importFrom xtx absorb_control col_compute col_const col_ifelse
#'   col_irls_working col_pmax col_sums column_family design_absorb_fitted
#'   design_absorb_rows design_absorb_wls design_center design_exclude
#'   design_groups design_matrix design_output design_patterns design_problem
#'   design_resolve design_uncenter design_wls is_remote_source
#'   quadratic_diagonal
#' @importMethodsFrom xtx rowSums
#' @import stats
NULL
