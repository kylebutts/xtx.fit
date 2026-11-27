## Small helpers: a refinement loop, and the connection, quoting and
## queries of a remote design ('xtx' has the same under the names xtx_*).

## Iterative refinement, the one driver of qr() (xtx_qr_refine()) and of
## fits with fixed effects (xf_fe_refine() of xtx.fit): up to `steps` times, the
## residual of the current solution (`residual(sol)`: a pass over the rows,
## or the moments already computed) and the corrected solution
## (`correct(sol, r)`, list(sol, ...): `sol` and what the stopping rule
## needs); stops after a step when stop(step, r, it) is TRUE (each caller's
## rule). Returns list(sol, r = the residual the last step started from
## (NULL without steps), stopped).
xf_refine <- function(sol, residual, correct, steps, stop = function(step, r, it) FALSE) {
    r <- NULL
    for (it in seq_len(steps)) {
        r <- residual(sol)
        step <- correct(sol, r)
        sol <- step$sol
        if (stop(step, r, it)) return(list(sol = sol, r = r, stopped = TRUE))
    }
    list(sol = sol, r = r, stopped = FALSE)
}

xf_deparse2 <- function(x) {
    paste(deparse(x, width.cutoff = 500L, backtick = !is.symbol(x) && is.language(x)),
          collapse = " ")
}

## The expressions of a fit that SQL cannot compute, as one message:
## "weights `myfun(x)` cannot be translated to SQL (myfun() has no SQL
## translation)".
xf_untranslated_msg <- function(items) {
    nm <- names(items)[1L]
    sprintf("%s `%s` cannot be translated to SQL (%s)", nm, xf_deparse2(items[[1L]]$expr), items[[1L]]$reason)
}

## A column name argument (y, weights, group): check and quote.
xf_remote_column <- function(D, x, what, several = FALSE) {
    if (several) checkmate::assert_character(x, min.len = 1L, any.missing = FALSE, .var.name = what)
    else checkmate::assert_string(x, .var.name = what)
    miss <- setdiff(x, names(D$src$types))
    if (length(miss))
        stop(sprintf("`%s`: no column %s in the remote data.", what, paste0("`", miss, "`", collapse = ", ")),
             call. = FALSE)
    x
}

## Is `x` remote data: a DBI connection, or the paths of Parquet files (a
## character vector is never the data of a model frame)? The rule of
## xtx::design_matrix() and xtx::design_frame(). The input stage needs it
## before it calls design_frame(), since the calls differ: in memory, the
## call of model.frame() as lm() makes it; remotely, the variables of fixed
## effects, the contrasts and `table`, `sql`, `engine`, `chunk_size` too.
xf_is_remote_data <- function(x) {
    inherits(x, "DBIConnection") || (is.character(x) && length(x) > 0L && is.null(dim(x)))
}


## Operations on designs and columns written with the public interface of
## 'xtx' (base generics and col_*()), in the forms the fitting code uses.

## Columns side by side, without names (as cbind() of a list).
xf_cbind <- function(...) do.call(cbind, unname(list(...)))

## Column j of a column with several (a matrix in memory); a vector is its
## own only column.
xf_col <- function(x, j) if (xf_is_column(x) || is.matrix(x)) x[, j] else x

## Columns computed once (remotely: a projection, or with `table` a
## temporary table).
xf_freeze <- function(col, table = FALSE) col_compute(col, table = table)

## The design with its rows scaled by s (NULL: the design).
xf_scale <- function(x, s) if (is.null(s)) x else s * x

## The unchecked extremes of two columns known to have no missing values
## (remotely plain greatest() and least()).
xf_pmax <- function(a, b) col_pmax(a, b, checked = FALSE)
xf_pmin <- function(a, b) col_pmin(a, b, checked = FALSE)

## Functions of columns that base R cannot dispatch on (col_math() of xtx).
xf_pnorm <- function(x) col_math(x, "pnorm")
xf_qnorm <- function(x) col_math(x, "qnorm")
xf_dnorm <- function(x) col_math(x, "dnorm")
xf_pcauchy <- function(x) col_math(x, "pcauchy")
## the logarithm of values known to be positive
xf_log_positive <- function(x) col_math(x, "log_positive")
## lgamma() of values known to be positive (counts plus one)
xf_lgamma_positive <- function(x) if (xf_is_column(x)) col_math(x, "lgamma_positive") else lgamma(x)

## The sum of a column over the rows (NA when a value is missing).
xf_sum <- function(x) as.double(unname(col_sums(x)))

## Where a column is present (neither NA nor NaN).
xf_present <- function(x) !is.na(x)

## 1 where a condition is TRUE, 0 elsewhere (also where it is missing), to
## sum; with negate, 1 where it is not TRUE.
xf_count <- function(cond, negate = FALSE) {
    if (!xf_is_column(cond)) {
        if (anyNA(cond)) cond <- !is.na(cond) & cond
        return(if (negate) !cond else cond)
    }
    if (negate) col_ifelse(cond, 0, 1, missing = 1) else col_ifelse(cond, 1, 0, missing = 0)
}

## X'y of the rows as they are: remotely without the compression of rows
## that share a design pattern (y differs on every row).
xf_crossprod_rows <- function(x, y) {
    op <- options(xtx.remote_compress = FALSE)
    on.exit(options(op))
    crossprod(x, y)
}

## A name for a temporary table or view.
xf_tmp <- new.env(parent = emptyenv())
xf_tmp_name <- function(prefix) {
    if (is.null(xf_tmp$token))
        xf_tmp$token <- sprintf("%x%x", Sys.getpid(), as.integer((as.numeric(Sys.time()) * 1000) %% 1e9))
    xf_tmp$i <- (xf_tmp$i %||% 0) + 1
    sprintf("%s_f%08x%s", prefix, as.integer(xf_tmp$i), xf_tmp$token)
}
