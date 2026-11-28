## Small helpers: operations on designs and columns in the forms the fitting
## code uses.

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

## The unchecked extremes of two columns known to have no missing values
## (remotely plain greatest() and least()).
xf_pmax <- function(a, b) col_pmax(a, b, checked = FALSE)
xf_pmin <- function(a, b) col_pmin(a, b, checked = FALSE)

## lgamma() of values known to be positive (counts plus one)
xf_lgamma_positive <- function(x) if (xf_is_column(x)) col_math(x, "lgamma_positive") else lgamma(x)

## Sums over the rows of several columns (vectors or numbers in memory; one
## query remotely): a number per argument, NA when a value is missing.
xf_sums <- function(...) unname(col_sums(...))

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
