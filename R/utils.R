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

## The memory of a remote fit outside R: with the allocator of glibc (Linux),
## the blocks that DuckDB allocates and frees in a scan (256 KiB and more)
## come, after the first ones, from the heap rather than from mmap (glibc
## raises its mmap threshold as blocks are freed), and the heap does not
## shrink: one scan of a Parquet file with eleven columns and 1e7 rows left
## 680 MB resident for 7 MB in use (DuckDB 2.0, one thread), which later
## scans reuse but the process does not get back (malloc_trim() returns
## part of it). With the option xtx.malloc_mmap_threshold (bytes; 131072,
## glibc's initial threshold), applied at each remote fit, allocations of
## that size or more come from mmap and return to the system when freed.
## Not the default: it holds for the whole R process (large R vectors come
## from mmap too, at the cost of a system call each), which is the user's
## call. The environment variable MALLOC_MMAP_THRESHOLD_=131072, set
## before R starts, does the same.
xf_malloc_tune <- function() {
    b <- getOption("xtx.malloc_mmap_threshold")
    if (is.null(b)) return(invisible(FALSE))
    if (!checkmate::test_count(b) || b > .Machine$integer.max)
        stop("Option `xtx.malloc_mmap_threshold` must be a count of bytes.", call. = FALSE)
    invisible(.Call(C_xf_malloc_mmap_threshold, as.integer(b)))
}
