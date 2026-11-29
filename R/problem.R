## The input stage of the fits (xf_problem()): a formula and a data frame
## or remote data, or a design matrix, turned into the design of the rows
## used and the response, weights and offset as columns over them (vectors
## in memory; in SQL remotely, or evaluated in R into a temporary table: the
## remote path of xtx::design_frame()), with one code path for linear
## models, GLMs and fixed effects. Also the na.action of a remote fit with
## na.exclude (xf_remote_exclude()).

## xf_problem() turns the arguments of a fit into the design of the rows
## used and the columns of those rows: numeric vectors in memory,
## xtx::design_column()s remotely (expressions with no SQL translation are
## evaluated in R, in batches, into a temporary table). A fitting function
## calls it with its matched call and runs the same code on what it returns,
## whatever the source of the data:
##  * a formula and a data frame: a model frame, as lm() and glm() build it
##    (`subset`, `weights`, `na.action` and `offset` of the call evaluated
##    as model.frame() evaluates them);
##  * a formula and remote data (a DuckDB connection, with `table` or `sql`
##    in `dots`, or Parquet paths): a remote design of the rows where no
##    model variable, argument or `fe`/`cluster` variable is missing;
##  * a design matrix, with `y`, `weights` and `offset` vectors (taken from
##    `frame`).
##
## Arguments: `call`, the matched call of the fit (`weights`, `offset`,
## `subset` and `na.action` are taken from it, unevaluated); `env`, the
## environment of the call; `formula`, a model formula (with fixed effects,
## that of the main terms) or a design matrix; `data`, a data frame, remote
## data or NULL; `contrasts`, as in model.matrix(); `dots`, the arguments of
## remote data given in `...` of the fit (xf_remote_keys; other names are an
## error); `family`, NULL for a linear model (a numeric response) or a
## xf_column_family() (the response is then taken as glm() takes it); `fe`,
## NULL or a named list of character vectors, the variables of each fixed
## effect (rows with a missing value in them are dropped, and their values
## over the rows returned as `keys`, for xf_fe_rows()); `cluster`, NULL or
## the name of a cluster variable (as `fe`); `frame`, the fit's own
## environment, from which the vectors given with a design matrix are taken.
##
## Returns a list: `x` (the design of the rows used), `cols` (the columns of
## the rows: the response `y`, the weights `w` and the offset `off`, or NULL;
## with `family`, as glm()'s `initialize` sees them, xf_glm_cols(): also the
## trials `n`, the columns `a` and `b` of a two-column response, the
## response as given `y0` and the flags `cbind` and `weighted`), `keys`
## (with `fe`), `frame` (the model frame, in memory), `na.action`, `exclude`
## (remotely, na.exclude), `rows`, `nall` (the number of rows used),
## `terms`, `formula`, `contrasts`, `xlevels`, `env` (the formula's
## environment), `intercept`, `offset_call` (the `offset` argument as
## given), `design` (whether the first argument was a design matrix), `fe`
## and `cluster`.
xf_problem <- function(call, env, formula, data = NULL, contrasts = NULL, dots = list(), family = NULL,
                       fe = NULL, cluster = NULL, frame = NULL) {
    design <- inherits(formula, "xtx_matrix")
    P <- if (design) {
        xf_problem_design(formula, xf_frame_arg(call, frame, "y"), xf_frame_arg(call, frame, "weights"),
                          xf_frame_arg(call, frame, "offset"), family)
    } else if (xf_is_remote_data(data)) {
        xf_malloc_tune()
        xf_problem_remote(call, env, formula, data, contrasts, dots, family, fe, cluster)
    } else {
        if (length(dots)) stop("Unknown arguments: ", paste(names(dots), collapse = ", "), call. = FALSE)
        xf_problem_memory(call, env, formula, contrasts, family, fe, cluster)
    }
    P$design <- design
    if (!design) P$offset_call <- call$offset
    if (!is.null(fe)) P$keys <- xf_fe_keys(P$x, fe, cluster, P$frame)
    ## the columns of the rows, from the response, weights and offset that
    ## every source returns in one form
    r <- xf_response(P$response, family)
    P$cols <- if (is.null(family)) {
        list(y = r$y, w = P$w, off = P$off)
    } else {
        xf_glm_cols(r$y, r$a, r$b, P$w %||% col_const(P$x, 1), P$off, family, r$cbind, weighted = !is.null(P$w))
    }
    P[c("response", "w", "off")] <- NULL
    ## (on a design no rows are dropped: missing values are errors)
    if (design && !is.null(family)) xf_glm_check_design(P$cols)
    P$fe <- fe
    P$cluster <- cluster
    P
}

## The value of argument `nm` of the fit whose environment is `frame` (NULL
## when it was not given): the vectors given with a design matrix, as the
## fit received them.
xf_frame_arg <- function(call, frame, nm) {
    if (is.null(call[[nm]])) return(NULL)
    get(nm, envir = frame)
}

## A design matrix and the vectors `y`, `weights` and `offset` (as lm.fit()
## and glm.fit() take them; for a GLM, `y` as glm() takes the response: a
## factor, a two-column matrix).
xf_problem_design <- function(x, y, weights, offset, family) {
    checkmate::assert_class(x, "xtx_matrix")
    n <- nrow(x)
    if (is.null(family)) {
        if (is.matrix(y) && ncol(y) == 1L) y <- drop(y)
        checkmate::assert_numeric(y, len = n)
    } else {
        if (is.null(y)) stop("Give the response as `y`.", call. = FALSE)
        if (NROW(y) != n) stop(sprintf("The response must have %d values.", n), call. = FALSE)
    }
    if (!is.null(weights)) checkmate::assert_numeric(weights, len = n)
    if (!is.null(offset)) checkmate::assert_numeric(offset, len = n)
    tt <- x$training_terms
    list(x = x, response = xf_response_memory(y), w = if (!is.null(weights)) as.double(weights),
         off = if (!is.null(offset)) as.double(offset), exclude = FALSE, nall = n,
         intercept = if (!is.null(tt)) attr(tt, "intercept") > 0L else "(Intercept)" %in% colnames(x))
}

## In memory: the model frame (with the FE and cluster variables, so that
## rows with a missing value in any of them are dropped), its terms,
## response (as in the frame: a vector, factor or matrix), weights, offset
## (offset() terms and the `offset` argument) and the design (with the
## frame's predvars).
xf_problem_memory <- function(call, env, formula, contrasts, family, fe, cluster) {
    mf <- call[c(1L, match(c("formula", "data", "subset", "weights", "na.action", "offset"), names(call), 0L))]
    ## (with FE, the formula of the main terms; the FE and cluster variables
    ## are extra variables of the frame, which model.frame() keeps, as the
    ## remote frame takes them)
    if (!is.null(fe)) mf$formula <- formula
    vars <- unique(c(unlist(fe, use.names = FALSE), cluster))
    for (i in seq_along(vars)) mf[[paste0(".xf", i)]] <- as.name(vars[i])
    mf$drop.unused.levels <- TRUE
    mf[[1L]] <- quote(xtx::design_frame)
    mf <- eval(mf, env)
    ## named by their variable (one that the model has already is dropped)
    ex <- match(sprintf("(.xf%d)", seq_along(vars)), names(mf))
    dup <- vars %in% names(mf)
    names(mf)[ex] <- vars
    if (any(dup)) mf[ex[dup]] <- NULL
    mt <- attr(mf, "terms")
    if (attr(mt, "response") == 0L) stop("The formula has no response.", call. = FALSE)
    resp <- xf_response_memory(mf[[1L]])
    if (is.null(family)) xf_response_check(resp, NULL)
    w <- as.vector(stats::model.weights(mf))
    if (!is.null(w) && !is.numeric(w)) stop("'weights' must be a numeric vector", call. = FALSE)
    ## (weights with several columns: the same error remotely)
    if (!is.null(w) && length(w) != nrow(mf)) stop(xf_scale_length_msg(nrow(mf)), call. = FALSE)
    off <- as.vector(stats::model.offset(mf))
    if (!is.null(off)) xf_offset_length(length(off), nrow(mf))
    ## (doubles: what the kernels read without a copy)
    if (!is.null(w) && !is.double(w)) w <- as.double(w)
    if (!is.null(off) && !is.double(off)) off <- as.double(off)
    X <- design_matrix(mt, mf, contrasts.arg = contrasts)
    list(x = X, response = resp, w = w, off = off, frame = mf, na.action = attr(mf, "na.action"), exclude = FALSE,
         rows = seq_len(nrow(mf)), nall = nrow(mf), terms = mt, formula = stats::formula(mt),
         contrasts = X$contrasts, xlevels = stats::.getXlevels(mt, mf), env = environment(mt),
         intercept = attr(mt, "intercept") > 0L)
}

## An offset of the wrong length (a matrix).
xf_offset_length <- function(noff, n) {
    if (noff != n)
        stop(gettextf("number of offsets is %d, should equal %d (number of observations)", noff, n), call. = FALSE)
}

## Remotely: the remote frame of the model (the remote path of
## xtx::design_frame()): the remote design of the right-hand side, and the
## response, weights, offset and subset (linear models) as
## columns, on the rows where the model, FE and cluster variables, the
## response, weights and offset are present, as the model frame in memory.
## The frame returns the response whatever its type (a factor, the columns
## of cbind(a, b)): what a fit makes of it is decided here
## (xf_response()). The errors are those of the in-memory path, in
## its order: a formula without a response and a linear model with
## several (seen on the formula, before the frame); in the frame, the types
## of the columns given as weights and offset, before their SQL
## translation; then the response of a linear model, the lengths (arguments
## evaluated in R that give matrices) and the response of a GLM, once the
## rows are known.
xf_problem_remote <- function(call, env, formula, source, contrasts, dots, family, fe, cluster) {
    ## (unknown arguments first, as in memory)
    nms <- names(dots) %||% rep("", length(dots))
    if (any(!nms %in% xf_remote_keys))
        stop("Unknown arguments: ", paste(nms[!nms %in% xf_remote_keys], collapse = ", "), call. = FALSE)
    lhs <- if (inherits(formula, "formula") && length(formula) == 3L) formula[[2L]]
    if (inherits(formula, "formula") && is.null(lhs)) stop("The formula has no response.", call. = FALSE)
    ## a linear model has one response, as in memory (a matrix response
    ## evaluated in R gives the same error, below)
    if (is.null(family) && is.call(lhs) && identical(lhs[[1L]], as.name("cbind")) && length(lhs) > 2L)
        stop("Multivariate responses are not supported.", call. = FALSE)
    ## the call of design_frame(): the formula (with FE, that of the main
    ## terms) and the data as values, `weights`, `offset`, `subset` (linear
    ## models) and `na.action` as the fit received them (evaluated in the
    ## formula's environment, as model.frame() does in memory), the FE and
    ## cluster variables as columns that must be present
    given <- intersect(c("weights", "offset", if (is.null(family)) "subset", "na.action"), names(call))
    fc <- as.call(c(list(quote(xtx::design_frame), formula = formula, data = source), as.list(call)[given],
                    lapply(unique(c(unlist(fe, use.names = FALSE), cluster)), as.name),
                    list(contrasts = contrasts), dots))
    fr <- eval(fc, env)
    if (!inherits(fr, "xtx_remote_frame")) stop("`data` is not remote data.", call. = FALSE)
    D <- fr$x
    tt <- fr$terms
    if (attr(tt, "response") == 0L) stop("The formula has no response.", call. = FALSE)
    if (is.null(family)) xf_response_check(fr$response, NULL)
    ## weights or an offset with several columns: the errors of the
    ## in-memory path, with the number of rows used
    if (fr$ncol[["weights"]] > 1L) stop(xf_scale_length_msg(D$n), call. = FALSE)
    if (fr$ncol[["offset"]] > 1L) xf_offset_length(fr$ncol[["offset"]] * D$n, D$n)
    list(x = D, response = fr$response, w = fr$weights, off = fr$offset,
         na.action = NULL, exclude = fr$na.action == "exclude", rows = NULL, nall = D$n,
         terms = tt, formula = formula, contrasts = fr$contrasts,
         xlevels = fr$xlevels, env = environment(formula) %||% env, intercept = attr(tt, "intercept") > 0L)
}

## The response of a source, in the form xtx::design_frame() returns that of
## remote data (`resp`: list(kind, ncol, ...); in memory,
## xf_response_memory()), which has any type, checked for a fit: a linear
## model (`k` NULL) takes a numeric or logical response of one column; a GLM
## also a factor (with a binomial family) or two columns. One set of
## messages for every source.
xf_response_check <- function(resp, k) {
    num <- resp$kind %in% c("numeric", "logical")
    if (is.null(k)) {
        ## (cbind() of a factor column: its codes, as in memory)
        one <- resp$kind == "matrix" && resp$ncol == 1L && length(resp$cols) == 1L
        if (!num && !one && !(resp$kind == "matrix" && resp$ncol > 1L))
            stop("The response must be numeric.", call. = FALSE)
        if (resp$ncol > 1L) stop("Multivariate responses are not supported.", call. = FALSE)
        return(invisible())
    }
    ## cbind() with other than two columns
    if (resp$kind == "matrix" && resp$ncol != 2L)
        stop("A two-column response needs two columns (successes and failures).", call. = FALSE)
    if (resp$kind == "factor" && !k$binomial) stop("A factor response needs a binomial family.", call. = FALSE)
    if (resp$kind == "other") stop("The response must be numeric, logical or a factor.", call. = FALSE)
    ## (an expression evaluated in R that gives a matrix: remotely the two
    ## columns are named)
    if (num && resp$ncol > 1L)
        stop("Remotely, give a two-column response as cbind() of two columns (successes and failures).",
             call. = FALSE)
    invisible()
}

## The response of a source as the columns of a fit: list(y, a, b, cbind).
## A character or factor response is 0 for its first level, 1 for the others
## (as glm() takes a factor); the two columns of a matrix response are `a`
## and `b`.
xf_response <- function(resp, k) {
    xf_response_check(resp, k)
    if (resp$kind == "matrix" && is.null(k)) return(list(y = resp$cols[[1L]], cbind = FALSE))
    if (resp$kind == "matrix") return(list(a = resp$cols[[1L]], b = resp$cols[[2L]], cbind = TRUE))
    list(y = if (resp$kind == "factor") col_ifelse(resp$y == resp$levels[1L], 0, 1) else resp$y, cbind = FALSE)
}


## The response of a model frame, or the one given with a design (a vector,
## a factor or character vector, or a matrix), in the form
## xtx::design_frame() returns that of remote data: list(kind, ncol, and `y`,
## `levels` or `cols`), with plain double vectors as columns. Not
## model.response(): on a large frame, turning compact row names into a
## character vector costs more than the fit; a plain double vector is not
## copied.
xf_response_memory <- function(Y) {
    plain <- function(v) {
        if (!is.null(attributes(v))) attributes(v) <- NULL
        if (!is.double(v)) storage.mode(v) <- "double"
        v
    }
    if (length(dim(Y)) == 1L) dim(Y) <- NULL
    if (is.matrix(Y) && ncol(Y) == 1L) Y <- Y[, 1L]
    num <- is.numeric(Y) || is.logical(Y)
    if (is.matrix(Y)) {
        if (!num) return(list(kind = "other", ncol = ncol(Y)))
        return(list(kind = "matrix", ncol = ncol(Y), cols = list(as.double(Y[, 1L]), as.double(Y[, 2L]))))
    }
    ## (a character response is a factor, as remotely)
    if (is.character(Y)) Y <- factor(Y)
    if (is.factor(Y)) return(list(kind = "factor", ncol = 1L, y = Y, levels = levels(Y)))
    if (!num) return(list(kind = "other", ncol = 1L))
    list(kind = "numeric", ncol = 1L, y = plain(Y))
}


## The keys of the FE (and of the clusters, when they are not an FE): the
## values of their variables over the rows of x (from `data` in memory).
xf_fe_keys <- function(x, fe, cluster, data = NULL) {
    list(fe = lapply(fe, function(v) design_key(x, v, data)),
         cl = if (!is.null(cluster) && is.na(match(cluster, names(fe)))) design_key(x, cluster, data))
}


## The na.action of a remote fit with na.exclude: results on the rows a fit
## used (remote tables, xtx::design_output()) are padded with the rows of
## the data that it dropped for missing values, as napredict() and naresid()
## pad vectors in memory. `D`: the remote design of the rows the fit could
## use, over the data (before rows were dropped for other reasons). Its
## napredict() and naresid() methods return a temporary view with the rows
## of the table and the dropped rows (with NULL results); other values are
## returned unchanged.
xf_remote_exclude <- function(D) structure(list(design = D), class = "xtx_remote_exclude")

#' @noRd
#' @exportS3Method stats::napredict
napredict.xtx_remote_exclude <- function(omit, x, ...) {
    if (!inherits(x, "xtx_remote_table")) return(x)
    D0 <- omit$design
    con <- attr(x, "connection")
    sel <- sprintf("SELECT * FROM %s UNION ALL BY NAME SELECT s.* FROM (%s) AS s WHERE NOT COALESCE(%s, FALSE)",
                   DBI::dbQuoteIdentifier(con, unclass(x)[1L]), D0$src$select, D0$filter)
    name <- xf_tmp_name("xtx_out")
    DBI::dbExecute(con, sprintf("CREATE TEMPORARY VIEW %s AS %s", DBI::dbQuoteIdentifier(con, name), sel))
    structure(name, class = "xtx_remote_table", connection = con, holder = attr(x, "holder"))
}

#' @noRd
#' @exportS3Method stats::naresid
naresid.xtx_remote_exclude <- function(omit, x, ...) napredict.xtx_remote_exclude(omit, x, ...)


## The response, prior weights, trials and offset as glm()'s initialize sees
## them (columns: vectors in memory, SQL remotely): y in [0, 1] and weights
## times trials for a two-column binomial response (a successes, b
## failures), y = 0 where the weight is 0. `weighted`: whether weights
## were given (w is then theirs, else 1); a two-column response is
## weighted by its trials.
xf_glm_cols <- function(y, a, b, w, off, k, cb, weighted) {
    y0 <- y
    if (cb) {
        if (!k$binomial)
            stop("A two-column response (successes and failures) needs a binomial family.", call. = FALSE)
        nt <- a + b
        y <- col_ifelse(nt == 0, 0, a / nt)
        w <- w * nt
    } else {
        nt <- col_const(y, 1)
        if (k$binomial) y <- col_ifelse(w == 0, 0, y)
    }
    ## (trials weight the rows of a two-column response; y0 the response as
    ## given)
    list(y = y, w = w, n = nt, off = off, cbind = cb, a = a, b = b, weighted = weighted || cb, y0 = y0)
}

## The checks of a fit on a design (no rows dropped): no missing response
## or weight, a finite offset.
xf_glm_check_design <- function(cols) {
    y <- if (cols$cbind) cols$a + cols$b else cols$y0
    s <- xf_sums(xf_count(is.na(y)),
                 if (cols$weighted && !cols$cbind) xf_count(is.na(cols$w)) else 0,
                 if (!is.null(cols$off)) xf_count(is.finite(cols$off), negate = TRUE) else 0)
    bad <- is.na(s) | s > 0
    if (bad[1L]) stop("NA/NaN/Inf in 'y'", call. = FALSE)
    if (bad[2L]) stop(xf_weights_msg, call. = FALSE)
    if (bad[3L]) stop("NA/NaN/Inf in 'offset'", call. = FALSE)
}
