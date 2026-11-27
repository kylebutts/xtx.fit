## The input stage of the fits (design_problem()): a formula and a data frame
## or remote data, a design matrix or a remote design, turned into the
## design of the rows used and the response, weights, offset and subset as
## columns over them (vectors in memory; in SQL remotely, or evaluated in R
## into a temporary table: the remote path of xtx::design_frame()), with one code path for
## linear models, GLMs and fixed effects. Also design_exclude() (na.exclude
## remotely).

#' The input stage of a fit
#'
#' `design_problem()` turns the arguments of a fit (a formula and a data frame
#' or remote data, a design matrix, or a remote design, with the response,
#' weights, offset and subset) into the design of the rows used and the
#' response, weights and offset as columns over those rows: numeric vectors in
#' memory, [xtx::design_column()]s remotely (expressions with no SQL translation are
#' evaluated in R, in batches, into a temporary table). One code path serves
#' [lm_xtx()], [glm_xtx()] and fits with fixed effects: a fitting
#' function calls it with its matched call and runs the same code on what it
#' returns, whatever the source of the data.
#'
#' The sources:
#' * a formula and a data frame: a model frame, as [lm()] and [glm()] build
#'   it (`subset`, `weights`, `na.action` and `offset` of the call evaluated
#'   as [model.frame()] evaluates them);
#' * a formula and remote data (a DuckDB connection, with `table` or `sql` in
#'   `dots`, or Parquet paths): a remote design of the rows where no model
#'   variable, argument or `fe`/`cluster` variable is missing;
#' * a design matrix, with `y`, `weights` and `offset` vectors (taken from
#'   `frame`);
#' * a remote design, with `y`, `weights` and `offset` columns or expressions
#'   over its data.
#'
#' Messages are those of [lm()] (a numeric response, no `fe`) or [glm()]
#' (otherwise), in memory and remotely alike.
#'
#' Names may change before the first release.
#'
#' @param call The matched call of the fit ([match.call()]): `weights`,
#'   `offset`, `subset`, `na.action` and `y` are taken from it, unevaluated.
#' @param env The environment of the call (the fit's [parent.frame()]).
#' @param formula A model formula (with fixed effects, the formula of the
#'   main terms), a design matrix or a remote design.
#' @param data A data frame, remote data, or `NULL`.
#' @param contrasts As in [stats::model.matrix()].
#' @param dots The arguments of remote data given in `...` of the fit
#'   (`table`, `sql`, `engine`, `chunk_size`), as a named list; other names
#'   are an error ("Unknown arguments").
#' @param family `NULL` for a numeric response (a linear model), or a
#'   `column_family()`: the response is then taken as [glm()] takes it (a
#'   factor, a two-column matrix of successes and failures), and its columns
#'   are returned as `cols`.
#' @param fe `NULL`, or a named list of character vectors: the variables of
#'   each fixed effect (several for an interaction). Rows with a missing value
#'   in them are dropped, and their values over the rows are returned as
#'   `keys` (for `design_absorb_rows()`).
#' @param cluster `NULL`, or the name of a cluster variable (as `fe`).
#' @param frame The fit's own environment ([environment()]), from which the
#'   vectors given with a design matrix are taken.
#' @return A list of class `xtx_problem`: `x` (the design of the rows used),
#'   `y`, `w` and `off` (the response, weights and offset, or `NULL`), `cols`
#'   (with `family`: the response columns as [glm()]'s `initialize` sees
#'   them: `y`, `w`, `n` (trials), `off`, `cbind`, `a`, `b`, `weighted`,
#'   `y0`), `keys` (with `fe`), `frame` (the model frame, in memory),
#'   `na.action`, `exclude` (remotely, `na.exclude`), `rows`, `nall` (the
#'   number of rows used), `terms`, `formula`, `contrasts`, `xlevels`, `env`
#'   (the formula's environment), `intercept`, `offset_call` (the `offset`
#'   argument as given), `design` (whether the first argument was a design),
#'   `fe` and `cluster`.
#' @examples
#' d <- data.frame(y = rnorm(20), x = rnorm(20), w = runif(20))
#' fit <- function(formula, data, weights, ...) {
#'     design_problem(match.call(), parent.frame(), formula, data)
#' }
#' P <- fit(y ~ x, d, weights = w)
#' dim(P$x)
#' all.equal(P$w, d$w)
#' @noRd
design_problem <- function(call, env, formula, data = NULL, contrasts = NULL, dots = list(), family = NULL,
                           fe = NULL, cluster = NULL, frame = NULL) {
    P <- if (inherits(formula, "xtx_matrix")) {
        xf_problem_design(xf_frame_arg(call, frame, "y"), xf_frame_arg(call, frame, "weights"),
                          xf_frame_arg(call, frame, "offset"), formula, family)
    } else if (inherits(formula, "xtx_remote")) {
        xf_problem_rdesign(formula, if (is.null(family)) call[["y"]] else xf_frame_arg(call, frame, "y"),
                           call[["weights"]], call[["offset"]], env, family)
    } else if (xf_is_remote_data(data)) {
        xf_problem_remote(call, env, formula, data, contrasts, dots, family, fe, cluster)
    } else {
        if (length(dots)) stop("Unknown arguments: ", paste(names(dots), collapse = ", "), call. = FALSE)
        xf_problem_memory(call, env, formula, contrasts, family, fe, cluster)
    }
    P$design <- inherits(formula, c("xtx_matrix", "xtx_remote"))
    if (!P$design) P$offset_call <- call$offset
    if (!is.null(fe)) P$keys <- xf_fe_keys(P$x, fe, cluster, P$frame)
    if (!is.null(family)) {
        P$cols <- if (inherits(P$x, "xtx_remote")) {
            xf_glm_cols(P$y, P$resp$a, P$resp$b, if (is.null(P$w)) col_const(P$x, 1) else P$w, P$off, family,
                       P$resp$cbind, weighted = !is.null(P$w))
        } else {
            xf_glm_mem_cols(P$y, P$w, P$off, family)
        }
        ## (on a design no rows are dropped: missing values are errors)
        if (P$design) xf_glm_check_design(P$cols)
    }
    P$fe <- fe
    P$cluster <- cluster
    class(P) <- "xtx_problem"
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
xf_problem_design <- function(y, weights, offset, x, family) {
    checkmate::assert_class(x, "xtx_matrix")
    n <- nrow(x)
    if (is.null(family)) {
        if (is.matrix(y) && ncol(y) == 1L) y <- drop(y)
        checkmate::assert_numeric(y, len = n)
        y <- as.double(y)
    } else {
        if (is.null(y)) stop("Give the response as `y`.", call. = FALSE)
        if (NROW(y) != n) stop(sprintf("The response must have %d values.", n), call. = FALSE)
    }
    if (!is.null(weights)) checkmate::assert_numeric(weights, len = n)
    if (!is.null(offset)) checkmate::assert_numeric(offset, len = n)
    tt <- x$training_terms
    list(x = x, y = y, w = weights, off = offset, exclude = FALSE, nall = n,
         intercept = if (!is.null(tt)) attr(tt, "intercept") > 0L else "(Intercept)" %in% colnames(x))
}

## A remote design and its arguments `y`, `weights` and `offset`
## (unevaluated: columns, DBI::SQL() or R expressions over its data,
## resolved in env; a GLM's `y`: the names of one column, or two
## (successes and failures); NULL: the response of the design's formula).
xf_problem_rdesign <- function(D, y, weights, offset, env, family) {
    if (!is.null(D$scale)) stop("Fit an unscaled remote design, with `weights` naming a column.", call. = FALSE)
    intercept <- attr(D$plan$terms, "intercept") > 0L && !isTRUE(D$plan$drop_intercept)
    if (is.null(family)) {
        if (is.null(y)) {
            if (is.null(D$response))
                stop("With a remote design, give `y`, the name of one column (or use a design with a response).",
                     call. = FALSE)
            v <- D$vars[[D$response]]
            if (v$kind != "numeric")
                stop("The response of a remote fit must be a numeric variable with a SQL translation.", call. = FALSE)
            y <- DBI::SQL(v$sql)
        }
        r <- design_resolve(D, list(y = y, weights = weights, offset = offset), env)
        ## (a linear model names the expressions evaluated in R)
        if (length(r$evaluated))
            message(xf_untranslated_msg(r$evaluated), ": evaluated in R, in batches of rows.")
        resp <- list(y = r$cols$y, cbind = FALSE)
    } else {
        if (!identical(D$na, "omit"))
            stop("Fit a remote design built with `na.action = na.omit` (or from a formula).", call. = FALSE)
        lhs <- if (!is.null(y)) {
            xf_remote_column(D, y, "y", several = TRUE)
            if (length(y) == 2L) call("cbind", as.name(y[1L]), as.name(y[2L]))
            else if (length(y) == 1L) as.name(y)
            else stop("`y` must name one column, or two (successes and failures).", call. = FALSE)
        } else if (!is.null(D$response)) {
            D$vars[[D$response]]$expr
        } else {
            stop("With a remote design, give `y`, the name of the response column (or use a design with a response).",
                 call. = FALSE)
        }
        ## (the response by the types of its columns, as on remote data)
        r <- design_resolve(D, list(weights = weights, offset = offset), env, response = lhs)
        resp <- xf_remote_response(r$response, family)
    }
    D <- r$x
    list(x = D, y = resp$y, w = r$cols$weights, off = r$cols$offset, resp = resp[c("a", "b", "cbind")],
         exclude = FALSE, nall = D$n, contrasts = D$plan$contrasts, xlevels = D$plan$xlevels, env = env,
         intercept = intercept, offset_call = offset)
}

## In memory: the model frame (with the FE and cluster variables, so that
## rows with a missing value in any of them are dropped), its terms (of
## the main terms with FE), response (as lm() takes it; a GLM's as in the
## frame: a vector, factor or matrix), weights, offset (offset() terms and
## the `offset` argument) and the design (with the frame's predvars).
xf_problem_memory <- function(call, env, formula, contrasts, family, fe, cluster) {
    lm <- is.null(family) && is.null(fe)
    mf <- call[c(1L, match(c("formula", "data", "subset", "weights", "na.action", "offset"), names(call), 0L))]
    if (!is.null(fe)) {
        aug <- xf_fe_augment(formula, unique(c(unlist(fe, use.names = FALSE), cluster)))
        environment(aug) <- environment(formula)
        mf$formula <- aug
    }
    mf$drop.unused.levels <- TRUE
    mf[[1L]] <- quote(xtx::design_frame)
    mf <- eval(mf, env)
    mt <- attr(mf, "terms")
    if (!is.null(fe)) mt <- xf_fe_main_terms(mt, formula)
    if (attr(attr(mf, "terms"), "response") == 0L) stop("The formula has no response.", call. = FALSE)
    if (lm) {
        y <- xf_fit_response(mf)
        if (is.matrix(y)) stop("Multivariate responses are not supported.", call. = FALSE)
    } else {
        y <- mf[[1L]]
        if (!is.null(fe) && (is.numeric(y) || is.logical(y))) y <- xf_fit_response(mf)
    }
    w <- as.vector(stats::model.weights(mf))
    if (!is.null(w) && !is.numeric(w)) stop("'weights' must be a numeric vector", call. = FALSE)
    ## (weights with several columns: the same error remotely)
    if (!is.null(w) && length(w) != nrow(mf)) stop(xf_scale_length_msg(nrow(mf)), call. = FALSE)
    off <- as.vector(stats::model.offset(mf))
    if (!is.null(off)) xf_offset_length(length(off), NROW(y), lm)
    if (!lm) {
        if (!is.null(w)) w <- as.double(w)
        if (!is.null(off)) off <- as.double(off)
    }
    X <- design_matrix(mt, mf, contrasts.arg = contrasts)
    list(x = X, y = y, w = w, off = off, frame = mf, na.action = attr(mf, "na.action"), exclude = FALSE,
         rows = seq_len(nrow(mf)), nall = nrow(mf), terms = mt, formula = stats::formula(mt),
         contrasts = X$contrasts, xlevels = stats::.getXlevels(mt, mf), env = environment(mt),
         intercept = attr(mt, "intercept") > 0L)
}

## An offset of the wrong length (a matrix): the error of lm() for a
## linear model without FE, of glm() otherwise.
xf_offset_length <- function(noff, n, lm) {
    if (noff != n)
        stop(gettextf(if (lm) "number of offsets is %d, should equal %d (number of observations)"
                      else "number of offsets is %d should equal %d (number of observations)",
                      noff, n), call. = FALSE)
}

## The terms of the main formula of an FE fit, from those of its model
## frame (which has the FE and cluster variables too).
xf_fe_main_terms <- function(mt_aug, main) {
    labs <- attr(mt_aug, "term.labels")
    drop <- which(!labs %in% attr(stats::terms(main), "term.labels"))
    mt <- if (!length(drop)) {
        mt_aug
    } else if (length(drop) < length(labs)) {
        stats::drop.terms(mt_aug, drop, keep.response = TRUE)
    } else {
        ## no main term left: a formula with the response, offset() terms
        ## and the intercept
        tt <- stats::terms(main)
        nv <- length(attr(tt, "variables"))
        attr(tt, "predvars") <- attr(mt_aug, "predvars")[seq_len(nv)]
        attr(tt, "dataClasses") <- attr(mt_aug, "dataClasses")[seq_len(nv - 1L)]
        tt
    }
    environment(mt) <- environment(main)
    mt
}

## Remotely: the remote frame of the model (the remote path of
## xtx::design_frame()): the remote design of the right-hand side, and the
## response, weights, offset and subset (linear models without FE) as
## columns, on the rows where the model, FE and cluster variables, the
## response, weights and offset are present, as the model frame in memory.
## The frame returns the response whatever its type (a factor, the columns
## of cbind(a, b)): what a fit makes of it is decided here
## (xf_remote_response()). The errors are those of the in-memory path, in
## its order: a formula without a response and a linear model with
## several (seen on the formula, before the frame); in the frame, the types
## of the columns given as weights and offset, before their SQL
## translation; then the response of a linear model without FE, the lengths
## (arguments evaluated in R that give matrices) and the response of a GLM
## or an FE fit, once the rows are known.
xf_problem_remote <- function(call, env, formula, source, contrasts, dots, family, fe, cluster) {
    ## (unknown arguments first, as in memory)
    nms <- names(dots) %||% rep("", length(dots))
    if (any(!nms %in% xf_remote_keys))
        stop("Unknown arguments: ", paste(nms[!nms %in% xf_remote_keys], collapse = ", "), call. = FALSE)
    lm <- is.null(family) && is.null(fe)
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
    if (lm) xf_remote_response_check(fr$response, family)
    ## weights or an offset with several columns: the errors of the
    ## in-memory path, with the number of rows used
    if (fr$ncol[["weights"]] > 1L) stop(xf_scale_length_msg(D$n), call. = FALSE)
    if (fr$ncol[["offset"]] > 1L) xf_offset_length(fr$ncol[["offset"]] * D$n, D$n, lm)
    resp <- xf_remote_response(fr$response, family)
    list(x = D, y = resp$y, w = fr$weights, off = fr$offset, resp = resp[c("a", "b", "cbind")],
         na.action = NULL, exclude = fr$na.action == "exclude", rows = NULL, nall = D$n,
         terms = tt, formula = formula, contrasts = fr$contrasts,
         xlevels = fr$xlevels, env = environment(formula) %||% env, intercept = attr(tt, "intercept") > 0L)
}

## The response of a remote frame (`resp`: the `response` of
## xtx::design_frame() on remote data, or of xtx::design_resolve()), which
## has any type, checked for a fit: a linear model (`k` NULL) takes a
## numeric or logical response of one column; a GLM also a factor (with a
## binomial family) or cbind() of two columns. The messages are those of
## the in-memory path (xf_fit_response(), xf_glm_mem_cols()).
xf_remote_response_check <- function(resp, k) {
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

## The response of a remote frame as the columns of a fit: list(y, a, b,
## cbind). A character or factor response is 0 for the first level of the
## rows used, 1 for the others (as glm() takes a factor); the columns of
## cbind(a, b) are `a` and `b`.
xf_remote_response <- function(resp, k) {
    xf_remote_response_check(resp, k)
    if (resp$kind == "matrix" && is.null(k)) return(list(y = resp$cols[[1L]], cbind = FALSE))
    if (resp$kind == "matrix") return(list(a = resp$cols[[1L]], b = resp$cols[[2L]], cbind = TRUE))
    list(y = if (resp$kind == "factor") col_ifelse(resp$y == resp$levels[1L], 0, 1) else resp$y, cbind = FALSE)
}


## The response of a model frame, as model.response(mf, "numeric") but
## without names: on a large frame, turning compact row names into a
## character vector costs more than the fit.
xf_fit_response <- function(mf) {
    if (attr(attr(mf, "terms"), "response") == 0L) return(NULL)
    v <- mf[[1L]]
    if (!is.numeric(v) && !is.logical(v))
        stop("The response must be numeric.", call. = FALSE)
    if (is.null(dim(v))) {
        ## (no copy of a plain double vector)
        if (!is.null(attributes(v))) attributes(v) <- NULL
        if (!is.double(v)) storage.mode(v) <- "double"
    } else if (ncol(v) == 1L) {
        v <- as.double(v)
    }
    v
}


## The formula with variables added as terms (FE and cluster variables, for
## the model frame and the rows used).
xf_fe_augment <- function(main, vars) {
    rhs <- main[[length(main)]]
    for (v in vars) rhs <- call("+", rhs, as.name(v))
    main[[length(main)]] <- rhs
    main
}

## The keys of the FE (and of the clusters, when they are not an FE): the
## values of their variables over the rows of x (from `data` in memory).
xf_fe_keys <- function(x, fe, cluster, data = NULL) {
    list(fe = lapply(fe, function(v) design_key(x, v, data)),
         cl = if (!is.null(cluster) && is.na(match(cluster, names(fe)))) design_key(x, cluster, data))
}


#' na.exclude for remote fits
#'
#' `design_exclude()` is the `na.action` of a remote fit with
#' `na.action = na.exclude`: results on the rows a fit used (remote tables,
#' [xtx::design_output()]) are padded with the rows of the data that it dropped for
#' missing values, as [napredict()] and [naresid()] pad vectors in memory. Its
#' [stats::napredict()] and [stats::naresid()] methods return a temporary view
#' with the rows of the table and the dropped rows (with `NULL` results);
#' other values are returned unchanged.
#'
#' Names may change before the first release.
#'
#' @param x For `design_exclude()`, a remote design: the design of the rows
#'   the fit could use, over the data (before rows were dropped for other
#'   reasons). For the methods, a result of a fit: a `xtx_remote_table`, or
#'   any other value.
#' @param omit A `xtx_remote_exclude` object.
#' @param ... Not used.
#' @return `design_exclude()`: an object of class `xtx_remote_exclude`.
#'   The methods: a `xtx_remote_table` (the name of a temporary view), or `x`.
#' @noRd
design_exclude <- function(x) {
    if (!inherits(x, "xtx_remote")) stop("`x` must be a remote design.", call. = FALSE)
    xf_remote_exclude(x)
}

## (see design_exclude())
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

## The response of a model frame in memory (a vector, a factor or character
## vector, or a two-column matrix) as columns.
xf_glm_mem_cols <- function(Y, w, off, k) {
    if (length(dim(Y)) == 1L) dim(Y) <- NULL
    if (is.matrix(Y) && ncol(Y) == 1L) Y <- Y[, 1L]
    n <- NROW(Y)
    weighted <- !is.null(w)
    w <- if (is.null(w)) rep.int(1, n) else as.double(w)
    off <- if (!is.null(off)) as.double(off)
    if (is.matrix(Y)) {
        if (ncol(Y) != 2L) stop("A two-column response needs two columns (successes and failures).", call. = FALSE)
        return(xf_glm_cols(NULL, as.double(Y[, 1L]), as.double(Y[, 2L]), w, off, k, TRUE, weighted))
    }
    ## a character response is a factor, as remotely
    if (is.character(Y)) Y <- factor(Y)
    if (is.factor(Y)) {
        if (!k$binomial) stop("A factor response needs a binomial family.", call. = FALSE)
        Y <- Y != levels(Y)[1L]
    }
    if (!is.numeric(Y) && !is.logical(Y)) stop("The response must be numeric, logical or a factor.", call. = FALSE)
    y <- as.double(Y)
    attributes(y) <- NULL
    xf_glm_cols(y, NULL, NULL, w, off, k, FALSE, weighted)
}

## The checks of a fit on a design (no rows dropped): no missing response
## or weight, a finite offset. A missing weight has the error of a weight
## that is not finite ("NA/NaN/Inf in 'weights'", xf_glm_checks() of xtx.fit), in
## memory as remotely: glm() has no error of its own for it, and lm()'s
## "missing or negative weights not allowed" would contradict the GLM's
## "negative weights not allowed" for negative weights.
xf_glm_check_design <- function(cols) {
    y <- if (cols$cbind) cols$a + cols$b else cols$y0
    s <- xf_c_sums(xf_count(xf_present(y), negate = TRUE),
                  if (cols$weighted && !cols$cbind) xf_count(xf_present(cols$w), negate = TRUE) else 0,
                  if (!is.null(cols$off)) xf_count(is.finite(cols$off), negate = TRUE) else 0)
    bad <- is.na(s) | s > 0
    if (bad[1L]) stop("NA/NaN/Inf in 'y'", call. = FALSE)
    if (bad[2L]) stop("NA/NaN/Inf in 'weights'", call. = FALSE)
    if (bad[3L]) stop("NA/NaN/Inf in 'offset'", call. = FALSE)
}
