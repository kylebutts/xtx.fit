## The input stage of the fits (design_problem()): a formula and a data frame
## or remote data, a design matrix or a remote design, turned into the
## design of the rows used and the response, weights, offset and subset as
## columns over them (vectors in memory; in SQL remotely, or evaluated in R
## into a temporary table: design_remote_frame() of xtx), with one code path for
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
#'   [column_family()]: the response is then taken as [glm()] takes it (a
#'   factor, a two-column matrix of successes and failures), and its columns
#'   are returned as `cols`.
#' @param fe `NULL`, or a named list of character vectors: the variables of
#'   each fixed effect (several for an interaction). Rows with a missing value
#'   in them are dropped, and their values over the rows are returned as
#'   `keys` (for [design_absorb_rows()]).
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
#' @export
design_problem <- function(call, env, formula, data = NULL, contrasts = NULL, dots = list(), family = NULL,
                           fe = NULL, cluster = NULL, frame = NULL) {
    P <- if (inherits(formula, "xtx_matrix")) {
        xf_problem_design(xf_frame_arg(call, frame, "y"), xf_frame_arg(call, frame, "weights"),
                          xf_frame_arg(call, frame, "offset"), formula, family)
    } else if (inherits(formula, "xtx_remote")) {
        xf_problem_rdesign(formula, if (is.null(family)) call[["y"]] else xf_frame_arg(call, frame, "y"),
                           call[["weights"]], call[["offset"]], env, family)
    } else if (!is.null(data) && is_remote_source(data)) {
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
        resp <- list(args = list(y = y), present = character(), cbind = FALSE)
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
        resp <- xf_glm_remote_response(lhs, D$src$types, xf_con(D))
        xf_glm_check_arity(resp)
    }
    intercept <- attr(D$plan$terms, "intercept") > 0L && !isTRUE(D$plan$drop_intercept)
    r <- design_resolve(D, c(resp$args, list(weights = weights, offset = offset)), env)
    ## (a linear model names the expressions evaluated in R)
    if (is.null(family) && length(r$evaluated))
        message(xf_untranslated_msg(r$evaluated), ": evaluated in R, in batches of rows.")
    D <- r$x
    xf_glm_check_factor(resp, family)
    list(x = D, y = if (length(resp$present)) xf_glm_remote_factor(D, resp$present) else r$cols$y,
         w = r$cols$weights, off = r$cols$offset, resp = list(a = r$cols$a, b = r$cols$b, cbind = resp$cbind),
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

## Remotely: the remote design of the right-hand side, and the response,
## weights, offset and subset (linear models without FE) resolved as
## columns (design_remote_frame()), on the rows where the model, FE and cluster
## variables, the response, weights and offset are present, as the model
## frame in memory. A GLM's response: xf_glm_remote_response() (a factor
## as 0/1, the columns of cbind(a, b) as `resp`). The errors are those of
## the in-memory path, in its order (xf_remote_types()): the types of the
## columns before their SQL translation; the lengths (arguments evaluated
## in R that give matrices) and the response of a GLM or an FE fit once
## the rows are known.
xf_problem_remote <- function(call, env, formula, source, contrasts, dots, family, fe, cluster) {
    ## (the callers check the kind: checks.R of xtx.fit)
    na <- if (is.null(call$na.action)) "omit" else xf_problem_na_kind(eval(call$na.action, env))
    ## (unknown arguments first, as in memory)
    nms <- names(dots) %||% rep("", length(dots))
    if (any(!nms %in% xf_remote_keys))
        stop("Unknown arguments: ", paste(nms[!nms %in% xf_remote_keys], collapse = ", "), call. = FALSE)
    xf_need_duckdb()
    src <- design_source(source, dots$table, dots$sql)
    lm <- is.null(family) && is.null(fe)
    ## (the response, weights, offset and subset are evaluated in the
    ## formula's environment, as model.frame() does in memory)
    fenv <- environment(formula) %||% env
    tt <- stats::terms(formula, data = src$proto)
    if (attr(tt, "response") == 0L) stop("The formula has no response.", call. = FALSE)
    lhs <- attr(tt, "variables")[[attr(tt, "response") + 1L]]
    resp <- if (!is.null(family)) xf_glm_remote_response(lhs, src$types, src$holder$con)
            else list(args = list(y = lhs), present = character(), cbind = FALSE)
    ## a linear model has one response, as in memory (a matrix response
    ## evaluated in R gives the same error, design_remote_frame())
    mresp <- if (is.null(family)) "Multivariate responses are not supported."
    if (!is.null(mresp) && is.call(lhs) && identical(lhs[[1L]], as.name("cbind")) && length(lhs) > 2L)
        stop(mresp, call. = FALSE)
    tv <- xf_terms_vars(tt)
    offt <- lapply(attr(tt, "offset"), function(k) tv$exprs[[k]][[2L]])
    late <- xf_remote_types(src$types, resp$args$y, call$weights, call$offset, offt, family, lm)
    if (!is.null(late)) {
        ## (a response column of the wrong type, reported below as in
        ## memory: until then it only selects the rows where it is present)
        resp$extra <- c(resp$extra, as.character(resp$args$y))
        resp$args$y <- NULL
    }
    args <- c(resp$args, list(weights = call$weights, offset = call$offset, subset = if (is.null(family)) call$subset))
    r <- design_remote_frame(formula, src, args, fenv, dots, contrasts, logical = "subset",
                       present = unique(c(unlist(fe, use.names = FALSE), cluster, resp$present, resp$extra)),
                       na = na, mresp = mresp)
    D <- r$x
    ## weights or an offset with several columns: the errors of the
    ## in-memory path, with the number of rows used
    if (r$wk > 1L) stop(xf_scale_length_msg(D$n), call. = FALSE)
    if (r$offk > 1L) xf_offset_length(r$offk * D$n, D$n, lm)
    xf_glm_check_arity(resp)
    xf_glm_check_factor(resp, family)
    if (!is.null(late)) stop(late, call. = FALSE)
    y <- if (length(resp$present)) xf_glm_remote_factor(D, resp$present) else r$cols$y
    list(x = D, y = y, w = r$cols$weights, off = r$off, resp = list(a = r$cols$a, b = r$cols$b, cbind = resp$cbind),
         na.action = NULL, exclude = na == "exclude", rows = NULL, nall = D$n,
         terms = tt, formula = formula, contrasts = D$plan$contrasts,
         xlevels = D$plan$xlevels, env = fenv, intercept = attr(tt, "intercept") > 0L)
}

## The types of the columns that a fit on remote data takes as its
## response (`y`), `weights` and `offset` (and the expressions of its
## offset() terms, `offt`), checked before their SQL translation, with the
## errors of the in-memory path (lm(), glm(), model.offset()) in its order:
## a linear model's response (without FE), the weights, the offset. Only
## bare names of columns are checked here (an expression over a column of
## the wrong type fails when evaluated, as in memory). Returns the error of
## a response of the wrong type that the in-memory path reports later
## (with FE or for a GLM: after the lengths of the weights and offset), or
## NULL.
xf_remote_types <- function(types, y, weights, offset, offt, family, lm) {
    ty <- function(e) if (is.name(e) && as.character(e) %in% names(types)) types[[as.character(e)]] else NA_character_
    num <- c("double", "integer")
    yt <- ty(y)
    ## (a GLM's character, factor and logical responses are not `y`:
    ## xf_glm_remote_response())
    ymsg <- if (is.na(yt)) NULL
            else if (is.null(family)) { if (!yt %in% c(num, "logical")) "The response must be numeric." }
            else if (yt == "other") "The response must be numeric, logical or a factor."
    if (lm && !is.null(ymsg)) stop(ymsg, call. = FALSE)
    wt <- ty(weights)
    if (!is.na(wt) && !wt %in% num) stop("'weights' must be a numeric vector", call. = FALSE)
    omsg <- xf_offset_type_msg(ty(offset), vapply(offt, ty, ""))
    if (!is.null(omsg)) stop(omsg, call. = FALSE)
    ymsg
}

## The error of model.offset() for an `offset` argument and offset() terms
## of these column types (NA: not a column, taken as numeric), or NULL: the
## argument alone must be numeric; with offset() terms, model.offset()
## adds them up (`+` fails on text, gives NA on a factor) and the sum must
## be numeric.
xf_offset_type_msg <- function(arg, terms) {
    num <- c("double", "integer")
    if (!length(terms)) return(if (!is.na(arg) && !arg %in% num) "'offset' must be numeric")
    s <- if (is.na(arg)) "double" else arg
    for (t in terms) {
        if (is.na(t)) t <- "double"
        if ("character" %in% c(s, t)) return("non-numeric argument to binary operator")
        s <- if ("factor" %in% c(s, t)) "logical" else if ("other" %in% c(s, t)) "other"
             else if (s == "logical" && t == "logical") "integer" else "double"
    }
    if (!s %in% num) "'offset' must be numeric"
}

## The response of a remote GLM as arguments: list(args, present (a
## factor response), cbind, ncol (the columns of cbind()), extra (columns
## of cbind() beyond two, which only select rows)). cbind() of one column
## is that column, as a one-column matrix in memory (xf_glm_mem_cols();
## but cbind() of a factor gives its codes there: refused); of more than
## two, an error once the rows are known (xf_glm_check_arity()), as in
## memory.
xf_glm_remote_response <- function(lhs, types, con) {
    cols <- function(es) vapply(Filter(function(e) is.name(e) && as.character(e) %in% names(types), es),
                                as.character, "")
    if (is.call(lhs) && identical(lhs[[1L]], as.name("cbind"))) {
        if (length(lhs) == 2L && !(is.name(lhs[[2L]]) && isTRUE(types[as.character(lhs[[2L]])] == "factor")))
            return(xf_glm_remote_response(lhs[[2L]], types, con))
        if (length(lhs) < 3L)
            return(list(args = list(), present = character(), cbind = TRUE, ncol = length(lhs) - 1L,
                        extra = cols(as.list(lhs)[-1L])))
        return(list(args = list(a = lhs[[2L]], b = lhs[[3L]]), present = character(), cbind = TRUE,
                    ncol = length(lhs) - 1L, extra = cols(as.list(lhs)[-(1:3)])))
    }
    if (is.name(lhs) && isTRUE(types[as.character(lhs)] %in% c("character", "factor")))
        return(list(args = list(), present = as.character(lhs), cbind = FALSE))
    if (is.name(lhs) && isTRUE(types[as.character(lhs)] == "logical"))
        lhs <- DBI::SQL(sprintf("CAST(s.%s AS DOUBLE)", DBI::dbQuoteIdentifier(con, as.character(lhs))))
    list(args = list(y = lhs), present = character(), cbind = FALSE)
}

## cbind() with more than two columns (xf_glm_remote_response()): the
## error of the in-memory path (xf_glm_mem_cols()).
xf_glm_check_arity <- function(resp) {
    if (isTRUE(resp$cbind) && resp$ncol != 2L)
        stop("A two-column response needs two columns (successes and failures).", call. = FALSE)
}

## A character or factor response (xf_glm_remote_response()) needs a
## binomial family, as in memory (xf_glm_mem_cols()).
xf_glm_check_factor <- function(resp, k) {
    if (length(resp$present) && !is.null(k) && !k$binomial)
        stop("A factor response needs a binomial family.", call. = FALSE)
}

## A character or factor response as a column: 0 for the first level of the
## rows used, 1 for the others.
xf_glm_remote_factor <- function(D, col) {
    q <- xf_qi(D, col)
    vals <- xf_query(D, sprintf("SELECT DISTINCT s.%s AS v FROM (%s) AS s WHERE %s", q, D$src$select, D$filter))$v
    proto <- D$src$proto[[col]]
    f <- if (is.factor(proto)) factor(as.character(vals), levels = levels(proto)) else factor(vals)
    first <- DBI::dbQuoteString(xf_con(D), levels(droplevels(f))[1L])
    design_column(D, DBI::SQL(sprintf("CASE WHEN CAST(s.%s AS VARCHAR) = %s THEN 0 ELSE 1 END", q, first)))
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
#' @export
design_exclude <- function(x) {
    if (!inherits(x, "xtx_remote")) stop("`x` must be a remote design.", call. = FALSE)
    xf_remote_exclude(x)
}

## (see design_exclude())
xf_remote_exclude <- function(D) structure(list(design = D), class = "xtx_remote_exclude")

#' @rdname design_exclude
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

#' @rdname design_exclude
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


## na.action of remote data as one of "omit", "exclude", "fail", "pass"
## (the fits check it first, with their messages).
xf_problem_na_kind <- function(na.action) {
    if (is.null(na.action)) return("omit")
    for (nm in c("omit", "exclude", "fail", "pass")) {
        f <- get(paste0("na.", nm), envir = asNamespace("stats"))
        if (identical(na.action, f) || identical(na.action, paste0("na.", nm))) return(nm)
    }
    stop("`na.action` must be na.omit, na.exclude, na.fail, na.pass.", call. = FALSE)
}
