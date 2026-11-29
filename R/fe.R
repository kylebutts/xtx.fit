## Linear models with absorbed fixed effects: lm_xtx(y ~ x | fe1 + fe2).
##
## The fit side: formula and arguments, and the fields of the fit (its
## methods: methods.R). The estimator (Frisch-Waugh-Lovell on aggregates, the
## reduced FE system and its solvers, the absorption operator, the removal
## of singletons) is in absorb.R: xf_fe_rows(), xf_fe_core(),
## xf_fe_uncenter(), xf_fe_fitted(), xf_fe_control().

## ---------------------------------------------------------------------------
## Formula and arguments

## Does the formula have a fixed-effect part (y ~ x | fe)?
xf_fe_has_bar <- function(formula) {
    if (!inherits(formula, "formula")) return(FALSE)
    rhs <- formula[[length(formula)]]
    is.call(rhs) && identical(rhs[[1L]], as.name("|"))
}

## Split `y ~ x | a + b^c` into the main formula and the FE terms (each a
## character vector of variable names, several for an interaction a^b).
xf_fe_parse <- function(formula) {
    rhs <- formula[[length(formula)]]
    if (!xf_fe_has_bar(formula))
        stop("The formula must have a fixed-effect part: y ~ x | fe.", call. = FALSE)
    ## (which variables `.` stands for is not defined with FE, in memory or
    ## remotely)
    if ("." %in% all.vars(formula))
        stop("`.` is not supported in a formula with fixed effects: name the variables.", call. = FALSE)
    main <- formula
    main[[length(formula)]] <- rhs[[2L]]
    split_plus <- function(e) {
        if (is.call(e) && identical(e[[1L]], as.name("+"))) {
            c(split_plus(e[[2L]]), split_plus(e[[3L]]))
        } else {
            list(e)
        }
    }
    split_hat <- function(e) {
        if (is.name(e)) return(as.character(e))
        if (is.call(e) && identical(e[[1L]], as.name("^")))
            return(c(split_hat(e[[2L]]), split_hat(e[[3L]])))
        stop("Fixed effects must be variable names or interactions a^b.", call. = FALSE)
    }
    fe <- lapply(split_plus(rhs[[3L]]), split_hat)
    names(fe) <- vapply(fe, paste, "", collapse = "^")
    fe <- fe[!duplicated(names(fe))]
    list(main = main, fe = fe)
}

## The cluster variable of `vcov`: NULL for "iid", else a column name.
xf_fe_vcov_arg <- function(vcov) {
    msg <- "`vcov` must be \"iid\" or a one-sided formula naming a cluster variable, such as ~firm."
    if (is.character(vcov) && length(vcov) == 1L) {
        if (identical(vcov, "iid")) return(NULL)
        stop(msg, call. = FALSE)
    }
    if (inherits(vcov, "formula") && length(vcov) == 2L) {
        if (is.name(vcov[[2L]])) return(as.character(vcov[[2L]]))
        stop("Only one-way clustering is supported: `vcov = ~cluster`, one variable.", call. = FALSE)
    }
    stop(msg, call. = FALSE)
}

## fixef.rm: for linear models "singleton" (or "perfect_fit", the same
## there) or "none"; for GLMs also "infinite_coef" and "perfect_fit"
## (default: singletons and levels with an infinite FE, as fixest).
xf_fe_rm_arg <- function(fixef.rm, glm = FALSE) {
    ok <- if (glm) c("perfect_fit", "singleton", "infinite_coef", "none") else c("singleton", "perfect_fit", "none")
    if (!checkmate::test_choice(fixef.rm, ok))
        stop(sprintf("`fixef.rm` must be %s.", paste(sprintf("\"%s\"", ok), collapse = ", ")), call. = FALSE)
    if (!glm && fixef.rm == "perfect_fit") fixef.rm <- "singleton"
    fixef.rm
}

## ---------------------------------------------------------------------------
## Labels of fixed effects (their codes: xf_fe_rows())

## Labels of FE levels, as fixest names them (a_b for interactions).
xf_fe_labels <- function(lv) {
    if (ncol(lv) == 1L) return(as.character(lv[[1L]]))
    do.call(paste, c(lapply(lv, as.character), sep = "_"))
}

## ---------------------------------------------------------------------------
## lm_xtx() with fixed effects
##
## The input stage is that of the fits without FE: the design of the rows
## with complete model variables, with the response and weights as columns
## (a model frame in memory; a remote frame remotely). In memory the rows
## are selected and the FE coded in R (xf_fe_rows()), and the sums of the
## estimator come from C kernels (xf_absorb()); remotely the rows are
## selected in the database, where the largest FE stays (xf_fe_rows_db(),
## xf_absorb_db()). The estimator (xf_fe_core()), the solver of the reduced
## system and the methods are the same code.

#' @section Fixed effects:
#' A formula `y ~ x | fe1 + fe2` absorbs fixed effects, as
#' [fixest::feols()]: each FE is a variable (a factor, character, integer or
#' numeric column) or an interaction `a^b`. The fit never builds the FE
#' dummies or demeans the rows: it solves the normal equations from sums
#' over rows (the design's products, sums within FE levels and crosstabs of
#' the FE), eliminating the largest FE exactly and solving for the others
#' by the cheapest of three solvers, chosen from their costs: a dense
#' factorization (few levels), or conjugate gradients on the reduced
#' system formed, with an incomplete Cholesky preconditioner, when it is
#' sparse (low mobility, such as workers who rarely change firms), or
#' without forming it, with a Jacobi preconditioner, when forming it would
#' cost more (high mobility, or many levels of the other FE per level of
#' the largest, as in long panels). The same code fits data in memory and remote
#' data (DuckDB tables or queries, Parquet), with identical results up to
#' rounding.
#'
#' * Rows: rows with a missing value in the model, FE or cluster variables
#'   are dropped, as are rows with zero weight and, with `fixef.rm =
#'   "singleton"` (default), singletons (rows alone in a level of some FE),
#'   iteratively, as `feols()` does. `fit$nsingletons` counts them.
#' * Coefficients: the intercept is absorbed; a column collinear with the
#'   FE or earlier columns is `NA` (fixest's rule: its residual variance is
#'   below `tol` times its variance; `tol` defaults to `1e-10`, as
#'   `collin.tol`). The residual variance comes from sums over rows; for a
#'   column within rounding of that threshold (about `2e-12` times its sum
#'   of squares) it is computed again from the data, one pass over the
#'   rows, so that the decision does not depend on rounding. One step of
#'   iterative refinement from the residuals is
#'   taken, and numeric variables far from zero are centered when that is
#'   an exact transform of the design, so that coefficients and standard
#'   errors stay accurate.
#' * Standard errors: `vcov = "iid"` (default) or `vcov = ~cl` (clustered by
#'   one variable), with fixest's default small sample corrections
#'   (`ssc(K.adj = TRUE, K.fixef = "nonnested", G.adj = TRUE)`); clustered
#'   tests in `summary()` use `t(G - 1)`. The cluster scores are corrected
#'   for FE not nested in the clusters. `fit$fe_dof` is the number of FE
#'   parameters counted (`sum(levels) - (number of FE - 1)`); `fit$fe_dof_exact`
#'   the exact rank of the FE (fixest's `K.exact = TRUE`), exact for one or
#'   two FE and for three or more when the reduced system was factored
#'   densely (the factorization gives its rank; when conjugate gradients
#'   are the cheaper solver, `NA`).
#' * Methods: those of a `lm_xtx` fit (class `c("xtx_lm_fe",
#'   "xtx_lm")`); `summary()` reports R-squared and within R-squared.
#'   `fixef()` (the generic of fixest or nlme, when loaded) returns the FE
#'   values, also in `fit$fixef`: one named vector per FE, normalized with
#'   one level per connected set of levels at zero in every FE but the
#'   largest (differences within a connected set are those of fixest).
#'   `predict(fit, newdata)` is `X b` plus the FE values of the rows' levels
#'   (`NA` for levels not in the fit). With remote data, `fitted()` and
#'   `predict()` return tables and `residuals()` a remote design, as for
#'   remote fits without FE. These methods read the source rows when called;
#'   keep the training source available and unchanged for in-sample results.
#' * Offsets (the `offset` argument and `offset()` terms) are subtracted
#'   from the response, as in [fixest::feols()]; `fitted()` and `predict()`
#'   include them.
#' * Not supported with FE: `subset`, `compress = TRUE`, `na.action`
#'   other than `na.omit` and `na.exclude` (in memory and remotely),
#'   `.` in the formula, `se.fit` and intervals in `predict()`, clustering
#'   by more than one variable.
#'   For remote data, the response and `weights` are column names,
#'   `DBI::SQL()` or R expressions, as without FE (expressions with no SQL
#'   translation are evaluated in R, in batches).
#' * Remote data: the largest FE stays in the database. The rows are
#'   selected there (singletons too), the sums within its levels and its
#'   crosstab with the other FE are temporary tables, and R solves the
#'   system over the levels of the other FE: memory grows with the
#'   coefficients, the levels of the other FE and the crosstab of the
#'   largest FE with them (as in memory), not with the rows. The values
#'   of an FE are read at the end when it has at most
#'   `getOption("xtx.fe_levels_max", 5e6)` levels; beyond, they stay in the
#'   database: `fit$fixef` holds the name of their table (columns `key`,
#'   the level, and `val`), and `fitted()`, `residuals()` and `predict()`
#'   on remote data of the same connection look them up there. The same
#'   holds for [glm_xtx()], whose FE values stay in the database
#'   during the iterations.
#' @param vcov With fixed effects: `"iid"` or a one-sided formula naming a
#'   cluster variable (`~firm`). Without fixed effects only `"iid"`.
#' @param fixef.rm With fixed effects: `"singleton"` (drop singletons
#'   iteratively, as [fixest::feols()]; `"perfect_fit"` is the same for a
#'   linear model) or `"none"`.
#' @examples
#' ## fixed effects (examples below: without)
#' set.seed(2)
#' panel <- data.frame(id = rep(1:100, each = 10), t = rep(1:10, 100), x = rnorm(1000))
#' panel$y <- panel$x + panel$id / 50 + rnorm(1000)
#' fe <- lm_xtx(y ~ x | id + t, panel, vcov = ~id)
#' summary(fe)
#' head(fe$fixef$id)
#'
#' @rdname lm_xtx
#' @name lm_xtx
NULL

## Entry point from lm_xtx(): `call` is its matched call, `env` its
## parent frame.
xf_fe_lm <- function(call, env, formula, data, contrasts, tol, model, vcov, fixef.rm, dots) {
    ## (arguments checked by lm_xtx(): checks.R; aliasing: fixest's
    ## criterion, residual variance below tol times the variance before the
    ## FE, with fixest's default collin.tol = 1e-10)
    pf <- xf_fe_parse(formula)
    clv <- xf_fe_vcov_arg(vcov)
    fixef.rm <- xf_fe_rm_arg(fixef.rm)
    ## the design of the rows with complete model variables, with the
    ## response and weights as columns (problem.R)
    P <- xf_problem(call, env, pf$main, data, contrasts, dots, fe = pf$fe, cluster = clv)
    ## the response the FE are fitted to: the response less the offset, on
    ## the rows of the fit (computed once when no row is dropped)
    z <- function(cols) if (is.null(cols$off)) cols$y else cols$y - cols$off
    z0 <- z(P$cols)
    ## (remote data: the rows are selected in the database, and the largest
    ## FE stays there: absorb_db.R)
    db <- inherits(P$x, "xtx_remote")
    rows <- if (db) xf_fe_rows_db(P, fixef.rm, finite = z0) else xf_fe_rows(P, fixef.rm, finite = z0)
    cols <- rows$cols
    cols$z <- if (NROW(rows$x) == NROW(P$x)) z0 else z(cols)
    est <- xf_fe_estimate(rows$x, cols, tol, !is.null(clv))
    if (db) {
        ## the levels come with the fit; the codes of the rows, for the
        ## methods, are their keys matched to the levels
        rows$levels <- est$levels
        rows$cols$codes <- lapply(seq_along(pf$fe), function(k) {
            if (is.numeric(est$fe[[k]])) design_groups(rows$x, pf$fe[[k]], levels = est$levels[[k]])
        })
    }
    w <- cols$w
    fit <- c(xf_fe_fields(est, pf, rows, clv, P$nall),
             list(sigma = sqrt(est$rss / est$df.residual), rss = est$rss, df.residual = est$df.residual,
                  nobs = est$nobs, tss = est$tss, tss_within = est$tss_within, weighted = !is.null(w),
                  sumlogw = if (is.null(w)) 0 else sum(log(w))))
    xf_fit(fit, P, call, model, c("xtx_lm_fe", "xtx_lm"), "SQL aggregates", rows)
}

## The fields of a fit with FE shared by lm_xtx() and glm_xtx(), from a fit
## of xf_fe_core() (`est`), the parsed formula (pf), the rows of the fit
## (`rows`, of xf_fe_rows()), the cluster variable (clv, or NULL) and the
## rows of the input stage (nall): the coefficients named by the columns of
## the design but the intercept, their unscaled covariance, the FE values
## named by level, the FE sizes and degrees of freedom, the rows removed,
## and the clustered covariance with what describes it.
xf_fe_fields <- function(est, pf, rows, clv, nall) {
    nm <- colnames(rows$x)[est$xcols]
    named <- function(V) {
        dimnames(V) <- list(nm, nm)
        V
    }
    fe <- est$fe
    lv <- rows$levels
    names(fe) <- names(lv) <- names(pf$fe)
    ## (values left in the database have no names: a table, by key)
    for (k in seq_along(fe)) if (is.numeric(fe[[k]])) names(fe[[k]]) <- xf_fe_labels(lv[[k]])
    out <- list(coefficients = stats::setNames(est$b, nm), cov.unscaled = named(est$bread), rank = est$rank,
                fixef = fe, fe_levels = lv, fe_vars = pf$fe, fe_sizes = stats::setNames(est$G, names(pf$fe)),
                fe_dof = est$fe_dof, fe_dof_exact = est$fe_dof_exact, fe_info = est$info,
                nsingletons = rows$nsingle, intercept = TRUE, compressed = FALSE, patterns = est$nobs, rows = nall,
                vcov_type = "iid")
    if (!is.null(clv))
        out[c("vcov_type", "cluster", "G_cluster", "vcov_cluster")] <-
            list("cluster", clv, est$G_cluster, named(est$vcov_cluster))
    out
}

## Clustered covariance of a fit of xf_fe_core() (`est`, which keeps
## its absorption operator), clusters `cl` (a grouping of
## xf_fe_rows()), weighted residuals `we`: the raw cluster scores
## of the operator with fixest's small sample correction; adds
## vcov_cluster and G_cluster to `est`.
xf_fe_cluster <- function(est, cl, we) {
    px <- length(est$xcols)
    kp <- est$kp
    rank <- est$rank
    G <- est$G
    n <- est$nobs
    if (!is.null(est$absorb$meat)) {
        ## (in the database: the sum of the outer products of the scores)
        sc <- est$absorb$meat(cl)
        Gc <- sc$G
        if (Gc < 2L) stop("Clustered standard errors need at least two clusters.", call. = FALSE)
        UU <- sc$meat[kp, kp, drop = FALSE]
    } else {
        Gc <- cl$G
        sc <- est$absorb$scores(we, cl)
        UU <- crossprod(sc$U[, kp, drop = FALSE])
    }
    nn <- !sc$nested
    K_cl <- rank + if (any(nn)) sum(G[nn]) - (sum(nn) - 1L) else 1L
    adj <- Gc / (Gc - 1) * (n - 1) / (n - K_cl)
    Vc <- matrix(NA_real_, px, px)
    if (rank) {
        bk <- est$bread[kp, kp, drop = FALSE]
        Vc[kp, kp] <- adj * bk %*% UU %*% bk
    }
    est$vcov_cluster <- Vc
    est$G_cluster <- Gc
    est
}

## The fit of a linear model with FE (xf_fe_core()), with the clustered
## covariance when `cluster`.
xf_fe_estimate <- function(x, cols, tol, cluster) {
    opts <- xf_fe_control()
    xf_fe_centered(x, cols, opts$center, function(x, cols, mo = NULL) {
        est <- xf_fe_core(x, cols, tol, opts, mo = mo)
        if (cluster) est <- xf_fe_cluster(est, cols$cl, est$we)
        list(est = est)
    }, moments = TRUE)$est
}

## A fit with FE on the design with numeric variables centered, when that
## is an exact transform of the design (design_center(), with the columns
## `cols` of the rows carried over to it), else on the design. run(x, cols,
## mo) fits a design and returns a list with `est`, a fit of xf_fe_core(),
## which is mapped back to the design (xf_fe_uncenter(); when the aliased
## columns do not allow it, the design itself is fitted).
##
## `moments`: whether run() is a least squares fit of z on x with weights
## w (those of `cols`), whose moments X'WX (xf_fe_design_moments()) decide
## the centering: the mean and spread of each numeric variable that is a
## column come from its sums in X'WX (design_center()), not from another
## pass over the rows. When no centering applies (the common case), run()
## receives those moments as `mo` and computes no others: one pass over
## the rows. When it applies, the centered design has moments of its own
## (two passes, as when the decision came from a sample of rows). A remote
## design decides from a sample of rows and never computes them here.
## Without `moments` (the steps of a GLM, whose weights change), mo is
## NULL and the decision comes from a sample of rows.
xf_fe_centered <- function(x, cols, center, run, moments = FALSE) {
    mo <- NULL
    get <- if (moments) function() {
        if (is.null(mo)) mo <<- xf_fe_design_moments(x, cols)
        mo$xtx
    }
    ctr <- if (center) design_center(x, cols, moments = get)
    if (!is.null(ctr)) {
        r <- run(ctr$x, ctr$cols)
        r$est <- xf_fe_uncenter(r$est, ctr)
        if (!is.null(r$est)) return(r)
    }
    run(x, cols, mo)
}
