## update() for fits of lm_xtx() and glm_xtx(). When only `weights`,
## `offset`, `start` or `control` change, the fit runs again on the design
## and response it kept (`model = TRUE`), without rebuilding the design or
## copying rows: a bootstrap replicate is `update(fit, weights = counts)`.
## Anything else (a new formula or data, fixed effects, a remote design, a
## clustered covariance given as a formula, or a fit without its design)
## falls back to stats::update.default(), which evaluates the call again.

#' Update a fit, reusing its design
#'
#' `update()` on a fit of [lm_xtx()] or [glm_xtx()]. When only `weights`,
#' `offset`, `start` or `control` change, the model is fitted again on the
#' design and response kept in the fit, without rebuilding the design from
#' the data. The new `weights` and `offset` are numeric vectors with one value
#' per row of the fit (`nobs(object)` rows for an unweighted fit, after
#' missing values were removed). Otherwise, the call is evaluated again, as by
#' [stats::update()].
#'
#' @param object A fit of [lm_xtx()] or [glm_xtx()].
#' @param formula. Changes to the formula, as in [stats::update()].
#' @param ... Arguments to change, as in [stats::update()].
#' @param evaluate If `FALSE`, return the updated call.
#' @return A fit, as [lm_xtx()] or [glm_xtx()].
#' @examples
#' d <- data.frame(y = rpois(100, 2), x = rnorm(100))
#' fit <- glm_xtx(y ~ x, poisson, d)
#' # one bootstrap replicate: the resample as counts
#' w <- tabulate(sample(100, replace = TRUE), 100)
#' coef(update(fit, weights = w))
#' @export
update.xtx_fit <- function(object, formula., ..., evaluate = TRUE) {
    extras <- match.call(expand.dots = FALSE)$...
    if (!xf_update_reuses(object, missing(formula.), extras, evaluate)) {
        cl <- match.call()
        cl[[1L]] <- quote(stats::update.default)
        return(eval(cl, parent.frame()))
    }
    old <- object$call
    cl <- old
    drop <- c("data", "subset", "na.action", "contrasts", "table", "sql", "engine", "chunk_size")
    cl[intersect(names(cl), drop)] <- NULL
    cl$formula <- quote(.xf_design)
    cl$y <- quote(.xf_y)
    ## weights and offset: the new ones, else those the fit used
    ## (a NULL assigned to an absent element of a call is an error)
    for (nm in c("weights", "offset")) {
        val <- if (nm %in% names(extras)) extras[[nm]]
               else if (!is.null(object$data[[nm]])) as.name(paste0(".xf_", nm))
        if (!is.null(val)) cl[[nm]] <- val else if (nm %in% names(cl)) cl[[nm]] <- NULL
    }
    for (nm in intersect(names(extras), c("start", "control"))) cl[[nm]] <- extras[[nm]]
    env <- new.env(parent = parent.frame())
    env$.xf_design <- object$data$design
    env$.xf_y <- object$data$y
    env$.xf_weights <- object$data$weights
    env$.xf_offset <- object$data$offset
    fit <- eval(cl, env)
    ## the call of the new fit: the original one, with the changes
    old[names(extras)] <- extras
    fit$call <- old
    fit
}

## Can update() reuse the design kept in `object`?
xf_update_reuses <- function(object, no_formula, extras, evaluate) {
    keys <- names(extras)
    vc <- object$call$vcov
    isTRUE(evaluate) && no_formula && length(extras) > 0L &&
        !is.null(keys) && all(nzchar(keys)) && all(keys %in% c("weights", "offset", "start", "control")) &&
        inherits(object$data$design, "xtx_matrix") &&
        !inherits(object, c("xtx_lm_fe", "xtx_glm_fe")) &&
        !(is.call(vc) && identical(vc[[1L]], as.name("~")))
}
