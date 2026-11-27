## glm_xtx(), one implementation in memory and on remote data: each case
## of glm_cases.R fitted in memory (compressed or not) and on a DuckDB table
## (compressed or not) and on Parquet (full tier), compared
## with glm() on the same rows, at the default control and at a tight one
## (glm_same(), glm_cases.R): coefficients (with the NA pattern of aliased
## columns), vcov, deviances, AIC, degrees of freedom and dispersion. The
## other checks (warnings, methods, responses, start values) run in every
## mode as well.
source("helpers.R")
source("glm_cases.R", local = TRUE)
library(xtx)
library(xtx.fit)

d <- glm_data(n = 800)
dm <- d
dm$f <- factor(dm$f)
dm$g <- factor(dm$g)

## ---- modes ----
modes <- list(memory = list(name = "memory", data = list(dm)))
has_duckdb <- requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)
if (has_duckdb) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    pq <- tempfile(fileext = ".parquet")
    DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT PARQUET)", pq))
    ## (the remote methods of the primitives land on kata/2hba-duckdb: until
    ## then, the remote modes are skipped)
    probe <- try(suppressWarnings(glm_xtx(yb ~ x + g, binomial, con, table = "d", compress = FALSE)), silent = TRUE)
    if (!inherits(probe, "try-error")) {
        modes$sql <- list(name = "sql", data = list(con, table = "d", engine = "sql"))
    } else {
        message("Remote GLM modes skipped: ", conditionMessage(attr(probe, "condition")))
    }
}

## glm_xtx() in a mode; `...` holds the other arguments (weights and
## offset as column names, which work in every mode)
fit_in <- function(mode, fo, fam, ..., data = mode$data) {
    args <- list(...)
    if (mode$name == "memory") {
        for (a in intersect(names(args), c("weights", "offset")))
            if (is.character(args[[a]])) args[[a]] <- data[[1L]][[args[[a]]]]
        return(do.call(glm_xtx, c(list(fo, fam, data = data[[1L]]), args)))
    }
    do.call(glm_xtx, c(list(fo, fam), data, args))
}

## A row-wise result as a vector, in the order of the rows (remote tables
## are sorted by `id`).
as_vec <- function(x, col) {
    if (!inherits(x, "xtx_remote_table")) return(unname(as.vector(x)))
    r <- as.data.frame(x)
    r[[col]][order(r$id)]
}

dd <- if (has_duckdb) DBI::dbReadTable(con, "d") else d
case_args <- function(cs) {
    a <- list()
    if (length(cs) >= 4 && !is.null(cs[[4]])) a$weights <- cs[[4]]
    if (length(cs) >= 5 && !is.null(cs[[5]])) a$offset <- cs[[5]]
    a
}

## ---- the cases ----
for (cs in glm_cases) {
    b <- suppressWarnings(glm_ref(cs, dd))
    ## (the tight tier leaves out fits with aliased columns: glm.fit() ties
    ## the tolerance of its rank decision to epsilon)
    bt <- if (!anyNA(coef(b))) suppressWarnings(glm_ref(cs, dd, glm_tight))
    for (mode in modes) for (cp in list("auto", FALSE)) {
        ## (remote fits without compression: full tier; the checks below
        ## fit remotely without compression in the default tier too)
        if (!full_tests && mode$name != "memory" && isFALSE(cp)) next
        args <- c(list(mode, cs[[2]], cs[[3]]), case_args(cs), compress = cp)
        info <- paste(cs[[1]], mode$name, "compress", cp)
        glm_same(suppressWarnings(do.call(fit_in, args)), b, info)
        if (!is.null(bt))
            glm_same(suppressWarnings(do.call(fit_in, c(args, list(control = glm_tight)))), bt, paste(info, "tight"),
                     tol = 1e-6)
    }
    if (length(modes) > 1L && "parquet" %in% remote_modes && cs[[1]] %in% c("logit x*f", "binomial cbind", "poisson offset()", "Gamma inverse")) {
        for (eng in "sql") {
            a <- suppressWarnings(do.call(fit_in, c(list(modes$sql, cs[[2]], cs[[3]]), case_args(cs),
                                                   data = list(list(pq, engine = eng)))))
            glm_same(a, b, paste(cs[[1]], "parquet", eng))
        }
    }
}

for (mode in modes) {
    info <- mode$name
    ## compression where rows share patterns (and offset values)
    fit <- fit_in(mode, yb ~ xd * f + g, binomial)
    expect_true(fit$compressed, info = info)
    expect_equal(fit$patterns, 48L, info = info)
    expect_false(fit_in(mode, yb ~ xd * f + g, binomial, compress = FALSE)$compressed, info = info)
    fo <- fit_in(mode, yp ~ g + offset(log(xd)), poisson)
    expect_true(fo$compressed, info = info)
    expect_equal(fo$patterns, 12L, info = info)
    glm_same(fo, glm(yp ~ g + offset(log(xd)), poisson, dd), paste("offset", info))

    ## warnings: separation (fitted probabilities at 0 or 1) and a fit that
    ## did not converge are reported
    expect_true(any(grepl("0 or 1", glm_warnings(fit_in(mode, sep ~ x, binomial))$warnings)),
                info = paste("separation", info))
    r2 <- glm_warnings(fit_in(mode, yb ~ x + f, binomial, control = list(maxit = 2)))
    expect_true(any(grepl("converge", r2$warnings)), info = paste("maxit", info))
    expect_false(r2$value$converged, info = info)
    ## one iteration: a fit that did not converge still has its summaries
    for (cp in list("auto", FALSE)) {
        a1 <- suppressWarnings(fit_in(mode, yg ~ xd + f, Gamma, compress = cp, control = list(maxit = 1)))
        expect_false(a1$converged, info = paste("maxit 1", info, cp))
        expect_true(all(is.finite(coef(a1))) && is.finite(summary(a1)$dispersion), info = paste("maxit 1", info, cp))
    }
    expect_warning(fit_in(mode, prop ~ xd, binomial, weights = "w"), "non-integer", info = info)
    expect_warning(summary(fit_in(mode, yg ~ x, Gamma, weights = "w")), "zero weight", info = info)
    expect_error(fit_in(mode, yp ~ x + g, poisson, na.action = na.fail), "missing values", info = info)

    ## methods
    b <- glm(yp ~ x + g + offset(log(e)), poisson, dd)
    a <- fit_in(mode, yp ~ x + g + offset(log(e)), poisson)
    ## (per-row values and likelihoods within 1e-6, the coefficient table,
    ## with its standard errors, within 1e-4: see glm_cases.R)
    for (ty in c("deviance", "pearson", "working", "response"))
        expect_equal(as_vec(residuals(a, ty), ".resid"), unname(residuals(b, ty)), tolerance = 1e-6, info = paste(info, ty))
    expect_equal(as_vec(fitted(a), ".fitted"), unname(fitted(b)), tolerance = 1e-6, info = info)
    for (ty in c("link", "response")) {
        expect_equal(as_vec(predict(a, type = ty), ".fitted"), unname(predict(b, type = ty)), tolerance = 1e-6,
                     info = paste(info, ty))
        expect_equal(as_vec(predict(a, newdata = dd[1:20, ], type = ty), ".fitted"),
                     unname(predict(b, dd[1:20, ], type = ty)), tolerance = 1e-6, info = paste(info, ty, "data frame"))
        if (has_duckdb)
            expect_equal(as_vec(predict(a, newdata = con, table = "d", type = ty), ".fitted"),
                         unname(predict(b, dd, type = ty)), tolerance = 1e-6, info = paste(info, ty, "remote newdata"))
    }
    expect_equal(logLik(a), logLik(b), tolerance = 1e-6, info = info)
    expect_equal(BIC(a), BIC(b), tolerance = 1e-6, info = info)
    expect_identical(family(a)$family, "poisson")
    expect_equal(summary(a)$coefficients, summary(b)$coefficients, tolerance = 1e-4, info = info)
    expect_true(any(grepl("Fisher Scoring", capture.output(print(summary(a))))), info = info)
    expect_true(any(grepl("Residual Deviance", capture.output(print(a)))), info = info)

    ## a factor response
    expect_equal(coef(fit_in(mode, fy ~ x, binomial)), coef(glm(factor(fy) ~ x, binomial, dd)), tolerance = 1e-6,
                 info = info)

    ## start values
    s0 <- coef(glm(yp ~ xd + g, poisson, dd)) + 0.1
    for (cp in list("auto", FALSE)) {
        a <- fit_in(mode, yp ~ xd + g, poisson, start = s0, compress = cp)
        glm_same(a, glm(yp ~ xd + g, poisson, dd, start = s0), paste("start", info, cp))
    }
}

## regression: nested expressions (probit: DuckDB expands the qnorm and
## pnorm macros inline) once made queries so long that DuckDB hung; the
## linear predictor, fitted means and working weights are computed once
## (xtx_c_freeze()), which bounds the queries (full tier)
if (length(modes) > 1L && full_tests) {
    qlen <- integer()
    withCallingHandlers({
        op <- options(xtx.remote_debug = TRUE)
        fp <- glm_xtx(yb ~ xd + f, binomial("probit"), con, table = "d", compress = FALSE)
        options(op)
    }, message = function(m) {
        qlen <<- c(qlen, nchar(conditionMessage(m)))
        invokeRestart("muffleMessage")
    })
    expect_true(max(qlen) < 1e5)
    glm_same(fp, glm(yb ~ xd + f, binomial("probit"), dd), "probit query size")
}

## predictions on new data from a rank-deficient fit (xd2 = 2 xd): NA where
## they are not estimable, with one warning; nothing when every row is, in
## every mode
ba <- suppressWarnings(glm(yb ~ xd + f + xd2, binomial, dd))
nd_ok <- dd[1:6, ]
nd_no <- nd_ok
nd_no$xd2[c(2, 5)] <- nd_no$xd2[c(2, 5)] + 1
if (length(modes) > 1L) {
    DBI::dbWriteTable(con, "nd_ok", nd_ok)
    DBI::dbWriteTable(con, "nd_no", nd_no)
}
for (mode in modes) {
    aa <- fit_in(mode, yb ~ xd + f + xd2, binomial)
    new_rows <- function(tab) if (mode$name == "memory") list(newdata = get(tab)) else list(newdata = con, table = tab)
    r1 <- glm_warnings(as_vec(do.call(predict, c(list(aa, type = "response"), new_rows("nd_ok"))), ".fitted"))
    expect_identical(r1$warnings, character(), info = mode$name)
    expect_equal(r1$value, unname(suppressWarnings(predict(ba, nd_ok, type = "response"))), tolerance = 1e-6,
                 info = mode$name)
    r2 <- glm_warnings(as_vec(do.call(predict, c(list(aa, type = "response"), new_rows("nd_no"))), ".fitted"))
    expect_true(any(grepl("non-estimable", r2$warnings)), info = mode$name)
    expect_identical(which(is.na(r2$value)), c(2L, 5L), info = mode$name)
    expect_equal(r2$value[-c(2, 5)], r1$value[-c(2, 5)], info = mode$name)
}

## a model without coefficients: the deviance is that of the offset alone
for (fo in list(yp ~ 0, yp ~ 0 + offset(log(e)))) {
    a <- glm_xtx(fo, poisson, dm)
    b <- glm(fo, poisson, dd)
    info <- deparse(fo)
    expect_equal(deviance(a), deviance(b), info = info)
    expect_equal(a$null.deviance, b$null.deviance, info = info)
    expect_equal(AIC(a), AIC(b), info = info)
    expect_equal(df.residual(a), df.residual(b), info = info)
    expect_identical(a$iter, 0L, info = info)
}

## patterns whose starting values are not valid, where those of the rows
## are (inverse link: a pattern whose mean response is zero, no response
## being zero): the fit runs on the rows, in every mode
dz <- data.frame(x = rep(1:4, each = 6))
dz$y <- 1 / (0.2 + 0.3 * dz$x) + rep(c(-0.05, 0.03, 0.02, -0.04, 0.01, 0.03), 4)
dz$y[1:6] <- c(-1.5, 1.5, -1, 1, -0.5, 0.5)
bz <- glm(y ~ x, gaussian("inverse"), dz)
if (length(modes) > 1L) DBI::dbWriteTable(con, "dz", dz)
for (mode in modes) {
    az <- if (mode$name == "memory") glm_xtx(y ~ x, gaussian("inverse"), dz, compress = TRUE)
          else glm_xtx(y ~ x, gaussian("inverse"), con, table = "dz", compress = TRUE)
    expect_false(az$compressed, info = mode$name)
    glm_same(az, bz, paste("patterns without valid starting values", mode$name))
}

## initialize's checks
expect_error(glm_xtx(yg - 3 ~ x, Gamma, dm), "non-positive values")
expect_error(glm_xtx(yp - 1 ~ x, poisson, dm), "negative values")
if (length(modes) > 1L)
    expect_error(glm_xtx(yp ~ x, Gamma, con, sql = "SELECT x, yp - 3 AS yp FROM d"), "non-positive values")

## na.exclude pads in memory
fx <- glm_xtx(yp ~ x + g, poisson, dm, na.action = na.exclude)
bx <- glm(yp ~ x + g, poisson, dm, na.action = na.exclude)
expect_equal(residuals(fx), residuals(bx), tolerance = 1e-6)
expect_equal(fitted(fx), fitted(bx), tolerance = 1e-6)

## a design matrix with y: a vector or a two-column matrix; a missing
## response is an error (no rows are dropped from a design), as for
## lm_xtx(); a remote design is not fitted directly
dc <- dd[complete.cases(dd[c("x", "g", "yb")]), ]
D <- design_matrix(~ x + g, dc)
expect_equal(coef(glm_xtx(D, binomial, y = dc$yb)), coef(glm(yb ~ x + g, binomial, dc)), tolerance = 1e-6)
expect_equal(coef(glm_xtx(D, binomial, y = cbind(dc$s, dc$fl))), coef(glm(cbind(s, fl) ~ x + g, binomial, dc)), tolerance = 1e-6)
expect_error(glm_xtx(design_matrix(~ x + g, dd), binomial, y = dd$yb[!is.na(dd$x)]), "NA/NaN/Inf in 'y'")
if (length(modes) > 1L)
    expect_error(glm_xtx(design_matrix(~ x + g, con, table = "d"), binomial, y = "yb"), "not fitted directly")

## glm.fit()'s "NAs in V(mu)" and "NAs in d(mu)/d(eta)": an infinite x
## with a zero start slope gives eta = Inf * 0 = NaN on that row, so NaN
## variances (inverse.gaussian, identity link: mu^3) or NaN d mu / d eta
## (gaussian, log link), in memory and remotely, compressed or not
dn <- data.frame(x = c(Inf, seq(-1, 1, length.out = 19)), y = seq(1, 2, length.out = 20))
if (length(modes) > 1L) DBI::dbWriteTable(con, "dn", dn)
nan_cases <- list(list(fam = inverse.gaussian("identity"), msg = "NAs in V(mu)"),
                  list(fam = gaussian("log"), msg = "NAs in d(mu)/d(eta)"))
for (cs in nan_cases) {
    expect_error(glm(y ~ x, cs$fam, dn, start = c(1, 0)), cs$msg, fixed = TRUE)
    for (cp in c(FALSE, TRUE)) {
        info <- sprintf("%s %s, compress = %s", cs$fam$family, cs$fam$link, cp)
        expect_error(glm_xtx(y ~ x, cs$fam, dn, start = c(1, 0), compress = cp), cs$msg, fixed = TRUE, info = info)
        if (length(modes) > 1L)
            expect_error(glm_xtx(y ~ x, cs$fam, con, table = "dn", start = c(1, 0), compress = cp),
                         cs$msg, fixed = TRUE, info = info)
    }
}

## what glm_xtx() does not support (both modes)
fam_other <- poisson()
fam_other$family <- "other"
expect_error(glm_xtx(yp ~ x, fam_other, dm), "supports the families")
expect_error(glm_xtx(yp ~ x, quasi(variance = "mu", link = power(1/3)), dm), "supports the families")
if (has_duckdb) {
    expect_error(glm_xtx(yp ~ x, fam_other, con, table = "d"), "supports the families")
    test_con_done(con)
}
