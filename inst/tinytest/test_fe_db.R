## Fits with fixed effects on remote data: the largest FE stays in the
## database (absorb_db.R). The fits themselves are compared with those in
## memory in test_fe.R and test_remote_*.R; here, what is specific to the
## database: the values of the largest FE left there, the statements, the
## reduced system formed or not as in memory.
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
source("helpers.R")
library(xtx)
library(xtx.fit)

set.seed(11)
n <- 6000
d <- data.frame(x1 = rnorm(n) + 1e5, x2 = rnorm(n), id = sample(900, n, TRUE), yr = sample(6, n, TRUE),
                w = runif(n, 0.5, 2))
d$firm <- (d$id %/% 30 + rbinom(n, 1, 0.1) * sample(30, n, TRUE)) %% 30
d$y <- d$x1 - 0.5 * d$x2 + sin(d$id) + d$firm / 10 + d$yr / 4 + rnorm(n)
con <- test_con()
DBI::dbWriteTable(con, "d", d)
se <- function(m) sqrt(diag(vcov(m)))

## the values of the largest FE: read at the end, or left in the database
## beyond xtx.fe_levels_max levels; the fit is the same
for (fo in list(y ~ x1 + x2 | id + firm, y ~ x1 + x2 | id + firm + yr, y ~ x2 | id)) {
    info <- deparse(fo)
    m <- lm_xtx(fo, d, weights = w, vcov = ~firm)
    a <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm)
    ## (900 ids: beyond 100 levels; the firms and years are read)
    op <- options(xtx.fe_levels_max = 100)
    b <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm)
    options(op)
    expect_equal(coef(a), coef(m), tolerance = 1e-9, info = info)
    expect_equal(se(a), se(m), tolerance = 1e-9, info = info)
    expect_equal(coef(b), coef(a), tolerance = 1e-9, info = info)
    expect_equal(vcov(b), vcov(a), tolerance = 1e-9, info = info)
    expect_equal(sigma(b), sigma(m), tolerance = 1e-10, info = info)
    expect_identical(b$fe_sizes, m$fe_sizes, info = info)
    expect_true(is.numeric(a$fixef$id), info = info)
    expect_inherits(b$fixef$id, "xtx_fe_table", info = info)
    ## (the table: one row per level, the values of the fit in memory, with
    ## the constant of the centered design)
    tb <- DBI::dbGetQuery(con, sprintf("SELECT key, val FROM %s ORDER BY key", unclass(b$fixef$id)[1L]))
    expect_equal(tb$val, unname(m$fixef$id[as.character(tb$key)]), tolerance = 1e-7, info = info)
    for (k in setdiff(names(m$fixef), "id")) expect_equal(b$fixef[[k]], m$fixef[[k]], tolerance = 1e-7, info = info)
    expect_stdout(print(b$fixef$id), "fixed-effect values in the database")
    ## fitted values, residuals and predictions look the values up there
    tab <- function(v, col) sort(DBI::dbGetQuery(con, sprintf("SELECT * FROM %s", unclass(v)[1L]))[[col]])
    expect_equal(tab(fitted(b), ".fitted"), unname(sort(fitted(m))), tolerance = 1e-8, info = info)
    expect_equal(tab(predict(b, con, table = "d"), ".fitted"), unname(sort(predict(m, d))), tolerance = 1e-8, info = info)
    expect_error(predict(b, d), "are in the database", info = info)
}

## the crosstab is read and the reduced system formed or applied without
## being formed by the rule of the fit in memory (forced here: solver =
## "pcg", form_max 0 never formed, Inf always); the fit is the same
for (fo in list(y ~ x1 + x2 | id + firm, y ~ x1 + x2 | id + firm + yr)) {
    m <- lm_xtx(fo, d, weights = w, vcov = ~firm)
    for (cs in list(list(fm = 0, pc = "auto", formed = FALSE), list(fm = Inf, pc = "auto", formed = TRUE),
                    list(fm = 0, pc = "ichol", formed = TRUE))) {
        info <- paste(deparse(fo), cs$fm, cs$pc)
        op <- options(xtx.fe_solver = "pcg", xtx.fe_form_max = cs$fm, xtx.fe_precond = cs$pc)
        a <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm)
        mm <- lm_xtx(fo, d, weights = w, vcov = ~firm)
        options(op)
        expect_identical(a$fe_info$formed, cs$formed, info = info)
        expect_identical(mm$fe_info$formed, cs$formed, info = info)
        expect_identical(a$fe_info$solver, "pcg", info = info)
        expect_identical(a$fe_info$m, mm$fe_info$m, info = info)
        ## (the years, an FE with few levels, are not in the crosstab read:
        ## below)
        if (length(m$fe_vars) == 2L) expect_identical(a$fe_info$nnz_N, mm$fe_info$nnz_N, info = info)
        expect_equal(coef(a), coef(m), tolerance = 1e-9, info = info)
        expect_equal(se(a), se(m), tolerance = 1e-9, info = info)
        expect_equal(sigma(a), sigma(m), tolerance = 1e-10, info = info)
        for (k in names(m$fixef)) expect_equal(a$fixef[[k]], m$fixef[[k]], tolerance = 1e-7, info = paste(info, k))
    }
}

## the FE with few levels (the years: 6 levels, 6 x 36 levels of the others
## at most the 900 ids) are left out of the crosstab read, their part of
## the reduced system aggregated in the database; with
## xtx.fe_small_max = 0, every FE is read, as in memory. The same fit;
## with the years alone besides the ids, no crosstab is read.
for (fo in list(y ~ x1 + x2 | id + firm + yr, y ~ x1 + x2 | id + yr)) {
    info <- deparse(fo)
    mm <- lm_xtx(fo, d, weights = w, vcov = ~firm)
    op <- options(xtx.fe_small_max = 0)
    a0 <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm)
    options(op)
    a1 <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm)
    expect_identical(a0$fe_info$nnz_N, mm$fe_info$nnz_N, info = info)
    expect_true(a1$fe_info$nnz_N < a0$fe_info$nnz_N, info = info)
    if (length(mm$fe_vars) == 2L) expect_identical(a1$fe_info$nnz_N, 0L, info = info)
    expect_identical(a1$fe_info$m, a0$fe_info$m, info = info)
    expect_identical(a1$fe_info$ncomp, a0$fe_info$ncomp, info = info)
    expect_equal(coef(a1), coef(a0), tolerance = 1e-10, info = info)
    expect_equal(vcov(a1), vcov(a0), tolerance = 1e-10, info = info)
    expect_equal(sigma(a1), sigma(a0), tolerance = 1e-12, info = info)
    for (k in names(mm$fixef)) expect_equal(a1$fixef[[k]], a0$fixef[[k]], tolerance = 1e-8, info = paste(info, k))
    ## the crosstab read in chunks of its columns (a few hundred entries
    ## each here): the same matrix, the same fit (up to the order of the
    ## sums in the database, which differs from run to run)
    op <- options(xtx.fe_n1_chunk = 300)
    a2 <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm)
    a3 <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm, fixef.rm = "none")
    options(op)
    a4 <- lm_xtx(fo, con, table = "d", weights = w, vcov = ~firm, fixef.rm = "none")
    expect_identical(a2$fe_info$nnz_N, a1$fe_info$nnz_N, info = info)
    expect_equal(coef(a2), coef(a1), tolerance = 1e-10, info = info)
    expect_equal(vcov(a2), vcov(a1), tolerance = 1e-10, info = info)
    expect_equal(coef(a3), coef(a4), tolerance = 1e-10, info = info)
}
## (a chunk of the crosstab per statement: more statements for a large
## crosstab)
op <- options(xtx.fe_n1_chunk = 300)
nq <- count_queries(lm_xtx(y ~ x1 + x2 | id + firm, con, table = "d"))$count
options(op)
expect_true(nq > count_queries(lm_xtx(y ~ x1 + x2 | id + firm, con, table = "d"))$count)

## singletons are removed in the database, as in memory
ds <- d
ds$id[1:40] <- 10000 + 1:40
DBI::dbWriteTable(con, "ds", ds)
m <- lm_xtx(y ~ x1 + x2 | id + firm, ds)
a <- lm_xtx(y ~ x1 + x2 | id + firm, con, table = "ds")
expect_true(m$nsingletons >= 40L)
expect_identical(a$nsingletons, m$nsingletons)
expect_equal(nobs(a), nobs(m))
expect_equal(coef(a), coef(m), tolerance = 1e-9)
expect_equal(a$fixef$id, m$fixef$id, tolerance = 1e-7)
expect_equal(unname(sort(DBI::dbGetQuery(con, sprintf("SELECT * FROM %s", unclass(fitted(a))[1L]))$.fitted)),
             unname(sort(fitted(m))), tolerance = 1e-8)
test_con_done(con)

## The statements: the columns of the design are read as such
## (xtx::design_columns(): no variable times zero added to each column, as
## products with unit vectors would), and the residual pass has one grouping
## set per other FE, the totals (rss, X'We) taken from the sets of the FE
## with the fewest levels: with one, two or three other FE the residual sum
## of squares and the fit are those in memory, with a factor and an
## interaction among the columns too
dq <- d
dq$f <- factor(sample(c("a", "b", "c"), n, TRUE))
dq$g4 <- sample(4, n, TRUE)
DBI::dbWriteTable(con, "dq", dq)
for (fo in list(y ~ x1 + x2 | id, y ~ x1 + x2 | id + firm, y ~ x1 + x2 | id + firm + yr, y ~ x1 + x2 | id + firm + yr + g4,
                y ~ x2 * f + x1 | id + yr)) {
    info <- deparse(fo)
    m <- lm_xtx(fo, dq, weights = w)
    sql <- character()
    op <- options(xtx.remote_debug = TRUE, xtx.fe_refine = 2L)
    a <- withCallingHandlers(lm_xtx(fo, con, table = "dq", weights = w), message = function(msg) {
        sql <<- c(sql, conditionMessage(msg))
        invokeRestart("muffleMessage")
    })
    options(op)
    expect_equal(coef(a), coef(m), tolerance = 1e-9, info = info)
    expect_equal(a$rss, m$rss, tolerance = 1e-10, info = info)
    expect_equal(sigma(a), sigma(m), tolerance = 1e-10, info = info)
    expect_equal(se(a), se(m), tolerance = 1e-9, info = info)
    fe_sql <- grep("xtx_fe_", sql, value = TRUE)
    expect_true(length(fe_sql) > 0L, info = info)
    expect_false(any(grepl("* CAST('0' AS DOUBLE)", fe_sql, fixed = TRUE)), info = info)
    sets <- grep("GROUPING SETS", fe_sql, value = TRUE)
    nother <- length(a$fe_sizes) - 1L
    expect_identical(length(sets) > 0L, nother > 0L, info = info)
    expect_false(any(grepl("GROUPING SETS ((),", sets, fixed = TRUE)), info = info)
    if (nother > 0L)
        expect_true(all(lengths(regmatches(sets, gregexpr("\\(i[0-9]+\\)", sub(".*GROUPING SETS", "", sets)))) == nother), info = info)
}

## GLMs: the values of the FE stay in the database during the iterations;
## the fit, the rows dropped as perfectly fit and the methods are those in
## memory, whether the values are read at the end or not
con <- test_con()
set.seed(12)
n <- 6000
g <- data.frame(x1 = rnorm(n), id = sample(600, n, TRUE), yr = sample(6, n, TRUE), w = runif(n, 0.5, 2))
g$firm <- (g$id %/% 30 + rbinom(n, 1, 0.1) * sample(20, n, TRUE)) %% 20
eta <- 0.4 * g$x1 + sin(g$id) / 2 + g$firm / 20
g$k <- rpois(n, exp(eta))
g$b <- rbinom(n, 1, plogis(eta))
DBI::dbWriteTable(con, "g", g)
tab <- function(v, col) sort(DBI::dbGetQuery(con, sprintf("SELECT * FROM %s", unclass(v)[1L]))[[col]])
for (cs in list(list(k ~ x1 | id + firm, poisson()), list(b ~ x1 | id + firm, binomial()), list(k ~ x1 | id + firm + yr, quasipoisson()))) {
    info <- paste(deparse(cs[[1L]]), cs[[2L]]$family)
    m <- suppressWarnings(glm_xtx(cs[[1L]], cs[[2L]], g, weights = w, vcov = ~firm))
    for (lim in c(5e6, 100)) {
        op <- options(xtx.fe_levels_max = lim)
        a <- suppressWarnings(glm_xtx(cs[[1L]], cs[[2L]], con, table = "g", weights = w, vcov = ~firm))
        options(op)
        expect_equal(coef(a), coef(m), tolerance = 1e-8, info = info)
        expect_equal(se(a), se(m), tolerance = 1e-8, info = info)
        expect_equal(deviance(a), deviance(m), tolerance = 1e-9, info = info)
        expect_identical(c(nobs(a), a$nperfect, a$nsingletons, a$iter), c(nobs(m), m$nperfect, m$nsingletons, m$iter), info = info)
        expect_identical(inherits(a$fixef$id, "xtx_fe_table"), lim == 100, info = info)
        expect_equal(tab(fitted(a), ".fitted"), unname(sort(fitted(m))), tolerance = 1e-7, info = info)
        expect_equal(tab(predict(a, con, table = "g"), ".fitted"), unname(sort(predict(m, g))), tolerance = 1e-7, info = info)
    }
}
test_con_done(con)
