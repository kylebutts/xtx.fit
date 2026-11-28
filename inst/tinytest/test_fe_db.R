## Fits with fixed effects on remote data: the largest FE stays in the
## database (absorb_db.R). The fits themselves are compared with those in
## memory in test_fe.R and test_remote_*.R; here, what is specific to the
## database: the values of the largest FE left there, the statements, the
## limit on the join of the reduced system.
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
    op <- options(xtx.fe_levels_max = 10)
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
    tb <- DBI::dbGetQuery(con, sprintf("SELECT big, a FROM %s ORDER BY big", unclass(b$fixef$id)[1L]))
    expect_equal(tb$a, unname(m$fixef$id[as.character(tb$big)]), tolerance = 1e-7, info = info)
    for (k in setdiff(names(m$fixef), "id")) expect_equal(b$fixef[[k]], m$fixef[[k]], tolerance = 1e-7, info = info)
    expect_error(fitted(b), "stayed in the database", info = info)
    expect_stdout(print(b$fixef$id), "fixed-effect values in the database")
}

## the reduced system is formed by a self-join of the crosstab: beyond
## xtx.fe_join_max rows, an error
op <- options(xtx.fe_join_max = 10)
expect_error(lm_xtx(y ~ x1 + x2 | id + firm, con, table = "d"), "too densely linked")
options(op)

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
