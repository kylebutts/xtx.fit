## Compressed remote fits: the compression of lm_xtx() and glm_xtx() on
## remote data (compressed products: tests of xtx), one query per product,
## the same results as the fits on the rows.
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
source("helpers.R")
library(xtx)
library(xtx.fit)

con <- test_con()
same <- function(a, b, tol = 1e-9) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))
## the queries an expression runs
queries <- function(expr, ...) {
    op <- options(xtx.remote_debug = TRUE, ...)
    on.exit(options(op))
    q <- character()
    v <- withCallingHandlers(expr, message = function(m) {
        q <<- c(q, conditionMessage(m))
        invokeRestart("muffleMessage")
    })
    list(value = v, sql = q)
}

set.seed(7)
n <- 2000
d <- data.frame(xd = sample(0:4, n, TRUE) / 2, xe = sample(0:2, n, TRUE), f = sample(c("a", "b", "c"), n, TRUE),
                lg = sample(c(TRUE, FALSE), n, TRUE), w = sample(1:3, n, TRUE),
                g = sample(1:6, n, TRUE), xc = rnorm(n))
d$y <- d$xd + rnorm(n)
d$ym <- d$y
d$ym[5] <- NA
DBI::dbWriteTable(con, "d", d)

## compressed and uncompressed fits: weighted (two passes for the sum of
## squares within the patterns) and with an offset in the keys (glm_xtx)
for (w in list(NULL, "w")) {
    a <- lm_xtx(y ~ xd * f + lg, con, table = "d", weights = w, compress = TRUE)
    b <- lm_xtx(y ~ xd * f + lg, con, table = "d", weights = w, compress = FALSE)
    l <- lm(y ~ xd * f + lg, d, weights = if (is.null(w)) NULL else d$w)
    expect_true(a$compressed)
    expect_false(b$compressed)
    expect_true(same(coef(a), coef(l)) && same(coef(b), coef(l)))
    expect_true(same(a$rss, b$rss) && same(a$rss, sum(weighted.residuals(l)^2)))
}
d$yp <- rpois(n, exp(0.2 * d$xd))
DBI::dbWriteTable(con, "d", d, overwrite = TRUE)
a <- glm_xtx(yp ~ xd + f, poisson, con, table = "d", offset = "g", compress = TRUE)
g0 <- glm(yp ~ xd + f, poisson, d, offset = g)
expect_true(a$compressed)
expect_true(same(coef(a), coef(g0), 1e-7) && same(deviance(a), deviance(g0), 1e-7))

## fits under "auto" (xtx_compress_rule()). With 2000 rows: the glm compresses
## (90 patterns with the offset g, 4.5% of the rows), the lm (30 patterns,
## 1.5%) does not
a <- glm_xtx(yp ~ xd + f, poisson, con, table = "d", offset = "g")
expect_true(a$compressed)
expect_true(same(coef(a), coef(g0), 1e-7) && same(deviance(a), deviance(g0), 1e-7))
expect_false(lm_xtx(y ~ xd * f + lg, con, table = "d")$compressed)
## with 20000 rows: an unweighted lm of 6 patterns (0.03%) compresses; the
## weighted one does not, without a decision query (2 numeric columns); a
## weighted lm with many numeric columns (11) and 15 patterns (0.075%) does
nb <- 20000
b <- data.frame(xd = sample(0:4, nb, TRUE) / 2, xe = sample(0:2, nb, TRUE), f = sample(c("a", "b"), nb, TRUE),
                w = sample(1:3, nb, TRUE))
b$y <- b$xd + b$xe + rnorm(nb)
DBI::dbWriteTable(con, "b", b)
a <- lm_xtx(y ~ xe + f, con, table = "b")
expect_true(a$compressed)
expect_true(same(coef(a), coef(lm(y ~ xe + f, b))))
q <- queries(lm_xtx(y ~ xe * f, con, table = "b", weights = "w"))
expect_false(q$value$compressed)
expect_false(any(grepl("approx_count_distinct(hash(", q$sql, fixed = TRUE)))
expect_true(same(coef(q$value), coef(lm(y ~ xe * f, b, weights = w))))
fw <- ~ (xd + I(xd^2) + I(xd^3)) * (xe + I(xe^2))
fwy <- update(fw, y ~ .)
a <- lm_xtx(fwy, con, table = "b", weights = "w")
expect_true(a$compressed)
expect_true(same(coef(a), coef(lm(fwy, b, weights = w))))
## compress = TRUE still forces, FALSE never
expect_true(lm_xtx(y ~ xe * f, con, table = "b", weights = "w", compress = TRUE)$compressed)
expect_false(lm_xtx(y ~ xe + f, con, table = "b", compress = FALSE)$compressed)

test_con_done(con)
