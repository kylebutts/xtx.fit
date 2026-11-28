## The exact number of SQL statements each remote fit sends, counted with
## count_queries() (every DBI and duckdb_register call, including those that
## bypass xtx_query()). A change in a count is a change in the remote plan:
## update the number only when the change is intended (fewer is better).
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
library(xtx)
library(xtx.fit)
source("helpers.R")

con <- suppressMessages(DBI::dbConnect(duckdb::duckdb()))
set.seed(42)
n <- 300
d <- data.frame(x1 = rnorm(n), xd = sample(0:3, n, TRUE), f = sample(c("a", "b", "c"), n, TRUE),
                a = sample(1:8, n, TRUE), b = sample(1:5, n, TRUE), w = sample(1:3, n, TRUE))
d$y <- d$x1 + d$xd + rnorm(n)
d$yb <- as.integer(d$y > 1)
d$yp <- rpois(n, exp(0.3 * d$x1))
DBI::dbWriteTable(con, "d", d)

nq <- function(expr) count_queries(expr)$count

## LM
## The uncompressed fit takes its sums of squares from the scan of the
## moments.
expect_equal(nq(lm_xtx(y ~ x1 + f, con, table = "d", compress = FALSE)), 10L, info = "lm")
expect_equal(nq(lm_xtx(y ~ xd + f, con, table = "d", compress = TRUE)), 9L, info = "lm compressed")
expect_equal(nq(lm_xtx(y ~ xd + f, con, table = "d")), 11L, info = "lm auto")
## weighted LM (the checks of the weights and the sums over them: one
## statement)
expect_equal(nq(lm_xtx(y ~ x1 + f, con, table = "d", weights = "w", compress = FALSE)), 10L,
             info = "weighted lm")
expect_equal(nq(lm_xtx(y ~ xd + f, con, table = "d", weights = "w", compress = TRUE)), 10L,
             info = "weighted lm compressed")
## GLM logit, probit (centered once for the fit: one sample of the rows)
## (products and projections are nodes rendered by the queries that read
## them: no view per product, no statement per projection)
expect_equal(nq(glm_xtx(yb ~ x1 + f, binomial, con, table = "d", compress = FALSE)), 23L,
             info = "logit")
expect_equal(nq(glm_xtx(yb ~ xd + f, binomial, con, table = "d", compress = TRUE)), 12L,
             info = "logit compressed")
expect_equal(nq(glm_xtx(yb ~ x1 + f, binomial("probit"), con, table = "d", compress = FALSE)), 28L,
             info = "probit")
expect_equal(nq(glm_xtx(yb ~ xd + f, binomial("probit"), con, table = "d", compress = TRUE)), 17L,
             info = "probit compressed")
## FE-LM: the largest FE stays in the database (absorb_db.R): the tables of
## its sums and crosstab, the aggregates over them, the crosstab read, the
## table of its values and the residual pass; the rows are selected there
## too.
expect_equal(nq(lm_xtx(y ~ x1 + xd | a + b, con, table = "d")), 33L, info = "FE-LM")
expect_equal(nq(lm_xtx(y ~ x1 + xd | a + b, con, table = "d", vcov = ~a)), 41L,
             info = "FE-LM cluster")
## (a GLM: the tables again at each iteration, with the working weights)
expect_equal(nq(glm_xtx(yp ~ x1 + xd | a + b, poisson, con, table = "d", vcov = ~a)), 143L,
             info = "FE-GLM Poisson cluster")

## the counter sees statements xtx_query() does not log
op <- options(xtx.remote_debug = TRUE)
logged <- 0L
cnt <- withCallingHandlers(nq(lm_xtx(y ~ x1 + xd | a + b, con, table = "d", vcov = ~a)),
                           message = function(m) {
                               logged <<- logged + 1L
                               invokeRestart("muffleMessage")
                           })
options(op)
expect_true(cnt > logged)
## and untraces on error
expect_error(count_queries(stop("boom")), "boom")
expect_false(inherits(DBI::dbGetQuery, "functionWithTrace"))

DBI::dbDisconnect(con, shutdown = TRUE)
