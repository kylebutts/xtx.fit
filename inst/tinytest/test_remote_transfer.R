## What the remote fits fetch (record_queries(), helpers.R): the database
## does everything that scales with the rows, and a fit receives samples of
## bounded size and sums by cell of the terms (of pairs of terms for X'X),
## never by all the factors together, and nothing proportional to the rows.
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
library(xtx)
library(xtx.fit)
source("helpers.R")

con <- suppressMessages(DBI::dbConnect(duckdb::duckdb()))
set.seed(3)
n <- 50000
Lf <- 40L; Lg <- 30L; Lh <- 20L
d <- data.frame(x = rnorm(n), w = runif(n, 1, 2),
                f = sample(sprintf("f%02d", seq_len(Lf)), n, TRUE), g = sample(sprintf("g%02d", seq_len(Lg)), n, TRUE),
                h = sample(sprintf("h%02d", seq_len(Lh)), n, TRUE), stringsAsFactors = FALSE)
d$y <- d$x + rnorm(n)
d$yb <- as.integer(d$y > 0)
DBI::dbWriteTable(con, "d", d)
joint <- nrow(unique(d[c("f", "g", "h")]))
pairs <- Lf * Lg + Lf * Lh + Lg * Lh
sample_rows <- 2000L
expect_true(joint > 20000 && joint > 5 * pairs)

## no result has more rows than a sample or the cells of the pairs of
## terms; all the results of a fit together have far fewer rows than the
## data; a scan of sums has at most `cols` columns
budget <- function(expr, info, scans, cols = 14L) {
    r <- record_queries(expr)
    expect_true(r$max_rows <= max(sample_rows, pairs), info = sprintf("%s: %d rows in one result", info, r$max_rows))
    expect_true(sum(r$log$rows) <= 4L * sample_rows + scans * pairs + 20L * r$count,
                info = sprintf("%s: %d rows in all", info, sum(r$log$rows)))
    expect_true(sum(r$log$rows) < n / 2, info = paste(info, ": far fewer rows than the data"))
    expect_true(r$fetched <= 4 * sample_rows * ncol(d) + scans * pairs * cols + 100 * r$count,
                info = sprintf("%s: %.0f values", info, r$fetched))
    r
}
fo <- y ~ x + f + g + h
r <- budget(m <- lm_xtx(fo, con, table = "d", compress = FALSE), "lm", scans = 1L)
expect_equal(unname(coef(m)), unname(coef(lm(fo, d))), tolerance = 1e-8)
r <- budget(lm_xtx(fo, con, table = "d"), "lm, compression automatic", scans = 1L)
r <- budget(mw <- lm_xtx(fo, con, table = "d", weights = "w", compress = FALSE), "weighted lm", scans = 1L)
expect_equal(unname(coef(mw)), unname(coef(lm(fo, d, weights = w))), tolerance = 1e-8)
## IRLS: one scan of the sums per iteration
r <- budget(mg <- glm_xtx(yb ~ x + f + g + h, binomial, con, table = "d", compress = FALSE), "glm",
            scans = 8L)
expect_equal(unname(coef(mg)), unname(coef(glm(yb ~ x + f + g + h, binomial, d))), tolerance = 1e-6)
r <- budget(glm_xtx(yb ~ x + f + g + h, binomial, con, table = "d"), "glm, compression automatic", scans = 8L)
## fixed effects: sums by level of each fixed effect and term, and the
## crosstab of the two fixed effects
r <- budget(lm_xtx(y ~ x + h | f + g, con, table = "d"), "lm with fixed effects", scans = 2L)
## predictions are a lazy column: nothing but a sample of the new data
r <- budget(p <- predict(m, newdata = con, table = "d"), "predict", scans = 0L)
expect_true(r$max_rows <= sample_rows)

DBI::dbDisconnect(con, shutdown = TRUE)
