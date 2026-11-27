## Compressed remote products and lm_xtx() on remote data: agreement with
## lm() and with the uncompressed computation.
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
source("helpers.R")
library(xtx)
library(xtx.fit)

con <- test_con()
same <- function(a, b, tol = 1e-7) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))
no_compress <- function(expr) {
    op <- options(xtx.remote_compress = FALSE)
    on.exit(options(op))
    expr
}

set.seed(42)
n <- 3000
d <- data.frame(
    xd = sample(1:5, n, TRUE),
    xc = rnorm(n),
    f1 = sample(c("b", "a", "c", "d"), n, TRUE),
    f2 = factor(sample(c("u", "v", "w"), n, TRUE), levels = c("w", "u", "v", "unused")),
    lg = sample(c(TRUE, FALSE), n, TRUE),
    w = runif(n, 0.5, 2),
    cl = sample(1:30, n, TRUE),
    id = seq_len(n))
d$y <- d$xd + d$xc + as.integer(factor(d$f1)) + rnorm(n)
d$xs <- 100 * d$xc + 1e7  # far from zero, not aliased by lm()
d$xt <- d$xc + 1e7        # so close to aliased that lm() drops it
d$xd7 <- d$xd + 1e7
d$f3 <- d$f1              # aliased with f1
d$y[c(3, 50)] <- NA
d$f1[7] <- NA
d$xc[9] <- NaN
d$w[11] <- 0
DBI::dbWriteTable(con, "d", d)
dd <- DBI::dbReadTable(con, "d")

check_fit <- function(f, l, info, tol = 1e-7) {
    expect_identical(is.na(coef(f)), is.na(coef(l)), info = paste(info, "aliased"))
    expect_true(same(coef(f), coef(l), tol), info = paste(info, "coef"))
    expect_true(same(vcov(f), vcov(l), tol), info = paste(info, "vcov"))
    expect_true(same(sigma(f), sigma(l), tol), info = paste(info, "sigma"))
    expect_identical(df.residual(f), df.residual(l), info = paste(info, "df"))
    expect_identical(as.numeric(nobs(f)), as.numeric(nobs(l)), info = paste(info, "nobs"))
    expect_true(same(summary(f)$r.squared, summary(l)$r.squared, tol), info = paste(info, "R2"))
    expect_true(same(logLik(f), logLik(l), tol), info = paste(info, "logLik"))
}

formulas <- list(
    list(fo = y ~ xd + f1 + f2, method = "patterns"),
    list(fo = y ~ xd * f2 + lg, method = "patterns"),
    list(fo = y ~ poly(xd, 2) + f1, method = "patterns"),
    list(fo = y ~ xd7 + f1, method = "patterns"),
    list(fo = y ~ f1 + f3 + xd, method = "patterns"),
    list(fo = y ~ xc * f1 + f2, method = "moments"),
    list(fo = y ~ xs + f1, method = "moments"),
    list(fo = y ~ xs * f2 + f1, method = "moments"),
    list(fo = y ~ xt + f1, method = "moments"),
    list(fo = y ~ xc + f1 + f3, method = "moments"),
    list(fo = y ~ log(xd) + I(xc^2) + f1, method = "moments"))
## ("patterns" designs are compressed with compress = TRUE: under "auto" an
## lm compresses only at most 0.1% patterns, a weighted one only with many
## numeric columns; "moments" designs are not compressed under "auto")
for (spec in formulas) {
    fo <- spec$fo
    cp <- if (spec$method == "patterns") TRUE else "auto"
    for (wt in c(FALSE, TRUE)) {
        l <- if (wt) lm(fo, dd, weights = w) else lm(fo, dd)
        for (engine in "auto") {
            info <- paste(deparse(fo), engine, if (wt) "weighted" else "")
            f <- suppressMessages(if (wt) {
                lm_xtx(fo, con, table = "d", engine = engine, weights = w, compress = cp)
            } else {
                lm_xtx(fo, con, table = "d", engine = engine, compress = cp)
            })
            expect_inherits(f, "xtx_lm")
            expect_identical(f$compressed, spec$method == "patterns", info = info)
            check_fit(f, l, info)
        }
    }
}

## weights as a string; compression forced off and on
l <- lm(y ~ xd + f1, dd, weights = w)
check_fit(lm_xtx(y ~ xd + f1, con, table = "d", weights = "w", compress = FALSE), l, "no compress")
expect_false(lm_xtx(y ~ xd + f1, con, table = "d", compress = FALSE)$compressed)
## (every row is a distinct pattern: nothing to compress)
expect_false(lm_xtx(y ~ xc + f1, con, table = "d", compress = TRUE)$compressed)
## with many patterns, "auto" gives up and TRUE compresses
op <- options(xtx.remote_compress_max = 10)
expect_false(lm_xtx(y ~ xd * f1, con, table = "d")$compressed)
expect_true(lm_xtx(y ~ xd * f1, con, table = "d", compress = TRUE)$compressed)
options(op)
check_fit(lm_xtx(y ~ xc + f1, con, table = "d", compress = TRUE), lm(y ~ xc + f1, dd), "compress = TRUE")

## the "auto" decision: the queries it runs, and its outcome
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
has <- function(q, pattern) any(grepl(pattern, q$sql, fixed = TRUE))
## a continuous DOUBLE key: skipped after a sample, without the estimate
q <- queries(lm_xtx(y ~ xc + f1, con, table = "d"))
expect_false(q$value$compressed)
expect_true(has(q, "TABLESAMPLE"))
expect_false(has(q, "approx_count_distinct(hash("))
check_fit(q$value, lm(y ~ xc + f1, dd), "auto: continuous")
## a discrete DOUBLE key: sample, estimate, and compression of a glm (about
## 25 patterns, 0.8% of the rows, at most 20%), not of an lm (at most 0.1%)
q <- queries(glm_xtx(y ~ xd7 + f1, gaussian, con, table = "d"))
expect_true(q$value$compressed)
expect_true(has(q, "TABLESAMPLE") && has(q, "approx_count_distinct(hash(") && has(q, "var_pop(__xtx_y1)"))
q <- queries(lm_xtx(y ~ xd7 + f1, con, table = "d"))
expect_false(q$value$compressed)
expect_true(has(q, "TABLESAMPLE") && has(q, "approx_count_distinct(hash("))
expect_false(has(q, "var_pop(__xtx_y1)"))
## integer keys: no sample, the estimate decides
q <- queries(glm_xtx(y ~ xd + f1, gaussian, con, table = "d"))
expect_true(q$value$compressed)
expect_false(has(q, "TABLESAMPLE"))
q <- queries(lm_xtx(y ~ id + f1, con, table = "d"))  # an integer id: one pattern per row
expect_false(q$value$compressed)
expect_true(has(q, "approx_count_distinct(hash("))
expect_false(has(q, "var_pop(__xtx_y1)"))
check_fit(q$value, lm(y ~ id + f1, dd), "auto: integer id")
## the threshold on the estimate
q <- queries(lm_xtx(y ~ xd + f1, con, table = "d"), xtx.remote_compress_ratio = 1e-6)
expect_false(q$value$compressed)
expect_false(has(q, "var_pop(__xtx_y1)"))

## printing
f <- lm_xtx(y ~ xd + f1, con, table = "d", compress = TRUE)
expect_stdout(print(f), "design patterns of 2,9")
expect_stdout(print(lm_xtx(y ~ xc + f1, con, table = "d")), "from SQL moments of")
expect_stdout(print(summary(f)), "Residual standard error")

## Parquet and sql= sources
pq <- tempfile(fileext = ".parquet")
DBI::dbExecute(con, sprintf("COPY (SELECT * FROM d) TO '%s' (FORMAT PARQUET)", pq))
dp <- DBI::dbGetQuery(con, sprintf("SELECT * FROM read_parquet('%s')", pq))
check_fit(lm_xtx(y ~ xd + f1, pq), lm(y ~ xd + f1, dp), "parquet")
check_fit(lm_xtx(y ~ xd + f1, con, sql = "SELECT * FROM d WHERE id <= 2000"),
          lm(y ~ xd + f1, dd[dd$id <= 2000, ]), "sql")

## lm_xtx() on a remote design
D <- design_matrix(y ~ xd + f1, con, table = "d")
check_fit(lm_xtx(D), lm(y ~ xd + f1, dd), "remote design")
check_fit(lm_xtx(D, weights = "w"), lm(y ~ xd + f1, dd, weights = w), "remote design, weighted")
D2 <- design_matrix(~ xd + f1, con, table = "d", na.action = stats::na.omit)
expect_error(lm_xtx(D2), "give `y`")
expect_error(lm_xtx(D, data = con), "With a design matrix")
expect_error(lm_xtx(y ~ xd, con, table = "d", y = "y"), "`y` applies only")
dk <- dd[stats::complete.cases(dd[c("xd", "f1")]), ]
check_fit(lm_xtx(D2, y = "w"), lm(w ~ xd + f1, dk), "remote design, y column")
## a response column with missing values: lm.fit()'s error, as in memory
expect_error(lm_xtx(D2, y = "xc"), "NA/NaN/Inf in 'y'")

## errors as lm()
DBI::dbWriteTable(con, "negw", transform(dd, w = -w))
expect_error(lm_xtx(y ~ xd, con, table = "negw", weights = "w"), "negative weights")

## predictions written to the database
f <- lm_xtx(y ~ xd + f1 + f2, con, table = "d")
l <- lm(y ~ xd + f1 + f2, dd)
p <- as.data.frame(predict(f, newdata = con, table = "d"))
p <- p[order(p$id), ]
ref <- predict(l, newdata = dd)
expect_true(same(p$.fitted, ref))
## an in-memory fit scored in the database
fm <- lm_xtx(y ~ xd + f1 + f2, dd)
p2 <- as.data.frame(predict(fm, newdata = con, table = "d"))
expect_true(same(p2$.fitted[order(p2$id)], ref))


## residuals of a remote fit: sandwich covariances, as in memory
dk <- dd[stats::complete.cases(dd[c("y", "xc", "f1", "cl")]), ]
l <- lm(y ~ xc + f1, dk)
X <- model.matrix(l)
e <- unname(residuals(l))
for (engine in "auto") {
    f <- suppressMessages(lm_xtx(y ~ xc + f1, con, table = "d", engine = engine))
    R <- residuals(f)
    expect_inherits(R, "xtx_remote")
    expect_true(same(crossprod(R, DBI::SQL('".resid" * ".resid"') * R), crossprod(X, e^2 * X)), info = engine)
    expect_true(same(colSums(".resid" * R, group = "cl"), rowsum(e * X, dk$cl)), info = engine)
}


## residuals of the fit of a remote design and sandwich meats with SQL
## expressions (formerly in xtx's test_remote.R)
set.seed(11)
ds <- data.frame(y = rnorm(300), x = rnorm(300), f = sample(letters[1:4], 300, TRUE),
                 cl = sample(1:12, 300, TRUE))
ds$y[5] <- NA
DBI::dbWriteTable(con, "ds", ds)
dk <- ds[!is.na(ds$y), ]
X <- model.matrix(y ~ x * f, dk)
fit <- lm(y ~ x * f, dk)
e <- unname(residuals(fit))
for (engine in "sql") {
    D <- design_matrix(y ~ x * f, con, table = "ds", engine = engine, chunk_size = 64)
    R <- residuals(lm_xtx(D))
    expect_equal(dim(R), dim(D), info = engine)
    expect_true(same(crossprod(R, DBI::SQL('".resid" * ".resid"') * R), crossprod(X, e^2 * X)), info = engine)
    expect_true(same(crossprod(".resid" * R), crossprod(X, e^2 * X)), info = engine)
    expect_true(same(colSums(".resid" * R, group = "cl"), rowsum(e * X, dk$cl)), info = engine)
    expect_true(max(abs(crossprod(R, ".resid"))) < 1e-8, info = engine)
}
Rl <- residuals(lm_xtx(design_matrix(log(abs(y)) ~ x, con, table = "ds")))
expect_true(max(abs(crossprod(Rl, ".resid"))) < 1e-8)

test_con_done(con)
unlink(pq)
