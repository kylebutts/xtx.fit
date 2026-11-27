# Fits with fixed effects and the pieces of the FE estimator of xtx
# (design_absorb(), the refinement and the suspect band; the pieces
# themselves are tested in xtx): the refinement options and the decision
# on columns near the collinearity threshold.
source("helpers.R")
library(xtx)
library(xtx.fit)
nf <- asNamespace("xtx.fit")
## (the layers of the fits are internal to xtx.fit: reached through its namespace)
design_absorb <- nf$design_absorb

set.seed(7)
n <- 400
d <- data.frame(a = sample(30, n, TRUE), b = sample(8, n, TRUE), cl = sample(12, n, TRUE),
                x1 = rnorm(n), x2 = rnorm(n), w = runif(n, 0.5, 2))
d$y <- d$x1 - d$x2 + d$a / 10 + rnorm(n)

# fits with FE: the refinement options, as before the split
ref <- lm(y ~ x1 + x2 + factor(a) + factor(b), d, weights = w)
for (rf in list("auto", 0L, 1L, 2L)) {
    op <- options(xtx.fe_refine = rf)
    a <- lm_xtx(y ~ x1 + x2 | a + b, d, weights = w)
    options(op)
    expect_equal(coef(a), coef(ref)[c("x1", "x2")], tolerance = 1e-10, info = paste("refine", rf))
    expect_equal(sigma(a), sigma(ref), tolerance = 1e-10, info = paste("refine", rf))
    expect_true(a$fe_info$resid_pass %in% c("done", "skipped"), info = paste("refine", rf))
    if (!identical(rf, "auto")) expect_identical(a$fe_info$resid_pass, "done", info = paste("refine", rf))
}

# The suspect band of FE (design.matrix#6sq4, part b) -------------------------
# x2 = x1 + a e, e orthogonal to the FE and x1 (in the weighted inner
# product), a chosen so that the residual variance of x2 after the FE and
# x1 is m * tol times its variance. Near the threshold (m within about 2%
# of 1) the decision is taken from the data: it follows the exact ratio,
# computed here by a dense QR on the dummies, in memory and remotely.
remote <- requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)
if (remote) con <- test_con()
set.seed(8)
n <- 2000
d <- data.frame(a = sample(50, n, TRUE), b = sample(10, n, TRUE), x1 = rnorm(n), e0 = rnorm(n),
                w = runif(n, 0.5, 2))
d$y <- d$x1 + d$a / 20 + rnorm(n)
Fd <- cbind(model.matrix(~ factor(a) - 1, d), model.matrix(~ factor(b) - 1, d))
tol <- 1e-10
for (wt in c(FALSE, TRUE)) {
    ww <- if (wt) d$w else rep(1, n)
    sw <- sqrt(ww)
    Q <- qr(sw * cbind(Fd, d$x1))
    e <- qr.resid(Q, sw * d$e0) / sw
    wvar <- function(v) sum(ww * (v - sum(ww * v) / sum(ww))^2)
    ratio <- function(v) sum(qr.resid(Q, sw * v)^2) / wvar(v)
    for (m in c(0.5, 0.98, 0.995, 0.999, 1.001, 1.005, 1.02, 2)) {
        t <- m * tol
        d$x2 <- d$x1 + sqrt(t * wvar(d$x1) / (sum(ww * e^2) * (1 - t))) * e
        r <- ratio(d$x2)
        info <- paste("band", m, if (wt) "weighted")
        expect_true(abs(r / t - 1) < 1e-4, info = paste(info, "construction"))
        fit <- if (wt) lm_xtx(y ~ x1 + x2 | a + b, d, weights = w) else lm_xtx(y ~ x1 + x2 | a + b, d)
        expect_identical(is.na(coef(fit)[["x2"]]), r <= tol, info = info)
        expect_false(is.na(coef(fit)[["x1"]]), info = info)
        ## the same decision for every solver of the reduced system
        for (s in c("dense", "pcg")) {
            op <- options(xtx.fe_solver = s)
            fs <- if (wt) lm_xtx(y ~ x1 + x2 | a + b, d, weights = w) else lm_xtx(y ~ x1 + x2 | a + b, d)
            options(op)
            expect_identical(is.na(coef(fs)), is.na(coef(fit)), info = paste(info, s))
        }
        ## remotely (other rounding of the sums): the same decision
        if (remote && m %in% c(0.995, 1.005)) {
            DBI::dbWriteTable(con, "dband", d, overwrite = TRUE)
            fr <- if (wt) lm_xtx(y ~ x1 + x2 | a + b, con, table = "dband", weights = w)
                  else lm_xtx(y ~ x1 + x2 | a + b, con, table = "dband")
            expect_identical(is.na(coef(fr)), is.na(coef(fit)), info = paste(info, "remote"))
        }
        ## clear case kept: the NA pattern of feols(). Not at m = 0.5:
        ## feols() uses another rule (collin.tol = 1e-9 on its unnormalized
        ## Cholesky pivot of the demeaned X'X), which keeps x2 down to a
        ## ratio of about 1e-12 and depends on the scale of the columns,
        ## so it keeps x2 there while the 1e-10 variance-ratio rule drops it
        ## (as xtx_fe_pivchol did before design.matrix#6sq4).
        if (m == 2 && requireNamespace("fixest", quietly = TRUE)) {
            b <- fixest::feols(y ~ x1 + x2 | a + b, d, weights = if (wt) ~w, notes = FALSE, warn = FALSE)
            expect_identical(names(coef(fit))[!is.na(coef(fit))], names(coef(b)), info = paste(info, "feols"))
        }
    }
}
if (remote) test_con_done(con)
