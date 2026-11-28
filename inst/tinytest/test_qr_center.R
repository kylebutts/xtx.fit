# lm_xtx() on designs with numeric variables far from zero: the fit is
# computed on the design with those variables centered, so that the
# coefficients and vcov() keep the accuracy of lm() on badly conditioned
# designs.
source("helpers.R")
library(xtx)
library(xtx.fit)

same <- function(a, b, tol = 1e-7) isTRUE(all.equal(unname(a), unname(b), tolerance = tol))

set.seed(42)
n <- 3000
d <- data.frame(
    xd = sample(1:5, n, TRUE),
    xc = rnorm(n),
    xe = rnorm(n),
    f1 = sample(c("b", "a", "c", "d"), n, TRUE),
    f2 = factor(sample(c("u", "v", "w"), n, TRUE), levels = c("w", "u", "v", "unused")),
    lg = sample(c(TRUE, FALSE), n, TRUE),
    w = runif(n, 0.5, 2))
d$y <- d$xd + d$xc + as.integer(factor(d$f1)) + rnorm(n)
d$xs <- 100 * d$xc + 1e7  # far from zero, not aliased by lm()
d$xt <- d$xc + 1e7        # so close to aliased that lm() drops it
d$xd7 <- d$xd + 1e7
d$xb <- 1e7 + 10 * d$xe   # ~1e7 with a small variance
d$f3 <- d$f1              # aliased with f1
d$y[c(3, 50)] <- NA
d$f1[7] <- NA
d$xc[9] <- NaN
d$w[11] <- 0

check_fit <- function(f, l, info, tol = 1e-7) {
    expect_identical(is.na(coef(f)), is.na(coef(l)), info = paste(info, "aliased"))
    expect_true(same(coef(f), coef(l), tol), info = paste(info, "coef"))
    expect_true(same(vcov(f), vcov(l), tol), info = paste(info, "vcov"))
    expect_true(same(sqrt(diag(vcov(f))), sqrt(diag(vcov(l))), tol), info = paste(info, "se"))
    expect_true(same(sigma(f), sigma(l), tol), info = paste(info, "sigma"))
    expect_identical(df.residual(f), df.residual(l), info = paste(info, "df"))
    expect_true(same(summary(f)$r.squared, summary(l)$r.squared, tol), info = paste(info, "R2"))
}

# An interaction of two variables far from zero (xb:xs, both near 1e7) is a
# column that lm() drops as aliased: its rule compares the norm of the
# column's residual with the norm of the column, and both offsets are in
# the second. The fits decide on the centered design, where the interaction
# is a column like any other, and keep it. Their reference is then lm() on
# the variables centered by hand: the same column space, so the same
# fitted values, sigma and degrees of freedom (not the same coefficients).
check_space <- function(f, l, info, tol = 1e-7) {
    expect_identical(sum(is.na(coef(f))), sum(is.na(coef(l))), info = paste(info, "aliased"))
    expect_true(same(sigma(f), sigma(l), tol), info = paste(info, "sigma"))
    expect_identical(df.residual(f), df.residual(l), info = paste(info, "df"))
    expect_true(same(summary(f)$r.squared, summary(l)$r.squared, tol), info = paste(info, "R2"))
    expect_true(same(fitted(f), fitted(l), 1e-6), info = paste(info, "fitted"))
    ## (the fitted values of the coefficients are those of the fit: its
    ## residual sum of squares is that of its residuals)
    expect_true(same(sum(residuals(f)^2 * (f$data$weights %||% 1)), f$rss, 1e-6), info = paste(info, "rss"))
}
d$xb0 <- d$xb - 1e7
d$xs0 <- d$xs - 1e7
centered <- list("y ~ xb * xs" = y ~ xb0 * xs0, "y ~ xb * xs + xt + f1" = y ~ xb0 * xs0 + xt + f1)

formulas <- list(
    y ~ xd + f1 + f2,
    y ~ xd7 + f1,
    y ~ f1 + f3 + xd,
    y ~ xc * f1 + f2,
    y ~ xs + f1,
    y ~ xs * f2 + f1,
    y ~ xt + f1,
    y ~ xc + f1 + f3,
    y ~ log(xd) + I(xc^2) + f1,
    y ~ xb + xs,
    y ~ xb * f2,
    y ~ xb * xs,
    y ~ xb * xs + xt + f1,
    y ~ xs + xt + xb + f3 + f1)
for (fo in formulas) {
    for (wt in c(FALSE, TRUE)) {
        info <- paste(deparse(fo), if (wt) "weighted" else "")
        f <- if (wt) lm_xtx(fo, d, weights = w) else lm_xtx(fo, d)
        ref <- centered[[deparse(fo)]]
        if (!is.null(ref)) {
            check_space(f, if (wt) lm(ref, d, weights = w) else lm(ref, d), info)
            next
        }
        l <- if (wt) lm(fo, d, weights = w) else lm(fo, d)
        check_fit(f, l, info)
    }
}

# variables computed from a numeric variable far from zero (I(x^2) is a
# column of the model frame, not rebuilt from the shifted x)
set.seed(3)
dc <- data.frame(x = runif(5000) + 100, f = gl(5, 1000))
dc$y <- 1 + dc$x + rnorm(5000)
for (fo in list(y ~ f + x + I(x^2), y ~ f * log(x) + x)) {
    check_fit(lm_xtx(fo, dc), lm(fo, dc), deparse(fo))
}

# (design.matrix#r6g7) designs whose shifted design is X T on every row:
# centered, and the fits as lm()
for (fo in list(y ~ f + x + I(x^2), y ~ f * log(x) + x, y ~ I(x^2) + f)) {
    info <- paste(deparse(fo), "X T")
    check_fit(lm_xtx(fo, dc), lm(fo, dc), info)
    dw <- transform(dc, w = runif(nrow(dc), 0.5, 2))
    check_fit(lm_xtx(fo, dw, weights = w), lm(fo, dw, weights = w), paste(info, "weighted"))
}
# (an interaction that lm() drops and the fits keep: see check_space())
dc$lx0 <- log(dc$x) - mean(log(dc$x))
dc$xq0 <- dc$x^2 - mean(dc$x^2)
check_space(lm_xtx(y ~ log(x) * I(x^2), dc), lm(y ~ lx0 * xq0, dc), "log(x) * I(x^2) X T")
dw <- transform(dc, w = runif(nrow(dc), 0.5, 2))
check_space(lm_xtx(y ~ log(x) * I(x^2), dw, weights = w), lm(y ~ lx0 * xq0, dw, weights = w),
            "log(x) * I(x^2) X T weighted")
# with fixed effects: centered as well, coefficients and covariance as
# lm() with the FE as dummies (the intercept and f absorbed)
dc$g <- sample(40, nrow(dc), TRUE)
for (fo in list(y ~ x + I(x^2) | f, y ~ log(x) + I(x^2) | f + g, y ~ I(x^2) | g)) {
    info <- paste(deparse(fo), "FE")
    rhs <- deparse(fo[[3L]][[2L]])
    fes <- all.vars(fo[[3L]][[3L]])
    l <- lm(stats::as.formula(paste("y ~", rhs, "+", paste(sprintf("factor(%s)", fes), collapse = " + "))), dc)
    a <- lm_xtx(fo, dc)
    nm <- names(coef(a))
    expect_true(same(coef(a), coef(l)[nm], 1e-7), info = paste(info, "coef"))
    ## (lm()'s covariance, with fixest's small sample correction of the FE fit)
    ## (drop = FALSE: with one coefficient, a 1 x 1 matrix as vcov(a))
    Vl <- vcov(l)[nm, nm, drop = FALSE] * df.residual(l) / df.residual(a)
    expect_true(same(vcov(a), Vl, 1e-7), info = paste(info, "vcov"))
}

# coefficients mapped back from the centered design reproduce the fit: with
# an interaction of two variables far from zero the transform has entries
# near 1e14 and near 1e7, and every one must be exact (xtx: design_center())
dn <- d[stats::complete.cases(d), ]
for (i in 1:3) {
    a <- lm_xtx(y ~ xb * xs | f2, dn)
    expect_true(same(sum(residuals(a)^2), a$rss, 1e-6), info = "FE residuals of the mapped coefficients")
}

# glm_xtx() (gaussian) is centered too: the interaction is kept
l <- glm(y ~ xb0 * xs0 + f1, data = d)
g <- glm_xtx(y ~ xb * xs + f1, data = d)
expect_false(anyNA(coef(g)), info = "glm aliased")
expect_true(same(deviance(g), deviance(l)), info = "glm deviance")
expect_true(same(fitted(g), fitted(l), 1e-6), info = "glm fitted")
l <- glm(y ~ xs * f2 + f1, data = d)
g <- glm_xtx(y ~ xs * f2 + f1, data = d)
expect_true(same(coef(g), coef(l)), info = "glm coef")
expect_true(same(vcov(g), vcov(l)), info = "glm vcov")

# in memory and remote agree (the remote fit centers too)
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    DBI::dbWriteTable(con, "dc", dc)
    for (fo in list(y ~ f + x + I(x^2), y ~ f * log(x) + x)) {
        info <- paste(deparse(fo), "remote, stored columns")
        f <- lm_xtx(fo, dc)
        r <- lm_xtx(fo, con, table = "dc")
        expect_true(same(coef(f), coef(r)), info = paste(info, "coef"))
        expect_true(same(vcov(f), vcov(r)), info = paste(info, "vcov"))
    }
    for (fo in list(y ~ x + I(x^2) | f, y ~ log(x) + I(x^2) | f + g)) {
        info <- paste(deparse(fo), "remote FE, stored columns")
        f <- lm_xtx(fo, dc)
        r <- lm_xtx(fo, con, table = "dc")
        expect_true(same(coef(f), coef(r)), info = paste(info, "coef"))
        expect_true(same(vcov(f), vcov(r)), info = paste(info, "vcov"))
    }
    for (fo in list(y ~ xs + f1, y ~ xb * xs, y ~ xt + f1, y ~ xb * f2)) {
        info <- paste(deparse(fo), "remote")
        f <- lm_xtx(fo, d)
        r <- lm_xtx(fo, con, table = "d")
        expect_identical(is.na(coef(f)), is.na(coef(r)), info = paste(info, "aliased"))
        expect_true(same(coef(f), coef(r)), info = paste(info, "coef"))
        expect_true(same(vcov(f), vcov(r)), info = paste(info, "vcov"))
    }
    test_con_done(con)
}
