## GLM families as functions of columns (xf_column_family(), R/family.R),
## against the family objects of stats: links, variances and deviance
## residuals, in memory and on remote columns; and how the response of a
## GLM is weighted.
source("helpers.R")
library(xtx)
library(xtx.fit)
nf <- asNamespace("xtx.fit")
xf_column_family <- nf$xf_column_family

same <- function(a, b, tol = 1e-8) isTRUE(all.equal(as.vector(a), as.vector(b), tolerance = tol))

fams <- list(binomial(), binomial("probit"), binomial("cloglog"), binomial("cauchit"), poisson(), poisson("sqrt"),
             gaussian(), gaussian("log"), Gamma(), Gamma("log"), inverse.gaussian(), quasipoisson(),
             quasi(variance = "mu^2", link = "log"))
eta <- seq(-1.5, 1.5, length.out = 25)
for (fm in fams) {
    info <- paste(fm$family, fm$link)
    cf <- xf_column_family(fm)
    ## (the inverse link of the inverse links needs eta > 0)
    e <- if (fm$link %in% c("inverse", "1/mu^2", "sqrt", "identity") && fm$family != "gaussian") abs(eta) + 0.5 else eta
    mu <- fm$linkinv(e)
    expect_true(same(cf$linkinv(e), mu, 1e-14), info = paste(info, "linkinv"))
    expect_true(same(cf$mu.eta(e), fm$mu.eta(e), 1e-14), info = paste(info, "mu.eta"))
    expect_true(same(cf$mu_eta(e, mu), fm$mu.eta(e), 1e-14), info = paste(info, "mu_eta"))
    expect_true(same(cf$variance(mu), fm$variance(mu), 1e-14), info = paste(info, "variance"))
    expect_true(same(cf$linkfun(mu), fm$linkfun(mu), 1e-12), info = paste(info, "linkfun"))
    yy <- if (fm$family %in% c("binomial", "quasibinomial")) rep(c(0, 1), length.out = length(mu))
          else if (fm$family %in% c("poisson", "quasipoisson")) rep(0:3, length.out = length(mu)) else mu * 1.3
    expect_true(same(cf$dev(yy, mu, 1), fm$dev.resids(yy, mu, rep(1, length(mu))), 1e-12), info = paste(info, "dev"))
}
expect_error(xf_column_family(structure(list(family = "tweedie", link = "log"), class = "family")), "supports the families")
expect_identical(xf_column_family(poisson())$family, "poisson")
expect_null(xf_column_family(gaussian())$boundary)

## ---- remote columns: the same arithmetic in SQL ----
if (requireNamespace("duckdb", quietly = TRUE)) {
    set.seed(71)
    n <- 300
    d <- data.frame(id = seq_len(n), x = rnorm(n))
    d$yb <- rbinom(n, 1, plogis(0.4 * d$x))
    d$yp <- rpois(n, exp(0.3 * d$x))
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(~ x, con, table = "d")
    for (fm in list(binomial("probit"), binomial(), poisson(), Gamma("log"))) {
        info <- paste("remote", fm$family, fm$link)
        cf <- xf_column_family(fm)
        er <- 0.2 * design_column(R, "x")
        e <- 0.2 * d$x
        expect_true(same(sum(cf$linkinv(er)), sum(fm$linkinv(e)), 1e-12), info = paste(info, "linkinv"))
        expect_true(same(sum(cf$mu.eta(er)), sum(fm$mu.eta(e)), 1e-12), info = paste(info, "mu.eta"))
        yv <- if (fm$family == "binomial") "yb" else "yp"
        yy <- d[[yv]] + as.numeric(fm$family == "Gamma")
        yr <- design_column(R, yv) + as.numeric(fm$family == "Gamma")
        expect_true(same(sum(cf$dev(yr, cf$linkinv(er), 1)), sum(fm$dev.resids(yy, fm$linkinv(e), 1)), 1e-10),
                    info = paste(info, "dev"))
        v <- cf$valid(er, cf$linkinv(er))
        if (!is.null(v)) expect_equal(unname(col_sums(!v)), 0, info = paste(info, "valid"))
    }
    test_con_done(con)
}

## The compression of a GLM is weighted only when weights are given (or a
## two-column response gives trials), in memory as remotely
kp <- xf_column_family(poisson())
kb <- xf_column_family(binomial())
mem_cols <- function(Y, w, k) {
    r <- nf$xf_response(nf$xf_response_memory(Y), k)
    nf$xf_glm_cols(r$y, r$a, r$b, if (is.null(w)) rep(1, NROW(Y)) else w, NULL, k, r$cbind, weighted = !is.null(w))
}
expect_false(mem_cols(c(1, 2, 3), NULL, kp)$weighted)
expect_true(mem_cols(c(1, 2, 3), c(1, 1, 2), kp)$weighted)
expect_true(mem_cols(cbind(c(1, 2), c(0, 1)), NULL, kb)$weighted)
