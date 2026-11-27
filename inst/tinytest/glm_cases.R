# Cases shared by test_parity_glm.R (in memory and remote):
# the same models, each compared with glm() on the same rows.
#
# What "the same fit as glm()" means. glm() stops when the deviance changes
# by less than epsilon = 1e-8, which is one or two iterations short of the
# optimum: on these cases its coefficients are up to 7e-5 standard errors
# from it, and two routes to the optimum (other starting values) differ by
# as much. So a fit is compared with glm() in two tiers:
# * at the default control: the same decisions exactly (aliased
#   coefficients, degrees of freedom, observations), coefficients within
#   1e-3 standard errors, covariance and dispersion within 1e-3;
# * at `glm_tight` (both fits run to the limit of the deviance criterion,
#   where two routes agree to about 3e-7 standard errors): within 1e-6.
# Deviances and AIC are flat at the optimum: within 1e-8 in both tiers. The
# number of iterations and the text of warnings are not compared.

glm_data <- function(n = 1500, seed = 42) {
    set.seed(seed)
    d <- data.frame(
        x = rnorm(n),
        xd = sample(1:4, n, TRUE),
        f = sample(c("b", "a", "c", "d"), n, TRUE),
        g = sample(c("u", "v", "w"), n, TRUE),
        w = runif(n, 0.5, 2),
        e = runif(n, 1, 3),
        id = seq_len(n))
    eta <- 0.3 * d$x + as.integer(factor(d$f)) / 4 - 0.5
    d$yb <- rbinom(n, 1, plogis(eta))
    d$yp <- rpois(n, d$e * exp(0.2 * d$xd + as.integer(factor(d$g)) / 5 - 1))
    d$yg <- rgamma(n, 2, scale = exp(0.1 * d$xd + as.integer(factor(d$f)) / 10) / 2)
    d$s <- rbinom(n, 5, plogis(0.2 * d$xd - 0.5))
    d$fl <- 5 - d$s
    d$prop <- d$s / 5
    d$five <- 5
    d$le <- log(d$e)
    d$xd2 <- 2 * d$xd   # aliased with xd
    d$fy <- ifelse(d$yb == 1, "yes", "no")
    d$sep <- as.integer(d$x > 0)  # complete separation on x
    d$yb[5] <- NA
    d$x[7] <- NA
    d$w[11] <- 0
    d
}

# name, formula, family, weights column, offset column
glm_cases <- list(
    list("logit x*f", yb ~ x * f, binomial()),
    list("logit factors", yb ~ xd * f + g, binomial()),
    list("logit weights", yb ~ xd + g, binomial(), "w"),
    list("probit", yb ~ xd + f, binomial("probit")),
    list("cloglog", yb ~ xd + f, binomial("cloglog")),
    list("cauchit", yb ~ x + g, binomial("cauchit")),
    list("binomial cbind", cbind(s, fl) ~ xd + g, binomial()),
    list("binomial proportions", prop ~ xd + g, binomial(), "five"),
    list("poisson offset()", yp ~ xd + g + offset(log(e)), poisson()),
    list("poisson offset arg", yp ~ x + g, poisson(), NULL, "le"),
    list("poisson no intercept", yp ~ 0 + g + xd, poisson()),
    list("gaussian", yg ~ xd + f, gaussian()),
    list("gaussian log", yg ~ x + f, gaussian("log"), "w"),
    list("Gamma inverse", yg ~ x + f, Gamma()),
    list("Gamma log", yg ~ xd + f, Gamma("log"), "w"),
    list("inverse.gaussian", yg ~ xd + f, inverse.gaussian()),
    list("quasibinomial", yb ~ x + f, quasibinomial()),
    list("quasipoisson", yp ~ xd + g, quasipoisson()),
    list("aliased", yb ~ xd + f + xd2, binomial()),
    list("poisson sqrt", yp ~ xd + g, poisson("sqrt")),
    list("poisson identity", yp ~ xd + g, poisson("identity")),
    list("gaussian inverse", yg ~ xd + g, gaussian("inverse")),
    list("quasi mu^2 log", yg ~ x + f, quasi(link = "log", variance = "mu^2")),
    list("quasi mu(1-mu) logit", prop ~ xd + g, quasi(link = "logit", variance = "mu(1-mu)")),
    list("quasi mu^3 1/mu^2", yg ~ xd + f, quasi(link = "1/mu^2", variance = "mu^3")),
    list("quasi constant", yg ~ xd + g, quasi()))

# The control of the tight tier (see the header).
glm_tight <- list(epsilon = 1e-13, maxit = 100)

glm_ref <- function(cs, d, control = list()) {
    eval(bquote(glm(.(cs[[2]]), family = .(cs[[3]]), data = d,
                    weights = .(if (length(cs) >= 4 && !is.null(cs[[4]])) as.name(cs[[4]])),
                    offset = .(if (length(cs) >= 5 && !is.null(cs[[5]])) as.name(cs[[5]])),
                    control = .(control))))
}

# The fit `a` is that of `b` (a glm): see the header. `tol`: 1e-3 at the
# default control, 1e-6 when both were fitted with glm_tight.
glm_same <- function(a, b, info, tol = 1e-3) {
    same <- function(u, v, tolerance = 1e-8) isTRUE(all.equal(unname(u), unname(v), tolerance = tolerance))
    ## decisions: exact
    expect_identical(is.na(coef(a)), is.na(coef(b)), info = paste(info, "aliased"))
    expect_equal(df.residual(a), df.residual(b), info = paste(info, "df"))
    expect_equal(a$df.null, b$df.null, info = paste(info, "df null"))
    expect_equal(nobs(a), nobs(b), info = paste(info, "nobs"))
    ## the optimum: coefficients in standard errors of the reference (a
    ## saturated fit has none: relative to the coefficients)
    ok <- !is.na(coef(b))
    se <- sqrt(diag(vcov(b)))[ok]
    scale <- ifelse(is.finite(se) & se > 0, se, pmax(abs(coef(b)[ok]), 1))
    expect_true(all(abs(coef(a)[ok] - coef(b)[ok]) <= tol * scale), info = paste(info, "coef"))
    expect_true(same(vcov(a), vcov(b), tol), info = paste(info, "vcov"))
    expect_true(same(summary(a)$dispersion, summary(b)$dispersion, tol), info = paste(info, "dispersion"))
    ## flat at the optimum
    expect_true(same(deviance(a), deviance(b)), info = paste(info, "deviance"))
    expect_true(same(a$null.deviance, b$null.deviance), info = paste(info, "null deviance"))
    expect_true(same(AIC(a), AIC(b)) || (is.na(AIC(a)) && is.na(AIC(b))), info = paste(info, "AIC"))
}

# Warnings of an expression, and its value.
glm_warnings <- function(expr) {
    w <- character()
    v <- withCallingHandlers(expr, warning = function(cond) {
        w <<- c(w, conditionMessage(cond))
        invokeRestart("muffleWarning")
    })
    list(value = v, warnings = w)
}
