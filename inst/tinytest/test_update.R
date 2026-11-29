# update() reuses the design of a fit when only weights, offset, start or
# control change (R/update.R), and otherwise evaluates the call again.
library(xtx.fit)
set.seed(11)
n <- 300
d <- data.frame(x = rnorm(n), f = factor(sample(letters[1:4], n, TRUE)), cl = sample(1:20, n, TRUE),
                o = runif(n, -0.2, 0.2), w0 = runif(n, 0.5, 2))
d$y <- 1 + d$x + as.integer(d$f) / 2 + rnorm(n)
d$k <- rpois(n, exp(0.3 * d$x + d$o))
w <- tabulate(sample(n, n, TRUE), n)

# linear model: new weights equal a full refit with them, and the resampled rows
fit <- lm_xtx(y ~ x + f, d)
u <- update(fit, weights = w)
d$w <- w
expect_equal(coef(u), coef(lm_xtx(y ~ x + f, d, weights = w)))
expect_equal(vcov(u), vcov(lm_xtx(y ~ x + f, d, weights = w)))
expect_equal(unname(coef(u)), unname(coef(lm(y ~ x + f, d[rep(seq_len(n), w), ]))))
expect_identical(u$call$weights, quote(w))

# generalized linear model, with an offset kept from the original fit
gfit <- glm_xtx(k ~ x + f, poisson, d, offset = o)
g <- update(gfit, weights = w)
expect_equal(coef(g), coef(glm_xtx(k ~ x + f, poisson, d, offset = o, weights = w)))
expect_equal(coef(g), coef(glm(k ~ x + f, poisson, d, offset = o, weights = w)), tolerance = 1e-6)
expect_equal(unname(coef(g)), unname(coef(glm(k ~ x + f, poisson, d[rep(seq_len(n), w), ], offset = o))),
             tolerance = 1e-6)

# original weights are kept when only the offset changes
wfit <- lm_xtx(y ~ x, d, weights = w0)
expect_equal(coef(update(wfit, offset = d$o)), coef(lm_xtx(y ~ x, d, weights = w0, offset = o)))

# start and control
expect_equal(coef(update(gfit, start = coef(gfit))), coef(gfit), tolerance = 1e-8)
expect_equal(suppressWarnings(update(gfit, control = list(maxit = 1)))$iter, 1L)

# anything else evaluates the call again, as stats::update()
expect_equal(coef(update(fit, . ~ . - f)), coef(lm_xtx(y ~ x, d)))
expect_equal(coef(update(fit, weights = w0, data = d)), coef(lm_xtx(y ~ x + f, d, weights = w0)))
expect_true(is.call(update(fit, weights = w, evaluate = FALSE)))
# fixed effects, with a clustered covariance: the call is evaluated again
fefit <- lm_xtx(y ~ x | f, d, vcov = ~cl)
expect_equal(coef(update(fefit, weights = w)), coef(lm_xtx(y ~ x | f, d, weights = w, vcov = ~cl)))
expect_equal(vcov(update(fefit, weights = w)), vcov(lm_xtx(y ~ x | f, d, weights = w, vcov = ~cl)))
