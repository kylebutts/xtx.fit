# Fits with fixed effects on several threads: identical for a given
# number of threads, up to rounding across numbers of threads (the C
# kernels themselves are tested in xtx).
source("helpers.R")
library(xtx)
library(xtx.fit)
## the largest number of threads (xtx's cap, with OMP_THREAD_LIMIT)
max_threads <- local({
    op <- options(xtx.threads = 0)
    on.exit(options(op))
    design_threads()
})

old_threads <- design_threads()
set.seed(7)
n <- 40000
fd <- data.frame(id = rep(1:4000, each = 10), t = rep(1:10, 4000), firm = sample(300, n, TRUE),
                 x1 = rnorm(n), x2 = rnorm(n), w = runif(n) + 0.1)
fd$y <- fd$x1 - fd$x2 + rnorm(300)[fd$firm] + rnorm(4000)[fd$id] + rnorm(n)
fd$cnt <- rpois(n, exp(0.3 * fd$x1))
perm <- sample(n)

# FE fits: identical for a given number of threads; up to rounding across
# numbers of threads; with one thread the values of the package before the
# threaded sums, stored as hexadecimal strings by sprintf("%a") (local runs
# only: BLAS): the file holds fe_fits() as computed at ba44828 with this
# file's code, when every reduced system of these fits was factored
# densely (now forced: by its cost the default takes conjugate gradients
# for the Poisson fit).
fe_fits <- function() {
    hex <- function(f) sprintf("%a", unname(c(coef(f), as.vector(vcov(f)), f$rss, unlist(f$fixef),
                                              f$deviance)))
    pd <- fd[perm, ]
    list(f3 = hex(lm_xtx(y ~ x1 + x2 | id + firm + t, fd)),
         f3w = hex(lm_xtx(y ~ x1 + x2 | id + firm + t, fd, weights = fd$w, vcov = ~firm)),
         f3perm = hex(lm_xtx(y ~ x1 + x2 | id + firm + t, pd, vcov = ~id)),
         f2 = hex(lm_xtx(y ~ x1 | firm + t, fd, vcov = ~t)),
         pois = hex(glm_xtx(cnt ~ x1 + x2 | id + firm, fd, family = poisson())))
}
op <- options(xtx.fe_refine = 1L, xtx.fe_solver = "dense")
design_threads(1)
r1 <- fe_fits()
expect_true(strict_identical(r1, fe_fits()))
ref_file <- "fe_threads_ref.rds"
if (at_home() && file.exists(ref_file)) {
    ref <- readRDS(ref_file)
    for (k in names(ref)) expect_identical(r1[[k]], ref[[k]], info = paste("1 thread, stored:", k))
}
if (max_threads > 1L) {
    design_threads(min(4L, max_threads))
    ra <- fe_fits()
    expect_true(strict_identical(ra, fe_fits()))
    num <- function(h) suppressWarnings(as.numeric(h))
    for (k in names(r1)) expect_equal(num(ra[[k]]), num(r1[[k]]), tolerance = 1e-9, info = k)
    expect_true(any(!mapply(identical, ra, r1)))
}
options(op)
design_threads(old_threads)

# ---- the refinement step (xtx.fe_refine = "auto", default): its
# correction is always applied; the residuals are computed again only when
# the correction is not negligible. Coefficients and FE values are those of
# one step with the residuals recomputed (fe_refine = 1); the residual sum
# of squares and the covariance agree to rounding.
fd$big4 <- fd$x2 + 1e4
fd$big6 <- fd$x2 + 1e6
cases <- list(simple = list(y ~ x1 + x2 | id + firm + t, "iid", TRUE),
              cluster = list(y ~ x1 + x2 | id + firm + t, ~firm, TRUE),
              uncentered4 = list(y ~ x1 + big4 | id + firm + t, "iid", FALSE),
              uncentered6 = list(y ~ x1 + big6 | id + firm + t, ~firm, FALSE))
pass <- character()
for (nm in names(cases)) {
    cs <- cases[[nm]]
    op <- options(xtx.fe_center = cs[[3]])
    a <- lm_xtx(cs[[1]], fd, vcov = cs[[2]])
    options(xtx.fe_refine = 1L)
    b <- lm_xtx(cs[[1]], fd, vcov = cs[[2]])
    options(op)
    options(xtx.fe_refine = NULL)
    expect_identical(coef(a), coef(b), info = nm)
    expect_identical(a$fixef, b$fixef, info = nm)
    expect_equal(a$rss, b$rss, tolerance = 1e-14, info = nm)
    expect_equal(vcov(a), vcov(b), tolerance = 1e-10, info = nm)
    expect_identical(b$fe_info$resid_pass, "done", info = nm)
    pass[nm] <- a$fe_info$resid_pass
}
# skipped on the well-conditioned panels, not where the step corrects
# much (variables far from zero, not centered: the one-pass aggregates
# lose digits, b moves by 1e-6 and 4e-3 standard errors)
expect_identical(unname(pass), c("skipped", "skipped", "done", "done"))

# FE fits through conjugate gradients (matrix-free and formed): one thread
# identical across runs (and to the stored values of fe_pcg_fits_ref.rds,
# when it exists: generated as fe_pcg_ref.rds, with pcg_fits()).
pcg_fits <- function() {
    hex <- function(f) sprintf("%a", unname(c(coef(f), as.vector(vcov(f)), f$rss, unlist(f$fixef))))
    out <- list()
    for (fm in c(0, Inf)) {
        op <- options(xtx.fe_solver = "pcg", xtx.fe_form_max = fm,
                      xtx.fe_refine = 1L)
        out[[paste("f3", fm)]] <- hex(lm_xtx(y ~ x1 + x2 | id + firm + t, fd, vcov = ~firm))
        out[[paste("f3w", fm)]] <- hex(lm_xtx(y ~ x1 + x2 | id + firm + t, fd, weights = fd$w))
        options(op)
    }
    out
}
design_threads(1)
pf1 <- pcg_fits()
expect_true(strict_identical(pf1, pcg_fits()))
ref_file <- "fe_pcg_fits_ref.rds"
if (at_home() && file.exists(ref_file)) {
    ref <- readRDS(ref_file)
    for (k in names(ref)) expect_identical(pf1[[k]], ref[[k]], info = paste("pcg fits, 1 thread, stored:", k))
}
# a reduced system large enough for threads (9000 firms, matrix-free):
# identical across runs on 4 threads, one thread's values up to rounding
if (full_tests && max_threads > 1L) {
    set.seed(12)
    nb <- 300000L
    bd <- data.frame(id = rep(1:30000, each = 10), t = rep(1:10, 30000), firm = sample(9000, nb, TRUE),
                     x1 = rnorm(nb))
    bd$y <- bd$x1 + rnorm(9000)[bd$firm] + rnorm(30000)[bd$id] + rnorm(nb)
    big <- function() {
        op <- options(xtx.fe_solver = "pcg", xtx.fe_form_max = 0)
        on.exit(options(op))
        f <- lm_xtx(y ~ x1 | id + firm + t, bd)
        c(coef(f), as.vector(vcov(f)), f$rss, unlist(f$fixef))
    }
    design_threads(1)
    b1 <- big()
    design_threads(min(4L, max_threads))
    b4 <- big()
    expect_true(strict_identical(b4, big()))
    expect_equal(b4, b1, tolerance = 1e-9)
}
design_threads(old_threads)
