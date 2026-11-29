# demean_xtx(): the columns of X less their projection on the dummies of
# fixed effects (R/demean.R), against the residuals of lm() on the dummies
# (an exact QR projection) and fixest::demean().
source("helpers.R")
library(xtx)
library(xtx.fit)
nf <- asNamespace("xtx.fit")

# the residuals of the columns of X regressed on the dummies of f
exact <- function(X, f, w = NULL) {
    X <- as.matrix(X)
    d <- as.data.frame(lapply(f, factor))
    names(d) <- paste0("f", seq_along(d))
    D <- model.matrix(~ ., d)
    r <- if (is.null(w)) lm.fit(D, X)$residuals else lm.wfit(D, X, w)$residuals
    unname(as.matrix(r))
}
close_to <- function(E, R, tol = 1e-10) {
    max(abs(unname(E) - R)) <= tol * max(1, sqrt(mean(R^2)))
}

set.seed(42)
n <- 600L
X <- cbind(a = rnorm(n), b = rnorm(n, 5), c = runif(n) * 100)
f <- data.frame(id = sample(60, n, TRUE), yr = sample(8, n, TRUE), g = sample(15, n, TRUE))
w <- runif(n, 0.5, 2)

# One, two and three FE, with and without weights -----------------------------
for (k in 1:3) {
    expect_true(close_to(demean_xtx(X, f[seq_len(k)]), exact(X, f[seq_len(k)])), info = k)
    expect_true(close_to(demean_xtx(X, f[seq_len(k)], weights = w), exact(X, f[seq_len(k)], w)), info = k)
}
E <- demean_xtx(X, f)
expect_identical(dim(E), dim(X))
expect_identical(colnames(E), colnames(X))
# the order of the FE does not matter
expect_true(close_to(demean_xtx(X, f[3:1]), exact(X, f)))

# The forms of X and f --------------------------------------------------------
expect_equal(demean_xtx(X[, 1], f), unname(E[, 1, drop = FALSE]), tolerance = 1e-12)
expect_identical(demean_xtx(X, as.list(f)), E)
expect_identical(demean_xtx(X, as.matrix(f)), E)
expect_identical(demean_xtx(X, f$id), demean_xtx(X, f["id"]))
df <- demean_xtx(as.data.frame(X), f)
expect_true(is.data.frame(df))
expect_identical(as.matrix(df), E)
expect_identical(demean_xtx(as.data.frame(X), f, as.matrix = TRUE), E)
expect_identical(demean_xtx(as.list(as.data.frame(X)), f), as.list(as.data.frame(E)))
# factors and strings as FE, integers as X
fs <- data.frame(id = factor(f$id, levels = 100:1), yr = letters[f$yr])
expect_true(close_to(demean_xtx(X, fs), exact(X, f[1:2])))
Xi <- matrix(sample(100L, 2 * n, TRUE), n, 2)
expect_true(close_to(demean_xtx(Xi, f), exact(Xi, f)))

# Singletons are kept (their demeaned values are zero) -------------------------
f1 <- f
f1$id[1:3] <- 1001:1003
E1 <- demean_xtx(X, f1)
expect_true(close_to(E1, exact(X, f1)))
expect_true(max(abs(E1[1:3, ])) < 1e-10)

# A disconnected graph: two blocks of levels that never meet -------------------
f2 <- data.frame(id = c(sample(20, n / 2, TRUE), 100 + sample(20, n / 2, TRUE)),
                 g = c(sample(5, n / 2, TRUE), 100 + sample(5, n / 2, TRUE)),
                 h = c(sample(4, n / 2, TRUE), 100 + sample(4, n / 2, TRUE)))
expect_true(close_to(demean_xtx(X, f2[1:2]), exact(X, f2[1:2])))
expect_true(close_to(demean_xtx(X, f2, weights = w), exact(X, f2, w)))

# Columns that the FE absorb: zero, at the rounding of the column --------------
Xa <- cbind(X, one = 1e6, d = as.numeric(f$yr == 3), s = f$g * 10)
Ea <- demean_xtx(Xa, f)
expect_true(close_to(Ea[, 1:3], exact(X, f)))
expect_true(max(abs(Ea[, 4])) < 1e-7 && max(abs(Ea[, 5:6])) < 1e-10)

# Columns far from zero, or with FE far larger than what is left: accurate
# relative to the demeaned column, not to the column (the corrections are
# subtracted from the demeaned values). The reference is the projection of
# the column less its large part, which the FE span (an exact difference).
big <- (rnorm(60) * 1e6)[f$id]
Xb <- cbind(1e8 + X[, 1], big + X[, 1] * 1e-3)
Rb <- exact(cbind(Xb[, 1] - 1e8, Xb[, 2] - big), f)
Eb <- demean_xtx(Xb, f)
expect_true(max(sqrt(colSums((Eb - Rb)^2) / colSums(Rb^2))) < 1e-12)

# Missing values ---------------------------------------------------------------
Xn <- X
Xn[5, 2] <- NA
Xn[9, 1] <- Inf
fn <- f
fn$g[12] <- NA
wn <- w
wn[20] <- NA
wn[21] <- 0
ok <- setdiff(seq_len(n), c(5, 9, 12, 20, 21))
En <- demean_xtx(Xn, fn, weights = wn)
expect_identical(nrow(En), length(ok))
expect_true(close_to(En, exact(X[ok, ], f[ok, ], w[ok])))
Ef <- demean_xtx(Xn, fn, weights = wn, na.rm = FALSE)
expect_identical(nrow(Ef), n)
expect_true(all(is.na(Ef[-ok, ])))
expect_identical(Ef[ok, ], En)
expect_error(demean_xtx(X, fn[rep(NA_integer_, n), ]), "0 \\(non-NA\\) cases")

# Arguments --------------------------------------------------------------------
expect_error(demean_xtx(X, f, slope.vars = X[, 1], slope.flag = c(1L, 0L, 0L)), "slopes")
expect_error(demean_xtx(X, f, nthreads = 2), "Unknown arguments")
expect_error(demean_xtx(a ~ id, f), "must be a numeric")
expect_error(demean_xtx(X, f[1:10, ]), "one value per row")
expect_error(demean_xtx(X, f, weights = -w), "weights")
expect_error(demean_xtx(X, f, weights = w[1:10]), "weights")

# Conjugate gradients, formed and not: the same demeaned columns ---------------
R <- exact(X, f, w)
for (o in list(list(xtx.fe_solver = "pcg", xtx.fe_precond = "ichol"),
               list(xtx.fe_solver = "pcg", xtx.fe_precond = "jacobi", xtx.fe_form_max = 0))) {
    op <- options(o)
    expect_true(close_to(demean_xtx(X, f, weights = w), R), info = o$xtx.fe_precond)
    options(op)
}

# Refinement: a badly conditioned graph (individuals who rarely change group)
# solved by conjugate gradients needs corrections; the error reported is that
# of the result.
set.seed(7)
ni <- 300
id <- rep(seq_len(ni), each = 6)
spell <- cumsum(rep(c(TRUE, rep(FALSE, 5)), ni) | runif(ni * 6) < 0.05)
g <- sample.int(40, max(spell), TRUE)[spell]
Xl <- cbind(rnorm(ni * 6), 1e4 + rnorm(ni)[id] + rnorm(40)[g] + rnorm(ni * 6))
codes <- lapply(list(id, g), function(v) key_codes(data.frame(v = v))$codes)
# (the reference on the column without its offset, which the FE absorb:
# the QR of lm() rounds at the size of the column)
Rl <- exact(cbind(Xl[, 1], Xl[, 2] - 1e4), list(id, g))
op <- options(xtx.fe_solver = "pcg")
r0 <- nf$xf_demean(Xl, codes, tol = 1, iter = 0L)
r1 <- nf$xf_demean(Xl, codes, tol = 1e-13)
options(op)
expect_identical(r0$info$passes, 2L)
expect_true(r1$info$passes >= 3L)
expect_true(r1$info$converged)
rel <- function(E) max(sqrt(colMeans((E - Rl)^2)) / sqrt(colMeans(Rl^2)))
expect_true(rel(r1$x) < 1e-12)
expect_true(rel(r1$x) < rel(r0$x))
# the FE values give back the columns
back <- r1$x + r1$fe[[1]][id, ] + r1$fe[[2]][g, ]
expect_true(max(abs(back - Xl)) < 1e-8)

# FE assigned round robin: a system singular beyond the references of the
# pairwise graphs. Sums at their rounding are not solved for (conjugate
# gradients would break down on them): a tight tol is reached, in at most
# one correction.
rr <- list(rep(seq_len(300), each = 10), rep_len(seq_len(40), 3000), rep(seq_len(10), 300))
Xr <- cbind(rnorm(3000), rnorm(300)[rr[[1]]] + rnorm(40)[rr[[2]]] + rnorm(3000))
cr <- lapply(rr, function(v) key_codes(data.frame(v = v))$codes)
Rr <- exact(Xr, rr)
for (solver in c("dense", "pcg")) {
    op <- options(xtx.fe_solver = solver)
    rs <- nf$xf_demean(Xr, cr, tol = 1e-14)
    options(op)
    expect_true(rs$info$converged, info = solver)
    expect_true(rs$info$passes <= 3L, info = solver)
    expect_true(close_to(rs$x, Rr, 1e-12), info = solver)
}

# Threads: the columns are independent, the results those of one thread -------
cd <- lapply(f, function(v) key_codes(data.frame(v = v))$codes)
expect_identical(nf$xf_demean(X, cd, w, nthreads = -3L)$x, nf$xf_demean(X, cd, w, nthreads = 1L)$x)

# fixest::demean() --------------------------------------------------------------
if (requireNamespace("fixest", quietly = TRUE)) {
    Fx <- fixest::demean(X, f, weights = w, tol = 1e-13, iter = 10000L, nthreads = 1)
    expect_true(close_to(demean_xtx(X, f, weights = w), unname(Fx), 1e-9))
    expect_identical(dimnames(demean_xtx(X, f)), dimnames(Fx))
}
