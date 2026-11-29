# demean_xtx() and demean_coded(): the columns of X less their projection on
# the dummies of fixed effects (R/demean.R), against the residuals of lm() on the dummies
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
# pairwise graphs (conjugate gradients deflate the part of the sums outside
# the range of the system): a tight tol is reached, in at most one
# correction.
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

# demean_coded(): coded FE, several inputs, a fixed result ----------------------
ci <- lapply(f, function(v) match(v, sort(unique(v))))
cnt <- lapply(ci, tabulate)
y <- X[, 1] * 2 + rnorm(n)
for (k in 1:3) {
    r <- demean_coded(list(y = y, X = X), ci[seq_len(k)])
    R <- exact(cbind(y, X), f[seq_len(k)])
    expect_true(close_to(cbind(r$x$y, r$x$X), R), info = k)
    rw <- demean_coded(list(y = y, X = X), ci[seq_len(k)], weights = w)
    expect_true(close_to(cbind(rw$x$y, rw$x$X), exact(cbind(y, X), f[seq_len(k)], w)), info = k)
}
r <- demean_coded(list(y = y, X = X), ci, weights = w)
expect_identical(names(r), c("x", "passes", "solves", "converged", "error"))
expect_identical(names(r$x), c("y", "X"))
expect_true(is.double(r$x$y) && is.null(dim(r$x$y)) && length(r$x$y) == n)
expect_identical(dimnames(r$x$X), list(NULL, colnames(X)))
expect_true(is.integer(r$passes) && is.integer(r$solves) && isTRUE(r$converged))
expect_identical(length(r$error), 1L + ncol(X))
expect_true(all(r$error <= 1e-10))
# the same columns as demean_xtx(), and as one matrix (up to rounding: the
# columns are solved together)
expect_equal(r$x$X, demean_xtx(X, f, weights = w), tolerance = 1e-12)
expect_equal(demean_coded(cbind(y, X), ci, weights = w)$x, cbind(y = r$x$y, r$x$X), tolerance = 1e-12)
# a vector for a vector; one integer vector for one FE; counts given or not
expect_equal(demean_coded(y, ci, w)$x, r$x$y, tolerance = 1e-12)
expect_identical(demean_coded(y, ci[[1]])$x, demean_coded(list(y), ci[1])$x[[1]])
expect_identical(demean_coded(X, ci, counts = cnt), demean_coded(X, ci))
# integers converted; threads
expect_identical(demean_coded(Xi, ci)$x, demean_coded(Xi * 1, ci)$x)
expect_identical(demean_coded(X, ci, nthreads = 1)$x, demean_coded(X, ci)$x)
# iter = 0: one solve, the error not measured
r0 <- demean_coded(X, ci, iter = 0L)
expect_identical(c(r0$passes, r0$solves), c(2L, 1L))
expect_true(is.na(r0$converged) && all(is.na(r0$error)))

# Rows of zero weight are kept: their values less the FE of the other rows
w0 <- w
w0[c(3, 50, 400)] <- 0
D <- model.matrix(~ ., as.data.frame(lapply(f, factor)))
b0 <- lm.wfit(D, X, w0)$coefficients
b0[is.na(b0)] <- 0
r <- demean_coded(X, ci, weights = w0)
expect_true(close_to(r$x, unname(X - D %*% b0)))

# Disconnected components, FE assigned round robin, columns far from zero
c2 <- lapply(f2, function(v) match(v, sort(unique(v))))
expect_true(close_to(demean_coded(X, c2, w)$x, exact(X, f2, w)))
crr <- lapply(rr, function(v) match(v, sort(unique(v))))
for (solver in c("dense", "pcg")) {
    op <- options(xtx.fe_solver = solver)
    rs <- demean_coded(Xr, crr, tol = 1e-14)
    options(op)
    expect_true(rs$converged, info = solver)
    expect_true(close_to(rs$x, Rr, 1e-12), info = solver)
}
Ebc <- demean_coded(list(Xb[, 1], Xb[, 2]), ci)$x
expect_true(max(sqrt(colSums((do.call(cbind, Ebc) - Rb)^2) / colSums(Rb^2))) < 1e-12)
# columns that the FE absorb: measured against the rounding of the column
ra <- demean_coded(Xa, ci)
expect_true(ra$converged)
expect_true(max(abs(ra$x[, 4])) < 1e-7 && max(abs(ra$x[, 5:6])) < 1e-10)

# Validation: cheap checks, clear errors
expect_error(demean_coded(X, lapply(ci, as.double)), "integer vectors")
expect_error(demean_coded(X, lapply(ci, `[`, -1L)), "one code per row")
bad <- ci
bad[[2]][7] <- 0L
expect_error(demean_coded(X, bad), "1..G")
bad[[2]][7] <- NA_integer_
expect_error(demean_coded(X, bad), "1..G")
expect_error(demean_coded(X, ci, counts = lapply(cnt, `[`, -1L)), "length of `counts`")
expect_error(demean_coded(X, ci, counts = lapply(cnt, function(v) v + 1L)), "sum to the number of rows")
expect_error(demean_coded(X, ci, counts = cnt[1]), "one per fixed effect")
gap <- ci
gap[[1]][gap[[1]] == 2L] <- 1L
expect_error(demean_coded(X, gap), "has no row")
expect_error(demean_coded(X, ci, weights = ifelse(ci[[1]] == 2L, 0, w)), "zero weight")
expect_error(demean_coded(X, ci, weights = -w), "non-negative")
expect_error(demean_coded(X, ci, weights = replace(w, 1, NA)), "non-negative")
expect_error(demean_coded(X, ci, weights = w[-1]), "non-negative")
expect_error(demean_coded(Xn, ci), "not finite")
expect_error(demean_coded(list(y, X[-1, ]), ci), "same number of rows")
expect_error(demean_coded(as.data.frame(X), ci), "double vector or matrix")
expect_error(demean_coded(list("a"), ci), "double vector or matrix")
expect_error(demean_coded(X, ci, tol = -1), "tol")
expect_error(demean_coded(X, ci, iter = 1.5), "iter")

# fixest::demean() at a tight tolerance, several inputs ---------------------------
if (requireNamespace("fixest", quietly = TRUE)) {
    Fy <- fixest::demean(cbind(y, X), f, weights = w, tol = 1e-13, iter = 10000L, nthreads = 1)
    rc <- demean_coded(list(y, X), ci, weights = w)$x
    expect_true(close_to(cbind(rc[[1]], rc[[2]]), unname(Fy), 1e-9))
}
