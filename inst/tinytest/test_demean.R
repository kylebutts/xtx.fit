# demean_xtx(): the columns of X less their projection on the dummies of
# fixed effects (R/demean.R), against the residuals of lm() on the dummies
# (an exact QR projection), fixest::demean() and fixest::fixef(), with fixed
# effects of any type (coded = FALSE) and coded as integers (coded = TRUE).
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
# (a zero weight is kept: the row is its values less the FE of the others)
w21 <- replace(w, 21, 0)
ok <- setdiff(seq_len(n), c(5, 9, 12, 20))
En <- demean_xtx(Xn, fn, weights = wn)
expect_identical(nrow(En), length(ok))
expect_true(close_to(En, exact(X[ok, ], f[ok, ], w21[ok])))
Ef <- demean_xtx(Xn, fn, weights = wn, na.rm = FALSE)
expect_identical(nrow(Ef), n)
expect_true(all(is.na(Ef[-ok, ])))
expect_identical(Ef[ok, ], En)
rn <- demean_xtx(Xn, fn, weights = wn, details = TRUE)
expect_identical(rn$removed, c(5L, 9L, 12L, 20L))
expect_identical(rn$x, En)
expect_identical(demean_xtx(Xn, fn, weights = wn, na.rm = FALSE, details = TRUE)$x, Ef)
expect_error(demean_xtx(X, fn[rep(NA_integer_, n), ]), "0 \\(non-NA\\) cases")

# Arguments --------------------------------------------------------------------
expect_error(demean_xtx(X, f, slope.vars = X[, 1], slope.flag = c(1L, 0L, 0L)), "slopes")
expect_error(demean_xtx(X, f, fixef.algo = list()), "Unknown arguments")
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


# The shape of the result: that of X, or one matrix with as.matrix = TRUE ------
y <- X[, 1] * 2 + rnorm(n)
expect_true(is.double(demean_xtx(y, f, as.matrix = FALSE)) && is.null(dim(demean_xtx(y, f, as.matrix = FALSE))))
expect_identical(dim(demean_xtx(y, f)), c(n, 1L))
expect_identical(demean_xtx(y, f, as.matrix = FALSE), drop(demean_xtx(y, f)))
expect_identical(demean_xtx(X, f, as.matrix = FALSE), E)
L <- demean_xtx(list(y = y, X = X), f)
expect_identical(names(L), c("y", "X"))
expect_true(is.null(dim(L$y)) && identical(dimnames(L$X), list(NULL, colnames(X))))
M <- demean_xtx(list(y = y, X = X), f, as.matrix = TRUE)
expect_identical(colnames(M), c("y", colnames(X)))
expect_equal(M, cbind(y = L$y, L$X), tolerance = 1e-12)
expect_identical(colnames(demean_xtx(list(y, unname(X)), f, as.matrix = TRUE)), NULL)
expect_identical(demean_xtx(list(X = X), f, as.matrix = TRUE), demean_xtx(list(X = X), f)$X)
# a data frame keeps its class and gets compact row names
dfr <- demean_xtx(data.frame(X, row.names = paste0("r", seq_len(n))), f)
expect_identical(attr(dfr, "row.names"), seq_len(n))

# Coded FE: several inputs, a fixed result --------------------------------------
ci <- lapply(f, function(v) match(v, sort(unique(v))))
cnt <- lapply(ci, tabulate)
dc <- function(...) demean_xtx(..., coded = TRUE, details = TRUE)
for (k in 1:3) {
    r <- dc(list(y = y, X = X), ci[seq_len(k)])
    R <- exact(cbind(y, X), f[seq_len(k)])
    expect_true(close_to(cbind(r$x$y, r$x$X), R), info = k)
    rw <- dc(list(y = y, X = X), ci[seq_len(k)], weights = w)
    expect_true(close_to(cbind(rw$x$y, rw$x$X), exact(cbind(y, X), f[seq_len(k)], w)), info = k)
}
r <- dc(list(y = y, X = X), ci, weights = w)
expect_identical(names(r), c("x", "fixef", "passes", "solves", "converged", "error", "removed"))
expect_identical(names(r$x), c("y", "X"))
expect_true(is.double(r$x$y) && is.null(dim(r$x$y)) && length(r$x$y) == n)
expect_identical(dimnames(r$x$X), list(NULL, colnames(X)))
expect_true(is.integer(r$passes) && is.integer(r$solves) && isTRUE(r$converged))
expect_identical(names(r$error), c("y", colnames(X)))
expect_true(all(r$error <= 1e-10))
expect_null(r$fixef)
expect_identical(r$removed, integer(0))
# the same columns as without coding, and as one matrix (up to rounding: the
# columns are solved together)
expect_equal(r$x$X, demean_xtx(X, f, weights = w), tolerance = 1e-12)
expect_equal(dc(cbind(y, X), ci, weights = w)$x, cbind(y = r$x$y, r$x$X), tolerance = 1e-12)
expect_identical(demean_xtx(list(y = y, X = X), ci, w, coded = TRUE), r$x)
# a vector for a vector (as.matrix = FALSE); one integer vector for one FE;
# counts given or not; a data frame
expect_equal(dc(y, ci, w, as.matrix = FALSE)$x, r$x$y, tolerance = 1e-12)
expect_identical(dc(y, ci[[1]], as.matrix = FALSE)$x, dc(list(y), ci[1])$x[[1]])
expect_identical(dc(X, ci, counts = cnt), dc(X, ci))
expect_identical(as.matrix(dc(as.data.frame(X), ci)$x), dc(X, ci)$x)
expect_true(is.data.frame(dc(as.data.frame(X), ci)$x))
# integers converted; threads; na.rm is not used
expect_identical(dc(Xi, ci)$x, dc(Xi * 1, ci)$x)
expect_identical(dc(X, ci, nthreads = 1)$x, dc(X, ci)$x)
expect_identical(dc(X, ci, na.rm = FALSE), dc(X, ci))
# iter = 0: one solve, the error not measured (NA for each column)
r0 <- dc(X, ci, iter = 0L)
expect_identical(c(r0$passes, r0$solves), c(2L, 1L))
expect_true(is.na(r0$converged))
expect_identical(r0$error, setNames(rep(NA_real_, ncol(X)), colnames(X)))

# Rows of zero weight are kept: their values less the FE of the other rows
w0 <- w
w0[c(3, 50, 400)] <- 0
D <- model.matrix(~ ., as.data.frame(lapply(f, factor)))
b0 <- lm.wfit(D, X, w0)$coefficients
b0[is.na(b0)] <- 0
r <- dc(X, ci, weights = w0)
expect_true(close_to(r$x, unname(X - D %*% b0)))
# the same rule without coding
expect_identical(demean_xtx(X, f, weights = w0, details = TRUE)$removed, integer(0))
expect_true(close_to(demean_xtx(X, f, weights = w0), unname(X - D %*% b0)))

# Disconnected components, FE assigned round robin, columns far from zero
c2 <- lapply(f2, function(v) match(v, sort(unique(v))))
expect_true(close_to(dc(X, c2, w)$x, exact(X, f2, w)))
crr <- lapply(rr, function(v) match(v, sort(unique(v))))
for (solver in c("dense", "pcg")) {
    op <- options(xtx.fe_solver = solver)
    rs <- dc(Xr, crr, tol = 1e-14)
    options(op)
    expect_true(rs$converged, info = solver)
    expect_true(close_to(rs$x, Rr, 1e-12), info = solver)
}
Ebc <- dc(list(Xb[, 1], Xb[, 2]), ci)$x
expect_true(max(sqrt(colSums((do.call(cbind, Ebc) - Rb)^2) / colSums(Rb^2))) < 1e-12)
# columns that the FE absorb: measured against the rounding of the column
ra <- dc(Xa, ci)
expect_true(ra$converged)
expect_true(max(abs(ra$x[, 4])) < 1e-7 && max(abs(ra$x[, 5:6])) < 1e-10)

# Validation: cheap checks, clear errors
expect_error(dc(X, lapply(ci, as.double)), "integer vectors")
expect_error(dc(X, lapply(ci, `[`, -1L)), "one code per row")
bad <- ci
bad[[2]][7] <- 0L
expect_error(dc(X, bad), "1..G")
bad[[2]][7] <- NA_integer_
expect_error(dc(X, bad), "1..G")
expect_error(dc(X, ci, counts = lapply(cnt, `[`, -1L)), "length of `counts`")
expect_error(dc(X, ci, counts = lapply(cnt, function(v) v + 1L)), "sum to the number of rows")
expect_error(dc(X, ci, counts = cnt[1]), "one per fixed effect")
expect_error(dc(X, ci, weights = -w), "non-negative")
expect_error(dc(X, ci, weights = replace(w, 1, NA)), "non-negative")
expect_error(dc(X, ci, weights = w[-1]), "non-negative")
expect_error(dc(Xn, ci), "not finite")
expect_error(dc(list(y, X[-1, ]), ci), "same number of rows")
expect_error(dc(list("a"), ci), "must be a numeric")
expect_error(dc(X, ci, tol = -1), "tol")
expect_error(dc(X, ci, iter = 1.5), "iter")
expect_error(demean_xtx(X, f, counts = cnt), "coded = TRUE")
expect_error(demean_xtx(X, ci, coded = TRUE, fixef = TRUE), "details = TRUE")
expect_error(demean_xtx(X, f, coded = NA), "TRUE or FALSE")
expect_error(demean_xtx(X, f, nthreads = "a"), "nthreads")
expect_error(dc(X, ci, slope.flag = 1L), "slopes")

# fixest::demean() at a tight tolerance, several inputs ---------------------------
if (requireNamespace("fixest", quietly = TRUE)) {
    Fy <- fixest::demean(cbind(y, X), f, weights = w, tol = 1e-13, iter = 10000L, nthreads = 1)
    rc <- dc(list(y, X), ci, weights = w)$x
    expect_true(close_to(cbind(rc[[1]], rc[[2]]), unname(Fy), 1e-9))
}

# Threads: the same result whatever their number, both modes --------------------
for (nt in c(1L, 2L, 4L)) {
    expect_identical(demean_xtx(X, f, weights = w, nthreads = nt), demean_xtx(X, f, weights = w, nthreads = 1L),
                     info = nt)
    expect_identical(dc(list(y, X), ci, weights = w, fixef = TRUE, nthreads = nt),
                     dc(list(y, X), ci, weights = w, fixef = TRUE, nthreads = 1L), info = nt)
}
# (the option of 'xtx' is restored)
expect_identical(getOption("xtx.threads"), {demean_xtx(X, f, nthreads = 2L); getOption("xtx.threads")})

# The values of the fixed effects ------------------------------------------------
# X - E = sum_k A_k[codes_k, ] for every column, on the rows used (rows of
# zero weight included)
back <- function(r, codes) {
    E <- r$x
    if (is.list(E)) E <- do.call(cbind, E)
    Reduce(`+`, lapply(seq_along(codes), function(k) r$fixef[[k]][codes[[k]], , drop = FALSE]))
}
fe_ok <- function(r, Xu, codes, tol = 1e-9) {
    E <- r$x
    if (is.list(E)) E <- do.call(cbind, E)
    max(abs(unname(Xu - E - back(r, codes)))) <= tol * max(1, max(abs(Xu)))
}
for (k in 1:3) for (ww in list(NULL, w, w0)) {
    r <- dc(list(y = y, X = X), ci[seq_len(k)], weights = ww, fixef = TRUE)
    expect_true(fe_ok(r, cbind(y, X), ci[seq_len(k)]), info = k)
    expect_identical(names(r$fixef), names(ci)[seq_len(k)])
    expect_identical(dim(r$fixef[[1]]), c(length(cnt[[1]]), 1L + ncol(X)))
    expect_identical(colnames(r$fixef[[1]]), c("y", colnames(X)))
}
# iter = 0, a vector, columns absorbed or far from zero, round robin
expect_true(fe_ok(dc(X, ci, iter = 0L, fixef = TRUE), X, ci))
expect_true(fe_ok(dc(y, ci, fixef = TRUE), cbind(y), ci))
expect_true(fe_ok(dc(Xa, ci, fixef = TRUE), Xa, ci))
expect_true(fe_ok(dc(Xb, ci, fixef = TRUE), Xb, ci))
for (solver in c("dense", "pcg")) {
    op <- options(xtx.fe_solver = solver)
    expect_true(fe_ok(dc(Xr, crr, fixef = TRUE, tol = 1e-14), Xr, crr), info = solver)
    options(op)
}
# without coding: named by the levels among the rows used, after the rows
# with missing values are removed
rf <- demean_xtx(Xn, fn, weights = wn, fixef = TRUE, details = TRUE)
expect_identical(rownames(rf$fixef$id), as.character(sort(unique(f$id[ok]))))
cf <- lapply(fn[ok, ], function(v) match(v, sort(unique(v))))
expect_true(fe_ok(rf, X[ok, ], cf))
fs_r <- demean_xtx(X, fs, fixef = TRUE, details = TRUE)
expect_identical(rownames(fs_r$fixef$yr), letters[sort(unique(f$yr))])
# the normalization: the largest FE has no reference; for each other FE, the
# first level of each connected component of its graph with the largest is
# zero (two components here, levels 1 and 6 of g and of h)
r2 <- dc(X, c2, fixef = TRUE)
expect_true(fe_ok(r2, X, c2))
expect_identical(unname(r2$fixef$g[c(1, 6), ]), matrix(0, 2, ncol(X)))
expect_identical(unname(r2$fixef$h[c(1, 5), ]), matrix(0, 2, ncol(X)))
expect_true(all(r2$fixef$id != 0))

# Against fixest::fixef() of feols(): the FE of y less x b are those of the
# columns combined; their differences within a FE (identified: one connected
# component) agree at a tight tolerance (fixest at fixef.tol = 1e-11, the
# smallest it takes)
if (requireNamespace("fixest", quietly = TRUE)) {
    d <- data.frame(y = y, a = X[, 1], b = X[, 2], f)
    for (k in 2:3) for (ww in list(NULL, w)) {
        fml <- as.formula(paste("y ~ a + b |", paste(names(f)[seq_len(k)], collapse = " + ")))
        fit <- fixest::feols(fml, d, weights = ww, fixef.tol = 1e-11, fixef.iter = 100000L, nthreads = 1, notes = FALSE)
        fx <- fixest::fixef(fit, fixef.tol = 1e-11, fixef.iter = 100000L, notes = FALSE)
        r <- dc(list(y = y, X = X[, 1:2]), ci[seq_len(k)], weights = ww, fixef = TRUE, tol = 1e-13)
        bb <- c(1, -coef(fit)[c("a", "b")])
        for (j in seq_len(k)) {
            ours <- drop(r$fixef[[j]] %*% bb)
            theirs <- fx[[names(f)[j]]][as.character(sort(unique(f[[j]])))]
            expect_true(max(abs((ours - ours[1]) - (theirs - theirs[1]))) < 1e-9, info = paste(k, j))
        }
        # the sums of the FE of each row
        expect_true(max(abs(back(r, ci[seq_len(k)]) %*% bb - (fitted(fit) - drop(X[, 1:2] %*% coef(fit))))) < 1e-8,
                    info = k)
    }
}

# No warm start: demeaning X less values in the span of the dummies (the FE
# of an earlier call, with other weights, as in the loop of feglm()) gives
# the same demeaned values
S0 <- X - demean_xtx(X, f, weights = w)
w2 <- w * exp(rnorm(n, 0, 0.1))
expect_true(close_to(demean_xtx(X - S0, f, weights = w2), demean_xtx(X, f, weights = w2)))

# Levels without weight: kept, their FE 0, both modes ---------------------------
# A level whose weights are all zero does not enter the normal equations: its
# FE is 0, its rows are their values less the FE of their other levels, and
# the other rows are those of the fit on the rows of positive weight. fixest
# sets such a level to 0 too; with two or more FE the other FE, hence the
# rows of the level, depend on the normalization, which differs: those rows
# differ from fixest's by a constant (the difference of the normalizations
# of the FE of the level, on a connected design), and the differences of the
# FE within a FE agree.
# (fixest's values of the FE: cpp_demean(), one column at a time, the FE in
# the order given)
fx_fe <- function(x, codes, w) {
    G <- vapply(codes, max, 1L)
    tab <- lapply(codes, tabulate)
    r <- fixest:::cpp_demean(list(x), 0, w, iterMax = 100000L, diffMax = 1e-14, r_nb_id_Q = G,
                             fe_id_list = codes, table_id_I = unlist(tab), slope_flag_Q = integer(length(G)),
                             slope_vars_list = list(0), r_init = 0, nthreads = 1L, algo_extraProj = 0L,
                             algo_iter_warmup = 15L, algo_iter_projAfterAcc = 40L, algo_iter_grandAcc = 4L,
                             save_fixef = TRUE)
    list(E = r$y_demean[[1L]], fe = split(r$fixef_coef, rep(seq_along(G), G)))
}
has_fx <- requireNamespace("fixest", quietly = TRUE) && exists("cpp_demean", asNamespace("fixest"))
# (FE sizes: id 60, g 15, yr 8; the largest is id)
zl <- list(id = 7L, yr = 2L, g = 4L)
for (solver in c("dense", "pcg")) for (k in 1:3) for (j in seq_len(k)) {
    op <- options(xtx.fe_solver = solver)
    lab <- paste(solver, k, j)
    fk <- f[seq_len(k)]
    ck <- ci[seq_len(k)]
    z <- f[[j]] == zl[[j]]
    wz <- replace(w, z, 0)
    cz <- ci[[j]][which(z)[1L]]
    r <- dc(X, ck, weights = wz, fixef = TRUE, tol = 1e-13)
    expect_true(isTRUE(r$converged), info = lab)
    # the FE of the level: 0 for every column; the rows: X less the FE
    expect_identical(unname(r$fixef[[j]][cz, ]), numeric(ncol(X)), info = lab)
    expect_true(fe_ok(r, X, ck), info = lab)
    if (k == 1L) expect_identical(r$x[z, ], X[z, ], info = lab)
    # the other rows: the fit on the rows of positive weight
    expect_true(close_to(r$x[!z, ], exact(X[!z, ], fk[!z, , drop = FALSE], w[!z])), info = lab)
    # without coding: the same, no row removed, the level named
    rn <- demean_xtx(X, fk, weights = wz, fixef = TRUE, details = TRUE, tol = 1e-13)
    expect_identical(rn$removed, integer(0), info = lab)
    expect_equal(rn$x, r$x, tolerance = 1e-12, info = lab)
    expect_identical(unname(rn$fixef[[j]][as.character(zl[[j]]), ]), numeric(ncol(X)), info = lab)
    expect_identical(demean_xtx(X, fk, weights = wz, na.rm = FALSE, tol = 1e-13), rn$x, info = lab)
    options(op)
    if (!has_fx) next
    # fixest::demean(): every row, the rows of the level up to a constant
    Fx <- unname(fixest::demean(X, fk, weights = wz, tol = 1e-13, iter = 100000L, nthreads = 1))
    expect_true(close_to(r$x[!z, ], Fx[!z, ], 1e-9), info = lab)
    dz <- r$x[z, , drop = FALSE] - Fx[z, , drop = FALSE]
    expect_true(max(abs(sweep(dz, 2L, dz[1L, ]))) < 1e-8, info = lab)
    if (k == 1L) expect_true(max(abs(dz)) < 1e-8, info = lab)
    # fixest's FE: the level at 0; the differences within each FE agree on
    # the levels of positive weight; the rows of the level are fixest's
    # plus the shift of the FE of the level
    for (p in seq_len(ncol(X))) {
        fx <- fx_fe(X[, p], ck, wz)
        expect_true(close_to(r$x[!z, p], fx$E[!z], 1e-9), info = lab)
        expect_identical(fx$fe[[j]][cz], 0, info = lab)
        for (l in seq_len(k)) {
            pos <- if (l == j) -cz else seq_along(fx$fe[[l]])
            dl <- r$fixef[[l]][pos, p] - fx$fe[[l]][pos]
            expect_true(max(abs(dl - dl[1L])) < 1e-8, info = paste(lab, p, l))
            if (l == j) expect_true(max(abs(r$x[z, p] - fx$E[z] - dl[1L])) < 1e-8, info = paste(lab, p))
        }
    }
}
# a level without weight that alone linked two sets of levels of another FE:
# the components are those of the rows of positive weight (b: two, levels 1
# and 4 its references), for both solvers
set.seed(7)
nz <- 200L
ga <- c(sample(3, 90, TRUE), 3L + sample(3, 90, TRUE), rep(7L, 20))
gb <- c(sample(3, 90, TRUE), 3L + sample(3, 90, TRUE), rep(c(3L, 4L), 10))
Xz <- cbind(u = rnorm(nz), v = rnorm(nz, 3))
wzz <- c(runif(180, 0.5, 2), numeric(20))
pz <- wzz > 0
for (solver in c("dense", "pcg")) {
    op <- options(xtx.fe_solver = solver)
    rz <- dc(Xz, list(a = ga, b = gb), weights = wzz, fixef = TRUE)
    options(op)
    expect_true(close_to(rz$x[pz, ], exact(Xz[pz, ], list(ga[pz], gb[pz]), wzz[pz])), info = solver)
    expect_identical(unname(rz$fixef$a[7, ]), c(0, 0), info = solver)
    expect_identical(unname(rz$fixef$b[c(1, 4), ]), matrix(0, 2, 2), info = solver)
    expect_true(fe_ok(rz, Xz, list(ga, gb)), info = solver)
}
# coded levels without a row (a code not used, or a count of zero): FE 0
gap <- ci
gap[[1]][gap[[1]] == 2L] <- 1L
rg <- dc(X, gap, fixef = TRUE)
expect_identical(unname(rg$fixef$id[2, ]), numeric(ncol(X)))
expect_true(close_to(rg$x, exact(X, gap)))
expect_true(fe_ok(rg, X, gap))
c9 <- cnt
c9$yr <- c(cnt$yr, 0L)
r9 <- dc(X, ci, counts = c9, fixef = TRUE)
expect_identical(dim(r9$fixef$yr), c(9L, ncol(X)))
expect_identical(unname(r9$fixef$yr[9, ]), numeric(ncol(X)))
expect_true(close_to(r9$x, exact(X, f)))
# every weight zero: X as it is, every FE 0, no error measured
ra0 <- demean_xtx(X, f, weights = 0 * w, fixef = TRUE, details = TRUE)
expect_identical(ra0$x, X)
expect_true(all(vapply(ra0$fixef, function(A) all(A == 0), NA)))
expect_identical(unname(ra0$error), numeric(ncol(X)))
