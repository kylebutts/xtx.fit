# The solver of the reduced FE system (R/absorb.R: xf_fe_system(),
# xf_fe_apply()) on a small replica of the worker x firm panels of the
# fixest benchmarks ("simple": a random firm per row, high mobility). The
# fits through each path of the solver, compared with feols(), are tests
# of xtx.fit.
source("helpers.R")
library(xtx)
library(xtx.fit)

dgp <- function(n, type, seed = 42) {
    set.seed(seed)
    nb_year <- 10; nb_indiv <- round(n / nb_year); nb_firm <- round(nb_indiv / 23)
    n <- nb_indiv * nb_year
    indiv_id <- rep(seq_len(nb_indiv), each = nb_year)
    year <- rep(seq_len(nb_year), nb_indiv)
    firm_id <- if (type == "simple") sample.int(nb_firm, n, TRUE) else rep_len(seq_len(nb_firm), n)
    x1 <- rnorm(n)
    x2 <- rnorm(n)
    y <- x1 - 0.5 * x2 + rnorm(nb_firm)[firm_id] + rnorm(nb_indiv)[indiv_id] + rnorm(nb_year)[year] + rnorm(n)
    data.frame(y, x1, x2, indiv_id, year, firm_id)
}

# Warm start: xf_fe_apply() from the solution of a nearby system gives the
# same solution in fewer iterations, on both paths
ns <- asNamespace("xtx")
nf <- asNamespace("xtx.fit")
## (the layers of the fits are internal to xtx.fit: reached through its namespace)
xf_fe_control <- nf$xf_fe_control
d <- dgp(30360, "simple")
codes <- lapply(d[c("indiv_id", "year", "firm_id")], function(v) match(v, sort(unique(v))))
G <- vapply(codes, max, 1L)
gsum <- function(v) lapply(codes, function(cd) matrix(rowsum(v, cd, reorder = TRUE)[, 1L], ncol = 1L))
for (fm in c(0, Inf)) {
    opts <- xf_fe_control()
    opts$solver <- "pcg"
    opts$form_max <- fm
    for (w in list(rep(1, nrow(d)), runif(nrow(d), 0.5, 2))) {
        nk <- lapply(codes, function(cd) rowsum(w, cd, reorder = TRUE)[, 1L])
        crosstab <- function(a, b) Matrix::sparseMatrix(i = codes[[b]], j = codes[[a]], x = w,
                                                       dims = c(G[b], G[a]))
        sys <- nf$xf_fe_system(G, nk, crosstab, opts)
        expect_equal(sys$info$formed, is.infinite(fm))
        v <- rnorm(nrow(d))
        s0 <- nf$xf_fe_apply(sys, gsum(w * v))
        v2 <- v + 1e-3 * rnorm(nrow(d))
        cold <- nf$xf_fe_apply(sys, gsum(w * v2))
        warm <- nf$xf_fe_apply(sys, gsum(w * v2), Z0 = s0$Z)
        expect_true(warm$info$iter < cold$info$iter, info = paste(fm, warm$info$iter, cold$info$iter))
        expect_equal(warm$Q, cold$Q, tolerance = 1e-10)
        ## (the FE values are unique up to normalization: compare their sums)
        fsum <- function(A) Reduce(`+`, lapply(seq_along(G), function(k) A[[k]][codes[[k]], 1L]))
        expect_equal(fsum(warm$A), fsum(cold$A), tolerance = 1e-8)
        ## a starting value worse than zero is dropped
        bad <- nf$xf_fe_apply(sys, gsum(w * v2), Z0 = 1e6 * s0$Z + 1)
        expect_equal(bad$info$iter, cold$info$iter)
        expect_equal(fsum(bad$A), fsum(cold$A), tolerance = 1e-8)
    }
}


# The rule that forms the reduced system or not (xf_fe_reduced(),
# xf_fe_schur() in src/fe_solver.c), against the same rule computed from
# the system formed in full: the probe of 64 evenly spaced columns (their
# counts scaled to all columns: more than four times a cap gives up), then
# the exact caps (the nonzeros of the lower triangle at most min(form_max,
# 1) times those of N, the sum of its squared column counts at most
# form_max times). The probe reads the entries of N in its rows only.
# Also: the matrices of the system are valid matrices of Matrix (their
# slots are set without the checks of new()), those Matrix builds.
set.seed(3)
for (cs in list(list(n = 30360, type = "simple"), list(n = 30360, type = "round"), list(n = 4000, type = "simple"))) {
    d <- dgp(cs$n, cs$type)
    ## (some stayers: individuals with one firm, and a few empty links)
    if (cs$type == "simple") d$firm_id[d$indiv_id %% 3L == 0L] <- (d$indiv_id[d$indiv_id %% 3L == 0L] %% 40L) + 1L
    codes <- lapply(d[c("indiv_id", "year", "firm_id")], function(v) match(v, sort(unique(v))))
    G <- vapply(codes, max, 1L)
    w <- runif(nrow(d), 0.5, 2)
    nk <- lapply(codes, function(cd) rowsum(w, cd, reorder = TRUE)[, 1L])
    crosstab <- function(a, b) Matrix::sparseMatrix(i = codes[[b]], j = codes[[a]], x = w, dims = c(G[b], G[a]))
    opts <- xf_fe_control()
    opts$solver <- "pcg"
    opts$form_max <- Inf
    full <- nf$xf_fe_system(G, nk, crosstab, opts)
    Rf <- full$R
    expect_true(inherits(Rf, "dsCMatrix"))
    expect_true(isTRUE(methods::validObject(Rf)))
    ## R = A - N D^-1 N' on the levels kept, from Matrix
    o <- order(G, decreasing = TRUE)
    Nt <- rbind(crosstab(o[1L], o[2L]), crosstab(o[1L], o[3L]))
    Af <- Matrix::bdiag(Matrix::Diagonal(x = nk[[o[2L]]]), Matrix::Diagonal(x = nk[[o[3L]]]))
    Af[G[o[2L]] + seq_len(G[o[3L]]), seq_len(G[o[2L]])] <- crosstab(o[2L], o[3L])
    Af <- Matrix::forceSymmetric(Af, uplo = "L")
    Rref <- (Af - Nt %*% Matrix::Diagonal(x = 1 / nk[[o[1L]]]) %*% Matrix::t(Nt))[full$keep, full$keep]
    expect_equal(as.matrix(Rf), as.matrix(Rref), tolerance = 1e-10, info = cs$type)
    m <- full$info$m
    nnzN <- max(full$info$nnz_N, m)
    cnt <- diff(Rf@p)
    ns <- min(m, 64L)
    probed <- floor((seq_len(ns) - 0.5) * m / ns) + 1L
    ew <- sum(cnt[probed]^2) * m / ns
    en <- sum(cnt[probed]) * m / ns
    seen <- logical(0)
    for (fm in c(0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 1000, 1e5)) {
        opts$form_max <- fm
        sys <- nf$xf_fe_system(G, nk, crosstab, opts)
        want <- !(ew > 4 * fm * nnzN || en > 4 * min(fm, 1) * nnzN) && sum(cnt) <= min(fm, 1) * nnzN &&
            sum(cnt^2) <= fm * nnzN
        expect_identical(sys$info$formed, want, info = paste(cs$type, cs$n, "form_max =", fm))
        seen <- c(seen, sys$info$formed)
        if (sys$info$formed) {
            expect_identical(sys$R, Rf, info = paste(cs$type, "formed", fm))
        } else {
            A <- sys$R$A
            expect_true(isTRUE(methods::validObject(A)))
            expect_identical(A, methods::as(methods::as(Matrix::tril(Af)[full$keep, full$keep], "generalMatrix"), "CsparseMatrix"),
                             info = paste(cs$type, "A", fm))
        }
    }
    ## (both outcomes are tested)
    expect_true(any(seen) && !all(seen), info = paste(cs$type, cs$n))
}
