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

# xf_fe_apply() through each solver of the reduced system (conjugate
# gradients on the system applied without being formed, or formed; the
# dense factorization): the same solution
ns <- asNamespace("xtx")
nf <- asNamespace("xtx.fit")
## (the layers of the fits are internal to xtx.fit: reached through its namespace)
xf_fe_control <- nf$xf_fe_control
d <- dgp(30360, "simple")
codes <- lapply(d[c("indiv_id", "year", "firm_id")], function(v) match(v, sort(unique(v))))
G <- vapply(codes, max, 1L)
gsum <- function(v) lapply(codes, function(cd) matrix(rowsum(v, cd, reorder = TRUE)[, 1L], ncol = 1L))
## (the FE values are unique up to normalization: compare their sums)
fsum <- function(A) Reduce(`+`, lapply(seq_along(G), function(k) A[[k]][codes[[k]], 1L]))
for (w in list(rep(1, nrow(d)), runif(nrow(d), 0.5, 2))) {
    nk <- lapply(codes, function(cd) rowsum(w, cd, reorder = TRUE)[, 1L])
    crosstab <- function(a, b) Matrix::sparseMatrix(i = codes[[b]], j = codes[[a]], x = w,
                                                   dims = c(G[b], G[a]))
    v <- rnorm(nrow(d))
    opts <- xf_fe_control()
    opts$solver <- "dense"
    sys <- nf$xf_fe_system(G, nk, crosstab, opts)
    expect_identical(sys$method, "dense")
    ref <- nf$xf_fe_apply(sys, gsum(w * v))
    expect_identical(ref$info$solver, "dense")
    ## (the factor is computed once per system: a second solve gives the
    ## same values)
    expect_identical(nf$xf_fe_apply(sys, gsum(w * v))$A, ref$A)
    for (fm in c(0, Inf)) {
        opts$solver <- "pcg"
        opts$form_max <- fm
        sys <- nf$xf_fe_system(G, nk, crosstab, opts)
        expect_equal(sys$info$formed, is.infinite(fm))
        expect_identical(sys$method, if (is.infinite(fm)) "ichol" else "jacobi")
        s0 <- nf$xf_fe_apply(sys, gsum(w * v))
        expect_identical(s0$info$solver, "pcg")
        expect_true(s0$info$iter > 0L && s0$info$resid <= 1e-12, info = paste(fm))
        expect_equal(s0$Q, ref$Q, tolerance = 1e-10)
        expect_equal(fsum(s0$A), fsum(ref$A), tolerance = 1e-8)
    }
}


# The rule that decides how the reduced system is solved (xf_fe_reduced(),
# xf_fe_scan() and xf_fe_schur() in src/fe_solver.c), against the same
# rule computed from the system formed in full. With P the operations of
# Gustavson's product (sum_j c_j (c_j + 1) / 2, c_j the levels kept that
# level j of the largest FE meets), W the sum of the squared column counts
# of the lower triangle of R and B = form_max times nnz(N): conjugate
# gradients (solver "pcg") form R when its lower triangle has at most
# min(form_max, 1) nnz(N) nonzeros and P + W <= B; the default solver
# factors it densely when P + (m^3 / 3) / 10 <= B, else as "pcg".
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
    W <- sum(cnt^2)
    cj <- diff(methods::as(methods::as(Nt[full$keep, , drop = FALSE], "generalMatrix"), "CsparseMatrix")@p)
    P <- sum(cj * (cj + 1) / 2)
    ## (the scan of the crosstab: the diagonal of R and P)
    A0 <- methods::as(methods::as(Matrix::tril(Af)[full$keep, full$keep], "generalMatrix"), "CsparseMatrix")
    N0 <- methods::as(methods::as(Nt, "generalMatrix"), "CsparseMatrix")
    map <- rep(-1L, nrow(Nt))
    map[full$keep] <- seq_len(m) - 1L
    sc <- .Call(nf$C_xf_fe_scan, A0@p, A0@i, A0@x, N0@p, N0@i, N0@x, map, 1 / nk[[o[1L]]])
    expect_equal(sc[[1L]], Matrix::diag(Rref), tolerance = 1e-10, info = cs$type)
    expect_identical(sc[[2L]], P, info = cs$type)
    seen <- logical(0)
    for (fm in c(0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 1000, 1e5)) {
        opts$form_max <- fm
        sys <- nf$xf_fe_system(G, nk, crosstab, opts)
        want <- sum(cnt) <= min(fm, 1) * nnzN && P + W <= fm * nnzN
        expect_identical(sys$info$formed, want, info = paste(cs$type, cs$n, "form_max =", fm))
        expect_identical(sys$method, if (want) "ichol" else "jacobi", info = paste(cs$type, cs$n, "form_max =", fm))
        seen <- c(seen, sys$info$formed)
        if (sys$info$formed) {
            expect_identical(sys$R, Rf, info = paste(cs$type, "formed", fm))
        } else {
            A <- sys$R$A
            expect_true(isTRUE(methods::validObject(A)))
            expect_identical(A, A0, info = paste(cs$type, "A", fm))
        }
        ## the default solver: the dense factorization when it fits the bound
        oa <- opts
        oa$solver <- "auto"
        sa <- nf$xf_fe_system(G, nk, crosstab, oa)
        dense <- P + m^3 / 3 / 10 <= fm * nnzN
        expect_identical(sa$method, if (dense) "dense" else sys$method, info = paste(cs$type, cs$n, "auto, form_max =", fm))
        expect_identical(sa$info$formed, dense || want, info = paste(cs$type, cs$n, "auto, form_max =", fm))
        seen_dense <- c(if (fm == 0.25) logical(0) else seen_dense, dense)
    }
    ## (both outcomes are tested, of each rule)
    expect_true(any(seen) && !all(seen), info = paste(cs$type, cs$n))
    expect_true(any(seen_dense) && !all(seen_dense), info = paste(cs$type, cs$n))
    ## precond = "jacobi": the same system, Jacobi on it; "ichol": always formed
    opts$form_max <- 25
    opts$precond <- "jacobi"
    sj <- nf$xf_fe_system(G, nk, crosstab, opts)
    expect_identical(sj$method, "jacobi")
    expect_identical(sj$info$formed, sum(cnt) <= nnzN && P + W <= 25 * nnzN)
    opts$form_max <- 0
    opts$precond <- "ichol"
    si <- nf$xf_fe_system(G, nk, crosstab, opts)
    expect_identical(si$method, "ichol")
    expect_true(si$info$formed)
}
