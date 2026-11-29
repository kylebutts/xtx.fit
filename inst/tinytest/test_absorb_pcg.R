# The solver of the reduced system of fixed effects on several threads
# (xf_fe_pcg(), src/fe_solver.c).
source("helpers.R")
library(xtx)
library(xtx.fit)
ns <- asNamespace("xtx")
old_threads <- design_threads()
nf <- asNamespace("xtx.fit")

# ---- conjugate gradients on several threads (xf_fe_pcg(), src/fe_solver.c): the
# reduced system of a worker x firm x year panel (workers eliminated),
# applied matrix-free (Jacobi) or formed (IC(0)), the references dropped
# (rows of N mapped to -1). One thread: the single-threaded code, bit for
# bit (stored values, local runs only, when fe_pcg_ref.rds exists: generate
# it with this code on a build without threaded PCG, at 9beef75 or before,
# saveRDS(pcg_hex(), "inst/tinytest/fe_pcg_ref.rds")). T > 1 threads
# (forced: nthreads = -T, whatever the size): identical across runs, and
# the solution of one thread up to the tolerance of the solver.
set.seed(11)
pw <- local({
    nid <- 3000L; nfirm <- 400L; nt <- 10L
    id <- rep(seq_len(nid), each = nt)
    t <- rep(seq_len(nt), nid)
    firm <- sample.int(nfirm, length(id), TRUE)
    ct <- function(b, a, Gb, Ga) Matrix::sparseMatrix(i = b, j = a, x = 1, dims = c(Gb, Ga))
    Nt <- rbind(ct(firm, id, nfirm, nid), ct(t, id, nt, nid)) # m x G1
    N <- methods::as(methods::as(Nt, "generalMatrix"), "CsparseMatrix")
    m <- nfirm + nt
    Af <- Matrix::bdiag(Matrix::Diagonal(x = tabulate(firm, nfirm)), Matrix::Diagonal(x = tabulate(t, nt)))
    Af[nfirm + seq_len(nt), seq_len(nfirm)] <- ct(t, firm, nt, nfirm)
    keep <- setdiff(seq_len(m), c(1L, nfirm + 1L))
    A <- methods::as(methods::as(Matrix::tril(Af)[keep, keep], "generalMatrix"), "CsparseMatrix")
    map <- rep(-1L, m)
    map[keep] <- seq_along(keep) - 1L
    d <- 1 / tabulate(id, nid)
    op <- structure(list(A = A, N = N, map = map, d = d, m = length(keep)), class = "xtx_fe_op")
    Ak <- Matrix::forceSymmetric(Matrix::tril(Af), uplo = "L")[keep, keep]
    Rf <- Ak - Nt[keep, ] %*% Matrix::Diagonal(x = d) %*% Matrix::t(Nt[keep, ])
    Rf <- methods::as(Matrix::forceSymmetric(methods::as(Rf, "generalMatrix"), uplo = "L"), "CsparseMatrix")
    list(op = op, Rf = Rf, block = c(rep(1L, nfirm - 1L), rep(2L, nt - 1L)), mk = length(keep))
})
pcg_run <- function(R, B, precond, nthreads) {
    nf$xf_fe_pcg(R, B, 1e-12, 10000L, pw$block, precond, new.env(), nthreads = nthreads)
}
pcg_B <- lapply(c(1L, 2L, 5L), function(k) matrix(rnorm(pw$mk * k), pw$mk, k))
pcg_hex <- function(nthreads = 1L) {
    out <- list()
    for (path in c("matfree", "formed")) for (B in pcg_B) {
        R <- if (path == "matfree") pw$op else pw$Rf
        pc <- if (path == "matfree") "jacobi" else "ichol"
        s <- pcg_run(R, B, pc, nthreads)
        out[[paste(path, ncol(B))]] <- sprintf("%a", c(s$x, s$iter, s$resid))
    }
    out
}
h1 <- pcg_hex(1L)
expect_true(strict_identical(h1, pcg_hex(1L)))
# (small systems run on one thread: the automatic count gives the code of
# one thread here)
expect_true(strict_identical(h1, pcg_hex(4L)))
ref_file <- "fe_pcg_ref.rds"
if (at_home() && file.exists(ref_file)) {
    ref <- readRDS(ref_file)
    for (k in names(ref)) expect_identical(h1[[k]], ref[[k]], info = paste("pcg, 1 thread, stored:", k))
}
num <- function(h) suppressWarnings(as.numeric(h))
for (th in 2:4) {
    hT <- pcg_hex(-th)
    expect_true(strict_identical(hT, pcg_hex(-th)), info = paste("pcg repeat, threads:", th))
    for (k in names(h1)) {
        a <- num(hT[[k]]); b <- num(h1[[k]])
        nx <- length(a) - 2L
        expect_equal(a[seq_len(nx)], b[seq_len(nx)], tolerance = 1e-8, info = paste("pcg", k, th))
        expect_true(a[nx + 2L] <= 1e-12, info = paste("pcg converged", k, th))
    }
}
# the solutions solve the system
for (path in c("matfree", "formed")) {
    R <- if (path == "matfree") pw$op else pw$Rf
    s <- pcg_run(R, pcg_B[[2L]], if (path == "matfree") "jacobi" else "ichol", -3L)
    expect_equal(as.matrix(pw$Rf %*% s$x), pcg_B[[2L]], tolerance = 1e-8, info = path)
}

# ---- columns in blocks (option xtx.fe_pcg_block): each column has its own
# recursion, so blocks of one, two or four columns (the default) give the
# solution of all columns together, bit for bit on one thread
B5 <- pcg_B[[3]]
for (path in c("matfree", "formed")) {
    R <- if (path == "matfree") pw$op else pw$Rf
    pc <- if (path == "matfree") "jacobi" else "ichol"
    old <- options(xtx.fe_pcg_block = ncol(B5))
    all_cols <- pcg_run(R, B5, pc, 1L)
    options(old)
    for (nb in c(1L, 2L, 4L)) {
        old <- options(xtx.fe_pcg_block = nb)
        blk <- pcg_run(R, B5, pc, 1L)
        options(old)
        expect_identical(blk$x, all_cols$x, info = paste(path, nb))
        expect_identical(blk$iter, all_cols$iter, info = paste(path, nb))
        expect_identical(blk$resid, all_cols$resid, info = paste(path, nb))
        expect_true(blk$converged)
    }
}

# (on several threads too: the threads are chosen for all the columns, the
# operator built once for all the blocks)
for (path in c("matfree", "formed")) for (th in 2:3) {
    R <- if (path == "matfree") pw$op else pw$Rf
    pc <- if (path == "matfree") "jacobi" else "ichol"
    old <- options(xtx.fe_pcg_block = ncol(B5))
    all_cols <- pcg_run(R, B5, pc, -th)
    options(old)
    for (nb in c(1L, 2L, 4L)) {
        old <- options(xtx.fe_pcg_block = nb)
        blk <- pcg_run(R, B5, pc, -th)
        options(old)
        expect_identical(blk[c("x", "iter", "resid")], all_cols[c("x", "iter", "resid")], info = paste(path, th, nb))
    }
}

# ---- a singular system whose right-hand side is not in its range: the
# reduced system of workers, firms and industries, each firm in one
# industry (xf_fe_system(): the references of the graphs with the workers
# are removed, and the industries are still redundant given the firms: a
# null space of 19 dimensions), and right-hand sides R x0 plus noise, which
# no solution reaches. Conjugate gradients remove the part of the residual
# outside the range when the search direction turns to the null space, and
# solve a system whose right-hand side differs from R x0 by the order of
# the noise, without growing along the null space; on one thread and on
# several, by each preconditioner.
sing <- local({
    set.seed(12)
    n <- 30000L
    firm <- sample.int(400L, n, TRUE)
    codes <- lapply(list(sample.int(3000L, n, TRUE), firm, (firm %% 20L) + 1L), function(v) match(v, sort(unique(v))))
    G <- vapply(codes, max, 1L)
    nk <- lapply(codes, function(cd) as.double(tabulate(cd)))
    crosstab <- function(a, b) Matrix::sparseMatrix(i = codes[[b]], j = codes[[a]], x = 1, dims = c(G[b], G[a]))
    opts <- nf$xf_fe_control()
    opts$solver <- "pcg"
    opts$form_max <- Inf
    formed <- nf$xf_fe_system(G, nk, crosstab, opts)
    opts$form_max <- 0
    op <- nf$xf_fe_system(G, nk, crosstab, opts)
    list(Rf = formed$R, op = op$R, block = formed$block, m = formed$info$m)
})
expect_identical(sing$m, 399L + 19L)
ev <- eigen(as.matrix(sing$Rf), symmetric = TRUE, only.values = TRUE)$values
expect_identical(sum(ev < 1e-9 * max(ev)), 19L)
x0 <- matrix(rnorm(sing$m * 3L), sing$m, 3L)
Bc <- as.matrix(sing$Rf %*% x0)
bnorm <- sqrt(colSums(Bc^2))
eta <- c(0, 1e-8, 1e-4)
Bs <- Bc + sweep(matrix(rnorm(sing$m * 3L), sing$m, 3L), 2L, eta * bnorm / sqrt(sing$m), `*`)
for (path in c("matfree", "formed jacobi", "formed ichol")) {
    R <- if (path == "matfree") sing$op else sing$Rf
    pc <- if (path == "formed ichol") "ichol" else "jacobi"
    for (th in c(1L, -2L, -3L)) {
        s <- nf$xf_fe_pcg(R, Bs, 1e-12, 10000L, sing$block, pc, new.env(), nthreads = th)
        info <- paste(path, th)
        expect_true(s$converged, info = info)
        expect_identical(s$precond, pc, info = info)
        ## (a null direction removed for each column with noise, at least)
        expect_true(s$deflated >= 2L, info = info)
        err <- sqrt(colSums(as.matrix(sing$Rf %*% (s$x - x0))^2)) / bnorm
        expect_true(all(err <= 100 * eta + 1e-8), info = paste(info, paste(format(err, digits = 2), collapse = " ")))
        ## (no growth along the null space)
        expect_true(all(sqrt(colSums(s$x^2)) < 10 * sqrt(colSums(x0^2))), info = info)
        expect_identical(nf$xf_fe_pcg(R, Bs, 1e-12, 10000L, sing$block, pc, new.env(), nthreads = th)$x, s$x, info = info)
    }
}
## (a right-hand side in the range: nothing removed on the system with its
## references, above)
expect_identical(pcg_run(pw$op, pcg_B[[2L]], "jacobi", 1L)$deflated, 0L)
expect_identical(pcg_run(pw$Rf, pcg_B[[2L]], "ichol", 1L)$deflated, 0L)

design_threads(old_threads)
