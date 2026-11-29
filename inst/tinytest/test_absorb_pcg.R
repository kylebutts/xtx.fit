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
pcg_run <- function(R, B, precond, nthreads, Z0 = NULL) {
    args <- list(R, B, 1e-12, 10000L, pw$block, precond, new.env(), Z0 = Z0)
    if ("nthreads" %in% names(formals(nf$xf_fe_pcg))) args$nthreads <- nthreads
    do.call(nf$xf_fe_pcg, args)
}
pcg_B <- lapply(c(1L, 2L, 5L), function(k) matrix(rnorm(pw$mk * k), pw$mk, k))
pcg_hex <- function(nthreads = 1L) {
    out <- list()
    for (path in c("matfree", "formed")) for (B in pcg_B) {
        R <- if (path == "matfree") pw$op else pw$Rf
        pc <- if (path == "matfree") "jacobi" else "ichol"
        s <- pcg_run(R, B, pc, nthreads)
        w <- pcg_run(R, B, pc, nthreads, Z0 = s$x + 1e-3 * B)
        key <- paste(path, ncol(B))
        out[[key]] <- sprintf("%a", c(s$x, s$iter, s$resid))
        out[[paste(key, "warm")]] <- sprintf("%a", c(w$x, w$iter, w$resid))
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
# solution of all columns together, bit for bit on one thread, with and
# without a warm start
B5 <- pcg_B[[3]]
for (path in c("matfree", "formed")) {
    R <- if (path == "matfree") pw$op else pw$Rf
    pc <- if (path == "matfree") "jacobi" else "ichol"
    old <- options(xtx.fe_pcg_block = ncol(B5))
    all_cols <- pcg_run(R, B5, pc, 1L)
    warm_all <- pcg_run(R, B5, pc, 1L, Z0 = all_cols$x + 1e-3 * B5)
    options(old)
    for (nb in c(1L, 2L, 4L)) {
        old <- options(xtx.fe_pcg_block = nb)
        blk <- pcg_run(R, B5, pc, 1L)
        warm_blk <- pcg_run(R, B5, pc, 1L, Z0 = all_cols$x + 1e-3 * B5)
        options(old)
        expect_identical(blk$x, all_cols$x, info = paste(path, nb))
        expect_identical(blk$iter, all_cols$iter, info = paste(path, nb))
        expect_identical(blk$resid, all_cols$resid, info = paste(path, nb))
        expect_identical(warm_blk$x, warm_all$x, info = paste(path, nb, "warm"))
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

design_threads(old_threads)
