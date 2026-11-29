# The paths of the fits with fixed effects that few inputs take, each
# reached here by a valid input with default options: the solver of the
# reduced system chosen by its cost; levels at rounding level (weights
# many orders of magnitude apart); sums that are not finite; a singular
# reduced system solved by conjugate gradients; a reduced system without
# a level; the fit on the design itself when the centered one cannot be
# mapped back; step halving in a GLM; the kernels of the grouped sums of
# 'xtx' other than the structured one; and FE keys coded without counts.
source("helpers.R")
library(xtx)
library(xtx.fit)
nf <- asNamespace("xtx.fit")
remote <- requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)
has_fixest <- requireNamespace("fixest", quietly = TRUE)

# The value of an expression and its warnings.
warns <- function(expr) {
    ws <- character(0)
    val <- withCallingHandlers(expr, warning = function(w) {
        ws <<- c(ws, conditionMessage(w))
        invokeRestart("muffleWarning")
    })
    list(value = val, warnings = ws)
}
# A fit with other options.
with_options <- function(opts, expr) {
    op <- options(opts)
    on.exit(options(op))
    expr
}
# The number of calls of an internal function of xtx.fit while an
# expression runs.
calls_of <- function(what, expr) {
    n <- 0L
    suppressMessages(trace(what, where = nf, print = FALSE, tracer = function() n <<- n + 1L))
    on.exit(suppressMessages(untrace(what, where = nf)))
    force(expr)
    n
}
feols_ref <- function(f, d, ...) fixest::feols(f, d, fixef.tol = 1e-11, fixef.iter = 1e5, notes = FALSE, warn = FALSE, ...)

# ---- 1. The solver of the reduced system, by its cost (xf_fe_reduced()) ----
# Worker x firm panels: a main firm for four rows of a worker and a second
# one, within `window` firms of it, for two.
panel <- function(nw, nfirm, window, seed = 1) {
    set.seed(seed)
    main <- sample.int(nfirm, nw, TRUE)
    other <- ((main + sample.int(window, nw, TRUE) - 1L) %% nfirm) + 1L
    d <- data.frame(id = rep(seq_len(nw), each = 6), firm = as.vector(rbind(main, main, main, main, other, other)),
                    x = rnorm(6 * nw))
    d$y <- d$x + rnorm(nfirm)[d$firm] + rnorm(nw)[d$id] + rnorm(6 * nw)
    d
}
set.seed(1)
long <- data.frame(id = rep(1:400, each = 150), t = rep(1:150, 400), x = rnorm(6e4))
long$y <- long$x + rnorm(400)[long$id] + rnorm(150)[long$t] + rnorm(6e4)
cases <- list(
    ## a long balanced panel: forming the system would cost 150 * 151 / 2
    ## operations per individual, for 2 * 150 per product without it
    long = list(d = long, f = y ~ x | id + t, solver = "pcg", formed = FALSE, precond = "jacobi", m = 149L),
    ## few levels: the dense factorization
    small = list(d = panel(3000, 60, 20), f = y ~ x | id + firm, solver = "dense", formed = TRUE, m = 59L),
    ## low mobility and many levels for the rows: formed, IC(0)
    sparse = list(d = panel(2000, 900, 3), f = y ~ x | id + firm, solver = "pcg", formed = TRUE, precond = "ichol"),
    ## high mobility (a random firm per row) and many levels: the system
    ## is near dense, not formed
    random = list(d = local({
        set.seed(9)
        d <- data.frame(id = rep(1:3000, each = 10), firm = sample.int(1500, 3e4, TRUE), x = rnorm(3e4))
        d$y <- d$x + rnorm(1500)[d$firm] + rnorm(3000)[d$id] + rnorm(3e4)
        d
    }), f = y ~ x | id + firm, solver = "pcg", formed = FALSE, precond = "jacobi"))
for (nm in names(cases)) {
    cs <- cases[[nm]]
    r <- warns(lm_xtx(cs$f, cs$d))
    a <- r$value
    expect_identical(r$warnings, character(0), info = nm)
    expect_identical(a$fe_info$solver, cs$solver, info = nm)
    expect_identical(a$fe_info$formed, cs$formed, info = nm)
    if (!is.null(cs$precond)) expect_identical(a$fe_info$precond, cs$precond, info = nm)
    if (!is.null(cs$m)) expect_identical(a$fe_info$m, cs$m, info = nm)
    ## the other solvers give the same fit; two FE: the exact rank from
    ## the components, whatever the solver
    for (s in c("dense", "pcg")) {
        b <- with_options(list(xtx.fe_solver = s), lm_xtx(cs$f, cs$d))
        expect_identical(b$fe_info$solver, s, info = paste(nm, s))
        expect_equal(coef(b), coef(a), tolerance = 1e-9, info = paste(nm, s))
        expect_equal(vcov(b), vcov(a), tolerance = 1e-8, info = paste(nm, s))
        expect_identical(b$fe_dof_exact, a$fe_dof_exact, info = paste(nm, s))
    }
}
# Three FE: the exact rank of the FE comes with the dense factorization
# (chosen when it is cheap), NA when conjugate gradients solve the system
set.seed(2)
d3 <- panel(3000, 60, 20)
d3$t <- rep(1:6, 3000)
a <- lm_xtx(y ~ x | id + firm + t, d3)
expect_identical(a$fe_info$solver, "dense")
expect_identical(a$fe_dof_exact, as.integer(3000 + a$fe_info$m))
b <- with_options(list(xtx.fe_solver = "pcg"), lm_xtx(y ~ x | id + firm + t, d3))
expect_true(is.na(b$fe_dof_exact))
expect_equal(coef(b), coef(a), tolerance = 1e-9)

# ---- 2. Levels at rounding level: weights many orders of magnitude apart ----
# Each worker has two rows at a main firm and two at a second firm; for a
# share of the workers the rows at the second firm have a tiny weight.
lopsided <- function(nw, nfirm, small, share, seed = 1) {
    set.seed(seed)
    main <- sample.int(nfirm, nw, TRUE)
    other <- ((main + sample.int(3, nw, TRUE) - 1L) %% nfirm) + 1L
    d <- data.frame(id = rep(seq_len(nw), each = 4), firm = as.vector(rbind(main, main, other, other)), x = rnorm(4 * nw))
    lop <- rep(runif(nw) < share, each = 4)
    d$w <- ifelse(rep(c(FALSE, FALSE, TRUE, TRUE), nw) & lop, small, 1)
    d$y <- d$x + rnorm(nfirm)[d$firm] + rnorm(nw)[d$id] + rnorm(4 * nw)
    d
}
# For every worker: no firm is linked to another at working precision, the
# reduced system is zero at rounding level and every level of it is set to
# zero (before: "invalid 'k' argument" from the dense factorization of
# rank 0, and conjugate gradients that did not converge). The fit is that
# of the rows of the main firms, where the firms are nested in the workers.
d <- lopsided(6000, 300, 1e-17, 1)
ref <- lm_xtx(y ~ x | id, d[d$w == 1, ])
for (s in c("auto", "dense", "pcg")) {
    r <- warns(with_options(list(xtx.fe_solver = s), lm_xtx(y ~ x | id + firm, d, weights = w)))
    a <- r$value
    expect_identical(r$warnings, character(0), info = s)
    expect_identical(a$fe_info$solver, "none", info = s)
    expect_identical(a$fe_info$m, 0L, info = s)
    expect_identical(a$fe_dof_exact, 6000L, info = s)
    expect_equal(coef(a), coef(ref), tolerance = 1e-10, info = s)
    expect_equal(sigma(a) * sqrt(a$df.residual), sigma(ref) * sqrt(ref$df.residual), tolerance = 1e-10, info = s)
}
# (remote data: the same system, from the crosstab read)
if (remote) {
    con <- test_con()
    DBI::dbWriteTable(con, "dl", d)
    r <- warns(suppressMessages(lm_xtx(y ~ x | id + firm, con, table = "dl", weights = w)))
    expect_identical(r$warnings, character(0))
    expect_identical(r$value$fe_info$solver, "none")
    expect_identical(r$value$fe_info$m, 0L)
    expect_equal(coef(r$value), coef(ref), tolerance = 1e-10)
    test_con_done(con)
}
# For 90% of the workers: the firms without a link at working precision are
# set to zero, and among the others groups of firms are linked to each
# other only: IC(0) meets a pivot that is not positive, and conjugate
# gradients take the Jacobi preconditioner
d <- lopsided(30000, 1500, 1e-17, 0.9)
r <- warns(lm_xtx(y ~ x | id + firm, d, weights = w))
a <- r$value
expect_identical(r$warnings, character(0))
expect_identical(a$fe_info$solver, "pcg")
expect_true(a$fe_info$formed)
expect_identical(a$fe_info$precond, "jacobi")
expect_true(a$fe_info$m < 1499L)
b <- with_options(list(xtx.fe_solver = "dense"), lm_xtx(y ~ x | id + firm, d, weights = w))
expect_equal(coef(a), coef(b), tolerance = 1e-9)
expect_equal(sigma(a), sigma(b), tolerance = 1e-9)
# (weights eight orders of magnitude apart are resolved: IC(0), every level)
d <- lopsided(30000, 1500, 1e-8, 0.9)
a <- lm_xtx(y ~ x | id + firm, d, weights = w)
expect_identical(a$fe_info$precond, "ichol")
expect_identical(a$fe_info$m, 1499L)

# ---- 3. Sums that are not finite: an error, whatever the solver ----
# (weights whose sums overflow while the products of the design do not)
set.seed(1)
n <- 400
d <- data.frame(a = sample.int(20, n, TRUE), b = sample.int(8, n, TRUE), x = rnorm(n) * 1e-160)
d$y <- (1e160 * d$x + rnorm(n)) * 1e-160
d$w <- 1e308
for (s in c("auto", "dense", "pcg"))
    expect_error(with_options(list(xtx.fe_solver = s), lm_xtx(y ~ 0 + x | a + b, d, weights = w)), "NA/NaN/Inf", info = s)
expect_error(lm_xtx(y ~ 0 + x | a, d, weights = w), "NA/NaN/Inf")
if (remote) {
    con <- test_con()
    DBI::dbWriteTable(con, "dw", d)
    expect_error(suppressMessages(lm_xtx(y ~ 0 + x | a + b, con, table = "dw", weights = w)), "NA/NaN/Inf|not finite|out of range")
    test_con_done(con)
}
# the solver itself: a right-hand side that is not finite is an error for
# every method; conjugate gradients never report it as converged; a
# factorization of rank zero sets every level to zero
sym <- function(M) methods::as(methods::as(Matrix::Matrix(M, sparse = TRUE), "symmetricMatrix"), "CsparseMatrix")
L3 <- matrix(c(2, -1, 0, -1, 2, -1, 0, -1, 2), 3)
B3 <- matrix(c(1, 0, -1), 3, 1)
opts <- nf$xf_fe_control()
for (method in c("dense", "ichol", "jacobi")) {
    s <- nf$xf_fe_solve(sym(L3), B3, method, opts, rep(1L, 3))
    expect_equal(s$z, solve(L3, B3), tolerance = 1e-10, info = method)
    for (bad in c(NaN, Inf, NA))
        expect_error(nf$xf_fe_solve(sym(L3), replace(B3, 2, bad), method, opts, rep(1L, 3)), "NA/NaN/Inf", info = method)
    p <- nf$xf_fe_pcg(sym(L3), replace(B3, 2, NaN), 1e-12, 100L, rep(1L, 3), if (method == "ichol") "ichol" else "jacobi")
    expect_false(p$converged, info = method)
}
z0 <- nf$xf_fe_solve(sym(matrix(0, 3, 3)), B3, "dense", opts, rep(1L, 3))
expect_identical(z0$z, matrix(0, 3, 1))
expect_identical(z0$rank, 0L)
expect_error(nf$xf_fe_solve(sym(L3 * 1e-300), B3 * 1e300, "dense", opts, rep(1L, 3)), "not finite")

# ---- 4. A singular reduced system solved by conjugate gradients ----
# Three FE, the industry a function of the firm: the reduced system has a
# null space of 99 dimensions that the references of the pairwise graphs
# with the largest FE do not remove. xb is far from zero and not centered
# (no intercept): the sums lose digits, and the right-hand side is in the
# range of the system only up to that rounding. Conjugate gradients remove
# the part outside the range when a search direction turns to the null
# space (before: the solution grew along it until the backward error
# passed; with xb near 1e9 on 2e5 rows its coefficient was off by 7%,
# without a warning). The centered fit (with an intercept) is the
# reference.
set.seed(3)
n <- 5e4
d <- data.frame(id = sample.int(5000, n, TRUE), firm = sample.int(1000, n, TRUE), x1 = rnorm(n), x2 = rnorm(n))
d$y <- d$x1 - d$x2 + rnorm(5000)[d$id] + rnorm(1000)[d$firm] + rnorm(n)
d$industry <- (d$firm %% 100L) + 1L
for (big in c(1e3, 1e7)) {
    d$xb <- big + d$x2
    ref <- lm_xtx(y ~ x1 + xb | id + firm + industry, d)
    r <- warns(lm_xtx(y ~ 0 + x1 + xb | id + firm + industry, d))
    a <- r$value
    info <- paste("xb =", big)
    expect_identical(r$warnings, character(0), info = info)
    expect_identical(a$fe_info$solver, "pcg", info = info)
    if (big >= 1e7) expect_true(a$fe_info$deflated >= 1L, info = info)
    expect_true(max(abs(coef(a) / coef(ref) - 1)) < 2e-10, info = info)
    expect_equal(sigma(a), sigma(ref), tolerance = 1e-9, info = info)
    ## (the system formed, IC(0) of its block diagonal: the same)
    f <- with_options(list(xtx.fe_solver = "pcg", xtx.fe_form_max = Inf), warns(lm_xtx(y ~ 0 + x1 + xb | id + firm + industry, d)))
    expect_identical(f$warnings, character(0), info = info)
    expect_identical(f$value$fe_info$precond, "ichol", info = info)
    if (big >= 1e7) expect_true(f$value$fe_info$deflated >= 1L, info = info)
    expect_true(max(abs(coef(f$value) / coef(ref) - 1)) < 2e-10, info = info)
    ## (the dense factorization: its pivots at rounding level set to zero,
    ## the industries; the rank of the FE is that of the workers and firms)
    b <- with_options(list(xtx.fe_solver = "dense"), lm_xtx(y ~ 0 + x1 + xb | id + firm + industry, d))
    expect_identical(b$fe_dof_exact, as.integer(b$fe_sizes[["id"]] + b$fe_sizes[["firm"]] - 1L), info = info)
    expect_true(max(abs(coef(b) / coef(ref) - 1)) < 2e-10, info = info)
}

# ---- 5. A reduced system without a level ----
# The second FE is a function of the first: every level of it is a
# reference (one per connected set), and nothing is left to solve for
set.seed(4)
n <- 4000
d <- data.frame(id = sample.int(400, n, TRUE), x1 = rnorm(n), w = runif(n, 0.5, 2))
d$grp <- d$id %% 50L
d$y <- d$x1 + rnorm(400)[d$id] + rnorm(n)
ref <- lm_xtx(y ~ x1 | id, d, weights = w)
r <- warns(lm_xtx(y ~ x1 | id + grp, d, weights = w))
a <- r$value
expect_identical(r$warnings, character(0))
expect_identical(a$fe_info$solver, "none")
expect_identical(a$fe_info$m, 0L)
expect_identical(a$fe_dof_exact, unname(a$fe_sizes[["id"]]))
expect_equal(coef(a), coef(ref), tolerance = 1e-12)
expect_equal(sigma(a) * sqrt(a$df.residual), sigma(ref) * sqrt(ref$df.residual), tolerance = 1e-12)
expect_true(all(a$fixef$grp == 0))
# (three FE, two of them functions of the first: the rank is exact)
d$half <- d$id %% 2L
a <- lm_xtx(y ~ x1 | id + grp + half, d, weights = w)
expect_identical(a$fe_info$solver, "none")
expect_identical(a$fe_dof_exact, unname(a$fe_sizes[["id"]]))
expect_equal(coef(a), coef(ref), tolerance = 1e-12)

# ---- 6. The fit on the design itself when the centered one cannot be mapped back ----
# age is far from zero: the design is fitted with age centered, an exact
# transform (age:f less the mean of age times f). The FE f aliases the
# columns of f, which the centered columns of age:f use: the fit cannot
# be mapped back and the design itself is fitted (xf_fe_centered()).
set.seed(5)
n <- 8000
d <- data.frame(id = sample.int(400, n, TRUE), f = factor(sample(letters[1:4], n, TRUE)), age = 40 + 12 * rnorm(n))
d$y <- 0.1 * d$age * (1 + 0.2 * (d$f == "b")) + rnorm(400)[d$id] + rnorm(n)
d$k <- rpois(n, exp(0.02 * d$age + 0.1 * (d$f == "b")))
expect_identical(calls_of("xf_fe_core", a <- lm_xtx(y ~ age * f | id + f, d)), 2L)
expect_identical(calls_of("xf_fe_core", b <- with_options(list(xtx.fe_center = FALSE), lm_xtx(y ~ age * f | id + f, d))), 1L)
expect_true(strict_identical(coef(a), coef(b)))
expect_true(strict_identical(vcov(a), vcov(b)))
expect_identical(names(coef(a))[is.na(coef(a))], c("fb", "fc", "fd"))
lmref <- lm(y ~ age * f + factor(id), d)
expect_equal(coef(a)[!is.na(coef(a))], coef(lmref)[names(coef(a))[!is.na(coef(a))]], tolerance = 1e-9)
# (nothing aliased: the centered fit, mapped back)
expect_identical(calls_of("xf_fe_core", lm_xtx(y ~ age * f | id, d)), 1L)
# a GLM: the loop runs on the centered design, then on the design itself
expect_identical(calls_of("xf_irls", a <- glm_xtx(k ~ age * f | id + f, poisson, d)), 2L)
expect_identical(calls_of("xf_irls", b <- with_options(list(xtx.fe_center = FALSE), glm_xtx(k ~ age * f | id + f, poisson, d))), 1L)
expect_true(strict_identical(coef(a), coef(b)))
expect_identical(a$iter, b$iter)
glmref <- glm(k ~ age * f + factor(id), poisson, d)
expect_equal(coef(a)[!is.na(coef(a))], coef(glmref)[names(coef(a))[!is.na(coef(a))]], tolerance = 1e-6)
expect_identical(calls_of("xf_irls", glm_xtx(k ~ age * f | id, poisson, d)), 1L)

# ---- 7. Step halving in a GLM: the steps and warnings of glm() ----
# without FE, from starting values (binomial with a log link: the fitted
# probabilities leave (0, 1))
set.seed(3)
n <- 300
d <- data.frame(x = runif(n, 0, 4), g = sample.int(6, n, TRUE))
d$b <- rbinom(n, 1, pmin(0.97, exp(-3 + 0.75 * d$x)))
g <- warns(glm(b ~ x, binomial("log"), d, start = c(-3, 0.7)))
r <- warns(glm_xtx(b ~ x, binomial("log"), d, start = c(-3, 0.7), compress = FALSE))
expect_true(any(grepl("step size truncated", g$warnings)))
expect_identical(unique(r$warnings), unique(g$warnings))
expect_identical(r$value$iter, g$value$iter)
expect_equal(coef(r$value), coef(g$value), tolerance = 1e-8)
# with FE (Gamma with an identity link: the deviance diverges at the first
# steps), in memory and on DuckDB, where the tables of the FE values are
# averaged (xf_fe_table_mix())
set.seed(42)
n <- 400
d <- data.frame(x = runif(n, 0, 4), g = sample.int(5, n, TRUE))
d$y <- rgamma(n, shape = 2, rate = 2 / (0.2 + 0.1 * d$g + 1.5 * d$x))
g <- warns(glm(y ~ x + factor(g), Gamma("identity"), d))
r <- warns(glm_xtx(y ~ x | g, Gamma("identity"), d))
expect_true(any(grepl("step size truncated", g$warnings)))
expect_true(any(grepl("step size truncated", r$warnings)))
expect_identical(r$value$iter, g$value$iter)
expect_equal(coef(r$value)[["x"]], coef(g$value)[["x"]], tolerance = 1e-8)
expect_equal(deviance(r$value), deviance(g$value), tolerance = 1e-8)
if (remote) {
    con <- test_con()
    DBI::dbWriteTable(con, "dh", d)
    mixes <- calls_of("xf_fe_table_mix", rr <- warns(suppressMessages(glm_xtx(y ~ x | g, Gamma("identity"), con, table = "dh"))))
    expect_true(mixes > 0L)
    expect_true(any(grepl("step size truncated", rr$warnings)))
    expect_identical(rr$value$iter, g$value$iter)
    expect_equal(coef(rr$value)[["x"]], coef(g$value)[["x"]], tolerance = 1e-8)
    test_con_done(con)
}

# ---- 8. The grouped sums of 'xtx' by its other kernels ----
# The sums within FE levels come from the structured kernel of 'xtx' when
# the design is within its bounds; otherwise from its row kernel, or from
# the dense matrix for a term of more than 32 variables. Each is reached
# here through lm_xtx(), and compared with a fit that takes the structured
# kernel or with lm().
struct_ok <- function(f, d, G, ...) xtx:::xtx_colsums_struct_ok(design_matrix(f, d, ...), G)
row_ok <- function(f, d, ...) xtx:::jac_kernel_ok(xtx:::as_jac(design_matrix(f, d, ...)))
set.seed(6)
n <- 20000
d <- data.frame(id = sample(2000, n, TRUE), t = sample(10, n, TRUE), x = rnorm(n), z = rnorm(n))
d$y <- d$x + d$id / 1000 + rnorm(n)
ref <- lm_xtx(y ~ x + z | id + t, d)
expect_true(struct_ok(~ x + z, d, 2000L))
# a variable beyond the magnitudes of the structured kernel (1e50): row kernel
d$xl <- d$x * 1e60
expect_false(struct_ok(~ xl + z, d, 2000L))
expect_true(row_ok(~ xl + z, d))
a <- lm_xtx(y ~ xl + z | id + t, d)
expect_equal(unname(coef(a)) * c(1e60, 1), unname(coef(ref)), tolerance = 1e-9)
expect_equal(sigma(a), sigma(ref), tolerance = 1e-9)
# two factors of 3,000 levels (one column each, by their contrasts): the
# moments of the pair exceed the size the structured kernel takes: row kernel
lv <- as.character(1:3000)
## (every level occurs)
d$f1 <- factor(sample(c(lv, sample(lv, n - 3000, TRUE))), levels = lv)
d$f2 <- factor(sample(c(lv, sample(lv, n - 3000, TRUE))), levels = lv)
cm <- matrix(seq_len(3000) / 3000, ncol = 1)
ctr <- list(f1 = cm, f2 = cm)
expect_false(struct_ok(~ f1 + f2, d, 2000L, contrasts.arg = ctr))
expect_true(row_ok(~ f1 + f2, d, contrasts.arg = ctr))
a <- lm_xtx(y ~ f1 + f2 | id + t, d, contrasts = ctr)
d$v1 <- as.integer(d$f1) / 3000
d$v2 <- as.integer(d$f2) / 3000
b <- lm_xtx(y ~ v1 + v2 | id + t, d)
expect_equal(unname(coef(a)), unname(coef(b)), tolerance = 1e-9)
expect_equal(sigma(a), sigma(b), tolerance = 1e-9)
# a term of 33 variables: no kernel, the sums of the dense matrix
for (j in 1:33) d[[paste0("b", j)]] <- 1 + rbinom(n, 1, 0.9) * 0.01
f33 <- as.formula(paste("y ~ x +", paste(paste0("b", 1:33), collapse = ":"), "| id + t"))
expect_false(row_ok(as.formula(paste("~ x +", paste(paste0("b", 1:33), collapse = ":"))), d))
a <- lm_xtx(f33, d)
d$prod33 <- Reduce(`*`, d[paste0("b", 1:33)])
b <- lm_xtx(y ~ x + prod33 | id + t, d)
expect_equal(unname(coef(a)), unname(coef(b)), tolerance = 1e-8)
expect_equal(sigma(a), sigma(b), tolerance = 1e-9)
# the sums of a design of many cells within the levels of a large FE: the
# accumulator of the structured kernel (cells x levels) would exceed its
# bound relative to the sums: row kernel
if (full_tests) {
    set.seed(7)
    n4 <- 2000000
    d4 <- data.frame(id = sample(500000, n4, TRUE), f1 = gl(2, 1, n4), f2 = gl(2, 2, n4), f3 = gl(2, 4, n4),
                     f4 = gl(2, 8, n4), x = rnorm(n4))
    d4$y <- d4$x + (d4$f1 == "2") * (d4$f3 == "2") + rnorm(n4)
    a <- lm_xtx(y ~ x + f1 * f2 * f3 * f4 | id, d4)
    ## (the levels of the fit, without the singletons)
    G4 <- unname(a$fe_sizes[["id"]])
    expect_true(G4 > 420000L)
    expect_false(struct_ok(~ x + f1 * f2 * f3 * f4, d4, G4))
    expect_true(row_ok(~ x + f1 * f2 * f3 * f4, d4))
    ## (fewer levels: the structured kernel; the same model by the sums of
    ## the row kernel, the option that turns the structured one off)
    d4$id2 <- d4$id %% 50000L
    expect_true(struct_ok(~ x + f1 * f2 * f3 * f4, d4, 50000L))
    b <- lm_xtx(y ~ x + f1 * f2 * f3 * f4 | id2, d4)
    b2 <- with_options(list(xtx.structured = FALSE), lm_xtx(y ~ x + f1 * f2 * f3 * f4 | id2, d4))
    expect_equal(coef(b), coef(b2), tolerance = 1e-9)
    if (has_fixest) {
        fr <- feols_ref(y ~ x + f1 * f2 * f3 * f4 | id, d4)
        expect_equal(unname(coef(a)), unname(coef(fr)), tolerance = 1e-8)
    }
}

# ---- 9. FE keys coded without counts: dates ----
# (a key that 'xtx' codes by match(): the rows per level are counted from
# the codes, for the singletons)
set.seed(8)
n <- 600
d <- data.frame(day = as.Date("2020-01-01") + sample.int(40, n, TRUE), g = sample.int(7, n, TRUE), x = rnorm(n))
d$day[1L] <- as.Date("2021-06-01")   # a singleton
d$y <- d$x + as.integer(d$day) %% 5 + rnorm(n)
expect_null(key_codes(d["day"])$n)
a <- lm_xtx(y ~ x | day + g, d)
expect_identical(a$nsingletons, 1L)
expect_equal(nobs(a), n - 1)
lmref <- lm(y ~ x + factor(day) + factor(g), d[-1L, ])
expect_equal(coef(a)[["x"]], coef(lmref)[["x"]], tolerance = 1e-10)
