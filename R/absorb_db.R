## Absorbed fixed effects on remote data, with the largest fixed effect kept
## in the database: the absorption operator of xf_fe_core() (absorb.R) for
## a remote design, xf_absorb_db(), and the rows of such a fit,
## xf_fe_rows_db().
##
## The estimator is that of absorb.R: Frisch-Waugh-Lovell on aggregates, the
## largest FE eliminated, the Schur complement over the levels of the other
## FE solved in R (xf_fe_solve()). What differs is where the sums of the
## largest FE live. Read into R they are one row per level: the levels, the
## sums of [X z] within them (G_1 x (p + 1)) and the crosstabs with the
## other FE. Here they are two temporary tables,
##
##   lv(big, n, s_1 .. s_p, s_z, j) the sums of w and of w [X z] within levels
##                                 (j: the column of the level in N1)
##   ct(j, idx, n)                 the crosstab with the levels of the others
##                                 (j: its level of the largest FE; idx: that
##                                 of the others, in the reduced system)
##
## and every quantity the largest FE contributes is an aggregate of them:
##
##   Q1 = sum_i s_i s_i' / n_i                    (p + 1) x (p + 1)
##   P1 = N1' D1^-1 B1:  sum_i N_ij s_i / n_i     m x (p + 1)
##   S  = N1' D1^-1 N1:  sum_i N_ij N_ij' / n_i   m x m, sparse (from N1, in R)
##
## with m the levels of the other FE. R holds the reduced system A - S (or
## N1 and d1, when it is applied without being formed), its right-hand
## sides B_r - P1 and their solution Z: no column of the rows, nor sums
## within the levels of the largest FE. The values of the largest FE follow from its
## normal equations, at coefficients b and values fe_j of the other FE,
##
##   a_i = (s_z,i - s_X,i b - sum_j N_ij fe_j) / n_i,
##
## a table in the database, joined to the rows for the residuals. They hold
## by construction, so that a refinement step corrects b and the other FE
## only, from X'We and the sums of w e within the levels of the others.
##
## R memory grows with the coefficients, the levels of the other FE and the
## crosstab N1 (one entry per level of the largest FE and level of another
## it meets, as the fit in memory holds it, less the rows of the FE with few
## levels, whose part of S is aggregated in the database; read in chunks
## and held once), from which S is formed or applied by the rule of the fit
## in memory; not with the rows. At 1e7 rows (ten regressors, individuals,
## years and groups), the R heap peaked at 0.46 GB against 1.07 GB when N1
## was read whole, years included, and the whole process (with DuckDB) at
## 1.9 GB against 2.7 GB, 1.2 GB with xf_malloc_tune() (utils.R).
## The values of the FE are tables (xf_fe_table()): read at
## the end when an FE has at most getOption("xtx.fe_levels_max", 5e6)
## levels, else left there, where the methods look them up (xf_fe_lookup()).
## A GLM (xf_fe_units_db(), fe_glm.R) keeps them there during its
## iterations: the linear predictor looks them up, and step halving
## averages the tables.

## The entries of the crosstab N1 read per statement, on average (option
## xtx.fe_n1_chunk, internal: for the tests): N1 is built from chunks of its
## columns, each held twice while it is built (its columns read, then its
## place in N), so that R holds N1 and one chunk, 2^22 entries of 16 bytes,
## not N1 twice. A chunk is a scan of the crosstab in the database (0.05 to
## 0.1 s per 1e7 entries).
xf_n1_chunk <- function() max(1, getOption("xtx.fe_n1_chunk", 2^22))

## The scalar SQL expression of a key (xtx::design_key(): one SQL column
## per variable): the column itself, or one sort key for several variables,
## as xtx::key_codes() groups them.
xf_key_sql <- function(parts) {
    if (length(parts) == 1L) return(parts)
    sprintf("hex(create_sort_key(%s))", paste(sprintf("%s, 'ASC NULLS LAST'", parts), collapse = ", "))
}

## Temporary tables of an operator: named here, dropped when `owner` (an
## environment) is collected.
xf_db_tables <- function(con, owner) {
    owner$tables <- character(0)
    reg.finalizer(owner, function(e) {
        for (tb in e$tables) try(DBI::dbExecute(con, sprintf("DROP TABLE IF EXISTS %s", tb)), silent = TRUE)
        for (vw in e$views) try(DBI::dbExecute(con, sprintf("DROP VIEW IF EXISTS %s", vw)), silent = TRUE)
    }, onexit = FALSE)
    function(stem, view = FALSE) {
        nm <- xf_tmp_name(paste0("xtx_fe_", stem))
        if (view) owner$views <- c(owner$views, nm) else owner$tables <- c(owner$tables, nm)
        nm
    }
}

## The absorption operator (see xf_absorb(), absorb.R) of a remote design,
## with the largest FE in the database. `keys`: one key per FE
## (xtx::design_key() columns over the rows of x, without missing values).
## Its methods are those of xf_absorb(), on its own representation of the
## FE values (those of the other FE, a vector over the reduced system; the
## largest FE implied), and
##
##   meat(cl)       the sum over the clusters of the outer products of
##                  their scores, at the coefficients of the last residual
##                  pass (cl: the key of the clusters): list(meat, G,
##                  nested)
##   tables(b, fe)  the FE values of every FE, as tables in the database
##                  (xf_fe_table()), in the order of `keys`
xf_absorb_db <- function(x, z, w, keys, opts, xcols = xf_xcols(x)) {
    px <- length(xcols)
    xi <- seq_len(px)
    K <- length(keys)
    owner <- new.env(parent = emptyenv())
    cols <- c(list(z = z), if (!is.null(w)) list(w = w), stats::setNames(keys, sprintf("k%d", seq_len(K))))
    ## (the columns of X as such, not products with unit vectors, whose SQL
    ## adds every other variable times zero in each scan)
    if (px) cols <- c(list(x = design_columns(x, xcols)), cols)
    rel <- xtx::design_relation(x, cols)
    con <- rel$con
    tmp <- xf_db_tables(con, owner)
    ## (with the option xtx.remote_debug, the statements are printed, as
    ## those of xtx)
    say <- function(sql) {
        if (isTRUE(getOption("xtx.remote_debug"))) message(sql)
        sql
    }
    q <- function(...) DBI::dbGetQuery(con, say(sprintf(...)))
    ex <- function(...) invisible(DBI::dbExecute(con, say(sprintf(...))))
    num <- function(v) sprintf("%.17g", v)

    ## ---- the rows: the columns of [X z], the weights and the keys ----
    xn <- sprintf("x%d", xi)
    cn <- c(xn, "z")
    kn <- sprintf("k%d", seq_len(K))
    ksql <- lapply(rel$sql[kn], xf_key_sql)
    parts <- lapply(seq_len(K), function(k) sprintf("k%d_%d", k, seq_along(rel$sql[[kn[k]]])))
    fields <- c(if (px) sprintf("CAST(%s AS DOUBLE) AS %s", rel$sql$x, xn),
                sprintf("CAST(%s AS DOUBLE) AS z", rel$sql$z),
                sprintf("%s AS w", if (is.null(w)) "CAST(1 AS DOUBLE)" else sprintf("CAST(%s AS DOUBLE)", rel$sql$w)),
                sprintf("%s AS %s", unlist(ksql), kn),
                unlist(lapply(seq_len(K), function(k) sprintf("%s AS %s", rel$sql[[kn[k]]], parts[[k]]))))
    v <- tmp("rows", view = TRUE)
    ex("CREATE TEMPORARY VIEW %s AS SELECT %s FROM (%s) AS s WHERE %s", v, paste(fields, collapse = ", "), rel$select, rel$filter)

    ## ---- the levels: the largest FE stays in the database ----
    G <- as.integer(unlist(q("SELECT %s FROM %s", paste(sprintf("COUNT(DISTINCT %s)", kn), collapse = ", "), v)))
    o <- order(G, decreasing = TRUE)
    ib <- o[1L]
    others <- o[-1L]
    kb <- kn[ib]
    ## (the levels of the others, in the order of xtx::key_codes(): that of
    ## their variables; their index in the reduced system)
    ## (with the sums of w [X z] within them, B_r, in the same scan)
    lev <- vector("list", K)
    off <- 0L
    for (k in others) {
        l <- q("SELECT %s AS key, %s, SUM(w) AS n, %s FROM %s GROUP BY 1", kn[k],
               paste(sprintf("ANY_VALUE(%s) AS %s", parts[[k]], parts[[k]]), collapse = ", "),
               paste(sprintf("SUM(w * %s) AS b_%s", cn, cn), collapse = ", "), v)
        lab <- l[parts[[k]]]
        for (j in seq_along(lab)) if (is.factor(lab[[j]])) lab[[j]] <- as.character(lab[[j]])
        l <- l[do.call(order, c(unname(as.list(lab)), method = "radix")), , drop = FALSE]
        l$idx <- off + seq_len(nrow(l))
        off <- off + nrow(l)
        tb <- tmp(sprintf("lev%d", k))
        DBI::dbWriteTable(con, tb, data.frame(key = l$key, idx = l$idx), temporary = TRUE)
        lev[[k]] <- list(key = l$key, idx = l$idx, n = as.double(l$n), labels = l[parts[[k]]], table = tb,
                         B = as.matrix(l[sprintf("b_%s", cn)]))
    }
    m <- off
    block <- rep(seq_along(others), G[others])
    if (any(vapply(lev[others], function(l) any(!(l$n > 0)), NA)))
        stop("internal error: a fixed-effect level without weight", call. = FALSE)
    if (!all(vapply(lev[others], function(l) all(is.finite(l$n)), NA)))
        stop("NA/NaN/Inf in the sums of the weights within fixed-effect levels.", call. = FALSE)

    ## ---- the sums within the levels of the largest FE, and its crosstab ----
    sc <- sprintf("s_%s", cn)
    lv <- tmp("lv")
    ## (j: the column of each level in N1, numbered here once)
    ex("CREATE TEMPORARY TABLE %s AS SELECT %s AS big, %s, SUM(w) AS n, %s, CAST(row_number() OVER () AS INTEGER) AS j FROM %s GROUP BY 1", lv, kb,
       paste(sprintf("ANY_VALUE(%s) AS %s", parts[[ib]], parts[[ib]]), collapse = ", "),
       paste(sprintf("SUM(w * %s) AS %s", cn, sc), collapse = ", "), v)
    pr <- which(upper.tri(diag(px + 1L), diag = TRUE), arr.ind = TRUE)
    a1 <- unlist(q("SELECT SUM(n), SUM(CASE WHEN n > 0 THEN 0 ELSE 1 END), SUM(CASE WHEN isfinite(n) THEN 0 ELSE 1 END), %s, %s FROM %s",
                   paste(sprintf("SUM(%s)", sc), collapse = ", "),
                   paste(sprintf("SUM(%s * %s / n)", sc[pr[, 1L]], sc[pr[, 2L]]), collapse = ", "), lv))
    if (a1[[2L]] > 0) stop("internal error: a fixed-effect level without weight", call. = FALSE)
    ## (sums of weights that overflow)
    if (a1[[3L]] > 0) stop("NA/NaN/Inf in the sums of the weights within fixed-effect levels.", call. = FALSE)
    sumw <- a1[[1L]]
    tot <- a1[3L + seq_len(px + 1L)]
    Q1 <- matrix(0, px + 1L, px + 1L)
    Q1[pr] <- a1[-seq_len(px + 4L)]
    Q1[pr[, 2:1, drop = FALSE]] <- a1[-seq_len(px + 4L)]
    info0 <- list(solver = "direct", m = 0L)
    Brr <- matrix(0, 0L, px + 1L)
    solve_r <- function(B) matrix(0, 0L, ncol(B))
    keep <- integer(0)
    if (m > 0L) {
        ct <- tmp("ct")
        ## (the levels of the largest FE by their column j of N1, not their
        ## key: (j, idx, n), 16 bytes an entry, whatever the key)
        ex("CREATE TEMPORARY TABLE %s AS SELECT l.j, CAST(c.idx AS INTEGER) AS idx, c.n FROM (%s) AS c JOIN %s AS l USING (big)", ct,
           paste(vapply(others, function(k) {
               sprintf("SELECT v.%s AS big, l.idx AS idx, SUM(v.w) AS n FROM %s AS v JOIN %s AS l ON v.%s = l.key GROUP BY 1, 2",
                       kb, v, lev[[k]]$table, kn[k])
           }, ""), collapse = " UNION ALL "), lv)
        ## The other FE with few levels ("small": at most
        ## getOption("xtx.fe_small_max", 100), and their levels times m at
        ## most G_1, such as years): their block of N1, at least one entry
        ## per level of the largest FE (with random matching, half of N1 for
        ## the years of a panel of ten years; 85% with low mobility), is
        ## not read. Their columns of S = N1' D1^-1 N1 (m x m_s, the m_s
        ## levels of the small FE) are aggregates in the database, from the
        ## crosstab of each level of the largest FE with those levels
        ## (y_t: one column per level t, a pivot of their block of ct), in
        ## the scan of P1:
        ##
        ##   S[, t] = sum_i N_i. y_it / n_i,
        ##
        ## and are subtracted from A, so that R = A - S is the same matrix
        ## with N1 less those rows: its blocks of the small FE dense (m_s x m
        ## entries, no more than G_1), the rest from the N1 read. Their
        ## reference levels follow from the pattern of S (two levels of an
        ## FE are linked through a level of the largest FE when their entry
        ## of S is not zero).
        ## (the small FE are the last of `others`, which has the FE in
        ## decreasing order of levels)
        small <- G[others] <= getOption("xtx.fe_small_max", 100) & G[others] * as.double(m) <= G[ib]
        mL <- sum(G[others][!small])
        ys <- mL + seq_len(m - mL)
        ## P1 = N1' D1^-1 B1
        ## (c.n / l.n: N1 D1^-1)
        p1 <- if (!length(ys)) {
            q("SELECT c.idx, COUNT(*) AS ne, %s FROM %s AS c JOIN %s AS l USING (j) GROUP BY 1",
              paste(sprintf("SUM((c.n / l.n) * l.%s) AS p_%s", sc, sc), collapse = ", "), ct, lv)
        } else {
            q("WITH y AS (SELECT j, %s FROM %s WHERE idx > %d GROUP BY 1) SELECT c.idx, COUNT(*) AS ne, %s, %s FROM %s AS c JOIN %s AS l USING (j) JOIN y USING (j) GROUP BY 1",
              paste(sprintf("SUM(CASE WHEN idx = %d THEN n ELSE 0 END) AS y%d", ys, ys), collapse = ", "), ct, mL,
              paste(sprintf("SUM((c.n / l.n) * l.%s) AS p_%s", sc, sc), collapse = ", "),
              paste(sprintf("SUM((c.n / l.n) * y.y%d) AS t%d", ys, ys), collapse = ", "), ct, lv)
        }
        P1 <- matrix(0, m, px + 1L)
        P1[p1$idx, ] <- as.matrix(p1[sprintf("p_%s", sc)])
        Ss <- matrix(0, m, length(ys))
        ## (the entries of N1 read, and those not read, of the small FE)
        nL <- sum(as.double(p1$ne[p1$idx <= mL]))
        ns <- sum(as.double(p1$ne[p1$idx > mL]))
        if (length(ys)) Ss[p1$idx, ] <- as.matrix(p1[sprintf("t%d", ys)])
        rm(p1)
        ## B_r - P1
        Brr <- unname(do.call(rbind, lapply(lev[others], `[[`, "B"))) - P1
        ## A = blockdiag(n) + the crosstabs of the other FE with each other
        ## (lower triangle)
        ai <- aj <- seq_len(m)
        ax <- unlist(lapply(lev[others], `[[`, "n"), use.names = FALSE)
        if (length(others) > 1L) for (u in seq_along(others)[-length(others)]) for (t in (u + 1L):length(others)) {
            cc <- q("SELECT l2.idx AS i, l1.idx AS j, SUM(v.w) AS x FROM %s AS v JOIN %s AS l1 ON v.%s = l1.key JOIN %s AS l2 ON v.%s = l2.key GROUP BY 1, 2",
                    v, lev[[others[u]]]$table, kn[others[u]], lev[[others[t]]]$table, kn[others[t]])
            ai <- c(ai, cc$i)
            aj <- c(aj, cc$j)
            ax <- c(ax, cc$x)
        }
        ## (the weights of the levels, the diagonal of A: what is at rounding
        ## level in R is relative to them, xf_fe_reduced())
        dA <- ax[seq_len(m)]
        ## less the columns of S of the small FE (lower triangle: row t of a
        ## small FE, columns g <= t)
        if (length(ys)) {
            gi <- rep.int(seq_len(m), length(ys))
            ti <- rep(ys, each = m)
            nz <- which(gi <= ti & as.vector(Ss) != 0)
            ai <- c(ai, ti[nz])
            aj <- c(aj, gi[nz])
            ax <- c(ax, -as.vector(Ss)[nz])
            rm(gi, ti, nz)
        }
        ## The crosstab N1 (one entry per level of the largest FE and level
        ## of another it meets), read as the fit in memory holds it; the
        ## reduced system formed from it or applied without being formed by
        ## the rule of that fit (xf_fe_reduced(), absorb.R). (Forming S by a
        ## self-join of the crosstab in the database costs sum_i k_i (k_i +
        ## 1) / 2 joined rows, k_i the levels of the others that level i of
        ## the largest FE meets: with random matching, 1e9 rows at 5e7 rows,
        ## for an S with far more entries than N1.)
        ## (the columns of N1: the levels of the largest FE, numbered j in
        ## lv; every level is in the crosstab, its rows having a level of
        ## each other FE. d1, their inverse weights: every row of a level
        ## has one level of the first other FE, so its weight is the column
        ## sum of that block of N1, with no other read. Reading (j, idx, n)
        ## without a join or a weight per entry: about 30% less data than
        ## (j, idx, n, nb) and no window over lv; Arrow was no faster.)
        ## (its compressed columns built from the columns read, which are
        ## then dropped: N1 is held at most twice, by the columns read and
        ## by N, and its blocks are not copied: xf_csc_build() in
        ## src/fe_solver.c)
        ## (without the small FE; none but small FE: no N1, R = A - S)
        ## (in chunks of its columns when it is large, xf_n1_chunk() entries
        ## each on average, each sorted into its place in N, which is
        ## allocated once, xf_csc_fill() in src/fe_solver.c: N1 is held once,
        ## and a chunk twice)
        if (mL > 0L) {
            nc <- max(1, ceiling(nL / xf_n1_chunk()))
            cuts <- unique(round(seq(0, G[ib], length.out = nc + 1L)))
            Np <- integer(G[ib] + 1L)
            Ni <- integer(nL)
            Nx <- numeric(nL)
            cs <- numeric(G[ib])
            pos <- 0
            for (h in seq_len(length(cuts) - 1L)) {
                j0 <- cuts[h]
                j1 <- cuts[h + 1L]
                where <- c(if (length(ys)) sprintf("idx <= %d", mL), if (length(cuts) > 2L) sprintf("j > %d AND j <= %d", j0, j1))
                nt <- q("SELECT j, idx, n FROM %s%s", ct, if (length(where)) paste0(" WHERE ", paste(where, collapse = " AND ")) else "")
                b <- .Call(C_xf_csc_fill, nt$idx, nt$j, nt$n, m, as.integer(j0), as.integer(j1 - j0), 1L,
                           G[others[1L]], Ni, Nx, pos)
                pos <- pos + nrow(nt)
                rm(nt)
                Np[j0 + seq_len(j1 - j0) + 1L] <- b[[1L]]
                cs[j0 + seq_len(j1 - j0)] <- b[[2L]]
                rm(b)
            }
            if (pos != nL) stop("internal error: the crosstab has fewer entries than counted", call. = FALSE)
            N <- xf_csc(Np, Ni, Nx, c(m, G[ib]))
            rm(Np, Ni, Nx)
            d1 <- 1 / cs
            rm(cs)
        } else {
            N <- xf_csc(0L, integer(0), numeric(0), c(m, 0L))
            d1 <- numeric(0)
        }
        ## the reference levels: one per connected set of levels of each
        ## other FE (levels that a level of the largest FE links: the rows of
        ## N1 of that FE)
        ref <- integer(0)
        ncomp <- integer(length(others))
        bo <- c(0L, cumsum(G[others]))
        for (u in seq_along(others)) {
            comp <- if (small[u]) {
                lu <- (bo[u] + 1L):bo[u + 1L]
                e <- which(Ss[lu, lu - mL, drop = FALSE] != 0, arr.ind = TRUE)
                .Call(C_xf_fe_components, e[, 1L] - 1L, e[, 2L] - 1L, rep(1, nrow(e)), length(lu), length(lu))
            } else {
                .Call(C_xf_fe_components_rows, N@p, N@i, N@x, bo[u] + 1L, bo[u + 1L])
            }
            ncomp[u] <- max(comp)
            ref <- c(ref, which(block == u)[!duplicated(comp)])
        }
        keep <- setdiff(seq_len(m), ref)
        mk <- length(keep)
        A <- Matrix::sparseMatrix(i = ai, j = aj, x = ax, dims = c(m, m), repr = "C")[keep, keep, drop = FALSE]
        map <- rep(-1L, m)
        map[keep] <- seq_len(mk) - 1L
        rm(Ss, ai, aj, ax)
        ## (the bound of the rule is that of the whole of N1, as in memory:
        ## without its entries of the small FE, a formed R with their dense
        ## rows would be given up for one applied without being formed, which
        ## with low mobility takes more iterations and a refinement pass more)
        rs <- xf_fe_reduced(A, N, map, d1, mk, opts, dA[keep], nnz = length(N@x) + ns)
        ## (less the levels at rounding level)
        keep <- keep[rs$use]
        cache <- new.env(parent = emptyenv())
        info0 <- c(rs$info, list(nnz_N = length(N@x), ncomp = ncomp))
        rm(N)
        last <- NULL
        solve_r <- function(B) {
            Z <- matrix(0, m, ncol(B))
            sol <- xf_fe_solve(rs$R, B[keep, , drop = FALSE], rs$method, opts, block[keep], cache)
            Z[keep, ] <- sol$z
            sol$z <- NULL
            last <<- sol
            Z
        }
    }

    ## ---- the operator ----
    Z <- NULL
    state <- NULL
    project <- function(M) {
        Z <<- solve_r(Brr)
        info <- if (m > 0L) c(last, info0) else info0
        if (!is.null(info$rank)) info$m <- info$rank
        info$rank <- NULL
        list(M = M - (Q1 + crossprod(Brr, Z)), info = info)
    }
    effects <- function(b, j = px + 1L) Z[, j] - drop(Z[, xi, drop = FALSE] %*% b)
    variance <- function(dxx, M) dxx - tot[xi]^2 / sumw
    correct <- function(Be) list(solve_r(matrix(Be[[1L]], ncol = 1L)))
    cross <- function(g, Ae) g - drop(crossprod(Brr[, xi, drop = FALSE], Ae[[1L]]))
    update <- function(fe, Ae, kp, delta) fe + Ae[[1L]][, 1L] - drop(Z[, kp, drop = FALSE] %*% delta)
    ## The residuals at coefficients b and values fe of the other FE, of the
    ## response (resp = px + 1) or of column `resp` of X: the values of the
    ## largest FE (a table), then one scan for rss, X'We and the sums of w e
    ## within the levels of the others (GROUPING SETS).
    fe1 <- tmp("fe1")
    fo <- tmp("fo")
    lin <- function(b, prefix) {
        if (!px || !any(b != 0)) return("0")
        paste(sprintf("%s * %s%s", num(b[b != 0]), prefix, xn[b != 0]), collapse = " + ")
    }
    joins <- paste(vapply(others, function(k) {
        sprintf("JOIN %s AS l%d ON v.%s = l%d.key JOIN %s AS f%d ON l%d.idx = f%d.idx", lev[[k]]$table, k, kn[k], k, fo, k, k, k)
    }, ""), collapse = " ")
    others_val <- if (length(others)) paste(sprintf(" - f%d.val", others), collapse = "") else ""
    ## (the values in the database are those of the last call: nothing to do
    ## when they are asked again)
    current <- NULL
    set_values <- function(b, fe, resp) {
        if (identical(current, list(b, fe, resp))) return(invisible())
        current <<- list(b, fe, resp)
        rs <- sc[resp]
        if (m > 0L) {
            DBI::dbWriteTable(con, fo, data.frame(idx = seq_len(m), val = fe), temporary = TRUE, overwrite = TRUE)
            ex("CREATE OR REPLACE TEMPORARY TABLE %s AS SELECT l.big AS key, (l.%s - (%s) - COALESCE(t.v, 0)) / l.n AS val FROM %s AS l LEFT JOIN (SELECT c.j, SUM(c.n * f.val) AS v FROM %s AS c JOIN %s AS f USING (idx) GROUP BY 1) AS t USING (j)",
               fe1, rs, lin(b, "l.s_"), lv, ct, fo)
        } else {
            ex("CREATE OR REPLACE TEMPORARY TABLE %s AS SELECT l.big AS key, (l.%s - (%s)) / l.n AS val FROM %s AS l", fe1, rs,
               lin(b, "l.s_"), lv)
        }
    }
    e_sql <- function(b, resp) sprintf("(v.%s - (%s) - a.val%s)", cn[resp], lin(b, "v."), others_val)
    resid <- function(b, fe, resp = px + 1L, sums = TRUE) {
        set_values(b, fe, resp)
        if (resp == px + 1L) state <<- list(b = b, fe = fe)
        from <- sprintf("%s AS v JOIN %s AS a ON v.%s = a.key %s", v, fe1, kb, joins)
        if (!sums || !length(others)) {
            r <- q("SELECT SUM(v.w * e * e) AS rss%s FROM (SELECT v.w, %s%s AS e FROM %s) AS v",
                   if (px && sums) paste0(", ", paste(sprintf("SUM(v.w * e * %s) AS xe_%s", xn, xn), collapse = ", ")) else "",
                   if (px) paste0(paste(sprintf("v.%s", xn), collapse = ", "), ", ") else "", e_sql(b, resp), from)
            return(list(rss = r$rss, xte = if (px && sums) as.numeric(unlist(r[sprintf("xe_%s", xn)])) else numeric(0),
                        Be = list(numeric(0))))
        }
        ## One grouping set per other FE: every set computes every sum, so the
        ## totals (rss, X'We) are those of the sets of the FE with the fewest
        ## levels, added up in the order of its levels, not a set of their
        ## own (the sums over every row once more: at 1e7 rows, ten columns
        ## and two other FE, 1.1 s against 1.6 s for the scan).
        ids <- sprintf("i%d", others)
        L <- length(others)
        r <- q("WITH r AS (SELECT %s, v.w, %s%s AS e FROM %s) SELECT %s, GROUPING(%s) AS g, SUM(w * e) AS se, SUM(w * e * e) AS rss%s FROM r GROUP BY GROUPING SETS (%s)",
               paste(sprintf("l%d.idx AS i%d", others, others), collapse = ", "),
               if (px) paste0(paste(sprintf("v.%s", xn), collapse = ", "), ", ") else "", e_sql(b, resp), from,
               paste(ids, collapse = ", "), paste(ids, collapse = ", "),
               if (px) paste0(", ", paste(sprintf("SUM(w * e * %s) AS xe_%s", xn, xn), collapse = ", ")) else "",
               paste(sprintf("(%s)", ids), collapse = ", "))
        ## (GROUPING(): one bit per FE, the first the highest, set when the
        ## FE is aggregated away: in the set of an FE, every bit but its own)
        of <- function(j) which(r$g == 2^L - 1 - 2^(L - j))
        Be <- numeric(m)
        for (j in seq_len(L)) {
            rows <- of(j)
            Be[r[[ids[j]]][rows]] <- r$se[rows]
        }
        js <- which.min(G[others])
        rows <- of(js)
        rows <- rows[order(r[[ids[js]]][rows])]
        total <- function(nm) sum(r[[nm]][rows])
        list(rss = total("rss"), xte = if (px) vapply(sprintf("xe_%s", xn), total, 0, USE.NAMES = FALSE) else numeric(0),
             Be = list(Be))
    }
    ## The cluster scores sum_{i in c} w_i e_i (MX)_i, with (MX)_i the row of
    ## X less the values of its columns' FE (Gamma = K^- S: for the largest
    ## FE a table, from its normal equations), summed within clusters in
    ## the database; their outer products summed over the clusters.
    meat <- function(cl) {
        if (is.null(state)) stop("internal error: no residual pass before the cluster scores", call. = FALSE)
        set_values(state$b, state$fe, px + 1L)
        clsql <- xf_key_sql(xtx::design_relation(x, list(cl = cl))$sql$cl)
        ## (the clusters over the rows of the view: the same source and filter)
        vc <- tmp("rows_cl", view = TRUE)
        ex("CREATE TEMPORARY VIEW %s AS SELECT %s, %s AS cl FROM (%s) AS s WHERE %s", vc, paste(fields, collapse = ", "), clsql,
           rel$select, rel$filter)
        Gc <- as.integer(q("SELECT COUNT(DISTINCT cl) FROM %s", vc)[[1L]])
        nested <- vapply(seq_len(K), function(k) {
            q("SELECT COALESCE(MAX(c), 1) FROM (SELECT COUNT(DISTINCT cl) AS c FROM %s GROUP BY %s)", vc, kn[k])[[1L]] == 1
        }, NA)
        if (!px) return(list(meat = matrix(0, 0L, 0L), G = Gc, nested = nested))
        zx <- tmp("zx")
        gam <- tmp("gam")
        gn <- sprintf("g%d", xi)
        if (m > 0L) {
            DBI::dbWriteTable(con, zx, stats::setNames(data.frame(seq_len(m), Z[, xi, drop = FALSE]), c("idx", gn)), temporary = TRUE)
            ex("CREATE TEMPORARY TABLE %s AS SELECT l.big, %s FROM %s AS l LEFT JOIN (SELECT c.j, %s FROM %s AS c JOIN %s AS f USING (idx) GROUP BY 1) AS t USING (j)",
               gam, paste(sprintf("(l.s_%s - COALESCE(t.%s, 0)) / l.n AS %s", xn, gn, gn), collapse = ", "), lv,
               paste(sprintf("SUM(c.n * f.%s) AS %s", gn, gn), collapse = ", "), ct, zx)
        } else {
            ex("CREATE TEMPORARY TABLE %s AS SELECT l.big, %s FROM %s AS l", gam,
               paste(sprintf("l.s_%s / l.n AS %s", xn, gn), collapse = ", "), lv)
        }
        zj <- paste(vapply(others, function(k) sprintf("JOIN %s AS z%d ON l%d.idx = z%d.idx", zx, k, k, k), ""), collapse = " ")
        mx <- vapply(xi, function(j) {
            sprintf("(v.%s - g.%s%s)", xn[j], gn[j], if (length(others)) paste(sprintf(" - z%d.%s", others, gn[j]), collapse = "") else "")
        }, "")
        us <- tmp("scores")
        ex("CREATE TEMPORARY TABLE %s AS SELECT v.cl, %s FROM %s AS v JOIN %s AS a ON v.%s = a.key JOIN %s AS g ON v.%s = g.big %s %s GROUP BY 1",
           us, paste(sprintf("SUM(v.w * %s * %s) AS u%d", e_sql(state$b, px + 1L), mx, xi), collapse = ", "), vc, fe1, kb, gam, kb,
           joins, zj)
        prx <- which(upper.tri(diag(px), diag = TRUE), arr.ind = TRUE)
        mm <- unlist(q("SELECT %s FROM %s", paste(sprintf("SUM(u%d * u%d)", prx[, 1L], prx[, 2L]), collapse = ", "), us))
        Mt <- matrix(0, px, px)
        Mt[prx] <- mm
        Mt[prx[, 2:1, drop = FALSE]] <- mm
        list(meat = Mt, G = Gc, nested = nested)
    }
    ## The FE values of every FE at coefficients b and values fe of the
    ## others, as tables in the database (xf_fe_table()), in the order of
    ## the keys: that of the largest FE (the table of the residual pass,
    ## which a later pass of this operator would replace) and one per other
    ## FE, of their levels.
    tables <- function(b, fe) {
        set_values(b, fe, px + 1L)
        state <<- list(b = b, fe = fe)
        out <- vector("list", K)
        for (k in others) {
            l <- lev[[k]]
            tb <- tmp(sprintf("val%d", k))
            ex("CREATE TEMPORARY TABLE %s AS SELECT l.key, f.val FROM %s AS l JOIN %s AS f USING (idx)", tb, l$table, fo)
            out[[k]] <- xf_fe_table(tb, con, owner, G[k], labels = l$labels, levkeys = l$key)
        }
        out[[ib]] <- xf_fe_table(fe1, con, owner, G[ib], labels = list(table = lv, key = "big", parts = parts[[ib]]))
        out
    }
    list(G = G, project = project, effects = effects, variance = variance, resid = resid, correct = correct, cross = cross,
         update = update, meat = meat, tables = tables, big = ib)
}

## The rows of a fit with fixed effects on remote data whose largest FE
## stays in the database (see xf_fe_rows(), absorb.R, for what is dropped):
## the rows are selected and counted in the database, and no level is read.
## The levels to drop (those with one row; for a GLM, those whose response
## is all 0 or all 1) are written to a temporary table per FE, and their
## rows left out by a predicate of the design (xtx::design_subset() with
## DBI::SQL()), until none is left.
## Returns the list of xf_fe_rows(), with `cols$keys` (the keys of the FE
## over the rows kept) and `cols$cl` (that of the clusters) in the place of
## the codes; the levels come with the fit (xf_absorb_db()).
xf_fe_rows_db <- function(problem, fixef.rm, bounds = list(), finite = NULL) {
    singletons <- fixef.rm %in% c("singleton", "perfect_fit")
    zero <- isTRUE(bounds$zero) && fixef.rm %in% c("infinite_coef", "perfect_fit")
    one <- isTRUE(bounds$one) && fixef.rm %in% c("infinite_coef", "perfect_fit")
    x <- problem$x
    cols <- problem$cols
    rc <- Filter(Negate(is.null), cols[intersect(xf_row_columns, names(cols))])
    keys <- problem$keys$fe
    clkey <- problem$keys$cl
    z <- rc$y
    w <- rc$w
    restrict <- function(keep, nd) {
        if (nd == 0) return(0)
        s <- design_subset(x, keep, list(rc = rc, keys = keys, clkey = clkey))
        rc <<- s$cols$rc
        keys <<- s$cols$keys
        clkey <<- s$cols$clkey
        x <<- s$x
        if (NROW(x) == 0) stop("0 (non-NA) cases", call. = FALSE)
        nd
    }
    if (NROW(x) == 0) stop("0 (non-NA) cases", call. = FALSE)
    keep <- is.finite(finite %||% z)
    if (!is.null(w)) keep <- keep & is.finite(w) & w != 0
    for (k in c(keys, list(clkey))) if (!is.null(k)) keep <- keep & xf_key_complete(k)
    s <- xf_sums(if (is.null(w)) 0 else is.finite(w) & w < 0, !keep)
    if (s[1L] > 0) stop(xf_weights_msg, call. = FALSE)
    restrict(keep, s[2L])
    z <- rc$y
    nsingle <- nperfect <- 0
    ## The levels that the FE fit perfectly, per FE: those whose response is
    ## all 0 or all 1 (`pf`: a GLM whose FE would be infinite), and the
    ## other levels with one row (singletons).
    perfect <- c(if (zero) "SUM(CASE WHEN z <> 0 THEN 1 ELSE 0 END) = 0", if (one) "SUM(CASE WHEN z <> 1 THEN 1 ELSE 0 END) = 0")
    pf <- if (length(perfect)) sprintf("(%s)", paste(perfect, collapse = " OR ")) else "FALSE"
    having <- paste(c(if (length(perfect)) pf, if (singletons) "COUNT(*) = 1"), collapse = " OR ")
    ## (the levels dropped accumulate in one table per FE, and the rows kept
    ## are always selected from the rows before the loop: one predicate,
    ## whatever the number of rounds)
    base <- list(x = x, rc = rc, keys = keys, clkey = clkey)
    tabs <- NULL
    while (nzchar(having)) {
        rel <- xtx::design_relation(x, c(list(z = z), stats::setNames(keys, sprintf("k%d", seq_along(keys)))))
        con <- rel$con
        ksql <- vapply(rel$sql[-1L], xf_key_sql, "")
        from <- sprintf("(%s) AS s WHERE %s", rel$select, rel$filter)
        found <- vapply(seq_along(keys), function(k) {
            tb <- xf_tmp_name("xtx_fe_drop")
            DBI::dbExecute(con, sprintf("CREATE TEMPORARY TABLE %s AS SELECT key, %s AS pf FROM (SELECT %s AS key, CAST(%s AS DOUBLE) AS z FROM %s) GROUP BY 1 HAVING %s",
                                        tb, pf, ksql[k], rel$sql$z, from, having))
            tb
        }, "")
        drop <- paste(sprintf("%s IN (SELECT key FROM %s)", ksql, found), collapse = " OR ")
        isp <- paste(sprintf("%s IN (SELECT key FROM %s WHERE pf)", ksql, found), collapse = " OR ")
        cnt <- DBI::dbGetQuery(con, sprintf("SELECT COUNT(*) AS nd, COALESCE(SUM(CASE WHEN %s THEN 1 ELSE 0 END), 0) AS np FROM %s AND (%s)",
                                            isp, from, drop))
        nd <- as.numeric(cnt$nd)
        if (is.null(tabs)) {
            tabs <- found
        } else {
            for (k in seq_along(keys)) {
                DBI::dbExecute(con, sprintf("INSERT INTO %s SELECT * FROM %s", tabs[k], found[k]))
                DBI::dbExecute(con, sprintf("DROP TABLE %s", found[k]))
            }
        }
        if (nd == 0) break
        ## (the keys of the rows before the loop: the same expressions)
        all <- paste(sprintf("%s IN (SELECT key FROM %s)", ksql, tabs), collapse = " OR ")
        x <- base$x
        rc <- base$rc
        keys <- base$keys
        clkey <- base$clkey
        restrict(DBI::SQL(sprintf("NOT (%s)", all)), nd)
        z <- rc$y
        nperfect <- nperfect + as.numeric(cnt$np)
        nsingle <- nsingle + nd - as.numeric(cnt$np)
    }
    cols[names(rc)] <- rc
    cols$keys <- keys
    ## (clusters that are an FE: its key)
    clv <- problem$cluster
    if (!is.null(clv) && !is.na(match(clv, names(keys)))) clkey <- keys[[match(clv, names(keys))]]
    cols["cl"] <- list(clkey)
    list(x = x, cols = cols, levels = NULL, nsingle = as.integer(nsingle), nperfect = as.integer(nperfect), rows = NULL,
         frame = NULL)
}

## ---------------------------------------------------------------------------
## The values of a fixed effect as a table in the database: one row per
## level, with the columns `key` (the level: the value of the FE variable,
## or the sort key of several) and `val`. `labels`: the values of the
## variables of each level, for the names of the values read into R: a data
## frame in the order of `levkeys`, or list(table, key, parts), a table of
## the database with them. `owner`: what keeps the table (it is dropped when
## the owner is collected).
xf_fe_table <- function(name, con, owner, G, labels, levkeys = NULL) {
    structure(name, class = "xtx_fe_table", connection = con, owner = owner, G = G, labels = labels, levkeys = levkeys)
}

## The values of every FE of a fit as it keeps them (`handles`: one
## xf_fe_table() per FE): read into R, with their levels (data frames in the
## order of the values, as xtx::key_codes() orders them), when the FE has at
## most getOption("xtx.fe_levels_max", 5e6) levels; else the table.
## list(fe, levels).
xf_fe_values <- function(handles) {
    fe <- levels <- vector("list", length(handles))
    named <- function(lab) {
        lab <- data.frame(unname(as.list(lab)), stringsAsFactors = FALSE)
        for (j in seq_along(lab)) if (is.factor(lab[[j]])) lab[[j]] <- as.character(lab[[j]])
        stats::setNames(lab, sprintf("k%d", seq_along(lab)))
    }
    for (k in seq_along(handles)) {
        h <- handles[[k]]
        if (attr(h, "G") > getOption("xtx.fe_levels_max", 5e6)) {
            fe[[k]] <- h
            next
        }
        con <- attr(h, "connection")
        lab <- attr(h, "labels")
        if (is.data.frame(lab)) {
            r <- DBI::dbGetQuery(con, sprintf("SELECT key, val FROM %s", unclass(h)[1L]))
            fe[[k]] <- r$val[match(attr(h, "levkeys"), r$key)]
            levels[[k]] <- named(lab)
        } else {
            r <- DBI::dbGetQuery(con, sprintf("SELECT %s, t.val FROM %s AS t JOIN %s AS l ON t.key = l.%s",
                                              paste(sprintf("l.%s", lab$parts), collapse = ", "), unclass(h)[1L], lab$table, lab$key))
            lv <- named(r[lab$parts])
            ord <- do.call(order, c(unname(as.list(lv)), method = "radix"))
            fe[[k]] <- r$val[ord]
            levels[[k]] <- lv[ord, , drop = FALSE]
        }
        rownames(levels[[k]]) <- NULL
    }
    list(fe = fe, levels = levels)
}

## The values of an FE in the database at the rows of a remote design x, as
## a column: the value of the row's level (`vars`: the variables of the FE),
## NULL for a level that the table does not have.
xf_fe_lookup <- function(x, vars, h) {
    ## (`vars`: the names of the variables, or their key over the rows of x)
    key <- if (is.character(vars)) xtx::design_key(x, vars) else vars
    ksql <- xf_key_sql(xtx::design_relation(x, list(k = key))$sql$k)
    xtx::design_column(x, DBI::SQL(sprintf("(SELECT xtx_t.val FROM %s AS xtx_t WHERE xtx_t.key = %s)", unclass(h)[1L], ksql)))
}

## A table of values with a constant added (in place).
xf_fe_table_shift <- function(h, const) {
    DBI::dbExecute(attr(h, "connection"), sprintf("UPDATE %s SET val = val + %.17g", unclass(h)[1L], const))
    h
}

## The mean of two tables of values over the same levels, a new table (the
## step halving of a GLM).
xf_fe_table_mix <- function(a, b) {
    con <- attr(a, "connection")
    owner <- new.env(parent = emptyenv())
    tb <- xf_db_tables(con, owner)("mix")
    DBI::dbExecute(con, sprintf("CREATE TEMPORARY TABLE %s AS SELECT a.key, (a.val + b.val) / 2 AS val FROM %s AS a JOIN %s AS b USING (key)",
                                tb, unclass(a)[1L], unclass(b)[1L]))
    ## (the labels of `a`, whose owner is kept with them)
    structure(tb, class = "xtx_fe_table", connection = con, owner = list(owner, attr(a, "owner")), G = attr(a, "G"),
              labels = attr(a, "labels"), levkeys = attr(a, "levkeys"))
}

#' @noRd
#' @export
print.xtx_fe_table <- function(x, ...) {
    cat(sprintf("<fixed-effect values in the database: table %s, columns `key` (the level) and `val` (the value)>\n",
                unclass(x)[1L]))
    invisible(x)
}
