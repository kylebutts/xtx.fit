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
##   lv(big, n, s_1 .. s_p, s_z)   the sums of w and of w [X z] within levels
##   ct(big, idx, n)               the crosstab with the levels of the others
##                                 (idx: their index in the reduced system)
##
## and every quantity the largest FE contributes is an aggregate of them:
##
##   Q1 = sum_i s_i s_i' / n_i                    (p + 1) x (p + 1)
##   P1 = N1' D1^-1 B1:  sum_i N_ij s_i / n_i     m x (p + 1)
##   S  = N1' D1^-1 N1:  sum_i N_ij N_ij' / n_i   m x m, sparse (a self-join)
##
## with m the levels of the other FE. R holds the reduced system A - S, its
## right-hand sides B_r - P1 and their solution Z: nothing with one row per
## level of the largest FE. The values of the largest FE follow from its
## normal equations, at coefficients b and values fe_j of the other FE,
##
##   a_i = (s_z,i - s_X,i b - sum_j N_ij fe_j) / n_i,
##
## a table in the database, joined to the rows for the residuals. They hold
## by construction, so that a refinement step corrects b and the other FE
## only, from X'We and the sums of w e within the levels of the others.
##
## R memory grows with the coefficients, the levels of the other FE and the
## entries of the reduced system; not with the rows, nor with the levels of
## the largest FE (whose values are read at the end only when they are at
## most getOption("xtx.fe_levels_max", 5e6); beyond, they stay a table).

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
##   values(b, fe)  the FE values of every FE, with their levels: list(fe,
##                  levels), in the order of `keys`
##   shift(k, c)    add a constant to the values of FE k, when they stayed
##                  in the database
xf_absorb_db <- function(x, z, w, keys, opts, xcols = xf_xcols(x)) {
    px <- length(xcols)
    xi <- seq_len(px)
    K <- length(keys)
    owner <- new.env(parent = emptyenv())
    cols <- c(list(z = z), if (!is.null(w)) list(w = w), stats::setNames(keys, sprintf("k%d", seq_len(K))))
    if (px) cols <- c(list(x = xf_mult(x, diag(ncol(x))[, xcols, drop = FALSE])), cols)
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
        lev[[k]] <- list(idx = l$idx, n = as.double(l$n), labels = l[parts[[k]]], table = tb,
                         B = as.matrix(l[sprintf("b_%s", cn)]))
    }
    m <- off
    block <- rep(seq_along(others), G[others])
    if (any(vapply(lev[others], function(l) any(!(l$n > 0)), NA)))
        stop("internal error: a fixed-effect level without weight", call. = FALSE)

    ## ---- the sums within the levels of the largest FE, and its crosstab ----
    sc <- sprintf("s_%s", cn)
    lv <- tmp("lv")
    ex("CREATE TEMPORARY TABLE %s AS SELECT %s AS big, %s, SUM(w) AS n, %s FROM %s GROUP BY 1", lv, kb,
       paste(sprintf("ANY_VALUE(%s) AS %s", parts[[ib]], parts[[ib]]), collapse = ", "),
       paste(sprintf("SUM(w * %s) AS %s", cn, sc), collapse = ", "), v)
    pr <- which(upper.tri(diag(px + 1L), diag = TRUE), arr.ind = TRUE)
    a1 <- unlist(q("SELECT SUM(n), SUM(CASE WHEN n > 0 THEN 0 ELSE 1 END), %s, %s FROM %s",
                   paste(sprintf("SUM(%s)", sc), collapse = ", "),
                   paste(sprintf("SUM(%s * %s / n)", sc[pr[, 1L]], sc[pr[, 2L]]), collapse = ", "), lv))
    if (a1[[2L]] > 0) stop("internal error: a fixed-effect level without weight", call. = FALSE)
    sumw <- a1[[1L]]
    tot <- a1[2L + seq_len(px + 1L)]
    Q1 <- matrix(0, px + 1L, px + 1L)
    Q1[pr] <- a1[-seq_len(px + 3L)]
    Q1[pr[, 2:1, drop = FALSE]] <- a1[-seq_len(px + 3L)]
    info0 <- list(solver = "direct", m = 0L)
    Brr <- matrix(0, 0L, px + 1L)
    solve_r <- function(B, Z0 = NULL) matrix(0, 0L, ncol(B))
    keep <- integer(0)
    if (m > 0L) {
        ct <- tmp("ct")
        ## (r: the entry over the weight of its level of the largest FE,
        ## N1 D1^-1)
        ex("CREATE TEMPORARY TABLE %s AS SELECT c.big, c.idx, c.n, c.n / l.n AS r FROM (%s) AS c JOIN %s AS l USING (big)", ct,
           paste(vapply(others, function(k) {
               sprintf("SELECT v.%s AS big, l.idx AS idx, SUM(v.w) AS n FROM %s AS v JOIN %s AS l ON v.%s = l.key GROUP BY 1, 2",
                       kb, v, lev[[k]]$table, kn[k])
           }, ""), collapse = " UNION ALL "), lv)
        ## The reduced system is formed by a self-join of the crosstab, of
        ## sum_i k_i (k_i + 1) / 2 rows (k_i: the levels of the others that
        ## level i of the largest FE meets): with two FE whose levels all
        ## meet, it would be dense and its rows out of reach.
        pairs <- q("SELECT SUM(c * (c + 1) / 2) FROM (SELECT COUNT(*) AS c FROM %s GROUP BY big)", ct)[[1L]]
        if (pairs > getOption("xtx.fe_join_max", 2e9))
            stop(sprintf(paste("The fixed effects other than the largest are too densely linked by its levels: the reduced system",
                               "would take a join of %.3g rows (option xtx.fe_join_max: %.3g)."),
                         pairs, getOption("xtx.fe_join_max", 2e9)), call. = FALSE)
        ## P1 = N1' D1^-1 B1
        p1 <- q("SELECT c.idx, %s FROM %s AS c JOIN %s AS l USING (big) GROUP BY 1",
                paste(sprintf("SUM(c.r * l.%s)", sc), collapse = ", "), ct, lv)
        P1 <- matrix(0, m, px + 1L)
        P1[p1$idx, ] <- as.matrix(p1[-1L])
        ## B_r - P1
        Brr <- unname(do.call(rbind, lapply(lev[others], `[[`, "B"))) - P1
        ## S = N1' D1^-1 N1 (lower triangle): a self-join of the crosstab
        s <- q("SELECT a.idx AS i, b.idx AS j, SUM(a.n * b.r) AS x FROM %s AS a JOIN %s AS b USING (big) WHERE a.idx >= b.idx GROUP BY 1, 2",
               ct, ct)
        ## A = blockdiag(n) + the crosstabs of the other FE with each other
        ai <- aj <- seq_len(m)
        ax <- unlist(lapply(lev[others], `[[`, "n"), use.names = FALSE)
        if (length(others) > 1L) for (u in seq_along(others)[-length(others)]) for (t in (u + 1L):length(others)) {
            cc <- q("SELECT l2.idx AS i, l1.idx AS j, SUM(v.w) AS x FROM %s AS v JOIN %s AS l1 ON v.%s = l1.key JOIN %s AS l2 ON v.%s = l2.key GROUP BY 1, 2",
                    v, lev[[others[u]]]$table, kn[others[u]], lev[[others[t]]]$table, kn[others[t]])
            ai <- c(ai, cc$i)
            aj <- c(aj, cc$j)
            ax <- c(ax, cc$x)
        }
        Rm <- Matrix::sparseMatrix(i = c(ai, s$i), j = c(aj, s$j), x = c(ax, -s$x), dims = c(m, m), symmetric = TRUE,
                                   repr = "C")
        ## the reference levels: one per connected set of levels of each
        ## other FE (levels that a level of the largest FE links: the pattern
        ## of the diagonal block of S)
        ref <- integer(0)
        ncomp <- integer(length(others))
        for (u in seq_along(others)) {
            ix <- which(block == u)
            Sb <- Matrix::sparseMatrix(i = c(s$i, s$j, ix), j = c(s$j, s$i, ix), x = 1, dims = c(m, m))[ix, ix, drop = FALSE]
            comp <- xf_fe_components(methods::as(methods::as(Sb, "generalMatrix"), "CsparseMatrix"))
            ncomp[u] <- max(comp)
            ref <- c(ref, ix[!duplicated(comp)])
        }
        keep <- setdiff(seq_len(m), ref)
        Rk <- Rm[keep, keep, drop = FALSE]
        cache <- new.env(parent = emptyenv())
        info0 <- list(m = length(keep), nnz_R = length(s$x), nnz_N = NA_integer_, formed = TRUE, ncomp = ncomp)
        last <- NULL
        solve_r <- function(B, Z0 = NULL) {
            Z <- matrix(0, m, ncol(B))
            sol <- xf_fe_solve(Rk, B[keep, , drop = FALSE], opts, block[keep], cache,
                               Z0 = if (!is.null(Z0)) Z0[keep, , drop = FALSE])
            Z[keep, ] <- sol$z
            sol$z <- NULL
            last <<- sol
            Z
        }
    }

    ## ---- the operator ----
    Z <- NULL
    state <- NULL
    project <- function(M, warm = NULL) {
        Z <<- solve_r(Brr, warm)
        info <- if (m > 0L) c(last, info0) else info0
        if (!is.null(info$rank)) info$m <- info$rank
        info$rank <- NULL
        list(M = M - (Q1 + crossprod(Brr, Z)), info = info, Z = Z)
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
            ex("CREATE OR REPLACE TEMPORARY TABLE %s AS SELECT l.big, (l.%s - (%s) - COALESCE(t.v, 0)) / l.n AS a FROM %s AS l LEFT JOIN (SELECT c.big, SUM(c.n * f.val) AS v FROM %s AS c JOIN %s AS f USING (idx) GROUP BY 1) AS t USING (big)",
               fe1, rs, lin(b, "l.s_"), lv, ct, fo)
        } else {
            ex("CREATE OR REPLACE TEMPORARY TABLE %s AS SELECT l.big, (l.%s - (%s)) / l.n AS a FROM %s AS l", fe1, rs,
               lin(b, "l.s_"), lv)
        }
    }
    e_sql <- function(b, resp) sprintf("(v.%s - (%s) - a.a%s)", cn[resp], lin(b, "v."), others_val)
    resid <- function(b, fe, resp = px + 1L, sums = TRUE) {
        set_values(b, fe, resp)
        if (resp == px + 1L) state <<- list(b = b, fe = fe)
        from <- sprintf("%s AS v JOIN %s AS a ON v.%s = a.big %s", v, fe1, kb, joins)
        if (!sums || !length(others)) {
            r <- q("SELECT SUM(v.w * e * e) AS rss%s FROM (SELECT v.w, %s%s AS e FROM %s) AS v",
                   if (px && sums) paste0(", ", paste(sprintf("SUM(v.w * e * %s) AS xe_%s", xn, xn), collapse = ", ")) else "",
                   if (px) paste0(paste(sprintf("v.%s", xn), collapse = ", "), ", ") else "", e_sql(b, resp), from)
            return(list(rss = r$rss, xte = if (px && sums) as.numeric(unlist(r[sprintf("xe_%s", xn)])) else numeric(0),
                        Be = list(numeric(0))))
        }
        ids <- sprintf("i%d", others)
        r <- q("WITH r AS (SELECT %s, v.w, %s%s AS e FROM %s) SELECT %s, GROUPING(%s) AS g, SUM(w * e) AS se, SUM(w * e * e) AS rss%s FROM r GROUP BY GROUPING SETS ((), %s)",
               paste(sprintf("l%d.idx AS i%d", others, others), collapse = ", "),
               if (px) paste0(paste(sprintf("v.%s", xn), collapse = ", "), ", ") else "", e_sql(b, resp), from,
               paste(ids, collapse = ", "), paste(ids, collapse = ", "),
               if (px) paste0(", ", paste(sprintf("SUM(w * e * %s) AS xe_%s", xn, xn), collapse = ", ")) else "",
               paste(sprintf("(%s)", ids), collapse = ", "))
        ## (the total: every grouping column aggregated away)
        all <- r$g == 2^length(others) - 1
        Be <- numeric(m)
        for (k in others) {
            ik <- r[[sprintf("i%d", k)]]
            rows <- !all & !is.na(ik)
            Be[ik[rows]] <- r$se[rows]
        }
        list(rss = r$rss[all], xte = if (px) as.numeric(unlist(r[all, sprintf("xe_%s", xn), drop = FALSE])) else numeric(0),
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
            ex("CREATE TEMPORARY TABLE %s AS SELECT l.big, %s FROM %s AS l LEFT JOIN (SELECT c.big, %s FROM %s AS c JOIN %s AS f USING (idx) GROUP BY 1) AS t USING (big)",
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
        ex("CREATE TEMPORARY TABLE %s AS SELECT v.cl, %s FROM %s AS v JOIN %s AS a ON v.%s = a.big JOIN %s AS g ON v.%s = g.big %s %s GROUP BY 1",
           us, paste(sprintf("SUM(v.w * %s * %s) AS u%d", e_sql(state$b, px + 1L), mx, xi), collapse = ", "), vc, fe1, kb, gam, kb,
           joins, zj)
        prx <- which(upper.tri(diag(px), diag = TRUE), arr.ind = TRUE)
        mm <- unlist(q("SELECT %s FROM %s", paste(sprintf("SUM(u%d * u%d)", prx[, 1L], prx[, 2L]), collapse = ", "), us))
        Mt <- matrix(0, px, px)
        Mt[prx] <- mm
        Mt[prx[, 2:1, drop = FALSE]] <- mm
        list(meat = Mt, G = Gc, nested = nested)
    }
    ## The FE values of every FE with their levels, in the order of the
    ## keys: those of the others from R; those of the largest FE read from
    ## the database, or left there (the name of their table, class
    ## "xtx_fe_table") beyond xtx.fe_levels_max levels.
    shifts <- numeric(K)
    values <- function(b, fe) {
        set_values(b, fe, px + 1L)
        out <- vector("list", K)
        levels <- vector("list", K)
        for (k in others) {
            out[[k]] <- fe[lev[[k]]$idx]
            levels[[k]] <- data.frame(unname(as.list(lev[[k]]$labels)), stringsAsFactors = FALSE)
            names(levels[[k]]) <- sprintf("k%d", seq_along(levels[[k]]))
        }
        if (G[ib] <= getOption("xtx.fe_levels_max", 5e6)) {
            f <- q("SELECT %s, a.a FROM %s AS a JOIN %s AS l USING (big)", paste(sprintf("l.%s", parts[[ib]]), collapse = ", "), fe1, lv)
            lab <- f[parts[[ib]]]
            for (j in seq_along(lab)) if (is.factor(lab[[j]])) lab[[j]] <- as.character(lab[[j]])
            ord <- do.call(order, c(unname(as.list(lab)), method = "radix"))
            out[[ib]] <- f$a[ord]
            levels[[ib]] <- stats::setNames(data.frame(unname(as.list(lab)), stringsAsFactors = FALSE)[ord, , drop = FALSE],
                                            sprintf("k%d", seq_along(lab)))
            rownames(levels[[ib]]) <- NULL
        } else {
            out[[ib]] <- structure(fe1, class = "xtx_fe_table", connection = con, key = "big", value = "a", owner = owner)
        }
        list(fe = out, levels = levels)
    }
    shift <- function(k, const) {
        if (k != ib) stop("internal error: only the values of the largest FE stay in the database", call. = FALSE)
        ex("UPDATE %s SET a = a + %s", fe1, num(const))
    }
    list(G = G, project = project, effects = effects, variance = variance, resid = resid, correct = correct, cross = cross,
         update = update, meat = meat, values = values, shift = shift, big = ib)
}

## The rows of a fit with fixed effects on remote data whose largest FE
## stays in the database (see xf_fe_rows(), absorb.R, for what is dropped):
## the rows are selected and counted in the database, and no level is read.
## Singletons: the levels with one row of each FE are written to a
## temporary table, and the rows of those levels left out by a predicate of
## the design (xtx::design_subset() with DBI::SQL()), until none is left.
## Returns the list of xf_fe_rows(), with `cols$keys` (the keys of the FE
## over the rows kept) and `cols$cl` (that of the clusters) in the place of
## the codes; the levels come with the fit (xf_absorb_db()).
xf_fe_rows_db <- function(problem, fixef.rm, finite = NULL) {
    singletons <- fixef.rm %in% c("singleton", "perfect_fit")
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
    nsingle <- 0
    while (singletons) {
        rel <- xtx::design_relation(x, stats::setNames(keys, sprintf("k%d", seq_along(keys))))
        ksql <- vapply(rel$sql, xf_key_sql, "")
        from <- sprintf("(%s) AS s WHERE %s", rel$select, rel$filter)
        tabs <- vapply(seq_along(keys), function(k) {
            tb <- xf_tmp_name("xtx_fe_single")
            DBI::dbExecute(rel$con, sprintf("CREATE TEMPORARY TABLE %s AS SELECT %s AS key FROM %s GROUP BY 1 HAVING COUNT(*) = 1",
                                            tb, ksql[k], from))
            tb
        }, "")
        pred <- paste(sprintf("%s IN (SELECT key FROM %s)", ksql, tabs), collapse = " OR ")
        nd <- as.numeric(DBI::dbGetQuery(rel$con, sprintf("SELECT COUNT(*) FROM %s AND (%s)", from, pred))[[1L]])
        if (nd == 0) {
            for (tb in tabs) DBI::dbExecute(rel$con, sprintf("DROP TABLE %s", tb))
            break
        }
        restrict(DBI::SQL(sprintf("NOT (%s)", pred)), nd)
        nsingle <- nsingle + nd
    }
    cols[names(rc)] <- rc
    cols$keys <- keys
    ## (clusters that are an FE: its key)
    clv <- problem$cluster
    if (!is.null(clv) && !is.na(match(clv, names(keys)))) clkey <- keys[[match(clv, names(keys))]]
    cols["cl"] <- list(clkey)
    list(x = x, cols = cols, levels = NULL, nsingle = as.integer(nsingle), nperfect = 0L, rows = NULL, frame = NULL)
}

#' @noRd
#' @export
print.xtx_fe_table <- function(x, ...) {
    cat(sprintf("<fixed-effect values in the database: table %s, columns `%s` (the level) and `%s` (the value)>\n",
                unclass(x)[1L], attr(x, "key"), attr(x, "value")))
    invisible(x)
}
