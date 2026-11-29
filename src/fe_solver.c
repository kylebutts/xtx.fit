/*
 *  xtx.fit: the solver of the reduced system of fixed effects (R/absorb.R).
 *
 *  xf_fe_components(): connected components of the bipartite graph whose
 *                      edges are the (a, b) pairs of a crosstab;
 *  xf_fe_scan():       the diagonal of the reduced system and the cost
 *                      of forming it, from one pass over the crosstab;
 *  xf_fe_schur():      the reduced system, formed (lower triangle);
 *  xf_fe_ichol(), xf_fe_pcg(): IC(0) and preconditioned conjugate
 *                      gradients for the reduced system, formed or
 *                      applied matrix-free.
 *
 *  The grouped sums and crosstabs it works on come from 'xtx'.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <R.h>
#include <Rinternals.h>
#include "xf.h"
#ifdef __GLIBC__
#include <malloc.h>
#endif

static int uf_find(int *parent, int x)
{
    while (parent[x] != x) {
	parent[x] = parent[parent[x]];
	x = parent[x];
    }
    return x;
}

/* Components of the bipartite graph with edges (i[e], j[e]) (0-based, i in
   0..Ga-1, j in 0..Gb-1) whose weight x[e] is not zero: the 1-based
   component of each b level, numbered in order of first appearance among
   the b levels.  An entry of a weighted crosstab that is exactly zero
   (rows of zero weight only) couples nothing in the FE system, so it is
   not an edge: a level whose weights are all zero is a component of its
   own, and the levels that only it linked are in separate components. */
SEXP xf_fe_components(SEXP i_, SEXP j_, SEXP x_, SEXP Ga_, SEXP Gb_)
{
    R_xlen_t ne = XLENGTH(i_);
    int Ga = asInteger(Ga_), Gb = asInteger(Gb_);
    const int *ii = INTEGER(i_), *jj = INTEGER(j_);
    const double *xx = REAL_RO(x_);
    int N = Ga + Gb;
    int *parent = (int *) R_alloc((size_t)N, sizeof(int));
    for (int v = 0; v < N; v++) parent[v] = v;
    for (R_xlen_t e = 0; e < ne; e++) {
	if (xx[e] == 0) continue;
	int ra = uf_find(parent, ii[e]), rb = uf_find(parent, Ga + jj[e]);
	if (ra != rb) parent[ra] = rb;
    }
    int *label = (int *) R_alloc((size_t)N, sizeof(int));
    for (int v = 0; v < N; v++) label[v] = 0;
    SEXP out = PROTECT(allocVector(INTSXP, Gb));
    int *o = INTEGER(out), nc = 0;
    for (int v = 0; v < Gb; v++) {
	int r = uf_find(parent, Ga + v);
	if (!label[r]) label[r] = ++nc;
	o[v] = label[r];
    }
    UNPROTECT(1);
    return out;
}

/* Columns j0 + 1 .. j0 + ncol of a sparse matrix in compressed columns,
   filled in place into the vectors oi and ox (0-based rows, in order within
   columns; the matrix N1 being built by chunks of its columns, oi and ox
   allocated once for all of it, here and nowhere else, and not yet
   visible to R code), from position `off`: the entries (i[e], j[e]) = x[e]
   (1-based, j in that range, at most one per cell, in any order), by a
   counting sort by column, then the rows of each column sorted (insertion
   sort: the columns of a crosstab are short).  No other memory than the
   result: a crosstab read from a database is held once, and a chunk
   twice, not three or four times as Matrix::sparseMatrix() holds it while
   it sorts.  Returns list(p, cs): the column pointers of those columns
   (p[c] for c = 1..ncol, the end of column c, from off), and the sums of
   the entries of each column over the rows lo..hi (1-based, inclusive). */
SEXP xf_csc_fill(SEXP i_, SEXP j_, SEXP x_, SEXP nrow_, SEXP j0_, SEXP ncol_, SEXP lo_, SEXP hi_,
		 SEXP oi_, SEXP ox_, SEXP off_)
{
    R_xlen_t ne = XLENGTH(i_);
    int nr = asInteger(nrow_), j0 = asInteger(j0_), nc = asInteger(ncol_), lo = asInteger(lo_), hi = asInteger(hi_);
    double off_d = asReal(off_);
    if (TYPEOF(i_) != INTSXP || TYPEOF(j_) != INTSXP || TYPEOF(x_) != REALSXP || XLENGTH(j_) != ne ||
	XLENGTH(x_) != ne || TYPEOF(oi_) != INTSXP || TYPEOF(ox_) != REALSXP || XLENGTH(ox_) != XLENGTH(oi_))
	error("internal error: xf_csc_fill() arguments");
    if (!(off_d >= 0) || off_d + (double) ne > (double) XLENGTH(oi_) || off_d + (double) ne > INT_MAX)
	error("internal error: the crosstab has more entries than counted");
    int off = (int) off_d;
    const int *ii = INTEGER_RO(i_), *jj = INTEGER_RO(j_);
    const double *xx = REAL_RO(x_);
    int *oi = INTEGER(oi_) + off;
    double *ox = REAL(ox_) + off;
    SEXP p_ = PROTECT(allocVector(INTSXP, nc));
    SEXP cs_ = PROTECT(allocVector(REALSXP, nc));
    int *pe = INTEGER(p_);
    double *cs = REAL(cs_);
    int *p = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    memset(p, 0, ((size_t) nc + 1) * sizeof(int));
    for (R_xlen_t e = 0; e < ne; e++) {
	int c = jj[e] - j0, r = ii[e];
	if (c < 1 || c > nc || r < 1 || r > nr) error("internal error: an entry outside the matrix");
	p[c]++;
    }
    for (int c = 0; c < nc; c++) p[c + 1] += p[c];
    /* (next free position of each column) */
    int *pos = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    for (int c = 0; c < nc; c++) pos[c] = p[c];
    for (R_xlen_t e = 0; e < ne; e++) {
	int c = jj[e] - j0 - 1, q = pos[c]++;
	oi[q] = ii[e] - 1;
	ox[q] = xx[e];
    }
    for (int c = 0; c < nc; c++) {
	for (int q = p[c] + 1; q < p[c + 1]; q++) {
	    int r = oi[q];
	    double v = ox[q];
	    int t = q - 1;
	    while (t >= p[c] && oi[t] > r) {
		oi[t + 1] = oi[t];
		ox[t + 1] = ox[t];
		t--;
	    }
	    oi[t + 1] = r;
	    ox[t + 1] = v;
	}
	/* the column sums in the order of the rows, as colSums() adds them */
	double sum = 0.0;
	for (int q = p[c]; q < p[c + 1]; q++) if (oi[q] + 1 >= lo && oi[q] + 1 <= hi) sum += ox[q];
	cs[c] = sum;
	pe[c] = off + p[c + 1];
    }
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, p_);
    SET_VECTOR_ELT(out, 1, cs_);
    UNPROTECT(3);
    return out;
}

/* glibc: allocations of at least `bytes` from mmap, returned to the system
   when freed (mallopt(M_MMAP_THRESHOLD), which also stops glibc from raising
   that threshold as it does by default).  See xf_malloc_tune() (utils.R).
   TRUE when set. */
SEXP xf_malloc_mmap_threshold(SEXP bytes_)
{
#if defined(__GLIBC__) && defined(M_MMAP_THRESHOLD)
    int b = asInteger(bytes_);
    if (b == NA_INTEGER || b < 0) error("internal error: a threshold in bytes");
    return ScalarLogical(mallopt(M_MMAP_THRESHOLD, b) == 1);
#else
    (void) bytes_;
    return ScalarLogical(FALSE);
#endif
}

/* Components of the levels of the rows lo..hi (1-based) of a sparse matrix
   in compressed columns (p, i, x), in the bipartite graph of its columns
   and those rows (see xf_fe_components(): the same numbering), without a
   copy of the rows. */
SEXP xf_fe_components_rows(SEXP p_, SEXP i_, SEXP x_, SEXP lo_, SEXP hi_)
{
    int G = length(p_) - 1, lo = asInteger(lo_) - 1, hi = asInteger(hi_) - 1;
    const int *p = INTEGER_RO(p_), *ri = INTEGER_RO(i_);
    const double *xx = REAL_RO(x_);
    int Gb = hi - lo + 1;
    if (Gb < 0) Gb = 0;
    int N = G + Gb;
    int *parent = (int *) R_alloc((size_t) N + 1, sizeof(int));
    for (int v = 0; v < N; v++) parent[v] = v;
    for (int c = 0; c < G; c++) {
	for (int q = p[c]; q < p[c + 1]; q++) {
	    int r = ri[q];
	    if (r < lo || r > hi || xx[q] == 0) continue;
	    int ra = uf_find(parent, c), rb = uf_find(parent, G + r - lo);
	    if (ra != rb) parent[ra] = rb;
	}
    }
    int *label = (int *) R_alloc((size_t) N + 1, sizeof(int));
    for (int v = 0; v < N; v++) label[v] = 0;
    SEXP out = PROTECT(allocVector(INTSXP, Gb));
    int *o = INTEGER(out), nc = 0;
    for (int v = 0; v < Gb; v++) {
	int r = uf_find(parent, G + v);
	if (!label[r]) label[r] = ++nc;
	o[v] = label[r];
    }
    UNPROTECT(1);
    return out;
}

/* ------------------------------------------------------------------------
   Preconditioned conjugate gradients for the reduced fixed-effect system.

   xf_fe_ichol(): incomplete Cholesky factor with no fill, IC(0), of a
   symmetric matrix given by its lower triangle in compressed columns
   (p, i, x; row indices sorted within columns, diagonal first); with
   omega > 0, the modified factor MIC(0) (relaxed by omega): fill that the
   pattern drops is subtracted from the two diagonals, which keeps the row
   sums of L L' those of the matrix.  The
   reduced systems are (block diagonals of) weighted graph Laplacians with
   reference levels removed, which are M-matrices: IC(0) exists for them.
   Returns the factor's values (same pattern), or NULL on a breakdown
   (a non-positive pivot).

   xf_fe_schur(): the reduced system R = A - N diag(d) N' as its lower
   triangle in compressed columns (rows sorted, diagonal first), A
   symmetric given by its lower triangle (the same layout), N a sparse
   matrix in compressed columns (rows sorted) whose rows map to the rows of
   R by `map` (0-based, increasing, -1 for a row dropped).  Gustavson's product
   by output column: column i of the lower triangle of N diag(d) N' sums
   over the columns j of N with a nonzero in row i the entries of column j
   at rows k >= i, which costs P = sum_j c_j (c_j + 1) / 2 operations for
   c_j the nonzeros of column j in the rows kept: known before the product
   starts (xf_fe_scan()).  The work is P (given: work0) plus the sum of the
   squared column counts of R (the cost of its IC(0) factor), which is
   known as the columns come.  Gives up (returns NULL) as soon as the
   lower triangle has more than cap_nnz nonzeros or the work exceeds
   cap_work: R is then applied without being formed (xf_fe_pcg() with N).

   xf_fe_scan(): from one pass over N, the diagonal of R (that of A less
   the sums of d_j N_kj^2) and P.

   xf_fe_pcg(): conjugate gradients for R X = B, one recursion per column
   of B (the columns advance in blocks of `block` columns, which share
   each product with R: the results do not depend on the blocks), R
   symmetric positive (semi)definite: R = A (lower triangle in compressed
   columns) or, when N is given, R = A - N diag(d) N' applied without
   forming it (two passes over N per product; map: the 0-based index in R
   of each row of N, or -1 for a row dropped).  Preconditioned by L L'
   (IC(0) factor of R or of a block diagonal of it) or by the diagonal of R
   when L is NULL.  Starts from zero.  Stops
   when every column's normwise backward error ||B - R X|| / (||R|| ||X||
   + ||B||) is below tol, with max(diag R) for ||R||: the relative
   residual ||B - R X|| / ||B|| cannot go below rounding times ||R|| ||X||
   / ||B||, large when R is ill conditioned (on such systems the recursion
   then drifts and stalls).

   R singular (the FE collinear beyond the references removed) with a
   right-hand side that is in its range only up to the rounding of the
   sums it comes from: the part of the residual outside the range never
   decreases, and once the rest is below it the search direction p turns
   to a null vector of R, along which the solution would grow without
   bound (and with it the backward error would fall below tol: a false
   convergence).  A direction without curvature at working precision,
   p'Rp <= null_tol p'Dp (D the diagonal of R), is such a null direction
   (pcg_deflate()): the part of the residual outside the range of R and
   the part of the solution along p are removed, and the recursion of the
   column goes on from there, towards the solution of the system whose
   right-hand side is in the range.

   Returns list(X, iterations (the largest over columns), max backward
   error (NaN when one is not a number), the number of null directions
   removed).
   nthreads: on T > 1 threads (pcg_threads(): one for small systems) the
   products, sums and updates of the recursion are threaded (pcg_op,
   below: identical results for a given T); T = 1 runs the
   single-threaded code.
   ------------------------------------------------------------------------ */

SEXP xf_fe_ichol(SEXP p_, SEXP i_, SEXP x_, SEXP n_, SEXP omega_)
{
    int n = asInteger(n_);
    double omega = asReal(omega_);
    const int *cp = INTEGER(p_), *ri = INTEGER(i_);
    SEXP out = PROTECT(duplicate(x_));
    double *L = REAL(out);
    int *pos = (int *) R_alloc((size_t) n + 1, sizeof(int));
    for (int r = 0; r < n; r++) pos[r] = -1;
    for (int k = 0; k < n; k++) {
	int d = cp[k];
	if (d >= cp[k + 1] || ri[d] != k) error("internal error: missing diagonal");
	double piv = L[d];
	if (!(piv > 0.0)) { UNPROTECT(1); return R_NilValue; }
	piv = sqrt(piv);
	L[d] = piv;
	for (int q = d + 1; q < cp[k + 1]; q++) L[q] /= piv;
	/* update the columns j > k that column k touches */
	for (int q = d + 1; q < cp[k + 1]; q++) {
	    int j = ri[q];
	    double ljk = L[q];
	    for (int t = cp[j]; t < cp[j + 1]; t++) pos[ri[t]] = t;
	    for (int s = q; s < cp[k + 1]; s++) {
		int t = pos[ri[s]];
		if (t >= 0) L[t] -= L[s] * ljk;
		else if (omega != 0.0) {
		    /* modified IC: the dropped fill goes to both diagonals */
		    double f = omega * L[s] * ljk;
		    L[cp[ri[s]]] -= f;
		    L[cp[j]] -= f;
		}
	    }
	    for (int t = cp[j]; t < cp[j + 1]; t++) pos[ri[t]] = -1;
	}
    }
    UNPROTECT(1);
    return out;
}

/* Solve L L' z = r in place for the nc interleaved columns of z
   (z[k * nc + c]); L lower, compressed columns, diagonal first. */
static void ic_solve(int n, int nc, const int *cp, const int *ri, const double *L, double *z)
{
    for (int k = 0; k < n; k++) {
	int d = cp[k];
	double *zk = z + (size_t) k * nc;
	for (int c = 0; c < nc; c++) zk[c] /= L[d];
	for (int q = d + 1; q < cp[k + 1]; q++) {
	    double *zr = z + (size_t) ri[q] * nc, l = L[q];
	    for (int c = 0; c < nc; c++) zr[c] -= l * zk[c];
	}
    }
    for (int k = n - 1; k >= 0; k--) {
	int d = cp[k];
	double *zk = z + (size_t) k * nc;
	for (int q = d + 1; q < cp[k + 1]; q++) {
	    const double *zr = z + (size_t) ri[q] * nc;
	    double l = L[q];
	    for (int c = 0; c < nc; c++) zk[c] -= l * zr[c];
	}
	for (int c = 0; c < nc; c++) zk[c] /= L[d];
    }
}

static int int_cmp(const void *u, const void *v)
{
    int a = *(const int *) u, b = *(const int *) v;
    return (a > b) - (a < b);
}

SEXP xf_fe_scan(SEXP ap_, SEXP ai_, SEXP ax_, SEXP np_, SEXP ni_, SEXP nx_, SEXP map_, SEXP d_)
{
    int m = length(ap_) - 1, G = length(np_) - 1;
    const int *ap = INTEGER(ap_), *ai = INTEGER(ai_), *np = INTEGER(np_), *ni = INTEGER(ni_);
    const int *map = INTEGER(map_);
    const double *ax = REAL(ax_), *nx = REAL(nx_), *d = REAL(d_);
    SEXP diag_ = PROTECT(allocVector(REALSXP, m));
    double *dg = REAL(diag_), P = 0.0;
    for (int j = 0; j < m; j++) {
	dg[j] = 0.0;
	for (int q = ap[j]; q < ap[j + 1]; q++) if (ai[q] == j) dg[j] += ax[q];
    }
    for (int j = 0; j < G; j++) {
	double c = 0.0, dj = d[j];
	for (int q = np[j]; q < np[j + 1]; q++) {
	    int k = map[ni[q]];
	    if (k < 0) continue;
	    dg[k] -= nx[q] * nx[q] * dj;
	    c += 1.0;
	}
	P += c * (c + 1.0) / 2.0;
    }
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, diag_);
    SET_VECTOR_ELT(out, 1, ScalarReal(P));
    UNPROTECT(2);
    return out;
}

SEXP xf_fe_schur(SEXP ap_, SEXP ai_, SEXP ax_, SEXP np_, SEXP ni_, SEXP nx_, SEXP map_,
		 SEXP d_, SEXP cap_nnz_, SEXP cap_work_, SEXP work0_)
{
    int m = length(ap_) - 1, G = length(np_) - 1;
    const int *ap = INTEGER(ap_), *ai = INTEGER(ai_), *np = INTEGER(np_), *ni = INTEGER(ni_);
    const int *map = INTEGER(map_);
    const double *ax = REAL(ax_), *nx = REAL(nx_), *d = REAL(d_);
    double cap_nnz = asReal(cap_nnz_), cap_work = asReal(cap_work_);
    /* (the operations of the product: all of them count from the start) */
    double work = asReal(work0_);
    if (work > cap_work) return R_NilValue;
    int nnzN = np[G];
    int *mark = (int *) R_alloc((size_t) m + 1, sizeof(int));
    int *list = (int *) R_alloc((size_t) m + 1, sizeof(int));
    double *acc = (double *) R_alloc((size_t) m + 1, sizeof(double));
    for (int k = 0; k < m; k++) mark[k] = -1;
    int ok = 1;
    /* the rows of N kept: for each entry, its column and its position in N
       (malloc: no pressure on R's garbage collector).  Built in full before
       the first column: 4 ms for 2e6 entries, which a system given up at
       its first columns (near dense) spends for nothing; indexing the rows
       of the first columns alone first cost the systems that are formed
       two more passes over N, 3 ms. */
    int *rp = (int *) R_alloc((size_t) m + 1, sizeof(int));
    int *fill = (int *) R_alloc((size_t) m + 1, sizeof(int));
    int *rj = (int *) malloc(((size_t) nnzN + 1) * sizeof(int));
    int *rq = (int *) malloc(((size_t) nnzN + 1) * sizeof(int));
    if (!rj || !rq) { free(rj); free(rq); error("cannot allocate the reduced system"); }
    for (int k = 0; k <= m; k++) rp[k] = 0;
    for (int q = 0; q < nnzN; q++) if (map[ni[q]] >= 0) rp[map[ni[q]] + 1]++;
    for (int k = 0; k < m; k++) rp[k + 1] += rp[k];
    memcpy(fill, rp, sizeof(int) * (size_t) m);
    for (int j = 0; j < G; j++)
	for (int q = np[j]; q < np[j + 1]; q++) {
	    int k = map[ni[q]];
	    if (k < 0) continue;
	    int t = fill[k]++;
	    rj[t] = j;
	    rq[t] = q;
	}
    size_t cap = (size_t) ap[m] + (size_t) m + 16, nnz = 0;
    int *oi = (int *) malloc(cap * sizeof(int));
    double *ox = (double *) malloc(cap * sizeof(double));
    if (!oi || !ox) {
	free(oi); free(ox); free(rj); free(rq);
	error("cannot allocate the reduced system");
    }
    SEXP p_ = PROTECT(allocVector(INTSXP, m + 1));
    int *op = INTEGER(p_);
    op[0] = 0;
    for (int i = 0; i < m && ok; i++) {
	int cnt = 0;
	for (int q = ap[i]; q < ap[i + 1]; q++) {
	    int k = ai[q];
	    if (mark[k] != i) { mark[k] = i; acc[k] = 0.0; list[cnt++] = k; }
	    acc[k] += ax[q];
	}
	if (mark[i] != i) { mark[i] = i; acc[i] = 0.0; list[cnt++] = i; }
	for (int e = rp[i]; e < rp[i + 1]; e++) {
	    int j = rj[e], q0 = rq[e];
	    double wj = nx[q0] * d[j];
	    for (int q = q0; q < np[j + 1]; q++) {
		int k = map[ni[q]];
		if (k < 0) continue;
		if (mark[k] != i) { mark[k] = i; acc[k] = 0.0; list[cnt++] = k; }
		acc[k] -= wj * nx[q];
	    }
	}
	work += (double) cnt * cnt;
	if ((double) (nnz + cnt) > cap_nnz || work > cap_work) { ok = 0; break; }
	/* sorted rows: by a scan of the marks when the column is dense */
	if ((double) cnt * 16.0 > (double) (m - i)) {
	    int t = 0;
	    for (int k = i; k < m; k++) if (mark[k] == i) list[t++] = k;
	} else {
	    qsort(list, (size_t) cnt, sizeof(int), int_cmp);
	}
	if (nnz + cnt > cap) {
	    while (nnz + cnt > cap) cap *= 2;
	    int *oi2 = (int *) realloc(oi, cap * sizeof(int));
	    if (oi2) oi = oi2;
	    double *ox2 = (double *) realloc(ox, cap * sizeof(double));
	    if (ox2) ox = ox2;
	    if (!oi2 || !ox2) {
		free(oi); free(ox); free(rj); free(rq);
		error("cannot allocate the reduced system");
	    }
	}
	for (int t = 0; t < cnt; t++) {
	    oi[nnz] = list[t];
	    ox[nnz++] = acc[list[t]];
	}
	op[i + 1] = (int) nnz;
    }
    free(rj);
    free(rq);
    if (!ok) {
	free(oi);
	free(ox);
	UNPROTECT(1);
	return R_NilValue;
    }
    SEXP i_ = PROTECT(allocVector(INTSXP, nnz)), x_ = PROTECT(allocVector(REALSXP, nnz));
    memcpy(INTEGER(i_), oi, sizeof(int) * nnz);
    memcpy(REAL(x_), ox, sizeof(double) * nnz);
    free(oi);
    free(ox);
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, p_);
    SET_VECTOR_ELT(out, 1, i_);
    SET_VECTOR_ELT(out, 2, x_);
    SET_VECTOR_ELT(out, 3, ScalarReal(work));
    UNPROTECT(4);
    return out;
}

/* Prefetch for a write, where the compiler has it (a hint: no effect on
   the results). */
#if defined(__GNUC__) || defined(__clang__)
#define XF_PREFETCH(p) __builtin_prefetch((p), 1, 3)
#else
#define XF_PREFETCH(p) ((void) 0)
#endif

/* The product with N works on rows that hold x and y of a level side by
   side (w: [x (nc), y (nc)] at y's offset FE_STRIDE / 2), aligned to cache
   lines: the gather of x and the scatter into y of an entry of N then
   touch the same line, one line for up to four columns (64 bytes: two
   vectors of four doubles), instead of one line of x and one of y, far
   apart.  With x and y apart the product missed the cache twice per entry
   once the vectors exceeded it.  Doubles per row: 2, 4, 8 and 8 for one
   to four columns (rows never straddle a line), a multiple of 8 beyond. */
#define FE_STRIDE(NC) ((NC) == 1 ? 2 : (NC) == 2 ? 4 : (NC) <= 4 ? 8 : 8 * ((2 * (NC) + 7) / 8))

/* The rows of the entries FE_AHEAD ahead in N are prefetched: the rows an
   entry reads are at random, so that without it the product waits for
   each in turn.  The distance covers a miss to memory at the pace of the
   loop (a few ns per entry); the time was flat from 16 to 128 entries
   (random matching, 2e7 and 1e8 entries of N, 4e4 and 2e5 levels). */
#define FE_AHEAD 32

/* y = A x for nc interleaved columns, A symmetric given by its lower
   triangle.
   (Instances for one to four columns, where nc is a constant the compiler
   unrolls, and a generic one; as for the product with N, below.) */
#define FE_A_BODY(NC)							\
    memset(y, 0, sizeof(double) * ((size_t) n + 1) * (NC));		\
    for (int j = 0; j < n; j++) {					\
	const double *xj = x + (size_t) j * (NC);			\
	double *yj = y + (size_t) j * (NC);				\
	for (int q = ap[j]; q < ap[j + 1]; q++) {			\
	    int k = ai[q];						\
	    double a = ax[q];						\
	    double *yk = y + (size_t) k * (NC);				\
	    for (int c = 0; c < (NC); c++) yk[c] += a * xj[c];		\
	    if (k != j) {						\
		const double *xk = x + (size_t) k * (NC);		\
		for (int c = 0; c < (NC); c++) yj[c] += a * xk[c];	\
	    }								\
	}								\
    }

#define FE_A_ARGS int n, const int *restrict ap, const int *restrict ai, \
	const double *restrict ax, const double *restrict x, double *restrict y
static void fe_a1(FE_A_ARGS) { FE_A_BODY(1) }
static void fe_a2(FE_A_ARGS) { FE_A_BODY(2) }
static void fe_a3(FE_A_ARGS) { FE_A_BODY(3) }
static void fe_a4(FE_A_ARGS) { FE_A_BODY(4) }
static void fe_an(int nc, FE_A_ARGS) { FE_A_BODY(nc) }

/* The columns j0..j1-1 of N applied to the rows w ([x, y] of each level,
   n + 1 rows of FE_STRIDE doubles aligned to 64 bytes): y -= N_j d_j N_j'x
   for each column j in turn, the rows of N mapped by mp to 0..n-1, or to n
   (a row dropped: x has a zero row n, and row n of y is ignored).  The
   sums are those of the plain loops over x and y, in their order: the
   layout and the prefetch change no result. */
#define FE_N_BODY(NC)							\
    const size_t st = FE_STRIDE(NC), half = st / 2;			\
    const int nnz = np[G];						\
    for (int j = j0; j < j1; j++) {					\
	double sj[4];							\
	double *sv = (NC) <= 4 ? sj : s;				\
	for (int c = 0; c < (NC); c++) sv[c] = 0.0;			\
	int q1 = np[j + 1];						\
	for (int q = np[j]; q < q1; q++) {				\
	    if (q + FE_AHEAD < nnz) {					\
		const char *pf = (const char *) (w + (size_t) mp[ni[q + FE_AHEAD]] * st); \
		for (size_t l = 0; l < st * sizeof(double); l += 64) XF_PREFETCH(pf + l); \
	    }								\
	    const double *xk = w + (size_t) mp[ni[q]] * st;		\
	    double v = nx[q];						\
	    for (int c = 0; c < (NC); c++) sv[c] += v * xk[c];		\
	}								\
	for (int c = 0; c < (NC); c++) sv[c] *= d[j];			\
	for (int q = np[j]; q < q1; q++) {				\
	    double *yk = w + (size_t) mp[ni[q]] * st + half;		\
	    double v = nx[q];						\
	    for (int c = 0; c < (NC); c++) yk[c] -= v * sv[c];		\
	}								\
    }

#define FE_N_ARGS int G, const int *restrict np, const int *restrict ni,	\
	const int *restrict mp, const double *restrict nx,		\
	const double *restrict d, int j0, int j1, double *restrict w,	\
	double *restrict s
static void fe_n1(FE_N_ARGS) { FE_N_BODY(1) }
static void fe_n2(FE_N_ARGS) { FE_N_BODY(2) }
static void fe_n3(FE_N_ARGS) { FE_N_BODY(3) }
static void fe_n4(FE_N_ARGS) { FE_N_BODY(4) }
static void fe_nn(int nc, FE_N_ARGS) { FE_N_BODY(nc) }

static void fe_n(int nc, int G, const int *np, const int *ni, const int *mp, const double *nx,
		 const double *d, int j0, int j1, double *w, double *s)
{
    switch (nc) {
    case 1: fe_n1(G, np, ni, mp, nx, d, j0, j1, w, s); break;
    case 2: fe_n2(G, np, ni, mp, nx, d, j0, j1, w, s); break;
    case 3: fe_n3(G, np, ni, mp, nx, d, j0, j1, w, s); break;
    case 4: fe_n4(G, np, ni, mp, nx, d, j0, j1, w, s); break;
    default: fe_nn(nc, G, np, ni, mp, nx, d, j0, j1, w, s);
    }
}

/* The rows w of the product with N from x (n + 1 rows) and y (n rows; NULL:
   zero), and y back from them. */
static void fe_rows_in(int nc, int n, const double *restrict x, const double *restrict y,
		       double *restrict w)
{
    const size_t st = FE_STRIDE(nc), half = st / 2;
    for (int k = 0; k <= n; k++) {
	double *wk = w + (size_t) k * st;
	for (int c = 0; c < nc; c++) {
	    wk[c] = x[(size_t) k * nc + c];
	    wk[half + c] = y && k < n ? y[(size_t) k * nc + c] : 0.0;
	}
    }
}

static void fe_rows_out(int nc, int n, const double *restrict w, double *restrict y)
{
    const size_t st = FE_STRIDE(nc), half = st / 2;
    for (int k = 0; k < n; k++) {
	const double *wk = w + (size_t) k * st + half;
	for (int c = 0; c < nc; c++) y[(size_t) k * nc + c] = wk[c];
    }
}

/* y = R x for nc interleaved columns on one thread: R = A (lower triangle)
   - N diag(d) N' (np NULL: R = A).  w: the rows of the product with N. */
static void fe_op(int n, int nc, const int *ap, const int *ai, const double *ax,
		  int G, const int *np, const int *ni, const int *mp, const double *nx,
		  const double *d, const double *x, double *y, double *s, double *w)
{
    switch (nc) {
    case 1: fe_a1(n, ap, ai, ax, x, y); break;
    case 2: fe_a2(n, ap, ai, ax, x, y); break;
    case 3: fe_a3(n, ap, ai, ax, x, y); break;
    case 4: fe_a4(n, ap, ai, ax, x, y); break;
    default: fe_an(nc, n, ap, ai, ax, x, y);
    }
    if (np == NULL) return;
    fe_rows_in(nc, n, x, y, w);
    fe_n(nc, G, np, ni, mp, nx, d, 0, G, w, s);
    fe_rows_out(nc, n, w, y);
}

/* ------------------------------------------------------------------------
   xf_fe_pcg() on T > 1 threads.

   Products y = R x.  A as its full symmetric pattern in compressed rows
   (fp, fi, fx: row k lists (j, a) for each entry a at (k, j) or (j, k) of
   the triangle given): each row of A x is computed by one thread.  N by
   its columns, as on one thread (fe_n()): the columns are split into T
   parts balanced by nonzeros, and part t is applied to rows of its own
   (wt[t]: x, and y from zero), so that no two threads write the same row;
   then y = A x + y_0 + ... + y_{T-1}, the parts added in order.  The
   result is the same for a given T (the parts depend on N and T only),
   and differs by rounding from one T to another, as the sums below.
   (N by rows of R, each row computed by one thread from s = d N'x, read
   s at random over the columns of N: on 2 threads the product took longer
   than on one, and it needed a copy of N by rows, 12 bytes per entry.)

   Sums over the n rows (p'Rp, ||r||, ||x||, r'z): the rows split into T
   chunks by xf_chunk_start() (boundaries from n and T only), one partial
   sum per chunk and column, the partial sums added in chunk order: the
   same for a given T.

   Updates of vectors are elementwise: the same for any T.

   The IC(0) solves stay on one thread (triangular solves).  No R API
   inside the parallel regions; everything is allocated before.
   ------------------------------------------------------------------------ */
typedef struct {
    int n, nc, G, T;
    const int *fp, *fi;
    const double *fx;
    const int *np, *ni, *mp;	/* np NULL without N */
    const double *nx, *d;
    double **wt;		/* per part: the rows of the product with N */
    double *s;			/* per part: the sums of a column (nc > 4) */
    size_t sstride;
    const int *rb, *gb;		/* T + 1 bounds: rows of R, columns of N */
} pcg_op;

/* bounds b[0..T] (nondecreasing, b[0] = 0, b[T] = len) of T parts of
   `len` units balanced by the cost of unit u, 1 + cnt1[u + 1] - cnt1[u] +
   cnt2[u + 1] - cnt2[u] (cnt1, cnt2: cumulative counts, or NULL) */
static int *pcg_bounds(int len, int T, const int *cnt1, const int *cnt2)
{
    int *b = (int *) R_alloc((size_t) T + 1, sizeof(int));
    double total = (double) len;
    if (cnt1) total += (double) cnt1[len] - cnt1[0];
    if (cnt2) total += (double) cnt2[len] - cnt2[0];
    double cum = 0.0;
    int t = 1;
    b[0] = 0;
    for (int u = 0; u < len && t < T; u++) {
	while (t < T && cum >= total * t / T) b[t++] = u;
	cum += 1.0;
	if (cnt1) cum += (double) cnt1[u + 1] - cnt1[u];
	if (cnt2) cum += (double) cnt2[u + 1] - cnt2[u];
    }
    while (t < T) b[t++] = len;
    b[T] = len;
    return b;
}

/* (nc: the columns of the largest block, for the work space) */
static void pcg_op_build(pcg_op *P, int n, int nc, int T, const int *ap, const int *ai,
			 const double *ax, int G, const int *np, const int *ni, const int *mp,
			 const double *nx, const double *d)
{
    P->n = n;
    P->nc = nc;
    P->T = T;
    P->G = np ? G : 0;
    P->np = np;
    P->ni = ni;
    P->mp = mp;
    P->nx = nx;
    P->d = d;
    /* full A by rows */
    int *fp = (int *) R_alloc((size_t) n + 1, sizeof(int));
    int *fill = (int *) R_alloc((size_t) n + 1, sizeof(int));
    for (int k = 0; k <= n; k++) fp[k] = 0;
    for (int j = 0; j < n; j++)
	for (int q = ap[j]; q < ap[j + 1]; q++) {
	    int k = ai[q];
	    fp[k + 1]++;
	    if (k != j) fp[j + 1]++;
	}
    for (int k = 0; k < n; k++) fp[k + 1] += fp[k];
    int *fi = (int *) R_alloc((size_t) fp[n] + 1, sizeof(int));
    double *fx = (double *) R_alloc((size_t) fp[n] + 1, sizeof(double));
    memcpy(fill, fp, sizeof(int) * (size_t) n);
    for (int j = 0; j < n; j++)
	for (int q = ap[j]; q < ap[j + 1]; q++) {
	    int k = ai[q], t = fill[k]++;
	    fi[t] = j;
	    fx[t] = ax[q];
	    if (k != j) {
		t = fill[j]++;
		fi[t] = k;
		fx[t] = ax[q];
	    }
	}
    P->fp = fp;
    P->fi = fi;
    P->fx = fx;
    P->rb = pcg_bounds(n, T, fp, NULL);
    /* N by columns: the parts, and their rows (aligned to cache lines) */
    P->wt = NULL;
    P->s = NULL;
    P->gb = NULL;
    P->sstride = 0;
    if (P->G > 0) {
	size_t wlen = ((size_t) n + 1) * FE_STRIDE(nc);
	P->wt = (double **) R_alloc((size_t) T, sizeof(double *));
	for (int t = 0; t < T; t++)
	    P->wt[t] = (double *) (((uintptr_t) R_alloc(wlen + 8, sizeof(double)) + 63) & ~(uintptr_t) 63);
	P->sstride = (((size_t) nc + 7) / 8) * 8 + 8;
	P->s = (double *) R_alloc(P->sstride * T, sizeof(double));
	P->gb = pcg_bounds(G, T, np, NULL);
    }
}

/* rows k0..k1-1 of y = A x */
static inline void pcg_rows(const pcg_op *P, int NC, const double *restrict x, double *restrict y,
			    int k0, int k1)
{
    const int *fp = P->fp, *fi = P->fi;
    const double *fx = P->fx;
    for (int k = k0; k < k1; k++) {
	double *yk = y + (size_t) k * NC;
	for (int c = 0; c < NC; c++) yk[c] = 0.0;
	for (int t = fp[k]; t < fp[k + 1]; t++) {
	    const double *xj = x + (size_t) fi[t] * NC;
	    double a = fx[t];
	    for (int c = 0; c < NC; c++) yk[c] += a * xj[c];
	}
    }
}

/* (instances where the column count is a constant the compiler unrolls) */
static void pcg_rows_nc(const pcg_op *P, const double *x, double *y, int k0, int k1)
{
    switch (P->nc) {
    case 1: pcg_rows(P, 1, x, y, k0, k1); break;
    case 2: pcg_rows(P, 2, x, y, k0, k1); break;
    case 3: pcg_rows(P, 3, x, y, k0, k1); break;
    case 4: pcg_rows(P, 4, x, y, k0, k1); break;
    default: pcg_rows(P, P->nc, x, y, k0, k1);
    }
}

/* y = R x on T threads (x: n + 1 rows, row n zero; row n of y set to
   zero).  The parts are loop iterations, not thread ids: the result is
   the same when OpenMP gives fewer threads than T. */
static void pcg_apply(const pcg_op *P, const double *x, double *y)
{
    int T = P->T, hasN = P->G > 0, n = P->n, nc = P->nc;
    const size_t st = FE_STRIDE(nc), half = st / 2;
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
	for (int t = 0; t < T; t++) pcg_rows_nc(P, x, y, P->rb[t], P->rb[t + 1]);
	if (hasN) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
	    for (int t = 0; t < T; t++) {
		fe_rows_in(nc, n, x, NULL, P->wt[t]);
		fe_n(nc, P->G, P->np, P->ni, P->mp, P->nx, P->d, P->gb[t], P->gb[t + 1], P->wt[t],
		     P->s + P->sstride * t);
	    }
	    /* (the implicit barriers: A x and every part complete before
	       they are added) */
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
	    for (int t = 0; t < T; t++) {
		R_xlen_t k0 = xf_chunk_start(n, T, t, 1), k1 = xf_chunk_start(n, T, t + 1, 1);
		for (R_xlen_t k = k0; k < k1; k++)
		    for (int c = 0; c < nc; c++) {
			double v = y[(size_t) k * nc + c];
			for (int u = 0; u < T; u++) v += P->wt[u][(size_t) k * st + half + c];
			y[(size_t) k * nc + c] = v;
		    }
	    }
	}
    }
    for (int c = 0; c < nc; c++) y[(size_t) n * nc + c] = 0.0;
}

/* out[c] = sum_k a[k, c] b[k, c] (interleaved, n rows) by T chunks, the
   partial sums (at acc + t * stride) added in chunk order; with dg, also
   out2[c] = sum_k dg[k] a[k, c]^2 */
static void pcg_dot(int n, int nc, int T, const double *a, const double *b, const double *dg,
		    double *acc, size_t stride, double *out, double *out2)
{
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
    for (int t = 0; t < T; t++) {
	double *at = acc + (size_t) t * stride;
	for (int c = 0; c < 2 * nc; c++) at[c] = 0.0;
	R_xlen_t k0 = xf_chunk_start(n, T, t, 1), k1 = xf_chunk_start(n, T, t + 1, 1);
	for (R_xlen_t k = k0; k < k1; k++) {
	    const double *ak = a + (size_t) k * nc, *bk = b + (size_t) k * nc;
	    for (int c = 0; c < nc; c++) at[c] += ak[c] * bk[c];
	    if (dg) for (int c = 0; c < nc; c++) at[nc + c] += dg[k] * ak[c] * ak[c];
	}
    }
    for (int c = 0; c < nc; c++) {
	double v = acc[c], v2 = acc[nc + c];
	for (int t = 1; t < T; t++) {
	    v += acc[(size_t) t * stride + c];
	    v2 += acc[(size_t) t * stride + nc + c];
	}
	out[c] = v;
	if (dg) out2[c] = v2;
    }
}

/* Threads for the products and sums of xf_fe_pcg(): one for small systems
   (fewer than 2 x 4096 rows, or fewer than XF_RED_MIN_WORK multiply-adds
   per thread and iteration).  requested < 0: -requested threads whatever
   the size (for the tests). */
static int pcg_threads(int requested, int n, int nc, double nnzA, double nnzN)
{
    if (requested == NA_INTEGER || n < 2) return 1;
    /* the full pattern of A must fit int offsets */
    if (2.0 * nnzA >= (double) INT_MAX) return 1;
    if (requested < 0) {
	int T = -requested;
	return T < n ? T : n;
    }
    double work = (double) nc * (2.0 * nnzA + 2.0 * nnzN + 8.0 * n);
    int T = xf_worker_count(requested, n / 4096);
    while (T > 1 && work < XF_RED_MIN_WORK * T) T--;
    return T;
}

/* What the recursions of the blocks of columns of xf_fe_pcg() share: the
   system, the preconditioner, the settings, the threaded operator and the
   work arrays (sized for the largest block). */
typedef struct {
    int n, G, use_ic, maxit, T;
    const int *ap, *ai, *np, *ni, *mp, *lp, *li;
    const double *ax, *nx, *d, *lx, *dinv, *dg;	/* dg: the diagonal of R, dinv its inverse */
    double tol, bmin, dmax, null_tol;
    const pcg_op *P;
    double *x, *r, *z, *pv, *Ap, *w, *s, *bn, *rz, *res, *alpha, *beta, *acc, *pap, *pdp, *rr, *xx, *rzn;
    double *t1, *t2;		/* two vectors of n, for pcg_deflate() */
    int *done, *its, *fresh;
    size_t stride;
    int ndefl;			/* null directions removed */
} pcg_sys;

/* The search direction p of column c (of nc, interleaved) is a null
   direction of R.  With M the preconditioner (L L', or the diagonal of R)
   and p along the part of the preconditioned residual in the null space,
   r - M p (p'r) / (p'M p) is orthogonal to the null space of R, whatever
   its dimension: the residual of a system with a solution.  x loses its
   part along p, x - b p with b = (p'M x) / (p'M p): what the steps so far
   added of it, by which x had grown; the residual follows (+ b R p: R p
   is small, b is not).  Returns 0 when p'M p is not a positive number
   (nothing removed). */
static int pcg_deflate(pcg_sys *S, int nc, int c)
{
    const int n = S->n;
    const double *pv = S->pv, *Ap = S->Ap;
    double *x = S->x, *r = S->r, *y = S->t1, *Mp = S->t2;
    double pMp = 0.0, pr = 0.0, Mpx = 0.0;
    if (S->use_ic) {
	/* M p = L (L'p) */
	const int *cp = S->lp, *ri = S->li;
	const double *L = S->lx;
	for (int k = 0; k < n; k++) {
	    double v = 0.0;
	    for (int q = cp[k]; q < cp[k + 1]; q++) v += L[q] * pv[(size_t) ri[q] * nc + c];
	    y[k] = v;
	    Mp[k] = 0.0;
	}
	for (int k = 0; k < n; k++)
	    for (int q = cp[k]; q < cp[k + 1]; q++) Mp[ri[q]] += L[q] * y[k];
    } else {
	for (int k = 0; k < n; k++) Mp[k] = S->dg[k] * pv[(size_t) k * nc + c];
    }
    for (int k = 0; k < n; k++) {
	size_t i = (size_t) k * nc + c;
	pMp += pv[i] * Mp[k];
	pr += pv[i] * r[i];
	Mpx += Mp[k] * x[i];
    }
    if (!(pMp > 0.0) || !R_FINITE(pMp)) return 0;
    double a = pr / pMp, b = Mpx / pMp;
    for (int k = 0; k < n; k++) {
	size_t i = (size_t) k * nc + c;
	r[i] += b * Ap[i] - a * Mp[k];
	x[i] -= b * pv[i];
    }
    S->ndefl++;
    return 1;
}

/* The recursions of one block of nc columns: B and X are n x nc, by
   column.  Raises *itmax and *resmax to the block's largest number of
   iterations and backward error (*resmax: NaN once a backward error is
   not a number). */
static void pcg_block(pcg_sys *S, int nc, const double *B, double *X, int *itmax, double *resmax)
{
    const int n = S->n, G = S->G, use_ic = S->use_ic, maxit = S->maxit, T = S->T;
    const int *ap = S->ap, *ai = S->ai, *np = S->np, *ni = S->ni, *mp = S->mp;
    const int *lp = S->lp, *li = S->li;
    const double *ax = S->ax, *nx = S->nx, *d = S->d, *lx = S->lx, *dinv = S->dinv, *dg = S->dg;
    const double tol = S->tol, bmin = S->bmin, dmax = S->dmax, null_tol = S->null_tol;
    double *x = S->x, *r = S->r, *z = S->z, *pv = S->pv, *Ap = S->Ap, *w = S->w, *s = S->s;
    double *bn = S->bn, *rz = S->rz, *res = S->res, *alpha = S->alpha, *beta = S->beta;
    double *acc = S->acc, *pap = S->pap, *pdp = S->pdp, *rr = S->rr, *xx = S->xx, *rzn = S->rzn;
    int *done = S->done, *its = S->its, *fresh = S->fresh;
    const size_t stride = S->stride;
    /* vectors of n + 1 rows: row n (zero) stands for the rows dropped */
    size_t nn = (size_t) n * nc, len = ((size_t) n + 1) * nc;
    memset(x, 0, sizeof(double) * len);
    memset(r, 0, sizeof(double) * len);
    memset(z, 0, sizeof(double) * len);
    memset(pv, 0, sizeof(double) * len);
    pcg_op P;
    memset(&P, 0, sizeof(P));
    if (T > 1) {
	P = *S->P;
	P.nc = nc;
    }
    /* interleaved copies: x[k * nc + c] */
    for (int c = 0; c < nc; c++) {
	const double *b = B + (size_t) n * c;
	double t = 0.0;
	for (int k = 0; k < n; k++) t += b[k] * b[k];
	bn[c] = sqrt(t);
	/* (x starts from zero: r = b) */
	for (int k = 0; k < n; k++) r[(size_t) k * nc + c] = b[k];
	its[c] = 0;
    }
    /* normwise backward error of column c: ||r|| / (max(diag R) ||x|| +
       max(||b||, bmin)), max(diag R) standing for ||R|| (a lower bound);
       bmin: a floor for right-hand sides at rounding level (such as those
       of a refinement step), relative to which tol is meaningless */
    #define BACKERR(c) do { \
	double rr_ = 0.0, xx_ = 0.0; \
	for (int k = 0; k < n; k++) { \
	    double rk_ = r[(size_t) k * nc + (c)], xk_ = x[(size_t) k * nc + (c)]; \
	    rr_ += rk_ * rk_; xx_ += xk_ * xk_; \
	} \
	res[c] = sqrt(rr_) / (dmax * sqrt(xx_) + (bn[c] > bmin ? bn[c] : bmin)); \
    } while (0)
    for (int c = 0; c < nc; c++) {
	if (bn[c] == 0.0) {
	    /* zero right-hand side: zero solution */
	    res[c] = 0.0;
	} else {
	    BACKERR(c);
	}
	done[c] = res[c] <= tol;
    }
    #define PRECOND() do { \
	if (use_ic) { memcpy(z, r, sizeof(double) * nn); ic_solve(n, nc, lp, li, lx, z); } \
	else for (int k = 0; k < n; k++) for (int c = 0; c < nc; c++) \
	    z[(size_t) k * nc + c] = dinv[k] * r[(size_t) k * nc + c]; \
    } while (0)
    PRECOND();
    memcpy(pv, z, sizeof(double) * nn);
    for (int c = 0; c < nc; c++) {
	rz[c] = 0.0;
	for (int k = 0; k < n; k++) rz[c] += r[(size_t) k * nc + c] * z[(size_t) k * nc + c];
    }
    int it = 0;
    if (T > 1) {
	for (;;) {
	    int active = 0;
	    for (int c = 0; c < nc; c++) active += !done[c];
	    if (!active || it >= maxit) break;
	    it++;
	    pcg_apply(&P, pv, Ap);
	    pcg_dot(n, nc, T, pv, Ap, dg, acc, stride, pap, pdp);
	    for (int c = 0; c < nc; c++) {
		alpha[c] = 0.0;
		fresh[c] = 0;
		if (done[c]) continue;
		if (!(pap[c] > null_tol * pdp[c])) {
		    /* a null direction: as below */
		    if (pcg_deflate(S, nc, c)) fresh[c] = 1;
		    else { done[c] = 1; res[c] = R_NaN; }
		    continue;
		}
		alpha[c] = rz[c] / pap[c];
		its[c] = it;
	    }
	    /* x += alpha p, r -= alpha Rp with the sums of r^2 and x^2 (and,
	       Jacobi, z = diag(R)^-1 r with the sums of r z), by chunks */
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
	    for (int t = 0; t < T; t++) {
		double *a_rr = acc + (size_t) t * stride, *a_xx = a_rr + nc, *a_rz = a_xx + nc;
		for (int c = 0; c < 3 * nc; c++) a_rr[c] = 0.0;
		R_xlen_t k0 = xf_chunk_start(n, T, t, 1), k1 = xf_chunk_start(n, T, t + 1, 1);
		for (R_xlen_t k = k0; k < k1; k++) {
		    double dk = dinv[k];
		    for (int c = 0; c < nc; c++) {
			size_t i = (size_t) k * nc + c;
			x[i] += alpha[c] * pv[i];
			r[i] -= alpha[c] * Ap[i];
			a_rr[c] += r[i] * r[i];
			a_xx[c] += x[i] * x[i];
			if (!use_ic) {
			    z[i] = dk * r[i];
			    a_rz[c] += r[i] * z[i];
			}
		    }
		}
	    }
	    for (int c = 0; c < nc; c++) {
		double vr = acc[c], vx = acc[nc + c], vz = acc[2 * nc + c];
		for (int t = 1; t < T; t++) {
		    const double *at = acc + (size_t) t * stride;
		    vr += at[c];
		    vx += at[nc + c];
		    vz += at[2 * nc + c];
		}
		rr[c] = vr;
		xx[c] = vx;
		rzn[c] = vz;
	    }
	    for (int c = 0; c < nc; c++) {
		if (done[c]) continue;
		res[c] = sqrt(rr[c]) / (dmax * sqrt(xx[c]) + (bn[c] > bmin ? bn[c] : bmin));
		if (res[c] <= tol) done[c] = 1;
	    }
	    if (use_ic) {
		memcpy(z, r, sizeof(double) * nn);
		ic_solve(n, nc, lp, li, lx, z);
		pcg_dot(n, nc, T, r, z, NULL, acc, stride, rzn, NULL);
	    }
	    for (int c = 0; c < nc; c++) {
		beta[c] = 0.0;
		if (done[c]) continue;
		/* (after a null direction: p = z) */
		if (!fresh[c]) beta[c] = rzn[c] / rz[c];
		rz[c] = rzn[c];
	    }
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
	    for (int k = 0; k < n; k++)
		for (int c = 0; c < nc; c++) {
		    size_t i = (size_t) k * nc + c;
		    pv[i] = done[c] ? 0.0 : z[i] + beta[c] * pv[i];
		}
	    if ((it & 63) == 0) R_CheckUserInterrupt();
	}
    }
    else for (;;) {
	int active = 0;
	for (int c = 0; c < nc; c++) active += !done[c];
	if (!active || it >= maxit) break;
	it++;
	fe_op(n, nc, ap, ai, ax, G, np, ni, mp, nx, d, pv, Ap, s, w);
	for (int c = 0; c < nc; c++) {
	    alpha[c] = 0.0;
	    fresh[c] = 0;
	    if (done[c]) continue;
	    double pap = 0.0, pdp = 0.0;
	    for (int k = 0; k < n; k++) {
		double pk = pv[(size_t) k * nc + c];
		pap += pk * Ap[(size_t) k * nc + c];
		pdp += dg[k] * pk * pk;
	    }
	    if (!(pap > null_tol * pdp)) {
		/* p'Rp at the rounding level of p'Dp: R is singular and p is
		   a null vector.  No step along it: the residual is made that
		   of a system with a solution, and the recursion restarts from
		   it (a column that cannot be: never converged) */
		if (pcg_deflate(S, nc, c)) fresh[c] = 1;
		else { done[c] = 1; res[c] = R_NaN; }
		continue;
	    }
	    alpha[c] = rz[c] / pap;
	    its[c] = it;
	}
	for (int k = 0; k < n; k++)
	    for (int c = 0; c < nc; c++) {
		size_t t = (size_t) k * nc + c;
		x[t] += alpha[c] * pv[t];
		r[t] -= alpha[c] * Ap[t];
	    }
	for (int c = 0; c < nc; c++) {
	    if (done[c]) continue;
	    BACKERR(c);
	    if (res[c] <= tol) done[c] = 1;
	}
	PRECOND();
	for (int c = 0; c < nc; c++) {
	    beta[c] = 0.0;
	    if (done[c]) continue;
	    double t = 0.0;
	    for (int k = 0; k < n; k++) t += r[(size_t) k * nc + c] * z[(size_t) k * nc + c];
	    /* (after a null direction: p = z) */
	    if (!fresh[c]) beta[c] = t / rz[c];
	    rz[c] = t;
	}
	for (int k = 0; k < n; k++)
	    for (int c = 0; c < nc; c++) {
		size_t t = (size_t) k * nc + c;
		pv[t] = done[c] ? 0.0 : z[t] + beta[c] * pv[t];
	    }
	if ((it & 63) == 0) R_CheckUserInterrupt();
    }
    #undef PRECOND
    #undef BACKERR
    for (int c = 0; c < nc; c++) {
	for (int k = 0; k < n; k++) X[(size_t) n * c + k] = x[(size_t) k * nc + c];
	if (its[c] > *itmax) *itmax = its[c];
	/* (a backward error that is not a number stays: never converged) */
	if (!(res[c] <= *resmax)) *resmax = res[c];
    }
}

/* (block: the columns of B advance in blocks of that many columns, each
   column with its own recursion: the results do not depend on it.) */
SEXP xf_fe_pcg(SEXP ap_, SEXP ai_, SEXP ax_, SEXP np_, SEXP ni_, SEXP nx_, SEXP map_, SEXP d_,
	       SEXP diag_, SEXP lp_, SEXP li_, SEXP lx_, SEXP B_, SEXP bmin_, SEXP tol_, SEXP null_tol_,
	       SEXP maxit_, SEXP nthreads_, SEXP block_)
{
    int n = nrows(B_), ncols_B = ncols(B_);
    int block = asInteger(block_);
    if (block == NA_INTEGER || block < 1) error("internal error: block must be a positive count");
    /* the columns of the largest block */
    int nc = block < ncols_B ? block : ncols_B;
    if (nc < 1) nc = 1;
    pcg_sys S;
    memset(&S, 0, sizeof(S));
    const int *ap = INTEGER(ap_), *ai = INTEGER(ai_);
    const double *ax = REAL(ax_);
    int mf = !isNull(np_);
    int G = mf ? length(np_) - 1 : 0;
    const int *np = mf ? INTEGER(np_) : NULL, *ni = mf ? INTEGER(ni_) : NULL;
    const double *nx = mf ? REAL(nx_) : NULL, *d = mf ? REAL(d_) : NULL;
    int use_ic = !isNull(lx_);
    S.n = n;
    S.G = G;
    S.use_ic = use_ic;
    S.ap = ap;
    S.ai = ai;
    S.ax = ax;
    S.np = np;
    S.ni = ni;
    S.nx = nx;
    S.d = d;
    S.lp = use_ic ? INTEGER(lp_) : NULL;
    S.li = use_ic ? INTEGER(li_) : NULL;
    S.lx = use_ic ? REAL(lx_) : NULL;
    S.tol = asReal(tol_);
    S.null_tol = asReal(null_tol_);
    S.bmin = asReal(bmin_);
    S.maxit = asInteger(maxit_);
    SEXP X_ = PROTECT(allocMatrix(REALSXP, n, ncols_B));
    /* the rows of N: their index among the n levels, or n (dropped) */
    int *mp = NULL;
    if (mf) {
	int nr = length(map_);
	mp = (int *) R_alloc((size_t) nr + 1, sizeof(int));
	for (int k = 0; k < nr; k++) mp[k] = INTEGER(map_)[k] < 0 ? n : INTEGER(map_)[k];
    }
    S.mp = mp;
    size_t len = ((size_t) n + 1) * nc;
    S.x = (double *) R_alloc(len, sizeof(double));
    S.r = (double *) R_alloc(len, sizeof(double));
    S.z = (double *) R_alloc(len, sizeof(double));
    S.pv = (double *) R_alloc(len, sizeof(double));
    S.Ap = (double *) R_alloc(len, sizeof(double));
    S.s = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.bn = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.rz = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.res = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.alpha = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.beta = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.done = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    S.its = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    S.fresh = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    S.pdp = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    S.t1 = (double *) R_alloc((size_t) n + 1, sizeof(double));
    S.t2 = (double *) R_alloc((size_t) n + 1, sizeof(double));
    /* the diagonal of R (dg), for the Jacobi preconditioner (dinv) and the
       curvature of a search direction: given (diag_: that of xf_fe_scan(),
       the same sums), or computed here, with a pass over N when R is not
       formed */
    double *dinv = (double *) R_alloc((size_t) n + 1, sizeof(double));
    double *dg = (double *) R_alloc((size_t) n + 1, sizeof(double));
    double dmax = 0.0;
    if (!isNull(diag_)) {
	if (length(diag_) != n) error("internal error: the diagonal of the reduced system");
	memcpy(dinv, REAL(diag_), sizeof(double) * (size_t) n);
    } else {
	for (int j = 0; j < n; j++) {
	    dinv[j] = 0.0;
	    for (int q = ap[j]; q < ap[j + 1]; q++) if (ai[q] == j) dinv[j] += ax[q];
	}
	if (mf)
	    for (int j = 0; j < G; j++)
		for (int q = np[j]; q < np[j + 1]; q++) dinv[mp[ni[q]]] -= nx[q] * nx[q] * d[j];
    }
    for (int j = 0; j < n; j++) {
	if (dinv[j] > dmax) dmax = dinv[j];
	dg[j] = dinv[j] > 0.0 ? dinv[j] : 1.0;
	dinv[j] = 1.0 / dg[j];
    }
    S.dinv = dinv;
    S.dg = dg;
    S.dmax = dmax;
    /* T > 1: the products, sums and updates of the recursions on T threads
       (pcg_op, built once for all the blocks); T = 1: the single-threaded
       code.  (The threads are chosen for the work of all the columns: the
       same for any block size, so that the results do not depend on it.) */
    int T = pcg_threads(asInteger(nthreads_), n, ncols_B, (double) ap[n], mf ? (double) np[G] : 0.0);
    S.T = T;
    pcg_op P;
    memset(&P, 0, sizeof(P));
    S.P = &P;
    if (T > 1) {
	pcg_op_build(&P, n, nc, T, ap, ai, ax, G, np, ni, mp, nx, d);
	/* per chunk: 3 nc partial sums, padded to 64 bytes (no false sharing) */
	S.stride = ((3 * (size_t) nc + 7) / 8) * 8;
	S.acc = (double *) R_alloc(S.stride * T, sizeof(double));
	S.pap = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	S.rr = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	S.xx = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	S.rzn = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    }
    /* the rows of the product with N on one thread (fe_op()), aligned to
       cache lines */
    if (mf && T == 1) {
	size_t wlen = ((size_t) n + 1) * FE_STRIDE(nc);
	S.w = (double *) (((uintptr_t) R_alloc(wlen + 8, sizeof(double)) + 63) & ~(uintptr_t) 63);
    }
    int itmax = 0;
    double resmax = 0.0;
    for (int c0 = 0; c0 < ncols_B; c0 += block) {
	int ncb = ncols_B - c0 < block ? ncols_B - c0 : block;
	pcg_block(&S, ncb, REAL(B_) + (size_t) n * c0, REAL(X_) + (size_t) n * c0, &itmax, &resmax);
    }
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, X_);
    SET_VECTOR_ELT(out, 1, ScalarInteger(itmax));
    SET_VECTOR_ELT(out, 2, ScalarReal(resmax));
    SET_VECTOR_ELT(out, 3, ScalarInteger(S.ndefl));
    UNPROTECT(2);
    return out;
}
