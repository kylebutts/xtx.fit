/*
 *  xtx.fit: the solver of the reduced system of fixed effects (R/absorb.R).
 *
 *  xf_fe_components(): connected components of the bipartite graph whose
 *                      edges are the (a, b) pairs of a crosstab;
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

static int uf_find(int *parent, int x)
{
    while (parent[x] != x) {
	parent[x] = parent[parent[x]];
	x = parent[x];
    }
    return x;
}

/* Components of the bipartite graph with edges (i[e], j[e]) (0-based, i in
   0..Ga-1, j in 0..Gb-1): the 1-based component of each b level, numbered
   in order of first appearance among the b levels. */
SEXP xf_fe_components(SEXP i_, SEXP j_, SEXP Ga_, SEXP Gb_)
{
    R_xlen_t ne = XLENGTH(i_);
    int Ga = asInteger(Ga_), Gb = asInteger(Gb_);
    const int *ii = INTEGER(i_), *jj = INTEGER(j_);
    int N = Ga + Gb;
    int *parent = (int *) R_alloc((size_t)N, sizeof(int));
    for (int v = 0; v < N; v++) parent[v] = v;
    for (R_xlen_t e = 0; e < ne; e++) {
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
   at rows k >= i, which costs sum_j c_j (c_j + 1) / 2 for c_j the nonzeros
   of column j.  Gives up (returns NULL) as soon as the lower triangle has
   more than cap_nnz nonzeros or the sum of the squared column counts (the
   cost of IC(0) of R) exceeds cap_work: R is then applied without being
   formed (xf_fe_pcg() with N).

   xf_fe_pcg(): conjugate gradients for R X = B, one recursion per column
   of B (all columns advance together and share each product with R), R
   symmetric positive (semi)definite: R = A (lower triangle in compressed
   columns) or, when N is given, R = A - N diag(d) N' applied without
   forming it (two passes over N per product; map: the 0-based index in R
   of each row of N, or -1 for a row dropped).  Preconditioned by L L'
   (IC(0) factor of R or of a block diagonal of it) or by the diagonal of R
   when L is NULL.  X0: a starting value (n x m) or NULL (zero; also for
   the columns where X0 is worse than zero).  Stops
   when every column's normwise backward error ||B - R X|| / (||R|| ||X||
   + ||B||) is below tol, with max(diag R) for ||R||: the relative
   residual ||B - R X|| / ||B|| cannot go below rounding times ||R|| ||X||
   / ||B||, large when R is ill conditioned (on such systems the recursion
   then drifts and stalls).  Returns list(X, iterations (the largest over
   columns), max backward error, and NULL or, when the recursion of a
   column broke down (p'Rp <= 0: R singular, the FE collinear beyond the
   references removed), its direction p, close to a null vector of R).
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

SEXP xf_fe_schur(SEXP ap_, SEXP ai_, SEXP ax_, SEXP np_, SEXP ni_, SEXP nx_, SEXP map_,
		 SEXP d_, SEXP cap_nnz_, SEXP cap_work_)
{
    int m = length(ap_) - 1, G = length(np_) - 1;
    const int *ap = INTEGER(ap_), *ai = INTEGER(ai_), *np = INTEGER(np_), *ni = INTEGER(ni_);
    const int *map = INTEGER(map_);
    const double *ax = REAL(ax_), *nx = REAL(nx_), *d = REAL(d_);
    double cap_nnz = asReal(cap_nnz_), cap_work = asReal(cap_work_);
    int nnzN = np[G];
    /* the rows of N kept: for each entry, its column and its position in N
       (malloc: no pressure on R's garbage collector) */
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
    int *mark = (int *) R_alloc((size_t) m + 1, sizeof(int));
    int *list = (int *) R_alloc((size_t) m + 1, sizeof(int));
    double *acc = (double *) R_alloc((size_t) m + 1, sizeof(double));
    for (int k = 0; k < m; k++) mark[k] = -1;
    double work = 0.0;
    int ok = 1;
    /* a probe first: the counts of 64 evenly spaced columns estimate the
       nonzeros and the work; give up at once when either is four times
       its cap (the exact checks below stay) */
    int ns = m < 64 ? m : 64;
    if (R_FINITE(cap_work) || R_FINITE(cap_nnz)) {
	double ew = 0.0, en = 0.0;
	for (int t = 0; t < ns; t++) {
	    int i = (int) (((double) t + 0.5) * m / ns), tag = -2 - t, cnt = 0;
	    for (int q = ap[i]; q < ap[i + 1]; q++)
		if (mark[ai[q]] != tag) { mark[ai[q]] = tag; cnt++; }
	    if (mark[i] != tag) { mark[i] = tag; cnt++; }
	    for (int e = rp[i]; e < rp[i + 1]; e++) {
		int j = rj[e];
		for (int q = rq[e]; q < np[j + 1]; q++) {
		    int k = map[ni[q]];
		    if (k >= 0 && mark[k] != tag) { mark[k] = tag; cnt++; }
		}
	    }
	    ew += (double) cnt * cnt;
	    en += cnt;
	}
	ew *= (double) m / ns;
	en *= (double) m / ns;
	if (ew > 4.0 * cap_work || en > 4.0 * cap_nnz) ok = 0;
	for (int k = 0; k < m; k++) mark[k] = -1;
    }
    size_t cap = (size_t) ap[m] + (size_t) m + 16, nnz = 0;
    int *oi = ok ? (int *) malloc(cap * sizeof(int)) : NULL;
    double *ox = ok ? (double *) malloc(cap * sizeof(double)) : NULL;
    if (ok && (!oi || !ox)) {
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

/* y = R x for nc interleaved columns: R = A (lower triangle) - N diag(d) N',
   the rows of N mapped by mp to 0..n-1, or to n (a row dropped: x has a
   zero row n, and row n of y is ignored).
   (Instances for one to four columns, where nc is a constant the compiler
   unrolls, and a generic one.) */
#define FE_OP_BODY(NC)							\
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
    }									\
    if (np == NULL) return;						\
    for (int j = 0; j < G; j++) {					\
	double sj[4];							\
	double *sv = (NC) <= 4 ? sj : s;				\
	for (int c = 0; c < (NC); c++) sv[c] = 0.0;			\
	int q1 = np[j + 1];						\
	for (int q = np[j]; q < q1; q++) {				\
	    const double *xk = x + (size_t) mp[ni[q]] * (NC);		\
	    double v = nx[q];						\
	    for (int c = 0; c < (NC); c++) sv[c] += v * xk[c];		\
	}								\
	for (int c = 0; c < (NC); c++) sv[c] *= d[j];			\
	for (int q = np[j]; q < q1; q++) {				\
	    double *yk = y + (size_t) mp[ni[q]] * (NC);			\
	    double v = nx[q];						\
	    for (int c = 0; c < (NC); c++) yk[c] -= v * sv[c];		\
	}								\
    }

#define FE_OP_ARGS int n, const int *restrict ap, const int *restrict ai, \
	const double *restrict ax, int G, const int *restrict np,	\
	const int *restrict ni, const int *restrict mp,			\
	const double *restrict nx,						\
	const double *restrict d, const double *restrict x,		\
	double *restrict y, double *restrict s
static void fe_op1(FE_OP_ARGS) { FE_OP_BODY(1) }
static void fe_op2(FE_OP_ARGS) { FE_OP_BODY(2) }
static void fe_op3(FE_OP_ARGS) { FE_OP_BODY(3) }
static void fe_op4(FE_OP_ARGS) { FE_OP_BODY(4) }
static void fe_opn(int nc, FE_OP_ARGS) { FE_OP_BODY(nc) }

static void fe_op(int n, int nc, const int *ap, const int *ai, const double *ax,
		  int G, const int *np, const int *ni, const int *mp, const double *nx,
		  const double *d, const double *x, double *y, double *s)
{
    switch (nc) {
    case 1: fe_op1(n, ap, ai, ax, G, np, ni, mp, nx, d, x, y, s); break;
    case 2: fe_op2(n, ap, ai, ax, G, np, ni, mp, nx, d, x, y, s); break;
    case 3: fe_op3(n, ap, ai, ax, G, np, ni, mp, nx, d, x, y, s); break;
    case 4: fe_op4(n, ap, ai, ax, G, np, ni, mp, nx, d, x, y, s); break;
    default: fe_opn(nc, n, ap, ai, ax, G, np, ni, mp, nx, d, x, y, s);
    }
}

/* ------------------------------------------------------------------------
   xf_fe_pcg() on T > 1 threads.

   Products y = R x: A as its full symmetric pattern in compressed rows
   (fp, fi, fx: row k lists (j, a) for each entry a at (k, j) or (j, k) of
   the triangle given), N by the rows of R in compressed rows (tp, tj, tx;
   the rows dropped left out).  First s = diag(d) N' x by columns of N,
   then each row of y as the sum over its row of A minus the sum over its
   row of N times s.  Every entry of s and of y is computed by one thread,
   in an order of operations fixed by the matrices alone: the products are
   the same for any T > 1 (the partition into T parts, balanced by
   nonzeros, decides only which thread computes what).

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
    const int *tp, *tj;		/* NULL without N */
    const double *tx;
    const int *np, *ni, *mp;
    const double *nx, *d;
    double *s;			/* G x nc, interleaved */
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
    /* N by rows of R (the rows mapped to n, dropped, left out) */
    int *tp = NULL;
    P->tp = NULL;
    P->tj = NULL;
    P->tx = NULL;
    P->s = NULL;
    P->gb = NULL;
    if (P->G > 0) {
	tp = (int *) R_alloc((size_t) n + 1, sizeof(int));
	for (int k = 0; k <= n; k++) tp[k] = 0;
	int nnzN = np[G];
	for (int q = 0; q < nnzN; q++) {
	    int k = mp[ni[q]];
	    if (k < n) tp[k + 1]++;
	}
	for (int k = 0; k < n; k++) tp[k + 1] += tp[k];
	int *tj = (int *) R_alloc((size_t) tp[n] + 1, sizeof(int));
	double *tx = (double *) R_alloc((size_t) tp[n] + 1, sizeof(double));
	memcpy(fill, tp, sizeof(int) * (size_t) n);
	for (int j = 0; j < G; j++)
	    for (int q = np[j]; q < np[j + 1]; q++) {
		int k = mp[ni[q]];
		if (k >= n) continue;
		int t = fill[k]++;
		tj[t] = j;
		tx[t] = nx[q];
	    }
	P->tp = tp;
	P->tj = tj;
	P->tx = tx;
	P->s = (double *) R_alloc((size_t) G * nc + 1, sizeof(double));
	P->gb = pcg_bounds(G, T, np, NULL);
    }
    P->rb = pcg_bounds(n, T, fp, tp);
}

/* s[j] = d[j] (N' x)[j] for the columns j0..j1-1 of N (the rows mapped to
   n read the zero row n of x), the order of fe_op() */
static inline void pcg_gather(const pcg_op *P, int NC, const double *restrict x, int j0, int j1)
{
    const int *np = P->np, *ni = P->ni, *mp = P->mp;
    const double *nx = P->nx, *d = P->d;
    double *restrict s = P->s;
    for (int j = j0; j < j1; j++) {
	double *sj = s + (size_t) j * NC;
	for (int c = 0; c < NC; c++) sj[c] = 0.0;
	for (int q = np[j]; q < np[j + 1]; q++) {
	    const double *xk = x + (size_t) mp[ni[q]] * NC;
	    double v = nx[q];
	    for (int c = 0; c < NC; c++) sj[c] += v * xk[c];
	}
	for (int c = 0; c < NC; c++) sj[c] *= d[j];
    }
}

/* rows k0..k1-1 of y = A x - N s */
static inline void pcg_rows(const pcg_op *P, int NC, const double *restrict x, double *restrict y,
			    int k0, int k1)
{
    const int *fp = P->fp, *fi = P->fi, *tp = P->tp, *tj = P->tj;
    const double *fx = P->fx, *tx = P->tx;
    const double *s = P->s;
    for (int k = k0; k < k1; k++) {
	double *yk = y + (size_t) k * NC;
	for (int c = 0; c < NC; c++) yk[c] = 0.0;
	for (int t = fp[k]; t < fp[k + 1]; t++) {
	    const double *xj = x + (size_t) fi[t] * NC;
	    double a = fx[t];
	    for (int c = 0; c < NC; c++) yk[c] += a * xj[c];
	}
	if (tp)
	    for (int t = tp[k]; t < tp[k + 1]; t++) {
		const double *sj = s + (size_t) tj[t] * NC;
		double v = tx[t];
		for (int c = 0; c < NC; c++) yk[c] -= v * sj[c];
	    }
    }
}

/* (instances where the column count is a constant the compiler unrolls) */
static void pcg_gather_nc(const pcg_op *P, const double *x, int j0, int j1)
{
    switch (P->nc) {
    case 1: pcg_gather(P, 1, x, j0, j1); break;
    case 2: pcg_gather(P, 2, x, j0, j1); break;
    case 3: pcg_gather(P, 3, x, j0, j1); break;
    case 4: pcg_gather(P, 4, x, j0, j1); break;
    default: pcg_gather(P, P->nc, x, j0, j1);
    }
}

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
    int T = P->T, hasN = P->G > 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
#endif
    {
	if (hasN) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
	    for (int t = 0; t < T; t++) pcg_gather_nc(P, x, P->gb[t], P->gb[t + 1]);
	    /* (the implicit barrier: s complete before the rows) */
	}
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
	for (int t = 0; t < T; t++) pcg_rows_nc(P, x, y, P->rb[t], P->rb[t + 1]);
    }
    for (int c = 0; c < P->nc; c++) y[(size_t) P->n * P->nc + c] = 0.0;
}

/* out[c] = sum_k a[k, c] b[k, c] (interleaved, n rows) by T chunks, the
   partial sums (at acc + t * stride) added in chunk order */
static void pcg_dot(int n, int nc, int T, const double *a, const double *b, double *acc,
		    size_t stride, double *out)
{
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
    for (int t = 0; t < T; t++) {
	double *at = acc + (size_t) t * stride;
	for (int c = 0; c < nc; c++) at[c] = 0.0;
	R_xlen_t k0 = xf_chunk_start(n, T, t, 1), k1 = xf_chunk_start(n, T, t + 1, 1);
	for (R_xlen_t k = k0; k < k1; k++) {
	    const double *ak = a + (size_t) k * nc, *bk = b + (size_t) k * nc;
	    for (int c = 0; c < nc; c++) at[c] += ak[c] * bk[c];
	}
    }
    for (int c = 0; c < nc; c++) {
	double v = acc[c];
	for (int t = 1; t < T; t++) v += acc[(size_t) t * stride + c];
	out[c] = v;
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

SEXP xf_fe_pcg(SEXP ap_, SEXP ai_, SEXP ax_, SEXP np_, SEXP ni_, SEXP nx_, SEXP map_, SEXP d_,
	       SEXP lp_, SEXP li_, SEXP lx_, SEXP B_, SEXP X0_, SEXP bmin_, SEXP tol_, SEXP maxit_,
	       SEXP nthreads_)
{
    int n = nrows(B_), nc = ncols(B_);
    const int *ap = INTEGER(ap_), *ai = INTEGER(ai_);
    const double *ax = REAL(ax_);
    int mf = !isNull(np_);
    int G = mf ? length(np_) - 1 : 0;
    const int *np = mf ? INTEGER(np_) : NULL, *ni = mf ? INTEGER(ni_) : NULL;
    const double *nx = mf ? REAL(nx_) : NULL, *d = mf ? REAL(d_) : NULL;
    int use_ic = !isNull(lx_);
    const int *lp = use_ic ? INTEGER(lp_) : NULL, *li = use_ic ? INTEGER(li_) : NULL;
    const double *lx = use_ic ? REAL(lx_) : NULL;
    double tol = asReal(tol_), bmin = asReal(bmin_);
    int maxit = asInteger(maxit_);
    const double *B = REAL(B_);
    SEXP X_ = PROTECT(allocMatrix(REALSXP, n, nc)), nullv_ = R_NilValue;
    int nprot = 1;
    double *X = REAL(X_);
    /* the rows of N: their index among the n levels, or n (dropped) */
    int *mp = NULL;
    if (mf) {
	int nr = length(map_);
	mp = (int *) R_alloc((size_t) nr + 1, sizeof(int));
	for (int k = 0; k < nr; k++) mp[k] = INTEGER(map_)[k] < 0 ? n : INTEGER(map_)[k];
    }
    /* vectors of n + 1 rows: row n (zero) stands for the rows dropped */
    size_t nn = (size_t) n * nc, len = ((size_t) n + 1) * nc;
    double *x = (double *) R_alloc(len, sizeof(double));
    double *r = (double *) R_alloc(len, sizeof(double));
    double *z = (double *) R_alloc(len, sizeof(double));
    double *pv = (double *) R_alloc(len, sizeof(double));
    double *Ap = (double *) R_alloc(len, sizeof(double));
    memset(x, 0, sizeof(double) * len);
    memset(r, 0, sizeof(double) * len);
    memset(z, 0, sizeof(double) * len);
    memset(pv, 0, sizeof(double) * len);
    double *s = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    double *bn = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    double *rz = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    double *res = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    double *alpha = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    double *beta = (double *) R_alloc((size_t) nc + 1, sizeof(double));
    int *done = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    int *its = (int *) R_alloc((size_t) nc + 1, sizeof(int));
    /* the diagonal of R, for the Jacobi preconditioner */
    double *dinv = (double *) R_alloc((size_t) n + 1, sizeof(double));
    double dmax = 0.0;
    for (int j = 0; j < n; j++) {
	dinv[j] = 0.0;
	for (int q = ap[j]; q < ap[j + 1]; q++) if (ai[q] == j) dinv[j] += ax[q];
    }
    if (mf)
	for (int j = 0; j < G; j++)
	    for (int q = np[j]; q < np[j + 1]; q++) dinv[mp[ni[q]]] -= nx[q] * nx[q] * d[j];
    for (int j = 0; j < n; j++) {
	if (dinv[j] > dmax) dmax = dinv[j];
	dinv[j] = dinv[j] > 0.0 ? 1.0 / dinv[j] : 1.0;
    }
    /* interleaved copies: x[k * nc + c] */
    for (int c = 0; c < nc; c++) {
	const double *b = B + (size_t) n * c;
	double t = 0.0;
	for (int k = 0; k < n; k++) t += b[k] * b[k];
	bn[c] = sqrt(t);
	for (int k = 0; k < n; k++) {
	    x[(size_t) k * nc + c] = isNull(X0_) ? 0.0 : REAL(X0_)[(size_t) n * c + k];
	    r[(size_t) k * nc + c] = b[k];
	}
	its[c] = 0;
    }
    /* T > 1: the products, sums and updates of the recursion on T threads
       (pcg_op); T = 1: the single-threaded code */
    int T = pcg_threads(asInteger(nthreads_), n, nc, (double) ap[n], mf ? (double) np[G] : 0.0);
    pcg_op P;
    memset(&P, 0, sizeof(P));
    double *acc = NULL;
    size_t stride = 0;
    if (T > 1) {
	pcg_op_build(&P, n, nc, T, ap, ai, ax, G, np, ni, mp, nx, d);
	/* per chunk: 3 nc partial sums, padded to 64 bytes (no false sharing) */
	stride = ((3 * (size_t) nc + 7) / 8) * 8;
	acc = (double *) R_alloc(stride * T, sizeof(double));
    }
    if (!isNull(X0_)) {
	if (T > 1) pcg_apply(&P, x, Ap);
	else fe_op(n, nc, ap, ai, ax, G, np, ni, mp, nx, d, x, Ap, s);
	for (size_t t = 0; t < nn; t++) r[t] -= Ap[t];
	/* a starting value worse than zero (residual above ||b||) is dropped */
	for (int c = 0; c < nc; c++) {
	    double t = 0.0;
	    for (int k = 0; k < n; k++) t += r[(size_t) k * nc + c] * r[(size_t) k * nc + c];
	    if (sqrt(t) > bn[c])
		for (int k = 0; k < n; k++) {
		    x[(size_t) k * nc + c] = 0.0;
		    r[(size_t) k * nc + c] = B[(size_t) n * c + k];
		}
	}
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
	    for (int k = 0; k < n; k++) x[(size_t) k * nc + c] = 0.0;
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
	double *pap = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	double *rr = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	double *xx = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	double *rzn = (double *) R_alloc((size_t) nc + 1, sizeof(double));
	for (;;) {
	    int active = 0;
	    for (int c = 0; c < nc; c++) active += !done[c];
	    if (!active || it >= maxit) break;
	    it++;
	    pcg_apply(&P, pv, Ap);
	    pcg_dot(n, nc, T, pv, Ap, acc, stride, pap);
	    for (int c = 0; c < nc; c++) {
		alpha[c] = 0.0;
		if (done[c]) continue;
		if (!(pap[c] > 0.0)) {
		    /* p'Rp <= 0: as below */
		    done[c] = 1;
		    if (isNull(nullv_)) {
			nullv_ = PROTECT(allocVector(REALSXP, n));
			nprot++;
			for (int k = 0; k < n; k++) REAL(nullv_)[k] = pv[(size_t) k * nc + c];
		    }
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
		pcg_dot(n, nc, T, r, z, acc, stride, rzn);
	    }
	    for (int c = 0; c < nc; c++) {
		beta[c] = 0.0;
		if (done[c]) continue;
		beta[c] = rzn[c] / rz[c];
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
	fe_op(n, nc, ap, ai, ax, G, np, ni, mp, nx, d, pv, Ap, s);
	for (int c = 0; c < nc; c++) {
	    alpha[c] = 0.0;
	    if (done[c]) continue;
	    double pap = 0.0;
	    for (int k = 0; k < n; k++) pap += pv[(size_t) k * nc + c] * Ap[(size_t) k * nc + c];
	    if (!(pap > 0.0)) {
		/* p'Rp <= 0: R is singular (rounding makes it slightly
		   indefinite) and p is close to a null vector */
		done[c] = 1;
		if (isNull(nullv_)) {
		    nullv_ = PROTECT(allocVector(REALSXP, n));
		    nprot++;
		    for (int k = 0; k < n; k++) REAL(nullv_)[k] = pv[(size_t) k * nc + c];
		}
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
	    beta[c] = t / rz[c];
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
    int itmax = 0;
    double resmax = 0.0;
    for (int c = 0; c < nc; c++) {
	for (int k = 0; k < n; k++) X[(size_t) n * c + k] = x[(size_t) k * nc + c];
	if (its[c] > itmax) itmax = its[c];
	if (res[c] > resmax) resmax = res[c];
    }
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, X_);
    SET_VECTOR_ELT(out, 1, ScalarInteger(itmax));
    SET_VECTOR_ELT(out, 2, ScalarReal(resmax));
    SET_VECTOR_ELT(out, 3, nullv_);
    UNPROTECT(nprot + 1);
    return out;
}

