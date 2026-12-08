/* Fused one-pass kernels of the fitting code, in memory (R/kernels.R):
   each computes, from plain double vectors, what a step of a fit needs in
   one pass, with the arithmetic of the R code it replaces, to the last
   bit. */

#include <R.h>
#include <Rinternals.h>
#include <float.h>
#include <math.h>
#include <string.h>
#include <limits.h>
#include <Rmath.h>
#include "xf.h"

/* R's sum() of doubles: long double accumulation, +-Inf beyond DBL_MAX */
static double xf_ld_value(long double s)
{
    if (s > DBL_MAX) return R_PosInf;
    if (s < -DBL_MAX) return R_NegInf;
    return (double) s;
}

/* f + fe_1[codes_1] + ... + fe_K[codes_K] (in that order), NA for a code
   outside 1..G_k: xf_c_fe_add() in memory, with one column. */
SEXP xf_fe_fitted_add(SEXP f_, SEXP fe_, SEXP codes_)
{
    R_xlen_t n = XLENGTH(f_);
    int K = LENGTH(fe_);
    if (LENGTH(codes_) != K) error("internal error: one code vector per FE");
    SEXP out = PROTECT(allocVector(REALSXP, n));
    double *o = REAL(out);
    memcpy(o, REAL_RO(f_), sizeof(double) * (size_t) n);
    for (int k = 0; k < K; k++) {
	SEXP v_ = VECTOR_ELT(fe_, k), c_ = VECTOR_ELT(codes_, k);
	if (XLENGTH(c_) != n) error("internal error: one code per row");
	const double *v = REAL_RO(v_);
	const int *c = INTEGER_RO(c_);
	R_xlen_t G = XLENGTH(v_);
	for (R_xlen_t i = 0; i < n; i++) {
	    int ci = c[i];
	    double a = (ci == NA_INTEGER || ci < 1 || ci > G) ? NA_REAL : v[ci - 1];
	    o[i] = o[i] + a;
	}
    }
    UNPROTECT(1);
    return out;
}

/* The residuals of xf_fe_core() in memory (xf_c_fe_resid()): f = Xb + fe_1[codes_1] + ...
   + fe_K[codes_K] (as xf_fe_fitted(), in that order), e = z - f, we = w e
   (e without weights), and in the same pass the sums of we within the
   levels of each FE (as xtx_fe_gsum() of xtx) and sum(we e) (as sum()).
   list(we (an n x 1 matrix), Be (one G_k x 1 matrix per FE), rss). */
SEXP xf_fe_resid(SEXP z_, SEXP xb_, SEXP w_, SEXP fe_, SEXP codes_, SEXP G_)
{
    R_xlen_t n = XLENGTH(z_);
    int K = LENGTH(codes_);
    if (LENGTH(fe_) != K) error("internal error: one FE vector per grouping");
    const double *z = REAL_RO(z_), *xb = REAL_RO(xb_);
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (XLENGTH(xb_) != n || (w && XLENGTH(w_) != n)) error("internal error: one value per row");
    if (TYPEOF(G_) != INTSXP || LENGTH(G_) != K) error("internal error: one G per grouping");
    const int *G = INTEGER_RO(G_);
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SEXP we_ = SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, n, 1));
    double *we = REAL(we_);
    SEXP Be = SET_VECTOR_ELT(out, 1, allocVector(VECSXP, K));
    const int **codes = (const int **) R_alloc(K > 0 ? K : 1, sizeof(int *));
    const double **fe = (const double **) R_alloc(K > 0 ? K : 1, sizeof(double *));
    R_xlen_t *nfe = (R_xlen_t *) R_alloc(K > 0 ? K : 1, sizeof(R_xlen_t));
    double **acc = (double **) R_alloc(K > 0 ? K : 1, sizeof(double *));
    for (int k = 0; k < K; k++) {
	SEXP ck = VECTOR_ELT(codes_, k);
	if (XLENGTH(ck) != n) error("internal error: one code per row");
	codes[k] = INTEGER_RO(ck);
	fe[k] = REAL_RO(VECTOR_ELT(fe_, k));
	nfe[k] = XLENGTH(VECTOR_ELT(fe_, k));
	if (nfe[k] < G[k]) error("internal error: one FE value per level");
	/* (the sums within levels index by code) */
	xf_check_codes(ck, G[k]);
	SEXP m = SET_VECTOR_ELT(Be, k, allocMatrix(REALSXP, G[k], 1));
	acc[k] = REAL(m);
	memset(acc[k], 0, sizeof(double) * (size_t) G[k]);
    }
    long double rss = 0.0;
    for (R_xlen_t i = 0; i < n; i++) {
	double f = xb[i];
	for (int k = 0; k < K; k++) {
	    int c = codes[k][i];
	    double a = (c == NA_INTEGER || c < 1 || c > nfe[k]) ? NA_REAL : fe[k][c - 1];
	    f = f + a;
	}
	double e = z[i] - f;
	double wei = w ? w[i] * e : e;
	double sq = wei * e;
	we[i] = wei;
	rss += sq;
	for (int k = 0; k < K; k++) acc[k][codes[k][i] - 1] += wei;
    }
    SET_VECTOR_ELT(out, 2, ScalarReal(xf_ld_value(rss)));
    UNPROTECT(1);
    return out;
}

/* The working weights and responses of IRLS (col_irls_working() in memory),
   from the prior weights W, eta, mu, the response y, the offset off
   (length 1 or n) and the family's variance v and d mu / d eta me at mu:
   good = W > 0 & me != 0 (NA as R's & gives it), w2 = W me me / v and
   z = (eta - off) + (y - mu) / me where good (0 where not, NA where good
   is NA), and the counts of the checks of xf_irls_working() (xtx.fit), as its R code
   gives them: W > 0 and v missing, W > 0 and v == 0, W > 0 and me
   missing, good, and rows where w2 or z is not finite.  list(w2, z, counts). */
SEXP xf_glm_working(SEXP W_, SEXP eta_, SEXP mu_, SEXP y_, SEXP off_, SEXP v_, SEXP me_)
{
    R_xlen_t n = XLENGTH(eta_);
    SEXP args[6] = {W_, mu_, y_, off_, v_, me_};
    for (int a = 0; a < 6; a++) {
	R_xlen_t na = XLENGTH(args[a]);
	if (na != n && na != 1) error("internal error: lengths of the working columns");
    }
    const double *W = REAL_RO(W_), *eta = REAL_RO(eta_), *mu = REAL_RO(mu_), *y = REAL_RO(y_),
	*off = REAL_RO(off_), *v = REAL_RO(v_), *me = REAL_RO(me_);
    int sW = XLENGTH(W_) == n, smu = XLENGTH(mu_) == n, sy = XLENGTH(y_) == n,
	soff = XLENGTH(off_) == n, sv = XLENGTH(v_) == n, sme = XLENGTH(me_) == n;
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    double *w2 = REAL(SET_VECTOR_ELT(out, 0, allocVector(REALSXP, n)));
    double *zz = REAL(SET_VECTOR_ELT(out, 1, allocVector(REALSXP, n)));
    double *cnt = REAL(SET_VECTOR_ELT(out, 2, allocVector(REALSXP, 5)));
    double c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    for (R_xlen_t i = 0; i < n; i++) {
	double Wi = W[sW ? i : 0], mei = me[sme ? i : 0], vi = v[sv ? i : 0];
	/* W > 0 and me != 0 as logicals: 1, 0 or NA */
	int wpos = ISNAN(Wi) ? NA_LOGICAL : (Wi > 0);
	int menz = ISNAN(mei) ? NA_LOGICAL : (mei != 0);
	int good = (wpos == 0 || menz == 0) ? 0 : ((wpos == NA_LOGICAL || menz == NA_LOGICAL) ? NA_LOGICAL : 1);
	/* (W > 0) & !xtx_c_notnan(v), (W > 0) & v == 0, (W > 0) & !xtx_c_notnan(me) */
	if (wpos == 1 && ISNAN(vi)) c0++;
	if (wpos == 1 && !ISNAN(vi) && vi == 0) c1++;
	if (wpos == 1 && ISNAN(mei)) c2++;
	double a, b;
	if (good == NA_LOGICAL) {
	    a = NA_REAL;
	    b = NA_REAL;
	} else if (good) {
	    c3++;
	    double t1 = Wi * mei;
	    double t2 = t1 * mei;
	    a = t2 / vi;
	    double d1 = eta[i] - off[soff ? i : 0];
	    double d2 = y[sy ? i : 0] - mu[smu ? i : 0];
	    double d3 = d2 / mei;
	    b = d1 + d3;
	} else {
	    a = 0;
	    b = 0;
	}
	w2[i] = a;
	zz[i] = b;
	if (!R_FINITE(a) || !R_FINITE(b)) c4++;
    }
    cnt[0] = c0; cnt[1] = c1; cnt[2] = c2; cnt[3] = c3; cnt[4] = c4;
    UNPROTECT(1);
    return out;
}

/* Evaluate one trial step for an in-memory binomial logit fit. Use the
   same tails and deviance as stats' logit family. The inverse link and
   derivative share the exponential, and the next working columns are
   computed while the fitted mean is still in hand. NULL sends exceptional
   inputs through the generic family code. */
SEXP xf_glm_logit_state(SEXP eta_, SEXP y_, SEXP W_, SEXP off_)
{
    R_xlen_t n = XLENGTH(eta_), noff = XLENGTH(off_);
    if (XLENGTH(y_) != n || XLENGTH(W_) != n || (noff != 1 && noff != n))
        return R_NilValue;
    const double *eta = REAL_RO(eta_), *y = REAL_RO(y_), *W = REAL_RO(W_),
        *off = REAL_RO(off_);
    SEXP out = PROTECT(allocVector(VECSXP, 7));
    double *mu = REAL(SET_VECTOR_ELT(out, 0, allocVector(REALSXP, n)));
    double *w2 = REAL(SET_VECTOR_ELT(out, 1, allocVector(REALSXP, n)));
    double *z = REAL(SET_VECTOR_ELT(out, 2, allocVector(REALSXP, n)));
    long double dev = 0.0;
    int extreme = 0, informative = 0, finite = 1;
    const double boundary = 10 * DBL_EPSILON;
    for (R_xlen_t i = 0; i < n; i++) {
        double e = eta[i], yi = y[i], wi = W[i];
        if (ISNAN(e) || !R_FINITE(yi) || yi < 0 || yi > 1 ||
            !R_FINITE(wi) || wi < 0) {
            UNPROTECT(1);
            return R_NilValue;
        }
        double t = e < -30.0 ? DBL_EPSILON
            : (e > 30.0 ? 1.0 / DBL_EPSILON : exp(e));
        double den = 1.0 + t;
        double m = t / den;
        mu[i] = m;
        extreme |= (m > 1.0 - boundary || m < boundary);
        if (wi == 0) {
            w2[i] = z[i] = 0;
            continue;
        }

        double a = yi != 0 ? yi * log(yi / m) : 0.0;
        double b = yi != 1 ? (1.0 - yi) * log((1.0 - yi) / (1.0 - m)) : 0.0;
        double contribution = 2.0 * wi * (a + b);
        dev += contribution;

        double derivative = (e < -30.0 || e > 30.0)
            ? DBL_EPSILON : t / (den * den);
        double variance = m * (1.0 - m);
        w2[i] = wi * derivative * derivative / variance;
        z[i] = (e - off[noff == 1 ? 0 : i]) + (yi - m) / derivative;
        informative = 1;
        finite &= R_FINITE(w2[i]) && R_FINITE(z[i]);
    }
    SET_VECTOR_ELT(out, 3, ScalarReal(xf_ld_value(dev)));
    SET_VECTOR_ELT(out, 4, ScalarLogical(extreme));
    SET_VECTOR_ELT(out, 5, ScalarLogical(informative));
    SET_VECTOR_ELT(out, 6, ScalarLogical(finite));
    UNPROTECT(1);
    return out;
}

/* The Poisson deviance residuals of xf_glm_cf() in memory:
   y > 0 ? 2 w (y log(y / m) - (y - m)) : 2 m w, NA where y > 0 is NA
   (y, m, w of length 1 or n). */
SEXP xf_poisson_dev(SEXP y_, SEXP m_, SEXP w_)
{
    R_xlen_t ny = XLENGTH(y_), nm = XLENGTH(m_), nw = XLENGTH(w_);
    R_xlen_t n = ny > nm ? ny : nm;
    if (nw > n) n = nw;
    if ((ny != n && ny != 1) || (nm != n && nm != 1) || (nw != n && nw != 1))
	error("internal error: lengths of the deviance columns");
    const double *y = REAL_RO(y_), *m = REAL_RO(m_), *w = REAL_RO(w_);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    double *o = REAL(out);
    for (R_xlen_t i = 0; i < n; i++) {
	double yi = y[ny == 1 ? 0 : i], mi = m[nm == 1 ? 0 : i], wi = w[nw == 1 ? 0 : i];
	if (ISNAN(yi)) {
	    o[i] = NA_REAL;
	} else if (yi > 0) {
	    double r = yi / mi;
	    /* R's log() */
	    double l = r > 0 ? log(r) : (r == 0 ? R_NegInf : R_NaN);
	    double a = yi * l;
	    double b = yi - mi;
	    double c = a - b;
	    double tw = 2 * wi;
	    o[i] = tw * c;
	} else {
	    double tm = 2 * mi;
	    o[i] = tm * wi;
	}
    }
    UNPROTECT(1);
    return out;
}

/* R's log() */
static double xf_rlog(double x)
{
    return x > 0 ? log(x) : (x == 0 ? R_NegInf : R_NaN);
}

/* The weighted binomial log densities of the AIC (xf_glm_final() in
   memory), with kk = round(m y), mm = round(m):
   ifelse(m > 0, w / m, 0) * (lgamma(mm + 1) - lgamma(kk + 1) -
   lgamma(mm - kk + 1) + ifelse(kk > 0, kk log(mu), 0) +
   ifelse(mm - kk > 0, (mm - kk) log(1 - mu), 0)), NA where a test is NA
   (m, y, w, mu of length 1 or n). */
SEXP xf_binomial_ll(SEXP m_, SEXP y_, SEXP w_, SEXP mu_)
{
    SEXP a[4] = {m_, y_, w_, mu_};
    R_xlen_t n = 0;
    for (int j = 0; j < 4; j++) if (XLENGTH(a[j]) > n) n = XLENGTH(a[j]);
    for (int j = 0; j < 4; j++)
	if (XLENGTH(a[j]) != n && XLENGTH(a[j]) != 1) error("internal error: lengths of the columns");
    const double *m = REAL_RO(m_), *y = REAL_RO(y_), *w = REAL_RO(w_), *mu = REAL_RO(mu_);
    int sm = XLENGTH(m_) == n, sy = XLENGTH(y_) == n, sw = XLENGTH(w_) == n, smu = XLENGTH(mu_) == n;
    SEXP out = PROTECT(allocVector(REALSXP, n));
    double *o = REAL(out);
    for (R_xlen_t i = 0; i < n; i++) {
	double mi = m[sm ? i : 0], yi = y[sy ? i : 0], wi = w[sw ? i : 0], mui = mu[smu ? i : 0];
	double my = mi * yi;
	double kk = nearbyint(my);
	double mm = nearbyint(mi);
	double f = ISNAN(mi) ? NA_REAL : (mi > 0 ? wi / mi : 0.0);
	double d = mm - kk;
	double l1 = lgammafn(mm + 1);
	double l2 = lgammafn(kk + 1);
	double l3 = lgammafn(d + 1);
	double t2 = ISNAN(kk) ? NA_REAL : (kk > 0 ? kk * xf_rlog(mui) : 0.0);
	double om = 1 - mui;
	double t3 = ISNAN(d) ? NA_REAL : (d > 0 ? d * xf_rlog(om) : 0.0);
	double s = l1 - l2;
	s = s - l3;
	s = s + t2;
	s = s + t3;
	o[i] = f * s;
    }
    UNPROTECT(1);
    return out;
}

/* One pass of the demeaning (R/demean.R) over the rows of the inputs X_ (a
   list of double vectors and matrices, n rows each: their columns, in
   order, are the p columns demeaned, never bound into one matrix), with K
   groupings (codes 1..G_k), the values fe_k of their levels (G_k x p; NULL
   for zero) and weights w (NULL for 1):

     E = X - F_1 fe_1 - ... - F_K fe_K,

   and in the same pass the sums of w E within the levels of each grouping
   (Be_k = F_k'WE, G_k x p) and the sums of w E^2 of the columns.  write: 0
   only the sums (E is not kept), 1 E is a new list of the shapes of X_ (a
   vector for a vector, a matrix with the column names for a matrix), 2 E
   replaces X_ (in place: the caller owns X_).  list(E or NULL, Be, sums of
   w E^2, sums of Be^2 over the levels of all groupings).

   Column by column (each column has its own sums: the columns run on
   several threads without sharing any, with the results of one thread),
   in chunks of rows that stay in the first cache, so that every loop over
   a chunk reads or writes one grouping: a gather or a scatter the compiler
   unrolls, whatever K. */
#define XF_DEMEAN_CHUNK 512

SEXP xf_demean_pass(SEXP X_, SEXP fe_, SEXP w_, SEXP codes_, SEXP G_, SEXP write_, SEXP nthreads_)
{
    if (TYPEOF(X_) != VECSXP || LENGTH(X_) == 0) error("internal error: X must be a list of inputs");
    int nx = LENGTH(X_), K = LENGTH(codes_), write = asInteger(write_);
    R_xlen_t n = -1;
    int p = 0;
    for (int b = 0; b < nx; b++) {
	SEXP xb = VECTOR_ELT(X_, b);
	if (!isReal(xb)) error("internal error: the inputs must be double");
	R_xlen_t nb = isMatrix(xb) ? nrows(xb) : XLENGTH(xb);
	if (n < 0) n = nb;
	if (nb != n) error("internal error: the inputs must have the same rows");
	p += isMatrix(xb) ? ncols(xb) : 1;
    }
    if (TYPEOF(G_) != INTSXP || LENGTH(G_) != K) error("internal error: one G per grouping");
    if (!isNull(fe_) && LENGTH(fe_) != K) error("internal error: one matrix of values per grouping");
    if (!isNull(w_) && (!isReal(w_) || XLENGTH(w_) != n)) error("internal error: one weight per row");
    if (isNull(fe_) && write) error("internal error: nothing to subtract");
    const int *G = INTEGER_RO(G_);
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    /* the columns of the inputs and of E */
    const double **X = (const double **) R_alloc(p > 0 ? p : 1, sizeof(double *));
    double **E = (double **) R_alloc(p > 0 ? p : 1, sizeof(double *));
    SEXP E_ = write ? SET_VECTOR_ELT(out, 0, write == 1 ? allocVector(VECSXP, nx) : X_) : R_NilValue;
    if (write == 1) setAttrib(E_, R_NamesSymbol, getAttrib(X_, R_NamesSymbol));
    for (int b = 0, j = 0; b < nx; b++) {
	SEXP xb = VECTOR_ELT(X_, b);
	int pb = isMatrix(xb) ? ncols(xb) : 1;
	double *eb = NULL;
	if (write == 1) {
	    SEXP e = SET_VECTOR_ELT(E_, b, isMatrix(xb) ? allocMatrix(REALSXP, n, pb) : allocVector(REALSXP, n));
	    eb = REAL(e);
	    /* (with the column names of a matrix: set later, they would copy E) */
	    SEXP dn = getAttrib(xb, R_DimNamesSymbol);
	    if (isMatrix(xb) && !isNull(dn) && !isNull(VECTOR_ELT(dn, 1))) {
		SEXP d2 = PROTECT(allocVector(VECSXP, 2));
		SET_VECTOR_ELT(d2, 1, VECTOR_ELT(dn, 1));
		setAttrib(e, R_DimNamesSymbol, d2);
		UNPROTECT(1);
	    }
	}
	if (write == 2) eb = REAL(xb);
	for (int c = 0; c < pb; c++, j++) {
	    X[j] = REAL_RO(xb) + (R_xlen_t) c * n;
	    E[j] = eb ? eb + (R_xlen_t) c * n : NULL;
	}
    }
    SEXP Be_ = SET_VECTOR_ELT(out, 1, allocVector(VECSXP, K));
    double *ss = REAL(SET_VECTOR_ELT(out, 2, allocVector(REALSXP, p)));
    double *sb = REAL(SET_VECTOR_ELT(out, 3, allocVector(REALSXP, p)));
    int nk = K > 0 ? K : 1;
    const int **codes = (const int **) R_alloc(nk, sizeof(int *));
    const double **fe = (const double **) R_alloc(nk, sizeof(double *));
    double **Be = (double **) R_alloc(nk, sizeof(double *));
    for (int k = 0; k < K; k++) {
	SEXP ck = VECTOR_ELT(codes_, k);
	if (XLENGTH(ck) != n) error("internal error: one code per row");
	xf_check_codes(ck, G[k]);
	codes[k] = INTEGER_RO(ck);
	fe[k] = NULL;
	if (!isNull(fe_)) {
	    SEXP fk = VECTOR_ELT(fe_, k);
	    if (!isReal(fk) || XLENGTH(fk) != (R_xlen_t) G[k] * p) error("internal error: one value per level and column");
	    fe[k] = REAL_RO(fk);
	}
	Be[k] = REAL(SET_VECTOR_ELT(Be_, k, allocMatrix(REALSXP, G[k], p)));
	memset(Be[k], 0, sizeof(double) * (size_t) G[k] * p);
    }
    /* (a negative count -T forces T threads, for the tests) */
    int req = asInteger(nthreads_);
    int T = xf_worker_count(req < 0 ? -req : req, p);
    if (req > 0 && (double) n * p * (K + 1) < XF_RED_MIN_WORK * T) T = 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
#endif
    for (int j = 0; j < p; j++) {
	const double *x = X[j];
	double *e = E[j];
	double buf[XF_DEMEAN_CHUNK], s = 0.0;
	for (R_xlen_t i0 = 0; i0 < n; i0 += XF_DEMEAN_CHUNK) {
	    int m = (int) (n - i0 < XF_DEMEAN_CHUNK ? n - i0 : XF_DEMEAN_CHUNK);
	    memcpy(buf, x + i0, sizeof(double) * (size_t) m);
	    for (int k = 0; k < K && fe[k]; k++) {
		const double *a = fe[k] + (R_xlen_t) j * G[k] - 1;
		const int *c = codes[k] + i0;
		for (int i = 0; i < m; i++) buf[i] -= a[c[i]];
	    }
	    if (e) memcpy(e + i0, buf, sizeof(double) * (size_t) m);
	    /* w e, summed within levels; e (w e) summed over the rows */
	    if (w) {
		const double *wi = w + i0;
		for (int i = 0; i < m; i++) {
		    double we = wi[i] * buf[i];
		    s += we * buf[i];
		    buf[i] = we;
		}
	    } else {
		for (int i = 0; i < m; i++) s += buf[i] * buf[i];
	    }
	    for (int k = 0; k < K; k++) {
		double *b = Be[k] + (R_xlen_t) j * G[k] - 1;
		const int *c = codes[k] + i0;
		for (int i = 0; i < m; i++) b[c[i]] += buf[i];
	    }
	}
	ss[j] = s;
	double t = 0.0;
	for (int k = 0; k < K; k++) {
	    const double *b = Be[k] + (R_xlen_t) j * G[k];
	    for (int g = 0; g < G[k]; g++) t += b[g] * b[g];
	}
	sb[j] = t;
    }
    UNPROTECT(1);
    return out;
}

/* The smallest and largest code of each of a list of integer vectors (NA
   is the smallest int: a code below 1), in one pass: the check of codes
   given by a caller (demean_xtx(coded = TRUE)), and their number of levels. */
SEXP xf_codes_range(SEXP codes_)
{
    if (TYPEOF(codes_) != VECSXP) error("internal error: codes must be a list");
    int K = LENGTH(codes_);
    SEXP out = PROTECT(allocMatrix(INTSXP, 2, K));
    int *r = INTEGER(out);
    for (int k = 0; k < K; k++) {
	SEXP ck = VECTOR_ELT(codes_, k);
	if (TYPEOF(ck) != INTSXP) error("internal error: codes must be integer");
	R_xlen_t n = XLENGTH(ck);
	const int *c = INTEGER_RO(ck);
	int lo = INT_MAX, hi = INT_MIN;
	for (R_xlen_t i = 0; i < n; i++) {
	    int v = c[i];
	    lo = v < lo ? v : lo;
	    hi = v > hi ? v : hi;
	}
	r[2 * k] = lo;
	r[2 * k + 1] = hi;
    }
    UNPROTECT(1);
    return out;
}
