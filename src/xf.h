#ifndef XF_H
#define XF_H

#include <Rinternals.h>

/* Chunks of rows for threaded sums, as in 'xtx' (its src/xtx.h): the
   boundaries depend only on the number of rows and of threads, so that
   results are identical for a given number of threads. */

/* Ceiling division for nonnegative row counts and positive block sizes. */
static inline R_xlen_t xf_block_count(R_xlen_t rows, R_xlen_t size)
{
    return rows == 0 ? 0 : 1 + (rows - 1) / size;
}

static inline int xf_worker_count(int requested, R_xlen_t units)
{
#ifdef _OPENMP
    if (requested > 1 && units > 1)
        return requested < units ? requested : (int) units;
#endif
    return 1;
}

/* Fewest multiply-adds per thread for which a threaded sum pays. */
#define XF_RED_MIN_WORK 2.5e5

/* First row of chunk t of T (t = T gives `rows`): chunks are whole blocks
   of `unit` rows, as even as possible. */
static inline R_xlen_t xf_chunk_start(R_xlen_t rows, int T, int t, R_xlen_t unit)
{
    R_xlen_t nb = xf_block_count(rows, unit);
    R_xlen_t i = (nb * t / T) * unit;
    return i < rows ? i : rows;
}

/* The kernels that index by code check the codes first: an integer vector
   with every value in 1..G (no NA).  One branch-free pass. */
static inline void xf_check_codes(SEXP codes_, int G)
{
    if (TYPEOF(codes_) != INTSXP) error("internal error: codes must be integer");
    R_xlen_t n = XLENGTH(codes_);
    const int *c = INTEGER_RO(codes_);
    unsigned int g = G > 0 ? (unsigned int) G : 0u;
    int ok = 1;
    for (R_xlen_t i = 0; i < n; i++) ok &= ((unsigned int) c[i] - 1u) < g;
    if (!ok) error("internal error: codes outside 1..G");
}

/* fe_solver.c */
SEXP xf_fe_components(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_fe_components_rows(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_csc_fill(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_malloc_mmap_threshold(SEXP);
SEXP xf_fe_ichol(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_fe_pcg(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_fe_scan(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_fe_schur(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
/* kernels.c */
SEXP xf_fe_fitted_add(SEXP, SEXP, SEXP);
SEXP xf_fe_resid(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_demean_pass(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_codes_range(SEXP);
SEXP xf_glm_working(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP xf_glm_logit_state(SEXP, SEXP, SEXP, SEXP);
SEXP xf_poisson_dev(SEXP, SEXP, SEXP);
SEXP xf_binomial_ll(SEXP, SEXP, SEXP, SEXP);

#endif
