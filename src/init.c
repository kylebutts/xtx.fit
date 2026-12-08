#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include "xf.h"

static const R_CallMethodDef CallEntries[] = {
    {"xf_fe_components", (DL_FUNC) &xf_fe_components, 5},
    {"xf_fe_components_rows", (DL_FUNC) &xf_fe_components_rows, 5},
    {"xf_csc_fill", (DL_FUNC) &xf_csc_fill, 11},
    {"xf_malloc_mmap_threshold", (DL_FUNC) &xf_malloc_mmap_threshold, 1},
    {"xf_fe_ichol", (DL_FUNC) &xf_fe_ichol, 5},
    {"xf_fe_pcg", (DL_FUNC) &xf_fe_pcg, 19},
    {"xf_fe_scan", (DL_FUNC) &xf_fe_scan, 8},
    {"xf_fe_schur", (DL_FUNC) &xf_fe_schur, 11},
    {"xf_fe_fitted_add", (DL_FUNC) &xf_fe_fitted_add, 3},
    {"xf_fe_resid", (DL_FUNC) &xf_fe_resid, 6},
    {"xf_demean_pass", (DL_FUNC) &xf_demean_pass, 7},
    {"xf_codes_range", (DL_FUNC) &xf_codes_range, 1},
    {"xf_glm_working", (DL_FUNC) &xf_glm_working, 7},
    {"xf_glm_logit_state", (DL_FUNC) &xf_glm_logit_state, 4},
    {"xf_poisson_dev", (DL_FUNC) &xf_poisson_dev, 3},
    {"xf_binomial_ll", (DL_FUNC) &xf_binomial_ll, 4},
    {NULL, NULL, 0}
};

void R_init_xtx_fit(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
