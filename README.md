# xtx.fit

`xtx.fit` fits linear models (`lm_xtx()`) and generalized linear models
(`glm_xtx()`), with or without absorbed fixed effects (`y ~ x | fe1 + fe2`),
on the design matrices of [xtx](https://github.com/vincentarelbundock/xtx),
without forming the dense model matrix. Results match `lm()`, `glm()` and
`fixest::feols()` / `fixest::feglm()` up to rounding. The same code fits
data frames, `xtx` design matrices and remote data (DuckDB tables or
queries, Parquet files), compressing rows that share a design pattern.

Everything that is about fitting lives here: the input stage, weighted
least squares, GLM families as functions of columns, the absorption of
fixed effects (with its solver in C) and the fits themselves. The package
exports `lm_xtx()` and `glm_xtx()`; the layers under them are internal.
The design matrices, their products and decompositions, the columns and
groupings and the SQL live in `xtx`, which `xtx.fit` reaches only through
its exported functions.

## Installation

```r
remotes::install_github("vincentarelbundock/xtx")
remotes::install_github("vincentarelbundock/xtx.fit")
```

## Example

In memory:

```r
library(xtx.fit)
set.seed(1)
d <- data.frame(x = rnorm(1000), f = factor(sample(letters[1:5], 1000, TRUE)),
                id = rep(1:100, each = 10))
d$y <- d$x + as.integer(d$f) + d$id / 50 + rnorm(1000)
d$k <- rpois(1000, exp(0.3 * d$x))

fit <- lm_xtx(y ~ x * f, d)
all.equal(coef(fit), coef(lm(y ~ x * f, d)))
summary(fit)

glm_xtx(k ~ x + f, poisson, d)
lm_xtx(y ~ x | id + f, d, vcov = ~id)
```

On a DuckDB table (the data stay in the database):

```r
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
fit <- lm_xtx(y ~ x * f, con, table = "d")
all.equal(coef(fit), coef(lm(y ~ x * f, d)))
glm_xtx(k ~ x + f, poisson, con, table = "d")
lm_xtx(y ~ x | id + f, con, table = "d", vcov = ~id)
DBI::dbDisconnect(con)
```

See `?lm_xtx`, `?glm_xtx` and `?remote_fits`.
