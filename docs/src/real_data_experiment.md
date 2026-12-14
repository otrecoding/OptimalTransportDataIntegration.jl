# Real-data experiment: within-base transport

```@meta
CurrentModule = OptimalTransportDataIntegration
```

This page describes within-base transport for the Timoun Cephalgy Dataset
(La cohorte mère-enfant TIMOUN (Inserm / Irset)), using the
package's corrected solver rather than the script's copied linear program.
For the revised between-base experiment, see
[between-base transport](real_data_between.md). No observations or results are
included here.

The TIMOUN dataset is not included in or shareable through this repository.
Obtain it through authorized channels and provide your own local workbook.
The access or download location is currently unknown and needs to be confirmed
with the dataset custodians.

For an executable version of this workflow, from the repository root run:

```shell
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples examples/real_data.jl within /path/to/workbook.xlsx
```

Replace the path with your local workbook; it is only read, never modified.
Use `between` instead of `within` for the predictor-based workflow. The
between workflow also requires the Python POT package in PyCall's Python
environment (see the installation instructions on the home page). The
command prints category means, sample variances and sample standard deviations,
as well as grouped mean and sample standard deviation tables. Programmatic
callers can include `examples/real_data.jl` and call `main_real_data`;
it returns subject-by-category probability matrices by default. Within scores
are row-normalized; zero-mass rows produce a warning and use the observed
opposite-base marginal. The lower-level optimizer's raw scores are unchanged.

The [paper](https://hal.science/hal-05517603) reports within-base tables 1 and
3 with four Y and six Z categories. This revised workbook merges the first two
categories on each side, producing three Y and five Z categories. The tables
below have the same *orientation and units* as the paper, but are not the
original tables and must not be presented as a reproduction of their values.

## Preparation

Run from the repository root with `julia --project=examples` in an environment with the package, `XLSX`,
`DataFrames`, `Flux`, and `Statistics`. The helper reads no files on its own.
The first sheet must have columns `database`, `X1`–`X5`, `Y`, and `Z`.
`X1` and `X4` are continuous; `X2`, `X3`, and `X5` are integer-coded
categorical variables. Base 1 has observed Y; base 2 has observed Z. Missing
outcomes are represented by `-1` internally. Only observed outcomes are passed
to the optimizer. This workflow requires complete covariates; missing or
unrecognized covariate and observed-outcome values are not silently imputed.

```julia
using XLSX, DataFrames, Flux, Statistics, OptimalTransportDataIntegration
include(joinpath(pwd(), "examples", "prepare_real_data.jl"))

data_path = get(ENV, "OTD_DATA_PATH", "/path/to/workbook.xlsx")
raw = DataFrame(XLSX.readtable(data_path, 1))
prepared = prepare_real_data(raw; method = :within)
A, B, X, YA, ZB = prepared.A, prepared.B, prepared.X, prepared.YA, prepared.ZB
nA, nB = nrow(A), nrow(B)
```

The maps are `T12 => 1`, `T3 => 2`, `T4 => 3` and `P12 => 1`,
`P3 => 2`, `P4 => 3`, `P5 => 4`, `P6 => 5`. Both pages map X5 codes
`3, 4, 5, 6, 12` to `1, 2, 3, 4, 5`, as requested. This differs from the
within attachment, which keeps the original codes. The within solver uses
numeric support distances to determine regularization neighbors, so recoding
can change its results; it is not merely cosmetic.

The support matrix has rows in A-then-B order and columns `X1`, `X4`, `X2`,
`X3`, `X5`: the continuous columns are divided at pooled quartiles; category
codes are retained. The preparation splits the bases before constructing the
matrix so it remains aligned even when workbook rows are interleaved; the
attachment indexes an already A-then-B matrix using original row indices.
The revised script also computes bin medians and FAMD
coordinates; `D_FAMD` is computed but the within solve sets `D = D_Gower`.
The same attachment later uses `coords_all2` as input to a separate
between-base comparison, overwriting its earlier one-hot comparison result.
Its FAMD cell calls an external `famd.R`, not supplied in this repository.
For a separately implemented alternative, see the
[FAMD guide](real_data_famd.md); its output is not claimed to match that script.

## Gower distance and optimization

```@docs
prepare_gower_distance
optimize_within_precomputed
```

The script selects the **raw** Gower distance, not FAMD, and sets `alpha = 0.1`,
`lambda = 0.1`, and `percent_closest = 1`. The paper reports `alpha = 0.4`
for its original analysis. Rows of `D` are A subjects and columns are B
subjects; support and outcome matrices use subjects as columns.

```julia
covariates = [:X1, :X2, :X3, :X4, :X5]
D = prepare_gower_distance(
    A[:, covariates], B[:, covariates];
    continuous = [:X1, :X4], categorical = [:X2, :X3, :X5],
)
XA = permutedims(X[1:nA, :])
XB = permutedims(X[(nA + 1):end, :])
within = optimize_within_precomputed(
    XA, XB, YA, ZB, D; alpha = 0.1, lambda = 0.1, percent_closest = 1.0,
)
```

This uses the maintained within solver's missing-support proxy marginals:
if a covariate support is absent from one base, the opposite base's covariate
mass is multiplied by the observed outcome marginal. It also uses the
maintained zero-neighbor cost and conditional-estimator rules instead of the
copied script's constraints and uniform conditional fallback. The conditional
estimates are divided by empirical observed joint mass, so with relaxed
constraints their rows are not guaranteed to sum to one. A zero row is
resolved by the package's first-class argmax tie-breaker. Consequently, these
outputs need not reproduce the copied implementation's results.

## Paper-style output tables

Table 1 has observed Y in A as rows and predicted Z as columns; table 3 has
observed Z in B as rows and predicted Y as columns. Each percentage uses the
**entire corresponding base** as denominator. The mean and sample standard
deviation summarize each subject's score for its predicted class within a
cell. Empty cells and singleton standard deviations are `missing`. Scores are
shown separately from counts; no aggregate values are supplied in this guide.
As explained above, relaxed within scores need not be normalized probabilities.

```julia
within_table_A = real_data_result_table(
    A.Y, within.prediction_za, 3, 5; scores = within.probabilities_za,
)
within_table_B = real_data_result_table(
    B.Z, within.prediction_yb, 5, 3; scores = within.probabilities_yb,
)
within_table_A, within_table_B
```

These are observed-versus-imputed category tables, not ground-truth confusion
matrices for the missing outcomes. The revised scripts do not specify a
validated three-by-five category crosswalk; do not infer an accuracy from a
diagonal or reuse the earlier four-by-six crosswalk.
