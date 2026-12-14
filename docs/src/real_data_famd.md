# FAMD alternatives for real-data matching

Factor analysis of mixed data (FAMD) provides coordinates for mixed numeric
and categorical covariates. These examples are **alternatives**, not a change
to the Gower-based [within](real_data_experiment.md) or
[between](real_data_between.md) analyses for the Timoun Cephalgy Dataset. They use its schema and
the same X5 recoding described there. No real data or results are supplied.

The supplied historical scripts computed FAMD with an unavailable `famd.R`.
The new standalone `examples/famd_coordinates.R` uses FactoMineR; without
the original R code, numerical equivalence cannot be established.

## Install and run R separately

Install R and its `FactoMineR` package once in your own environment:

```shell
Rscript -e 'install.packages("FactoMineR", repos="https://cloud.r-project.org")'
```

From the repository root, the standalone command accepts an input CSV, a
new output CSV, and a requested number of components:

```shell
Rscript examples/famd_coordinates.R covariates.csv coordinates.csv 5
```

The input must contain exactly `row_id,X1,X2,X3,X4,X5` in that order. `X1`
and `X4` are numeric; `X2`, `X3`, and `X5` are categorical factors, even if
their codes are numeric. `row_id` is an alignment identifier, not a feature.
Outcomes and `database` must not be included as FAMD predictors. Missing,
non-finite, or constant covariates are rejected, as are duplicate row IDs.
Components must be positive and no greater than the smaller of pooled
sample size minus one and the active dimension count (two continuous
variables plus the sum of categorical levels minus one per factor). Reduce
the requested count if the script reports a bound or the fit is degenerate.
The output preserves input row order, contains `row_id,Dim1,...`, and refuses
to overwrite an existing file.

## Export pooled data and import coordinates in Julia

Run this example from the repository root using `julia --project=examples`
after instantiating the example environment as described on the within page.
The preparation uses the same
outcome mapping and X5 recoding as the between page. A and B are concatenated
before fitting **one** FAMD; the returned IDs are checked before splitting.
The temporary files contain covariates, so use a trusted local machine and
temporary directory. The `mktempdir` block removes them after the run. R runs
as a separate process, not through RCall.

```julia
using XLSX, CSV, DataFrames, Distances, Flux, OptimalTransportDataIntegration
include(joinpath(pwd(), "examples", "prepare_real_data.jl"))

data_path = get(ENV, "OTD_DATA_PATH", "/path/to/workbook.xlsx")
raw = DataFrame(XLSX.readtable(data_path, 1))
prepared = prepare_real_data(raw; method = :between)
A, B, YA, ZB = prepared.A, prepared.B, prepared.YA, prepared.ZB
nA, nB = nrow(A), nrow(B)
covariates = [:X1, :X2, :X3, :X4, :X5]
ncomponents = 5 # Choose a valid value for the pooled data.

coordinates = mktempdir() do directory
    pooled = vcat(A[:, covariates], B[:, covariates])
    insertcols!(pooled, 1, :row_id => collect(1:(nA + nB)))
    input = joinpath(directory, "covariates.csv")
    output = joinpath(directory, "coordinates.csv")
    CSV.write(input, pooled)
    run(`Rscript $(joinpath(pwd(), "examples", "famd_coordinates.R")) $input $output $ncomponents`)
    result = CSV.read(output, DataFrame)
    result.row_id == collect(1:(nA + nB)) || error("FAMD row order changed")
    names(result) == vcat("row_id", ["Dim$i" for i in 1:ncomponents]) ||
        error("Unexpected FAMD coordinate columns")
    values = Matrix{Float32}(result[:, Not(:row_id)])
    size(values) == (nA + nB, ncomponents) && all(isfinite, values) ||
        error("Invalid FAMD coordinate matrix")
    values
end
XA_famd = permutedims(coordinates[1:nA, :])
XB_famd = permutedims(coordinates[(nA + 1):end, :])
```

The matrices `XA_famd` and `XB_famd` have components as rows and subjects
as columns. Their rows are paired with `YA` and `ZB` via the prepared A/B
ordering, not the original workbook row numbers.

## Two independent choices for between-base optimization

First compute both cost matrices. `D_famd` is Euclidean distance between
FAMD coordinates; `C0_famd` is its square divided by its maximum, as required
by `optimize_between_precomputed`. The raw Gower distance is also squared and
max-normalized for use as a between cost. The all-zero case stays zero.

```julia
D_famd = pairwise(Euclidean(), XA_famd, XB_famd; dims = 2)
D_gower = prepare_gower_distance(
    A[:, covariates], B[:, covariates];
    continuous = [:X1, :X4], categorical = [:X2, :X3, :X5],
)
famd_scale = maximum(abs2, D_famd)
gower_scale = maximum(abs2, D_gower)
C0_famd = iszero(famd_scale) ? zeros(Float32, nA, nB) : Float32.(D_famd .^ 2 ./ famd_scale)
C0_gower = iszero(gower_scale) ? zeros(Float32, nA, nB) : Float32.(D_gower .^ 2 ./ gower_scale)
XA_raw = Float32.(permutedims(Matrix(A[:, covariates])))
XB_raw = Float32.(permutedims(Matrix(B[:, covariates])))
```

**FAMD as predictor features:** retain the Gower cost and change only the
predictor representation.

```julia
features_result = optimize_between_precomputed(
    XA_famd, XB_famd, YA, ZB, C0_gower;
    reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
    alpha1 = 1e-7, alpha2 = 2, return_probabilities = true,
)
```

**FAMD as the initial transport cost:** retain the raw numeric predictor
features and substitute `C0_famd`. The iterative method subsequently updates
the cost using prediction losses; this is not a permanently fixed FAMD cost.

```julia
cost_result = optimize_between_precomputed(
    XA_raw, XB_raw, YA, ZB, C0_famd;
    reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
    alpha1 = 1e-7, alpha2 = 2, return_probabilities = true,
)
```

These are separate, potentially expensive runs. Keep other hyperparameters and
random seeds controlled when comparing them. To change both representations,
use `XA_famd`, `XB_famd` **and** `C0_famd` in one call. For a within-base
alternative, pass the **unsquared** `D_famd` to
`optimize_within_precomputed` while retaining the discretized integer supports
from the within page; this changes its outcome-pair distance, not its support
or regularization-neighbor metric.
