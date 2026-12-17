# Real-data experiment: between-base transport

```@meta
CurrentModule = OptimalTransportDataIntegration
```

This page describes between-base transport for the Timoun Cephalgy Dataset. The
[within-base page](real_data_experiment.md) explains the revised schema and
its distinction from the paper's original four-by-six outcome tables.
Paper tables 2 and 4 use the between method; their orientations are observed
Y in A versus predicted Z, and observed Z in B versus predicted Y. They are
overall base percentages with means and standard deviations of the predicted
class probabilities. The revised categories are three-by-five, so these
results are not the original paper tables.

The TIMOUN dataset is not included in or shareable through this repository.
Provide your own workbook obtained through authorized channels; the access or
download location is currently unknown and needs confirmation with the dataset
custodians.

For an executable version, run
`julia --project=examples examples/real_data.jl between /path/to/workbook.xlsx` from
the repository root after instantiating the example environment as described on
the within-base page. It prints per-category
means, sample variances and sample standard deviations as well as grouped
mean and sample standard deviation tables, and does not modify the workbook.

## Input and distance

From the repository root:

```julia
using XLSX, DataFrames, Flux, Statistics, OptimalTransportDataIntegration
include(joinpath(pwd(), "examples", "prepare_real_data.jl"))

data_path = get(ENV, "OTD_DATA_PATH", "/path/to/workbook.xlsx")
raw = DataFrame(XLSX.readtable(data_path, 1))
prepared = prepare_real_data(raw; method = :between)
A, B, YA, ZB = prepared.A, prepared.B, prepared.YA, prepared.ZB
nA, nB = nrow(A), nrow(B)
```

The observed Y labels `T12`, `T3`, `T4` map to `1:3`, and Z labels `P12`,
`P3`, `P4`, `P5`, `P6` map to `1:5`. The between script maps X5 codes
`3, 4, 5, 6, 12` to `1:5`; X2 and X3 retain their parsed numeric codes.
The initial Gower matrix uses pooled continuous ranges and categorical
equality. Predictor features are the five numeric covariate codes, in
`X1`–`X5` order, rather than one-hot features.

```julia
covariates = [:X1, :X2, :X3, :X4, :X5]
D = prepare_gower_distance(
    A[:, covariates], B[:, covariates];
    continuous = [:X1, :X4], categorical = [:X2, :X3, :X5],
)
scale = maximum(abs2, D)
C0 = iszero(scale) ? zeros(Float32, size(D)) : Float32.(D .^ 2 ./ scale)
XA = Float32.(permutedims(Matrix(A[:, covariates])))
XB = Float32.(permutedims(Matrix(B[:, covariates])))
```

`D` and `C0` have shape `nA × nB`; predictor features have shape
`5 × nA` and `5 × nB`, and outcomes have shapes `3 × nA` and `5 × nB`.
The between attachment computes FAMD coordinates and `D_FAMD`, but the
reconstruction search and predictor loop both use `D_Gower`; the FAMD
coordinates are not consumed by those steps. The within attachment separately
passes FAMD coordinates to a between-method comparison; it does not use
`D_FAMD` for its within solve. Both FAMD cells call an external `famd.R`,
which is not supplied; this Gower analysis does not need it.

## Covariate reconstruction search

The script searches the Cartesian product of `[0.01, 0.1, 0.5, 1.0]` for
the two marginal penalties with `reg = 0.001`. It transports each A covariate
to B: continuous values by weighted averaging, categorical values by modal
transported category. It then minimizes the sum of Gower distances between
the reconstructed and observed B covariates. This is a covariate criterion,
not outcome accuracy. The implementation uses named columns and rejects
zero-mass reconstructions rather than silently dividing by zero.

```julia
include(joinpath(pwd(), "examples", "optimize_real_data_gower.jl"))
data_AB = vcat(A, B)
search = optimize_real_data_gower(
    data_AB; reg_m1_list = [0.01, 0.1, 0.5, 1.0],
    reg_m2_list = [0.01, 0.1, 0.5, 1.0], reg = 0.001,
)
sort(DataFrame(search.candidates), :cost)
search.best
```

This grid can be expensive. The script's subsequent predictor run fixes both
penalties to `0.01`, independently of the search's returned best pair.

## Predictor-based transport

```@docs
optimize_between_precomputed
```

The following preserves the revised script's declared weights and training
parameters. `alpha1` weights Y loss and `alpha2` weights Z loss.

```julia
between = optimize_between_precomputed(
    XA, XB, YA, ZB, C0;
    reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
    iterations = 10, learning_rate = 0.01, batchsize = 444,
    epochs = 1000, hidden_layer_size = 10, alpha1 = 1e-7, alpha2 = 2,
    return_probabilities = true,
)
```

The package uses the squared, max-normalized `C0` in every iteration and can
stop early on its convergence criteria. The supplied copied loop initially
uses the squared normalized distance but subsequently adds losses to raw
`D`, and always runs all ten iterations. Therefore this call is a maintained
alternative, not an exact reproduction of that loop. The methods have no
fixed random seed in the attachment; set `Random.seed!` explicitly before the
call if repeatability is needed.

## Paper-style output tables

```julia
between_table_A = real_data_result_table(
    A.Y, between.prediction_za, 3, 5; scores = between.probabilities_za,
)
between_table_B = real_data_result_table(
    B.Z, between.prediction_yb, 5, 3; scores = between.probabilities_yb,
)
between_table_A, between_table_B
```

Each cell reports counts, a percentage of the entire corresponding base, and
the mean and sample standard deviation of the predicted class probability.
Empty cells and singleton standard deviations are `missing`. These are
observed-versus-imputed category tables, not ground-truth confusion matrices.
No validated revised three-by-five crosswalk is given, so no accuracy is inferred.

## Comparisons in the within attachment

The within attachment also runs a distinct between-base comparison on
one-hot encodings of the discretized support. It then runs a second comparison
on FAMD coordinates and overwrites the first result before displaying its
tables. The first can be run separately as follows; it is not the raw-Gower
predictor analysis above:

```julia
X_hot = one_hot_encoder(prepared.X)
data_onehot = hcat(
    DataFrame(X_hot, Symbol.("X" .* string.(1:size(X_hot, 2)))),
    data_AB[:, [:Y, :Z, :database]],
)
onehot = otrecod(
    data_onehot, JointOTBetweenBases(
        reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
        Ylevels = 1:3, Zlevels = 1:5,
    ),
)
onehot_table_A = real_data_result_table(A.Y, onehot.za_pred, 3, 5)
onehot_table_B = real_data_result_table(B.Z, onehot.yb_pred, 5, 3)
onehot_table_A, onehot_table_B
```

The separate FAMD comparison requires the missing `famd.R` and its exact
transformation; substituting another implementation could change distances
and results. It cannot be reproduced from the supplied scripts alone.
See the [FAMD guide](real_data_famd.md) for a separate FactoMineR alternative.
