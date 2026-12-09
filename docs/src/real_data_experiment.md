# Real-data statistical matching experiments

```@meta
CurrentModule = OptimalTransportDataIntegration
```

This guide covers data preparation, the **within** method, three **between**
comparisons (one-hot covariates, FAMD coordinates, and a Gower cost), and a
search for `reg_m1` and `reg_m2` based on covariate reconstruction.

The package functions replace the explicit LP and training-loop implementations.
The code cells show how to call them and inspect their outputs; no results from
the real-data workbook are included.

## Environment and data loading

The project provides the package and its main dependencies. Reading the workbook
requires `XLSX`, computing FAMD coordinates requires `MultivariateStats`, and
frequency tables use `FreqTables`.

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
Pkg.add(["XLSX", "MultivariateStats", "FreqTables"])
```

```julia
using CategoricalArrays
using DataFrames
using Distances
using Flux
using FreqTables
using MultivariateStats
using OptimalTransportDataIntegration
using Statistics
using StatsBase

include(joinpath(pwd(), "examples", "read_real_data.jl"))
include(joinpath(pwd(), "examples", "discretize.jl"))
```

## Generating artificial input data

The examples can also be exercised with a reproducible, entirely artificial
workbook. Its distributions are illustrative and are not representative of any
real population. The generator creates the required `database`, `X1`–`X5`,
`Y`, and `Z` columns; `X1` and `X4` are continuous, while the other covariates
are category codes. It records `Y` only in base A and `Z` only in base B,
using `-1` for the unavailable outcome. The generated `X5` values exclude 2
and 9, so the real-data reader's cleaning step leaves them unchanged.

```shell
julia --project=. examples/generate_synthetic_real_data.jl \
  --n-a 200 --n-b 200 --seed 42 \
  --output examples/synthetic_real_data.xlsx
```

The output path defaults to `examples/synthetic_real_data.xlsx`. Existing
files are never overwritten; choose a different `--output` path if that file
already exists. To use the generated workbook, set `data_path` in the
data-loading cell below to its path; the same reader handles either workbook:

```julia
data_path = "examples/synthetic_real_data.xlsx"
data = read_data(data_path)
```

`read_data()` applies the shared data-cleaning steps: missing outcomes become
`-1`, rows with `X5 = 9` are removed, and `X5 = 2` is merged into `X5 = 1`.
Missing-value counts can be checked without displaying individual records:

```julia
data_path = joinpath(pwd(), "examples", "data.xlsx")
# Set data_path to "examples/synthetic_real_data.xlsx" to use artificial input.
data = read_data(data_path)
describe(data, :nmissing)

dba = subset(data, :database => ByRow(==(1)))
dbb = subset(data, :database => ByRow(==(2)))
nA, nB = nrow(dba), nrow(dbb)

Ylevels = 1:4
Zlevels = 1:6
YA = Flux.onehotbatch(dba.Y, Ylevels)
ZB = Flux.onehotbatch(dbb.Z, Zlevels)
```

Base A has observed `Y`, and base B has observed `Z`. The optimization functions
receive only these observed outcomes.

## Discrete supports and one-hot encoding

`discretize` constructs `X` by assigning `X1` and `X4` to bins defined by pooled
quartiles; `X2`, `X3`, and `X5` retain their cleaned category codes. `Xmdn`
replaces the two continuous variables with the median of each bin. It is kept as
an alternative representation but is not used in the calls below. `X_hot` is
used for the discrete **between** comparison.

```julia
X, Xmdn = discretize(data)
@assert size(X, 1) == nA + nB

X_hot = one_hot_encoder(X)
X_hot_df = DataFrame(
    X_hot,
    Symbol.("X" .* string.(1:size(X_hot, 2))),
)
data_AB = vcat(dba, dbb)
```

`discretize` orders rows by base, A then B. Preserve this order in matrices
passed to the optimizers. Outcome matrices have one subject per column and one
class per row.

## Gower distance and FAMD coordinates

The workflow uses Gower distance on raw covariates and also computes Euclidean
distances between FAMD coordinates for the **within** method. The matrices have
separate names so the selected distance is explicit.

```@docs
prepare_gower_distance
```

```julia
cols = names(dba, r"^X")
A_values = dba[:, cols]
B_values = dbb[:, cols]
for name in ["X2", "X3", "X5"]
    levels = union(unique(dba[!, name]), unique(dbb[!, name]))
    dba[!, name] = categorical(dba[!, name], levels = levels)
    dbb[!, name] = categorical(dbb[!, name], levels = levels)
end
for name in ["X1", "X4"]
    dba[!, name] = Float64.(dba[!, name])
    dbb[!, name] = Float64.(dbb[!, name])
end

A = dba[:, cols]
B = dbb[:, cols]
D_gower = prepare_gower_distance(
    A, B; continuous = [:X1, :X4], categorical = [:X2, :X3, :X5]
)
@assert size(D_gower) == (nA, nB)
```

FAMD preprocessing standardizes continuous variables and weights categorical
indicators before PCA. The transformation below follows the maintained
implementation in `real_data_with_within_method.jl`: continuous variables have
unit population variance, and categorical indicators are centered and divided
by the square root of their category frequency. This differs from uncentered
indicators and sample-standard-deviation scaling, so resulting coordinates and
predictions may differ. The number of components is limited to the available
active dimensions, up to 13.

```julia
famd_data = vcat(A, B)
continuous_cols = [:X1, :X4]
categorical_cols = [:X2, :X3, :X5]

df_cont_std = DataFrame()
for column in continuous_cols
    values = Float64.(famd_data[!, column])
    scale = std(values; corrected = false)
    iszero(scale) && throw(ArgumentError("FAMD column $column is constant"))
    df_cont_std[!, column] = (values .- mean(values)) ./ scale
end

df_dummy_famd = DataFrame()
for column in categorical_cols
    values = categorical(famd_data[!, column])
    for level in levels(values)
        p = mean(values .== level)
        indicator = Float64.(values .== level)
        name = Symbol(column, "_", level)
        df_dummy_famd[!, name] = (indicator .- p) ./ sqrt(p)
    end
end

Xn = hcat(Matrix(df_cont_std), Matrix(df_dummy_famd))
ncomp = min(13, size(Xn, 1) - 1, size(Xn, 2) - length(categorical_cols))
ncomp > 0 || throw(ArgumentError("FAMD has no active dimensions"))
famd_model = fit(PCA, Xn'; maxoutdim = ncomp)
coords_all = MultivariateStats.transform(famd_model, Xn')'

XA_famd = Float32.(permutedims(coords_all[1:nA, :]))
XB_famd = Float32.(permutedims(coords_all[(nA + 1):end, :]))
@assert size(XA_famd, 2) == nA
@assert size(XB_famd, 2) == nB

# Cost conventions for the between-predictor calls below.
normalize_cost(cost) = iszero(maximum(cost)) ? zeros(Float32, size(cost)) :
                       Float32.(cost ./ maximum(cost))
C0_famd = normalize_cost(pairwise(SqEuclidean(), XA_famd, XB_famd; dims = 2))
C0_gower = normalize_cost(D_gower .^ 2)
```

`D_gower` is the raw Gower distance. `C0_gower` is its square, max-normalized;
`C0_famd` is squared Euclidean distance on FAMD coordinates, max-normalized.
Both are $n_A \times n_B$: rows are A subjects and columns are B subjects.
The **within** call below uses FAMD distance. The maintained example also
supports Gower as an explicit alternative; select `D_gower` in that call to use
it.

## Within-base optimal transport

```@docs
optimize_within_precomputed
```

The **within** LP aggregates identical discrete support values in `X`. The
precomputed `D` matrix supplies the cross-base subject distances used to build
the outcome-pair costs. The call below uses FAMD distance:

```julia
XA_within = Matrix{Int}(permutedims(X[1:nA, :]))
XB_within = Matrix{Int}(permutedims(X[(nA + 1):end, :]))
D_within = pairwise(Euclidean(), XA_famd, XB_famd; dims = 2)

within_result = optimize_within_precomputed(
    XA_within, XB_within, YA, ZB, D_within;
    alpha = 0.4,
    lambda = 0.1,
    percent_closest = 1.0,
)

predZA = within_result.prediction_za
predYB = within_result.prediction_yb
```

To use the Gower alternative, replace
`D_within` with `D_gower`; do not change the discrete support or the algorithm.
Naming the matrices makes the selected distance explicit.

The **within** output includes the `Y`-by-predicted-`Z` table as percentages
and, for comparison, its reverse. Maximum prediction probabilities in both
directions are summarized by `(observed outcome, predicted outcome)`. The
following cells show these outputs without including real-data values:

```julia
tab_within_Z = FreqTables.freqtable(dba.Y, predZA)
tab_within_Y = FreqTables.freqtable(dbb.Z, predYB)
round.(tab_within_Z ./ sum(tab_within_Z) .* 100; digits = 2)
tab_within_Y
```

```julia
function confidence_summary(truth, prediction, probabilities)
    max_probability = vec(maximum(probabilities; dims = 2))
    result = DataFrame(
        observed = truth,
        predicted = prediction,
        max_probability = max_probability,
    )
    return combine(
        groupby(result, [:observed, :predicted]),
        :max_probability => (x -> round(mean(x), digits = 2)) => :mean_probability,
        :max_probability => (x -> round(std(x), digits = 2)) => :std_probability,
    )
end

confidence_ZA = confidence_summary(dba.Y, predZA, within_result.probabilities_za)
confidence_YB = confidence_summary(dbb.Z, predYB, within_result.probabilities_yb)
confidence_ZA, confidence_YB
```

The education-category crosswalk is `Y1 → Z1`, `Y2 → Z2`, `Y3 → Z3`, and
`Y4 → {Z4, Z5, Z6}`. Since the final three Z categories all correspond to Y4,
accuracy should use this grouping rather than an ambiguous diagonal term:

```julia
z_to_y = [1, 2, 3, 4, 4, 4]
function crosswalk_accuracy(predicted_ZA, predicted_YB)
    return (
        coarse_accuracy_ZA = mean(z_to_y[predicted_ZA] .== dba.Y),
        coarse_accuracy_YB = mean(predicted_YB .== z_to_y[dbb.Z]),
    )
end
crosswalk_accuracy(predZA, predYB)
```

## Between-base transport: one-hot covariates

The first **between** comparison uses one-hot discrete covariates and
`JointOTBetweenBases`. This is an existing package method, so call it through
the standard dispatcher:

```julia
data_onehot = hcat(X_hot_df, data_AB[:, [:Y, :Z, :database]])
between_onehot = otrecod(
    data_onehot,
    JointOTBetweenBases(
        reg = 0.001,
        reg_m1 = 0.01,
        reg_m2 = 0.01,
        Ylevels = collect(Ylevels),
        Zlevels = collect(Zlevels),
    ),
)

tab_onehot_Z = FreqTables.freqtable(dba.Y, between_onehot.za_pred)
tab_onehot_Y = FreqTables.freqtable(dbb.Z, between_onehot.yb_pred)
tab_onehot_Z, tab_onehot_Y
crosswalk_accuracy(between_onehot.za_pred, between_onehot.yb_pred)
```

## Between-base transport: FAMD coordinates

The FAMD coordinates are supplied to `JointOTBetweenBasesWithPredictors`. The
precomputed-input function below reuses the same algorithm and receives its
initial cost matrix $C_0$ explicitly instead of recomputing it internally.

```@docs
optimize_between_precomputed
```

```julia
alpha1 = 1 / length(Ylevels)
alpha2 = 1 / length(Zlevels)
between_famd = optimize_between_precomputed(
    XA_famd, XB_famd, YA, ZB, C0_famd;
    reg = 0.001,
    reg_m1 = 0.01,
    reg_m2 = 0.01,
    alpha1,
    alpha2,
)
yb_famd, za_famd = between_famd

tab_famd_Z = FreqTables.freqtable(dba.Y, za_famd)
tab_famd_Y = FreqTables.freqtable(dbb.Z, yb_famd)
tab_famd_Z, tab_famd_Y
crosswalk_accuracy(za_famd, yb_famd)
```

The weights $1/|Y|$ and $1/|Z|$ use inverse class counts for the cross-entropy
terms; they are not presented as optimized weights.

## Between-base transport: Gower cost

The Gower variant trains two predictors on `[X; Y]` in base A and `[X; Z]` in
base B, then updates the transport cost at each iteration.
`optimize_between_precomputed` runs the package algorithm, using raw covariates
as features and the Gower cost prepared above. This replaces duplicated BCD
loops, Flux models, and loss code.

```julia
XA_raw = Float32.(permutedims(Matrix(A_values)))
XB_raw = Float32.(permutedims(Matrix(B_values)))
between_gower = optimize_between_precomputed(
    XA_raw, XB_raw, YA, ZB, C0_gower;
    reg = 0.001,
    reg_m1 = 0.01,
    reg_m2 = 0.01,
    iterations = 10,
    learning_rate = 0.01,
    batchsize = 444,
    epochs = 1000,
    hidden_layer_size = 10,
    alpha1,
    alpha2,
)
yb_gower, za_gower = between_gower

tab_gower_Z = FreqTables.freqtable(dba.Y, za_gower)
tab_gower_Y = FreqTables.freqtable(dbb.Z, yb_gower)
tab_gower_Z, tab_gower_Y
crosswalk_accuracy(za_gower, yb_gower)
```

The weights are set to $1/|Y|$ and $1/|Z|$. The training hyperparameters use a
reference configuration and are not the result of a parameter search.

## Covariate transport: selecting `reg_m1` and `reg_m2`

The search grid for `reg_m1` and `reg_m2` is `[0.01, 0.1, 0.5, 1.0]`, with
`reg = 0.001`. For each coupling, the script reconstructs covariates in B from
those in A and computes the Gower reconstruction cost. A candidate is invalid
if any subject in B has no transported mass. This criterion selects
covariate-reconstruction parameters; it does not measure outcome accuracy.

```julia
include(joinpath(pwd(), "examples", "optimize_real_data_gower.jl"))

gower_search = optimize_real_data_gower(
    data;
    reg_m1_list = [0.01, 0.1, 0.5, 1.0],
    reg_m2_list = [0.01, 0.1, 0.5, 1.0],
    reg = 0.001,
)

sort(DataFrame(gower_search.candidates), :cost)
gower_search.best
```

When run, the script prints each cost or invalid-mass status, then the best
valid parameter pair. This guide does not state any candidate or cost values.

## Methodological notes and outputs

- The **within** computation uses FAMD distances between subjects; raw Gower
  distance is available as an alternative. Keeping `D_gower` and `D_within`
  separate makes this choice explicit.
- FAMD preprocessing centers categorical indicators and uses population
  variance for continuous variables. Compared with uncentered indicators and
  sample-standard-deviation scaling, coordinates and results may differ.
- The three **between** analyses are distinct: one-hot covariates with
  `JointOTBetweenBases`, FAMD features with an FAMD-derived initial cost, and
  raw features with a Gower-derived initial cost.
- The Gower variant uses the package's probability-based cross-entropy on
  softmax outputs, with numerical protection. It differs from a threshold-style
  loss that treats outputs as exactly 1 or not 1.
- Outputs include observed-versus-predicted frequency tables, prediction-
  confidence summaries, and covariate reconstruction costs. The cells show how
  to produce them without displaying, saving, or assuming real-data results.
