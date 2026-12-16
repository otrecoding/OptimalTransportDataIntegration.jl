# Optimal Transport for Statistical Matching

```@meta
CurrentModule = OptimalTransportDataIntegration
```

**Authors**: Valérie Garès, Jeremy Omer and Pierre Navaro.

**Affiliations**: IRMAR (Université de Rennes, INRIA, CNRS, INSA Rennes)

**Objective**: Integrate distinct datasets on the same population, sharing some variables but containing unique ones, to create a unified synthetic dataset.

**Proposed Methods**:
- Two approaches based on **Optimal Transport (OT)** theory:
  1. [`JointOTWithinBase`](@ref): Optimal transport of joint distributions of explanatory variables and outcomes **within** each data source.
  2. [`JointOTBetweenBases`](@ref): Optimal transport of joint distributions **between** data sources, with simultaneous estimation of predictive functions.

## 🔍 Introduction

### Context

- **Data Integration**: Combine heterogeneous data to improve the reliability of statistical analyses.
- **Statistical Matching (SM)**: Merge datasets with **distinct units** but shared/common variables.
- **Challenge**: Estimate relationships between variables not jointly observed (e.g., `Y` and `Z` conditional on `X`).

### Formalization

| Dataset       | covariables        | outcomes             |                      |
|---------------|--------------------|----------------------|----------------------|
| Dataset ``A`` | ``X^A`` (observed) | ``Y^A`` (observed)   | ``Z^A`` (unobserved) |
| Dataset ``B`` | ``X^B`` (observed) | ``Y^B`` (unobserved) | ``Z^B`` (observed)   |

**Goal**: Build a synthetic dataset where ``Y`` and ``Z`` are predicted for all units.

---

## 🛠️ Methods

### 1. JointOTWithinBase (JDOT-wi): Optimal Transport **Within** Datasets

- **Assumption**: Conditional distributions ``Y|X`` and ``Z|X`` are identical between ``A`` and ``B``.

- **Algorithm**:
   1. Estimate joint distributions ``\mu^{(X^A,Y^A)}`` and ``\mu^{(X^A,Z^A)}`` using empirical estimators.
   2. Solve an optimal transport problem to approximate ``\mu^{(X^A,Y^A,Z^A)}``.
   3. Predict ``Z^A`` and ``Y^B`` using optimized functions ``f`` and ``g``.

- **Advantages**:

  - Suitable for categorical variables.
  - Robust if the conditional distribution assumption holds.

- **Limitations**:

  - Requires discretization for continuous variables.
  - Sensitive to violations of the conditional distribution assumption.

---

### 2. JointOTBetweenBases (JDOT-be): Optimal Transport **Between** Datasets

- **Approach**: Transport the joint distribution ``(X, Y, Z)`` between ``A`` and ``B`` by simultaneously optimizing:
  - A transport plan ``\gamma``.
  - Predictive functions ``f`` (for ``Z^A``) and ``g`` (for ``Y^B``).

- **Cost Function**:

```math

c\big((x,y,z),(x',y',z')\big) = d(x,x') + \alpha_1 \mathcal{L}_Y(y,y') + \alpha_2 \mathcal{L}_Z(z,z')

```

**Optimization**: Alternate between:
1. Updating the transport plan ``\gamma``.
2. Optimizing functions ``f`` and ``g`` (e.g., neural networks).

**Advantages**:
- Handles imbalanced data via unbalanced optimal transport.
- Suitable for mixed data types (continuous/categorical).
- No strong CIA (Conditional Independence Assumption) required.

**Limitations**:
- High computational cost.
- Sensitive to hyperparameters (``\alpha_1, \alpha_2, \rho``).

---

## First example

### Installation

Launch the Julia REPL and enter the Pkg REPL by pressing `]`. To get back to the Julia REPL, press the backspace.

Upon entering the Pkg REPL, you should see the following prompt:

```julia-repl
(@v1.12) pkg>
```

To install the package from GitHub, use `add`:

```julia-repl
(@v1.12) pkg> add https://github.com/otrecoding/OptimalTransportDataIntegration.jl.git
     Cloning git-repo `https://github.com/otrecoding/OptimalTransportDataIntegration.jl.git`
    Updating git-repo `https://github.com/otrecoding/OptimalTransportDataIntegration.jl.git`
   Resolving package versions...
   Installed PythonOT ─ v0.1.6
    Updating `~/tmp/Project.toml`
```

After the package is installed, you need install POT the Python Optimal Transport library

```julia-repl
julia> using Conda
 │ Package Conda not found, but a package named Conda is available from a registry.
 │ Install package?
 │   (tmp) pkg> add Conda
 └ (y/n/o) [y]:
   Resolving package versions...
    Updating `~/tmp/Project.toml`
  [8f4d0f93] + Conda v1.10.3
    Manifest No packages added to or removed from `~/tmp/Manifest.toml`

julia> Conda.add("pot")
[ Info: Running `conda install -y pot` in root environment
Retrieving notices: done
Channels:
 - conda-forge
Platform: osx-64
Collecting package metadata (repodata.json): \
```

Now the package can be loaded into the Julia session:

```julia-repl
julia> using OptimalTransportDataIntegration

julia>
```

### Parameters

Create some defaults paramaters with [`DataParameters`](@ref).


```julia-repl
julia> params = DataParameters()
```

### Generators

You can generate continuous covariables ``X`` with [`ContinuousDataGenerator`](@ref) or
discrete covariables ``X`` with [`DiscreteDataGenerator`](@ref).

- Two scenarios:
  - **`scenario = 1`**: ``\mathbb{P}_{Z^A|X^A=x} = \mathbb{P}_{Z^B|X^B=x}`` (identical conditional distributions).
  - **`scenario = 2`**: ``\mathbb{P}_{Z^A|X^A=x} = \mathbb{P}_{Z^B|X^B=T(x)}`` (transformation ``T`` between domains).

```julia

rng = ContinuousDataGenerator(params)
data = generate(rng)

result = otrecod(data, JointOTWithinBase())
println(" within-r : $(accuracy(result)) ")

result = otrecod(data, JointOTBetweenBases())
println(" between-r : $(accuracy(result))")

result = otrecod(data, SimpleLearning())
println(" sl : $(accuracy(result))")
```

The simulator provided by the package generates a dataframe containing
the covariates ``X`` from databases ``A`` and ``B`` and the outcomes ``Y`` from
database ``A`` and ``Z`` from database ``B``. The [`otrecod`](@ref) function can be used
to obtain a recoded version of variable ``Y`` for database ``B`` and ``Z`` for
database ``A``. The [`accuracy`](@ref) function can be used to verify the quality
of the method. It gives you the error on ``Y``, ``Z`` and both outcomes.

### Real-data probability examples

The Timoun Cephalgy Dataset (La cohorte mère-enfant TIMOUN (Inserm / Irset))
example `examples/real_data.jl` returns probability
predictions by default for both within- and between-base methods.
The dataset is not included in or shareable through this repository. Users must
obtain their own workbook through authorized channels; the access or download
location is currently unknown and needs confirmation with the dataset custodians.
`main_real_data(path; method=:within)` returns a named tuple: `za_pred` contains predictions for Z in base A and
`yb_pred` for Y in base B. Each matrix has subjects in rows and outcome
categories in columns, ordered as `1:5` for Z and `1:3` for Y. The between
method applies softmax to its final network logits. The within method
normalizes the solver's potentially unnormalized scores by row; for a zero-mass
row it warns and uses the observed outcome marginal of the opposite base.

`za_summary` and `yb_summary` report the category, mean, sample variance and
sample standard deviation of each column across subjects. Variance uses the
`n-1` denominator, and both variance and standard deviation are `NaN` for a
single subject. The grouped summary tables group by the observed outcome and
most probable predicted category, reporting the mean and sample standard
deviation of that winning probability, rounded to two decimal places. These
are subject-level summaries, not bootstrap uncertainty estimates.
The workflow maps X5 codes 3, 4, 5, 6, and 12 to 1 through 5. Pass
`hard_labels=true` to the example function to
return the most probable category per subject instead; summaries still use the
full probabilities. The package's existing `otrecod` hard-label API is unchanged.
The example requires its `examples` environment and a suitable local input file;
see the [within-base guide](real_data_experiment.md) for setup.

The package provides two optimal-transport recoding methods, each with a
dedicated guide: [transport within a data source](joint_ot_within_base.md)
and [transport between data sources](joint_ot_between_bases.md). Their
variants are documented below and in the linked API references. Paper names
refer to [*Optimal transport for statistical matching*](https://hal.science/hal-05517603).

- **Within-base OT** ([`JointOTWithinBase`](@ref)): Regularized OT matching of
  covariate-outcome distributions within each dataset (**JDOT-wi-r**). It
  automatically uses the discrete or continuous covariate implementation;
  both are described in the [within-base guide](joint_ot_within_base.md).
- **Between-bases OT** ([`JointOTBetweenBases`](@ref)): Regularized unbalanced
  OT for discrete covariates (**JDOT-be-r-un**), with these variants:
  - [`JointOTBetweenBasesDiscreteOrdered`](@ref): One-hot categorical outcomes
    and prediction-loss refinement; an implementation variant of JDOT-be-r-un.
  - [`JointOTBetweenBasesWithPredictors`](@ref): Alternates OT with neural-network
    prediction for discrete or continuous covariates (**JDOT-be-xyz**).
  - [`JointOTBetweenBasesJDOT`](@ref): Jointly learns outcome predictors and
    outcome-specific transport plans for continuous data (**JDOT-base**).
  - [`JointOTDABetweenBasesCovariables`](@ref): Aligns covariate distributions
    with OT, then trains predictors on transported covariates (**OTDA baryFit**).
  - [`JointOTDABetweenBasesOutcomes`](@ref): Transports outcome class
    proportions using a covariate-based OT plan (**OTDA labelProp**).
  - [`JointOTDABetweenBasesOutcomesWithPredictors`](@ref): Combines outcome
    alignment with neural-network predictors (**OTDA labelFit**).
  - [`JointOTBetweenBasesWithoutOutcomes`](@ref): Matches covariates and learns
    outcome predictors from covariates alone (JDOT-be with ``Y=f(X)`` and
    ``Z=g(X)``).

For implementation details and method parameters, see the [between-bases
guide](joint_ot_between_bases.md). [`SimpleLearning`](@ref) is also
available as a non-OT baseline, using two supervised neural networks to predict
the missing outcomes (**Simple learning**).

## Simulation data generation

For the revised real-data workflows, see the
[within-base experiment](real_data_experiment.md) and
[between-base experiment](real_data_between.md).

```@autodocs
Modules = [OptimalTransportDataIntegration]
Pages=["data_parameters.jl", "generate_continuous_data.jl", "generate_discrete_data.jl"]
```

## Recoding methods

```@autodocs
Modules = [OptimalTransportDataIntegration]
Pages=["otrecod.jl"]
```

## Helper functions

```@docs
prediction_stats
Gower
```

```@docs
accuracy
```

```@docs
confusion_matrix
```

```@docs
compute_pred_error!
```

```@index
```
