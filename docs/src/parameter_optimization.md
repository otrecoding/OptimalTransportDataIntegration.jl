# Parameter optimization

The repository includes **simulation-based grid searches** for a small subset of
method parameters. They are experiment scripts, not a general-purpose tuner:
they generate data with known outcomes, run each candidate configuration, and
write the resulting accuracies to CSV files.

Experiments print completed/total work and elapsed time to standard error.
Parallel parameter searches report completed candidate batches from the master;
each candidate can take a long time because it contains multiple simulations.
Already running processes need to be restarted to use updated reporting.

## Parameters covered by the experiments

| Method and data | Parameters varied | Candidate values |
|---|---|---|
| `JointOTWithinBase`, discrete or continuous covariates | `alpha`, `lambda` | `alpha = 0:0.1:2`, `lambda = 0:0.1:1` |
| `JointOTBetweenBases`, discrete covariates | `reg`, with `reg_m1 = reg_m2` | `reg = [0.001, 0.01, 0.1, 1.0]`; each marginal relaxation in `[0.01, 0.05, 0.1, 0.25, 0.5, 0.75]` |
| `JointOTBetweenBasesWithPredictors`, continuous covariates | `reg`, with `reg_m1 = reg_m2` | Same values as the discrete between-bases search |

These are the grids in [`experiments/best_parameters.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/best_parameters.jl).
Its default entry point runs only the continuous
`JointOTBetweenBasesWithPredictors` search, for both scenarios and 100 newly
generated datasets per scenario. It writes per-dataset scores to
`best_parameters_between_continuous.csv` in the current directory and refuses
to overwrite an existing file. The earlier within and discrete search
functions remain available for explicit calls.

The default search reads the fixed scenario-specific cross-entropy weights
from [`experiments/alpha_weights.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/alpha_weights.jl):
`alpha1=2.5, alpha2=0.0` for scenario 1 and `alpha1=3.0, alpha2=0.0` for
scenario 2. These settings were selected from validation results at `delta=0.0`,
not independently validated test results. Optional CLI overrides apply to both scenarios:

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  julia --project experiments/best_parameters.jl \
  --nsimulations 100 --seed 20261210 --workers 4 \
  --output best_parameters_between_continuous.csv
```

`--workers` defaults to at most 4; set it to `0` to run sequentially or another
nonnegative number to choose a different pool size. `--nsimulations` and
`--seed` can be reduced or changed for a smaller reproducible run. The default
seed is `20261210`, distinct from the alpha
tuning scripts' discrete validation seeds. The search generates its own
continuous datasets and does not load or reuse those validation datasets.
Within each scenario, all parameter candidates see the same generated
datasets and matched model-training seeds, supporting paired comparisons.
Repeating a run with the same seed and environment reproduces the data and
training seeds; numerical results may still vary across software or hardware
environments. Workers are local Julia processes and are started and stopped by
the script; only workers created by this invocation are removed. Workers use
one Julia thread by default; `OTDI_WORKER_THREADS` overrides this. Worker
OpenBLAS, MKL and OpenMP thread counts default to 1 unless their environment
variables are set. The default worker count reserves the master's Julia or BLAS
threads and respects `SLURM_CPUS_PER_TASK` when set. It may fall to zero.
Other scheduler or container CPU limits and available memory are not detected:
choose an explicit worker count within the allocation and memory budget.
For alpha-tuning scripts, pass the desired worker count as the final positional
argument instead of `--workers`. On a machine with six available logical CPUs,
the command above uses four single-threaded workers plus the master; reduce
the count if the actual allocation or memory budget requires it. Running jobs
are unchanged.
For example, launch alpha tuning with:

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  julia --project experiments/tune_alpha_weights.jl 100 20261123 1000 0 4
```

Julia's master thread count must be set at launch; the scripts cannot change it
after Julia starts. Thread-count environment variables used by the default
worker calculation must be positive integers.

The result CSV records the method, scenario, fixed weights, random seeds,
candidate parameters, and per-simulation accuracies. To compare candidates,
aggregate the overall accuracy by scenario and parameter pair, then sort by
descending mean; also inspect the separate `accuracy_yb` and `accuracy_za`
means before selecting a pair. For example:

```julia
using CSV, DataFrames, Statistics

results = CSV.read("best_parameters_between_continuous.csv", DataFrame)
means = combine(
    groupby(results, [:scenario, :reg, :reg_m1, :reg_m2]),
    :accuracy => mean => :mean_accuracy,
    :accuracy_yb => mean => :mean_accuracy_yb,
    :accuracy_za => mean => :mean_accuracy_za,
)
sort!(means, :mean_accuracy; rev = true)
```

These are search-set simulation means, not an independent final accuracy
estimate. Confirm a selected pair using fresh simulations with a different
seed. The continuous experiment presets were selected by mean overall accuracy
from 100 simulations per candidate with seed `20261210`: `(reg, reg_m)` is
`(0.001, 0.01)` for scenario 1 and `(0.01, 0.75)` for scenario 2. Both
scenario 1 values are at the lower edges of the searched grid, while the
scenario 2 `reg_m` is at its upper edge.

[`experiments/best_reg_m.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/best_reg_m.jl)
provides a narrower sensitivity experiment for continuous
`JointOTBetweenBasesWithPredictors`: it fixes `reg = 0.001`, varies equal
marginal relaxations `reg_m1 = reg_m2` from `0.0001` to `0.05`, and evaluates
four covariate-mean shifts with 100 simulations per shift. It writes
`best_reg_m_values_with_different_mb.csv`.

The best-parameter search defaults to 100 simulations but accepts a smaller
`--nsimulations` value for checks. `best_reg_m.jl` retains its existing
simulation count and behavior.
For example, the following snippet compares a few within-base settings on one
generated dataset:

```julia
using OptimalTransportDataIntegration

params = DataParameters(nA = 200, nB = 200)
data = generate(ContinuousDataGenerator(params; scenario = 1))

for alpha in (0.0, 1.0), lambda in (0.1, 1.0)
    scores = accuracy(otrecod(data, JointOTWithinBase(alpha = alpha, lambda = lambda)))
    @show alpha lambda scores
end
```

Run the default search from the repository root with:

```sh
julia --project experiments/best_parameters.jl --nsimulations 100 --workers 4
julia --project experiments/best_reg_m.jl
```

## Reading the results

`accuracy(result)` returns accuracies for the imputed `Y` values in database B,
the imputed `Z` values in database A, and the combined predictions, in that
order. In these experiments, the generators retain the outcomes needed to
compute ground-truth accuracy. The first script records these three values for
each generated dataset, alongside the method, scenario, and parameter values.
Compare candidates across the same simulated scenarios and inspect the two
outcome-specific accuracies as well as the combined score.

The exported `best_parameters(method, variable, scenario)` function returns
scenario-specific presets used in the simulation documentation; despite its
name, it does not run a search. For example,
`best_parameters(:within, :continuous, 1)` returns `(1.0, 1.0)` for
`(alpha, lambda)`, while `best_parameters(:between, :continuous, 2)` returns
`(0.01, 0.75)` for `(reg, reg_m)`. These values are presets, not a general
recommendation for arbitrary datasets.

## Scope and limitations

- The scripts cover only the parameter combinations listed above; they do not
  tune every field of these methods or parameters for every method.
- The between-bases sweeps tie `reg_m1` and `reg_m2` to the same value.
- The scripts score predictions on the same generated datasets used for each
  run. They therefore document simulation accuracy, not an independent
  validation or model-selection protocol for real data.
- The cross-entropy weights `alpha1` and `alpha2` are not searched by
  `best_parameters.jl`; they can be supplied as fixed values after a separate
  tuning experiment. The script does not prescribe their tuning criterion,
  search ranges, or an independent validation protocol. Pair values selected
  for one method are not assumed to be optimal for other methods: their loss
  inputs, aggregation, and transport objectives differ.
