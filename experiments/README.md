# Continuous data

## Sequential server run

After the separate alpha tuning finishes, select the appropriate weights for
each scenario and update `alpha_weights.jl`. Alpha tuning may report several
selections; this choice is not automatic. Prepare
the root environment and the separate timing dependency once:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=experiments -e 'using Pkg; Pkg.instantiate()'
bash experiments/run_all.sh search /path/to/new-run --confirm-alpha
```

The search covers continuous `JointOTBetweenBasesWithPredictors` for scenarios
1 and 2. Review `/path/to/new-run/search/best_parameters_between_continuous.csv`;
it does not configure later experiments. Select the values and update the
continuous between-bases presets in `src/OptimalTransportDataIntegration.jl`
(`best_parameters`). Discrete presets are not tuned by this search. Then run:

```sh
bash experiments/run_all.sh experiments /path/to/new-run --confirm-parameters
```

For a search completed on another machine, transfer its CSV and the checkout
containing the selected `alpha_weights.jl` and `best_parameters` presets to
this machine. Review the CSV and confirm those settings correspond to the
intended search; neither copying a CSV nor the launcher selects parameters.
To start the experiments in a **new** directory without rerunning the search:

```sh
bash experiments/run_all.sh experiments-external /path/to/new-run --confirm-parameters /path/to/completed-search.csv
```

This copies the external CSV and current alpha configuration into the run
directory, records that their compatibility was manually confirmed, and saves
the current presets with the experiment results. It does not validate the CSV
or assert that the search ran in this directory. Alternatively, transfer an
intact launcher-created search directory (including `search.complete`,
`search_alpha_weights.jl` and the search CSV) and use the `experiments`
command above; the alpha snapshot must match exactly. Preserve the checkout's
uncommitted selected presets when transferring it.

The second stage runs `best_reg_m`, sample ratio, sample size, covariate link,
covariate shift, conditional distribution, reference methods and timing, in
that order. It runs both discrete and continuous shift and conditional
distribution variants, including those commented out in the individual
scripts; it does not rerun alpha tuning. Results and logs are isolated in
per-step directories, and `status.log` records starts and finishes. A failure
stops the pipeline; existing runs and partial results are never overwritten.
There is no automatic resume: inspect failed output and run remaining scripts
manually in fresh directories or start a new run. Do not remove a `.lock`
unless the owning launcher has definitely stopped.

The launcher defaults Julia, BLAS and OpenMP threads to one. On six available
CPUs the search defaults to four single-threaded workers plus the master;
the default is reduced for `SLURM_CPUS_PER_TASK` or larger configured thread
counts. The CPU count may not reflect affinity or cgroup quotas: check the
actual allocation and explicitly set a lower `OTDI_WORKERS` if necessary.
Worker overrides are not automatically capped. Set
`OTDI_WORKERS` (including `0`), `OTDI_WORKER_THREADS`, `JULIA_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, or `OMP_NUM_THREADS` to override;
`OTDI_SEARCH_NSIMULATIONS` and `OTDI_SEARCH_SEED` override search settings.
`OTDI_WORKERS` applies to the launcher's search stage; alpha-tuning scripts
accept their own positional worker override. The subsequent experiment steps
run sequentially without distributed workers, and do not use `OTDI_WORKERS`.
Allow enough allocated CPUs and memory. Each step retains its own existing
simulation counts; these are expensive experiments. The launcher checks that
the alpha configuration has not changed since the search, but confirmation is
the operator's responsibility: it cannot verify that the chosen presets
represent the desired scientific analysis.

## Scenarios 1 and 2

Scenario 1 uses the same outcome-category bin thresholds for both databases, while scenario 2 computes thresholds separately from each database's outcomes.

- **Sample ratio** ([`sample_ratio_effect.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/sample_ratio_effect.jl)): `nA=1000`, with `nB=nA/r` and `r=1,2,5,10`.
- **Sample size** ([`sample_size_effect.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/sample_size_effect.jl)): `nA=nB=100,1000,5000`.
- **Covariate link** ([`covariates_link_effect.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/covariates_link_effect.jl)): `R2=0.2,0.4,0.6,0.8,1.0`.
- **Covariate shift** ([`covariates_shift_assumption.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/covariates_shift_assumption.jl)): `mB=(0,0,0),(1,0,0),(1,1,0),(1,1,1)`.

### Methods

- Simple learning (`SimpleLearning`)
- OT within (`JointOTWithinBase`, `alpha=lambda=0`)
- Regularized OT within (`JointOTWithinBase` with parameters from `best_parameters`)
- Balanced OT between bases with predictors (`JointOTBetweenBasesWithPredictors`, `reg=0`)
- Regularized OT between bases with predictors (`JointOTBetweenBasesWithPredictors` with parameters from `best_parameters`)

### Additional experiments

- [`best_parameters.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/best_parameters.jl) runs a continuous-data search for `JointOTBetweenBasesWithPredictors` by default, over `reg=0.001,0.01,0.1,1.0` and equal `reg_m1=reg_m2` values `0.01,0.05,0.1,0.25,0.5,0.75`, for scenarios 1 and 2. It uses the fixed scenario-specific weights in [`alpha_weights.jl`](alpha_weights.jl) (`(2.5, 0.0)` and `(3.0, 0.0)`), selected from validation results at `delta=0.0`, not from independent test evaluation. Run `julia --project experiments/best_parameters.jl --nsimulations 100 --seed 20261210 --workers 4 --output best_parameters_between_continuous.csv`; optional `--alpha1` or `--alpha2` overrides apply across both scenarios. Use `--workers 0` for sequential execution. Each candidate in a scenario uses the same newly generated continuous datasets and matched training seeds; this is separate from the discrete validation data used by the alpha-tuning scripts. Results record the method, scenario, weights, seed, parameters, and three accuracy measures. The master process alone writes the CSV, and the output path must not already exist. Existing within and discrete sweep functions remain available for explicit calls, but are no longer run by the script entry point.

- [`alpha_weights.jl`](alpha_weights.jl) is the central configuration for the scenario-specific weights used by applicable experiments. The shared numeric pairs are transfer settings where methods accept them, not evidence that their distinct cross-entropy objectives are interchangeable.
- [`best_reg_m.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/best_reg_m.jl) tests `reg_m=0.0001,0.00025,0.0005,0.00075,0.001,0.0025,0.005,0.0075,0.01,0.025,0.05` with `reg=0.001`, `nA=nB=500`, and the four `mB` shifts above in continuous scenario 1.
- [`reference_methods_continuous.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/reference_methods_continuous.jl) compares `SimpleLearning`, `JointOTWithinBase`, `JointOTBetweenBasesWithPredictors`, `JointOTBetweenBasesWithoutOutcomes`, `JointOTBetweenBasesJDOT`, `JointOTDABetweenBasesCovariables`, `JointOTDABetweenBasesOutcomes`, and `JointOTDABetweenBasesOutcomesWithPredictors`.
- [`computing_time.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/computing_time.jl) times five within-base, between-bases, and simple-learning variants for both data types and scenarios; it runs one simulation.

## Discrete data

### Scenarios 1 and 2

Scenario 1 uses the same outcome-category bin thresholds for both databases, while scenario 2 computes thresholds separately from each database's outcomes.

- **Sample ratio** ([`sample_ratio_effect.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/sample_ratio_effect.jl)): `nA=1000`, with `nB=nA/r` and `r=1,2,5,10`.
- **Sample size** ([`sample_size_effect.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/sample_size_effect.jl)): `nA=nB=100,1000,5000`.
- **Covariate link** ([`covariates_link_effect.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/covariates_link_effect.jl)): `R2=0.2,0.4,0.6,0.8,1.0`.
- **Covariate shift** ([`covariates_shift_assumption.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/covariates_shift_assumption.jl)):
  1. `pB=pA`
  2. `pB_1=(0.8,0.2), pB_2=pA_2, pB_3=pA_3`
  3. `pB_1=(0.8,0.2), pB_2=(0.6,0.2,0.2), pB_3=pA_3`
  4. `pB_1=(0.8,0.2), pB_2=(0.6,0.2,0.2), pB_3=(0.6,0.2,0.1,0.1)`

### Methods

- Simple learning (`SimpleLearning`)
- OT within (`JointOTWithinBase`, `alpha=lambda=0`)
- Regularized OT within (`JointOTWithinBase` with parameters from `best_parameters`)
- Balanced OT between bases (`JointOTBetweenBases` or `JointOTBetweenBasesDiscreteOrdered`, `reg=0`)
- Regularized OT between bases (`JointOTBetweenBases` or `JointOTBetweenBasesDiscreteOrdered` with parameters from `best_parameters`)

### Additional experiments

- [`conditional_distribution.jl`](https://github.com/otrecoding/OptimalTransportDataIntegration.jl/blob/main/experiments/conditional_distribution.jl) varies `epsilon=0,1,2,3,5` in scenario 1. The discrete experiment is run by default; the continuous invocation is commented out.
- `tune_alpha_weights.jl` compares two selections for each scenario at `delta=0.0` only, using simulated **discrete** validation datasets without additional Z-latent noise. All experiment entry points use `delta=0.0`, including `tune_alpha_axes.jl`; the other discrete experiments already use the generator's zero-delta default. First, the script chooses `alpha1` by mean YB accuracy with `alpha2` fixed to an initial value (default `0`); then it chooses `alpha2` by mean ZA accuracy with that `alpha1` fixed. It also selects the pair maximizing mean overall accuracy over the full grid, and reports all three accuracies for both selected pairs. It evaluates the Cartesian product of `alpha1 ∈ 0:0.5:4` and `alpha2 ∈ 0:0.5:4` (9 values each, including both endpoints): 81 pairs per scenario. Each pair uses the same datasets and predictor-training random seeds. The method is `JointOTBetweenBasesWithPredictors(reg = 0.0)`, with 10 iterations and its default network parameters, including 1000 training epochs. Ties select the first candidate in grid order. The full search is computationally expensive.

  Run `julia --project experiments/tune_alpha_weights.jl [nsimulations] [validation_seed] [sample_size] [initial_alpha2] [workers]`; defaults are 100, 20261123, 1000 per base, 0, and up to 4 workers (potentially zero for a small CPU allocation). The default run is 162 candidate groups and 16,200 model fits. The worker count excludes the master process; use `workers=0` (fifth argument `0`) to run sequentially. The script starts workers with the repository project, checks that they loaded it, and removes only the workers it created on exit. All candidate scores and selections are printed for each scenario and delta. Programmatic callers can supply `on_candidate = callback` to persist each completed score on the master; in parallel, callbacks run after each batch of up to `workers` candidates completes. The validation seeds are `validation_seed` and `validation_seed + 1`; data generation and predictor-training seeds are shared across candidate weights.

  Both selections are assessed on the same validation datasets used for tuning; these scores are **not final test results**. For final evaluation, construct new generators and generate new datasets with separate seeds that differ from both validation seeds; never reuse validation datasets. Evaluate each selected pair for its scenario and delta using the same method configuration. The script does not perform final evaluation.

- `tune_alpha_axes.jl` runs two separate one-dimensional searches for each scenario and `delta`: fix `alpha1=0` and select `alpha2` by mean ZA accuracy, then fix `alpha2=0` and select `alpha1` by mean YB accuracy. It reports YB, ZA and overall accuracy for every candidate and each selected pair. Both axes use `0:0.5:4` and the same data-generation protocol, model settings and matched validation/training seeds as `tune_alpha_weights.jl`; the two searches therefore use the same simulated validation data. Run `julia --project experiments/tune_alpha_axes.jl [nsimulations] [validation_seed] [sample_size] [workers]`; defaults are 100, 20261123, 1000 per base and up to 4 workers. Set the fourth argument to `0` for sequential execution. The selected scores use validation data only; use independent simulations for final evaluation.
