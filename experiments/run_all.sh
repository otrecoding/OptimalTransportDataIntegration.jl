#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage:
  bash experiments/run_all.sh search NEW_RUN_DIRECTORY --confirm-alpha
  bash experiments/run_all.sh experiments RUN_DIRECTORY --confirm-parameters
  bash experiments/run_all.sh experiments-external NEW_RUN_DIRECTORY --confirm-parameters SEARCH_CSV

Before search, select and configure the scenario weights in alpha_weights.jl.
For an external search, review its CSV and configure alpha weights and presets
before using experiments-external. It does not validate the CSV or selection.
After search, review its CSV and configure the desired experiment presets.
Neither stage selects or applies tuning results automatically.
EOF
}

if [[ $# -lt 3 || $# -gt 4 ]]; then usage; exit 2; fi
stage=$1
run_dir=$2
confirmation=$3
if [[ "$stage" != search && "$stage" != experiments && "$stage" != experiments-external ]]; then usage; exit 2; fi
if [[ "$stage" == experiments-external && $# -ne 4 ]] ||
   [[ "$stage" != experiments-external && $# -ne 3 ]]; then usage; exit 2; fi
if [[ "$stage" == search && "$confirmation" != --confirm-alpha ]] ||
   [[ "$stage" != search && "$confirmation" != --confirm-parameters ]]; then
    usage; exit 2
fi

if [[ "$stage" == experiments-external ]]; then
    external_csv=$4
    [[ -f "$external_csv" && -r "$external_csv" && -s "$external_csv" ]] || {
        echo "External search CSV must be a readable, nonempty file: $external_csv" >&2; exit 1
    }
    external_csv="$(cd -- "$(dirname -- "$external_csv")" && pwd -P)/$(basename -- "$external_csv")"
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$script_dir/.." && pwd -P)
julia=${JULIA_BIN:-julia}
julia_path=$(command -v "$julia") || { echo "Julia not found: $julia" >&2; exit 1; }
if [[ "$julia_path" != /* ]]; then
    julia_path="$(cd -- "$(dirname -- "$julia_path")" && pwd -P)/$(basename -- "$julia_path")"
fi
julia=$julia_path
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export JULIA_LOAD_PATH="$repo_dir:$script_dir:${JULIA_LOAD_PATH:-@stdlib}"

if [[ "$stage" == search || "$stage" == experiments-external ]]; then
    mkdir -- "$run_dir" || { echo "Run directory must be new: $run_dir" >&2; exit 1; }
else
    [[ -d "$run_dir" ]] || { echo "Run directory not found: $run_dir" >&2; exit 1; }
fi
run_dir=$(cd -- "$run_dir" && pwd -P)
mkdir -- "$run_dir/.lock" || { echo "Run is locked: $run_dir" >&2; exit 1; }
trap 'rmdir -- "$run_dir/.lock"' EXIT

run_step() {
    local name=$1
    local -a expected
    read -r -a expected <<< "$2"
    shift 2
    local dir="$run_dir/$name" result file
    mkdir -- "$dir"
    printf '[%s] START %s (log: %s)\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$name" "$dir/run.log" | tee -a "$run_dir/status.log"
    if (cd -- "$dir" && "$julia" --startup-file=no --project="$repo_dir" "$@") >"$dir/run.log" 2>&1; then
        for file in "${expected[@]}"; do
            if [[ ! -f "$dir/$file" ]]; then
                printf '[%s] FAILED %s (missing output: %s)\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$name" "$dir/$file" | tee -a "$run_dir/status.log" >&2
                return 1
            fi
        done
        printf '[%s] DONE %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$name" | tee -a "$run_dir/status.log"
    else
        result=$?
        printf '[%s] FAILED %s (exit %s; see %s)\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$name" "$result" "$dir/run.log" | tee -a "$run_dir/status.log" >&2
        return "$result"
    fi
}

if [[ "$stage" == search ]]; then
    cp -- "$script_dir/alpha_weights.jl" "$run_dir/search_alpha_weights.jl"
    search_args=(--output best_parameters_between_continuous.csv)
    [[ -z "${OTDI_SEARCH_NSIMULATIONS:-}" ]] || search_args+=(--nsimulations "$OTDI_SEARCH_NSIMULATIONS")
    [[ -z "${OTDI_SEARCH_SEED:-}" ]] || search_args+=(--seed "$OTDI_SEARCH_SEED")
    [[ -z "${OTDI_WORKERS:-}" ]] || search_args+=(--workers "$OTDI_WORKERS")
    run_step search "best_parameters_between_continuous.csv" "$script_dir/best_parameters.jl" "${search_args[@]}"
    touch "$run_dir/search.complete"
    echo "Review the search CSV and configure experiment presets before running the experiments stage."
else
    if [[ "$stage" == experiments ]]; then
        [[ -f "$run_dir/search.complete" && -f "$run_dir/search/best_parameters_between_continuous.csv" ]] || {
            echo "A completed search in this run directory is required." >&2; exit 1
        }
        cmp -s "$script_dir/alpha_weights.jl" "$run_dir/search_alpha_weights.jl" || {
            echo "Alpha weights changed since the search. Start a new search with the intended weights." >&2; exit 1
        }
    else
        cp -- "$external_csv" "$run_dir/external_search.csv"
        cp -- "$script_dir/alpha_weights.jl" "$run_dir/external_alpha_weights.jl"
        printf '[%s] EXTERNAL SEARCH: CSV copied from %s; selection and alpha compatibility manually confirmed, not validated by launcher\n' \
            "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$external_csv" | tee -a "$run_dir/status.log"
    fi
    mkdir -- "$run_dir/experiments" || {
        echo "Experiments already started in this run; refusing to overwrite results." >&2; exit 1
    }
    cp -- "$repo_dir/src/OptimalTransportDataIntegration.jl" "$run_dir/experiments/parameter_presets.jl"
    run_step experiments/best_reg_m "best_reg_m_values_with_different_mb.csv" "$script_dir/best_reg_m.jl"
    run_step experiments/sample_ratio "sample_ratio_effect_continuous.csv sample_ratio_effect_discrete.csv" "$script_dir/sample_ratio_effect.jl"
    run_step experiments/sample_size "sample_size_effect_continuous.csv sample_size_effect_discrete.csv" "$script_dir/sample_size_effect.jl"
    run_step experiments/covariates_link "covariates_link_effect_discrete.csv covariates_link_effect_continuous.csv" "$script_dir/covariates_link_effect.jl"
    run_step experiments/covariates_shift "covariates_shift_assumption_discrete.csv" "$script_dir/covariates_shift_assumption.jl"
    run_step experiments/covariates_shift_continuous "covariates_shift_assumption_continuous.csv" -e 'include(ARGS[1]); @time covariates_shift_assumption_continuous(100)' "$script_dir/covariates_shift_assumption.jl"
    run_step experiments/conditional_distribution "conditional_distribution_discrete.csv" "$script_dir/conditional_distribution.jl"
    run_step experiments/conditional_distribution_continuous "conditional_distribution_continuous.csv" -e 'include(ARGS[1]); @time conditional_distribution_continuous(100, (0.0, 1.0, 2.0, 3.0, 5.0))' "$script_dir/conditional_distribution.jl"
    run_step experiments/reference_methods "reference_methods_continuous.csv" "$script_dir/reference_methods_continuous.jl"
    run_step experiments/computing_time "computing_time.txt" "$script_dir/computing_time.jl"
    touch "$run_dir/experiments.complete"
fi
