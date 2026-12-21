using Test

if !Sys.iswindows()
    @testset "Sequential experiment launcher" begin
        mktempdir() do tmp
            launcher = joinpath(@__DIR__, "..", "experiments", "run_all.sh")
            stub = joinpath(tmp, "julia-stub")
            log = joinpath(tmp, "calls")
            write(stub, raw"""#!/usr/bin/env bash
set -eu
printf '%s|%s\n' "$PWD" "$*" >> "$STUB_LOG"
name=${PWD##*/}
if [[ "$name" == "${STUB_FAIL:-}" ]]; then exit 7; fi
if [[ "$name" == "${STUB_NO_OUTPUT:-}" ]]; then exit 0; fi
case "$name" in
    search) touch best_parameters_between_continuous.csv ;;
    best_reg_m) touch best_reg_m_values_with_different_mb.csv ;;
    sample_ratio) touch sample_ratio_effect_continuous.csv sample_ratio_effect_discrete.csv ;;
    sample_size) touch sample_size_effect_continuous.csv sample_size_effect_discrete.csv ;;
    covariates_link) touch covariates_link_effect_discrete.csv covariates_link_effect_continuous.csv ;;
    covariates_shift) touch covariates_shift_assumption_discrete.csv ;;
    covariates_shift_continuous) touch covariates_shift_assumption_continuous.csv ;;
    conditional_distribution) touch conditional_distribution_discrete.csv ;;
    conditional_distribution_continuous) touch conditional_distribution_continuous.csv ;;
    reference_methods) touch reference_methods_continuous.csv ;;
    computing_time) touch computing_time.txt ;;
    *) exit 9 ;;
esac
""")
            chmod(stub, 0o755)
            invoke(args...) = success(pipeline(
                ignorestatus(`bash $launcher $args`); stdout = devnull, stderr = devnull
            ))
            withenv("JULIA_BIN" => stub, "STUB_LOG" => log, "OTDI_WORKERS" => "0",
                    "OTDI_SEARCH_NSIMULATIONS" => "2", "OTDI_SEARCH_SEED" => "123") do
                run_dir = joinpath(tmp, "success")
                @test !invoke("search", run_dir, "no-confirmation")
                @test !ispath(run_dir)
                @test invoke("search", run_dir, "--confirm-alpha")
                @test isfile(joinpath(run_dir, "search.complete"))
                @test occursin("--workers 0", Base.read(log, String))
                @test occursin("--nsimulations 2", Base.read(log, String))
                @test occursin("--seed 123", Base.read(log, String))
                @test !invoke("search", run_dir, "--confirm-alpha")
                @test !invoke("experiments", run_dir, "no-confirmation")
                @test invoke("experiments", run_dir, "--confirm-parameters")
                @test isfile(joinpath(run_dir, "experiments.complete"))
                calls = readlines(log)
                @test length(calls) == 11
                @test [basename(split(call, '|')[1]) for call in calls] == [
                    "search", "best_reg_m", "sample_ratio", "sample_size",
                    "covariates_link", "covariates_shift", "covariates_shift_continuous",
                    "conditional_distribution", "conditional_distribution_continuous",
                    "reference_methods", "computing_time",
                ]
                @test !invoke("experiments", run_dir, "--confirm-parameters")
                @test length(readlines(log)) == 11

                failed = joinpath(tmp, "failed")
                @test invoke("search", failed, "--confirm-alpha")
                withenv("STUB_FAIL" => "covariates_link") do
                    @test !invoke("experiments", failed, "--confirm-parameters")
                end
                @test occursin("FAILED experiments/covariates_link", Base.read(joinpath(failed, "status.log"), String))
                @test !ispath(joinpath(failed, "experiments", "covariates_shift"))
                @test !isfile(joinpath(failed, "experiments.complete"))
                @test !invoke("experiments", failed, "--confirm-parameters")

                mismatch = joinpath(tmp, "mismatch")
                @test invoke("search", mismatch, "--confirm-alpha")
                write(joinpath(mismatch, "search_alpha_weights.jl"), "different")
                @test !invoke("experiments", mismatch, "--confirm-parameters")
                @test !ispath(joinpath(mismatch, "experiments"))

                missing = joinpath(tmp, "missing")
                withenv("STUB_NO_OUTPUT" => "search") do
                    @test !invoke("search", missing, "--confirm-alpha")
                end
                @test !isfile(joinpath(missing, "search.complete"))
                @test !invoke("experiments", missing, "--confirm-parameters")

                external = joinpath(tmp, "external")
                csv = joinpath(tmp, "external.csv")
                @test !invoke("experiments-external", external, "--confirm-parameters", csv)
                @test !ispath(external)
                write(csv, "scenario,reg\n1,0.001\n")
                @test !invoke("experiments-external", external, "no-confirmation", csv)
                @test !ispath(external)
                @test invoke("experiments-external", external, "--confirm-parameters", csv)
                @test Base.read(joinpath(external, "external_search.csv"), String) == Base.read(csv, String)
                @test isfile(joinpath(external, "external_alpha_weights.jl"))
                @test isfile(joinpath(external, "experiments", "parameter_presets.jl"))
                @test isfile(joinpath(external, "experiments.complete"))
                @test !isfile(joinpath(external, "search.complete"))
                @test occursin("not validated by launcher", Base.read(joinpath(external, "status.log"), String))
                @test !invoke("experiments-external", external, "--confirm-parameters", csv)
            end
        end
    end
end
