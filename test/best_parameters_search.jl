using CSV
using DataFrames
using OptimalTransportDataIntegration
using Test

include(joinpath(@__DIR__, "..", "experiments", "best_parameters.jl"))

@testset "Continuous between-base experiment presets" begin
    @test best_parameters(:between, :continuous, 1) == (0.001, 0.01)
    @test best_parameters(:between, :continuous, 2) == (0.01, 0.75)
end

@testset "Best-parameter cross-entropy weights" begin
    @test sort(collect(keys(ALPHA_WEIGHTS_BY_SCENARIO))) == [1, 2]
    @test ALPHA_WEIGHTS_BY_SCENARIO[1] == (alpha1 = 2.5, alpha2 = 0.0)
    @test ALPHA_WEIGHTS_BY_SCENARIO[2] == (alpha1 = 3.0, alpha2 = 0.0)
    @test resolved_experiment_alpha_weights(1) == (alpha1 = 2.5, alpha2 = 0.0)
    @test resolved_experiment_alpha_weights(2; alpha1 = 0.25) == (alpha1 = 0.25, alpha2 = 0.0)
    @test resolved_experiment_alpha_weights(1; alpha2 = 0.01) == (alpha1 = 2.5, alpha2 = 0.01)
    @test parse_best_parameters_args(String[]) == (alpha1 = nothing, alpha2 = nothing)
    @test parse_best_parameters_args(["--alpha1", "0.25", "--alpha2", "0.01"]) ==
        (alpha1 = 0.25, alpha2 = 0.01)
    @test parse_best_parameters_args(["--alpha2", "0.01"]).alpha1 === nothing
    @test_throws ArgumentError parse_best_parameters_args(["--alpha1", "-0.1"])
    @test_throws ArgumentError parse_best_parameters_args(["--alpha2", "Inf"])
    @test_throws ArgumentError parse_best_parameters_args(["--alpha1"])
    @test_throws ArgumentError best_parameters_continuous(1, 0; alpha1 = -0.1)
    @test_throws ArgumentError best_parameters_discrete(1, 0; alpha2 = -0.1)

    default_method = JointOTBetweenBasesWithPredictors()
    default_discrete_method = JointOTBetweenBases()
    weighted_method = JointOTBetweenBasesWithPredictors(
        reg = 0.1, reg_m1 = 0.25, reg_m2 = 0.25, alpha1 = 0.25, alpha2 = 0.01
    )
    weighted_discrete_method = JointOTBetweenBases(
        reg = 0.1, reg_m1 = 0.25, reg_m2 = 0.25, alpha1 = 0.25, alpha2 = 0.01
    )
    @test default_method.alpha1 === nothing && default_method.alpha2 === nothing
    @test default_discrete_method.alpha1 === nothing && default_discrete_method.alpha2 === nothing
    @test (weighted_method.alpha1, weighted_method.alpha2) == (0.25, 0.01)
    @test (weighted_discrete_method.alpha1, weighted_discrete_method.alpha2) == (0.25, 0.01)
    @test (weighted_method.reg, weighted_method.reg_m1, weighted_method.reg_m2) == (0.1, 0.25, 0.25)
    @test (weighted_discrete_method.reg, weighted_discrete_method.reg_m1, weighted_discrete_method.reg_m2) ==
        (0.1, 0.25, 0.25)
end

@testset "Default continuous between-parameter search" begin
    options = parse_continuous_between_search_args(String[])
    @test options.nsimulations == 100
    @test options.seed == CONTINUOUS_BETWEEN_SEARCH_SEED
    @test options.output == CONTINUOUS_BETWEEN_SEARCH_OUTPUT
    @test options.workers == experiment_default_workers()
    @test parse_continuous_between_search_args(
        ["--nsimulations", "3", "--seed", "52", "--workers", "0"]
    ) ==
        (
        nsimulations = 3, seed = 52, output = CONTINUOUS_BETWEEN_SEARCH_OUTPUT,
        workers = 0,
        alpha1 = nothing, alpha2 = nothing,
    )
    @test parse_continuous_between_search_args(["--help"]) === nothing
    @test_throws ArgumentError parse_continuous_between_search_args(["--nsimulations", "0"])
    @test_throws ArgumentError parse_continuous_between_search_args(["--unknown", "1"])

    calls = Ref(0)
    fake_search = (nsimulations; kwargs...) -> begin
        calls[] += 1
        (nsimulations = nsimulations, kwargs = (; kwargs...))
    end
    result = best_parameters_main(
        ["--nsimulations", "2", "--seed", "17", "--workers", "0", "--output", "results.csv"];
        search = fake_search,
    )
    @test calls[] == 1
    @test result.nsimulations == 2
    @test result.kwargs.seed == 17
    @test result.kwargs.workers == 0
    @test result.kwargs.output == "results.csv"

    small_params = DataParameters(nA = 16, nB = 16)
    first = prepare_continuous_search_data(small_params, 1, 2; seed = 100)
    second = prepare_continuous_search_data(small_params, 1, 2; seed = 100)
    @test first.datasets == second.datasets
    @test first.training_seeds == second.training_seeds
    @test all(eltype(data.X1) <: AbstractFloat for data in first.datasets)
    @test length(unique(first.training_seeds)) == 2

    jobs = [
        (1, 0.001, 0.01, resolved_experiment_alpha_weights(1), 100),
        (1, 0.01, 0.05, resolved_experiment_alpha_weights(1), 100),
    ]
    settings = (iterations = 1, epochs = 1, batchsize = 16)
    sequential = evaluate_continuous_between_candidates(
        jobs, Dict(
            1 => (
                datasets = first.datasets[1:1],
                training_seeds = first.training_seeds[1:1],
            )
        );
        workers = 0, method_settings = settings,
    )
    parallel = evaluate_continuous_between_candidates(
        jobs, Dict(
            1 => (
                datasets = first.datasets[1:1],
                training_seeds = first.training_seeds[1:1],
            )
        );
        workers = 2, method_settings = settings,
    )
    parallel_repeat = evaluate_continuous_between_candidates(
        jobs, Dict(
            1 => (
                datasets = first.datasets[1:1],
                training_seeds = first.training_seeds[1:1],
            )
        );
        workers = 2, method_settings = settings,
    )
    @test parallel == sequential
    @test parallel_repeat == parallel

    mktempdir() do directory
        results_path = joinpath(directory, "scores.csv")
        @test write_continuous_between_results(results_path, sequential, 100) ==
            results_path
        results = CSV.read(results_path, DataFrame)
        @test size(results) == (2, 14)
        @test all(results.method .== CONTINUOUS_BETWEEN_SEARCH_METHOD)
        @test all(results.scenario .== 1)
        @test all(results.reg_m1 .== results.reg_m2)
        @test all(results.seed .== 100)
        @test results.alpha1 == [2.5, 2.5]
        @test results.alpha2 == [0.0, 0.0]

        existing_output = joinpath(directory, "existing.csv")
        write(existing_output, "preserve")
        @test_throws ArgumentError best_parameters_continuous_between(
            1; output = existing_output
        )
        @test Base.read(existing_output, String) == "preserve"
    end
end
