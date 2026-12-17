using OptimalTransportDataIntegration
using DelimitedFiles
using Distributed
using Random
include(joinpath(@__DIR__, "alpha_weights.jl"))

const CONTINUOUS_BETWEEN_REG_GRID = [0.001, 0.01, 0.1, 1.0]
const CONTINUOUS_BETWEEN_REG_M_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75]
const CONTINUOUS_BETWEEN_SEARCH_SEED = 20261210
const CONTINUOUS_BETWEEN_SEARCH_OUTPUT = "best_parameters_between_continuous.csv"
const CONTINUOUS_BETWEEN_SEARCH_METHOD = "JointOTBetweenBasesWithPredictors"

function best_parameters_continuous(start, stop; alpha1 = nothing, alpha2 = nothing)

    for (name, weight) in ((:alpha1, alpha1), (:alpha2, alpha2))
        weight === nothing && continue
        weight isa Real && isfinite(weight) && weight >= 0 ||
            throw(ArgumentError("$name must be a finite nonnegative weight or nothing"))
    end

    alpha = collect(0:0.1:2)
    lambda = collect(0:0.1:1)
    reg = [0.001, 0.01, 0.1, 1.0]
    reg_m = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75]
    params = DataParameters()
    discrete = false
    progress = ExperimentProgress(
        "Continuous parameter fits",
        2 * length(start:stop) * (length(alpha) * length(lambda) + length(reg) * length(reg_m))
    )

    outfile = "best_parameters_continuous.csv"
    header = [
        "id", "alpha", "lambda", "est_yb", "est_za", "est", "method", "scenario", "discrete",
        "reg", "reg_m", "alpha1", "alpha2",
    ]

    return open(outfile, "w") do io

        seekstart(io)
        writedlm(io, hcat(header...))

        for scenario in 1:2

            scenario_weights = ALPHA_WEIGHTS_BY_SCENARIO[scenario]
            weight1 = isnothing(alpha1) ? scenario_weights.alpha1 : alpha1
            weight2 = isnothing(alpha2) ? scenario_weights.alpha2 : alpha2
            for (name, weight) in ((:alpha1, weight1), (:alpha2, weight2))
                weight === nothing && continue
                weight isa Real && isfinite(weight) && weight >= 0 ||
                    throw(ArgumentError("$name must be a finite nonnegative weight or nothing"))
            end
            rng = ContinuousDataGenerator(params, scenario = scenario)

            for i in start:stop

                data = generate(rng)

                for m in alpha, λ in lambda

                    result = otrecod(data, JointOTWithinBase(alpha = m, lambda = λ))
                    est_yb, est_za, est = accuracy(result)
                    writedlm(
                        io, [
                        i m λ est_yb est_za est "within" scenario discrete missing missing missing missing
                        ]
                    )
                    advance!(progress)

                end

                for r in reg, r_m in reg_m

                    result = otrecod(
                        data, JointOTBetweenBasesWithPredictors(
                            reg = r, reg_m1 = r_m, reg_m2 = r_m, alpha1 = weight1, alpha2 = weight2
                        )
                    )
                    est_yb, est_za, est = accuracy(result)
                    writedlm(
                        io, [
                        i missing missing est_yb est_za est "between" scenario discrete r r_m weight1 weight2
                        ]
                    )
                    advance!(progress)

                end

            end

        end

    end

end

function resolved_experiment_alpha_weights(scenario; alpha1 = nothing, alpha2 = nothing)
    haskey(ALPHA_WEIGHTS_BY_SCENARIO, scenario) ||
        throw(ArgumentError("scenario must have a configured alpha-weight pair"))
    scenario_weights = ALPHA_WEIGHTS_BY_SCENARIO[scenario]
    weights = (
        alpha1 = isnothing(alpha1) ? scenario_weights.alpha1 : alpha1,
        alpha2 = isnothing(alpha2) ? scenario_weights.alpha2 : alpha2,
    )
    for (name, weight) in pairs(weights)
        weight isa Real && isfinite(weight) && weight >= 0 ||
            throw(ArgumentError("$name must be a finite nonnegative weight"))
    end
    return weights
end

function prepare_continuous_search_data(
        params::DataParameters, scenario::Integer, nsimulations::Integer; seed::Integer
    )
    scenario in (1, 2) || throw(ArgumentError("scenario must be 1 or 2"))
    nsimulations > 0 || throw(ArgumentError("nsimulations must be positive"))

    Random.seed!(seed + scenario - 1)
    generator = ContinuousDataGenerator(params; scenario)
    datasets = [generate(generator) for _ in 1:nsimulations]
    training_seeds = rand(
        MersenneTwister(seed + 1_000_000 + scenario), UInt64, nsimulations
    )
    return (datasets = datasets, training_seeds = training_seeds)
end

function score_continuous_between_candidate(
        job, datasets_by_scenario; method_settings = (iterations = 10, epochs = 1000)
    )
    scenario, reg, reg_m, weights, seed = job
    simulation_data = datasets_by_scenario[scenario]
    method = JointOTBetweenBasesWithPredictors(
        ;
        reg = reg,
        reg_m1 = reg_m,
        reg_m2 = reg_m,
        alpha1 = weights.alpha1,
        alpha2 = weights.alpha2,
        method_settings...,
    )
    return [
        begin
            training_seed = simulation_data.training_seeds[i]
            Random.seed!(training_seed)
            est_yb, est_za, est = accuracy(otrecod(data, method))
            (
                simulation = i,
                seed = seed,
                training_seed = training_seed,
                method = CONTINUOUS_BETWEEN_SEARCH_METHOD,
                scenario = scenario,
                data_type = "continuous",
                reg = reg,
                reg_m1 = reg_m,
                reg_m2 = reg_m,
                alpha1 = weights.alpha1,
                alpha2 = weights.alpha2,
                accuracy_yb = est_yb,
                accuracy_za = est_za,
                accuracy = est,
            )
        end
            for (i, data) in enumerate(simulation_data.datasets)
    ]
end

function evaluate_continuous_between_candidates(
        candidate_jobs, datasets_by_scenario;
        workers::Integer = experiment_default_workers(),
        method_settings = (iterations = 10, epochs = 1000),
        progress_io = stderr,
    )
    workers >= 0 || throw(ArgumentError("workers must be nonnegative"))
    score_candidate = job -> score_continuous_between_candidate(
        job, datasets_by_scenario; method_settings
    )
    progress = ExperimentProgress(
        "Continuous between-parameter candidates", length(candidate_jobs); io = progress_io
    )
    if workers == 0
        return map(candidate_jobs) do job
            result = score_candidate(job)
            advance!(progress)
            result
        end
    end

    project_file = joinpath(dirname(@__DIR__), "Project.toml")
    worker_threads = experiment_worker_threads()
    worker_exeflags = `--project=$(dirname(project_file)) --threads=$worker_threads`
    added_workers = addprocs(workers; exeflags = worker_exeflags, env = experiment_worker_environment())
    try
        for worker in added_workers
            remotecall_fetch(Core.eval, worker, Main, :(using OptimalTransportDataIntegration, Random))
            remotecall_fetch(Core.eval, worker, Main, :(include($(abspath(@__FILE__)))))
            worker_project = remotecall_fetch(Core.eval, worker, Main, :(Base.active_project()))
            abspath(worker_project) == abspath(project_file) ||
                error("Worker $worker loaded unexpected project: $worker_project")
        end
        pool = WorkerPool(added_workers)
        results = []
        for batch in Iterators.partition(candidate_jobs, workers)
            for result in pmap(score_candidate, pool, batch)
                push!(results, result)
                advance!(progress)
            end
        end
        return reshape(results, size(candidate_jobs))
    finally
        rmprocs(added_workers)
    end
end

function write_continuous_between_results(output, candidate_results, seed)
    ispath(output) && throw(ArgumentError("output already exists: $output"))
    header = [
        "simulation", "seed", "training_seed", "method", "scenario", "data_type",
        "reg", "reg_m1", "reg_m2", "alpha1", "alpha2",
        "accuracy_yb", "accuracy_za", "accuracy",
    ]
    return open(output, "w") do io
        writedlm(io, hcat(header...), ',')
        for candidate_rows in candidate_results, row in candidate_rows
            writedlm(
                io, permutedims(
                    Any[
                        row.simulation, seed, row.training_seed, row.method, row.scenario,
                        row.data_type, row.reg, row.reg_m1, row.reg_m2, row.alpha1,
                        row.alpha2, row.accuracy_yb, row.accuracy_za, row.accuracy,
                    ]
                ), ','
            )
        end
        flush(io)
        println("Wrote $(sum(length, candidate_results)) score rows to $output")
        output
    end
end

"""
    best_parameters_continuous_between(nsimulations=100; params=DataParameters(), seed=20261210,
                                       output="best_parameters_between_continuous.csv",
                                       alpha1=nothing, alpha2=nothing,
                                       workers=experiment_default_workers())

Search `reg` and equal marginal relaxations (`reg_m1 = reg_m2`) for
`JointOTBetweenBasesWithPredictors` on continuous data in scenarios 1 and 2.
Each candidate in a scenario is evaluated on the same generated datasets and
training seeds. Existing output files are not overwritten.
"""
function best_parameters_continuous_between(
        nsimulations::Integer = 100;
        params::DataParameters = DataParameters(),
        seed::Integer = CONTINUOUS_BETWEEN_SEARCH_SEED,
        output::AbstractString = CONTINUOUS_BETWEEN_SEARCH_OUTPUT,
        workers::Integer = experiment_default_workers(),
        alpha1 = nothing,
        alpha2 = nothing,
    )
    nsimulations > 0 || throw(ArgumentError("nsimulations must be positive"))
    ispath(output) && throw(ArgumentError("output already exists: $output"))
    workers >= 0 || throw(ArgumentError("workers must be nonnegative"))

    datasets_by_scenario = Dict(
        scenario => prepare_continuous_search_data(
            params, scenario, nsimulations; seed
        )
            for scenario in 1:2
    )
    candidate_jobs = [
        (
            scenario, reg, reg_m, resolved_experiment_alpha_weights(
                scenario; alpha1, alpha2
            ), seed,
        )
            for scenario in 1:2, reg in CONTINUOUS_BETWEEN_REG_GRID,
            reg_m in CONTINUOUS_BETWEEN_REG_M_GRID
    ]
    for scenario in 1:2
        weights = resolved_experiment_alpha_weights(scenario; alpha1, alpha2)
        println(
            "Searching $CONTINUOUS_BETWEEN_SEARCH_METHOD: scenario=$scenario, " *
                "data_type=continuous, alpha1=$(weights.alpha1), alpha2=$(weights.alpha2), " *
                "simulations=$nsimulations, seed=$seed, workers=$workers"
        )
    end
    candidate_results = evaluate_continuous_between_candidates(
        candidate_jobs, datasets_by_scenario; workers
    )
    return write_continuous_between_results(output, candidate_results, seed)
end


function best_parameters_discrete(start, stop; alpha1 = nothing, alpha2 = nothing)

    for (name, weight) in ((:alpha1, alpha1), (:alpha2, alpha2))
        weight === nothing && continue
        weight isa Real && isfinite(weight) && weight >= 0 ||
            throw(ArgumentError("$name must be a finite nonnegative weight or nothing"))
    end

    alpha = collect(0:0.1:2)
    lambda = collect(0:0.1:1)
    reg = [0.001, 0.01, 0.1, 1.0]
    reg_m = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75]
    params = DataParameters()
    scenario = 1
    discrete = false
    progress = ExperimentProgress(
        "Discrete parameter fits",
        2 * length(start:stop) * (length(alpha) * length(lambda) + length(reg) * length(reg_m))
    )

    outfile = "best_parameters_discrete.csv"
    header = [
        "id", "alpha", "lambda", "est_yb", "est_za", "est", "method", "scenario", "discrete",
        "reg", "reg_m", "alpha1", "alpha2",
    ]

    return open(outfile, "w") do io

        seekstart(io)
        writedlm(io, hcat(header...))

        for scenario in 1:2

            scenario_weights = ALPHA_WEIGHTS_BY_SCENARIO[scenario]
            weight1 = isnothing(alpha1) ? scenario_weights.alpha1 : alpha1
            weight2 = isnothing(alpha2) ? scenario_weights.alpha2 : alpha2
            for (name, weight) in ((:alpha1, weight1), (:alpha2, weight2))
                weight === nothing && continue
                weight isa Real && isfinite(weight) && weight >= 0 ||
                    throw(ArgumentError("$name must be a finite nonnegative weight or nothing"))
            end
            rng = DiscreteDataGenerator(params, scenario = scenario)

            for i in start:stop

                data = generate(rng)

                for m in alpha, λ in lambda

                    result = otrecod(data, JointOTWithinBase(alpha = m, lambda = λ))
                    est_yb, est_za, est = accuracy(result)
                    writedlm(
                        io, [
                        i m λ est_yb est_za est "within" scenario discrete missing missing missing missing
                        ]
                    )
                    advance!(progress)

                end

                for r in reg, r_m in reg_m

                    result = otrecod(
                        data, JointOTBetweenBases(
                            reg = r, reg_m1 = r_m, reg_m2 = r_m, alpha1 = weight1, alpha2 = weight2
                        )
                    )
                    est_yb, est_za, est = accuracy(result)
                    writedlm(
                        io, [
                        i missing missing est_yb est_za est "between" scenario discrete r r_m weight1 weight2
                        ]
                    )
                    advance!(progress)

                end

            end

        end

    end

end

function parse_best_parameters_args(args)
    alpha1 = nothing
    alpha2 = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--help"
            return nothing
        elseif arg in ("--alpha1", "--alpha2")
            i < length(args) || throw(ArgumentError("$arg requires a value"))
            value = parse(Float64, args[i + 1])
            if arg == "--alpha1"
                alpha1 = value
            else
                alpha2 = value
            end
            i += 1
        else
            throw(ArgumentError("Unknown argument: $arg"))
        end
        i += 1
    end
    for (name, weight) in ((:alpha1, alpha1), (:alpha2, alpha2))
        weight === nothing || (isfinite(weight) && weight >= 0) ||
            throw(ArgumentError("$name must be a finite nonnegative weight"))
    end
    return (alpha1 = alpha1, alpha2 = alpha2)
end

function best_parameters_main(args = ARGS; search = best_parameters_continuous_between)
    options = parse_continuous_between_search_args(args)
    if isnothing(options)
        println(
            "Usage: julia --project experiments/best_parameters.jl " *
                "[--nsimulations N] [--seed N] [--workers N] [--output PATH] " *
                "[--alpha1 VALUE] [--alpha2 VALUE]"
        )
        return nothing
    end
    return search(
        options.nsimulations;
        seed = options.seed,
        output = options.output,
        workers = options.workers,
        alpha1 = options.alpha1,
        alpha2 = options.alpha2,
    )
end

function parse_continuous_between_search_args(args)
    options = (
        nsimulations = 100,
        seed = CONTINUOUS_BETWEEN_SEARCH_SEED,
        output = CONTINUOUS_BETWEEN_SEARCH_OUTPUT,
        workers = experiment_default_workers(),
        alpha1 = nothing,
        alpha2 = nothing,
    )
    values = Dict{Symbol, Any}(pairs(options))
    i = 1
    while i <= length(args)
        flag = args[i]
        flag == "--help" && return nothing
        i < length(args) || throw(ArgumentError("$flag requires a value"))
        value = args[i + 1]
        if flag == "--nsimulations"
            values[:nsimulations] = parse(Int, value)
        elseif flag == "--seed"
            values[:seed] = parse(Int, value)
        elseif flag == "--output"
            values[:output] = value
        elseif flag == "--workers"
            values[:workers] = parse(Int, value)
        elseif flag == "--alpha1"
            values[:alpha1] = parse(Float64, value)
        elseif flag == "--alpha2"
            values[:alpha2] = parse(Float64, value)
        else
            throw(ArgumentError("Unknown argument: $flag"))
        end
        i += 2
    end
    values[:nsimulations] > 0 || throw(ArgumentError("--nsimulations must be positive"))
    values[:workers] >= 0 || throw(ArgumentError("--workers must be nonnegative"))
    for name in (:alpha1, :alpha2)
        weight = values[name]
        weight === nothing || (isfinite(weight) && weight >= 0) ||
            throw(ArgumentError("$name must be a finite nonnegative weight"))
    end
    return NamedTuple{keys(options)}(Tuple(values[key] for key in keys(options)))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    best_parameters_main()
end

#import Statistics: mean
#data = CSV.read("best_parameters.csv", DataFrame)
#sort(
#    combine(groupby(data, ["alpha", "lambda"]), :estimation => mean),
#    order(:estimation_mean, rev = true),
#)
# equivalent with pandas
# import pandas as pd
# data = pd.read_csv("results_otjoint.csv", sep="\t")
# data.groupby(["alpha", "lambda"]).estimation.mean().sort_values(ascending=False)
