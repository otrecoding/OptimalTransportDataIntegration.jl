using Distributed
using DataFrames
using OptimalTransportDataIntegration
using Printf
using Random
using Statistics

if !isdefined(@__MODULE__, :ExperimentProgress)
    include(joinpath(@__DIR__, "progress.jl"))
end
if !isdefined(@__MODULE__, :experiment_default_workers)
    include(joinpath(@__DIR__, "parallel_config.jl"))
end

const TUNING_ALPHA1_GRID = collect(0.0:0.5:4.0)
const TUNING_ALPHA2_GRID = collect(0.0:0.5:4.0)

function tune_alpha_weights(;
        params = DataParameters(),
        nsimulations = 100,
        validation_seed = 20261123,
        alpha1_grid = TUNING_ALPHA1_GRID,
        alpha2_grid = TUNING_ALPHA2_GRID,
        deltas = [0.0, 0.25],
        initial_alpha2 = 0.0,
        workers = 0,
        iterations = 10,
        epochs = 1000,
        batchsize = 64,
        hidden_layer_size = 10,
        learning_rate = 0.01,
        on_candidate = nothing,
        progress_io = stderr,
        progress_label = "Alpha tuning candidates",
    )
    nsimulations > 0 || throw(ArgumentError("nsimulations must be positive"))
    iterations >= 2 || throw(ArgumentError("iterations must be at least 2 for weights to affect predictions"))
    epochs > 0 || throw(ArgumentError("epochs must be positive"))
    !isempty(alpha1_grid) && all(x -> isfinite(x) && x >= 0, alpha1_grid) ||
        throw(ArgumentError("alpha1_grid must contain finite nonnegative weights"))
    !isempty(alpha2_grid) && all(x -> isfinite(x) && x >= 0, alpha2_grid) ||
        throw(ArgumentError("alpha2_grid must contain finite nonnegative weights"))
    !isempty(deltas) && all(x -> isfinite(x) && x >= 0, deltas) ||
        throw(ArgumentError("deltas must contain finite nonnegative values"))
    initial_alpha2 in alpha2_grid ||
        throw(ArgumentError("initial_alpha2 must be included in alpha2_grid"))
    workers >= 0 || throw(ArgumentError("workers must be nonnegative"))

    scores = DataFrame(
        scenario = Int[], delta = Float64[], alpha1 = Float64[], alpha2 = Float64[],
        accuracy_yb = Float64[], accuracy_za = Float64[], accuracy = Float64[]
    )

    candidate_jobs = [
        (scenario, delta, alpha1, alpha2)
            for scenario in 1:2, delta in deltas, alpha1 in alpha1_grid, alpha2 in alpha2_grid
    ]
    progress = ExperimentProgress(progress_label, length(candidate_jobs); io = progress_io)

    validation_data = Dict{Tuple{Int, Float64}, Vector{DataFrame}}()
    training_seeds = Dict{Tuple{Int, Float64}, Vector{UInt64}}()
    for scenario in 1:2, delta in deltas
        Random.seed!(validation_seed + scenario - 1)
        generator = DiscreteDataGenerator(
            params; scenario = scenario, delta = delta,
            noise_rng = MersenneTwister(validation_seed + scenario - 1)
        )
        validation_data[(scenario, delta)] = [generate(generator) for _ in 1:nsimulations]
        training_seeds[(scenario, delta)] =
            rand(MersenneTwister(validation_seed + scenario - 1), UInt64, nsimulations)
    end

    score_candidate = job -> begin
        scenario, delta, alpha1, alpha2 = job
        method = JointOTBetweenBasesWithPredictors(;
            alpha1 = alpha1, alpha2 = alpha2, reg = 0.0, iterations = iterations,
            epochs = epochs, batchsize = batchsize, hidden_layer_size = hidden_layer_size,
            learning_rate = learning_rate
        )
        metrics = Tuple{Float64, Float64, Float64}[]
        for (i, data) in enumerate(validation_data[(scenario, delta)])
            Random.seed!(training_seeds[(scenario, delta)][i])
            push!(metrics, accuracy(otrecod(data, method)))
        end
        (
            scenario = scenario,
            delta = delta,
            alpha1 = alpha1,
            alpha2 = alpha2,
            accuracy_yb = mean(first.(metrics)),
            accuracy_za = mean(getindex.(metrics, 2)),
            accuracy = mean(last.(metrics)),
        )
    end

    if workers == 0
        for job in candidate_jobs
            result = score_candidate(job)
            push!(scores, result)
            on_candidate === nothing || on_candidate(result)
            advance!(progress)
        end
    else
        project_file = joinpath(dirname(@__DIR__), "Project.toml")
        worker_threads = experiment_worker_threads()
        worker_exeflags = `--project=$(dirname(project_file)) --threads=$worker_threads`
        added_workers = addprocs(workers; exeflags = worker_exeflags, env = experiment_worker_environment())
        try
            for worker in added_workers
                remotecall_fetch(
                    Core.eval, worker, Main,
                    :(using OptimalTransportDataIntegration, Random, Statistics)
                )
                worker_project = remotecall_fetch(Core.eval, worker, Main, :(Base.active_project()))
                worker_project == project_file ||
                    error("Worker $worker loaded unexpected project: $worker_project")
            end
            pool = WorkerPool(added_workers)
            for batch in Iterators.partition(candidate_jobs, workers)
                for result in pmap(score_candidate, pool, batch)
                    push!(scores, result)
                    on_candidate === nothing || on_candidate(result)
                    advance!(progress)
                end
            end
        finally
            rmprocs(added_workers)
        end
    end
    return scores
end

function print_validation_scores(scores, validation_seed; initial_alpha2 = 0.0, io = stdout)
    println(io, "Validation accuracy only; use independent simulations for final evaluation.")
    println(io, "Validation seeds: scenario 1 = $validation_seed, scenario 2 = $(validation_seed + 1)")
    for scenario in 1:2, delta in sort(unique(scores.delta))
        rows = scores[(scores.scenario .== scenario) .& (scores.delta .== delta), :]
        first_stage = rows[rows.alpha2 .== initial_alpha2, :]
        isempty(first_stage) && throw(ArgumentError("initial_alpha2 must be present in each scenario"))
        first_best = first_stage[argmax(first_stage.accuracy_yb), :]
        second_stage = rows[rows.alpha1 .== first_best.alpha1, :]
        second_best = second_stage[argmax(second_stage.accuracy_za), :]
        best = rows[argmax(rows.accuracy), :]

        println(io, "\nScenario $scenario, delta=$delta")
        println(io, "alpha1\talpha2\taccuracy_yb\taccuracy_za\toverall_accuracy")
        for row in eachrow(rows)
            @printf(
                io, "%.3g\t%.3g\t%.6f\t%.6f\t%.6f\n",
                row.alpha1, row.alpha2, row.accuracy_yb, row.accuracy_za, row.accuracy
            )
        end
        @printf(
            io, "Stage 1 (maximize YB accuracy; fixed alpha2=%.3g): alpha1=%.3g, YB=%.6f\n",
            initial_alpha2, first_best.alpha1, first_best.accuracy_yb
        )
        @printf(
            io, "Stage 2 (maximize ZA accuracy; fixed alpha1=%.3g): alpha2=%.3g, ZA=%.6f\n",
            first_best.alpha1, second_best.alpha2, second_best.accuracy_za
        )
        @printf(
            io, "Sequential selection: alpha1=%.3g alpha2=%.3g (YB=%.6f ZA=%.6f overall=%.6f)\n",
            second_best.alpha1, second_best.alpha2,
            second_best.accuracy_yb, second_best.accuracy_za, second_best.accuracy
        )
        @printf(
            io, "Overall selection: alpha1=%.3g alpha2=%.3g (YB=%.6f ZA=%.6f overall=%.6f)\n",
            best.alpha1, best.alpha2, best.accuracy_yb, best.accuracy_za, best.accuracy
        )
    end
    return
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) <= 5 || error("Usage: julia --project experiments/tune_alpha_weights.jl [nsimulations] [validation_seed] [sample_size] [initial_alpha2] [workers]")
    nsimulations = 100
    validation_seed = 20261123
    sample_size = 1000
    initial_alpha2 = 0.0
    workers = experiment_default_workers()
    if length(ARGS) >= 1
        nsimulations = parse(Int, ARGS[1])
    end
    if length(ARGS) >= 2
        validation_seed = parse(Int, ARGS[2])
    end
    if length(ARGS) >= 3
        sample_size = parse(Int, ARGS[3])
    end
    if length(ARGS) >= 4
        initial_alpha2 = parse(Float64, ARGS[4])
    end
    if length(ARGS) >= 5
        workers = parse(Int, ARGS[5])
    end
    sample_size >= 2 || throw(ArgumentError("sample_size must be at least 2"))
    params = DataParameters(nA = sample_size, nB = sample_size)
    scores = tune_alpha_weights(;
        params = params, nsimulations = nsimulations,
        validation_seed = validation_seed, initial_alpha2 = initial_alpha2, workers = workers
    )
    print_validation_scores(scores, validation_seed; initial_alpha2 = initial_alpha2)
end
