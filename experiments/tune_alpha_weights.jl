using DataFrames
using OptimalTransportDataIntegration
using Printf
using Random
using Statistics

function tune_alpha_weights(;
        params = DataParameters(),
        nsimulations = 100,
        validation_seed = 20261123,
        alpha1_grid = [0.25, 0.5, 1.0, 2.0, 4.0],
        alpha2_grid = [0.0, 0.00001, 0.0001, 0.001, 0.01],
        deltas = [0.0, 0.25],
        initial_alpha2 = 0.0,
        iterations = 10,
        epochs = 1000,
        batchsize = 64,
        hidden_layer_size = 10,
        learning_rate = 0.01,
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

    scores = DataFrame(
        scenario = Int[], delta = Float64[], alpha1 = Float64[], alpha2 = Float64[],
        accuracy_yb = Float64[], accuracy_za = Float64[], accuracy = Float64[]
    )

    for scenario in 1:2, delta in deltas
        Random.seed!(validation_seed + scenario - 1)
        generator = DiscreteDataGenerator(
            params; scenario = scenario, delta = delta,
            noise_rng = MersenneTwister(validation_seed + scenario - 1)
        )
        validation_data = [generate(generator) for _ in 1:nsimulations]
        training_seeds = rand(MersenneTwister(validation_seed + scenario - 1), UInt64, nsimulations)

        for alpha1 in alpha1_grid, alpha2 in alpha2_grid
            method = JointOTBetweenBasesWithPredictors(;
                alpha1 = alpha1, alpha2 = alpha2, reg = 0.0, iterations = iterations,
                epochs = epochs, batchsize = batchsize, hidden_layer_size = hidden_layer_size,
                learning_rate = learning_rate
            )
            metrics = Tuple{Float64, Float64, Float64}[]
            for (i, data) in enumerate(validation_data)
                Random.seed!(training_seeds[i])
                push!(metrics, accuracy(otrecod(data, method)))
            end
            push!(scores, (
                scenario, delta, alpha1, alpha2,
                mean(first.(metrics)), mean(getindex.(metrics, 2)), mean(last.(metrics))
            ))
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
            @printf(io, "%.3g\t%.3g\t%.6f\t%.6f\t%.6f\n",
                row.alpha1, row.alpha2, row.accuracy_yb, row.accuracy_za, row.accuracy)
        end
        @printf(io, "Stage 1 (maximize YB accuracy; fixed alpha2=%.3g): alpha1=%.3g, YB=%.6f\n",
            initial_alpha2, first_best.alpha1, first_best.accuracy_yb)
        @printf(io, "Stage 2 (maximize ZA accuracy; fixed alpha1=%.3g): alpha2=%.3g, ZA=%.6f\n",
            first_best.alpha1, second_best.alpha2, second_best.accuracy_za)
        @printf(io, "Sequential selection: alpha1=%.3g alpha2=%.3g (YB=%.6f ZA=%.6f overall=%.6f)\n",
            second_best.alpha1, second_best.alpha2,
            second_best.accuracy_yb, second_best.accuracy_za, second_best.accuracy)
        @printf(io, "Overall selection: alpha1=%.3g alpha2=%.3g (YB=%.6f ZA=%.6f overall=%.6f)\n",
            best.alpha1, best.alpha2, best.accuracy_yb, best.accuracy_za, best.accuracy)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) <= 4 || error("Usage: julia --project experiments/tune_alpha_weights.jl [nsimulations] [validation_seed] [sample_size] [initial_alpha2]")
    nsimulations = 100
    validation_seed = 20261123
    sample_size = 1000
    initial_alpha2 = 0.0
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
    sample_size >= 2 || throw(ArgumentError("sample_size must be at least 2"))
    params = DataParameters(nA = sample_size, nB = sample_size)
    scores = tune_alpha_weights(; params = params, nsimulations = nsimulations,
        validation_seed = validation_seed, initial_alpha2 = initial_alpha2)
    print_validation_scores(scores, validation_seed; initial_alpha2 = initial_alpha2)
end
