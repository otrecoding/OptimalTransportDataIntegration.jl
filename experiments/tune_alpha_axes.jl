if !isdefined(@__MODULE__, :tune_alpha_weights)
    include(joinpath(@__DIR__, "tune_alpha_weights.jl"))
end

function tune_alpha_axes(;
        params = DataParameters(),
        nsimulations = 100,
        validation_seed = 20261123,
        alpha1_grid = TUNING_ALPHA1_GRID,
        alpha2_grid = TUNING_ALPHA2_GRID,
        deltas = [0.0, 0.25],
        workers = 0,
        iterations = 10,
        epochs = 1000,
        batchsize = 64,
        hidden_layer_size = 10,
        learning_rate = 0.01,
    )
    isempty(alpha2_grid) && throw(ArgumentError("alpha2_grid must not be empty"))
    shared_options = (
        params = params,
        nsimulations = nsimulations,
        validation_seed = validation_seed,
        deltas = deltas,
        workers = workers,
        iterations = iterations,
        epochs = epochs,
        batchsize = batchsize,
        hidden_layer_size = hidden_layer_size,
        learning_rate = learning_rate,
    )

    alpha2_for_za = tune_alpha_weights(;
        shared_options...,
        alpha1_grid = [0.0],
        alpha2_grid = alpha2_grid,
        initial_alpha2 = first(alpha2_grid),
        progress_label = "Alpha2 axis candidates",
    )
    alpha1_for_yb = tune_alpha_weights(;
        shared_options...,
        alpha1_grid = alpha1_grid,
        alpha2_grid = [0.0],
        initial_alpha2 = 0.0,
        progress_label = "Alpha1 axis candidates",
    )
    return (alpha2_for_za = alpha2_for_za, alpha1_for_yb = alpha1_for_yb)
end

function print_alpha_axis_results(results; io = stdout)
    for (scores, fixed_description, metric, selection_description) in (
            (results.alpha2_for_za, "alpha1=0", :accuracy_za, "maximize ZA accuracy"),
            (results.alpha1_for_yb, "alpha2=0", :accuracy_yb, "maximize YB accuracy"),
        )
        println(io, "\nFix $fixed_description; $selection_description")
        for scenario in 1:2, delta in sort(unique(scores.delta))
            rows = scores[(scores.scenario .== scenario) .& (scores.delta .== delta), :]
            isempty(rows) && continue
            println(io, "Scenario $scenario, delta=$delta")
            println(io, "alpha1\talpha2\taccuracy_yb\taccuracy_za\toverall_accuracy")
            for row in eachrow(rows)
                @printf(
                    io, "%.3g\t%.3g\t%.6f\t%.6f\t%.6f\n",
                    row.alpha1, row.alpha2, row.accuracy_yb, row.accuracy_za, row.accuracy
                )
            end
            best = rows[argmax(rows[!, metric]), :]
            @printf(
                io, "Selected for scenario %d, delta=%.3g (%s): alpha1=%.3g alpha2=%.3g (YB=%.6f ZA=%.6f overall=%.6f)\n",
                scenario, delta, selection_description, best.alpha1, best.alpha2,
                best.accuracy_yb, best.accuracy_za, best.accuracy
            )
        end
    end
    return
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) <= 4 || error("Usage: julia --project experiments/tune_alpha_axes.jl [nsimulations] [validation_seed] [sample_size] [workers]")
    nsimulations = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 100
    validation_seed = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20261123
    sample_size = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1000
    workers = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : experiment_default_workers()
    sample_size >= 2 || throw(ArgumentError("sample_size must be at least 2"))
    results = tune_alpha_axes(;
        params = DataParameters(nA = sample_size, nB = sample_size),
        nsimulations = nsimulations,
        validation_seed = validation_seed,
        workers = workers,
    )
    print_alpha_axis_results(results)
end
