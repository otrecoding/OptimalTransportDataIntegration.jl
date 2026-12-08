using OptimalTransportDataIntegration
using DelimitedFiles
include(joinpath(@__DIR__, "alpha_weights.jl"))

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
                    writedlm(io, [
                        i m λ est_yb est_za est "within" scenario discrete missing missing missing missing
                    ])

                end

                for r in reg, r_m in reg_m

                    result = otrecod(data, JointOTBetweenBasesWithPredictors(
                        reg = r, reg_m1 = r_m, reg_m2 = r_m, alpha1 = weight1, alpha2 = weight2
                    ))
                    est_yb, est_za, est = accuracy(result)
                    writedlm(io, [
                        i missing missing est_yb est_za est "between" scenario discrete r r_m weight1 weight2
                    ])

                end

            end

        end

    end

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
                    writedlm(io, [
                        i m λ est_yb est_za est "within" scenario discrete missing missing missing missing
                    ])

                end

                for r in reg, r_m in reg_m

                    result = otrecod(data, JointOTBetweenBases(
                        reg = r, reg_m1 = r_m, reg_m2 = r_m, alpha1 = weight1, alpha2 = weight2
                    ))
                    est_yb, est_za, est = accuracy(result)
                    writedlm(io, [
                        i missing missing est_yb est_za est "between" scenario discrete r r_m weight1 weight2
                    ])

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

function best_parameters_main(args = ARGS)
    weights = parse_best_parameters_args(args)
    if isnothing(weights)
        println("Usage: julia --project experiments/best_parameters.jl [--alpha1 VALUE] [--alpha2 VALUE]")
        return nothing
    end
    best_parameters_discrete(1, 100; weights...)
    best_parameters_continuous(1, 100; weights...)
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
