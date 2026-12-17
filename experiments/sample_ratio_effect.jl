using DelimitedFiles
using OptimalTransportDataIntegration
include(joinpath(@__DIR__, "alpha_weights.jl"))

function sample_ratio_effect_continuous(nsimulations::Int, ratios)

    progress = ExperimentProgress("Continuous sample-ratio simulations", 2 * length(ratios) * nsimulations)
    outfile = "sample_ratio_effect_continuous.csv"
    header = ["id", "nA", "nB", "estyb", "estza", "est", "method", "scenario"]

    return open(outfile, "w") do io

        writedlm(io, hcat(header...))

        for r in ratios, scenario in (1, 2)

            weights = ALPHA_WEIGHTS_BY_SCENARIO[scenario]
            nA = 1000
            nB = nA ÷ r
            params = DataParameters(nB = nB)
            rng = ContinuousDataGenerator(params, scenario = scenario)

            for i in 1:nsimulations

                data = generate(rng)

                #OT Transport of the joint distribution of covariates and outcomes.
                alpha, lambda = 0.0, 0.0
                result = otrecod(data, JointOTWithinBase(alpha = alpha, lambda = lambda))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "wi" scenario])

                #OT-r Regularized Transport
                alpha, lambda = best_parameters(:within, :continuous, scenario)
                result = otrecod(data, JointOTWithinBase(alpha = alpha, lambda = lambda))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "wi-r" scenario])

                #OTE Balanced transport of covariates and estimated outcomes
                result = otrecod(data, JointOTBetweenBasesWithPredictors(; reg = 0.0, weights...))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "be" scenario])

                #OTE Balanced transport of covariates and estimated outcomes
                reg, reg_m = best_parameters(:between, :continuous, scenario)
                result = otrecod(data, JointOTBetweenBasesWithPredictors(; reg = reg, reg_m1 = reg_m, reg_m2 = reg_m, weights...))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "be-un-r" scenario])

                #SL Simple Learning
                result = otrecod(data, SimpleLearning())
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "sl" scenario])

                advance!(progress)
            end

        end

    end

end

function sample_ratio_effect_discrete(nsimulations::Int, ratios)

    progress = ExperimentProgress("Discrete sample-ratio simulations", 2 * length(ratios) * nsimulations)
    outfile = "sample_ratio_effect_discrete.csv"
    header = ["id", "nA", "nB", "estyb", "estza", "est", "method", "scenario"]

    return open(outfile, "w") do io

        writedlm(io, hcat(header...))

        for r in ratios, scenario in (1, 2)

            weights = ALPHA_WEIGHTS_BY_SCENARIO[scenario]
            nA = 1000
            nB = nA ÷ r
            params = DataParameters(nB = nB)
            rng = DiscreteDataGenerator(params, scenario = scenario)

            for i in 1:nsimulations

                data = generate(rng)

                #OT Transport of the joint distribution of covariates and outcomes.
                alpha, lambda = 0.0, 0.0
                result = otrecod(data, JointOTWithinBase(alpha = alpha, lambda = lambda))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "wi" scenario])

                #OT-r Regularized Transport
                alpha, lambda = best_parameters(:within, :discrete, scenario)
                result = otrecod(data, JointOTWithinBase(alpha = alpha, lambda = lambda))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "wi-r" scenario])

                #OTE Balanced transport of covariates and estimated outcomes
                result = otrecod(data, JointOTBetweenBases(; reg = 0.0, weights...))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "be" scenario])

                #OTE Balanced transport of covariates and estimated outcomes
                reg, reg_m = best_parameters(:between, :discrete, scenario)
                result = otrecod(data, JointOTBetweenBases(; reg = reg, reg_m1 = reg_m, reg_m2 = reg_m, weights...))
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "be-un-r" scenario])

                #SL Simple Learning
                result = otrecod(data, SimpleLearning())
                estyb, estza, est = accuracy(result)
                writedlm(io, [i params.nA params.nB estyb estza est "sl" scenario])

                advance!(progress)
            end

        end

    end

end

nsimulations = 100
@time sample_ratio_effect_continuous(nsimulations, (1, 2, 5, 10))
@time sample_ratio_effect_discrete(nsimulations, (1, 2, 5, 10))
