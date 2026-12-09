using Aqua
using CSV
using DataFrames
using Distributed
using Documenter
using Distances
using OptimalTransportDataIntegration
using Random
using Test

include("precomputed_real_data.jl")

include(joinpath(@__DIR__, "..", "experiments", "best_parameters.jl"))

@testset "Best-parameter cross-entropy weights" begin
    @test sort(collect(keys(ALPHA_WEIGHTS_BY_SCENARIO))) == [1, 2]
    @test all(weights -> weights.alpha1 === nothing && weights.alpha2 === nothing,
        values(ALPHA_WEIGHTS_BY_SCENARIO))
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

@testset "Within-base zero cases" begin
    ot = OptimalTransportDataIntegration
    base = [1, 1, 2, 2]
    inst = Instance(base, reshape([1, 2, 1, 2], :, 1),
        [1, 1, 1, 1], 1:4, [1, 1, 1, 1], 1:3, Euclidean())
    costs = ot.average_distance_to_closest(inst, 1.0)
    @test costs[1, 1] ≈ 0.5
    @test all(iszero, costs[2:end, :])
    @test all(iszero, costs[:, 2:end])
    za, yb = ot.ot_joint(inst, 0.0, 0.0, 1.0)
    @test all(isfinite, za) && all(isfinite, yb)
    @test all(za[:, 2:end, 1] .== 1.0)
    @test all(iszero, za[:, 2:end, 2:end])
    @test all(iszero, yb[:, :, 2:end])

    missing_in_B = Instance(
        [1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
        reshape([1, 1, 2, 2, 3, 3, 1, 1, 1, 2], :, 1),
        fill(1, 10), 1:4, [1, 1, 1, 1, 1, 1, 1, 1, 1, 2], 1:3, Euclidean()
    )
    za, yb = ot.ot_joint(missing_in_B, 0.0, 0.0, 1.0)
    @test za[1, 1, :] ≈ [1.0, 0.0, 0.0]
    @test za[2, 1, :] ≈ [0.0, 1.0, 0.0]
    @test za[3, 1, :] ≈ [0.75, 0.25, 0.0]
    @test za[1, 2, :] ≈ [0.75, 0.25, 0.0]
    @test za[3, 4, :] ≈ [0.75, 0.25, 0.0]
    @test all(isfinite, za) && all(isfinite, yb)
    za, _ = ot.ot_joint(missing_in_B, 0.5, 1.0, 1.0)
    @test 0.0 < sum(za[3, 1, :]) < 0.99

    missing_in_A = Instance(
        [1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        reshape([1, 1, 1, 2, 1, 1, 2, 2, 3, 3], :, 1),
        [1, 1, 1, 2, 1, 1, 1, 1, 1, 1], 1:4, fill(1, 10), 1:3, Euclidean()
    )
    za, yb = ot.ot_joint(missing_in_A, 0.0, 0.0, 1.0)
    @test za[3, 1, :] ≈ [1.0, 0.0, 0.0]
    @test yb[1, :, 1] ≈ [1.0, 0.0, 0.0, 0.0]
    @test yb[2, :, 1] ≈ [0.0, 1.0, 0.0, 0.0]
    @test yb[3, :, 1] ≈ [0.75, 0.25, 0.0, 0.0]
    @test all(isfinite, za) && all(isfinite, yb)
    _, yb = ot.ot_joint(missing_in_A, 0.5, 1.0, 1.0)
    @test 0.0 < sum(yb[3, :, 1]) < 0.99

    disjoint = Instance(base, reshape([1, 1, 2, 2], :, 1),
        [1, 1, 1, 1], 1:4, [1, 1, 1, 1], 1:3, Euclidean())
    za, yb = ot.ot_joint(disjoint, 0.0, 0.0, 1.0)
    @test za[1, 1, :] ≈ [1.0, 0.0, 0.0]
    @test yb[2, :, 1] ≈ [1.0, 0.0, 0.0, 0.0]

    continuous = DataFrame(
        database = [1, 1, 1, 1, 2, 2, 2, 2],
        X1 = [1.1, 1.1, 2.1, 2.1, 1.1, 1.1, 2.1, 2.1],
        Y = [1, 2, 1, 2, 1, 2, 1, 2],
        Z = [1, 2, 1, 2, 1, 2, 1, 2],
    )
    result = otrecod(continuous, JointOTWithinBase(alpha = 0.0, lambda = 0.0))
    @test length(result.yb_pred) == length(result.za_pred) == 4
    continuous.X1 = [1.1, 1.1, 2.1, 2.1, 1.1, 1.1, 1.1, 1.1]
    result = otrecod(continuous, JointOTWithinBase(alpha = 0.0, lambda = 0.0))
    @test length(result.yb_pred) == length(result.za_pred) == 4
    continuous.X1 = [1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 2.1, 2.1]
    result = otrecod(continuous, JointOTWithinBase(alpha = 0.0, lambda = 0.0))
    @test length(result.yb_pred) == length(result.za_pred) == 4
    continuous.X1 = [1.1, 1.1, 1.1, 1.1, 2.1, 2.1, 2.1, 2.1]
    result = otrecod(continuous, JointOTWithinBase(alpha = 0.1, lambda = 0.1))
    @test length(result.yb_pred) == length(result.za_pred) == 4
end

@testset "Cross-entropy weights" begin
    data = DataFrame(
        database = [1, 1, 1, 1, 2, 2, 2, 2],
        X1 = [1, 1, 2, 2, 1, 1, 2, 2],
        Y = [1, 2, 1, 2, 1, 2, 1, 2],
        Z = [1, 2, 1, 2, 1, 2, 1, 2],
    )
    for method in (JointOTBetweenBases, JointOTBetweenBasesDiscreteOrdered)
        @test_throws ArgumentError otrecod(data, method(alpha1 = -1.0))
        @test_throws ArgumentError otrecod(data, method(alpha2 = Inf))
        @test_throws ArgumentError otrecod(data, method(alpha1 = NaN))
        default = otrecod(data, method(iterations = 2))
        weight = 1 / Float32(-log(1.0e-12))
        explicit = otrecod(data, method(iterations = 2, alpha1 = weight, alpha2 = weight))
        @test default.yb_pred == explicit.yb_pred
        @test default.za_pred == explicit.za_pred
    end
    data.X1 = Float64.(data.X1) .+ 0.5
    for method in (JointOTBetweenBasesWithPredictors, JointOTBetweenBasesWithoutOutcomes)
        @test_throws ArgumentError otrecod(data, method(alpha1 = Inf))
        @test_throws ArgumentError otrecod(data, method(alpha2 = -1.0))
        @test_throws ArgumentError otrecod(data, method(alpha2 = NaN))
    end
    for method in (JointOTBetweenBasesJDOT,)
        @test_throws ArgumentError otrecod(data, method(alpha1 = -1.0))
        @test_throws ArgumentError otrecod(data, method(alpha2 = Inf))
    end
    jdot = JointOTBetweenBasesJDOT(reg = 0.0, iterations = 2, epochs = 1, batchsize = 4)
    Random.seed!(90210)
    default_jdot = otrecod(data, jdot)
    Random.seed!(90210)
    explicit_default_jdot = otrecod(data, JointOTBetweenBasesJDOT(
        reg = 0.0, iterations = 2, epochs = 1, batchsize = 4,
        alpha1 = 1 / 4, alpha2 = 1 / 3,
    ))
    @test default_jdot.yb_pred == explicit_default_jdot.yb_pred
    @test default_jdot.za_pred == explicit_default_jdot.za_pred
end

@testset "Prediction-based transport losses update the coupling" begin
    n = 16
    ya = repeat(1:4, outer = 4)
    za = repeat(1:3, outer = cld(n, 3))[1:n]
    data_a = DataFrame(
        database = ones(Int, n), X1 = collect(0.0:n-1), Y = ya, Z = za
    )
    data_b = DataFrame(
        database = fill(2, n), X1 = collect(0.0:n-1) .+ 0.07,
        Y = reverse(ya), Z = reverse(za)
    )
    data = vcat(data_a, data_b)
    methods = (
        JointOTBetweenBasesWithPredictors(reg = 0.0, iterations = 2, epochs = 1, batchsize = 16),
        JointOTBetweenBasesWithoutOutcomes(reg = 0.0, iterations = 2, epochs = 1, batchsize = 16),
        JointOTBetweenBasesJDOT(reg = 0.0, iterations = 2, epochs = 1, batchsize = 16),
    )

    for method in methods
        logger = Test.TestLogger()
        Random.seed!(1234)
        Base.CoreLogging.with_logger(logger) do
            result = otrecod(data, method)
            @test all(x -> 1 <= x <= 4, result.yb_pred)
            @test all(x -> 1 <= x <= 3, result.za_pred)
        end
        delta_logs = filter(record -> startswith(record.message, "Delta:"), logger.logs)
        deltas = parse.(Float64, [split(record.message)[2] for record in delta_logs])
        @test length(deltas) == 2
        @test deltas[2] > 1.0e-6
    end
end

@testset "Discrete generator Z noise" begin
    params = DataParameters(nA = 160, nB = 160)
    seed = 73129
    for scenario in 1:2
        Random.seed!(seed)
        default_generator = DiscreteDataGenerator(params; scenario = scenario)
        default_data = generate(default_generator)

        Random.seed!(seed)
        zero_generator = DiscreteDataGenerator(
            params; scenario = scenario, delta = 0.0, noise_rng = MersenneTwister(seed)
        )
        zero_data = generate(zero_generator)
        @test zero_data == default_data

        Random.seed!(seed)
        noisy_generator = DiscreteDataGenerator(
            params; scenario = scenario, delta = 0.25, noise_rng = MersenneTwister(seed)
        )
        noisy_data = generate(noisy_generator)
        @test noisy_data[!, names(noisy_data, r"^X")] == default_data[!, names(default_data, r"^X")]
        @test noisy_data.Y == default_data.Y
        @test any(noisy_data.Z .!= default_data.Z)
        @test noisy_generator.binsYA == default_generator.binsYA
        @test noisy_generator.binsYB == default_generator.binsYB
        if scenario == 1
            @test noisy_generator.binsZA == noisy_generator.binsZB
        else
            @test noisy_generator.binsZA != noisy_generator.binsZB
            @test any(noisy_data.Z[noisy_data.database .== 1] .!= default_data.Z[default_data.database .== 1])
            @test any(noisy_data.Z[noisy_data.database .== 2] .!= default_data.Z[default_data.database .== 2])
        end
    end
    @test_throws ArgumentError DiscreteDataGenerator(params; delta = -0.1)
end

include(joinpath(@__DIR__, "..", "experiments", "tune_alpha_weights.jl"))
include(joinpath(@__DIR__, "..", "experiments", "tune_alpha_axes.jl"))

@testset "Alpha weight validation search" begin
    params = DataParameters(nA = 40, nB = 40)
    options = (
        params = params, nsimulations = 1, validation_seed = 314159,
        alpha1_grid = [0.0, 0.1, 4.0], alpha2_grid = [0.0, 0.00001],
        deltas = [0.0, 0.25],
        iterations = 2, epochs = 1, batchsize = 32,
    )
    scores = tune_alpha_weights(; options...)
    @test size(scores, 1) == 24
    @test scores == tune_alpha_weights(; options...)
    @test all(x -> 0 <= x <= 1, scores.accuracy)
    @test sort(unique(scores.alpha1)) == [0.0, 0.1, 4.0]
    @test sort(unique(scores.alpha2)) == [0.0, 0.00001]
    @test sort(unique(scores.delta)) == [0.0, 0.25]
    @test_throws ArgumentError tune_alpha_weights(; nsimulations = 0)
    @test_throws ArgumentError tune_alpha_weights(; iterations = 1)
    @test_throws ArgumentError tune_alpha_weights(; epochs = 0)
    @test_throws ArgumentError tune_alpha_weights(; alpha1_grid = Float64[])
    @test_throws ArgumentError tune_alpha_weights(; alpha2_grid = [-1.0])
    @test_throws ArgumentError tune_alpha_weights(; alpha2_grid = [0.01], initial_alpha2 = 0.0)
    @test length(TUNING_ALPHA1_GRID) == 41
    @test TUNING_ALPHA1_GRID ≈ [i / 10 for i in 0:40]
    @test first(TUNING_ALPHA1_GRID) == 0.0 && last(TUNING_ALPHA1_GRID) == 4.0
    @test TUNING_ALPHA2_GRID == [0.0, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3, 1e-2]
    @test scores == tune_alpha_weights(; options..., workers = 0)
    parallel_scores = tune_alpha_weights(; options..., workers = 2)
    @test parallel_scores == scores
    @test nprocs() == 1

    for scenario in 1:2, delta in (0.0, 0.25)
        Random.seed!(314159 + scenario - 1)
        generator = DiscreteDataGenerator(
            params; scenario = scenario, delta = delta,
            noise_rng = MersenneTwister(314159 + scenario - 1)
        )
        data = generate(generator)
        method = JointOTBetweenBasesWithPredictors(
            alpha1 = 0.1, alpha2 = 0.00001, reg = 0.0, iterations = 2,
            epochs = 1, batchsize = 32
        )
        training_seeds = rand(MersenneTwister(314159 + scenario - 1), UInt64, 1)
        Random.seed!(training_seeds[1])
        expected = accuracy(otrecod(data, method))
        row = only(eachrow(scores[
            (scores.scenario .== scenario) .& (scores.delta .== delta) .&
                (scores.alpha1 .== 0.1) .&
                (scores.alpha2 .== 0.00001), :
        ]))
        @test [row.accuracy_yb, row.accuracy_za, row.accuracy] ≈ collect(expected)
    end

    io = IOBuffer()
    print_validation_scores(scores, 314159; io = io)
    output = String(take!(io))
    @test occursin("Scenario 1, delta=0.0", output) && occursin("Scenario 2, delta=0.25", output)
    @test length(collect(eachmatch(r"Sequential selection:", output))) == 4
    @test length(collect(eachmatch(r"Overall selection:", output))) == 4
    @test occursin("independent simulations", output)
    for scenario in 1:2, delta in (0.0, 0.25)
        rows = scores[(scores.scenario .== scenario) .& (scores.delta .== delta), :]
        best = rows[argmax(rows.accuracy), :]
        @test occursin(
            @sprintf("Overall selection: alpha1=%.3g alpha2=%.3g (YB=%.6f ZA=%.6f overall=%.6f)",
                best.alpha1, best.alpha2, best.accuracy_yb, best.accuracy_za, best.accuracy),
            output,
        )
    end

    synthetic_base = DataFrame(
        scenario = repeat([1, 2], inner = 4),
        alpha1 = repeat([0.25, 0.25, 0.5, 0.5], 2),
        alpha2 = repeat([0.0, 0.01, 0.0, 0.01], 2),
        accuracy_yb = [0.7, 0.95, 0.8, 0.2, 0.8, 0.6, 0.8, 0.9],
        accuracy_za = [0.5, 0.8, 0.4, 0.9, 0.4, 0.7, 0.3, 0.8],
        accuracy = [0.6, 0.875, 0.6, 0.55, 0.6, 0.65, 0.55, 0.85],
    )
    synthetic = vcat(
        transform(copy(synthetic_base), :scenario => (_ -> fill(0.0, nrow(synthetic_base))) => :delta),
        transform(copy(synthetic_base), :scenario => (_ -> fill(0.25, nrow(synthetic_base))) => :delta),
    )
    io = IOBuffer()
    print_validation_scores(synthetic, 314159; io = io)
    output = String(take!(io))
    @test occursin("Scenario 1, delta=0.0", output)
    @test occursin("Scenario 1, delta=0.25", output)
    @test occursin("Stage 1 (maximize YB accuracy; fixed alpha2=0): alpha1=0.5, YB=0.800000", output)
    @test occursin("Stage 2 (maximize ZA accuracy; fixed alpha1=0.5): alpha2=0.01, ZA=0.900000", output)
    @test occursin("Sequential selection: alpha1=0.5 alpha2=0.01 (YB=0.200000 ZA=0.900000 overall=0.550000)", output)
    @test occursin("Overall selection: alpha1=0.25 alpha2=0.01 (YB=0.950000 ZA=0.800000 overall=0.875000)", output)
    @test occursin("Stage 1 (maximize YB accuracy; fixed alpha2=0): alpha1=0.25, YB=0.800000", output)
    @test occursin("Sequential selection: alpha1=0.25 alpha2=0.01 (YB=0.600000 ZA=0.700000 overall=0.650000)", output)
    @test occursin("Overall selection: alpha1=0.5 alpha2=0.01 (YB=0.900000 ZA=0.800000 overall=0.850000)", output)
    io = IOBuffer()
    print_validation_scores(synthetic, 314159; initial_alpha2 = 0.01, io = io)
    @test occursin("Stage 1 (maximize YB accuracy; fixed alpha2=0.01): alpha1=0.25, YB=0.950000", String(take!(io)))
    @test_throws ArgumentError print_validation_scores(synthetic, 314159; initial_alpha2 = 1.0, io = IOBuffer())

    endpoints = DataFrame(
        scenario = repeat([1, 2], inner = 4), delta = zeros(8),
        alpha1 = repeat([0.0, 0.0, 4.0, 4.0], 2),
        alpha2 = repeat([0.0, 0.01, 0.0, 0.01], 2),
        accuracy_yb = repeat([0.9, 0.3, 0.4, 0.5], 2),
        accuracy_za = repeat([0.2, 0.8, 0.3, 0.6], 2),
        accuracy = repeat([0.55, 0.55, 0.35, 0.95], 2),
    )
    io = IOBuffer()
    print_validation_scores(endpoints, 314159; io = io)
    output = String(take!(io))
    @test occursin("Sequential selection: alpha1=0 alpha2=0.01 (YB=0.300000 ZA=0.800000 overall=0.550000)", output)
    @test occursin("Overall selection: alpha1=4 alpha2=0.01 (YB=0.500000 ZA=0.600000 overall=0.950000)", output)
end

@testset "Alpha axis validation searches" begin
    params = DataParameters(nA = 40, nB = 40)
    options = (
        params = params, nsimulations = 1, validation_seed = 271828,
        alpha1_grid = [0.25, 0.5], alpha2_grid = [0.0, 0.00001],
        deltas = [0.0, 0.25],
        iterations = 2, epochs = 1, batchsize = 32,
    )
    results = tune_alpha_axes(; options...)
    @test size(results.alpha2_for_za, 1) == 8
    @test size(results.alpha1_for_yb, 1) == 8
    @test all(iszero, results.alpha2_for_za.alpha1)
    @test all(iszero, results.alpha1_for_yb.alpha2)
    @test sort(unique(results.alpha2_for_za.alpha2)) == [0.0, 0.00001]
    @test sort(unique(results.alpha1_for_yb.alpha1)) == [0.25, 0.5]
    @test results == tune_alpha_axes(; options..., workers = 2)
    @test nprocs() == 1

    io = IOBuffer()
    print_alpha_axis_results(results; io = io)
    output = String(take!(io))
    @test occursin("Fix alpha1=0; maximize ZA accuracy", output)
    @test occursin("Fix alpha2=0; maximize YB accuracy", output)
    @test occursin("Selected for scenario 2, delta=0.25", output)
    @test occursin("overall=", output)
end

params = DataParameters(nA = 1000, nB = 1000)

rng = DiscreteDataGenerator(params, n = 1000, scenario = 1)

data = generate(rng)


@testset "discrete covariables JointOTBetweenBasesDiscreteOrdered" begin

    @test all(accuracy(otrecod(data, JointOTBetweenBasesDiscreteOrdered())) .> 0.0)

end

@testset "check data generator" begin

    @test sort(unique(data.Y)) ≈ [1, 2, 3, 4]
    @test sort(unique(data.Z)) ≈ [1, 2, 3]

end

@testset "discrete covariables JointOTWithinBase" begin

    result = otrecod(data, JointOTWithinBase())
    @test all(accuracy(result) .> 0.5)

end

@testset "discrete covariables SimpleLearning" begin

    result = otrecod(data, SimpleLearning())
    @test all(accuracy(result) .> 0.0)

end

@testset "SimpleLearning one-hot categories" begin

    x = [1 2; 5 4]
    encoded = OptimalTransportDataIntegration.onehot(x)
    @test size(encoded) == (9, 2)
    @test encoded[5, 2] == 1

    encoded_subset = OptimalTransportDataIntegration.onehot(x[1:1, :]; nlevels = [5, 4])
    @test size(encoded_subset, 1) == 9

end

@testset "SimpleLearning linear hidden layer" begin

    model = OptimalTransportDataIntegration._simple_learning_model(1, 1, 1)
    hidden, output = model.layers
    hidden.weight .= 1
    hidden.bias .= 0
    output.weight .= 1
    output.bias .= 0

    @test model(reshape(Float32[-1, 1], 1, :)) == reshape(Float32[-1, 1], 1, :)

end

data = CSV.read(joinpath(@__DIR__, "data_good.csv"), DataFrame)

@testset "Unbalanced method with good data" begin

    @time result = otrecod(data, JointOTBetweenBases())
    @test all(accuracy(result) .> 0.5)

end

@testset "Balanced method with good data" begin

    @time result = otrecod(data, JointOTBetweenBases(reg_m1 = 0.0, reg_m2 = 0.0))
    println(accuracy(result))

end

data = CSV.read(joinpath(@__DIR__, "data_bad.csv"), DataFrame)

@testset "Unbalanced method with bad data" begin

    @time result = otrecod(data, JointOTBetweenBases())
    println(accuracy(result))

end

@testset "Balanced method with bad data" begin

    @time result = otrecod(data, JointOTBetweenBases(reg_m1 = 0.0, reg_m2 = 0.0))
    println(accuracy(result))

end

rng = ContinuousDataGenerator(params, scenario = 1)
data = generate(rng)

@testset "continuous covariables SimpleLearning" begin

    result = otrecod(data, SimpleLearning(epochs = 1, batchsize = 128))
    @test length(result.yb_pred) == count(==(2), data.database)
    @test length(result.za_pred) == count(==(1), data.database)
    @test all(x -> x in 1:4, result.yb_pred)
    @test all(x -> x in 1:3, result.za_pred)

end

@testset "JointOTWithinBase" begin

    @test all(accuracy(otrecod(data, JointOTWithinBase())) .> 0.0)

end

@testset "JointOTBetweenBasesWithPredictors" begin

    @test all(accuracy(otrecod(data, JointOTBetweenBasesWithPredictors())) .> 0.0)

end

@testset "JointOTBetweenBasesWithoutOutcomes" begin

    @test all(accuracy(otrecod(data, JointOTBetweenBasesWithoutOutcomes(reg = 0.0))) .> 0.0)

end

@testset "JointOTBetweenBasesJDOT" begin

    @test all(accuracy(otrecod(data, JointOTBetweenBasesJDOT(reg = 0.0))) .> 0.0)

end

@testset "JointOTDABetweenBasesCovariables" begin

    @test all(accuracy(otrecod(data, JointOTDABetweenBasesCovariables(reg = 0.0))) .> 0.0)

end

@testset "JointOTDABetweenBasesOutcomes" begin

    @test all(accuracy(otrecod(data, JointOTDABetweenBasesOutcomes(reg = 0.0))) .> 0.0)

end

@testset "JointOTDABetweenBasesOutcomesWithPredictors" begin

    @test all(accuracy(otrecod(data, JointOTDABetweenBasesOutcomesWithPredictors(reg = 0.0))) .> 0.0)

end


@testset "Aqua.jl" begin
    Aqua.test_all(OptimalTransportDataIntegration)
end

@testset "doctests" begin
    DocMeta.setdocmeta!(
        OptimalTransportDataIntegration,
        :DocTestSetup,
        :(using OptimalTransportDataIntegration);
        recursive = true,
    )
    doctest(
        OptimalTransportDataIntegration;
        doctestfilters = [
            r"{([a-zA-Z0-9]+,\s?)+[a-zA-Z0-9]+}",
            r"(Array{[a-zA-Z0-9]+,\s?1}|Vector{[a-zA-Z0-9]+})",
            r"(Array{[a-zA-Z0-9]+,\s?2}|Matrix{[a-zA-Z0-9]+})",
        ],
    )
end
