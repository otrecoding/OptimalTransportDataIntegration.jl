using DataFrames
using Flux
using OptimalTransportDataIntegration
using Random
using Test

include(joinpath(@__DIR__, "..", "examples", "prepare_real_data.jl"))

@testset "Revised real-data workflow" begin
    raw = DataFrame(
        database = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
        X1 = [1.1, 1.2, 2.1, 2.2, 3.1, 3.2, 4.1, 4.2, 5.1, 5.2],
        X2 = ["0", "1", "1", "0", "0", "1", "1", "0", "0", "1"],
        X3 = ["1", "0", "1", "0", "1", "0", "1", "0", "1", "0"],
        X4 = [2.1, 2.2, 3.1, 3.2, 4.1, 4.2, 5.1, 5.2, 6.1, 6.2],
        X5 = ["3", "12", "4", "6", "5", "5", "6", "4", "12", "3"],
        Y = ["T12", missing, "T3", missing, "T4", missing, "T12", missing, "T3", missing],
        Z = [missing, "P12", missing, "P3", missing, "P4", missing, "P5", missing, "P6"],
    )
    untouched = deepcopy(raw)
    within_input = prepare_real_data(raw; method = :within)
    between_input = prepare_real_data(raw; method = :between)
    @test isequal(raw, untouched)
    @test within_input.X == between_input.X
    @test within_input.A.X5 == 1:5
    @test within_input.B.X5 == 5:-1:1
    @test within_input.A.Y == [1, 2, 3, 1, 2]
    @test within_input.B.Z == 1:5
    @test size(within_input.X) == (10, 5)
    @test_throws KeyError prepare_real_data(
        transform(raw, :X5 => ByRow(_ -> "9") => :X5); method = :within,
    )
    A, B = within_input.A, within_input.B
    columns = [:X1, :X2, :X3, :X4, :X5]
    D = prepare_gower_distance(
        A[:, columns], B[:, columns];
        continuous = [:X1, :X4], categorical = [:X2, :X3, :X5],
    )
    XA = permutedims(within_input.X[1:5, :])
    XB = permutedims(within_input.X[6:10, :])
    @test all(x -> !(x in eachcol(XB)), eachcol(XA))
    result = optimize_within_precomputed(
        XA, XB, within_input.YA, within_input.ZB, D;
        alpha = 0.1, lambda = 0.1,
    )
    @test size(result.probabilities_za) == (5, 5)
    @test size(result.probabilities_yb) == (5, 3)
    @test all(isfinite, result.probabilities_za)
    @test all(isfinite, result.probabilities_yb)
    @test minimum(result.probabilities_za) >= -1.0e-8
    @test minimum(result.probabilities_yb) >= -1.0e-8
    instance = result.instance
    ot = OptimalTransportDataIntegration
    @test all(iszero, ot.average_distance_to_closest(instance, 0.01))
    conditional_za, conditional_yb = ot.ot_joint(instance, 0.0, 0.0, 1.0)
    a_only = findfirst(isempty, instance.indXB)
    b_only = findfirst(isempty, instance.indXA)
    @test conditional_za[b_only, 1, :] ≈ fill(0.2, 5)
    @test all(iszero, conditional_yb[a_only, :, 1])
    table_A = real_data_result_table(
        A.Y, result.prediction_za, 3, 5; scores = result.probabilities_za,
    )
    table_B = real_data_result_table(
        B.Z, result.prediction_yb, 5, 3; scores = result.probabilities_yb,
    )
    @test nrow(table_A) == nrow(table_B) == 15
    @test sum(table_A.count) == sum(table_B.count) == 5
    @test sum(table_A.percentage) ≈ 100
    @test all(ismissing, table_A.std_score[table_A.count .<= 1])
    summary = real_data_result_table(
        [1, 1, 2], [1, 1, 2], 2, 2;
        scores = [0.8 0.2; 0.6 0.4; 0.3 0.7]
    )
    @test summary.mean_score[1] ≈ 0.7
    @test summary.std_score[1] ≈ sqrt(0.02)
    @test summary.percentage ≈ [200 / 3, 0, 0, 100 / 3]
    @test ismissing(summary.std_score[4])

    raw_A = Float32.(permutedims(Matrix(A[:, columns])))
    raw_B = Float32.(permutedims(Matrix(B[:, columns])))
    C0 = Float32.(D .^ 2 ./ maximum(abs2, D))
    opts = (reg = 0.0, iterations = 2, epochs = 1, batchsize = 5, alpha1 = 1.0e-7, alpha2 = 2.0)
    Random.seed!(421)
    default_result = optimize_between_precomputed(raw_A, raw_B, within_input.YA, within_input.ZB, C0; opts...)
    Random.seed!(421)
    between = optimize_between_precomputed(
        raw_A, raw_B, within_input.YA, within_input.ZB, C0;
        opts..., return_probabilities = true,
    )
    @test default_result == (between.prediction_yb, between.prediction_za)
    @test size(between.probabilities_za) == (5, 5)
    @test size(between.probabilities_yb) == (5, 3)
    @test all(isfinite, between.probabilities_za) && all(isfinite, between.probabilities_yb)
    @test vec(sum(between.probabilities_za; dims = 2)) ≈ ones(5)
    @test vec(sum(between.probabilities_yb; dims = 2)) ≈ ones(5)
    @test Flux.onecold(permutedims(between.probabilities_za)) == between.prediction_za
    @test Flux.onecold(permutedims(between.probabilities_yb)) == between.prediction_yb
    between_table = real_data_result_table(
        A.Y, between.prediction_za, 3, 5; scores = between.probabilities_za,
    )
    @test sum(between_table.count) == 5
    @test all(!ismissing, between_table.mean_score[between_table.count .> 0])
end
