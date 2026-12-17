using Test
using OptimalTransportDataIntegration: prediction_stats

include(joinpath(@__DIR__, "..", "examples", "real_data_probability_results.jl"))

@testset "Prediction statistics" begin
    stats = prediction_stats([2, 1, 2, 2], [1, 2, 1, 2], [0.6, 0.47, 0.9, 0.82])
    @test names(stats) == ["Y", "pred", "mean_prob", "std_prob"]
    group = only(eachrow(stats[(stats.Y .== 2) .& (stats.pred .== 1), :]))
    @test group.mean_prob == 0.75
    @test group.std_prob == 0.21
    single = only(eachrow(stats[(stats.Y .== 1) .& (stats.pred .== 2), :]))
    @test single.mean_prob == 0.47
    @test isnan(single.std_prob)
    @test nrow(stats) == 3
    empty_stats = prediction_stats(Int[], Int[], Float64[])
    @test names(empty_stats) == names(stats)
    @test nrow(empty_stats) == 0
    @test_throws DimensionMismatch prediction_stats([1], Int[], [0.5])
    @test_throws DimensionMismatch prediction_stats([1], [1], Float64[])
end

@testset "Real-data probability results" begin
    za = [0.2 0.3 0.5; 0.6 0.1 0.3]
    yb = [0.1 0.9; 0.4 0.6; 0.7 0.3]
    ya = [1, 1]
    zb = [2, 2, 3]
    result = real_data_probability_results(za, yb, ya, zb)
    @test result.za_pred == za
    @test result.yb_pred == yb
    @test result.za_summary.category == 1:3
    @test result.za_summary.mean ≈ [0.4, 0.2, 0.4]
    @test result.za_summary.variance ≈ [0.08, 0.02, 0.02]
    @test result.za_summary.std ≈ sqrt.([0.08, 0.02, 0.02])
    @test result.yb_summary.category == 1:2
    @test result.yb_summary.mean ≈ [0.4, 0.6]
    @test result.yb_summary.variance ≈ [0.09, 0.09]
    @test result.yb_summary.std ≈ [0.3, 0.3]
    group = only(
        eachrow(
            result.yb_grouped_summary[
                (result.yb_grouped_summary.Y .== 2) .& (result.yb_grouped_summary.pred .== 2), :,
            ]
        )
    )
    @test group.mean_prob == 0.75
    @test group.std_prob == 0.21
    @test isnan(only(result.za_grouped_summary.std_prob[1:1]))

    labels = real_data_probability_results(za, yb, ya, zb; hard_labels = true)
    @test labels.za_pred == [3, 1]
    @test labels.yb_pred == [2, 2, 1]
    @test labels.za_summary == result.za_summary
    @test labels.yb_summary == result.yb_summary
    @test all(isnan, real_data_probability_results(za[1:1, :], yb, ya[1:1], zb).za_summary.variance)
    @test_throws ArgumentError real_data_probability_results(zeros(0, 3), yb, Int[], zb)
    @test_throws ArgumentError real_data_probability_results(za, zeros(3, 0), ya, zb)
    @test_throws DimensionMismatch real_data_probability_results(za, yb, ya[1:1], zb)

    scores = [2.0 1.0; 0.0 0.0]
    normalized = @test_logs (:warn, r"zero-mass") normalize_real_data_scores(scores, [1, 3])
    @test normalized ≈ [2 / 3 1 / 3; 1 / 4 3 / 4]
    @test scores == [2.0 1.0; 0.0 0.0]
    @test_throws ArgumentError normalize_real_data_scores([0.1 -0.5], [1, 1])
    @test_throws DimensionMismatch normalize_real_data_scores(scores, [1])
end
