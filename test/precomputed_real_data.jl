using StatsBase

@testset "Gower comparable features" begin
    ot = OptimalTransportDataIntegration
    A = DataFrame(
        x = [0.0, missing, 0.0, missing],
        constant = fill(5.0, 4),
        unavailable = fill(missing, 4),
        category = ["a", "a", missing, missing],
    )
    B = DataFrame(
        x = [5.0, 10.0, missing, missing, 5.0],
        constant = fill(5.0, 5),
        unavailable = fill(missing, 5),
        category = ["b", missing, "b", missing, "a"],
    )
    continuous = [:x, :constant, :unavailable]
    categorical = [:category]
    metric = ot.Gower(continuous, categorical, vcat(A, B))
    D = ot.pairwise_gower(metric, A, B)
    @test D[1, 1] == 0.75
    @test D[1, 5] == 0.25
    @test D[1, 2] == 1.0
    @test D[2, 1] == 1.0
    @test D[1, 3] == 1.0
    @test D[2, 2] == 0.0
    @test D[3, 3] == 0.0
    @test D[4, 4] == 0.0
    @test ot.pairwise_gower(metric, B, A) == permutedims(D)
    @test ot.prepare_gower_distance(A, B; continuous, categorical) == D
end

@testset "Precomputed real-data optimizer inputs" begin
    ot = OptimalTransportDataIntegration
    A = DataFrame(
        x = Float64.(1:6),
        category = [1, 1, 2, 2, 3, 3],
    )
    B = DataFrame(
        x = Float64.(1:6) .+ 0.1,
        category = [1, 1, 2, 2, 1, 2],
    )
    D = ot.prepare_gower_distance(
        A, B; continuous = [:x], categorical = [:category]
    )
    @test size(D) == (6, 6)
    @test all((D .>= 0) .& (D .<= 1))
    @test D[1, 1] < D[1, 6]

    XA = reshape([1, 1, 2, 2, 3, 3], 1, :)
    XB = reshape([1, 1, 2, 2, 1, 2], 1, :)
    YA = Float32.([1 0 1 0 1 0; 0 1 0 1 0 1])
    ZB = Float32.(
        [
            1 1 0 0 0 0
            0 0 1 1 0 0
            0 0 0 0 1 1
        ]
    )
    within = ot.optimize_within_precomputed(XA, XB, YA, ZB, D; alpha = 0.0, lambda = 0.0)
    @test size(within.probabilities_za) == (6, 3)
    @test size(within.probabilities_yb) == (6, 2)
    @test all(isfinite, within.probabilities_za)
    @test all(isfinite, within.probabilities_yb)
    @test all((within.prediction_za .>= 1) .& (within.prediction_za .<= 3))
    @test all((within.prediction_yb .>= 1) .& (within.prediction_yb .<= 2))
    @test_throws DimensionMismatch ot.optimize_within_precomputed(
        XA, XB, YA, ZB, zeros(6, 5)
    )

    XA_features = Float32.([0 1 2 3 4 5; 1 1 0 0 1 1])
    XB_features = Float32.([0.1 1.1 2.1 3.1 4.1 5.1; 1 1 0 0 1 1])
    C0 = D .^ 2 ./ maximum(abs2, D)
    Random.seed!(104)
    between = ot.optimize_between_precomputed(
        XA_features, XB_features, YA, ZB, C0;
        reg = 0.0, iterations = 1, epochs = 1, batchsize = 6,
    )
    yb, za = between
    @test length(yb) == 6
    @test length(za) == 6
    @test all((yb .>= 1) .& (yb .<= 2))
    @test all((za .>= 1) .& (za .<= 3))
    @test_throws ArgumentError ot.optimize_between_precomputed(
        XA_features, XB_features, YA, ZB, 2 .* C0
    )
end
