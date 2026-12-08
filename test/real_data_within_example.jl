# Requires the example dependencies FreqTables, MultivariateStats, and XLSX.
using Test
include(joinpath(@__DIR__, "..", "examples", "real_data_with_within_method.jl"))

@testset "Real-data within marginals" begin
    data = DataFrame(
        database = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        Y = [1, 1, 2, 2, 1, 1, -1, -1, -1, -1, -1, -1],
        Z = [-1, -1, -1, -1, -1, -1, 1, 1, 1, 2, 6, 6],
        X1 = Float64.(1:12), X2 = repeat([0, 1], 6),
        X3 = repeat([0, 0, 1, 1], 3), X4 = Float64.((1:12) .^ 2),
        X5 = repeat([1, 2, 3, 4], 3),
    )
    X = hcat([1, 1, 2, 2, 3, 3, 1, 1, 1, 2, 4, 4], zeros(Int, 12, 4))
    za, yb = ot_within(data, X; alpha = 0.0, lambda = 0.0)
    @test za[1, :] ≈ [1, 0, 0, 0, 0, 0]
    @test za[3, :] ≈ [0, 1, 0, 0, 0, 0]
    @test za[5, :] ≈ [0.5, 1 / 6, 0, 0, 0, 1 / 3]
    @test yb[1, :] ≈ [1, 0, 0, 0]
    @test yb[4, :] ≈ [0, 1, 0, 0]
    @test yb[5, :] ≈ [2 / 3, 1 / 3, 0, 0]
    @test all(isfinite, za) && all(isfinite, yb)

    perm = [7, 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6]
    za_interleaved, yb_interleaved = ot_within(
        data[perm, :], X[perm, :]; alpha = 0.0, lambda = 0.0
    )
    @test za_interleaved ≈ za
    @test yb_interleaved ≈ yb

    za_relaxed, yb_relaxed = ot_within(data, X)
    @test all(isfinite, za_relaxed) && all(isfinite, yb_relaxed)

    za_gower, yb_gower, gower_distances = ot_within(
        data, X; distance_method = :gower, alpha = 0.0, lambda = 0.0,
        percent_closest = 0.5, return_distance_matrix = true,
    )
    za_famd, yb_famd, famd_distances = ot_within(
        data, X; distance_method = :famd, alpha = 0.0, lambda = 0.0,
        percent_closest = 0.5, return_distance_matrix = true,
    )
    _, _, default_distances = ot_within(
        data, X; alpha = 0.0, lambda = 0.0, percent_closest = 0.5,
        return_distance_matrix = true,
    )
    @test all(isfinite, za_gower) && all(isfinite, yb_gower)
    @test all(isfinite, za_famd) && all(isfinite, yb_famd)
    @test default_distances == famd_distances
    @test gower_distances != famd_distances
    @test any(
        sortperm(gower_distances[i, :]) != sortperm(famd_distances[i, :])
        for i in axes(gower_distances, 1)
    )
    nearest_gower = partialsortperm(gower_distances[2, [5, 6]], 1:1)
    nearest_famd = partialsortperm(famd_distances[2, [5, 6]], 1:1)
    @test nearest_gower != nearest_famd
    @test_throws ArgumentError ot_within(data, X; distance_method = :invalid)

    bad = copy(data)
    bad.Z[7] = -1
    @test_throws ArgumentError ot_within(bad, X)
end

