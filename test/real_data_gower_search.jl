# Run with the example dependencies available in the active Julia environment.
using DataFrames
using LinearAlgebra
using Test
using XLSX
include(joinpath(@__DIR__, "..", "examples", "optimize_real_data_gower.jl"))

@testset "Real-data Gower reconstruction search" begin
    data = DataFrame(
        database = [1, 1, 2, 2],
        X1 = [1.0, 2.0, 1.0, 2.0],
        X2 = [10.0, 20.0, 10.0, 20.0],
        X3 = [100.0, 200.0, 100.0, 200.0],
        X4 = [3.0, 4.0, 3.0, 4.0],
        X5 = [5.0, 9.0, 5.0, 9.0],
    )
    identity_plan = Matrix{Float64}(I, 2, 2)
    exact = evaluate_gower_reconstruction(data, identity_plan)
    @test exact.status == :ok
    @test exact.cost ≈ 0.0
    @test exact.prediction.X2 == data.X2[3:4]
    @test exact.prediction.X3 == data.X3[3:4]
    @test exact.prediction.X5 == data.X5[3:4]

    zero_target_mass = evaluate_gower_reconstruction(data, [1.0 0.0; 0.0 0.0])
    @test zero_target_mass.status == :zero_transport_mass
    @test isinf(zero_target_mass.cost)
    @test_throws DimensionMismatch evaluate_gower_reconstruction(data, zeros(3, 2))
    @test evaluate_gower_reconstruction(data, [1.0 -0.1; 0.0 1.0]).status ==
        :negative_transport

    search = optimize_real_data_gower(
        data; reg_m1_list = [0.01], reg_m2_list = [0.01], reg = 0.001
    )
    @test length(search.candidates) == 1
    @test search.candidates[1].status == :ok
    @test search.best == search.candidates[1]

    @test_throws ArgumentError main_gower_search(String[])
    mktempdir() do directory
        path = joinpath(directory, "fixture.xlsx")
        raw = DataFrame(
            database = [1, 1, 2, 2],
            X1 = [1.0, 2.0, 1.0, 2.0], X2 = [0, 1, 0, 1],
            X3 = [1, 0, 1, 0], X4 = [3.0, 4.0, 3.0, 4.0],
            X5 = [3, 4, 3, 4],
            Y = ["T12", "T3", missing, missing],
            Z = [missing, missing, "P12", "P3"],
        )
        XLSX.writetable(path, raw)
        workbook_search = main_gower_search([path])
        @test length(workbook_search.candidates) == 16
        @test workbook_search.best.status == :ok
    end
end
