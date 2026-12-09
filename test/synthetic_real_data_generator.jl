using DataFrames
using Test
using XLSX

include(joinpath(@__DIR__, "..", "examples", "generate_synthetic_real_data.jl"))
include(joinpath(@__DIR__, "..", "examples", "read_real_data.jl"))

@testset "Synthetic real-data workbook generator" begin
    data = generate_synthetic_real_data(; nA = 48, nB = 52, seed = 41)
    @test data == generate_synthetic_real_data(; nA = 48, nB = 52, seed = 41)
    @test size(data) == (100, 8)
    @test names(data) == ["database", "X1", "X2", "X3", "X4", "X5", "Y", "Z"]
    @test all(isfinite, data.X1)
    @test all(isfinite, data.X4)
    @test all(in((0, 1)), data.X2)
    @test all(in((0, 1)), data.X3)
    @test all(in((1, 3, 4, 5, 6, 7, 8)), data.X5)
    @test all(in((1, 2)), data.database)
    @test all(in(1:4), data.Y[data.database .== 1])
    @test all(==(-1), data.Y[data.database .== 2])
    @test all(==(-1), data.Z[data.database .== 1])
    @test all(in(1:6), data.Z[data.database .== 2])
    @test count(==(1), data.database) == 48
    @test count(==(2), data.database) == 52
    @test_throws ArgumentError generate_synthetic_real_data(; nA = 0)

    mktempdir() do directory
        path = joinpath(directory, "synthetic.xlsx")
        written = write_synthetic_real_data(path; nA = 48, nB = 52, seed = 41)
        @test written == path
        cleaned = read_data(path)
        @test size(cleaned) == size(data)
        @test cleaned.database == data.database
        @test cleaned.X5 == Float64.(data.X5)
        @test cleaned.Y == data.Y
        @test cleaned.Z == data.Z
        @test_throws ArgumentError write_synthetic_real_data(path)
        @test read_data(path).database == cleaned.database

        cli_path = joinpath(directory, "from_cli.xlsx")
        @test main([
            "--n-a", "3",
            "--n-b", "4",
            "--seed", "9",
            "--output", cli_path,
        ]) == cli_path
        @test size(read_data(cli_path)) == (7, 8)
    end
end
