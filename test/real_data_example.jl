using DataFrames
using Test
using XLSX

include(joinpath(@__DIR__, "..", "examples", "real_data.jl"))

@testset "Revised executable real-data example" begin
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
    mktempdir() do directory
        path = joinpath(directory, "fixture.xlsx")
        XLSX.writetable(path, raw)
        for method in (:within, :between)
            result = main_real_data(path; method, reg = 0.0, iterations = 2, epochs = 1)
            @test size(result.za_pred) == (5, 5)
            @test size(result.yb_pred) == (5, 3)
            @test vec(sum(result.za_pred; dims = 2)) ≈ ones(5)
            @test vec(sum(result.yb_pred; dims = 2)) ≈ ones(5)
            @test length(result.za_summary.variance) == 5
            @test length(result.yb_summary.variance) == 3
        end
        labels = main_real_data(path; hard_labels = true)
        @test length(labels.za_pred) == length(labels.yb_pred) == 5
        @test all(in(1:5), labels.za_pred) && all(in(1:3), labels.yb_pred)
        script = joinpath(@__DIR__, "..", "examples", "real_data.jl")
        project = dirname(Base.active_project())
        output = Base.read(`$(Base.julia_cmd()) --startup-file=no --project=$project $script within $path`, String)
        @test occursin("Z in A by observed Y and predicted Z", output)
    end
end
