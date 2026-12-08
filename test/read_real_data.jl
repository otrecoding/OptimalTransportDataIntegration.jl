using Test
include(joinpath(@__DIR__, "..", "examples", "read_real_data.jl"))

@testset "Real-data X5 cleaning" begin
    mktempdir() do directory
        path = joinpath(directory, "synthetic.xlsx")
        input = DataFrame(
            database = [1, 2, 1, 2, 1, 2],
            X1 = [11, 12, 13, 14, 15, 16],
            X2 = [0, 1, 0, 1, 0, 1],
            X3 = [1, 0, 1, 0, 1, 0],
            X4 = [21, 22, 23, 24, 25, 26],
            X5 = ["9", "2", "1", "3", "2", "9"],
            Y = [1, 2, 3, 4, 1, 2],
            Z = [6, 5, 4, 3, 2, 1],
        )
        XLSX.writetable(path, input)
        cleaned = read_data(path)
        @test names(cleaned) == names(input)
        @test cleaned.X5 == [1, 1, 3, 1]
        @test cleaned.database == input.database[2:5]
        for column in setdiff(names(input), ["X5"])
            @test cleaned[!, column] == input[2:5, column]
        end
        @test input.X5 == ["9", "2", "1", "3", "2", "9"]
    end
end
