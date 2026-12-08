using DataFrames
using XLSX

"""
Read the real-data workbook, exclude X5 category 9, and merge category 2 into 1.
These categories are removed or pooled because they have few observations.
"""
function read_data(path = joinpath(@__DIR__, "data.xlsx"))
    tbl = XLSX.readtable(path, 1)   # 1 selects the first sheet; a sheet name also works
    data = DataFrame(tbl)
    eltype.(eachcol(data))
    for c in names(data)
        data[!, c] = [
            x isa Number ? float(x) :                 # Convert numeric values to floating point
                x isa Missing ? missing :                 # Preserve missing values
                tryparse(Float64, String(x))              # Try parsing strings
                for x in data[!, c]
        ]
    end
    for c in [:Y, :Z]
        data[!, c] = coalesce.(data[!, c], -1)
    end

    for c in [:Y, :Z, :database]
        data[!, c] = convert.(Union{Int64}, data[!, c])
    end
    filter!(row -> !isequal(row.X5, 9.0), data)
    replace!(data.X5, 2.0 => 1.0)
    return data
end
