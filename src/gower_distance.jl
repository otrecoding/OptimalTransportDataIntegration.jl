import Distances: PreMetric

export Gower

"""
    Gower(continuous, categorical, df::DataFrame)

Fit continuous ranges from `df`, ignoring missing values. Distances average over
features present in both rows, excluding continuous features with zero or
unavailable range; if none are comparable, the distance is `0.0`.
"""
struct Gower <: PreMetric
    continuous::Vector{Symbol}
    categorical::Vector{Symbol}
    ranges::Dict{Symbol, Float64}   # range par variable continue
end

function Gower(continuous, categorical, df::DataFrame)
    ranges = Dict{Symbol, Float64}()
    for col in continuous
        coldata = skipmissing(df[!, col])
        ranges[col] = isempty(coldata) ? 0.0 : maximum(coldata) - minimum(coldata)
    end
    return Gower(continuous, categorical, ranges)
end

function Distances.evaluate(d::Gower, a::DataFrameRow, b::DataFrameRow)
    s = 0.0
    p = 0

    # continues
    for col in d.continuous
        range = d.ranges[col]

        if range != 0 && !ismissing(a[col]) && !ismissing(b[col])
            s += abs(a[col] - b[col]) / range
            p += 1
        end
    end

    # catégories
    for col in d.categorical
        if !ismissing(a[col]) && !ismissing(b[col])
            s += (a[col] == b[col] ? 0.0 : 1.0)
            p += 1
        end
    end

    return iszero(p) ? 0.0 : s / p
end

export pairwise_gower

function pairwise_gower(d::Gower, A::DataFrame, B::DataFrame)

    nA = nrow(A)
    nB = nrow(B)
    D = Matrix{Float64}(undef, nA, nB)

    for i in 1:nA
        row_i = A[i, :]
        for j in 1:nB
            row_j = B[j, :]
            D[i, j] = Distances.evaluate(d, row_i, row_j)
        end
    end

    return D
end

export digitize_int

function digitize_int(XA, XB, column::Symbol)
    b = quantile(data[!, col], collect(0.25:0.25:0.75))
    bins = vcat(-Inf, b, +Inf)
    X1 = digitize(XA[!, col], bins)
    X2 = digitize(XB[!, col], bins)
    return vact(X1, X2)
end

export digitize_median

function digitize_median(XA, XB, column::Symbol)

    b = quantile(data[!, col], collect(0.25:0.25:0.75))
    bins = vcat(-Inf, b, +Inf)
    X1 = digitize(XA[!, col], bins)
    X2 = digitize(XB[!, col], bins)

    X1mdn = zeros(Float32, size(X1, 1))
    for i in unique(X1)
        mdn = median(XA[X1 .== i, col])
        X1mdn[X1 .== i] .= mdn
    end

    X2mdn = zeros(Float32, size(X2, 1))
    for i in unique(X2)
        mdn = median(XB[X2 .== i, col])
        X2mdn[X2 .== i] .= mdn
    end

    return vcat(X1mdn, X2mdn)

end
