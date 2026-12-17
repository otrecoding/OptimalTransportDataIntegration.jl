using DataFrames
using Flux
using Statistics

"""
    prepare_real_data(raw; method)

Prepare the Timoun Cephalgy Dataset schema without changing `raw`. The common X5
mapping is applied for both methods. Observed outcomes use contiguous indices.
"""
function prepare_real_data(raw::AbstractDataFrame; method::Symbol)
    method in (:within, :between) ||
        throw(ArgumentError("method must be :within or :between"))
    required = [:database, :X1, :X2, :X3, :X4, :X5, :Y, :Z]
    all(in(propertynames(raw)), required) ||
        throw(ArgumentError("the revised workbook must contain database, X1-X5, Y, Z"))
    data = DataFrame(raw[:, required])
    for column in (:X2, :X3, :X5)
        data[!, column] = [x isa AbstractString ? parse(Int, x) : Int(x) for x in data[!, column]]
    end
    for column in (:X1, :X4)
        data[!, column] = Float64.(data[!, column])
        all(isfinite, data[!, column]) ||
            throw(ArgumentError("$column must contain finite values"))
    end
    data.database = Int.(data.database)
    all(in((1, 2)), data.database) ||
        throw(ArgumentError("database values must be 1 or 2"))
    y_codes = Dict("T12" => 1, "T3" => 2, "T4" => 3)
    z_codes = Dict("P12" => 1, "P3" => 2, "P4" => 3, "P5" => 4, "P6" => 5)
    data.Y = [ismissing(y) ? -1 : y_codes[y] for y in data.Y]
    data.Z = [ismissing(z) ? -1 : z_codes[z] for z in data.Z]
    x5_codes = Dict(3 => 1, 4 => 2, 5 => 3, 6 => 4, 12 => 5)
    data.X5 = [x5_codes[x] for x in data.X5]
    A = subset(data, :database => ByRow(==(1)))
    B = subset(data, :database => ByRow(==(2)))
    nrow(A) > 0 && nrow(B) > 0 ||
        throw(ArgumentError("both databases must be nonempty"))
    all(in(1:3), A.Y) && all(in(1:5), B.Z) ||
        throw(ArgumentError("base A must have observed Y and base B must have observed Z"))

    # The attachment defines pooled quartile bins and orders subjects A then B.
    columns = Vector{Int}[]
    for column in (:X1, :X4)
        bins = vcat(-Inf, quantile(data[!, column], [0.25, 0.5, 0.75]), Inf)
        push!(columns, searchsortedlast.(Ref(bins), vcat(A[!, column], B[!, column])))
    end
    for column in (:X2, :X3, :X5)
        push!(columns, vcat(A[!, column], B[!, column]))
    end
    X = stack(columns)
    return (
        A = A,
        B = B,
        X = X,
        YA = Flux.onehotbatch(A.Y, 1:3),
        ZB = Flux.onehotbatch(B.Z, 1:5),
    )
end

"""
    real_data_result_table(observed, predicted, n_observed, n_predicted; scores=nothing)

Produce all outcome-category cells with counts and overall percentages. If
provided, `scores` is subjects × predicted classes and cell summaries use the
score assigned to the modal prediction. Singleton standard deviations are missing.
"""
function real_data_result_table(observed, predicted, n_observed, n_predicted; scores = nothing)
    n = length(observed)
    n > 0 && length(predicted) == n ||
        throw(ArgumentError("observed and predicted must have the same nonzero length"))
    all(in(1:n_observed), observed) && all(in(1:n_predicted), predicted) ||
        throw(ArgumentError("outcomes must lie in their stated supports"))
    if scores !== nothing
        size(scores) == (n, n_predicted) ||
            throw(DimensionMismatch("scores must have one row per subject and one column per predicted class"))
        all(isfinite, scores) || throw(ArgumentError("scores must be finite"))
    end
    rows = NamedTuple[]
    for a in 1:n_observed, b in 1:n_predicted
        idx = findall((observed .== a) .& (predicted .== b))
        values = scores === nothing ? Float64[] : scores[idx, b]
        push!(
            rows, (
                observed = a,
                predicted = b,
                count = length(idx),
                percentage = 100 * length(idx) / n,
                mean_score = isempty(values) ? missing : mean(values),
                std_score = length(values) < 2 ? missing : std(values),
            )
        )
    end
    return DataFrame(rows)
end
