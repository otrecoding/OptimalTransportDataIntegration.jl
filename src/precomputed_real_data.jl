using DataFrames
using Flux

"""
    prepare_gower_distance(A, B; continuous, categorical)

Return the Gower distance matrix between rows of `A` and `B`, using the package
`Gower` metric and ranges computed on their pooled rows. The result has size
`(nrow(A), nrow(B))` and lies in `[0, 1]`. Each pair is averaged over features
present in both rows, excluding continuous features with zero or unavailable
range. Pairs with no comparable features have distance `0.0`.
"""
function prepare_gower_distance(
        A::DataFrame,
        B::DataFrame;
        continuous::AbstractVector{Symbol},
        categorical::AbstractVector{Symbol},
    )
    columns = vcat(continuous, categorical)
    all(column -> column in propertynames(A) && column in propertynames(B), columns) ||
        throw(ArgumentError("all requested Gower columns must exist in A and B"))
    nrow(A) > 0 && nrow(B) > 0 ||
        throw(ArgumentError("both Gower data frames must be nonempty"))
    pooled = vcat(A[:, columns], B[:, columns])
    metric = Gower(collect(continuous), collect(categorical), pooled)
    D = pairwise_gower(metric, A[:, columns], B[:, columns])
    all(isfinite, D) && all((0 .<= D) .& (D .<= 1)) ||
        throw(ArgumentError("Gower distance values must be finite and in [0, 1]"))
    return D
end

function _validate_precomputed_inputs(XA, XB, YA, ZB, matrix, matrix_name)
    nA = size(XA, 2)
    nB = size(XB, 2)
    nA > 0 && nB > 0 || throw(ArgumentError("both bases must be nonempty"))
    size(XB, 1) == size(XA, 1) ||
        throw(DimensionMismatch("XA and XB must have the same number of features"))
    size(YA, 2) == nA ||
        throw(DimensionMismatch("YA must have one column per subject in base A"))
    size(ZB, 2) == nB ||
        throw(DimensionMismatch("ZB must have one column per subject in base B"))
    size(YA, 1) > 0 && size(ZB, 1) > 0 ||
        throw(ArgumentError("YA and ZB must each contain at least one class"))
    size(matrix) == (nA, nB) ||
        throw(DimensionMismatch("$matrix_name must have size (nA, nB)"))
    all(isfinite, XA) && all(isfinite, XB) ||
        throw(ArgumentError("covariate arrays must contain finite values"))
    all(isfinite, YA) && all(isfinite, ZB) ||
        throw(ArgumentError("outcome arrays must contain finite values"))
    all(isfinite, matrix) ||
        throw(ArgumentError("$matrix_name must contain finite values"))
    all((YA .>= 0) .& (YA .<= 1)) && all((ZB .>= 0) .& (ZB .<= 1)) ||
        throw(ArgumentError("YA and ZB must contain probabilities in [0, 1]"))
    all(isapprox.(vec(sum(YA; dims = 1)), 1; atol = 1.0e-5)) ||
        throw(ArgumentError("each column of YA must sum to one"))
    all(isapprox.(vec(sum(ZB; dims = 1)), 1; atol = 1.0e-5)) ||
        throw(ArgumentError("each column of ZB must sum to one"))
    return nA, nB
end

"""
    optimize_within_precomputed(XA, XB, YA, ZB, D; ...)

Fit the package's discrete within-base LP using prepared data. `XA` and `XB`
are integer-valued covariate support matrices (features × subjects), `YA` and
`ZB` are one-hot/probability matrices (classes × subjects), and `D` is the
precomputed A-by-B cross-base distance matrix. The return value contains
probabilities and modal predictions for `Z` in A and `Y` in B.
"""
function optimize_within_precomputed(
        XA::AbstractMatrix,
        XB::AbstractMatrix,
        YA::AbstractMatrix,
        ZB::AbstractMatrix,
        D::AbstractMatrix;
        alpha::Real = 0.4,
        lambda::Real = 0.1,
        percent_closest::Real = 1.0,
        distance::Distances.Metric = Euclidean(),
    )
    nA, nB = _validate_precomputed_inputs(XA, XB, YA, ZB, D, "D")
    all(isinteger, XA) && all(isinteger, XB) ||
        throw(ArgumentError("within covariates XA and XB must be integer supports"))
    all(D .>= 0) || throw(ArgumentError("D must contain nonnegative distances"))
    isfinite(alpha) && alpha >= 0 || throw(ArgumentError("alpha must be finite and nonnegative"))
    isfinite(lambda) && lambda >= 0 || throw(ArgumentError("lambda must be finite and nonnegative"))
    0 < percent_closest <= 1 ||
        throw(ArgumentError("percent_closest must be in (0, 1]"))

    nY = size(YA, 1)
    nZ = size(ZB, 1)
    base = vcat(fill(1, nA), fill(2, nB))
    X = Matrix{Int}(permutedims(hcat(XA, XB)))
    ylabels = Flux.onecold(YA, 1:nY)
    zlabels = Flux.onecold(ZB, 1:nZ)
    Y = Vector{Union{Int, Missing}}(undef, nA + nB)
    Z = Vector{Union{Int, Missing}}(undef, nA + nB)
    fill!(Y, missing)
    fill!(Z, missing)
    Y[1:nA] .= ylabels
    Z[(nA + 1):end] .= zlabels
    inst = Instance(base, X, Y, collect(1:nY), Z, collect(1:nZ), distance; D)
    estimatorZA, estimatorYB = ot_joint(inst, Float64(alpha), Float64(lambda), Float64(percent_closest))

    probabilitiesZA = zeros(Float64, nA, nZ)
    probabilitiesYB = zeros(Float64, nB, nY)
    for (x, indices) in enumerate(inst.indXA), i in indices
        probabilitiesZA[i, :] .= estimatorZA[x, ylabels[i], :]
    end
    for (x, indices) in enumerate(inst.indXB), j in indices
        probabilitiesYB[j, :] .= estimatorYB[x, :, zlabels[j]]
    end
    return (
        probabilities_za = probabilitiesZA,
        probabilities_yb = probabilitiesYB,
        prediction_za = Flux.onecold(permutedims(probabilitiesZA), 1:nZ),
        prediction_yb = Flux.onecold(permutedims(probabilitiesYB), 1:nY),
        instance = inst,
    )
end

"""
    optimize_between_precomputed(XA, XB, YA, ZB, C0; ...)

Run the existing predictor-based between-base algorithm from prepared arrays.
Feature arrays have shape features × subjects; outcome arrays have shape
classes × subjects; `C0` is an already squared and max-normalized base cost
matrix of size `(nA, nB)` with entries in `[0, 1]`.
By default returns `(prediction_yb, prediction_za)`. With
`return_probabilities=true`, returns a named tuple including those predictions
and `probabilities_yb` and `probabilities_za` (subjects × classes).
"""
function optimize_between_precomputed(
        XA::AbstractMatrix,
        XB::AbstractMatrix,
        YA::AbstractMatrix,
        ZB::AbstractMatrix,
        C0::AbstractMatrix;
        reg::Real = 0.001,
        reg_m1::Real = 0.01,
        reg_m2::Real = 0.01,
        iterations::Integer = 10,
        learning_rate::Real = 0.01,
        batchsize::Integer = 512,
        epochs::Integer = 500,
        hidden_layer_size::Integer = 10,
        alpha1::Union{Nothing, Real} = nothing,
        alpha2::Union{Nothing, Real} = nothing,
        return_probabilities::Bool = false,
    )
    nA, nB = _validate_precomputed_inputs(XA, XB, YA, ZB, C0, "C0")
    all(C0 .>= 0) && all(C0 .<= 1) ||
        throw(ArgumentError("C0 must be squared, max-normalized, and in [0, 1]"))
    featuresA = Matrix{Float32}(XA)
    featuresB = Matrix{Float32}(XB)
    ylabels = Flux.onecold(YA, 1:size(YA, 1))
    zlabels = Flux.onecold(ZB, 1:size(ZB, 1))
    Y = vcat(ylabels, fill(missing, nB))
    Z = vcat(fill(missing, nA), zlabels)
    data = DataFrame(
        database = vcat(fill(1, nA), fill(2, nB)),
        Y = Y,
        Z = Z,
    )
    for feature in axes(featuresA, 1)
        data[!, Symbol("X", feature)] = vcat(featuresA[feature, :], featuresB[feature, :])
    end
    return joint_ot_between_bases_with_predictors(
        data;
        reg,
        reg_m1,
        reg_m2,
        iterations,
        learning_rate,
        batchsize,
        epochs,
        hidden_layer_size,
        Ylevels = 1:size(YA, 1),
        Zlevels = 1:size(ZB, 1),
        alpha1,
        alpha2,
        C0,
        return_probabilities,
    )
end

export prepare_gower_distance, optimize_within_precomputed, optimize_between_precomputed
