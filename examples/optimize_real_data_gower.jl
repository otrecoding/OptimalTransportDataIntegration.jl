using DataFrames
using Distances
using Flux
using OptimalTransportDataIntegration
using Printf
using PythonOT
using XLSX

include(joinpath(@__DIR__, "prepare_real_data.jl"))

const GOWER_CONTINUOUS_COLUMNS = [:X1, :X4]
const GOWER_CATEGORICAL_COLUMNS = [:X2, :X3, :X5]

function evaluate_gower_reconstruction(data, coupling)
    base_a = subset(data, :database => ByRow(==(1)))
    base_b = subset(data, :database => ByRow(==(2)))
    n_a = nrow(base_a)
    n_b = nrow(base_b)
    n_a > 0 && n_b > 0 || throw(ArgumentError("both databases must be nonempty"))
    size(coupling) == (n_a, n_b) ||
        throw(DimensionMismatch("coupling must have size (nA, nB)"))

    columns = vcat(GOWER_CONTINUOUS_COLUMNS, GOWER_CATEGORICAL_COLUMNS)
    all(column -> column in propertynames(data), columns) ||
        throw(ArgumentError("data must contain X1 through X5"))
    any(ismissing, Matrix(data[:, columns])) &&
        throw(ArgumentError("Gower reconstruction requires non-missing covariates"))

    plan = Float64.(coupling)
    all(isfinite, plan) ||
        return (cost = Inf, status = :nonfinite_transport, reason = "coupling contains nonfinite values", prediction = nothing)
    any(plan .< 0) &&
        return (cost = Inf, status = :negative_transport, reason = "coupling contains negative mass", prediction = nothing)

    column_mass = vec(sum(plan; dims = 1))
    mass_tolerance = eps(Float64) * max(sum(column_mass), 1.0)
    any(column_mass .<= mass_tolerance) &&
        return (
        cost = Inf,
        status = :zero_transport_mass,
        reason = "at least one base-B subject has zero transported mass",
        prediction = nothing,
    )

    prediction = DataFrame()
    for column in GOWER_CONTINUOUS_COLUMNS
        values_a = Float64.(base_a[!, column])
        prediction[!, column] = vec(transpose(values_a) * plan) ./ column_mass
    end
    for column in GOWER_CATEGORICAL_COLUMNS
        values_a = base_a[!, column]
        levels = sort!(unique(vcat(values_a, base_b[!, column])))
        encoded_a = Float64.(Flux.onehotbatch(values_a, levels))
        transported_categories = encoded_a * plan
        prediction[!, column] = [
            levels[argmax(view(transported_categories, :, j))] for j in 1:n_b
        ]
    end

    pooled = vcat(
        base_a[:, vcat(GOWER_CONTINUOUS_COLUMNS, GOWER_CATEGORICAL_COLUMNS)],
        base_b[:, vcat(GOWER_CONTINUOUS_COLUMNS, GOWER_CATEGORICAL_COLUMNS)],
    )
    metric = Gower(GOWER_CONTINUOUS_COLUMNS, GOWER_CATEGORICAL_COLUMNS, pooled)
    cost = sum(
        Distances.evaluate(metric, base_b[i, :], prediction[i, :]) for i in 1:n_b
    )
    return (cost = cost, status = :ok, reason = nothing, prediction = prediction)
end

function optimize_real_data_gower(
        data;
        reg_m1_list = [0.01, 0.1, 0.5, 1.0],
        reg_m2_list = [0.01, 0.1, 0.5, 1.0],
        reg = 0.001,
    )
    isempty(reg_m1_list) && throw(ArgumentError("reg_m1_list must not be empty"))
    isempty(reg_m2_list) && throw(ArgumentError("reg_m2_list must not be empty"))
    isfinite(reg) && reg > 0 || throw(ArgumentError("reg must be finite and positive"))
    for value in (reg_m1_list..., reg_m2_list...)
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("marginal relaxation candidates must be finite and nonnegative"))
    end

    base_a = subset(data, :database => ByRow(==(1)))
    base_b = subset(data, :database => ByRow(==(2)))
    n_a = nrow(base_a)
    n_b = nrow(base_b)
    n_a > 0 && n_b > 0 || throw(ArgumentError("both databases must be nonempty"))
    columns = vcat(GOWER_CONTINUOUS_COLUMNS, GOWER_CATEGORICAL_COLUMNS)
    raw_cost = prepare_gower_distance(
        base_a[:, columns],
        base_b[:, columns];
        continuous = GOWER_CONTINUOUS_COLUMNS,
        categorical = GOWER_CATEGORICAL_COLUMNS,
    )
    scale = maximum(abs2, raw_cost)
    cost = iszero(scale) ? zeros(Float64, n_a, n_b) : raw_cost .^ 2 ./ scale
    weights_a = ones(Float64, n_a) ./ n_a
    weights_b = ones(Float64, n_b) ./ n_b

    candidates = NamedTuple[]
    for reg_m1 in reg_m1_list, reg_m2 in reg_m2_list
        coupling = PythonOT.mm_unbalanced(
            weights_a, weights_b, cost, (reg_m1, reg_m2); reg, div = "kl"
        )
        evaluation = evaluate_gower_reconstruction(data, coupling)
        candidate = (
            reg_m1 = Float64(reg_m1),
            reg_m2 = Float64(reg_m2),
            cost = evaluation.cost,
            status = evaluation.status,
            reason = evaluation.reason,
        )
        push!(candidates, candidate)
        if candidate.status == :ok
            @printf(
                "reg_m1=%.4g reg_m2=%.4g cost=%.8g\n",
                candidate.reg_m1, candidate.reg_m2, candidate.cost
            )
        else
            @printf(
                "reg_m1=%.4g reg_m2=%.4g status=%s (%s)\n",
                candidate.reg_m1, candidate.reg_m2, string(candidate.status),
                candidate.reason
            )
        end
    end

    valid_indices = findall(candidate -> candidate.status == :ok, candidates)
    isempty(valid_indices) && error("no candidate produced valid positive mass for every base-B subject")
    best_index = valid_indices[argmin([candidates[i].cost for i in valid_indices])]
    best = candidates[best_index]
    @printf(
        "Best pair: reg_m1=%.4g reg_m2=%.4g cost=%.8g\n",
        best.reg_m1, best.reg_m2, best.cost
    )
    return (candidates = candidates, best = best)
end

"""
Run the real-data Gower marginal-regularization search.

Run `julia --project=examples examples/optimize_real_data_gower.jl /path/to/workbook.xlsx`
to evaluate the default 4×4 grid against the current workbook schema. Call
`optimize_real_data_gower(data; reg_m1_list, reg_m2_list, reg)` to customize it.
Each candidate's reconstruction cost or invalid-mass status is printed; the
lowest-cost valid candidate is reported as the best pair.
"""
function main_gower_search(args = ARGS)
    length(args) == 1 ||
        throw(ArgumentError("usage: julia --project=examples examples/optimize_real_data_gower.jl /path/to/workbook.xlsx"))
    raw = DataFrame(XLSX.readtable(args[1], 1))
    prepared = prepare_real_data(raw; method = :between)
    return optimize_real_data_gower(vcat(prepared.A, prepared.B))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_gower_search()
end
