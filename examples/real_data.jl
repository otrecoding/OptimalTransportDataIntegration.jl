using DataFrames
using OptimalTransportDataIntegration
using XLSX

include(joinpath(@__DIR__, "prepare_real_data.jl"))
include(joinpath(@__DIR__, "real_data_probability_results.jl"))

"""
    main_real_data(path; method=:within, hard_labels=false, iterations=10, epochs=1000, reg=0.001)

Run the Timoun Cephalgy Dataset workbook workflow. Returns subjects-by-classes probabilities
and category and grouped summaries; `hard_labels=true` returns modal labels.
"""
function main_real_data(
        path;
        method = :within,
        hard_labels = false,
        iterations = 10,
        epochs = 1000,
        reg = 0.001,
    )
    raw = DataFrame(XLSX.readtable(path, 1))
    prepared = prepare_real_data(raw; method)
    A, B = prepared.A, prepared.B
    YA, ZB = prepared.YA, prepared.ZB
    nA = nrow(A)
    columns = [:X1, :X2, :X3, :X4, :X5]
    D = prepare_gower_distance(
        A[:, columns], B[:, columns];
        continuous = [:X1, :X4], categorical = [:X2, :X3, :X5],
    )
    if method == :within
        X = prepared.X
        fit = optimize_within_precomputed(
            permutedims(X[1:nA, :]), permutedims(X[(nA + 1):end, :]), YA, ZB, D;
            alpha = 0.1, lambda = 0.1,
        )
        za = normalize_real_data_scores(fit.probabilities_za, vec(sum(ZB; dims = 2)))
        yb = normalize_real_data_scores(fit.probabilities_yb, vec(sum(YA; dims = 2)))
    else
        scale = maximum(abs2, D)
        C0 = iszero(scale) ? zeros(Float32, size(D)) : Float32.(D .^ 2 ./ scale)
        XA = Float32.(permutedims(Matrix(A[:, columns])))
        XB = Float32.(permutedims(Matrix(B[:, columns])))
        fit = optimize_between_precomputed(
            XA, XB, YA, ZB, C0;
            reg, reg_m1 = 0.01, reg_m2 = 0.01, iterations, epochs,
            learning_rate = 0.01, batchsize = 444, hidden_layer_size = 10,
            alpha1 = 1.0e-7, alpha2 = 2.0, return_probabilities = true,
        )
        za, yb = fit.probabilities_za, fit.probabilities_yb
    end
    result = real_data_probability_results(za, yb, A.Y, B.Z; hard_labels)
    println("Z in A: ", DataFrame(result.za_summary))
    println("Y in B: ", DataFrame(result.yb_summary))
    println("Z in A by observed Y and predicted Z: ", result.za_grouped_summary)
    println("Y in B by observed Z and predicted Y: ", result.yb_grouped_summary)
    return result
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        throw(ArgumentError("usage: julia --project=examples examples/real_data.jl within|between /path/to/workbook.xlsx"))
    main_real_data(ARGS[2]; method = Symbol(ARGS[1]))
end
