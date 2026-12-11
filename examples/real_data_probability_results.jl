using DataFrames
using Statistics: mean, std, var

"""
    normalize_real_data_scores(scores, fallback)

Normalize each subject's nonnegative scores. For zero-mass rows, warn and use
the supplied observed marginal distribution instead.
"""
function normalize_real_data_scores(scores::AbstractMatrix, fallback::AbstractVector)
    size(scores, 2) == length(fallback) ||
        throw(DimensionMismatch("fallback must have one value per category"))
    all(isfinite, scores) && all(x -> x >= -1.0e-8, scores) ||
        throw(ArgumentError("scores must be finite and nonnegative"))
    all(isfinite, fallback) && all(x -> x >= 0, fallback) && sum(fallback) > 0 ||
        throw(ArgumentError("fallback must have finite nonnegative mass"))
    probabilities = float.(max.(scores, 0))
    zero_rows = 0
    for row in eachrow(probabilities)
        mass = sum(row)
        if iszero(mass)
            row .= fallback ./ sum(fallback)
            zero_rows += 1
        else
            row ./= mass
        end
    end
    zero_rows > 0 && @warn "Using observed marginal for zero-mass prediction rows" count = zero_rows
    return probabilities
end

"""
    real_data_probability_results(za, yb, ya, zb; hard_labels=false)

Summarize Z-in-A and Y-in-B probability matrices, with subjects in rows and
categories 1:n in columns. `ya` and `zb` are the observed outcomes in A and B.
Variance and standard deviation use the sample convention across subjects.
Set `hard_labels=true` to return the most probable category for each subject.
"""
function real_data_probability_results(za::AbstractMatrix, yb::AbstractMatrix, ya, zb; hard_labels = false)
    all(size(p, 1) > 0 && size(p, 2) > 0 for p in (za, yb)) ||
        throw(ArgumentError("probability matrices must have subjects and categories"))
    length(ya) == size(za, 1) && length(zb) == size(yb, 1) ||
        throw(DimensionMismatch("observed outcomes must match probability rows"))

    za_summary = (
        category = collect(axes(za, 2)), mean = vec(mean(za; dims = 1)),
        variance = vec(var(za; dims = 1)), std = vec(std(za; dims = 1)),
    )
    yb_summary = (
        category = collect(axes(yb, 2)), mean = vec(mean(yb; dims = 1)),
        variance = vec(var(yb; dims = 1)), std = vec(std(yb; dims = 1)),
    )
    za_labels = [argmax(row) for row in eachrow(za)]
    yb_labels = [argmax(row) for row in eachrow(yb)]
    function grouped_summary(observed, labels, probabilities)
        df = DataFrame(Y = observed, pred = labels, prob = [maximum(row) for row in eachrow(probabilities)])
        return combine(
            groupby(df, [:Y, :pred]),
            :prob => (x -> round(mean(x), digits = 2)) => :mean_prob,
            :prob => (x -> round(std(x), digits = 2)) => :std_prob
        )
    end
    za_grouped_summary = grouped_summary(ya, za_labels, za)
    yb_grouped_summary = grouped_summary(zb, yb_labels, yb)
    za_pred = hard_labels ? za_labels : za
    yb_pred = hard_labels ? yb_labels : yb
    return (; za_pred, yb_pred, za_summary, yb_summary, za_grouped_summary, yb_grouped_summary)
end
