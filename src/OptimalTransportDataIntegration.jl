module OptimalTransportDataIntegration

using CategoricalArrays
using DataFrames: DataFrame, combine, groupby
using Distances
using Distributions
using DocStringExtensions
using Parameters
using Printf
using Statistics: mean, std

include("data_parameters.jl")
include("generate_discrete_data.jl")
include("generate_continuous_data.jl")
include("generate_mixed_data.jl")
include("one_hot_encoder.jl")
include("gower_distance.jl")
include("instance.jl")
include("average_distance_closest.jl")
include("pred_error.jl")
include("joint_ot_within_base_discrete.jl")
include("joint_ot_within_base_continuous.jl")

#include("entropic_partial_wasserstein.jl")
include("simple_learning.jl")
include("simple_learning_with_continuous_data.jl")

include("joint_ot_between_bases_discrete.jl")
include("joint_ot_between_bases_discrete_ordered.jl")
include("joint_ot_between_bases_with_predictors.jl")
include("joint_ot_between_bases_without_outcomes.jl")
include("joint_ot_between_bases_jdot.jl")
include("joint_ot_between_bases_da_covariables.jl")
include("joint_ot_between_bases_da_outcomes.jl")
include("joint_ot_between_bases_da_outcomes_with_predictors.jl")
include("precomputed_real_data.jl")

struct JointOTResult

    yb_true::Vector{Int}
    za_true::Vector{Int}
    yb_pred::Vector{Int}
    za_pred::Vector{Int}

end

include("otrecod.jl")

export prediction_stats

"""
    prediction_stats(y, pred, prob)

Group subjects by observed label `y` and predicted label `pred`, returning a
DataFrame with columns `Y`, `pred`, `mean_prob`, and `std_prob`. `prob` contains
one predicted probability per subject, typically for the predicted class.
Means and sample standard deviations are rounded to two decimal places;
the standard deviation of a singleton group is `NaN`. Empty inputs return an
empty table, and all three vectors must have equal lengths.
"""
function prediction_stats(y::AbstractVector, pred::AbstractVector, prob::AbstractVector)
    length(y) == length(pred) == length(prob) ||
        throw(DimensionMismatch("y, pred, and prob must have equal lengths"))
    df = DataFrame(Y = y, pred = pred, prob = prob)
    return combine(
        groupby(df, [:Y, :pred]),
        :prob => (x -> round(mean(x), digits = 2)) => :mean_prob,
        :prob => (x -> round(std(x), digits = 2)) => :std_prob,
    )
end

export accuracy

"""
$(SIGNATURES)
"""
accuracy(ypred::AbstractVector, ytrue::AbstractVector) = mean(ypred .== ytrue)

"""
$(SIGNATURES)
"""
function accuracy(data::DataFrame, yb_pred::AbstractVector, za_pred::AbstractVector)

    base = data.database

    indA = findall(base .== 1)
    indB = findall(base .== 2)

    Y = vec(data.Y)
    Z = vec(data.Z)

    yb_true = view(Y, indB)
    za_true = view(Z, indA)

    return accuracy(yb_true, yb_pred),
        accuracy(za_true, za_pred),
        accuracy(vcat(yb_pred, za_pred), vcat(yb_true, za_true))

end


"""
$(SIGNATURES)
"""
function accuracy(sol::JointOTResult)

    return accuracy(sol.yb_true, sol.yb_pred),
        accuracy(sol.za_true, sol.za_pred),
        accuracy(vcat(sol.yb_pred, sol.za_pred), vcat(sol.yb_true, sol.za_true))

end

export confusion_matrix

"""
$(SIGNATURES)
"""
function confusion_matrix(y_true, y_pred; classes = 1:4)

    n_classes = length(classes)

    class_to_idx = Dict(class => i for (i, class) in enumerate(classes))

    cm = zeros(Int, n_classes, n_classes)

    for (true_label, pred_label) in zip(y_true, y_pred)
        true_idx = class_to_idx[true_label]
        pred_idx = class_to_idx[pred_label]
        cm[true_idx, pred_idx] += 1
    end

    return cm
end

export best_parameters

function best_parameters(method::Symbol, variable::Symbol, scenario::Int)

    return if method == :within
        if variable == :continuous
            if scenario == 1
                return 1.0, 1.0 # alpha, lambda
            else
                return 2.0, 1.0 # alpha, lambda
            end
        else
            if scenario == 1
                return 0.4, 1.0 # alpha, lambda
            else
                return 0.1, 0.1 # alpha, lambda
            end
        end
    else
        if variable == :continuous
            if scenario == 1
                return 0.001, 0.001 # reg, reg_m
            else
                return 0.001, 0.5 # reg, reg_m
            end
        else
            if scenario == 1
                return 0.01, 0.01 # reg, reg_m
            else
                return 0.01, 0.75 # reg, reg_m
            end
        end
    end

end

end
