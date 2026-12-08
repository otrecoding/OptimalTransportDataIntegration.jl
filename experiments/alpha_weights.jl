# Set the selected alpha pair for each scenario after the tuning experiment finishes.
# `nothing` preserves each method's own default weights.
const ALPHA_WEIGHTS_BY_SCENARIO = Dict{Int, NamedTuple}(
    1 => (alpha1 = nothing, alpha2 = nothing),
    2 => (alpha1 = nothing, alpha2 = nothing),
)
