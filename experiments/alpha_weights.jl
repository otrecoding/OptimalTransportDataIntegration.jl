# Scenario-specific cross-entropy weights used by parameter experiments.
# Explicit command-line overrides take precedence where supported.
const ALPHA_WEIGHTS_BY_SCENARIO = Dict{Int, NamedTuple}(
    1 => (alpha1 = 2, alpha2 = 1.0e-7),
    2 => (alpha1 = 4, alpha2 = 1.0e-5),
)
