# Scenario-specific experiment weights selected from validation at delta=0.0.
# Explicit command-line overrides take precedence where supported.
const ALPHA_WEIGHTS_BY_SCENARIO = Dict{Int, NamedTuple}(
    1 => (alpha1 = 2.5, alpha2 = 0.0),
    2 => (alpha1 = 3.0, alpha2 = 0.0),
)
if !isdefined(@__MODULE__, :ExperimentProgress)
    include(joinpath(@__DIR__, "progress.jl"))
end
if !isdefined(@__MODULE__, :experiment_default_workers)
    include(joinpath(@__DIR__, "parallel_config.jl"))
end
