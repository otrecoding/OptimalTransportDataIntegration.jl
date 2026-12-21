using Test
using OptimalTransportDataIntegration: best_parameters

module ComputingTimePresetTest
using OptimalTransportDataIntegration: best_parameters

const calls = []
const to = "test"
const ALPHA_WEIGHTS_BY_SCENARIO = Dict(1 => (;), 2 => (;))
macro timeit(timer, label, expression)
    return esc(expression)
end
DataParameters() = nothing
ExperimentProgress(args...) = nothing
advance!(progress) = nothing
ContinuousDataGenerator(params; scenario) = (; kind = :continuous, scenario)
DiscreteDataGenerator(params; scenario) = (; kind = :discrete, scenario)
generate(data) = data
JointOTWithinBase(; kwargs...) = (; kind = :within)
JointOTBetweenBasesWithPredictors(; reg, reg_m1 = nothing, reg_m2 = nothing, kwargs...) =
    (; kind = :between, reg, reg_m1, reg_m2)
JointOTBetweenBasesDiscreteOrdered(; reg, reg_m1 = nothing, reg_m2 = nothing, kwargs...) =
    (; kind = :between, reg, reg_m1, reg_m2)
SimpleLearning() = (; kind = :simple)
otrecod(data, method) = push!(calls, (; data, method))
end

@testset "Computing time uses data-specific presets" begin
    path = joinpath(@__DIR__, "..", "experiments", "computing_time.jl")
    parsed = Meta.parseall(Base.read(path, String); filename = path)
    definition = only(filter(parsed.args) do expr
        expr isa Expr && expr.head == :function &&
            expr.args[1] isa Expr && expr.args[1].args[1] == :computing_time
    end)
    Core.eval(ComputingTimePresetTest, definition)
    empty!(ComputingTimePresetTest.calls)
    mktempdir() do dir
        cd(dir) do
            Base.invokelatest(ComputingTimePresetTest.computing_time, 1)
        end
    end
    calls = filter(ComputingTimePresetTest.calls) do call
        call.method.kind == :between && call.method.reg != 0
    end
    @test length(calls) == 4
    for call in calls
        reg, reg_m = best_parameters(:between, call.data.kind, call.data.scenario)
        @test (call.method.reg, call.method.reg_m1, call.method.reg_m2) == (reg, reg_m, reg_m)
    end
end
