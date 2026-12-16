using CairoMakie
using CSV
using DataFrames
using JSON
using Statistics

const BOX_EXPERIMENTS = (
    (name = "sample_ratio_effect", variable = :ratio, label = "nA / nB", ylim = (0, 1)),
    (name = "sample_size_effect", variable = :nA, label = "n", ylim = (0, 1)),
    (name = "covariates_link_effect", variable = :r2, label = "R²", ylim = (0, 1.1)),
    (name = "covariates_shift_assumption", variable = :shift, label = "Covariate shift", ylim = (0, 1)),
    (name = "conditional_distribution", variable = :epsilon, label = "ε", ylim = (0, 1)),
)

const P_A = [[0.5, 0.5], [1 / 3, 1 / 3, 1 / 3], [0.25, 0.25, 0.25, 0.25]]
const P_B = [
    P_A,
    [[0.8, 0.2], P_A[2], P_A[3]],
    [[0.8, 0.2], [0.6, 0.2, 0.2], P_A[3]],
    [[0.8, 0.2], [0.6, 0.2, 0.2], [0.6, 0.2, 0.1, 0.1]],
]
const COLORS = [
    "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
    "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd",
]
const REFERENCE_COLORS = Dict(
    "wi" => COLORS[1], "wi-r" => COLORS[2], "be" => COLORS[4],
    "be-r" => COLORS[5], "be-un-r" => COLORS[5], "sl" => COLORS[6],
    "otda-x" => "yellow", "be-x" => "cyan", "jdot" => "brown",
    "otda-yz-f" => "lightblue", "otda-yz" => "gray",
)

function require_columns(data, columns, path)
    missing_columns = setdiff(string.(columns), names(data))
    isempty(missing_columns) ||
        error("$path is missing columns: $(join(missing_columns, ", "))")
end

function read_results(path)
    header = open(readline, path)
    delim = occursin('\t', header) ? '\t' : ','
    return CSV.read(path, DataFrame; delim, missingstring = ["", "missing"])
end

function discrete_shift(value)
    parsed = JSON.parse(String(value))
    for (i, candidate) in enumerate(P_B)
        if length(parsed) == length(candidate) && all(
                length(a) == length(b) && all(isapprox.(a, b; atol = 1e-10, rtol = 1e-8))
                for (a, b) in zip(parsed, candidate)
            )
            return i
        end
    end
    error("Unknown discrete pB setting: $value")
end

function box_data(data, experiment, kind, scenario, path)
    require_columns(data, [:scenario, :method, :est], path)
    subset = data[data.scenario .== scenario, :]
    nrow(subset) == 0 && return nothing
    any(ismissing, subset.method) && error("$path contains missing methods")
    all(x -> x isa Real && isfinite(x) && 0 <= x <= 1, subset.est) ||
        error("$path contains missing or invalid overall accuracy")

    if experiment.variable == :ratio
        require_columns(subset, [:nA, :nB], path)
        all(x -> x isa Integer && x > 0, subset.nA) &&
            all(x -> x isa Integer && x > 0, subset.nB) ||
            error("$path requires positive integer nA and nB")
        x = fld.(subset.nA, subset.nB)
    elseif experiment.variable == :shift
        column = kind == "discrete" ? :pB : :mB
        require_columns(subset, [column], path)
        x = kind == "discrete" ? discrete_shift.(subset[!, column]) : string.(subset[!, column])
    else
        require_columns(subset, [experiment.variable], path)
        x = subset[!, experiment.variable]
        all(y -> y isa Real && isfinite(y), x) ||
            error("$path contains missing or invalid $(experiment.variable)")
    end
    return (x = x, y = subset.est, methods = string.(subset.method))
end

function box_figure(values; xlabel, title, ylim = nothing, palette = Dict{String, String}())
    categories = eltype(values.x) <: Number ? sort(unique(values.x)) : unique(values.x)
    methods = unique(values.methods)
    fig = Figure(size = (1000, 550))
    ax = Axis(
        fig[1, 1]; xlabel, ylabel = "Overall accuracy", title,
        xticks = (1:length(categories), string.(categories)),
        xticklabelrotation = length(categories) > 3 && any(x -> length(string(x)) > 12, categories) ? 0.35 : 0,
    )
    width = 0.8 / length(methods)
    plots = []
    for (index, method) in enumerate(methods)
        color = get(palette, method, COLORS[mod1(index, length(COLORS))])
        for (i, category) in enumerate(categories)
            indices = findall((values.x .== category) .& (values.methods .== method))
            isempty(indices) && continue
            x = i - 0.4 + (index - 0.5) * width
            boxplot!(ax, fill(x, length(indices)), values.y[indices];
                width = width * 0.9, color, show_outliers = false, range = 1.5, whiskerwidth = 0.5)
        end
        push!(plots, PolyElement(color = color))
    end
    Legend(fig[1, 2], plots, methods, "Method")
    isnothing(ylim) || ylims!(ax, ylim...)
    return fig
end

function parameter_means(data, kind, scenario, path; modern = false)
    require_columns(data, [:scenario, :method, :reg], path)
    if modern
        require_columns(data, [:reg_m1, :reg_m2, :accuracy, :alpha1, :alpha2], path)
        subset = data[data.scenario .== scenario, :]
        nrow(subset) == 0 && return nothing
        all(i -> !ismissing(subset.reg_m1[i]) && !ismissing(subset.reg_m2[i]) &&
                subset.reg_m1[i] == subset.reg_m2[i], 1:nrow(subset)) ||
            error("$path must have equal reg_m1 and reg_m2 for the two-dimensional plot")
        for col in (:alpha1, :alpha2)
            all(x -> x isa Real && isfinite(x) && x >= 0, subset[!, col]) ||
                error("$path contains missing or invalid $col")
        end
        nrow(unique(subset[:, [:method, :alpha1, :alpha2]])) == 1 ||
            error("$path contains multiple methods or alpha-weight settings for scenario $scenario")
        subset = DataFrame(reg = subset.reg, reg_m = subset.reg_m1, est = subset.accuracy)
        columns = [:reg, :reg_m]
    else
        metric = kind == "within" ? [:alpha, :lambda] : [:reg, :reg_m]
        require_columns(data, [metric; :est], path)
        subset = data[(data.scenario .== scenario) .& (data.method .== kind), :]
        nrow(subset) == 0 && return nothing
        columns = metric
    end
    for col in [columns; :est]
        all(x -> x isa Real && isfinite(x), subset[!, col]) ||
            error("$path contains missing or invalid $col")
    end
    all(x -> 0 <= x <= 1, subset.est) || error("$path contains invalid accuracy")
    means = combine(groupby(subset, columns), :est => mean => :mean_accuracy)
    sort!(means, :mean_accuracy; rev = true)
    return (means = means, columns = columns)
end

function heatmap_figure(summary, title)
    means, columns = summary.means, summary.columns
    ys = sort(unique(means[!, columns[1]]))
    xs = sort(unique(means[!, columns[2]]))
    matrix = fill(NaN, length(xs), length(ys))
    for row in eachrow(means)
        i = findfirst(==(row[columns[2]]), xs)
        j = findfirst(==(row[columns[1]]), ys)
        matrix[i, j] = row.mean_accuracy
    end
    fig = Figure(size = (850, 600))
    ax = Axis(fig[1, 1]; title, xlabel = string(columns[2]), ylabel = string(columns[1]),
        xticks = (1:length(xs), string.(xs)), yticks = (1:length(ys), string.(ys)),
        yreversed = true)
    plot = heatmap!(ax, 1:length(xs), 1:length(ys), matrix; colormap = :viridis, nan_color = :transparent)
    Colorbar(fig[1, 2], plot; label = "Mean overall accuracy")
    return fig
end

function shift_means(data, path)
    require_columns(data, [:scenario, :mB, :reg_m, :accuracy], path)
    subset = data[data.scenario .== 1, :]
    nrow(subset) == 0 && return nothing
    for col in (:reg_m, :accuracy)
        all(x -> x isa Real && isfinite(x), subset[!, col]) ||
            error("$path contains missing or invalid $col")
    end
    all(x -> 0 <= x <= 1, subset.accuracy) || error("$path contains invalid accuracy")
    return combine(groupby(subset, [:mB, :reg_m]), :accuracy => mean => :mean_accuracy)
end

function shift_figure(means)
    fig = Figure(size = (1000, 550))
    ax = Axis(fig[1, 1]; xlabel = "reg_m", ylabel = "Mean overall accuracy",
        title = "Marginal relaxation by covariate shift — continuous, scenario 1")
    for (i, group) in enumerate(groupby(means, :mB))
        sorted = sort(group, :reg_m)
        lines!(ax, sorted.reg_m, sorted.mean_accuracy; label = string(first(group.mB)), color = COLORS[mod1(i, length(COLORS))])
        scatter!(ax, sorted.reg_m, sorted.mean_accuracy; color = COLORS[mod1(i, length(COLORS))])
    end
    ylims!(ax, 0, 1)
    axislegend(ax; title = "mB", position = :rb)
    return fig
end

function find_inputs(input)
    isdir(input) || error("Input directory does not exist: $input")
    wanted = Set([
        ["$(e.name)_$kind.csv" for e in BOX_EXPERIMENTS for kind in ("continuous", "discrete")];
        "reference_methods_continuous.csv"; "best_reg_m_values_with_different_mb.csv";
        "best_parameters_continuous.csv"; "best_parameters_discrete.csv";
        "best_parameters_between_continuous.csv"
    ])
    found = Dict{String, String}()
    for (dir, _, files) in walkdir(input)
        for file in files
            file in wanted || continue
            haskey(found, file) && error("Multiple inputs named $file: $(found[file]) and $(joinpath(dir, file))")
            found[file] = joinpath(dir, file)
        end
    end
    isempty(found) && error("No recognized experiment result files found in $input")
    for file in sort(collect(setdiff(wanted, keys(found))))
        @warn "Result file not found; corresponding plots will be omitted" file
    end
    return found
end

function render(input, output)
    found = find_inputs(input)
    ispath(output) && error("Output path already exists: $output")
    mkdir(output)
    for experiment in BOX_EXPERIMENTS, kind in ("continuous", "discrete")
        file = "$(experiment.name)_$kind.csv"
        haskey(found, file) || continue
        data = read_results(found[file])
        for scenario in 1:2
            values = box_data(data, experiment, kind, scenario, found[file])
            if isnothing(values)
                @warn "No rows for scenario; plot omitted" file scenario
                continue
            end
            label = experiment.variable == :shift ? (kind == "discrete" ? "pB setting" : "mB") : experiment.label
            fig = box_figure(values; xlabel = label,
                title = "$(experiment.name) — $kind, scenario $scenario", ylim = experiment.ylim)
            save(joinpath(output, "$(experiment.name)_$(kind)_scenario$(scenario).png"), fig)
        end
    end
    file = "reference_methods_continuous.csv"
    if haskey(found, file)
        data = read_results(found[file])
        require_columns(data, [:scenario, :method, :est], found[file])
        for scenario in 1:2
            subset = data[data.scenario .== scenario, :]
            if nrow(subset) == 0
                @warn "No rows for scenario; plot omitted" file scenario
                continue
            end
            all(x -> x isa Real && isfinite(x) && 0 <= x <= 1, subset.est) ||
                error("$(found[file]) contains invalid accuracy")
            any(ismissing, subset.method) && error("$(found[file]) contains missing methods")
            values = (x = fill("", nrow(subset)), y = subset.est, methods = string.(subset.method))
            fig = box_figure(values; xlabel = "", title = "Reference methods — continuous, scenario $scenario",
                palette = REFERENCE_COLORS)
            save(joinpath(output, "reference_methods_continuous_scenario$(scenario).png"), fig)
        end
    end
    file = "best_reg_m_values_with_different_mb.csv"
    if haskey(found, file)
        means = shift_means(read_results(found[file]), found[file])
        if isnothing(means)
            @warn "No rows for scenario; plot omitted" file scenario = 1
        else
            save(joinpath(output, "best_reg_m_continuous_scenario1.png"), shift_figure(means))
        end
    end
    for (file, kind, modern) in (
            ("best_parameters_continuous.csv", "continuous", false),
            ("best_parameters_discrete.csv", "discrete", false),
            ("best_parameters_between_continuous.csv", "continuous_search", true),
        )
        haskey(found, file) || continue
        data = read_results(found[file])
        for method in (modern ? ("between",) : ("within", "between")), scenario in 1:2
            summary = parameter_means(data, method, scenario, found[file]; modern)
            if isnothing(summary)
                @warn "No rows for method and scenario; plot omitted" file method scenario
                continue
            end
            println("$file, $method, scenario $scenario: top mean overall accuracies")
            show(stdout, first(summary.means, min(3, nrow(summary.means))); allcols = true)
            println()
            fig = heatmap_figure(summary, "$method parameters — $kind, scenario $scenario")
            save(joinpath(output, "best_parameters_$(kind)_$(method)_scenario$(scenario).png"), fig)
        end
    end
    println("Plots written to $output")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Usage: julia --project=docs/plotting docs/plotting/render.jl INPUT_DIR NEW_OUTPUT_DIR")
    render(ARGS...)
end
