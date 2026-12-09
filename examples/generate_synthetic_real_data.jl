using DataFrames
using Random
using XLSX

const SYNTHETIC_X5_LEVELS = [1, 3, 4, 5, 6, 7, 8]

"""
    generate_synthetic_real_data(; nA=200, nB=200, seed=2026)

Generate explicitly artificial data with the schema expected by the real-data
examples. The distributions are illustrative and are not representative of
any real population.
"""
function generate_synthetic_real_data(; nA::Integer = 200, nB::Integer = 200, seed::Integer = 2026)
    nA > 0 || throw(ArgumentError("nA must be positive"))
    nB > 0 || throw(ArgumentError("nB must be positive"))
    rng = MersenneTwister(seed)
    data_a = _generate_synthetic_base(rng, nA, 1)
    data_b = _generate_synthetic_base(rng, nB, 2)
    return vcat(data_a, data_b)
end

function _generate_synthetic_base(rng::AbstractRNG, n::Integer, database::Int)
    rows = DataFrame(
        database = fill(database, n),
        X1 = Vector{Float64}(undef, n),
        X2 = Vector{Int}(undef, n),
        X3 = Vector{Int}(undef, n),
        X4 = Vector{Float64}(undef, n),
        X5 = Vector{Int}(undef, n),
        Y = Vector{Int}(undef, n),
        Z = Vector{Int}(undef, n),
    )
    y_thresholds = [-0.8, -0.15, 0.55]
    z_thresholds = [-1.0, -0.6, -0.2, 0.2, 0.65]

    for i in 1:n
        latent = randn(rng) + (database == 2 ? 0.2 : 0.0)
        x2 = rand(rng) < _logistic(0.55 * latent - 0.1) ? 1 : 0
        x3 = rand(rng) < _logistic(-0.4 * latent + 0.15) ? 1 : 0
        x5_target = clamp(round(Int, 4 + 1.5 * latent), 1, length(SYNTHETIC_X5_LEVELS))
        x5_weights = [exp(-0.45 * abs(j - x5_target)) for j in eachindex(SYNTHETIC_X5_LEVELS)]
        x5 = _weighted_sample(rng, SYNTHETIC_X5_LEVELS, x5_weights)

        outcome_score = latent + 0.3 * (x2 - 0.5) - 0.2 * (x3 - 0.5) +
            0.12 * (x5_target - 4) + 0.6 * randn(rng)

        rows.X1[i] = 50 + 10 * latent + 5 * randn(rng)
        rows.X2[i] = x2
        rows.X3[i] = x3
        rows.X4[i] = 160 + 8 * latent + 6 * randn(rng)
        rows.X5[i] = x5
        rows.Y[i] = database == 1 ? searchsortedfirst(y_thresholds, outcome_score) : -1
        rows.Z[i] = database == 2 ? searchsortedfirst(z_thresholds, outcome_score) : -1
    end
    return rows
end

_logistic(x) = inv(1 + exp(-clamp(x, -30, 30)))

function _weighted_sample(rng::AbstractRNG, levels, weights)
    threshold = rand(rng) * sum(weights)
    cumulative = 0.0
    for (level, weight) in zip(levels, weights)
        cumulative += weight
        threshold < cumulative && return level
    end
    return last(levels)
end

"""
    write_synthetic_real_data(path; nA=200, nB=200, seed=2026)

Write an artificial workbook for the real-data examples. Existing paths are
never overwritten; choose another path if the target already exists.
"""
function write_synthetic_real_data(path; nA::Integer = 200, nB::Integer = 200, seed::Integer = 2026)
    output = abspath(path)
    ispath(output) && throw(ArgumentError("output already exists: $output"))
    mkpath(dirname(output))
    data = generate_synthetic_real_data(; nA, nB, seed)
    XLSX.writetable(output, data)
    return output
end

function main(args = ARGS)
    options = Dict{String, String}(
        "--n-a" => "200",
        "--n-b" => "200",
        "--seed" => "2026",
        "--output" => joinpath(@__DIR__, "synthetic_real_data.xlsx"),
    )
    i = 1
    while i <= length(args)
        flag = args[i]
        haskey(options, flag) || throw(ArgumentError("unknown option: $flag"))
        i < length(args) || throw(ArgumentError("missing value for $flag"))
        options[flag] = args[i + 1]
        i += 2
    end

    output = write_synthetic_real_data(
        options["--output"];
        nA = parse(Int, options["--n-a"]),
        nB = parse(Int, options["--n-b"]),
        seed = parse(Int, options["--seed"]),
    )
    println("Wrote artificial data ($(options["--n-a"]) base A, $(options["--n-b"]) base B) to $output")
    return output
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
