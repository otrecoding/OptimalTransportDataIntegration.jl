# This synthetic mixed-covariate check needs MultivariateStats.
using CategoricalArrays
using DataFrames
using Distances
using Flux
using FreqTables
using MultivariateStats
using OptimalTransportDataIntegration
using Random
using Statistics
using StatsBase
using Test

@testset "Synthetic mixed-covariate solver flow" begin
    ot = OptimalTransportDataIntegration
    n = 24
    observations = 2n
    data = DataFrame(
        database = vcat(fill(1, n), fill(2, n)),
        X1 = Float64.(repeat(1:n, 2)),
        X2 = Float64.(mod.(1:observations, 3) .+ 1),
        X3 = Float64.(mod.(1:observations, 4) .+ 1),
        X4 = Float64.(repeat(1:n, 2) .* 2),
        X5 = Float64.(mod.(1:observations, 5) .+ 1),
        Y = vcat(mod1.(1:n, 4), fill(-1, n)),
        Z = vcat(fill(-1, n), mod1.(1:n, 6)),
    )
    base_a = subset(data, :database => ByRow(==(1)))
    base_b = subset(data, :database => ByRow(==(2)))
    YA = Flux.onehotbatch(base_a.Y, 1:4)
    ZB = Flux.onehotbatch(base_b.Z, 1:6)
    covariates = [:X1, :X4, :X2, :X3, :X5]
    continuous = [:X1, :X4]
    categorical_columns = [:X2, :X3, :X5]
    D_gower = ot.prepare_gower_distance(
        base_a[:, covariates],
        base_b[:, covariates];
        continuous,
        categorical = categorical_columns,
    )
    famd_data = vcat(base_a[:, covariates], base_b[:, covariates])
    quantitative = DataFrame()
    for column in continuous
        values = Float64.(famd_data[!, column])
        scale = std(values; corrected = false)
        quantitative[!, column] = (values .- mean(values)) ./ scale
    end
    qualitative = DataFrame()
    for column in categorical_columns
        values = categorical(famd_data[!, column])
        for level in levels(values)
            p = mean(values .== level)
            indicator = Float64.(values .== level)
            qualitative[!, Symbol(column, "_", level)] = (indicator .- p) ./ sqrt(p)
        end
    end
    FAMD_input = hcat(Matrix(quantitative), Matrix(qualitative))
    ncomponents = min(13, size(FAMD_input, 1) - 1, size(FAMD_input, 2) - length(categorical_columns))
    coordinates = MultivariateStats.transform(
        fit(PCA, FAMD_input'; maxoutdim = ncomponents), FAMD_input'
    )'
    XA_famd = Float32.(permutedims(coordinates[1:n, :]))
    XB_famd = Float32.(permutedims(coordinates[(n + 1):end, :]))
    D_famd = pairwise(Euclidean(), XA_famd, XB_famd; dims = 2)

    columns = Vector{Int}[]
    for column in continuous
        bins = vcat(-Inf, quantile(data[!, column], [0.25, 0.5, 0.75]), Inf)
        push!(columns, searchsortedlast.(Ref(bins), vcat(base_a[!, column], base_b[!, column])))
    end
    for column in categorical_columns
        push!(columns, Int.(vcat(base_a[!, column], base_b[!, column])))
    end
    X_support = stack(columns)
    within = ot.optimize_within_precomputed(
        Matrix{Int}(permutedims(X_support[1:n, :])),
        Matrix{Int}(permutedims(X_support[(n + 1):end, :])),
        YA, ZB, D_famd; alpha = 0.4, lambda = 0.1,
    )

    C0_famd_raw = pairwise(SqEuclidean(), XA_famd, XB_famd; dims = 2)
    C0_famd = C0_famd_raw ./ maximum(C0_famd_raw)
    rawA = Float32.(permutedims(Matrix(base_a[:, covariates])))
    rawB = Float32.(permutedims(Matrix(base_b[:, covariates])))
    C0_gower = D_gower .^ 2 ./ maximum(abs2, D_gower)

    Random.seed!(104)
    yb_famd, za_famd = ot.optimize_between_precomputed(
        XA_famd, XB_famd, YA, ZB, C0_famd;
        reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
        iterations = 1, epochs = 1, batchsize = n,
    )
    Random.seed!(104)
    yb_gower, za_gower = ot.optimize_between_precomputed(
        rawA, rawB, YA, ZB, C0_gower;
        reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
        iterations = 1, epochs = 1, batchsize = n,
    )

    X_hot = one_hot_encoder(X_support)
    data_ab = vcat(base_a, base_b)
    data_onehot = hcat(
        DataFrame(X_hot, Symbol.("X" .* string.(1:size(X_hot, 2)))),
        data_ab[:, [:Y, :Z, :database]],
    )
    between_onehot = otrecod(
        data_onehot,
        JointOTBetweenBases(
            reg = 0.001, reg_m1 = 0.01, reg_m2 = 0.01,
            Ylevels = 1:4, Zlevels = 1:6,
        ),
    )

    tab_within_Z = FreqTables.freqtable(base_a.Y, within.prediction_za)
    tab_within_Y = FreqTables.freqtable(base_b.Z, within.prediction_yb)
    @test sum(round.(tab_within_Z ./ sum(tab_within_Z) .* 100; digits = 2)) ≈ 100
    @test sum(tab_within_Y) == n

    max_probability = vec(maximum(within.probabilities_za; dims = 2))
    confidence = DataFrame(
        observed = base_a.Y,
        predicted = within.prediction_za,
        max_probability = max_probability,
    )
    confidence_summary = combine(
        groupby(confidence, [:observed, :predicted]),
        :max_probability => (x -> round(mean(x), digits = 2)) => :mean_probability,
        :max_probability => (x -> round(std(x), digits = 2)) => :std_probability,
    )

    @test size(within.probabilities_za) == (n, 6)
    @test size(within.probabilities_yb) == (n, 4)
    @test length(za_famd) == length(yb_famd) == n
    @test length(za_gower) == length(yb_gower) == n
    @test length(between_onehot.za_pred) == length(between_onehot.yb_pred) == n
    @test !isempty(confidence_summary)
    @test all(isfinite, D_gower) && all(isfinite, D_famd)
    @test all(isfinite, C0_famd) && all(isfinite, C0_gower)
end
