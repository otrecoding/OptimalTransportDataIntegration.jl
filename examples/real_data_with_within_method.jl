using CategoricalArrays
using Clp
using DataFrames
using Distances
using FreqTables
using JuMP
using MultivariateStats
using Statistics
using StatsBase
using OptimalTransportDataIntegration

include(joinpath(@__DIR__, "read_real_data.jl"))

function ot_within(
        data,
        X;
        distance_method = :famd,
        alpha = 0.4,
        lambda = 0.1,
        percent_closest = 1.0,
        return_distance_matrix = false,
    )
    dba = subset(data, :database => ByRow(==(1)))
    dbb = subset(data, :database => ByRow(==(2)))
    cols = names(dba, r"^X")
    Y = Vector(data.Y)
    Z = Vector(data.Z)
    Ylevels = 1:4
    Zlevels = 1:6
    base = data.database

    indA = findall(base .== 1)
    indB = findall(base .== 2)

    nA = length(indA)
    nB = length(indB)
    nA > 0 && nB > 0 || throw(ArgumentError("both databases must be nonempty"))
    nA + nB == nrow(data) || throw(ArgumentError("database values must be 1 or 2"))
    size(X, 1) == nrow(data) || throw(DimensionMismatch("X must have one row per subject"))
    all(y -> y in Ylevels, Y[indA]) ||
        throw(ArgumentError("observed Y in base A must be in $Ylevels"))
    all(z -> z in Zlevels, Z[indB]) ||
        throw(ArgumentError("observed Z in base B must be in $Zlevels"))

    Yobserv = vcat(Y[indA], Y[indB])
    Zobserv = vcat(Z[indA], Z[indB])

    # list the distinct modalities in A and B
    indY = [findall(Y[indA] .== m) for m in Ylevels]
    indZ = [findall(Z[indB] .== m) for m in Zlevels]

    cols = names(dba, r"^X")
    for name in ["X2", "X3", "X5"]
        lev = union(unique(dba[!, name]), unique(dbb[!, name]))
        dba[!, name] = categorical(dba[!, name], levels = lev)
        dbb[!, name] = categorical(dbb[!, name], levels = lev)
    end

    # Convert continuous variables to Float64
    for name in ["X1", "X4"]
        dba[!, name] = Float64.(dba[!, name])
        dbb[!, name] = Float64.(dbb[!, name])
    end
    A = dba[:, cols]
    B = dbb[:, cols]
    C = vcat(A, B)
    if distance_method == :gower
        metric = Gower([:X1, :X4], [:X2, :X3, :X5], C)
        D = pairwise_gower(metric, A, B)
    elseif distance_method == :famd
        df_all = C
        continuous_cols = [:X1, :X4]
        categorical_cols = [:X2, :X3, :X5]

        # FactoMineR::FAMD scaling: unit population variance for quantitative
        # columns and centered disjunctive columns divided by sqrt(category mass).
        df_cont_std = DataFrame()
        for c in continuous_cols
            x = df_all[!, c]
            μ = mean(x)
            σ = std(x; corrected = false)
            iszero(σ) && throw(ArgumentError("FAMD requires nonconstant column $c"))
            df_cont_std[!, c] = (x .- μ) ./ σ
        end

        df_dummy = DataFrame()
        for c in categorical_cols
            df_cat = categorical(df_all[!, c])
            p = Dict(lvl => mean(df_cat .== lvl) for lvl in levels(df_cat))
            for lvl in levels(df_cat)
                col_name = Symbol(string(c) * "_" * string(lvl))
                indicator = Float64.(df_cat .== lvl)
                df_dummy[!, col_name] = (indicator .- p[lvl]) ./ sqrt(p[lvl])
            end
        end

        Xn = hcat(Matrix(df_cont_std), Matrix(df_dummy))
        ncomp = min(13, size(Xn, 1) - 1, size(Xn, 2) - length(categorical_cols))
        ncomp > 0 || throw(ArgumentError("FAMD requires at least one active dimension"))
        # MultivariateStats expects variables by columns-observations here.
        model = fit(PCA, Xn'; maxoutdim = ncomp)
        coords_all = MultivariateStats.transform(model, Xn')'
        a = coords_all[1:nA, :]'
        b = coords_all[(nA + 1):end, :]'
        D = pairwise(Euclidean(), a, b, dims = 2)
    else
        throw(ArgumentError("distance_method must be :gower or :famd"))
    end
    size(D) == (nA, nB) || throw(DimensionMismatch("selected distance must have size (nA, nB)"))

    # Compute the indexes of individuals with same covariates
    distance = Euclidean()
    indXA = Vector{Int64}[]
    indXB = Vector{Int64}[]

    Xlevels = unique(eachrow(X))
    # aggregate both bases
    a = X[indA, :]'
    b = X[indB, :]'
    for x in Xlevels
        distA = vec(pairwise(distance, x[:, :], a, dims = 2))
        push!(indXA, findall(distA .< 0.1))
    end
    Xlevels = unique(eachrow(X))
    for x in Xlevels
        distB = vec(pairwise(distance, x[:, :], b, dims = 2))
        push!(indXB, findall(distB .< 0.1))
    end

    # X defines the discrete covariate supports; D is the selected mixed-data or
    # FAMD distance used below to rank cross-base neighbors for the OT cost.
    norme = Euclidean()
    aggregate_tol = 0.5

    # Create a model for the optimal transport of individuals
    modelA = Model(Clp.Optimizer)
    modelB = Model(Clp.Optimizer)
    set_optimizer_attribute(modelA, "LogLevel", 0)
    set_optimizer_attribute(modelB, "LogLevel", 0)

    # Compute data for aggregation of the individuals
    Xlevels = eachindex(indXA)

    # compute the neighbors of the covariates for regularization
    Xvalues = unique(eachrow(X))
    dist_X = pairwise(norme, Xvalues, Xvalues)
    voisins = findall.(eachrow(dist_X .<= 1))
    nvoisins = length(Xvalues)
    C = zeros(Float64, (length(Ylevels), length(Zlevels)))

    for y in Ylevels, i in indY[y], z in Zlevels

        nbclose = round(Int, percent_closest * length(indZ[z]))
        if nbclose > 0
            distance = [D[i, j] for j in indZ[z]]
            p = partialsortperm(distance, 1:nbclose)
            C[y, z] += sum(distance[p]) / nbclose / length(indY[y]) / 2.0
        end

    end

    for z in Zlevels, j in indZ[z], y in Ylevels

        nbclose = round(Int, percent_closest * length(indY[y]))
        if nbclose > 0
            distance = [D[i, j] for i in indY[y]]
            p = partialsortperm(distance, 1:nbclose)
            C[y, z] += sum(distance[p]) / nbclose / length(indZ[z]) / 2.0
        end

    end

    # Compute the estimators that appear in the model

    estim_XA = length.(indXA) ./ nA
    estim_XB = length.(indXB) ./ nB
    estim_XA_YA = [
        length(indXA[x][findall(Yobserv[indXA[x]] .== y)]) / nA for
            x in Xlevels, y in Ylevels
    ]
    estim_XB_ZB = [
        length(indXB[x][findall(Zobserv[indXB[x] .+ nA] .== z)]) / nB for
            x in Xlevels, z in Zlevels
    ]
    estim_ZB = length.(indZ) ./ nB
    estim_YA = length.(indY) ./ nA
    estim_XA_ZA = zeros(length(Xlevels), length(Zlevels))
    for x in Xlevels, z in Zlevels
        if iszero(estim_XB[x])
            estim_XA_ZA[x, z] = estim_XA[x] * estim_ZB[z]
        else
            estim_XA_ZA[x, z] = estim_XB_ZB[x, z] * estim_XA[x] / estim_XB[x]
        end
    end
    estim_XB_YB = zeros(length(Xlevels), length(Ylevels))
    for x in Xlevels, y in Ylevels
        if iszero(estim_XA[x])
            estim_XB_YB[x, y] = estim_XB[x] * estim_YA[y]
        else
            estim_XB_YB[x, y] = estim_XA_YA[x, y] * estim_XB[x] / estim_XA[x]
        end
    end

    # Variables
    # - gammaA[x,y,z]: joint probability of X=x, Y=y and Z=z in base A
    @variable(
        modelA,
        gammaA[x in Xlevels, y in Ylevels, z in Zlevels] >= 0,
        base_name = "gammaA"
    )

    # - gammaB[x,y,z]: joint probability of X=x, Y=y and Z=z in base B
    @variable(
        modelB,
        gammaB[x in Xlevels, y in Ylevels, z in Zlevels] >= 0,
        base_name = "gammaB"
    )

    @variable(modelA, errorA_XY[x in Xlevels, y in Ylevels], base_name = "errorA_XY")
    @variable(
        modelA,
        abserrorA_XY[x in Xlevels, y in Ylevels] >= 0,
        base_name = "abserrorA_XY"
    )
    @variable(modelA, errorA_XZ[x in Xlevels, z in Zlevels], base_name = "errorA_XZ")
    @variable(
        modelA,
        abserrorA_XZ[x in Xlevels, z in Zlevels] >= 0,
        base_name = "abserrorA_XZ"
    )

    @variable(modelB, errorB_XY[x in Xlevels, y in Ylevels], base_name = "errorB_XY")
    @variable(
        modelB,
        abserrorB_XY[x in Xlevels, y in Ylevels] >= 0,
        base_name = "abserrorB_XY"
    )
    @variable(modelB, errorB_XZ[x in Xlevels, z in Zlevels], base_name = "errorB_XZ")
    @variable(
        modelB,
        abserrorB_XZ[x in Xlevels, z in Zlevels] >= 0,
        base_name = "abserrorB_XZ"
    )

    # Constraints
    # - assign sufficient probability to each class of covariates with the same outcome
    @constraint(
        modelA,
        ctYandXinA[x in Xlevels, y in Ylevels],
        sum(gammaA[x, y, z] for z in Zlevels) == estim_XA_YA[x, y] + errorA_XY[x, y]
    )
    @constraint(
        modelB,
        ctZandXinB[x in Xlevels, z in Zlevels],
        sum(gammaB[x, y, z] for y in Ylevels) == estim_XB_ZB[x, z] + errorB_XZ[x, z]
    )

    # - we impose that the probability of Y conditional to X is the same in the two databases
    # - the consequence is that the probability of Y and Z conditional to Y is also the same in the two bases
    @constraint(
        modelA,
        ctZandXinA[x in Xlevels, z in Zlevels],
        sum(gammaA[x, y, z] for y in Ylevels) == estim_XA_ZA[x, z] + errorA_XZ[x, z]
    )

    @constraint(
        modelB,
        ctYandXinB[x in Xlevels, y in Ylevels],
        sum(gammaB[x, y, z] for z in Zlevels) == estim_XB_YB[x, y] + errorB_XY[x, y]
    )

    # - recover the norm 1 of the error
    @constraint(modelA, [x in Xlevels, y in Ylevels], errorA_XY[x, y] <= abserrorA_XY[x, y])
    @constraint(
        modelA,
        [x in Xlevels, y in Ylevels],
        -errorA_XY[x, y] <= abserrorA_XY[x, y]
    )
    @constraint(
        modelA,
        sum(abserrorA_XY[x, y] for x in Xlevels, y in Ylevels) <= alpha / 2.0
    )
    @constraint(modelA, sum(errorA_XY[x, y] for x in Xlevels, y in Ylevels) == 0.0)
    @constraint(modelA, [x in Xlevels, z in Zlevels], errorA_XZ[x, z] <= abserrorA_XZ[x, z])
    @constraint(
        modelA,
        [x in Xlevels, z in Zlevels],
        -errorA_XZ[x, z] <= abserrorA_XZ[x, z]
    )

    @constraint(
        modelA,
        sum(abserrorA_XZ[x, z] for x in Xlevels, z in Zlevels) <= alpha / 2.0
    )

    @constraint(modelA, sum(errorA_XZ[x, z] for x in Xlevels, z in Zlevels) == 0.0)

    @constraint(modelB, [x in Xlevels, y in Ylevels], errorB_XY[x, y] <= abserrorB_XY[x, y])

    @constraint(
        modelB,
        [x in Xlevels, y in Ylevels],
        -errorB_XY[x, y] <= abserrorB_XY[x, y]
    )

    @constraint(
        modelB,
        sum(abserrorB_XY[x, y] for x in Xlevels, y in Ylevels) <= alpha / 2.0
    )

    @constraint(modelB, sum(errorB_XY[x, y] for x in Xlevels, y in Ylevels) == 0.0)

    @constraint(modelB, [x in Xlevels, z in Zlevels], errorB_XZ[x, z] <= abserrorB_XZ[x, z])

    @constraint(
        modelB,
        [x in Xlevels, z in Zlevels],
        -errorB_XZ[x, z] <= abserrorB_XZ[x, z]
    )

    @constraint(
        modelB,
        sum(abserrorB_XZ[x, z] for x in Xlevels, z in Zlevels) <= alpha / 2.0
    )

    @constraint(modelB, sum(errorB_XZ[x, z] for x in Xlevels, z in Zlevels) == 0.0)

    # - regularization
    @variable(
        modelA,
        reg_absA[x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels] >= 0
    )

    @constraint(
        modelA,
        [x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels],
        reg_absA[x1, x2, y, z] >=
            gammaA[x1, y, z] / (max(1, length(indXA[x1])) / nA) -
            gammaA[x2, y, z] / (max(1, length(indXA[x2])) / nA)
    )

    @constraint(
        modelA,
        [x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels],
        reg_absA[x1, x2, y, z] >=
            gammaA[x2, y, z] / (max(1, length(indXA[x2])) / nA) -
            gammaA[x1, y, z] / (max(1, length(indXA[x1])) / nA)
    )

    @expression(
        modelA,
        regterm,
        sum(
            1 / nvoisins * reg_absA[x1, x2, y, z] for
                x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels
        )
    )

    @variable(
        modelB,
        reg_absB[x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels] >= 0
    )

    @constraint(
        modelB,
        [x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels],
        reg_absB[x1, x2, y, z] >=
            gammaB[x1, y, z] / (max(1, length(indXB[x1])) / nB) -
            gammaB[x2, y, z] / (max(1, length(indXB[x2])) / nB)
    )

    @constraint(
        modelB,
        [x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels],
        reg_absB[x1, x2, y, z] >=
            gammaB[x2, y, z] / (max(1, length(indXB[x2])) / nB) -
            gammaB[x1, y, z] / (max(1, length(indXB[x1])) / nB)
    )

    @expression(
        modelB,
        regterm,
        sum(
            1 / nvoisins * reg_absB[x1, x2, y, z] for
                x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels
        )
    )

    # by default, the OT cost and regularization term are weighted to lie in the same interval
    @objective(
        modelA,
        Min,
        sum(C[y, z] * gammaA[x, y, z] for y in Ylevels, z in Zlevels, x in Xlevels) +
            lambda * sum(
            1 / nvoisins * reg_absA[x1, x2, y, z] for
                x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels
        )
    )

    @objective(
        modelB,
        Min,
        sum(C[y, z] * gammaB[x, y, z] for y in Ylevels, z in Zlevels, x in Xlevels) +
            lambda * sum(
            1 / nvoisins * reg_absB[x1, x2, y, z] for
                x1 in Xlevels, x2 in voisins[x1], y in Ylevels, z in Zlevels
        )
    )

    # Solve the problem
    optimize!(modelA)
    optimize!(modelB)
    for (name, model) in (("A", modelA), ("B", modelB))
        is_solved_and_feasible(model) || error(
            "Within-base model $name failed: $(termination_status(model)). " *
                "Check the input marginals and relaxation parameters."
        )
    end

    # Extract the values of the solution
    gammaA_val = [value(gammaA[x, y, z]) for x in Xlevels, y in Ylevels, z in Zlevels]
    gammaB_val = [value(gammaB[x, y, z]) for x in Xlevels, y in Ylevels, z in Zlevels]

    # compute the resulting estimators for the distributions of Z
    # conditional to X and Y in base A and of Y conditional to X and Z in base B

    estimatorZA = zeros(length(Xlevels), length(Ylevels), length(Zlevels))
    for x in Xlevels, y in Ylevels
        if !iszero(estim_XA_YA[x, y])
            estimatorZA[x, y, :] .= gammaA_val[x, y, :] ./ estim_XA_YA[x, y]
        else
            estimatorZA[x, y, :] .= estim_ZB
        end
    end

    estimatorYB = zeros(length(Xlevels), length(Ylevels), length(Zlevels))
    for x in Xlevels, z in Zlevels
        if !iszero(estim_XB_ZB[x, z])
            estimatorYB[x, :, z] .= gammaB_val[x, :, z] ./ estim_XB_ZB[x, z]
        end
    end

    nbX = length(indXA)

    # Count the number of mistakes in the transport
    #deduce the individual distributions of probability for each individual from the distributions
    probaZindivA = zeros(Float64, (nA, length(Zlevels)))
    probaYindivB = zeros(Float64, (nB, length(Ylevels)))
    for x in 1:nbX
        for i in indXA[x]
            probaZindivA[i, :] .= estimatorZA[x, Yobserv[i], :]
        end
        for i in indXB[x]
            probaYindivB[i, :] .= estimatorYB[x, :, Zobserv[i + nA]]
        end
    end

    # Transport the modality that maximizes frequency

    return return_distance_matrix ?
           (probaZindivA, probaYindivB, D) :
           (probaZindivA, probaYindivB)

end

"""
Run the real-data within example. Select `:gower` or `:famd`; FAMD is the default.
Run `julia --project examples/real_data_with_within_method.jl gower` or
`julia --project examples/real_data_with_within_method.jl famd` to select a
method; omitting the argument uses FAMD. The selected distance matrix is used
to select the closest cross-base outcome matches.
"""
function main(; distance_method = :famd)

    data = read_data()
    dba = subset(data, :database => ByRow(==(1)))
    dbb = subset(data, :database => ByRow(==(2)))
    cols = names(dba, r"^X")
    X = Matrix{Float64}(data[:, cols])
    for name in ("X1", "X4")
        col = findfirst(==(name), cols)
        bins = vcat(-Inf, quantile(data[!, name], [0.25, 0.5, 0.75]), Inf)
        X[:, col] .= searchsortedlast.(Ref(bins), data[!, name])
    end
    nA = size(dba, 1)
    nB = size(dbb, 1)
    Ylevels = 1:4
    Zlevels = 1:6

    probaZindivA, probaYindivB = ot_within(data, X; distance_method)

    predZA = [findmax([probaZindivA[i, z] for z in Zlevels])[2] for i in 1:nA]
    predYB = [findmax([probaYindivB[j, y] for y in Ylevels])[2] for j in 1:nB]

    tab1 = FreqTables.freqtable(dba.Y, predZA)
    tab2 = FreqTables.freqtable(dbb.Z, predYB)
    @show round.(tab1 ./ sum(tab1) .* 100, digits = 2)

    predZAm = [findmax([probaZindivA[i, z] for z in Zlevels])[1] for i in 1:nA]
    predYBm = [findmax([probaYindivB[j, y] for y in Ylevels])[1] for j in 1:nB]

    df1 = DataFrame(Y = dba.Y, pred = predZA, prob = predZAm)

    # Group by (Y, pred)
    stats1 = combine(
        groupby(df1, [:Y, :pred]),
        :prob => (x -> round(mean(x), digits = 2)) => :mean_prob,
        :prob => (x -> round(std(x), digits = 2)) => :std_prob
    )

    println(stats1)
    # %%
    df1 = DataFrame(Y = dbb.Z, pred = predYB, prob = predYBm)

    # Group by (Y, pred)
    stats1 = combine(
        groupby(df1, [:Y, :pred]),
        :prob => (x -> round(mean(x), digits = 2)) => :mean_prob,
        :prob => (x -> round(std(x), digits = 2)) => :std_prob
    )

    return println(stats1)

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || throw(ArgumentError("choose at most one distance method: gower or famd"))
    distance_method = isempty(ARGS) ? :famd : Symbol(ARGS[1])
    @time main(; distance_method)
end
