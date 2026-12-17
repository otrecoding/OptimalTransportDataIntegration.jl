using XLSX
using DataFrames
using CategoricalArrays
using Flux
using OptimalTransportDataIntegration
using PythonOT
using Random
using FreqTables

function loss_crossentropy(Y, F)
    res = zeros(Float32, size(Y, 2), size(F, 2))
    logF = Flux.logsoftmax(F; dims = 1)
    for i in axes(Y, 1)
        res .+= -Y[i, :] .* logF[i, :]'
    end
    return res
end

function loss_categorical(Y, F)
    return 1 .- Y' * F
end

function train_model!(model, x, y; batchsize, learning_rate, epochs)
    loader = Flux.DataLoader((x, y); batchsize, shuffle = true)
    optim = Flux.setup(Flux.Adam(learning_rate), model)
    for _ in 1:epochs
        for (x_batch, y_batch) in loader
            grads = Flux.gradient(model) do m
                Flux.logitcrossentropy(m(x_batch), y_batch)
            end
            Flux.update!(optim, model, grads[1])
        end
    end
    return
end

function run_between_categorical_loss(
        workbook = "data_V2.xlsx";
        iterations = 10, learning_rate = 0.01, batchsize = 444,
        epochs = 1000, hidden_layer_size = 10,
    )
    data = DataFrame(XLSX.readtable(workbook, 1))
    data.X2 = parse.(Int, data.X2)
    data.X3 = parse.(Int, data.X3)
    data.X5 = parse.(Int, data.X5)
    y_codes = Dict("T12" => 1, "T3" => 2, "T4" => 3)
    z_codes = Dict("P12" => 1, "P3" => 2, "P4" => 3, "P5" => 4, "P6" => 5)
    data.Y = [ismissing(y) ? -1 : y_codes[y] for y in data.Y]
    data.Z = [ismissing(z) ? -1 : z_codes[z] for z in data.Z]
    x5_codes = Dict(3 => 1, 4 => 2, 5 => 3, 6 => 4, 12 => 5)
    data.X5 = [x5_codes[x] for x in data.X5]
    dba = subset(data, :database => ByRow(==(1)))
    dbb = subset(data, :database => ByRow(==(2)))
    cols = names(dba, r"^X")

    for name in ["X2", "X3", "X5"]
        lev = union(unique(dba[!, name]), unique(dbb[!, name]))
        dba[!, name] = categorical(dba[!, name]; levels = lev)
        dbb[!, name] = categorical(dbb[!, name]; levels = lev)
    end
    for name in ["X1", "X4"]
        dba[!, name] = Float32.(dba[!, name])
        dbb[!, name] = Float32.(dbb[!, name])
    end
    A = dba[:, cols]
    B = dbb[:, cols]
    dist = Gower([:X1, :X4], [:X2, :X3, :X5], vcat(A, B))
    C0 = Float32.(pairwise_gower(dist, A, B))
    C = C0 .^ 2 ./ maximum(C0 .^ 2)

    Ylevels = 1:3
    Zlevels = 1:5
    YA = Flux.onehotbatch(dba.Y, Ylevels)
    ZB = Flux.onehotbatch(dbb.Z, Zlevels)
    # Keep the original positional features; convert after concatenation.
    XA = Float32.(hcat(dba[:, 1], dba[:, 2], dba[:, 3], dba[:, 4],
        Flux.onehotbatch(dba[:, 5], 1:5)'))
    XB = Float32.(hcat(dbb[:, 1], dbb[:, 2], dbb[:, 3], dbb[:, 4],
        Flux.onehotbatch(dbb[:, 5], 1:5)'))
    XYA = Matrix{Float32}(vcat(XA', YA))
    XZB = Matrix{Float32}(vcat(XB', ZB))
    nA = nrow(dba)
    nB = nrow(dbb)
    wa = ones(Float32, nA) ./ nA
    wb = ones(Float32, nB) ./ nB
    r1 = 0.01
    r2 = 0.01
    reg = 0.001

    Random.seed!(1234)
    modelXYA = Chain(Dense(size(XYA, 1), hidden_layer_size), Dense(hidden_layer_size, size(ZB, 1)))
    modelXZB = Chain(Dense(size(XZB, 1), hidden_layer_size), Dense(hidden_layer_size, size(YA, 1)))
    YBpred = modelXZB(XZB)
    ZApred = modelXYA(XYA)
    training = (; batchsize, learning_rate, epochs)
    G = ones(Float32, nA, nB)
    if reg > 0
        G .= PythonOT.mm_unbalanced(wa, wb, C, (r1, r2); reg, div = "kl")
    else
        G .= PythonOT.emd(wa, wb, C)
    end
    YB = nB .* YA * G
    ZA = nA .* ZB * G'
    train_model!(modelXYA, XYA, ZA; training...)
    train_model!(modelXZB, XZB, YB; training...)
    YBpred .= Flux.softmax(modelXZB(XZB))
    ZApred .= Flux.softmax(modelXYA(XYA))
    ybpred = Flux.onecold(YBpred)
    zapred = Flux.onecold(ZApred)
    mZApred = vec(maximum(ZApred; dims = 1))
    mYBpred = vec(maximum(YBpred; dims = 1))
    tab1 = FreqTables.freqtable(dba.Y, zapred)
    tab2 = FreqTables.freqtable(dbb.Z, ybpred)
    display(tab1)
    display(tab2)
    initial_stats1 = prediction_stats(dba.Y, zapred, mZApred)
    initial_stats2 = prediction_stats(dbb.Z, ybpred, mYBpred)

    alpha1, alpha2 = 1, 1
    G = ones(Float32, nA, nB)
    cost = Inf
    for _ in 1:iterations
        if reg > 0
            G .= PythonOT.mm_unbalanced(wa, wb, C, (r1, r2); reg, div = "kl")
        else
            G .= PythonOT.emd(wa, wb, C)
        end
        YB .= nB .* YA * G
        ZA .= nA .* ZB * G'
        train_model!(modelXYA, XYA, ZA; training...)
        train_model!(modelXZB, XZB, YB; training...)
        YBpred .= modelXZB(XZB)
        ZApred .= modelXYA(XYA)
        loss_y = alpha1 * loss_categorical(YA, YBpred)
        loss_z = alpha2 * loss_categorical(ZB, ZApred)
        fcost = loss_y .^ 2 .+ loss_z' .^ 2
        @show cost = sum(G .* fcost)
        C .= C0 .+ fcost
    end

    ybpred = Flux.onecold(YBpred)
    zapred = Flux.onecold(ZApred)
    tab1 = FreqTables.freqtable(dba.Y, zapred)
    tab2 = FreqTables.freqtable(dbb.Z, ybpred)
    display(tab1)
    display(tab2)
    # As in the original loop, these final matrices contain logits, not softmax probabilities.
    mZApred = vec(maximum(ZApred; dims = 1))
    mYBpred = vec(maximum(YBpred; dims = 1))
    stats1 = prediction_stats(dba.Y, zapred, mZApred)
    stats2 = rename!(prediction_stats(dbb.Z, ybpred, mYBpred), :Y => :Z)
    return (; tab1, tab2, stats1, stats2, initial_stats1, initial_stats2,
        YBpred, ZApred, ybpred, zapred, mZApred, mYBpred, cost)
end

between_results = run_between_categorical_loss()
display(between_results.stats1)
display(between_results.stats2)

