using DataFrames
using Distances
using Flux
using OptimalTransportDataIntegration
using PythonOT
using Random
using Test

@testset "Probability-output predictor methods" begin
    nA, nB = 7, 9
    data = DataFrame(
        database = vcat(fill(1, nA), fill(2, nB)),
        X1 = vcat(
            collect(range(-1.3, 1.1; length = nA)),
            collect(range(-1.1, 1.4; length = nB))
        ),
        X2 = vcat(
            collect(range(0.1, 0.9; length = nA)),
            collect(range(0.15, 1.0; length = nB))
        ),
        Y = repeat([1, 2, 3, 4], outer = 4),
        Z = repeat([1, 2, 3, 1], outer = 4),
    )
    dba = data[1:nA, :]
    dbb = data[(nA + 1):end, :]
    XA = permutedims(Float32.(Matrix(dba[:, [:X1, :X2]])))
    XB = permutedims(Float32.(Matrix(dbb[:, [:X1, :X2]])))
    YA = Flux.onehotbatch(dba.Y, 1:4)
    ZB = Flux.onehotbatch(dbb.Z, 1:3)
    C0 = pairwise(SqEuclidean(), XA, XB; dims = 2)
    C0 ./= maximum(C0)
    for (solver, variant) in (
                (OptimalTransportDataIntegration.joint_ot_between_bases_without_outcomes, :without),
                (OptimalTransportDataIntegration.joint_ot_between_bases_da_outcomes_with_predictors, :da),
                (OptimalTransportDataIntegration.joint_ot_between_bases_with_predictors, :joint),
                (OptimalTransportDataIntegration.joint_ot_between_bases_da_covariables, :covariables),
                (OptimalTransportDataIntegration.joint_ot_between_bases_jdot, :jdot),
            ), reg in (0.0, 0.1)
        wa, wb = fill(1.0f0 / nA, nA), fill(1.0f0 / nB, nB)
        G = reg == 0 ? PythonOT.emd(wa, wb, C0) :
            PythonOT.mm_unbalanced(wa, wb, C0, (0.4, 0.6); reg, div = "kl")
        YBt = Float32.(nB .* YA * G)
        ZAt = Float32.(nA .* ZB * G')
        if reg > 0
            @test any(abs.(vec(sum(YBt; dims = 1)) .- 1) .> 1.0e-4)
            @test any(abs.(vec(sum(ZAt; dims = 1)) .- 1) .> 1.0e-4)
        end
        options = (
            iterations = 1, epochs = 5, batchsize = 32, learning_rate = 0.05,
            reg = reg, reg_m1 = 0.4, reg_m2 = 0.6,
        )
        Random.seed!(7742)
        logger = Test.TestLogger()
        predictions = Base.CoreLogging.with_logger(logger) do
            if variant == :joint
                solver(data; options..., return_probabilities = true)
            elseif variant == :covariables
                solver(
                    data; epochs = options.epochs, batchsize = options.batchsize,
                    learning_rate = options.learning_rate, reg, reg_m1 = 0.4, reg_m2 = 0.6,
                )
            else
                solver(data; options...)
            end
        end

        Random.seed!(7742)
        # Reference models expose logits; softmax is applied explicitly here.
        if variant == :without
            model_z = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 3))
            model_y = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 4))
            training = ((model_z, XA, ZAt), (model_y, XB, YBt))
            x_z, x_y = XA, XB
        elseif variant in (:da, :jdot)
            model_y = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 4))
            model_z = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 3))
            training = ((model_y, XB, YBt), (model_z, XA, ZAt))
            x_z, x_y = XA, XB
        elseif variant == :joint
            model_z = Flux.Chain(Flux.Dense(6, 10), Flux.Dense(10, 3))
            model_y = Flux.Chain(Flux.Dense(5, 10), Flux.Dense(10, 4))
            x_z, x_y = vcat(XA, YA), vcat(XB, ZB)
            training = ((model_z, x_z, ZAt), (model_y, x_y, YBt))
        else
            model_y = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 4))
            model_z = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 3))
            XAt = Float32.(nA .* XB * G')
            XBt = Float32.(nB .* XA * G)
            training = ((model_y, XAt, YA), (model_z, XBt, ZB))
            x_z, x_y = XA, XB
        end
        for (model, x, target) in training
            loader = Flux.DataLoader((x, target); batchsize = options.batchsize, shuffle = true)
            optimizer = Flux.setup(Flux.Adam(options.learning_rate), model)
            for _ in 1:options.epochs, (batch_x, batch_y) in loader
                grads = Flux.gradient(model) do m
                    Flux.logitcrossentropy(m(batch_x), batch_y)
                end
                Flux.update!(optimizer, model, grads[1])
            end
        end
        prob_y = Flux.softmax(model_y(x_y))
        prob_z = Flux.softmax(model_z(x_z))
        @test size(prob_y) == (4, nB)
        @test size(prob_z) == (3, nA)
        @test all(isfinite, prob_y) && all(isfinite, prob_z)
        @test vec(sum(prob_y; dims = 1)) ≈ ones(nB)
        @test vec(sum(prob_z; dims = 1)) ≈ ones(nA)
        if variant == :joint
            @test predictions.prediction_yb == Flux.onecold(prob_y)
            @test predictions.prediction_za == Flux.onecold(prob_z)
            @test predictions.probabilities_yb ≈ permutedims(prob_y)
            @test predictions.probabilities_za ≈ permutedims(prob_z)
        else
            @test predictions == (Flux.onecold(prob_y), Flux.onecold(prob_z))
        end

        if variant in (:without, :joint, :jdot)
            loss_y = -(Float32.(YA)' * Flux.logsoftmax(model_y(x_y); dims = 1)) / 4
            loss_z = -(Float32.(ZB)' * Flux.logsoftmax(model_z(x_z); dims = 1)) / 3
            fcost = variant == :joint ? loss_y .^ 2 .+ loss_z' .^ 2 :
                variant == :jdot ? 2 .* C0 .+ loss_y .+ loss_z' : loss_y .+ loss_z'
            expected_cost = sum(G .* fcost)
            record = only(filter(r -> startswith(r.message, "Delta:"), logger.logs))
            observed_cost = parse(Float64, split(record.message)[4])
            @test observed_cost ≈ expected_cost rtol = 1.0e-5
        end

    end
end

@testset "Extreme-logit transport costs and returned probabilities" begin
    data = DataFrame(
        database = [1, 1, 1, 2, 2, 2],
        X1 = Float32[10000, 20000, 30000, -10000, -20000, -30000],
        X2 = Float32[5000, -5000, 12000, -7000, 11000, -12000],
        Y = [1, 2, 3, 1, 2, 3],
        Z = [1, 2, 3, 1, 2, 3],
    )
    XA = permutedims(Matrix(data[1:3, [:X1, :X2]]))
    XB = permutedims(Matrix(data[4:6, [:X1, :X2]]))
    YA = Flux.onehotbatch(data.Y[1:3], 1:4)
    ZB = Flux.onehotbatch(data.Z[4:6], 1:3)
    C0 = pairwise(SqEuclidean(), XA, XB; dims = 2)
    C0 ./= maximum(C0)
    G = PythonOT.emd(fill(1.0f0 / 3, 3), fill(1.0f0 / 3, 3), C0)

    for (solver, with_outcomes) in (
            (OptimalTransportDataIntegration.joint_ot_between_bases_with_predictors, true),
            (OptimalTransportDataIntegration.joint_ot_between_bases_without_outcomes, false),
        )
        Random.seed!(2486)
        logger = Test.TestLogger()
        predictions = Base.CoreLogging.with_logger(logger) do
            if with_outcomes
                solver(data; iterations = 1, epochs = 0, return_probabilities = true)
            else
                solver(data; iterations = 1, epochs = 0)
            end
        end

        Random.seed!(2486)
        if with_outcomes
            model_z = Flux.Chain(Flux.Dense(6, 10), Flux.Dense(10, 3))
            model_y = Flux.Chain(Flux.Dense(5, 10), Flux.Dense(10, 4))
            logits_z = model_z(vcat(XA, YA))
            logits_y = model_y(vcat(XB, ZB))
        else
            model_z = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 3))
            model_y = Flux.Chain(Flux.Dense(2, 10), Flux.Dense(10, 4))
            logits_z = model_z(XA)
            logits_y = model_y(XB)
        end
        logp_y = Flux.logsoftmax(logits_y; dims = 1)
        logp_z = Flux.logsoftmax(logits_z; dims = 1)
        @test minimum(logp_y) < -100
        @test minimum(logp_z) < -100
        loss_y = -(Float32.(YA)' * logp_y) / 4
        loss_z = -(Float32.(ZB)' * logp_z) / 3
        fcost = with_outcomes ? loss_y .^ 2 .+ loss_z' .^ 2 : loss_y .+ loss_z'
        expected_cost = sum(G .* fcost)
        record = only(filter(r -> startswith(r.message, "Delta:"), logger.logs))
        observed_cost = parse(Float64, split(record.message)[4])
        @test isfinite(observed_cost)
        @test observed_cost ≈ expected_cost rtol = 1.0e-5
        if with_outcomes
            @test predictions.probabilities_yb ≈ permutedims(Flux.softmax(logits_y; dims = 1))
            @test predictions.probabilities_za ≈ permutedims(Flux.softmax(logits_z; dims = 1))
            @test vec(sum(predictions.probabilities_yb; dims = 2)) ≈ ones(3)
            @test vec(sum(predictions.probabilities_za; dims = 2)) ≈ ones(3)
            @test predictions.prediction_yb == Flux.onecold(logits_y)
            @test predictions.prediction_za == Flux.onecold(logits_z)
            Random.seed!(2486)
            initial = solver(data; iterations = 0, return_probabilities = true)
            @test initial.probabilities_yb ≈ predictions.probabilities_yb
            @test initial.probabilities_za ≈ predictions.probabilities_za
        else
            @test predictions == (Flux.onecold(logits_y), Flux.onecold(logits_z))
        end
    end
end
