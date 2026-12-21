using Test
using OptimalTransportDataIntegration

if !isdefined(@__MODULE__, :evaluate_continuous_between_candidates)
    include(joinpath(@__DIR__, "..", "experiments", "best_parameters.jl"))
end
if !isdefined(@__MODULE__, :tune_alpha_weights)
    include(joinpath(@__DIR__, "..", "experiments", "tune_alpha_weights.jl"))
end

@testset "Experiment progress" begin
    io = IOBuffer()
    progress = ExperimentProgress("Example", 50; io)
    for _ in 1:50
        advance!(progress)
    end

    @testset "Experiment worker allocation" begin
        @test experiment_default_workers(; env = Dict{String, String}(), cpu_threads = 6, master_threads = 1) == 4
        @test experiment_default_workers(;
            env = Dict("SLURM_CPUS_PER_TASK" => "2"), cpu_threads = 6, master_threads = 1
        ) == 1
        @test experiment_default_workers(; env = Dict{String, String}(), cpu_threads = 96, master_threads = 1) == 4
        @test experiment_default_workers(;
            env = Dict("SLURM_CPUS_PER_TASK" => "4"), cpu_threads = 96, master_threads = 1
        ) == 3
        @test experiment_default_workers(;
            env = Dict("SLURM_CPUS_PER_TASK" => "1"), cpu_threads = 96, master_threads = 1
        ) == 0
        @test experiment_default_workers(;
            env = Dict("SLURM_CPUS_PER_TASK" => "8", "OTDI_WORKER_THREADS" => "2"),
            cpu_threads = 96, master_threads = 1,
        ) == 3
        @test experiment_default_workers(;
            env = Dict("SLURM_CPUS_PER_TASK" => "8", "OPENBLAS_NUM_THREADS" => "4"),
            cpu_threads = 96, master_threads = 1,
        ) == 1
        @test_throws ArgumentError experiment_worker_threads(; env = Dict("OTDI_WORKER_THREADS" => "0"))
        @test_throws ArgumentError experiment_default_workers(;
            env = Dict("SLURM_CPUS_PER_TASK" => "invalid"), cpu_threads = 96, master_threads = 1
        )
        worker = only(addprocs(1; exeflags = `--threads=1`, env = experiment_worker_environment(; env = Dict{String, String}())))
        try
            configuration = remotecall_fetch(Core.eval, worker, Main, quote
                using LinearAlgebra
                (Threads.nthreads(), BLAS.get_num_threads(), ENV["OPENBLAS_NUM_THREADS"],
                 ENV["MKL_NUM_THREADS"], ENV["OMP_NUM_THREADS"])
            end)
            @test configuration == (1, 1, "1", "1", "1")
        finally
            rmprocs(worker)
        end
    end
    lines = split(chomp(String(take!(io))), '\n')
    @test startswith(first(lines), "Example: 0/50 completed")
    @test startswith(last(lines), "Example: 50/50 completed")
    @test length(lines) <= 22
    @test all(occursin("elapsed", line) for line in lines)
    @test_throws ArgumentError advance!(progress)

    params = DataParameters(nA = 24, nB = 24)
    options = (
        params = params, nsimulations = 1, validation_seed = 314159,
        alpha1_grid = [0.0], alpha2_grid = [0.0], deltas = [0.0],
        iterations = 2, epochs = 1, batchsize = 24,
    )
    sequential_io, parallel_io = IOBuffer(), IOBuffer()
    sequential = tune_alpha_weights(; options..., workers = 0, progress_io = sequential_io)
    parallel = tune_alpha_weights(; options..., workers = 2, progress_io = parallel_io)
    @test sequential == parallel
    for output in (String(take!(sequential_io)), String(take!(parallel_io)))
        @test occursin("Alpha tuning candidates: 0/2 completed", output)
        @test occursin("Alpha tuning candidates: 2/2 completed", output)
        @test length(split(chomp(output), '\n')) == 3
    end

    data = prepare_continuous_search_data(params, 1, 1; seed = 100)
    jobs = reshape(
        [(1, 0.001, 0.01, resolved_experiment_alpha_weights(1), 100),
         (1, 0.01, 0.05, resolved_experiment_alpha_weights(1), 100)], 2, 1, 1
    )
    settings = (iterations = 1, epochs = 1, batchsize = 24)
    sequential_io, parallel_io = IOBuffer(), IOBuffer()
    sequential = evaluate_continuous_between_candidates(
        jobs, Dict(1 => data); workers = 0, method_settings = settings, progress_io = sequential_io
    )
    parallel = evaluate_continuous_between_candidates(
        jobs, Dict(1 => data); workers = 2, method_settings = settings, progress_io = parallel_io
    )
    @test sequential == parallel
    @test size(parallel) == size(jobs)
    for output in (String(take!(sequential_io)), String(take!(parallel_io)))
        @test occursin("Continuous between-parameter candidates: 0/2 completed", output)
        @test occursin("Continuous between-parameter candidates: 2/2 completed", output)
        @test length(split(chomp(output), '\n')) == 3
    end
end
