using LinearAlgebra

function experiment_positive_env(name, default; env = ENV)
    haskey(env, name) || return default
    value = tryparse(Int, env[name])
    value !== nothing && value > 0 ||
        throw(ArgumentError("$name must be a positive integer"))
    return value
end

function experiment_worker_threads(; env = ENV)
    return experiment_positive_env("OTDI_WORKER_THREADS", 1; env)
end

function experiment_default_workers(;
        env = ENV, cpu_threads = Sys.CPU_THREADS,
        master_threads = max(Threads.nthreads(), BLAS.get_num_threads()),
    )
    allocated = min(cpu_threads, experiment_positive_env("SLURM_CPUS_PER_TASK", cpu_threads; env))
    per_worker = maximum((
        experiment_worker_threads(; env),
        experiment_positive_env("OPENBLAS_NUM_THREADS", 1; env),
        experiment_positive_env("MKL_NUM_THREADS", 1; env),
        experiment_positive_env("OMP_NUM_THREADS", 1; env),
    ))
    return min(4, max(0, allocated - master_threads) ÷ per_worker)
end

function experiment_worker_environment(; env = ENV)
    return [
        name => get(env, name, "1")
            for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    ]
end
