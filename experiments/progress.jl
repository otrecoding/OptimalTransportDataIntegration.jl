using Printf

mutable struct ExperimentProgress
    label::String
    total::Int
    completed::Int
    last_reported::Int
    started::UInt64
    io::IO
end

function ExperimentProgress(label, total; io = stderr)
    total >= 0 || throw(ArgumentError("progress total must be nonnegative"))
    progress = ExperimentProgress(label, total, 0, 0, time_ns(), io)
    println(io, "$label: 0/$total completed (elapsed 0.0s)")
    flush(io)
    return progress
end

function advance!(progress::ExperimentProgress)
    progress.completed < progress.total || throw(ArgumentError("progress exceeds total"))
    progress.completed += 1
    interval = max(1, cld(progress.total, 20))
    if progress.completed == 1 || progress.completed == progress.total ||
            progress.completed - progress.last_reported >= interval
        elapsed = (time_ns() - progress.started) / 1e9
        @printf(progress.io, "%s: %d/%d completed (elapsed %.1fs)\n",
                progress.label, progress.completed, progress.total, elapsed)
        flush(progress.io)
        progress.last_reported = progress.completed
    end
    return nothing
end
