module ExperimentResultsArchive

using ZipArchives

const REQUIRED = Set([
    ["$(experiment)_$kind.csv"
        for experiment in (
            "sample_ratio_effect", "sample_size_effect", "covariates_link_effect",
            "covariates_shift_assumption", "conditional_distribution",
        ) for kind in ("continuous", "discrete")];
    "reference_methods_continuous.csv"; "best_reg_m_values_with_different_mb.csv"
])
const PARAMETERS = Set([
    "best_parameters_continuous.csv", "best_parameters_discrete.csv",
    "best_parameters_between_continuous.csv",
])
const MAX_BYTES = 100 * 1024 * 1024
const MAX_ENTRIES = 1000

function extract_results(archive_path, output; max_bytes = MAX_BYTES, max_entries = MAX_ENTRIES)
    (ispath(output) || islink(output)) &&
        throw(ArgumentError("Output directory must not exist: $output"))
    archive = ZipReader(read(archive_path))
    zip_nentries(archive) <= max_entries ||
        throw(ArgumentError("Archive exceeds $max_entries entries"))
    selected = Dict{String, Int}()
    total_size = 0
    for i in 1:zip_nentries(archive)
        name = zip_name(archive, i)
        if isempty(name) || occursin('\\', name) || startswith(name, "/") ||
                ".." in split(name, '/') || occursin(r"^[A-Za-z]:", name) || occursin('\0', name)
            throw(ArgumentError("Unsafe archive path: $(repr(name))"))
        end
        # ZipArchives 2.6 has no public accessor for Unix file-type attributes.
        filetype = (archive.entries[i].external_attrs >> 16) & 0o170000
        filetype in (0, 0o100000, 0o040000) ||
            throw(ArgumentError("Unsupported archive entry: $(repr(name))"))
        iszero(zip_general_purpose_bit_flag(archive, i) & 1) ||
            throw(ArgumentError("Encrypted archive entry: $(repr(name))"))
        zip_isdir(archive, i) && continue
        filename = last(split(name, '/'))
        filename in union(REQUIRED, PARAMETERS) ||
            throw(ArgumentError("Unexpected file in results archive: $(repr(name))"))
        haskey(selected, filename) &&
            throw(ArgumentError("Duplicate CSV filename: $filename"))
        size = zip_uncompressed_size(archive, i)
        size <= max_bytes - total_size ||
            throw(ArgumentError("Uncompressed results exceed $max_bytes bytes"))
        total_size += Int(size)
        selected[filename] = i
    end
    missing = setdiff(REQUIRED, keys(selected))
    isempty(missing) ||
        throw(ArgumentError("Missing required CSVs: $(join(sort!(collect(missing)), ", "))"))
    isempty(intersect(PARAMETERS, keys(selected))) &&
        throw(ArgumentError("At least one best_parameters CSV is required"))

    mktempdir(dirname(abspath(output))) do stage
        buffer = Vector{UInt8}(undef, 64 * 1024)
        for (filename, i) in selected
            expected_size = zip_uncompressed_size(archive, i)
            count = 0
            crc = UInt32(0)
            # Flatten validated basenames; never use archive paths as filesystem targets.
            open(joinpath(stage, filename), "w") do writer
                zip_openentry(archive, i) do reader
                    while !eof(reader)
                        n = readbytes!(reader, buffer, length(buffer))
                        count += n
                        count <= expected_size ||
                            throw(ArgumentError("Entry exceeds declared size: $filename"))
                        bytes = view(buffer, 1:n)
                        crc = zip_crc32(bytes, crc)
                        write(writer, bytes)
                    end
                end
            end
            count == expected_size ||
                throw(ArgumentError("Entry has incorrect size: $filename"))
            crc == zip_stored_crc32(archive, i) ||
                throw(ArgumentError("Entry has incorrect checksum: $filename"))
        end
        mv(stage, output)
    end
    return length(selected)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        length(ARGS) == 2 || throw(ArgumentError(
            "Usage: julia --project=docs/plotting docs/plotting/extract_results.jl ARCHIVE NEW_OUTPUT_DIR"
        ))
        count = ExperimentResultsArchive.extract_results(ARGS...)
        println("Extracted $count simulation CSVs to $(ARGS[2])")
    catch error
        error isa InterruptException && rethrow()
        print(stderr, "Results archive error: ")
        showerror(stderr, error)
        println(stderr)
        exit(1)
    end
end
