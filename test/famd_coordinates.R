script <- normalizePath("examples/famd_coordinates.R", mustWork = TRUE)
directory <- tempfile("famd-test-")
dir.create(directory)
input <- file.path(directory, "input.csv")
output <- file.path(directory, "coordinates.csv")
log <- file.path(directory, "output.log")
data <- data.frame(
    row_id = c("b3", "a1", "b1", "a3", "a2", "b2", "a4", "b4"),
    X1 = c(1, 3, 5, 2, 4, 6, 7, 8),
    X2 = c(0, 1, 0, 1, 0, 1, 0, 1),
    X3 = c(1, 1, 0, 0, 1, 1, 0, 0),
    X4 = c(8, 4, 7, 2, 5, 1, 6, 3),
    X5 = c(1, 2, 3, 4, 5, 3, 1, 2)
)
write.csv(data, input, row.names = FALSE)
invoke <- function(ncp = "3", out = output) {
    suppressWarnings(system2("Rscript", c(shQuote(script), shQuote(input),
                                          shQuote(out), ncp),
                             stdout = log, stderr = log))
}
stopifnot(invoke() == 0L)
coordinates <- read.csv(output, colClasses = c("character", "numeric", "numeric", "numeric"))
stopifnot(identical(names(coordinates), c("row_id", "Dim1", "Dim2", "Dim3")))
stopifnot(identical(coordinates$row_id, data$row_id))
stopifnot(all(is.finite(as.matrix(coordinates[, -1L]))))
reference_data <- data[, c("X1", "X2", "X3", "X4", "X5")]
reference_data[c("X2", "X3", "X5")] <- lapply(
    reference_data[c("X2", "X3", "X5")], function(x) factor(as.character(x))
)
reference <- FactoMineR::FAMD(reference_data, ncp = 3, graph = FALSE)$ind$coord
stopifnot(isTRUE(all.equal(as.matrix(dist(coordinates[, -1L])),
                           as.matrix(dist(reference)), tolerance = 1e-5)))
original <- readBin(output, "raw", n = file.info(output)$size)
stopifnot(invoke() != 0L)
stopifnot(identical(original, readBin(output, "raw", n = file.info(output)$size)))

invalid_output <- file.path(directory, "invalid.csv")
stopifnot(invoke("999", invalid_output) != 0L)
stopifnot(invoke("2.5", invalid_output) != 0L)
stopifnot(!file.exists(invalid_output))
constant <- data
constant$X2 <- 1
write.csv(constant, input, row.names = FALSE)
stopifnot(invoke("2", invalid_output) != 0L)
missing <- data
missing$X4[[1L]] <- NA
write.csv(missing, input, row.names = FALSE)
stopifnot(invoke("2", invalid_output) != 0L)
duplicate <- data
duplicate$row_id[[2L]] <- duplicate$row_id[[1L]]
write.csv(duplicate, input, row.names = FALSE)
stopifnot(invoke("2", invalid_output) != 0L)
extra <- data
extra$Y <- 1
write.csv(extra, input, row.names = FALSE)
stopifnot(invoke("2", invalid_output) != 0L)
stopifnot(!file.exists(invalid_output))
unlink(c(input, output, log))
unlink(directory)
cat("FAMD synthetic and invalid-input checks passed\n")
