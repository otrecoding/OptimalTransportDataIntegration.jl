#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
    stop("Usage: Rscript examples/famd_coordinates.R INPUT.csv OUTPUT.csv COMPONENTS")
}
if (!requireNamespace("FactoMineR", quietly = TRUE)) {
    stop("Install FactoMineR first: install.packages('FactoMineR')")
}
input <- args[[1L]]
output <- args[[2L]]
components <- suppressWarnings(as.numeric(args[[3L]]))
if (length(components) != 1L || !is.finite(components) ||
    components < 1 || components != floor(components)) {
    stop("COMPONENTS must be a positive integer")
}
if (!file.exists(input)) stop("Input file does not exist: ", input)
if (file.exists(output)) stop("Output file already exists: ", output)

data <- read.csv(input, check.names = FALSE, colClasses = "character",
                 na.strings = c("", "NA"))
expected <- c("row_id", "X1", "X2", "X3", "X4", "X5")
if (!identical(names(data), expected)) {
    stop("Input columns must be exactly: ", paste(expected, collapse = ", "))
}
if (nrow(data) < 2L) stop("At least two pooled rows are required")
if (anyNA(data) || any(!nzchar(as.matrix(data)))) stop("Missing values are not supported")
if (anyDuplicated(data$row_id)) stop("row_id values must be unique")

covariates <- data[, expected[-1L], drop = FALSE]
for (column in c("X1", "X4")) {
    values <- suppressWarnings(as.numeric(covariates[[column]]))
    if (any(!is.finite(values))) stop(column, " must contain finite numeric values")
    if (length(unique(values)) < 2L) stop(column, " must not be constant")
    covariates[[column]] <- values
}
for (column in c("X2", "X3", "X5")) {
    covariates[[column]] <- factor(covariates[[column]])
    if (nlevels(covariates[[column]]) < 2L) stop(column, " must have at least two levels")
}

active_dimensions <- 2L + sum(vapply(covariates[c("X2", "X3", "X5")],
                                    function(x) nlevels(x) - 1L, integer(1)))
max_components <- min(nrow(covariates) - 1L, active_dimensions)
if (components > max_components) {
    stop("COMPONENTS must be <= ", max_components,
         " (bounded by pooled rows and active dimensions)")
}
fit <- FactoMineR::FAMD(covariates, ncp = as.integer(components), graph = FALSE)
coordinates <- as.matrix(fit$ind$coord)
if (nrow(coordinates) != nrow(data) || ncol(coordinates) != components ||
    any(!is.finite(coordinates))) {
    stop("FAMD returned non-finite coordinates or unexpected dimensions")
}
colnames(coordinates) <- paste0("Dim", seq_len(ncol(coordinates)))
result <- data.frame(row_id = data$row_id, coordinates, check.names = FALSE)
write.csv(result, output, row.names = FALSE, quote = TRUE)
