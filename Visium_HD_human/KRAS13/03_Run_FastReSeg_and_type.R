#!/usr/bin/env Rscript
# The shared module loads the sample-matched single-cell reference, Visium HD
# cell counts, and the stage-02 transcript table before FastReSeg and HieraType.
args <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (!length(args)) stop("Run this file with Rscript.")
script_path <- normalizePath(sub("^--file=", "", args[[1]]))
repo <- normalizePath(file.path(dirname(script_path), "..", ".."))
INPUTS <- normalizePath(Sys.getenv("VISIUM_AFM_INPUTS", file.path(repo, "inputs")), mustWork = TRUE)
RUN <- file.path(repo, "runs")
if (startsWith(paste0(RUN, "/"), paste0(INPUTS, "/"))) stop("Outputs must be outside inputs.")
source(file.path(repo, "Visium_HD_human/modules/fastreseg_pipeline.R"))
if ("--check-packages" %in% commandArgs(trailingOnly = TRUE)) {
  check_reannotation_packages()
} else {
  run_sample("KRAS13", INPUTS, RUN, repo)
}
