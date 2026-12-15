#!/usr/bin/env Rscript
# Rscript FastReSeg_reference.R SAMPLE INPUTS_DIR TRANSCRIPT_CSV OUTPUT_DIR
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) stop("Supply SAMPLE INPUTS_DIR TRANSCRIPT_CSV OUTPUT_DIR")

clean_gene_names <- function(x, sample) {
  x <- trimws(as.character(x))
  if (sample == "STK15") {
    ensembl <- grepl("^ENS[A-Z0-9]+\\.[0-9]+$", x)
    x[ensembl] <- sub("\\.[0-9]+$", "", x[ensembl])
  } else {
    x <- sub("\\..*$", "", x)
  }
  x
}

reference_profiles <- function(sample, inputs) {
  path <- file.path(inputs, sample, "reference.h5")
  shape <- as.integer(rhdf5::h5read(path, "counts/shape"))
  features <- as.character(rhdf5::h5read(path, "features"))
  barcodes <- as.character(rhdf5::h5read(path, "barcodes"))
  labels <- as.character(rhdf5::h5read(path, "cell_type"))
  if (length(shape) != 2L || length(features) != shape[1] ||
      length(barcodes) != shape[2] || length(labels) != shape[2] ||
      anyDuplicated(barcodes) || anyNA(labels) || any(!nzchar(labels))) {
    stop("Invalid single-cell reference: ", path)
  }
  counts <- Matrix::sparseMatrix(
    i = as.integer(rhdf5::h5read(path, "counts/indices")) + 1L,
    p = as.integer(rhdf5::h5read(path, "counts/indptr")),
    x = as.numeric(rhdf5::h5read(path, "counts/data")),
    dims = shape, dimnames = list(clean_gene_names(features, sample), barcodes))
  classes <- sort(unique(labels))
  profiles <- vapply(classes, function(label)
    Matrix::rowMeans(counts[, labels == label, drop = FALSE]), numeric(nrow(counts)))
  rownames(profiles) <- rownames(counts)
  colnames(profiles) <- classes
  message(sample, ": ", ncol(counts), " reference cells; ", ncol(profiles), " reference classes")
  profiles
}

run_fastreseg <- function(sample, root, transcript_path, output_dir, profiles) {
  counts <- Seurat::Read10X_h5(file.path(root, sample, "spaceranger",
                                           "segmented_outputs/filtered_feature_cell_matrix.h5"))
  rownames(counts) <- clean_gene_names(rownames(counts), sample)
  controls <- grep("^(NegControl|Negative|SystemControl|Blank|Unassigned|Deprecated)",
                   rownames(counts), ignore.case = TRUE, value = TRUE)
  if (length(controls)) counts <- counts[setdiff(rownames(counts), controls), , drop = FALSE]
  common <- intersect(rownames(profiles), rownames(counts))
  if (length(common) < 50) stop("Fewer than 50 shared reference/spatial genes")
  profiles <- profiles[common, , drop = FALSE]
  counts <- counts[common, , drop = FALSE]

  spatial <- Seurat::CreateSeuratObject(counts = counts)
  spatial <- Seurat::NormalizeData(spatial, verbose = FALSE)
  spatial <- Seurat::FindVariableFeatures(spatial, selection.method = "vst", nfeatures = 2000, verbose = FALSE)
  spatial <- Seurat::ScaleData(spatial, verbose = FALSE)
  spatial <- Seurat::RunPCA(spatial, verbose = FALSE)
  spatial <- Seurat::FindNeighbors(spatial, dims = 1:20, verbose = FALSE)
  spatial <- Seurat::FindClusters(spatial, resolution = 0.5, verbose = FALSE)
  clusters <- as.character(Seurat::Idents(spatial))
  names(clusters) <- paste0("c_1_1_", colnames(spatial))
  cells_by_gene <- Matrix::t(counts)
  rownames(cells_by_gene) <- paste0("c_1_1_", rownames(cells_by_gene))
  matched <- intersect(rownames(cells_by_gene), names(clusters))
  cells_by_gene <- cells_by_gene[matched, , drop = FALSE]
  clusters <- clusters[matched]
  if (!identical(rownames(cells_by_gene), names(clusters))) stop("FastReSeg cell IDs do not align")
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  transcript_info <- data.frame(file_path = transcript_path, slide = 1, fov = 1,
                                stage_X = 0, stage_Y = 0, stringsAsFactors = FALSE)
  fastReseg_full_pipeline(
    counts = cells_by_gene, clust = clusters, refProfiles = profiles,
    cellular_distance_cutoff = 50, transcript_df = NULL,
    transDF_fileInfo = transcript_info, filepath_coln = "file_path",
    prefix_colns = c("slide", "fov"), fovOffset_colns = c("stage_Y", "stage_X"),
    pixel_size = 1, zstep_size = 1, transID_coln = "UMI_transID",
    transGene_coln = "target", cellID_coln = "CellId",
    spatLocs_colns = c("x", "y"), extracellular_cellID = c("0"),
    flagCell_lrtest_cutoff = 2, svmClass_score_cutoff = -1,
    path_to_output = output_dir)
  invisible(output_dir)
}

suppressPackageStartupMessages(library(FastReseg))

options(mc.cores = 1)
set.seed(123)
profiles <- reference_profiles(args[[1]], args[[2]])
run_fastreseg(args[[1]], args[[2]], args[[3]], args[[4]], profiles)
