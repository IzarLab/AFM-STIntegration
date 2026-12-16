#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6L) stop("Supply COUNTS GENES BARCODES OUTPUT FASTRESEG_RDS INCLUDE_NEURAL")
counts_path <- args[[1]]
genes_path <- args[[2]]
barcodes_path <- args[[3]]
annotations_path <- args[[4]]
fastreseg_path <- args[[5]]
include_neural <- identical(args[[6]], "TRUE")
set.seed(123)
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(HieraType)})
use_fastreseg_output <- nzchar(fastreseg_path)
if (use_fastreseg_output) {
  resegmented <- readRDS(fastreseg_path)
  counts <- as(resegmented$updated_perCellExprs, "dgCMatrix")
  coordinates <- as.data.frame(resegmented$updated_perCellDT)
  rownames(coordinates) <- coordinates$updated_cellID
  shared <- intersect(colnames(counts), rownames(coordinates))
  stopifnot(length(shared) > 0, all(c("x", "y", "updated_celltype") %in% colnames(coordinates)))
  counts <- counts[, shared, drop = FALSE]
  coordinates <- coordinates[shared, , drop = FALSE]
} else {
  counts <- as(Matrix::readMM(counts_path), "dgCMatrix")
  rownames(counts) <- make.unique(readLines(genes_path))
  colnames(counts) <- readLines(barcodes_path)
}
all_barcodes <- colnames(counts)
cancer_barcodes <- character()
if (use_fastreseg_output) {
  original_type <- trimws(tolower(as.character(coordinates$updated_celltype)))
  cancer_barcodes <- rownames(coordinates)[!is.na(original_type) & original_type %in% c("cancer", "cancer cells")]
}
noncancer_barcodes <- setdiff(all_barcodes, cancer_barcodes)
if (!length(noncancer_barcodes)) stop("No non-cancer cells remain for HieraType.")
spatial <- CreateSeuratObject(counts = counts[, noncancer_barcodes, drop = FALSE])
spatial <- NormalizeData(spatial, verbose = FALSE)
spatial <- FindVariableFeatures(spatial, nfeatures = 2000, verbose = FALSE)
spatial <- ScaleData(spatial, verbose = FALSE)
spatial <- RunPCA(spatial, npcs = 30, verbose = FALSE)
spatial <- FindNeighbors(spatial, dims = 1:20, graph.name = c("neighbors", "snn"), verbose = FALSE)
spatial <- FindClusters(spatial, graph.name = "snn", resolution = .5, verbose = FALSE)
spatial <- RunUMAP(spatial, dims = 1:20, reduction.name = "umap", verbose = FALSE)

# Remove absent or invariant marker genes before fitting HieraType.
cell_counts <- as(t(SeuratObject::LayerData(spatial, assay = "RNA", layer = "counts")), "dgCMatrix")
sums <- Matrix::colSums(cell_counts)
squares <- Matrix::colSums(cell_counts * cell_counts)
variable <- is.finite(squares) & (squares - sums^2 / nrow(cell_counts)) > 0
usable <- colnames(cell_counts)[variable]
filter_markers <- function(markers) {
  result <- list()
  for (name in names(markers)) {
    entry <- markers[[name]]
    entry$index_marker <- intersect(entry$index_marker, usable)
    entry$predictors <- unique(c(intersect(entry$predictors, usable), entry$index_marker))
    if (length(entry$index_marker) && length(entry$predictors)) result[[name]] <- entry
  }
  class(result) <- "markerslist"
  result
}
level1_models <- if (include_neural) c(HieraType::markerslist_neuro_l1, HieraType::markerslist_l1) else HieraType::markerslist_l1
level1 <- filter_markers(level1_models)
level2 <- filter_markers(HieraType::markerslist_immune)
pipeline <- HieraType::make_pipeline(markerslists = list(l1 = level1, l2 = level2),
                                     priors = list(l2 = "l1"), priors_category = list(l2 = "immune"))
result <- HieraType::run_pipeline(pipeline = pipeline, counts_matrix = cell_counts,
                                 adjacency_matrix = as(spatial[["neighbors"]], "dgCMatrix"),
                                 totalcounts = spatial$nCount_RNA)
labels <- result$post_probs$l1
annotations <- data.frame(barcode = all_barcodes, cluster = NA_character_, hieratype = NA_character_)
annotations$cluster[match(colnames(spatial), annotations$barcode)] <- as.character(Idents(spatial))
annotations$hieratype[match(labels$cell_ID, annotations$barcode)] <- labels$celltype_granular
annotations$hieratype[match(cancer_barcodes, annotations$barcode)] <- "Cancer"
if (use_fastreseg_output) {
  annotations$x <- coordinates[annotations$barcode, "x"]
  annotations$y <- coordinates[annotations$barcode, "y"]
}
print(table(annotations$hieratype, useNA = "ifany"))
write.csv(annotations, annotations_path, row.names = FALSE)
