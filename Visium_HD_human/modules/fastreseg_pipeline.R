# Shared Visium HD FastReSeg and HieraType steps. Sample references and label rules
# are explicit below; downstream outputs are written only to the companion runs/ tree.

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

assign_broad_type <- function(labels, sample) {
  labels <- as.character(labels)
  out <- rep("Other", length(labels))
  out[labels %in% c("Microglia", "macrophage", "monocyte", "dendritic", "neutrophil", "mast")] <- "Myeloid"
  out[labels %in% c("bcell", "plasma")] <- "B Cell/Plasma"
  out[labels %in% c("tcell", "NK", "nk")] <- "T/NK Cell"
  out[labels == "fibroblast"] <- "Fibroblast"
  out[labels %in% c("Vascular", "smooth_muscle")] <- "Vascular"
  out[labels %in% c("Endothelial", "endothelial")] <- "Endothelial"
  out[labels %in% c("Astrocyte", "Oligodendrocyte", "Neuron")] <- "CNS/Other"
  out[labels == "Ependymal"] <- if (sample == "KRAS13") "Cancer" else "Ependymal"
  out[labels == "epithelial"] <- switch(sample,
    KRAS13 = "Cancer", STK15 = "CNS/Other", PM15 = "Epithelial", PM17 = "epithelial")
  out
}

annotate_fastreseg <- function(sample, repo, output_dir, sample_run) {
  source(file.path(repo, "Visium_HD_human/modules/fastreseg_analysis_tools.R"),
         local = TRUE)
  config <- make_fastreseg_config(output_dir,
    export_dir = file.path(sample_run, "integrated_output"))
  seg <- readRDS(config$segres_path)
  all <- build_fastreseg_seurat(seg, project = paste0(sample, "_FastReseg"),
                               min.cells = 3, min.features = 20)
  all <- filter_fastreseg_cells(all, min_counts = 50)
  all <- run_scpearson_workflow(all, npcs = 50, dims = 1:30, resolution = 0.5,
    reduction_name = "pca_scpearson", graph_name = "nn_scpearson",
    umap_name = "umap_scpearson", cluster_column = "scpearson_clusters",
    reduction_key = "SCP_", umap_key = "UMAPSCP_", verbose = TRUE)

  malignant_labels <- switch(sample,
    KRAS13 = "Cancer cells", STK15 = "Cancer cells",
    PM15 = c("cancer", "Cancer cells"), PM17 = "cancer")
  all$fastreseg_cancer_class <- ifelse(all$updated_celltype %in% malignant_labels,
                                       "cancer", "noncancer")
  noncancer <- subset(all, subset = fastreseg_cancer_class == "noncancer")
  noncancer <- run_scpearson_workflow(noncancer, npcs = 50, dims = 1:30, resolution = 0.5,
    reduction_name = "pca_scpearson", graph_name = "nn_scpearson",
    umap_name = "umap_scpearson", cluster_column = "scpearson_clusters",
    reduction_key = "SCP_", umap_key = "UMAPSCP_", verbose = TRUE)

  level1 <- if (sample %in% c("PM15", "PM17")) HieraType::markerslist_l1 else
    c(HieraType::markerslist_neuro_l1, HieraType::markerslist_l1)
  class(level1) <- "markerslist"
  pipeline <- HieraType::make_pipeline(
    markerslists = list(l1 = level1, l2 = HieraType::markerslist_immune),
    priors = list(l2 = "l1"), priors_category = list(l2 = "immune"))
  counts <- spatial_assay_matrix(noncancer)
  counts <- methods::as(Matrix::t(counts), "dgCMatrix")
  adjacency <- methods::as(noncancer[["nn_scpearson"]], "dgCMatrix")
  result <- run_hieratype_pipeline_safe(pipeline = pipeline, counts_matrix = counts,
    totalcounts = noncancer$nCount_RNA, adjacency_matrix = adjacency, verbose = TRUE)
  level1_result <- result$post_probs$l1
  noncancer$hieratype_labels <- NA_character_
  noncancer@meta.data[level1_result$cell_ID, "hieratype_labels"] <- level1_result$celltype_granular
  all$hieratype_labels <- NA_character_
  all@meta.data[colnames(noncancer), "hieratype_labels"] <- noncancer$hieratype_labels
  all$final_annotation <- ifelse(all$fastreseg_cancer_class == "cancer",
    all$updated_celltype,
    ifelse(is.na(all$hieratype_labels), all$updated_celltype, all$hieratype_labels))
  all$assigned_cell_typing <- "Cancer"
  all$assigned_cell_typing[colnames(noncancer)] <- assign_broad_type(noncancer$hieratype_labels, sample)
  all <- Seurat::NormalizeData(all, normalization.method = "LogNormalize", scale.factor = 10000)
  print(sort(table(all$assigned_cell_typing), decreasing = TRUE))

  dir.create(sample_run, recursive = TRUE, showWarnings = FALSE)
  saveRDS(all, file.path(sample_run, "spatial_cells.rds"))
  export_spatial_cells(all, outdir = config$export_dir)
  invisible(all)
}

check_reannotation_packages <- function() {
  needed <- c("Seurat", "Matrix", "data.table", "dplyr", "ggplot2", "rhdf5", "FastReseg", "HieraType", "scPearsonPCA")
  missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) stop("Missing R packages: ", paste(missing, collapse = ", "))
  invisible(TRUE)
}

run_sample <- function(sample, inputs, run, repo) {
  check_reannotation_packages()
  sample_run <- file.path(run, sample)
  transcript <- file.path(sample_run, "visium_transcripts.csv")
  if (!file.exists(transcript)) stop("Run 02_Visium_HD_transcripts.ipynb first: ", transcript)
  suppressPackageStartupMessages(library(FastReseg))
  options(mc.cores = 1)
  set.seed(123)
  seg_output <- file.path(sample_run, "fastreseg")
  profiles <- reference_profiles(sample, inputs)
  run_fastreseg(sample, inputs, transcript, seg_output, profiles)
  annotate_fastreseg(sample, repo, seg_output, sample_run)
}
