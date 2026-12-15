check_fastreseg_packages <- function() {
  needed <- c("data.table", "Seurat", "dplyr", "ggplot2", "Matrix")
  missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]

  if (length(missing) > 0) {
    stop(
      "Missing required packages: ",
      paste(missing, collapse = ", "),
      call. = FALSE
    )
  }

  invisible(TRUE)
}

make_fastreseg_config <- function(
  source_dir,
  export_dir = file.path(source_dir, "integrated_output"),
  segres_file = "1_each_segRes.rds",
  combined_file = "combined_updated_perCellDT_perCellExprs.rds",
  transcripts_file = "1_updated_transDF.csv"
) {
  source_dir <- normalizePath(source_dir, mustWork = TRUE)

  list(
    source_dir = source_dir,
    export_dir = export_dir,
    segres_path = file.path(source_dir, segres_file),
    combined_path = file.path(source_dir, combined_file),
    transcripts_path = file.path(source_dir, transcripts_file)
  )
}

build_fastreseg_seurat <- function(
  segRes,
  project = "FastReseg",
  min.cells = 3,
  min.features = 20
) {
  check_fastreseg_packages()

  counts_matrix <- segRes$updated_perCellExprs
  metadata <- as.data.frame(segRes$updated_perCellDT)

  if (!"updated_cellID" %in% colnames(metadata)) {
    stop("`updated_cellID` is missing from segRes$updated_perCellDT.", call. = FALSE)
  }

  rownames(metadata) <- metadata$updated_cellID
  shared_cells <- intersect(colnames(counts_matrix), rownames(metadata))

  if (length(shared_cells) == 0) {
    stop("No overlapping cell IDs between counts matrix and metadata.", call. = FALSE)
  }

  counts_matrix <- counts_matrix[, shared_cells, drop = FALSE]
  metadata <- metadata[shared_cells, , drop = FALSE]

  Seurat::CreateSeuratObject(
    counts = counts_matrix,
    project = project,
    meta.data = metadata,
    min.cells = min.cells,
    min.features = min.features
  )
}

filter_fastreseg_cells <- function(spatial_cells, min_counts = 50, count_column = "nCount_RNA") {
  if (!count_column %in% colnames(spatial_cells@meta.data)) {
    stop("Count column not found in metadata: ", count_column, call. = FALSE)
  }

  keep_cells <- rownames(spatial_cells@meta.data)[spatial_cells@meta.data[[count_column]] >= min_counts]
  spatial_cells[, keep_cells]
}

drop_zero_variance_genes <- function(counts_matrix, verbose = TRUE) {
  if (!inherits(counts_matrix, "dgCMatrix")) {
    counts_matrix <- methods::as(counts_matrix, "dgCMatrix")
  }

  ncells <- ncol(counts_matrix)
  if (ncells < 2) {
    stop("At least two cells are required to compute gene variance.", call. = FALSE)
  }

  row_totals <- Matrix::rowSums(counts_matrix)
  row_sq_totals <- Matrix::rowSums(counts_matrix^2)
  row_var <- (row_sq_totals - (row_totals^2 / ncells)) / (ncells - 1)
  keep_genes <- is.finite(row_var) & row_var > 0
  removed_genes <- rownames(counts_matrix)[!keep_genes]

  if (length(removed_genes) > 0 && isTRUE(verbose)) {
    message(
      "Dropping ",
      length(removed_genes),
      " zero-variance gene(s) before scPearsonPCA: ",
      paste(utils::head(removed_genes, 20), collapse = ", "),
      if (length(removed_genes) > 20) " ..." else ""
    )
  }

  list(
    counts = counts_matrix[keep_genes, , drop = FALSE],
    removed_genes = removed_genes
  )
}

spatial_assay_matrix <- function(spatial_cells, assay = "RNA", layer = "counts") {
  if (utils::packageVersion("SeuratObject") >= "5.0.0") {
    return(SeuratObject::LayerData(spatial_cells, assay = assay, layer = layer))
  }
  Seurat::GetAssayData(spatial_cells, assay = assay, slot = layer)
}

run_scpearson_workflow <- function(
  spatial_cells,
  npcs = 50,
  dims = 1:30,
  resolution = 0.5,
  reduction_name = "pca_scpearson",
  graph_name = "nn_scpearson",
  umap_name = "umap_scpearson",
  cluster_column = "scpearson_clusters",
  reduction_key = "SCP_",
  umap_key = "UMAPSCP_",
  verbose = TRUE
) {
  check_fastreseg_packages()

  if (!requireNamespace("scPearsonPCA", quietly = TRUE)) {
    stop("Missing required package: scPearsonPCA", call. = FALSE)
  }

  counts <- spatial_assay_matrix(spatial_cells)
  filtered_counts <- drop_zero_variance_genes(counts, verbose = verbose)
  if (nrow(filtered_counts$counts) == 0) {
    stop("No genes with non-zero variance remain for scPearsonPCA.", call. = FALSE)
  }

  scpearson_result <- scPearsonPCA::sparse_quasipoisson_pca_seurat(
    x = filtered_counts$counts,
    totalcounts = spatial_cells$nCount_RNA,
    npcs = npcs,
    verbose = verbose,
    reduction.key = reduction_key
  )

  if (inherits(scpearson_result, "DimReduc")) {
    spatial_cells[[reduction_name]] <- scpearson_result
  } else if (is.list(scpearson_result) && "reduction.data" %in% names(scpearson_result)) {
    spatial_cells[[reduction_name]] <- scpearson_result[["reduction.data"]]
    spatial_cells@misc[[paste0(reduction_name, "_details")]] <- scpearson_result[setdiff(names(scpearson_result), "reduction.data")]
  } else {
    stop(
      "Unexpected return value from scPearsonPCA::sparse_quasipoisson_pca_seurat().",
      call. = FALSE
    )
  }

  if (length(filtered_counts$removed_genes) > 0) {
    spatial_cells@misc[[paste0(reduction_name, "_zero_variance_genes")]] <- filtered_counts$removed_genes
  }

  spatial_cells <- Seurat::FindNeighbors(
    spatial_cells,
    reduction = reduction_name,
    dims = dims,
    graph.name = graph_name,
    verbose = FALSE
  )

  spatial_cells <- Seurat::FindClusters(
    spatial_cells,
    graph.name = graph_name,
    resolution = resolution,
    verbose = FALSE
  )
  spatial_cells[[cluster_column]] <- spatial_cells$seurat_clusters

  spatial_cells <- Seurat::RunUMAP(
    spatial_cells,
    reduction = reduction_name,
    dims = dims,
    reduction.name = umap_name,
    reduction.key = umap_key,
    verbose = FALSE
  )

  spatial_cells
}

summarize_sparse_column_variance <- function(counts_matrix) {
  if (!inherits(counts_matrix, "dgCMatrix")) {
    counts_matrix <- methods::as(counts_matrix, "dgCMatrix")
  }

  n <- nrow(counts_matrix)
  if (n < 2) {
    return(stats::setNames(rep(0, ncol(counts_matrix)), colnames(counts_matrix)))
  }

  col_totals <- Matrix::colSums(counts_matrix)
  col_sq_totals <- Matrix::colSums(counts_matrix * counts_matrix)
  col_var <- (col_sq_totals - (col_totals^2 / n)) / (n - 1)
  stats::setNames(as.numeric(col_var), colnames(counts_matrix))
}

sanitize_hieratype_markerslist <- function(
  markerslist,
  counts_matrix,
  totalcounts = NULL,
  verbose = TRUE
) {
  stopifnot(inherits(markerslist, "markerslist"))

  if (!inherits(counts_matrix, "dgCMatrix")) {
    counts_matrix <- methods::as(counts_matrix, "dgCMatrix")
  }

  if (is.null(colnames(counts_matrix))) {
    stop("`counts_matrix` must have gene names in `colnames()`.", call. = FALSE)
  }

  rna_genes <- grep("_protein$", colnames(counts_matrix), value = TRUE, invert = TRUE)
  if (length(rna_genes) == 0) {
    stop("No RNA genes were found in `counts_matrix`.", call. = FALSE)
  }

  if (is.null(totalcounts)) {
    totalcounts <- Matrix::rowSums(counts_matrix[, rna_genes, drop = FALSE])
  }

  if (!is.null(names(totalcounts)) && !is.null(rownames(counts_matrix))) {
    totalcounts <- totalcounts[rownames(counts_matrix)]
  }

  gene_wise_frequency <- Matrix::colSums(counts_matrix)
  gene_wise_frequency <- gene_wise_frequency / sum(gene_wise_frequency)
  gene_var <- summarize_sparse_column_variance(counts_matrix)
  gene_var_ok <- stats::setNames(is.finite(gene_var) & gene_var > 0, names(gene_var))

  sanitized <- list()
  report <- list()

  for (ctclass in names(markerslist)) {
    entry <- markerslist[[ctclass]]
    original_index <- unique(entry$index_marker)
    original_predictors <- unique(entry$predictors)
    present_index <- original_index[original_index %in% colnames(counts_matrix)]

    kept_predictors <- original_predictors[
      original_predictors %in% colnames(counts_matrix) &
        gene_var_ok[original_predictors]
    ]

    kept_index <- present_index[
      vapply(present_index, function(gene) {
        yresp <- as.numeric(counts_matrix[, gene])

        if (!grepl("_protein$", gene)) {
          muhat <- gene_wise_frequency[[gene]] * totalcounts
          yresp <- (yresp - muhat) / sqrt(pmax(muhat, .Machine$double.eps))
        }

        stats::sd(yresp, na.rm = TRUE) > 0
      }, logical(1))
    ]

    kept_predictors <- unique(c(kept_predictors, kept_index))

    if (length(kept_index) > 0 && length(kept_predictors) > 0) {
      entry$index_marker <- kept_index
      entry$predictors <- kept_predictors
      sanitized[[ctclass]] <- entry
    }

    report[[ctclass]] <- list(
      original_index_markers = original_index,
      kept_index_markers = kept_index,
      dropped_index_markers = setdiff(original_index, kept_index),
      original_predictors = original_predictors,
      kept_predictors = kept_predictors,
      dropped_predictors = setdiff(original_predictors, kept_predictors),
      dropped_celltype = !(ctclass %in% names(sanitized))
    )

    if (isTRUE(verbose)) {
      dropped_index_n <- length(report[[ctclass]]$dropped_index_markers)
      dropped_predictor_n <- length(report[[ctclass]]$dropped_predictors)

      if (report[[ctclass]]$dropped_celltype) {
        message(
          "Dropping HieraType cell class `", ctclass,
          "` because no usable index markers or predictors remain after filtering."
        )
      } else if (dropped_index_n > 0 || dropped_predictor_n > 0) {
        message(
          "Filtered HieraType markers for `", ctclass, "`: kept ",
          length(kept_index), "/", length(original_index), " index markers and ",
          length(kept_predictors), "/", length(original_predictors), " predictors."
        )
      }
    }
  }

  class(sanitized) <- "markerslist"
  attr(sanitized, "sanitize_report") <- report
  sanitized
}

sanitize_hieratype_pipeline <- function(
  pipeline,
  counts_matrix,
  totalcounts = NULL,
  verbose = TRUE
) {
  if (is.null(pipeline$markerslists) || length(pipeline$markerslists) == 0) {
    stop("`pipeline$markerslists` is empty.", call. = FALSE)
  }

  sanitized_pipeline <- pipeline
  sanitized_pipeline$markerslists <- lapply(
    pipeline$markerslists,
    sanitize_hieratype_markerslist,
    counts_matrix = counts_matrix,
    totalcounts = totalcounts,
    verbose = verbose
  )

  keep_levels <- names(sanitized_pipeline$markerslists)[
    vapply(sanitized_pipeline$markerslists, length, integer(1)) > 0
  ]
  sanitized_pipeline$markerslists <- sanitized_pipeline$markerslists[keep_levels]

  if (length(keep_levels) == 0) {
    stop("No HieraType marker levels remain after filtering.", call. = FALSE)
  }

  if (!is.null(sanitized_pipeline$priors)) {
    keep_prior <- names(sanitized_pipeline$priors) %in% keep_levels &
      unname(sanitized_pipeline$priors) %in% keep_levels
    sanitized_pipeline$priors <- sanitized_pipeline$priors[keep_prior]
  }

  if (!is.null(sanitized_pipeline$priors_category)) {
    sanitized_pipeline$priors_category <- sanitized_pipeline$priors_category[
      names(sanitized_pipeline$priors_category) %in% keep_levels
    ]
  }

  attr(sanitized_pipeline, "sanitize_report") <- lapply(
    sanitized_pipeline$markerslists,
    attr,
    which = "sanitize_report",
    exact = TRUE
  )

  sanitized_pipeline
}

run_hieratype_pipeline_safe <- function(
  pipeline,
  counts_matrix,
  adjacency_matrix = NULL,
  totalcounts = NULL,
  verbose = TRUE,
  ...
) {
  if (!requireNamespace("HieraType", quietly = TRUE)) {
    stop("Missing required package: HieraType", call. = FALSE)
  }

  if (!inherits(counts_matrix, "dgCMatrix")) {
    counts_matrix <- methods::as(counts_matrix, "dgCMatrix")
  }

  if (!is.null(adjacency_matrix) && !inherits(adjacency_matrix, "dgCMatrix")) {
    adjacency_matrix <- methods::as(adjacency_matrix, "dgCMatrix")
  }

  sanitized_pipeline <- sanitize_hieratype_pipeline(
    pipeline = pipeline,
    counts_matrix = counts_matrix,
    totalcounts = totalcounts,
    verbose = verbose
  )

  res <- tryCatch(
    HieraType::run_pipeline(
      pipeline = sanitized_pipeline,
      counts_matrix = counts_matrix,
      adjacency_matrix = adjacency_matrix,
      totalcounts = totalcounts,
      ...
    ),
    error = function(e) {
      stop(
        "HieraType::run_pipeline failed after marker filtering: ",
        conditionMessage(e),
        call. = FALSE
      )
    }
  )

  res$sanitized_pipeline <- sanitized_pipeline
  res$sanitized_pipeline_report <- attr(sanitized_pipeline, "sanitize_report", exact = TRUE)
  res
}

export_spatial_cells <- function(spatial_cells, outdir, assay = "RNA") {
  check_fastreseg_packages()

  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

  counts <- spatial_assay_matrix(spatial_cells, assay = assay)
  metadata <- spatial_cells@meta.data[colnames(counts), , drop = FALSE]

  Matrix::writeMM(counts, file = file.path(outdir, "counts.mtx"))

  write.table(
    data.frame(gene = rownames(counts)),
    file = file.path(outdir, "genes.tsv"),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE,
    col.names = FALSE
  )

  write.table(
    data.frame(barcode = colnames(counts)),
    file = file.path(outdir, "barcodes.tsv"),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE,
    col.names = FALSE
  )

  utils::write.csv(metadata, file = file.path(outdir, "spatial_cell_annotations.csv"), row.names = TRUE)

  invisible(normalizePath(outdir, mustWork = TRUE))
}
