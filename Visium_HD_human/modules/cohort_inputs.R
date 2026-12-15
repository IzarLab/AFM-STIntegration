load_sample_mechanics <- function(run, sample) {
  folder <- file.path(run, sample)
  path <- file.path(folder, "cell_mechanics.csv")
  if (!file.exists(path)) stop("Run stage 04 for ", sample, ": ", path)
  mechanics <- read.csv(path)
  if (anyNA(mechanics$barcode) || anyDuplicated(mechanics$barcode)) {
    stop("Invalid cell mechanics barcodes for ", sample)
  }
  mechanics
}

load_typed_afm_cells <- function(run, sample) {
  path <- file.path(run, sample, "spatial_cells.rds")
  if (!file.exists(path)) stop("Run stage 03 for ", sample, ": ", path)
  obj <- readRDS(path)
  mechanics <- load_sample_mechanics(run, sample)
  index <- match(colnames(obj), mechanics$barcode)
  if (anyNA(index)) stop("Typed cells and AFM barcodes do not match for ", sample)

  for (field in c("n_afm_neighbors", "mean_afm_pa", "median_afm_pa", "afm_region")) {
    obj[[field]] <- mechanics[[field]][index]
  }
  obj$sample_id <- sample
  obj
}

merge_rna_cells <- function(first, second, samples, project) {
  obj <- merge(first, y = second, add.cell.ids = samples, project = project)
  Seurat::DefaultAssay(obj) <- "RNA"
  if (inherits(obj[["RNA"]], "Assay5")) obj <- SeuratObject::JoinLayers(obj, assay = "RNA")
  obj
}

run_sample_harmony <- function(obj, reduction = "pca") {
  method <- utils::getS3method("RunHarmony", "Seurat", envir = asNamespace("harmony"))
  reduction_arg <- if ("reduction.use" %in% names(formals(method))) "reduction.use" else "reduction"
  args <- list(object = obj, group.by.vars = "sample_id", dims.use = 1:30, verbose = FALSE)
  args[[reduction_arg]] <- reduction
  do.call(harmony::RunHarmony, args)
}
