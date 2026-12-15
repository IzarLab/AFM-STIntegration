# SAM-T

SAM-T integrates **Atomic Force Microscopy (AFM)** with **Spatial Transcriptomics (ST)** and **single-nucleus RNA sequencing (snRNA-seq)** to create a unified framework for mapping tissue stiffness and gene expression at near single-cell resolution. This novel approach enables researchers to explore the interplay between mechanical properties and transcriptional dynamics in complex tissue microenvironments, such as the tumor microenvironment (TME).


## Repository Structure

- **`tutorial/`**: Contains a step-by-step tutorial and walkthrough of the SAM-T workflow, including enviornment requirements, data preparation, and analysis. All information regarding run-time, system information, and preprocessing is provided here
- **`human/`**: Scripts for analyzing human NSCLC tissue processed through SAM-T (reproduction scripts)
- **`murine/`**: Scripts for analyzing murine NSCLC tissue processed through SAM-T (reproduction scripts)
- **`benchmarks/`**: Additional benchmark testing for SAM-T (reproduction scripts)

## SAM-T with Visium HD

The data analysis and notebooks used to regenerate the manuscript figures are in [Visium_HD_human](Visium_HD_human/). Open each notebook from its own folder. The [Tutorial](tutorial/Visium_HD/Tutorial.ipynb) shows how to apply the workflow to another Visium HD and AFM dataset. Notebook figures are displayed inline.

### Tutorial requirements

Place the following files on the machine running Jupyter and set their paths in the tutorial's first code cell:

- A Space Ranger output with segmented cell counts and polygons, tissue images and scale factors.
- A stitched AFM brightfield image and a fitted-modulus TSV. The TSV must contain `x_BFaligned [px]`, `y_BFaligned [px]` and `Young's Modulus [Pa]`, with coordinates in the brightfield image frame.
- A labeled single-cell reference (`reference.h5`) if using optional FastReseg. HieraType generates cell labels; an existing typed-cell table can be supplied instead.

Open the notebook from the `tutorial/Visium_HD` folder. The saved plots show the KRAS13 example. Review the crop, image orientation, AFM filtering, cell-quality thresholds and footprint distance in its first code cell for your specimen, and inspect the registration overlays. It writes results to the configured output directory.

The Python notebook requires Jupyter, OpenCV, pystackreg, GeoPandas, h5py, pyarrow, pandas, NumPy, SciPy, Matplotlib and seaborn. HieraType runs through Rscript and needs R with Seurat, SeuratObject, Matrix and HieraType. Optional FastReseg requires R with FastReseg, scPearsonPCA, HieraType and their dependencies; its helper is in the `tutorial/Visium_HD` folder. Set `RSCRIPT` in the first cell if Rscript is not on your PATH.

### Manuscript data

For each study sample, the manuscript workflow expects the Space Ranger output, AFM image and TSV, and a labeled single-cell reference in this layout (or under the directory specified by `VISIUM_AFM_INPUTS`):

```text
inputs/<sample>/
├── reference.h5
├── afm_image.jpg
├── afm_matrix.tsv
└── spaceranger/
```

The reference contains sparse counts in `counts/{data,indices,indptr,shape}`, gene names in `features`, cell IDs in `barcodes` and labels in `cell_type`. The study references also contain `transcript_features`, used to select genes for the 2 µm transcript export; using `features` as a fallback can change the export. Space Ranger must include the 2 µm bins and barcode mappings; the PDAC native-bin analysis also uses 16 µm counts and positions. Sample input files and generated `runs/` outputs are excluded from GitHub by `.gitignore` and must be supplied separately. The brain-metastasis heatmap also uses the included gene sets in [reference_signatures.tsv](Visium_HD_human/BM_analysis/reference_signatures.tsv); enrichment plots query Enrichr.

The accompanying study is [Integrated Spatial Analysis of Atomic Force Microscopy and Transcriptomics Dissects Biophysical Properties of Tumor Ecosystems](https://doi.org/10.1158/0008-5472.CAN-25-1550). The paper lists Visium HD data under GEO GSE344730 and single-nucleus RNA sequencing data under GSE253429 and GSE223499.
