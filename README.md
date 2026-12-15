# SAM-T

SAM-T integrates **Atomic Force Microscopy (AFM)** with **Spatial Transcriptomics (ST)** and **single-nucleus RNA sequencing (snRNA-seq)** to create a unified framework for mapping tissue stiffness and gene expression at near single-cell resolution. This novel approach enables researchers to explore the interplay between mechanical properties and transcriptional dynamics in complex tissue microenvironments, such as the tumor microenvironment (TME).


## Repository Structure

- **`tutorial/`**: Contains a step-by-step tutorial and walkthrough of the SAM-T workflow with traditional Visium, including enviornment requirements, data preparation, and analysis. All information regarding run-time, system information, and preprocessing is provided here
- **`human/`**: Scripts for analyzing human NSCLC tissue processed through SAM-T (reproduction scripts)
- **`murine/`**: Scripts for analyzing murine NSCLC tissue processed through SAM-T (reproduction scripts)
- **`benchmarks/`**: Additional benchmark testing for SAM-T (reproduction scripts)
- **`Visium_HD_human/`**: Shows the updated workflow with Visium HD used to generate the manuscript figures.

## SAM-T with Visium HD

The [Tutorial](tutorial/Visium_HD/Tutorial.ipynb) shows how to apply the workflow to another Visium HD and AFM dataset. Notebook figures are displayed inline.

### Tutorial requirements

Required Inputs are
- A Space Ranger output with segmented cell counts and polygons, tissue images and scale factors.
- A stitched AFM brightfield image and a fitted-modulus TSV. The TSV must contain `x_BFaligned [px]`, `y_BFaligned [px]` and `Young's Modulus [Pa]`, with coordinates in the brightfield image frame.
- A labeled single-cell reference (`reference.h5`) if using optional FastReseg. HieraType generates cell labels; an existing typed-cell table can be supplied instead.

Open the notebook from the `tutorial/Visium_HD` folder where we show this workflow being applied to one NSCLC brain metastasis sample. Review the crop, image orientation, AFM filtering, cell-quality thresholds and footprint distance in its first code cell for your sample, and inspect the registration overlays.

The Python notebook requires Jupyter, OpenCV, pystackreg, GeoPandas, h5py, pyarrow, pandas, NumPy, SciPy, Matplotlib and seaborn. HieraType runs through Rscript and needs R with Seurat, SeuratObject, Matrix and HieraType. Optional FastReseg requires R with FastReseg, scPearsonPCA, HieraType and their dependencies

### Manuscript data

The accompanying study is [Integrated Spatial Analysis of Atomic Force Microscopy and Transcriptomics Dissects Biophysical Properties of Tumor Ecosystems](https://doi.org/10.1158/0008-5472.CAN-25-1550). Data is under GEO GSE344730, GSE253429 and GSE223499.


### Software versions

**Python:** 3.9.12

| Package | Version |
|---|---:|
| Jupyter | 1.0.0 |
| ipykernel | 6.9.1 |
| opencv-python | 4.11.0.86 |
| pystackreg | 0.2.8 |
| GeoPandas | 1.0.1 |
| Shapely | 2.0.7 |
| h5py | 3.13.0 |
| pyarrow | 17.0.0 |
| pandas | 2.0.3 |
| NumPy | 1.26.4 |
| SciPy | 1.11.4 |
| Matplotlib | 3.9.4 |
| seaborn | 0.13.2 |

**R:** 4.5.1

| Package | Version |
|---|---:|
| Seurat | 5.4.0 |
| SeuratObject | 5.3.0 |
| FastReseg | 1.1.2 |
| HieraType | 1.0.6 |
| scPearsonPCA | 0.0.1.1 |
| Matrix | 1.7.4 |
| data.table | 1.18.2.1 |
| dplyr | 1.2.0 |
| ggplot2 | 4.0.2 |
| rhdf5 | 2.54.1 |
| harmony | 0.1.1 |
| cowplot | 1.2.0 |
| png | 0.1.8 |
| limma | 3.50.3 |
| ggrepel | 0.9.6 |
| tibble | 3.3.1 |
| tidyr | 1.3.2 |
| FNN | 1.1.4.1 |
| enrichR | 3.1 |
| remotes | 2.5.0 |
