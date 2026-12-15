"""Construct the recorded FastReSeg transcript input from segmented Visium HD cells."""

from dataclasses import dataclass
from pathlib import Path
import json

import geopandas as gpd
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

from .sample_paths import SAMPLES, choose_alignment


def read_matrix(path):
    with h5py.File(path) as f:
        m = f["matrix"]
        counts = csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                            shape=tuple(m["shape"][:]))
        return counts, pd.Index(m["barcodes"].asstr()[:]), pd.Index(m["features/name"].asstr()[:])


@dataclass
class SegmentedInput:
    sample: str
    visium: Path
    selected_cells: pd.Index
    centers: pd.DataFrame
    bins: pd.DataFrame
    factor: float
    frame: str
    alignment_path: Path
    alignment_source: str


def prepare_segmented_input(sample, root, alignment_run, *, alignment_path=None):
    visium = root / sample / "spaceranger"
    segmented = visium / "segmented_outputs"
    if alignment_path is None:
        alignment_path, source = choose_alignment(sample, root, alignment_run)
    else:
        alignment_path, source = Path(alignment_path), "specified registration"
    afm = pd.read_csv(alignment_path, sep="\t")

    counts, barcodes, genes = read_matrix(segmented / "filtered_feature_cell_matrix.h5")
    segments = gpd.read_file(segmented / "cell_segmentations.geojson")
    labels = segments.cell_id.astype(int).map(lambda i: f"cellid_{i:09d}-1")
    centroids = segments.geometry.map(lambda g: g.centroid)
    centers = pd.DataFrame({"x": centroids.x, "y": centroids.y}, index=segments.index).set_axis(labels)
    total = np.asarray(counts.sum(axis=0)).ravel()
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    mito = np.asarray(counts[genes.str.startswith("MT-")].sum(axis=0)).ravel()
    keep = barcodes[(detected >= 50) & (total >= 100) & (mito <= .20 * total)]
    centers = centers[~centers.index.duplicated()].loc[keep.intersection(centers.index)]

    frame = "lowres" if sample == "STK15" else "hires"
    scales = next(p for p in (segmented / "spatial/scalefactors_json.json",
                              visium / "spatial/scalefactors_json.json") if p.is_file())
    factor = float(json.loads(scales.read_text())[f"tissue_{frame}_scalef"])
    pairs = [("x_on_lowres", "y_on_lowres")] if frame == "lowres" else [("x_on_hires", "y_on_hires"), ("x", "y")]
    xy = next(pair for pair in pairs if set(pair).issubset(afm))
    distance = cKDTree(afm[list(xy)].to_numpy()).query(centers.to_numpy() * factor)[0]
    selected_cells = centers.index[distance <= SAMPLES[sample][1]]

    bins = pd.read_parquet(visium / "barcode_mappings.parquet", columns=["square_002um", "cell_id", "in_cell"])
    bins = bins[bins.in_cell & bins.cell_id.astype(str).isin(selected_cells)].drop_duplicates("square_002um")
    return SegmentedInput(sample, visium, selected_cells, centers, bins, factor, frame, alignment_path, source)


def plot_selected_cells(prepared):
    image = plt.imread(prepared.visium / "segmented_outputs/spatial" / f"tissue_{prepared.frame}_image.png")
    xy = prepared.centers.loc[prepared.selected_cells].to_numpy() * prepared.factor
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(image)
    ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c="cyan", alpha=0.45, rasterized=True)
    ax.set(title=f"{prepared.sample}: {len(prepared.selected_cells):,} segmented cells in AFM footprint",
           xlim=(0, image.shape[1]), ylim=(image.shape[0], 0))
    ax.axis("off")
    return fig


def write_transcripts(prepared, root, run):
    bins_dir = prepared.visium / "binned_outputs/square_002um"
    counts, barcodes, genes = read_matrix(bins_dir / "raw_feature_bc_matrix.h5")
    with h5py.File(root / prepared.sample / "reference.h5") as reference:
        gene_dataset = "transcript_features" if "transcript_features" in reference else "features"
        reference_genes = pd.Index(reference[gene_dataset].asstr()[:])
    genes_keep = genes.isin(reference_genes)
    bins_keep = barcodes.isin(prepared.bins.square_002um)
    sparse = counts[:, bins_keep][genes_keep].tocsr().tocoo()
    pos = pd.read_parquet(bins_dir / "spatial/tissue_positions.parquet",
                          columns=["barcode", "pxl_col_in_fullres", "pxl_row_in_fullres"]).set_index("barcode")
    pos = pos.join(prepared.bins.set_index("square_002um")[["cell_id"]]).loc[barcodes[bins_keep]]
    ids = pos.cell_id.astype(str).str.extract(r"cellid_(\d+)-\d+$", expand=False).astype(int)
    repeats = sparse.data.astype(np.int64)
    index = np.repeat(sparse.col, repeats)
    result = pd.DataFrame({
        "UMI_transID": [f"t_1_1_{i+1}" for i in range(len(index))],
        "UMI_cellID": [f"c_1_1_{i}" for i in ids.to_numpy()[index]],
        "x": pos.pxl_col_in_fullres.to_numpy()[index],
        "y": -pos.pxl_row_in_fullres.to_numpy()[index],
        "target": genes[genes_keep].to_numpy()[np.repeat(sparse.row, repeats)],
        "slide": 1, "fov": 1, "CellId": ids.to_numpy()[index],
    })
    out = run / prepared.sample / "visium_transcripts.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    return out, len(result)
