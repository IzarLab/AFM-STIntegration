"""Load typed cells, assign local AFM values, and draw shared spatial maps."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from . import afm_support as support
from .sample_paths import alignment_paths


@dataclass
class CellAFMInput:
    sample: str
    cells: pd.DataFrame
    points: pd.DataFrame
    image: np.ndarray
    support: object
    annotation_path: Path
    alignment_path: Path
    source: str


def load_cell_afm_input(sample, root, run, alignment_run):
    fresh_export = run / sample / "integrated_output"
    fresh_afm = alignment_paths(sample, root, alignment_run)
    if not (fresh_export / "spatial_cell_annotations.csv").is_file() or not fresh_afm.is_file():
        raise FileNotFoundError(
            f"Run 01 alignment and 03 FastReSeg/HieraType before 04: {fresh_afm}, {fresh_export}")
    export, afm_path, source = fresh_export, fresh_afm, "stages 01 and 03"

    cells = pd.read_csv(export / "spatial_cell_annotations.csv")
    if "barcode" not in cells:
        cells = cells.rename(columns={cells.columns[0]: "barcode"})
    cells = cells.set_index("barcode", verify_integrity=True)
    if not {"x", "y", "assigned_cell_typing"}.issubset(cells):
        raise ValueError(f"Missing typed-cell columns in {export}")
    points = support.standardize_afm_table(pd.read_csv(afm_path, sep="\t"))
    if not len(points) or not np.isfinite(points[["x_img", "y_img", "afm_pa"]]).all().all():
        raise ValueError(f"Invalid aligned AFM coordinates or values in {afm_path}")
    spatial_dir = root / sample / "spaceranger/segmented_outputs/spatial"
    image, _, factor, _ = support.load_spatial_context(spatial_dir, points.coord_space.iat[0])
    cells["x_img"] = cells.x.astype(float) * factor
    cells["y_img"] = cells.y.astype(float) * factor
    return CellAFMInput(sample, cells, points, image, support, export, afm_path, source)


def assign_local_afm(data):
    radius, candidates = data.support.calibrate_afm_radius(
        data.cells[["x_img", "y_img"]].to_numpy(float),
        data.points[["x_img", "y_img"]].to_numpy(float),
        target_neighbors=20,
    )
    cells, median_pa, summary = data.support.annotate_cells_with_afm(data.cells, data.points, radius)
    if not cells.loc[cells.n_afm_neighbors.eq(0), "mean_afm_pa"].isna().all():
        raise AssertionError("Uncovered cells must not receive an AFM mean")
    return cells, radius, median_pa, summary, candidates


def output_folder(data, run):
    folder = run / data.sample
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def plot_cell_afm_maps(data, cells):
    points, image = data.points, data.image
    xy = points[["x_img", "y_img"]].to_numpy()
    padding = (xy.max(axis=0) - xy.min(axis=0)) * .12
    lo = np.maximum(0, xy.min(axis=0) - padding)
    hi = np.minimum([image.shape[1], image.shape[0]], xy.max(axis=0) + padding)
    thermal = LinearSegmentedColormap.from_list("thermal", ["black", "darkred", "orangered", "gold", "white"])
    type_colors, type_labels, type_palette = data.support.get_celltype_colors(cells.assigned_cell_typing)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax in axes:
        ax.imshow(image)
        ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
        ax.axis("off")
    axes[0].scatter(cells.x_img, cells.y_img, s=1, c=type_colors, linewidths=0, rasterized=True)
    axes[0].set_title("Assigned cell types")
    axes[0].legend(handles=data.support.make_celltype_legend_handles(type_labels, type_palette),
                   loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=6, frameon=False)
    covered = cells.n_afm_neighbors.gt(0)
    for ax, table, field, title in (
        (axes[1], points, "afm_pa", "AFM measurement (Pa)"),
        (axes[2], cells.loc[covered], "mean_afm_pa", "Mean local AFM per cell (Pa)"),
    ):
        dots = ax.scatter(table.x_img, table.y_img, c=table[field], s=1,
                          cmap=thermal, linewidths=0, rasterized=True)
        ax.set_title(title)
        fig.colorbar(dots, ax=ax, fraction=.04, pad=.01)
    fig.suptitle(f"{data.sample} · {data.source}", fontsize=9)
    return fig
