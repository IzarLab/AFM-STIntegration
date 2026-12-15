"""Local AFM and spatial-map helpers carried from the original analysis."""

from pathlib import Path
import json

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


TARGET_AFM_NEIGHBORS = 20


CELLTYPE_COLOR_SCHEME = {
    "B Cell/Plasma": "#377eb8",
    "Cancer": "#ff7f00",
    "CNS/Other": "#999999",
    "Epithelial": "#a6ce39",
    "Endo + Vascular": "#4daf4a",
    "Fibroblast": "#17becf",
    "Myeloid": "#984ea3",
    "T/NK Cell": "#a65628",
}


CELLTYPE_COLOR_ALIASES = {
    "Endothelial": "Endo + Vascular",
    "Vascular": "Endo + Vascular",
    "epithelial": "Epithelial",
    "Ependymal": "CNS/Other",
    "Other": "CNS/Other",
    "other": "CNS/Other",
    "Unassigned": "CNS/Other",
}


def canonicalize_celltype_label(label: object) -> str:
    if pd.isna(label):
        return "CNS/Other"
    return CELLTYPE_COLOR_ALIASES.get(str(label), str(label))


def build_celltype_color_map(labels: list[object]) -> dict[str, str]:
    label_strings = [str(label) for label in labels]
    fallback_cmap = plt.get_cmap("tab20", max(len(label_strings), 1))
    color_map: dict[str, str] = {}
    for idx, label in enumerate(label_strings):
        canonical_label = canonicalize_celltype_label(label)
        color_map[label] = CELLTYPE_COLOR_SCHEME.get(
            canonical_label,
            mcolors.to_hex(fallback_cmap(idx)),
        )
    return color_map


def get_celltype_colors(celltypes: pd.Series) -> tuple[pd.Series, list[str], dict[str, str]]:
    celltype_series = celltypes.astype("string").fillna("Unassigned").map(canonicalize_celltype_label)
    type_labels = [str(label) for label in pd.Categorical(celltype_series).categories]
    type_color_map = build_celltype_color_map(type_labels)
    celltype_colors = celltype_series.map(type_color_map)
    return celltype_colors, type_labels, type_color_map


def make_celltype_legend_handles(
    type_labels: list[str],
    type_color_map: dict[str, str],
    markersize: float = 7,
) -> list[plt.Line2D]:
    return [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=label,
            markerfacecolor=type_color_map[label],
            markersize=markersize,
        )
        for label in type_labels
    ]


def standardize_afm_table(afm: pd.DataFrame) -> pd.DataFrame:
    afm = afm.copy()
    value_col = next((col for col in afm.columns if "Modulus" in str(col)), None)
    if value_col is None:
        raise ValueError("Could not locate the AFM modulus column.")

    if {"x_on_hires", "y_on_hires"}.issubset(afm.columns):
        x_col, y_col, coord_space = "x_on_hires", "y_on_hires", "hires"
    elif {"x", "y"}.issubset(afm.columns):
        x_col, y_col, coord_space = "x", "y", "hires"
    elif {"x_on_lowres", "y_on_lowres"}.issubset(afm.columns):
        x_col, y_col, coord_space = "x_on_lowres", "y_on_lowres", "lowres"
    else:
        raise ValueError(
            "Could not identify AFM coordinate columns. "
            f"Available columns: {list(afm.columns)}"
        )

    afm["afm_pa"] = afm[value_col].astype(float)
    afm["x_img"] = afm[x_col].astype(float)
    afm["y_img"] = afm[y_col].astype(float)
    afm["coord_space"] = coord_space
    afm["coord_x_col"] = x_col
    afm["coord_y_col"] = y_col
    return afm


def load_spatial_context(spatial_dir: Path, coord_space: str) -> tuple[np.ndarray, Path, float, str]:
    scalefactors = json.loads((spatial_dir / "scalefactors_json.json").read_text())
    img_path = spatial_dir / f"tissue_{coord_space}_image.png"
    scale_factor = float(scalefactors[f"tissue_{coord_space}_scalef"])
    img = plt.imread(img_path)
    return img, img_path, scale_factor, coord_space


def calibrate_afm_radius(
    cell_xy: np.ndarray,
    afm_xy: np.ndarray,
    target_neighbors: int = TARGET_AFM_NEIGHBORS,
    min_coverage_fraction: float = 0.25,
    max_neighbors_to_query: int = 80,
    n_candidates: int = 120,
) -> tuple[float, pd.DataFrame]:
    if len(afm_xy) == 0:
        raise ValueError("AFM coordinate table is empty.")

    k = int(min(max_neighbors_to_query, len(afm_xy)))
    dists, _ = cKDTree(afm_xy).query(cell_xy, k=k)
    if k == 1:
        dists = dists[:, None]

    approx_idx = min(max(target_neighbors - 1, 0), k - 1)
    ref_dists = dists[:, approx_idx]
    lo = float(np.quantile(ref_dists, 0.05))
    hi = float(np.quantile(ref_dists, 0.95))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi <= 0:
        lo, hi = 1.0, float(np.nanmax(ref_dists))
    if hi <= lo:
        hi = lo + 1.0

    candidate_radii = np.linspace(lo, hi, n_candidates)
    rows = []
    for radius in candidate_radii:
        counts = (dists <= radius).sum(axis=1).astype(int)
        covered = counts > 0
        coverage_fraction = float(covered.mean())
        mean_covered = float(counts[covered].mean()) if covered.any() else 0.0
        penalty = 0.0 if coverage_fraction >= min_coverage_fraction else (min_coverage_fraction - coverage_fraction) * 100.0
        score = abs(mean_covered - target_neighbors) + penalty
        rows.append(
            {
                "radius_px": float(radius),
                "coverage_fraction": coverage_fraction,
                "mean_neighbors_covered_cells": mean_covered,
                "median_neighbors_covered_cells": float(np.median(counts[covered])) if covered.any() else 0.0,
                "score": score,
            }
        )

    calib = pd.DataFrame(rows).sort_values(["score", "radius_px"]).reset_index(drop=True)
    chosen_radius = float(calib.iloc[0]["radius_px"])
    return chosen_radius, calib


def annotate_cells_with_afm(
    metadata: pd.DataFrame,
    afm: pd.DataFrame,
    radius_px: float,
) -> tuple[pd.DataFrame, float, pd.Series]:
    cell_xy = metadata[["x_img", "y_img"]].to_numpy(float)
    afm_xy = afm[["x_img", "y_img"]].to_numpy(float)
    afm_values = afm["afm_pa"].to_numpy(float)
    neighbors = cKDTree(afm_xy).query_ball_point(cell_xy, r=radius_px)

    out = metadata.copy()
    out["n_afm_neighbors"] = np.array([len(idx) for idx in neighbors], dtype=int)
    out["mean_afm_pa"] = np.array([afm_values[idx].mean() if len(idx) else np.nan for idx in neighbors], dtype=float)
    out["median_afm_pa"] = np.array([np.median(afm_values[idx]) if len(idx) else np.nan for idx in neighbors], dtype=float)

    covered = out["n_afm_neighbors"] > 0
    cutoff = float(out.loc[covered, "mean_afm_pa"].median()) if covered.any() else np.nan
    out["afm_region"] = pd.Categorical(
        np.where(
            covered,
            np.where(out["mean_afm_pa"] >= cutoff, "High AFM", "Low AFM"),
            "No AFM",
        ),
        categories=["Low AFM", "High AFM", "No AFM"],
        ordered=True,
    )

    summary = pd.Series(
        {
            "radius_px": float(radius_px),
            "cells_total": int(len(out)),
            "cells_with_afm": int(covered.sum()),
            "coverage_fraction": float(covered.mean()),
            "mean_neighbors_per_covered_cell": float(out.loc[covered, "n_afm_neighbors"].mean()) if covered.any() else np.nan,
            "median_neighbors_per_covered_cell": float(out.loc[covered, "n_afm_neighbors"].median()) if covered.any() else np.nan,
            "median_mean_local_afm_pa": cutoff,
        }
    )
    return out, cutoff, summary
