from pathlib import Path
import os

SAMPLES = {
    "KRAS13": ("KRAS13_AFM_points_on_visium_hires_noWhite_500to8000.tsv", 100),
    "STK15": ("STK15_AFM_points_on_visium_lowres_noWhite_500to8000.tsv", 5),
    "PM15": ("PM15_AFM_points_on_visium_hires_noWhite_500to10000.tsv", 50),
    "PM17": ("PM17_AFM_points_on_visium_hires_noWhite_500to10000.tsv", 100),
}


def project_paths(start=None):
    repo = Path(start or "../..").resolve()
    root = Path(os.environ.get("VISIUM_AFM_INPUTS", repo / "inputs")).resolve(strict=True)
    run = (repo / "runs").resolve()
    if root == run or root in run.parents:
        raise ValueError("Outputs must be outside the input tree.")
    alignment_run = Path(os.environ.get("VISIUM_ALIGNMENT_OUTPUT", run)).resolve()
    return repo, root, run, alignment_run


def alignment_paths(sample, root, alignment_run):
    filename, _ = SAMPLES[sample]
    return alignment_run / sample / "alignment" / filename


def choose_alignment(sample, root, alignment_run):
    fresh = alignment_paths(sample, root, alignment_run)
    if not fresh.is_file():
        raise FileNotFoundError(f"Run 01_Loading_and_alignment.ipynb first: {fresh}")
    return fresh, "stage 01"
