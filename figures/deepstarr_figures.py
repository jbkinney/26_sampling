"""Read and verify the saved DeepSTARR results for Figures 5 and S4."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = {"fuji": ("FujiSampler", "#168c99"), "random": ("Distance-matched random", "#d57822")}
STYLE = {
    "font.family": "DejaVu Sans",
    "axes.labelsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#3d4345",
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "text.color": "#16191b",
    "legend.fontsize": 6,
}


DATA = Path(__file__).resolve().parent / "data"


def load_data(directory=DATA):
    """Read the two plotting files listed in the data manifest."""
    directory = Path(directory)
    try:
        design = json.loads((directory / "deepstarr_manifest.json").read_text())
        scores = directory / f"deepstarr_wt{design['example']}.npz"
        table = directory / "deepstarr_library_metrics.csv.gz"
        for path in (scores, table):
            if hashlib.sha256(path.read_bytes()).hexdigest() != design["files"][path.name]:
                raise ValueError(f"{path.name} does not match deepstarr_manifest.json")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing {exc.filename}. Restore all three deepstarr_* files in {directory} "
            "from the same checkout. See deepstarr_analysis/README.md."
        ) from exc

    metrics = pd.read_csv(table)
    keys = ["wt", "distance", "library"]
    wts = metrics.wt.unique()
    expected = pd.MultiIndex.from_product(
        [wts, design["distances"], ["benchmark", *METHODS]], names=keys
    )
    if (
        len(wts) != design["comparison_wts"] + 1
        or design["example"] not in wts
        or len(metrics) != len(expected)
        or not metrics.set_index(keys).index.sort_values().equals(expected.sort_values())
    ):
        raise ValueError("Incomplete WT, distance or library panel")
    with np.load(scores, allow_pickle=False) as values:
        data = dict(values)
    benchmark_n = np.where(metrics.distance == 1, 3 * len(data["ref"]), design["benchmark"])
    counts = np.where(metrics.library == "benchmark", benchmark_n, design["draws"])
    if not (metrics.retained == counts).all():
        raise ValueError("Unexpected number of retained draws")
    return design, metrics, data
