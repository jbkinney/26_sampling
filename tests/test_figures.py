"""Check the figure inventory, plotting inputs and FujiSampler interfaces."""

from hashlib import sha256
from importlib.resources import files
import json

import fujisampler as fs
import numpy as np
import pandas as pd

from figures.deepstarr_figures import load_data
from figures.figure_support import log_partition, psi_1, psi_2, trait_matrices
from scripts.make_figures import FIGURES, NOTEBOOKS, NUMBERS


def test_notebooks():
    assert set(NUMBERS) == {"1", "2", "3", "4", "5", "S1", "S2", "S3", "S4"}
    assert NUMBERS["S1"] == NUMBERS["S3"]
    assert set(NOTEBOOKS) == {p.stem for p in FIGURES.glob("*.ipynb")}
    outputs = [stem for stems in NOTEBOOKS.values() for stem in stems]
    assert len(set(outputs)) == len(outputs) == 10
    for path in FIGURES.glob("*.ipynb"):
        cells = json.loads(path.read_text())["cells"]
        for cell in cells:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")


def test_bundled_models():
    data = files("fujisampler.data")
    lac, _ = fs.load_lac()
    gb1, _ = fs.load_gb1()
    table = pd.read_csv(data / "lac_theta.csv", index_col=0)
    np.testing.assert_array_equal(table.index, np.arange(-75, 0))
    theta, = trait_matrices(lac)
    np.testing.assert_allclose(theta, table.values)
    assert np.isfinite(log_partition(theta, 0.0))
    np.testing.assert_allclose(psi_1(theta, 0.0), lac.mean(), atol=1e-12)
    assert psi_2(theta, 0.0) > 0
    for key, matrix in zip(("gb", "gf"), trait_matrices(gb1), strict=True):
        table = pd.read_csv(data / f"otwinowski_{key}_data.csv.gz", index_col=0)
        np.testing.assert_array_equal(table.columns.astype(int), np.arange(2, 57))
        np.testing.assert_allclose(matrix, table.values.T)


def test_benchmark_inputs():
    for model, count, expected in (
        ("lac", 7, "166928a1391e416c16c33306c927757a9fb3eb13c6ac52f4a982d67250275201"),
        ("gb1", 9, "74ce0a48197b99a0122995450d2b4bb62fc0e00ad55e4c7b4ec51e38445680bc"),
    ):
        path = FIGURES / "data" / f"benchmark_results_{model}.csv"
        assert sha256(path.read_bytes()).hexdigest() == expected
        df = pd.read_csv(path)
        assert not df.duplicated(["mode", "target", "method"]).any()
        tasks = df.groupby(["mode", "target"])
        assert len(tasks) == count
        assert (tasks.method.nunique() == 3).all()


def test_deepstarr_inputs():
    design, metrics, data = load_data()
    assert not design["pilot"] and design["example"] == 5353
    assert len(metrics) == 57057 and len(data["ref"]) == 249
    for d in design["example_distances"]:
        for method in ("fuji", "random"):
            for score in ("dev", "z"):
                assert data[f"{method}_{score}_{d}"].shape == (design["draws"],)
