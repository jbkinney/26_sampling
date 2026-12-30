"""Small tests for the analysis scripts. No network, checkpoint or cluster required."""

import json

import numpy as np
import pytest

from study import BENCHMARK, DISTANCES, DRAWS, EXAMPLE, LENGTH, PILOT, SEED, SOURCES
from study import digest, panel, save_npz, select
from sample import MEAN, SD, benchmark, geometry, random_mutants, targets, draw
from summarize import flat_cdf_gap, summarize_distance


def test_design_consistency(tmp_path):
    table = tmp_path / "panel.tsv"
    table.write_text("wt\tsequence\n" + "".join(f"{wt}\tACGT\n" for wt in (EXAMPLE, *PILOT)))
    design = dict(
        panel_sha256=digest(table),
        pilot=True,
        example=EXAMPLE,
        inputs=SOURCES,
        distances=DISTANCES,
        seed=SEED,
        draws=DRAWS,
        benchmark=BENCHMARK,
    )
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design))
    assert set(panel(tmp_path)) == {EXAMPLE, *PILOT}
    for change in (dict(inputs={}), dict(example=7), dict(pilot=False)):
        path.write_text(json.dumps(design | change))
        with pytest.raises(ValueError):
            panel(tmp_path)


def test_concentrated_library():
    values = np.array([-1.0] * 9 + [1.0])
    assert flat_cdf_gap(values, -1.0, 1.0) == pytest.approx(0.9)
    assert flat_cdf_gap(-values, -1.0, 1.0) == pytest.approx(0.9)


def test_overlap_and_orientation():
    records = {
        EXAMPLE: dict(chrom="a", start=1, end=4, sequence="AAAA"),
        0: dict(chrom="a", start=4, end=7, sequence="GACT"),
        1: dict(chrom="a", start=5, end=8, sequence="CCCA"),
        2: dict(chrom="b", start=1, end=4, sequence="TTTT"),
        3: dict(chrom="a", start=40, end=43, sequence="TGGG"),
        4: dict(chrom="b", start=1, end=4, sequence="GTGC"),
    }
    assert select(records, [0, 1, 2, 3, 4], 2) == [records[EXAMPLE], records[1], records[4]]


def test_distances_and_repeats():
    rng = np.random.default_rng(7)
    ref = rng.integers(0, 4, LENGTH, dtype=np.uint8)
    for d, n in [(1, 747), (2, 2000), (150, 2000)]:
        x, proposed = benchmark(ref, d, rng)
        assert (np.count_nonzero(x != ref, axis=1) == d).all()
        assert proposed >= len(x) == len(np.unique(x, axis=0)) == n
    lib = random_mutants(ref, 1, 10000, rng)
    assert len(np.unique(lib, axis=0)) == 747


def test_bounds_and_actual_library(tmp_path):
    ref = np.arange(LENGTH, dtype=np.uint8) % 4
    theta = np.random.default_rng(3).normal(size=(LENGTH, 4))
    theta -= theta.mean(1, keepdims=True)
    theta /= np.sqrt(np.square(theta).sum() / 4)
    land, lo, hi = geometry(ref, theta)
    single, _ = benchmark(ref, 1, None)
    scores = theta[np.arange(LENGTH), single].sum(1)
    np.testing.assert_allclose([lo[1], hi[1]], [scores.min(), scores.max()])
    points = targets(land, 1, lo[1], hi[1])
    np.testing.assert_allclose(points[:, 1] * SD + MEAN, 1)
    assert np.diff(points[:, 0]).min() > 0
    stats = draw(tmp_path, 17, 1, ref, theta, land, lo[1], hi[1], "test")
    effects = theta - theta[np.arange(LENGTH), ref, None]
    ism = dict(wt_dev=lo[0], effects=effects, gradient_effects=effects, mu=0.0, sigma=1.0)
    with np.load(tmp_path / "d1.npz") as archive:
        lib = dict(archive)
    assert stats["sha256"] == digest(tmp_path / "d1.npz")
    rows = list(summarize_distance(ref, ism, lib, lib["additive_z"], stats))
    assert [r["retained"] for r in rows] == [747, 10000, 10000]
    for r in rows:
        actual = lib["additive_z"][lib[r["library"]]]
        np.testing.assert_allclose(r["span"], np.ptp(np.percentile(actual, [1, 99])))
    lib["benchmark"][0] = lib["benchmark"][1]
    with pytest.raises(ValueError, match="draw counts"):
        list(summarize_distance(ref, ism, lib, lib["additive_z"], stats))


def test_no_overwrite(tmp_path):
    path = tmp_path / "data.npz"
    save_npz(path, value=42)
    with pytest.raises(FileExistsError):
        save_npz(path, value=0)
    with np.load(path) as data:
        assert data["value"] == 42
