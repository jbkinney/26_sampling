"""Validate WT libraries and write publication tables with one row per method and distance."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, spearmanr

from study import (
    BENCHMARK,
    DISTANCES,
    DRAWS,
    EXAMPLE,
    LENGTH,
    digest,
    metadata,
    panel,
    require,
    tasks,
    write_json,
)


def accuracy(x, y):
    return dict(
        pearson=pearsonr(x, y).statistic,
        spearman=spearmanr(x, y).statistic,
        mae=np.mean(abs(x - y)),
    )


def flat_cdf_gap(values, lo, hi):
    """Maximum empirical CDF distance from a continuous uniform guide."""
    u = np.clip(np.sort((values - lo) / (hi - lo)), 0, 1)
    edges = np.arange(len(u) + 1) / len(u)
    return max((edges[1:] - u).max(), (u - edges[:-1]).max())


def summarize_distance(ref, ism, lib, y, info):
    d = info["distance"]
    dna = lib["dna"]
    require(
        dna.shape == (info["distinct"], LENGTH)
        and dna.max() < 4
        and (np.count_nonzero(dna != ref, axis=1) == d).all(),
        "Invalid library",
    )
    require(y.shape == (len(dna),) and np.isfinite(y).all(), "Invalid neural scores")
    z = lib["additive_z"]
    additive = ism["wt_dev"] + ism["effects"][np.arange(LENGTH), dna].sum(1)
    np.testing.assert_allclose(additive, ism["mu"] + ism["sigma"] * z, atol=1e-8, rtol=0)
    if d == 1:
        np.testing.assert_allclose(additive, y, atol=1e-5, rtol=0)
    lo, hi = float(lib["lo"]), float(lib["hi"])
    require(info["proposed"] >= info["accepted"] >= DRAWS, "Bad proposal counts")
    for arm in ["benchmark", "fuji", "random"]:
        ix = lib[arm]
        m = len(ix)
        expected = 3 * LENGTH if d == 1 else BENCHMARK
        n_unique = len(np.unique(ix))
        require(ix.min() >= 0 and ix.max() < len(y), "Invalid draw index")
        require(
            (m == n_unique == expected) if arm == "benchmark" else m == DRAWS,
            "Incorrect draw counts",
        )
        actual = y[ix].astype(float)
        a = z[ix]
        low, median, high = np.quantile(actual, [0.01, 0.5, 0.99])
        base = dict(
            wt=info["wt"],
            distance=d,
            library=arm,
            retained=m,
            unique=n_unique,
            max_repeat=np.bincount(ix).max(),
            q01=low,
            median=median,
            q99=high,
            span=high - low,
            occupied_bins=np.count_nonzero(np.histogram(a.clip(lo, hi), 20, (lo, hi))[0]),
            additive_cdf_gap=flat_cdf_gap(a, lo, hi),
            additive_span_fraction=np.ptp(np.quantile(a, [0.01, 0.99])) / (hi - lo),
        )
        if arm == "benchmark":
            pred = ism["wt_dev"] + ism["gradient_effects"][np.arange(LENGTH), dna[ix]].sum(1)
            base.update(
                benchmark_metrics(pred, actual),
                proposed=info["benchmark_proposed"],
                accepted=m,
                seconds=info["benchmark_s"],
            )
        elif arm == "fuji":
            base.update(
                proposed=info["proposed"],
                accepted=info["accepted"],
                seconds=sum(info[k] for k in ("placement_s", "build_s", "sampling_s")),
            )
        else:
            base.update(proposed=m, accepted=m, seconds=info["random_s"])
        yield dict(**base, **accuracy(additive[ix], actual))


def benchmark_metrics(pred, actual):
    return {"gradient_" + k: v for k, v in accuracy(pred, actual).items()}


def validated_rows(run):
    design = digest(run / "design.json")
    common = None
    for wt, ref, folder in tasks(run, None):
        run_info = {
            k: json.loads((folder / f"{k}.json").read_text()) for k in ("ism", "sample", "score")
        }
        sample = run_info["sample"]
        version = (
            sample["package_files"],
            sample["spacing"],
            sample["margin"],
            *[r["scripts"] for r in run_info.values()],
        )
        if common is None:
            common = version
        require(common == version, "Mixed code or placement settings within run")
        ism_hash = digest(folder / "ism.npz")
        score = run_info["score"]
        require(
            run_info["ism"]["inputs"]["design.json"] == score["inputs"]["design.json"] == design,
            "Design changed after scoring",
        )
        require(
            ism_hash
            == run_info["ism"]["sha256"]
            == sample["ism_hash"]
            == score["inputs"]["ism.npz"],
            "Inconsistent ISM files",
        )
        require(score["sha256"] == digest(folder / "score.npz"), "Score file changed")
        require([r["distance"] for r in sample["rows"]] == list(DISTANCES), "Missing distance")
        if wt == EXAMPLE:
            density = json.loads((folder / "density.json").read_text())
            require(
                density["sha256"] == digest(folder / "density.npz")
                and density["ism_hash"] == ism_hash
                and density["package_files"] == sample["package_files"],
                "Invalid density inputs",
            )
        with np.load(folder / "ism.npz") as model, np.load(folder / "score.npz") as scores:
            ism = dict(model)
            np.testing.assert_array_equal(ism["ref"], ref)
            for info in sample["rows"]:
                key = f"d{info['distance']}"
                path = folder / (key + ".npz")
                require(
                    info["wt"] == wt
                    and digest(path) == info["sha256"] == score["inputs"][path.name],
                    f"Invalid source {path}",
                )
                with np.load(path) as lib:
                    yield from summarize_distance(ref, ism, lib, scores[key], info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    run = p.parse_args().run
    df = pd.DataFrame(validated_rows(run))
    df["efficiency"] = df.accepted / df.proposed
    compare = df.query("wt != @EXAMPLE")
    bench = compare.query("library=='benchmark'")
    require(np.isfinite(bench.pearson).all(), "Undefined benchmark correlation")
    spans = compare.pivot(index=["wt", "distance"], columns="library", values="span")
    gains = (spans.fuji - spans.random).rename("gain")
    require(gains.notna().all(), "Missing matched controls")
    group = bench.groupby("distance").pearson
    grouped = gains.groupby("distance")
    pop = pd.DataFrame(
        dict(
            wts=group.size(),
            r10=group.quantile(0.1),
            r50=group.median(),
            r90=group.quantile(0.9),
            gain=grouped.median(),
            gain10=grouped.quantile(0.1),
            gain90=grouped.quantile(0.9),
            positive=(gains > 0).groupby("distance").sum(),
        )
    )
    out = run / "tables"
    out.mkdir(exist_ok=False)
    for name, table in [
        ("metrics", df),
        ("paired", gains.reset_index()),
        ("population", pop.reset_index()),
    ]:
        table.to_csv(out / f"{name}.csv", index=False)
    write_json(
        out / "manifest.json",
        dict(
            **metadata(),
            scipy=scipy.__version__,
            pandas=pd.__version__,
            design=digest(run / "design.json"),
            stages={
                f"{wt}/{stage}.json": digest(run / str(wt) / f"{stage}.json")
                for wt in panel(run)
                for stage in ("ism", "sample", "score")
            },
            example={
                file: digest(run / str(EXAMPLE) / file)
                for file in ("ism.npz", "score.npz", "score.json", "density.npz", "density.json")
            },
            files={f.name: digest(f) for f in sorted(out.glob("*.csv"))},
            draw_counts={k: int(v) for k, v in df.groupby("library").retained.sum().items()},
        ),
    )
    print(pop.round(3))


if __name__ == "__main__":
    main()
