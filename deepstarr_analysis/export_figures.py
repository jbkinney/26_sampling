"""Extract the plotting inputs for Figures 5 and S4 from a validated run."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from study import BASES, EXAMPLE, atomic_save, digest, panel, require, save_npz, write_json

EXAMPLE_DISTANCES = (2, 5, 10, 15, 25, 50, 150)
COLUMNS = ["wt", "distance", "library", "retained", "pearson", "mae", "q01", "median", "q99"]


def check(path, expected):
    require(digest(path) == expected, f"Source changed since validation: {path.name}")


def export(run, out):
    """Preserve the original draw order, including repeated draws of the same sequence."""
    tables = run / "tables"
    folder = run / str(EXAMPLE)
    source = json.loads((tables / "manifest.json").read_text())
    check(run / "design.json", source["design"])
    design = json.loads((run / "design.json").read_text())
    sequences = panel(run)
    for name, expected in source["example"].items():
        check(folder / name, expected)
    for name, expected in source["files"].items():
        check(tables / name, expected)
    # The original pilot predates stage hashes. Its sample rows still identify each library.
    if not design["pilot"] or "stages" in source:
        check(folder / "sample.json", source["stages"][f"{EXAMPLE}/sample.json"])
    sample = json.loads((folder / "sample.json").read_text())
    score = json.loads((folder / "score.json").read_text())
    require(sample["ism_hash"] == score["inputs"]["ism.npz"], "ISM mismatch")
    require(score["inputs"]["design.json"] == source["design"], "Score design mismatch")
    hashes = {r["distance"]: r["sha256"] for r in sample["rows"]}
    check(folder / "ism.npz", score["inputs"]["ism.npz"])
    check(folder / "score.npz", score["sha256"])

    row = pd.read_csv(run / "panel.tsv", sep="\t", index_col="wt").loc[EXAMPLE]
    with np.load(folder / "ism.npz") as ism, np.load(folder / "density.npz") as grid:
        arrays = {k: ism[k] for k in ("theta", "ref", "wt_dev", "mu", "sigma")}
        arrays.update(grid)
    require("".join(BASES[i] for i in arrays["ref"]) == sequences[EXAMPLE], "Wrong example WT")
    with np.load(folder / "score.npz") as scores:
        for distance in EXAMPLE_DISTANCES:
            key = f"d{distance}"
            path = folder / f"{key}.npz"
            require(hashes[distance] == score["inputs"][path.name], "Library mismatch")
            check(path, hashes[distance])
            with np.load(path) as lib:
                for method in ("fuji", "random"):
                    ix = lib[method]
                    arrays[f"{method}_z_{distance}"] = lib["additive_z"][ix]
                    arrays[f"{method}_dev_{distance}"] = scores[key][ix]

    # Copy decimal fields as written so the CSV round trip loses no precision.
    metrics = pd.read_csv(tables / "metrics.csv", usecols=COLUMNS, dtype=str)
    require(set(metrics.wt.astype(int)) == sequences.keys(), "Unexpected WT panel")
    csv = metrics[COLUMNS].to_csv(index=False, lineterminator="\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    example_file = out / f"deepstarr_wt{EXAMPLE}.npz"
    metrics_file = out / "deepstarr_library_metrics.csv.gz"
    manifest_file = out / "deepstarr_manifest.json"
    for path in (example_file, metrics_file, manifest_file):
        if path.exists():
            raise FileExistsError(path)
    save_npz(example_file, **arrays)
    atomic_save(metrics_file, lambda f: f.write(gzip.compress(csv, mtime=0)))
    manifest = {
        "head": "DeepSTARR Dev",
        "units": "log2 enrichment",
        "example": EXAMPLE,
        "example_distances": EXAMPLE_DISTANCES,
        "locus": {
            "assembly": "dm3", "coordinates": "1-based inclusive",
            "chrom": row.chrom, "start": int(row.start), "end": int(row.end), "strand": row.strand,
        },
        "comparison_wts": len(sequences) - 1,
        **{k: design[k] for k in ("pilot", "seed", "draws", "benchmark", "distances")},
        "spacing": sample["spacing"],
        "margin": sample["margin"],
        "fujisampler_version": sample["package_version"],
        "fujisampler_files": sample["package_files"],
        "analysis_revision": sample["revision"],
        "source_sha256": {
            "tables/manifest.json": digest(tables / "manifest.json"),
            "design.json": source["design"],
            "panel.tsv": design["panel_sha256"],
            **{name: info["sha256"] for name, info in design["inputs"].items()},
            **source["scripts"], **sample["scripts"], **score["scripts"],
        },
        "files": {p.name: digest(p) for p in (example_file, metrics_file)},
    }
    write_json(manifest_file, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing design.json and tables/")
    parser.add_argument("output", type=Path, help="Directory for the three plotting files")
    args = parser.parse_args()
    export(args.run, args.output)
