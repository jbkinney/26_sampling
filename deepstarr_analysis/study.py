"""Select the held-out panel and share the study design between programs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "inputs.json").read_text())
DISTANCES = (*range(1, 11), 12, 15, 20, 25, 35, 50, 75, 100, 150)
EXAMPLE = 5353
PILOT = (20605, 23604, 26049)
LENGTH = 249
SEED = 42
DRAWS = 10_000
BENCHMARK = 2_000
BASES = "ACGT"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_input(path):
    require(digest(path) == SOURCES[path.name]["sha256"], f"Wrong input file {path}")
    return path


def atomic_save(path, writer):
    """Publish completed files without overwriting an existing result."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.close()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    atomic_save(path, lambda f: f.write(data))


def save_npz(path, **arrays):
    atomic_save(path, lambda f: np.savez_compressed(f, **arrays))


def revision(root):
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "-C", root, "rev-parse", "--verify", "--quiet", "HEAD"],
            capture_output=True, text=True,
        )
        return result.stdout.strip() or "uncommitted"
    source = root / "source_revision.txt"
    return source.read_text().strip() if source.exists() else "unavailable"


def metadata():
    return dict(
        command=sys.argv,
        revision=revision(HERE.parent),
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        conda=os.getenv("CONDA_DEFAULT_ENV"),
        job=os.getenv("SLURM_JOB_ID"),
        task=os.getenv("SLURM_ARRAY_TASK_ID"),
        scripts={p.name: digest(p) for p in [HERE / "study.py", Path(sys.argv[0]).resolve()]},
    )


def records(fasta):
    """The upstream FASTA has exactly one line of DNA per header."""
    with checked_input(fasta).open() as f:
        for wt, header in enumerate(f):
            record = header.strip().removeprefix(">")
            chrom, start, end, strand, _ = record.split("_", 4)
            seq = f.readline().strip()
            require(
                header.startswith(">")
                and strand in ("+", "-")
                and int(end) - int(start) + 1 == len(seq) == LENGTH
                and set(seq) <= set(BASES),
                f"Invalid sequence or dm3 interval at test index {wt}",
            )
            yield dict(
                wt=wt,
                record=record,
                chrom=chrom,
                start=int(start),
                end=int(end),
                strand=strand,
                sequence=seq,
            )


def select(rows, order, n):
    """Greedy selection on a permuted FASTA, using 1-based inclusive intervals."""
    chosen = [rows[EXAMPLE]]
    seen = set()
    for i in [EXAMPLE, *order]:
        candidate = rows[i]
        seq = candidate["sequence"]
        key = min(seq, seq.translate(str.maketrans("ACGT", "TGCA"))[::-1])
        if i == EXAMPLE:
            seen.add(key)
            continue
        if key in seen or any(
            candidate["chrom"] == r["chrom"]
            and candidate["start"] <= r["end"]
            and candidate["end"] >= r["start"]
            for r in chosen
        ):
            continue
        seen.add(key)
        chosen.append(candidate)
        if len(chosen) == n + 1:
            return chosen
    raise ValueError("Insufficient nonoverlapping WTs")


def panel(run):
    design = json.loads((run / "design.json").read_text())
    require(
        design["panel_sha256"] == digest(run / "panel.tsv")
        and design["example"] == EXAMPLE
        and design["inputs"] == SOURCES
        and design["distances"] == list(DISTANCES)
        and design["seed"] == SEED
        and design["draws"] == DRAWS
        and design["benchmark"] == BENCHMARK,
        "Design mismatch",
    )
    with (run / "panel.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    sequences = {int(row["wt"]): row["sequence"] for row in rows}
    expected = len(PILOT) + 1 if design["pilot"] else 1001
    require(len(rows) == len(sequences) == expected and EXAMPLE in sequences, "Invalid WT panel")
    if design["pilot"]:
        require(set(sequences) == {EXAMPLE, *PILOT}, "Unexpected pilot IDs")
    return sequences


def tasks(run, wts):
    available = panel(run)
    for wt in available if wts is None else wts:
        yield wt, np.array([BASES.index(c) for c in available[wt]], np.uint8), run / str(wt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    rows = list(records(args.fasta))
    require(len(rows) == 41186, "Unexpected test set")
    order = PILOT if args.pilot else np.random.default_rng(SEED).permutation(len(rows))
    selected = select(rows, order, len(PILOT) if args.pilot else 1000)
    args.run.mkdir(exist_ok=False, parents=True)
    table = args.run / "panel.tsv"
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=selected[0], delimiter="\t")
        w.writeheader()
        w.writerows(selected)
    for r in selected:
        (args.run / str(r["wt"])).mkdir()
    write_json(
        args.run / "design.json",
        dict(
            pilot=args.pilot,
            example=EXAMPLE,
            panel_sha256=digest(table),
            seed=SEED,
            distances=DISTANCES,
            draws=DRAWS,
            benchmark=BENCHMARK,
            inputs=SOURCES,
            **metadata(),
        ),
    )
    print(f"Selected {len(selected)-1} comparison WTs plus example {EXAMPLE}.")


if __name__ == "__main__":
    main()
