"""Build exact-distance libraries and the WT 5353 density grid on a CPU."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import fujisampler as fs

from study import (
    DISTANCES,
    EXAMPLE,
    DRAWS,
    BENCHMARK,
    SEED,
    LENGTH,
    digest,
    metadata,
    require,
    save_npz,
    tasks,
    write_json,
)

MEAN = LENGTH * 0.75
SD = np.sqrt(LENGTH * 0.75 * 0.25)
MARGIN = 0.001
SPACING = 0.5


def geometry(ref, theta):
    mismatch = np.arange(4) != ref[:, None]
    landscape = fs.Landscape(thetas=[theta, (mismatch - 0.75) / SD], alphabet="dna")
    base = theta[np.arange(LENGTH), ref]
    effects = (theta - base[:, None])[mismatch].reshape(LENGTH, 3)
    lo = base.sum() + np.r_[0.0, np.cumsum(np.sort(effects.min(1)))]
    hi = base.sum() + np.r_[0.0, np.cumsum(np.sort(effects.max(1))[::-1])]
    return landscape, lo, hi


def targets(landscape, d, lo, hi):
    """Walk from the midpoint in steps of half a local marginal activity SD."""
    z = (d - MEAN) / SD
    mid = (lo + hi) / 2
    margin = MARGIN * (hi - lo)
    left, right = lo + margin, hi - margin
    require(left < right, "Degenerate interval")
    points = [left, mid, right]
    for direction in (-1, 1):
        a = mid
        while True:
            step = SPACING * np.sqrt(landscape.covariance([a, z])[0, 0])
            require(step > 0 and len(points) < 5000, "Invalid target spacing")
            a += direction * step
            if not left < a < right:
                break
            points.append(a)
    return np.column_stack((np.sort(points), np.full(len(points), z)))


def random_mutants(ref, d, n, rng):
    # The d smallest of independent continuous random keys give a uniform subset.
    keys = rng.random((n, len(ref)))
    pos = np.argpartition(keys, d - 1, axis=1)[:, :d]
    x = np.tile(ref, (n, 1))
    x[np.arange(n)[:, None], pos] = (ref[pos] + rng.integers(1, 4, size=pos.shape)) % 4
    return x


def benchmark(ref, d, rng):
    if d == 1:
        pos, bases = np.where(np.arange(4) != ref[:, None])
        x = np.tile(ref, (len(pos), 1))
        x[np.arange(len(pos)), pos] = bases
        return x, len(pos)
    seen = {}
    proposed = 0
    while len(seen) < BENCHMARK:
        batch = random_mutants(ref, d, BENCHMARK - len(seen), rng)
        proposed += len(batch)
        seen.update((row.tobytes(), row) for row in batch)
    return np.array(list(seen.values())), proposed


def seed(wt, d, stream):
    return int(np.random.SeedSequence([SEED, wt, d, stream]).generate_state(1)[0])


def draw(folder, wt, d, ref, theta, landscape, lo, hi, ism_hash):
    start = perf_counter()
    seeds = {name: seed(wt, d, k) for k, name in enumerate(["fuji", "random", "benchmark"])}
    pts = targets(landscape, d, lo, hi)
    placement = perf_counter()
    # Include every possible activity at Hamming distance d.
    left, right = theta.min(axis=1).sum() - 1, theta.max(axis=1).sum() + 1
    bottom, top = (d + np.array([-0.5, 0.5]) - MEAN) / SD
    region = [(left, bottom), (right, bottom), (right, top), (left, top)]
    sampler = landscape.region_spanning_sampler(targets=pts, region=region)
    built = perf_counter()
    lib = sampler.sample(DRAWS, batch_size=DRAWS, min_efficiency=0.0001, seed=seeds["fuji"])
    sampled = perf_counter()
    require(len(lib.indices) == DRAWS and sampler.last_accepted >= DRAWS, "Incomplete FujiSampler library")
    np.testing.assert_allclose(sampler.last_efficiency, sampler.last_accepted / sampler.last_proposed)
    random = random_mutants(ref, d, DRAWS, np.random.default_rng(seeds["random"]))
    matched = perf_counter()
    bench, candidates = benchmark(ref, d, np.random.default_rng(seeds["benchmark"]))
    generated = perf_counter()
    x = np.concatenate([lib.indices, random, bench]).astype(np.uint8)
    require(x.max() < 4 and ((x != ref).sum(1) == d).all(), "Distance mismatch")
    dna, idx = np.unique(x.view(f"V{LENGTH}").ravel(), return_inverse=True)
    dna = dna.view(np.uint8).reshape(-1, LENGTH)
    idx = idx.astype(np.int32).ravel()
    fuji, control, calibration = np.split(idx, [DRAWS, 2 * DRAWS])
    z = theta[np.arange(LENGTH), dna].sum(1)
    require(z.min() >= lo - 1e-7 and z.max() <= hi + 1e-7, "Out of bounds")
    np.testing.assert_allclose(lib.phi[:, 0], z[fuji], atol=1e-7, rtol=0)
    np.testing.assert_allclose(lib.phi[:, 1] * SD + MEAN, d, atol=1e-7, rtol=0)
    path = folder / f"d{d}.npz"
    save_npz(
        path,
        ism_hash=ism_hash,
        dna=dna,
        fuji=fuji,
        random=control,
        benchmark=calibration,
        additive_z=z,
        lo=lo,
        hi=hi,
        targets=pts,
        weights=sampler.weights,
        betas=sampler.betas,
        covs=sampler.covs,
    )
    return dict(
        wt=wt,
        distance=d,
        seeds=seeds,
        targets=len(pts),
        proposed=sampler.last_proposed,
        accepted=sampler.last_accepted,
        benchmark_proposed=candidates,
        distinct=len(dna),
        placement_s=placement - start,
        build_s=built - placement,
        sampling_s=sampled - built,
        random_s=matched - sampled,
        benchmark_s=generated - matched,
        seconds=perf_counter() - start,
        sha256=digest(path),
    )


def density(folder, landscape, lo, hi):
    """Transform log density from standardized distance to substitutions."""
    distances = np.arange(1, LENGTH)
    grid = lo[1:-1, None] + (hi - lo)[1:-1, None] * np.linspace(MARGIN, 1 - MARGIN, 161)
    rho = np.array(
        [
            landscape.log_density(np.column_stack((x, np.full(len(x), (d - MEAN) / SD))))
            for d, x in zip(distances, grid)
        ]
    ) - np.log(SD)
    require(np.isfinite(rho).all(), "Nonfinite saddle-point density")
    save_npz(
        folder / "density.npz", grid=grid, distance=distances, lo=lo[1:-1], hi=hi[1:-1], log_rho=rho
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--wt", type=int, nargs="+")
    p.add_argument(
        "--density", action="store_true", help="Only compute the density grid for the example."
    )
    args = p.parse_args()
    pkg = Path(fs.__file__).resolve().parent
    info = dict(
        **metadata(),
        package_version=version("fujisampler"),
        package_files={f.name: digest(f) for f in sorted(pkg.glob("*.py"))},
        scipy=scipy.__version__,
        spacing=SPACING,
        margin=MARGIN,
    )
    for wt, ref, folder in tasks(args.run, [EXAMPLE] if args.density else args.wt):
        start = perf_counter()
        ism_hash = digest(folder / "ism.npz")
        require(ism_hash == json.loads((folder / "ism.json").read_text())["sha256"], "ISM mismatch")
        with np.load(folder / "ism.npz") as ism:
            theta = ism["theta"]
            np.testing.assert_array_equal(ref, ism["ref"])
        landscape, lo, hi = geometry(ref, theta)
        if args.density:
            density(folder, landscape, lo, hi)
            write_json(
                folder / "density.json",
                dict(
                    **info,
                    ism_hash=ism_hash,
                    sha256=digest(folder / "density.npz"),
                    seconds=perf_counter() - start,
                ),
            )
            continue
        results = []
        for d in DISTANCES:
            print(f"WT {wt}, distance {d}", flush=True)
            results.append(draw(folder, wt, d, ref, theta, landscape, lo[d], hi[d], ism_hash))
        write_json(
            folder / "sample.json",
            dict(**info, ism_hash=ism_hash, rows=results, seconds=perf_counter() - start),
        )


if __name__ == "__main__":
    main()
