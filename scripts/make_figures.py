"""Execute the requested figure notebooks in separate kernels."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
NOTEBOOKS = {
    "fig1_systems": ("fig1/lac_activity_model", "fig1/gb1_energy_models"),
    "fig2_random": ("fig2/random",),
    "fig3_libraries": ("fig3/libraries",),
    "fig4_benchmark": ("fig4/benchmark",),
    "fig5_deepstarr": ("fig5/fig5_deepstarr",),
    "figS1_S3_lac": ("si/lac_target_placement", "si/lac_cumulants"),
    "figS2_gb1": ("si/gb1_target_placement",),
    "figS4_deepstarr": ("si/deepstarr",),
}
NUMBERS = {
    number: name
    for name in NOTEBOOKS
    for number in name.removeprefix("fig").split("_")[:-1]
}


def execute(name, rerun):
    destination = ROOT / "runs" / "notebooks"
    destination.mkdir(parents=True, exist_ok=True)
    outputs = [FIGURES / "raw" / f"{stem}.pdf" for stem in NOTEBOOKS[name]]
    previous = {p: p.stat().st_mtime_ns if p.exists() else None for p in outputs}
    start = perf_counter()
    subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
         "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=-1",
         "--output-dir", str(destination), name + ".ipynb"],
        cwd=FIGURES, check=True,
        env=dict(os.environ, RERUN_BENCHMARK=str(int(rerun)), JUPYTER_PREFER_ENV_PATH="1"),
    )
    for path in outputs:
        if not path.is_file() or not path.stat().st_size or path.stat().st_mtime_ns == previous[path]:
            raise RuntimeError(f"Missing or unchanged output: {path}")
    print(f"{name} finished in {perf_counter() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=str.upper, help="1–5 or S1–S4 (default: all)")
    parser.add_argument("--rerun-benchmark", action="store_true", help="Remeasure Figure 4")
    args = parser.parse_args()
    invalid = set(args.figures) - NUMBERS.keys()
    if invalid:
        parser.error(f"Unknown figure numbers: {sorted(invalid)}")
    if args.rerun_benchmark and args.figures and "4" not in args.figures:
        parser.error("--rerun-benchmark requires Figure 4")
    for name in dict.fromkeys(NUMBERS[n] for n in (args.figures or NUMBERS)):
        execute(name, args.rerun_benchmark)


if __name__ == "__main__":
    main()
