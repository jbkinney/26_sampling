# Figure notebooks for FujiSampler

These notebooks generate the plots for Figures 1–5 and S1–S4 in *Maximum-entropy
libraries of biological sequences under additive constraints* by Zhihan Liu
and Justin B. Kinney. They produce individual panels and groups of panels.
The diagrams in Figure 1A, C, E and F and the final layouts are separate
from the notebook outputs.

[FujiSampler](https://github.com/jbkinney/fujisampler) supplies the sampling
algorithms and the lac and GB1 model parameters. The locked environment installs
FujiSampler 0.1.0 from PyPI. All other plotting inputs are in
[figures/data](figures/data/README.md).

## View the plots and data tables

| Figure | Plot | Files | Source |
| --- | --- | --- | --- |
| 1B | lac promoter activity | [PDF](figures/raw/fig1/lac_activity_model.pdf) | [Notebook](figures/fig1_systems.ipynb) |
| 1D | GB1 energy models | [PDF](figures/raw/fig1/gb1_energy_models.pdf) | [Notebook](figures/fig1_systems.ipynb) |
| 2 | Random sampling | [PDF](figures/raw/fig2/random.pdf) · [PNG](figures/raw/fig2/random.png) | [Notebook](figures/fig2_random.ipynb) |
| 3 | Sampled libraries | [PDF](figures/raw/fig3/libraries.pdf) · [PNG](figures/raw/fig3/libraries.png) | [Notebook](figures/fig3_libraries.ipynb) |
| 4 | Benchmark | [PDF](figures/raw/fig4/benchmark.pdf) · [PNG](figures/raw/fig4/benchmark.png) | [Notebook](figures/fig4_benchmark.ipynb) |
| 5 | DeepSTARR example | [PDF](figures/raw/fig5/fig5_deepstarr.pdf) · [PNG](figures/raw/fig5/fig5_deepstarr.png) | [Notebook](figures/fig5_deepstarr.ipynb) |
| S1 | lac target placement | [PDF](figures/raw/si/lac_target_placement.pdf) | [Notebook](figures/figS1_S3_lac.ipynb) |
| S2 | GB1 target placement | [PDF](figures/raw/si/gb1_target_placement.pdf) | [Notebook](figures/figS2_gb1.ipynb) |
| S3 | lac cumulants | [PDF](figures/raw/si/lac_cumulants.pdf) | [Notebook](figures/figS1_S3_lac.ipynb) |
| S4 | DeepSTARR comparison | [PDF](figures/raw/si/deepstarr.pdf) · [PNG](figures/raw/si/deepstarr.png) | [Notebook](figures/figS4_deepstarr.ipynb) |

View the Figure 4 benchmark tables for [lac](figures/data/benchmark_results_lac.csv)
and [GB1](figures/data/benchmark_results_gb1.csv) on GitHub, or download the
[DeepSTARR metrics for Figures 5 and S4](figures/data/deepstarr_library_metrics.csv.gz)
(compressed CSV). The [data notes](figures/data/README.md) describe the columns and units.

## Generate the panels

Install [uv](https://docs.astral.sh/uv/) and run these commands from the
repository root. The first command sets up Python 3.12 and its dependencies.

```sh
uv sync --locked
uv run --locked python scripts/make_figures.py
```

An initial run took about three minutes on an Apple M4 Pro. Figure 3 took
most of that time. Rerunning a notebook overwrites its tracked plots in
`figures/raw/`. Git ignores the cached arrays in `figures/cache/` and the
executed notebook copies in `runs/notebooks/`. Remove the relevant cached
arrays after changing simulation settings.

The default run uses the saved benchmark and DeepSTARR results.
It requires neither TensorFlow nor a GPU.

Pass one or more figure numbers to run a subset. For example, the following
command generates Figure 4 and both plots in the shared S1 and S3 notebook.

```sh
uv run --locked python scripts/make_figures.py 4 S1
```

For interactive use, run `uv run --locked --group interactive jupyter lab`.
Open a notebook under `figures/` and run its cells in order with the project's
Python kernel. Figures 3 and S2 share a cache. Run them sequentially.

## Recompute the measurements

To repeat the Figure 4 benchmark, run the following command.

```sh
uv run --locked python scripts/make_figures.py 4 --rerun-benchmark
```

This run writes new CSVs and timing settings to `runs/benchmark/` and redraws
the Figure 4 panel using those measurements. Five rounds took about 84 seconds
on an Apple M4 Pro. Timing and the number of accepted draws depend on the
machine and its workload. Run Figure 4 again without the flag to restore the
plot from the reference CSVs.

See [DeepSTARR analysis](deepstarr_analysis/README.md) to regenerate the
inputs for Figures 5 and S4. Use `uv run --locked python -m pytest -q` to test
the benchmark code, analysis scripts and plotting inputs.

## License

The [MIT license](LICENSE) applies to the original code. See the
[data notes](figures/data/README.md) for sources and attribution.
