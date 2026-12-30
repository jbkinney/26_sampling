# Regenerate the DeepSTARR inputs for Figures 5 and S4

The [panel notebooks](../README.md#generate-the-panels) use the saved
plotting files. Run the analysis below only to generate a new set.

## Inputs and environments

Run all commands from the repository root. The root uv project handles
sampling, summaries and plots. [inference](inference/pyproject.toml) uses
a separate Python 3.11 environment with TensorFlow 2.17 and Keras 3.6.

```sh
uv sync --locked
uv sync --locked --project deepstarr_analysis/inference
uv run --locked python deepstarr_analysis/download.py
```

The download script uses curl and checks each file against
[inputs.json](inputs.json). The held-out sequences come from the
[DeepSTARR release](https://zenodo.org/records/5502060). The two-output
model and weights come from the DeepSTARR checkpoint distributed with SEAM.
If the files are already in `downloads/`, the script verifies their hashes
without downloading them again.

## Four-sequence pilot

Choose a new run directory. The pilot includes example 5353 and comparison
sequences 20605, 23604 and 26049. IDs are zero-based FASTA row numbers.
The pilot uses all 19 distances and the full number of draws. It took about
four minutes on an Apple M4 Pro using CPU inference.

```sh
RUN=runs/pilot
uv run --locked python deepstarr_analysis/study.py "$RUN" downloads/Sequences_Test.fa --pilot
uv run --locked --project deepstarr_analysis/inference python deepstarr_analysis/deepstarr.py ism "$RUN" downloads
uv run --locked python deepstarr_analysis/sample.py "$RUN"
uv run --locked python deepstarr_analysis/sample.py "$RUN" --density
uv run --locked --project deepstarr_analysis/inference python deepstarr_analysis/deepstarr.py score "$RUN" downloads
uv run --locked python deepstarr_analysis/summarize.py "$RUN"
uv run --locked python deepstarr_analysis/export_figures.py "$RUN" "$RUN/plot_data"
```

The run directory contains the selected panel, per-sequence predictions,
libraries, scores and summary tables. The exporter verifies the recorded
hashes before writing the three [plotting inputs](../figures/data/README.md)
to `plot_data/`. The pilot produces 228 metric rows. To inspect those results
interactively, pass `"../runs/pilot/plot_data"` to `load_data()` in either
DeepSTARR notebook. Pilot plots go to `figures/raw/pilot/`.

## Full run

Choose a different directory and omit `--pilot` from the first command.
The full analysis includes 1,000 comparison sequences and example 5353.
The sampling, ISM and scoring scripts accept `--wt` followed by one or more
indices for separate jobs. Finish each stage for all sequences before
summarizing. Compute the density grid once for 5353. Inference defaults to
CPU. Use `--device GPU` with a compatible TensorFlow installation.

The reference files preserve the original run. Small numerical differences
in neural network predictions can change which draws pass the sampling
constraint. When checking the sampling code alone, use the stored `ref` and
`theta` from `deepstarr_wt5353.npz`. With those inputs, the locked sampling
environment reproduced the saved additive scores at all seven plotted
distances on the test machine.
