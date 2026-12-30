# Plotting inputs

The notebooks read the lac promoter parameters (Kinney et al., 2010 and
Tareen et al., 2022) and GB1 energy parameters (Olson et al., 2014 and
Otwinowski, 2018) from [FujiSampler](https://github.com/jbkinney/fujisampler).
Figure 1 also reads the position labels from the installed package.

## Figure 4

`benchmark_results_lac.csv` and `benchmark_results_gb1.csv` contain the
measurements used in Figure 4. Each row summarizes five runs for one
combination of sampling mode, target and method. Three methods were tested
on seven lac tasks and nine GB1 tasks. The columns report accepted counts,
milliseconds per accepted sequence, log10 time, pairwise Hamming distances,
and trait errors and spreads relative to a reference sample. The suffixes
`_mean` and `_std` summarize runs. The first and second GB1 traits are
binding and folding energy, respectively.

The [benchmark notebook](../fig4_benchmark.ipynb) defines the tasks, timing
and aggregation. [benchmark_methods.py](../benchmark_methods.py) implements
the comparison algorithms. The two CSV checksums are in
[test_figures.py](../../tests/test_figures.py). See the
[benchmark command](../../README.md#recompute-the-measurements) for reruns.

## Figures 5 and S4

- `deepstarr_wt5353.npz` contains example 5353, its model coefficients,
  density grid, and paired additive predictions and neural network scores at
  seven distances. For example, `fuji_z_15` and `fuji_dev_15` are in the same
  draw order. Use `mu + sigma * z` to convert an additive Z-score to log2
  enrichment.
- `deepstarr_library_metrics.csv.gz` contains 57,057 rows for 1,001 wild types,
  19 distances and three libraries. The row key is `wt, distance, library`.
  The score quantiles and mean absolute error use log2 enrichment. Pearson
  correlation is dimensionless.
- `deepstarr_manifest.json` records the original run, including the example
  coordinates, sample sizes, file hashes and software revision.
  [deepstarr_figures.py](../deepstarr_figures.py) verifies the files and
  checks the row keys and draw counts before plotting.

The manifest describes the reference run. The current sampling script
expresses the distance constraint as a polygon for FujiSampler 0.1.0.
New exports record the installed version and package file hashes separately
from the analysis revision. See the [analysis instructions](../../deepstarr_analysis/README.md)
for the DeepSTARR and SEAM sources, input checksums and regeneration commands.
Upstream data and model files retain their original terms.
