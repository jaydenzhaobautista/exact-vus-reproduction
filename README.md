# Exact VUS evaluation

This code measures how threshold sampling changes VUS scores and detector selection. The NumPy package exposes `sparse_vus` and a full-rank reference, `rank_vus`. Both return VUS-PR and VUS-ROC.

## Setup

Use Python 3.12 and a virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]' -c requirements.txt
```

For the metric alone, install with `python -m pip install .` and use `from exact_vus import sparse_vus`. The analysis and test extras support cached replay and reference checks. The original detector environment is recorded in `requirements-full.txt`. The timing scripts use Unix signals and were tested on an Apple M4 Pro CPU with one numerical-library thread per worker.

## Eight-point example

Run `python examples/perfect_detection.py` after installing the package. At buffer
zero, the three contiguous anomalies rank first, giving an exact PR area of 1.
The two-threshold grid skips rank three, so it includes five false alarms
before it observes full recall and gives an area of 7/12.

## Replay the reported comparisons

```sh
python reproduce.py --cached
python reproduce.py --demo
python reproduce.py --check
```

The first command recomputes cohort, threshold-grid, buffer and timing summaries from `cached/`, checks them against the recorded summaries, and regenerates the three explanatory/result figures. It also recomputes the NAB comparison. `output/replay/runtime_per_workload.csv` reports absolute median/minimum/maximum times and relative ranges for every method and workload. These three-repetition ranges describe observed variation, not confidence intervals. Replay writes only to `output/replay/`, including its `figures/` subdirectory. The demo constructs a perfectly separated rare event and a worse tied detector. The check runs 1,710 small exhaustive cases against the unchanged upstream evaluator, plus curve and API regressions. With the analysis extra and local frozen inputs, set `EXACT_VUS_DATA_ROOT` to the series directory and `EXACT_VUS_SCORE_ROOT` to the score directory, then run `python -m pytest -m external_data` to check two frozen benchmark cases.

`cached/` contains numerical results, raw timing repetitions, and per-output input/score hashes. It contains no raw time series or detector score arrays. Cached replay checks the analysis, not detector inference or fresh timing performance.

## Rerun the experiments

The canonical frozen table is `cached/cohort_completed.csv`. Replay verifies the input digests in `cached/SHA256.json`. Fresh experiments keep resumable per-output records in `results/cohort/` and score arrays in `scores/`. Both are ignored by Git. You can replay and rerun in either order in the same checkout.

```sh
python -m pip install -r requirements-full.txt
python reproduce.py --download
python reproduce.py --experiments
```

The download fetches the pinned TSB-AD source and public univariate data archive. It verifies the archive, all 350 selected data files, and the metric source. The experiment runner computes and saves all 1,400 detector outputs, then runs grid comparisons, buffer checks, numerical verification, timing comparisons, and the direct IOPS reference check. Allow hours and roughly a gigabyte of disk space. Outputs are resumable at the per-series/model level. The 900,000-point LOF case reuses identical nearest-neighbor queries while retaining the full fitted sample; the included verification scripts document the bitwise checks for that optimization.

The separate published-score experiment uses NAB:

```sh
python reproduce.py --download-nab
python reproduce.py --nab
```

Run the TSB-AD download first because NAB uses its buffer-selection function. NAB was archived from its public master branch. The downloader requires the recorded archive hash and stops if the upstream snapshot changes. Per-output hashes in the cached NAB results identify the original score files. A different archive can be supplied explicitly with `NAB_ARCHIVE=/path/to/NAB.zip`; it must retain the `NAB-master/` layout. A fresh upstream snapshot is not guaranteed to reproduce the historical numbers.

### Local inputs and resume

The `experiments` package separates benchmark downloads, detector fitting, grid comparisons, buffer sensitivity and NAB alignment. Run commands from the repository root. The following environment variables let you reuse local files.

| Variable | Expected path |
| --- | --- |
| `VUS_DATA` | Directory containing `TSB-AD-U/` |
| `TSBAD_SOURCE` | Extracted TSB-AD revision containing `TSB_AD/` and `Datasets/` |
| `VUS_SCORES` | Directory containing one folder per detector with one NPY per series |
| `NAB_ARCHIVE` | Original NAB ZIP, including its `NAB-master/` prefix |

With the inputs in place, `python reproduce.py --download` verifies all 350 data hashes and the evaluator source. Use `python -m experiments.detectors` to run only the statistical models. Missing scores are computed and saved under the configured score directory. Choose a separate writable directory to start a fresh run. Completed records in `results/cohort/` are reused only when the input digest, score digest and buffer match.

## Offline neural scoring

Run `python -m experiments.neural_replay` to validate the frozen neural records
with the standard library. `cached/modern/` contains the 350-series manifests
and verified metrics for each model. `cached/seeds/` contains the 700 additional
PatchTST fits and the series hashes used to identify distinct signal-label pairs.

The scoring commands are the authors' offline adaptations. PatchTST fits a
separate reconstruction network per series on its standardized training prefix.
It averages reconstruction errors across overlapping 100-point windows at
stride 50, including a right-aligned final window. Moirai predicts the median
of each 64-point block from the previous 128 points and backcasts the first
two blocks from reversed future contexts. Those backcasts require offline access.

Install `requirements-neural.txt` and the local package in a separate Python 3.12
environment. Use `VUS_DATA` and `TSBAD_SOURCE` for the pinned local inputs described
above and supply the local Moirai snapshot with `--checkpoint`.

```sh
python -m experiments.neural PatchTST --seed 2024 --output-dir /path/to/neural-runs
python -m experiments.neural PatchTST --seed 2025 --output-dir /path/to/neural-runs
python -m experiments.neural PatchTST --seed 2026 --output-dir /path/to/neural-runs
python -m experiments.neural Moirai2 --checkpoint /path/to/local/snapshot --output-dir /path/to/neural-runs
```

Use `--series` with one or more official filenames for a smoke run. The commands
resume local scores in their model and seed directories. A fresh run may produce
different neural scores with different software or hardware. The checkpoint
pins, package versions and frozen record digests are in
`cached/modern/provenance.json`. Results from new runs stay in the chosen
output directory.

## Metric sources and interpretation

The reference is TSB-AD commit `303dffbfc11612995b17b06633f8c9d0ea0e38e5`, `basic_metricor.RangeAUC_volume_opt`. The compiled comparison is dtaianomaly commit `7755553ebb48de483d13429699f5eefd120ba4b8`. `vendor/provenance.json` records source hashes. `vendor/compiled.py` loads the unchanged numerical methods with a small interface shim so the full dtaianomaly package is unnecessary. Third-party license notices are retained under `vendor/` and apply to those upstream files.

Exactness means every distinct score, complete ties, and the reference PR/ROC integration rules, averaged over integer buffer widths. It does not claim equivalence to every library named VUS. The primary comparison covers four statistical detectors, not the entire TSB-AD roster. The NAB check uses a different scoring/labeling protocol but shares some source series with TSB-AD.

## Selection, stratification and timing

Cached replay saves per-series losses and three-seed summaries in `output/replay/loss_by_series.csv` and `seed_results.json`. Sampled ties within 1e-10 receive the best exact score among the tied detectors. Run `python -m experiments.selection --check-inputs` to verify the signal and label hashes against local data. The files in `output/replay/strata/` break down both grids by anomaly prevalence, length, repeated scores and source family. Run `python -m experiments.strata` with the original score arrays to recompute the distinct counts.

The observed real-data times use the evaluator archived at commit `700a0bb`. The compiled all-distinct comparison covers 32 of the 48 workloads (series of at most 25,000 points). Cached replay recomputes `output/replay/scaling.csv` from three timed calls and five separate peak-RSS measurements per method and setting. The memory columns use MiB.

To measure this checkout on Linux or macOS, run `python -m experiments.scaling --smoke` for one setting or omit `--smoke` for all nine. Fresh measurements go to `results/scaling/`. They depend on the machine and installed libraries.
