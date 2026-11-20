# Exact VUS evaluation

This code measures how threshold sampling changes VUS scores and detector selection. `sparse_vus.py` integrates the pinned TSB-AD metric at every distinct score without evaluating every threshold separately. It returns both VUS-PR and VUS-ROC. The release includes source code and numerical experiment records, including the cases where sampling does not change the selected detector.

## Setup

Use Python 3.12 and a virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The experiments used an Apple M4 Pro CPU with one numerical-library thread per worker. The timing scripts use Unix signals and were tested on macOS. `requirements-full.txt` records the original detector environment; the smaller requirements file is enough for cached analysis, the synthetic demo, and evaluator checks.

## Replay the reported comparisons

```sh
python reproduce.py --cached
python reproduce.py --demo
python reproduce.py --check
```

The first command recomputes cohort, threshold-grid, buffer and timing summaries from `cached/`, checks them against the recorded summaries, and regenerates the three explanatory/result figures. It also recomputes the NAB comparison. `results/runtime_per_workload.csv` reports absolute median/minimum/maximum times and relative ranges for every method and workload. These three-repetition ranges describe observed variation, not confidence intervals. Outputs appear in `results/` and `output/figures/`. The demo constructs a perfectly separated rare event and a worse tied detector. The check runs 1,710 small exhaustive cases against the unchanged upstream evaluator and checks invalid inputs.

`cached/` contains numerical results, raw timing repetitions, and per-output input/score hashes. It contains no raw time series or detector score arrays. Cached replay checks the analysis, not detector inference or fresh timing performance.

## Rerun the experiments

Start from a fresh checkout so `results/cohort/` does not contain the cached-analysis records.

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

## Metric sources and interpretation

The reference is TSB-AD commit `303dffbfc11612995b17b06633f8c9d0ea0e38e5`, `basic_metricor.RangeAUC_volume_opt`. The compiled comparison is dtaianomaly commit `7755553ebb48de483d13429699f5eefd120ba4b8`. `vendor/provenance.json` records source hashes. `load_compiled_baseline.py` loads the unchanged numerical methods with a small interface shim so the full dtaianomaly package is unnecessary. Third-party license notices are retained under `vendor/` and apply to those upstream files.

Exactness means every distinct score, complete ties, and the reference PR/ROC integration rules, averaged over integer buffer widths. It does not claim equivalence to every library named VUS. The primary comparison covers four statistical detectors, not the entire TSB-AD roster. The NAB check uses a different scoring/labeling protocol but shares some source series with TSB-AD.
