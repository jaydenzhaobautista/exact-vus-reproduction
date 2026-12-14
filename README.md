# When Threshold Sampling Changes Model Selection in Time-Series Anomaly Detection

**Jeffrey Zhou and Jayden Bautista**, California Institute of Technology

This repository contains the public reproduction code for our paper accepted
at the [AAAI 2027 ASTAD Workshop](https://ismart.ece.mcgill.ca/astad4/).

[Download all 2,800 frozen detector score arrays (ZIP, 689 MB)](https://github.com/jaydenzhaobautista/exact-vus-reproduction/releases/download/frozen-scores-v1/astad-frozen-scores-v1.zip) · [Checksums and release notes](https://github.com/jaydenzhaobautista/exact-vus-reproduction/releases/tag/frozen-scores-v1)

Can evaluating the same anomaly scores at fewer thresholds change which
detector wins? In our four-detector experiment, it did on 19 of 350 time series.

Start with the eight-point example to see how a perfect ranking can lose PR
area. The package computes VUS-PR and VUS-ROC using the reference rules for
event coverage, time buffers, and tied scores. It includes an exact support
sweep for evaluation and a separate full-rank sweep for checking the results.

## Install and run the example

Use Python 3.12 for the pinned reproduction environment. The NumPy evaluator alone supports Python 3.10 and later.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]' -c requirements.txt
python examples/perfect_detection.py
```

All three anomalies rank ahead of the five normal points. At buffer zero,
the exact PR area is 1. The two-threshold grid checks ranks 1 and 8 and skips
rank 3, where all anomalies have been found. By its second check, all five
false alarms have entered, bringing the sampled PR area down to 7/12.

Use `python -m pip install .` for the NumPy evaluator alone. The `analysis` extra installs replay and timing dependencies, `test` installs the test runner and reference dependency, and `training` adds model-fitting dependencies. `requirements-full.txt` records the original detector environment. Use `requirements-neural.txt` in a separate environment for the neural experiments.

## Replay the recorded experiments

```sh
python reproduce.py --check
python reproduce.py --cached
python -m experiments.neural_replay
python -m experiments.report
```

Run these commands to check the evaluator and reproduce the paper from the
records in the repository. They require neither model downloads nor LaTeX.

- `--check` runs 1,710 comparisons against the pinned evaluator and checks
  sampled curves, ties, custom schedules, and invalid inputs.
- `--cached` replays the recorded experiments into `output/replay/`.
  `experiments.neural_replay` checks the frozen neural manifests and metrics.
- `experiments.report` checks 48 table rows against the paper and writes CSVs,
  PDFs, and PNGs to `output/report/`.

| Paper contents | Report output |
| --- | --- |
| Largest detector-selection losses, sampling grids, and stratified errors | `case_results.csv`, `main.csv`, `strata.csv` |
| Real timing workloads, speed ratios, and synthetic scaling | `workload_results.csv`, `runtime_results.csv`, `scaling.csv` |
| Fixed buffer maxima | `buffer_results.csv` |
| Eight-point mechanism, length control, and YAHOO 723 detector comparison | `mechanism`, `failure`, `errors` figures |

`output/replay/seed_results.json` contains the six-detector analyses for all three PatchTST seeds, the training-prefix restriction, and the distinct-series sensitivity check. The statistical cohort contains 1,400 saved detector outputs. Of the 19 winner changes under the uniform 250-rank grid, seven cost more than 0.01 in exact VUS-PR. In the six-detector experiment, the same 17 series change winners at all three PatchTST seeds.

## Verify the original detector outputs

The [score archive](https://github.com/jaydenzhaobautista/exact-vus-reproduction/releases/download/frozen-scores-v1/astad-frozen-scores-v1.zip) contains the original NumPy arrays used to evaluate all 350 TSB-AD-U-Eva series. Each array gives one anomaly score per timestamp after dropping incomplete rows. Higher scores indicate stronger anomalies.

| Detector runs | Arrays |
| --- | ---: |
| Sub-PCA, Sub-IForest, Sub-HBOS and LOF | 1,400 |
| Moirai 2.0 and PatchTST at seed 2024 | 700 |
| PatchTST at seeds 2025 and 2026 | 700 |

After installation, run these commands from the repository root. You can also download the ZIP through the link above and skip the first command. Leave the ZIP compressed.

```sh
curl -fL -O https://github.com/jaydenzhaobautista/exact-vus-reproduction/releases/download/frozen-scores-v1/astad-frozen-scores-v1.zip
python -m experiments.frozen_scores astad-frozen-scores-v1.zip
```

The check verifies the ZIP checksum and all 2,800 files against the original SHA-256 hashes in `cached/`. Inside the ZIP, `manifest.csv` maps each array to its benchmark filename, detector, PatchTST seed, series length and maximum buffer width.

To recompute VUS directly from these scores, download the benchmark labels and run the evaluator. This checks 14,000 recorded values without training models or downloading weights.

```sh
python reproduce.py --download
python -m experiments.frozen_scores astad-frozen-scores-v1.zip --evaluate
```

The check compares exact, 250-rank and 1,000-rank PR and ROC values for the 2,100 primary and neural outputs. For the 700 additional PatchTST fits, it checks the two recorded values, exact and 250-rank PR. The separate NAB experiment uses the original public NAB archive.

## Run fresh experiments

Use local benchmark inputs when available. `VUS_DATA` points to the directory containing `TSB-AD-U/`, `TSBAD_SOURCE` to the pinned checkout containing `TSB_AD/` and `Datasets/`, `VUS_SCORES` to the detector score directories, and `NAB_ARCHIVE` to the frozen archive. Use `python reproduce.py --download` to prepare or verify the benchmark, `--download-nab` for NAB, `--experiments` for the statistical suite, and `--nab` for the NAB comparison. New runs write resumable records under `results/`.

To verify two real cases against saved scores, set `EXACT_VUS_DATA_ROOT` to the directory of benchmark CSVs and `EXACT_VUS_SCORE_ROOT` to the directory of per-model NPY files, then run `python -m pytest -m external_data`.

The neural scores are the authors' offline adaptations. PatchTST standardizes by the training prefix and averages overlapping reconstruction errors. Moirai forecasts 64-point blocks from 128 points of context and uses reversed future contexts for the first two blocks. That alignment assumes offline access.

```sh
python -m experiments.neural PatchTST --seed 2024
python -m experiments.neural PatchTST --seed 2025
python -m experiments.neural PatchTST --seed 2026
python -m experiments.neural Moirai2 --checkpoint /path/to/local/snapshot
```

Use `--series` for selected filenames and `--output-dir` for a separate run. The default is `results/neural/`. The original output hashes and model dependencies are recorded in `cached/modern/` and `cached/seeds/`. Neural retraining can produce different outputs across software builds and hardware. Use the frozen records to reproduce the reported measurements.

## Provenance and citation

The pinned TSB-AD evaluator is from revision `303dffbfc11612995b17b06633f8c9d0ea0e38e5`. The compiled dtaianomaly evaluator is from `7755553ebb48de483d13429699f5eefd120ba4b8`. Source hashes and third-party license notices are in `vendor/`. The Moirai checkpoint is licensed CC BY-NC 4.0 by its original authors. The score release excludes raw benchmark series, labels and model weights.

Recorded timings describe an Apple M4 Pro and the stated thread limits. The real timing record covers 48 workloads and the scaling record covers nine settings. Use `python -m experiments.scaling --smoke` for a local numerical check. Fresh timing and memory measurements depend on the machine.

See [CITATION.cff](CITATION.cff) for author and title metadata.
