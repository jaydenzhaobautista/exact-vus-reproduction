# When Threshold Sampling Changes Model Selection in Time-Series Anomaly Detection

**Jeffrey Zhou and Jayden Bautista**, California Institute of Technology

Can evaluating the same anomaly scores at fewer thresholds change which
detector wins? In our four-detector experiment, it did on 19 of 350 time series.
This repository contains the code and saved measurements for our camera-ready
AAAI-27 ASTAD workshop manuscript (paper 31). It is a private review candidate.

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

The pinned TSB-AD evaluator is from revision `303dffbfc11612995b17b06633f8c9d0ea0e38e5`. The compiled dtaianomaly evaluator is from `7755553ebb48de483d13429699f5eefd120ba4b8`. Source hashes and third-party license notices are in `vendor/`. The Moirai checkpoint is licensed CC BY-NC 4.0 by its original authors. Raw series, score arrays, and checkpoints are external inputs.

Recorded timings describe an Apple M4 Pro and the stated thread limits. The real timing record covers 48 workloads and the scaling record covers nine settings. Use `python -m experiments.scaling --smoke` for a local numerical check. Fresh timing and memory measurements depend on the machine.

See [CITATION.cff](CITATION.cff) for author and title metadata.
