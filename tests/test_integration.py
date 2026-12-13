import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from exact_vus import rank_vus, sparse_vus
from exact_vus.exact import buffer_areas
from vendor import reference_metric
from verify_exhaustive import TOLERANCE, exhaustive_rows

ROOT = Path(__file__).resolve().parents[1]


def test_all_1710_cases_against_pinned_reference():
    rows = list(exhaustive_rows())
    assert len(rows) == 1710
    worst = max(rows, key=lambda row: row["max_error"])
    assert worst["max_error"] < TOLERANCE, worst


@pytest.mark.parametrize("metric", [rank_vus, sparse_vus])
@pytest.mark.parametrize(
    ("labels", "scores", "width"),
    [
        ([[0, 1]], [1, 0], 0), ([0, 1], [1], 0), ([0, 1], [1, np.inf], 0),
        ([0, np.nan], [1, 0], 0), ([0, 257], [1, 0], 0), ([0, 0], [1, 0], 0),
        ([0, 1], [1, 0], -1), ([0, 1], [1, 0], 1.5),
    ],
)
def test_invalid_metric_input(metric, labels, scores, width):
    with pytest.raises(ValueError):
        metric(labels, scores, width)


@pytest.mark.parametrize("count", [1, 2, 5, 11])
def test_complete_sampled_curves_with_overlapping_shoulders_and_ties(count):
    labels = np.array([1, 0, 0, 1, 0, 1])
    scores = np.array([3.0, 3.0, 1.0, 2.0, 3.0, 0.0])
    width = 4
    tpr, fpr, precision, _, roc, pr = reference_metric().RangeAUC_volume_opt(
        labels, scores, width, count
    )
    full = rank_vus(labels, scores, width, threshold_count=count, return_curves=True)
    for observed, expected in zip(full["curves"], zip(tpr, fpr, precision)):
        np.testing.assert_allclose(observed[:2], expected[:2], atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(observed[2], expected[2], atol=TOLERANCE, rtol=0)
    sparse = sparse_vus(labels, scores, width, sample_counts=(count,))
    for result in (full, sparse["sampled"][count]):
        np.testing.assert_allclose(
            [result["vus_pr"], result["vus_roc"]], [pr, roc], atol=TOLERANCE, rtol=0
        )


def test_support_sweep_integrates_normal_only_ranks_in_roc_and_pr():
    labels = [0, 1, 1, 0, 0]
    scores = [5, 4, 2, 3, 1]
    exact = sparse_vus(labels, scores)
    assert exact["support_points"] == 2
    assert exact["vus_pr"] == pytest.approx(1 / 2)
    assert exact["vus_roc"] == pytest.approx(1 / 2)
    sampled = sparse_vus(labels, scores, rank_schedules={"custom": [1, 2, 2, 5]})
    assert sampled["sampled"]["custom"]["vus_pr"] == pytest.approx(9 / 20)
    assert sampled["sampled"]["custom"]["vus_roc"] == pytest.approx(1 / 2)


def test_support_returns_the_same_pr_for_each_width():
    labels = [0, 1, 0, 1, 0, 0]
    scores = [4, 3, 4, 2, 2, 1]
    sparse = buffer_areas(labels, scores, 4, sample_counts=(3,))
    full = rank_vus(labels, scores, 4)
    sampled = rank_vus(labels, scores, 4, threshold_count=3)
    np.testing.assert_allclose(sparse["per_buffer_pr"], full["per_buffer_pr"], atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(
        sparse["per_buffer_sampled"][3], sampled["per_buffer_pr"], atol=TOLERANCE, rtol=0
    )


@pytest.mark.external_data
@pytest.mark.parametrize(("series", "model"), [("260_", "Sub_PCA"), ("331_", "LOF")])
def test_frozen_benchmark_outputs(series, model):
    data_root = os.environ.get("EXACT_VUS_DATA_ROOT")
    score_root = os.environ.get("EXACT_VUS_SCORE_ROOT")
    if not data_root or not score_root:
        pytest.skip("Set EXACT_VUS_DATA_ROOT and EXACT_VUS_SCORE_ROOT to local frozen inputs.")

    with (ROOT / "cached/cohort_completed.csv").open(newline="") as stream:
        row, = [row for row in csv.DictReader(stream) if row["file"].startswith(series) and row["model"] == model]
    data_file = Path(data_root) / row["file"]
    score_file = Path(score_root) / model / Path(row["file"]).with_suffix(".npy")
    for path, field in [(data_file, "data_sha256"), (score_file, "score_sha256")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row[field]

    # Match the original detector input reader's handling of incomplete rows.
    import pandas as pd

    labels = pd.read_csv(data_file).dropna()["Label"].to_numpy(int)
    scores = np.load(score_file, allow_pickle=False)
    for metric in (rank_vus, sparse_vus):
        result = metric(labels, scores, int(row["buffer"]), sample_counts=(250, 1000))
        for kind in ("pr", "roc"):
            assert result[f"vus_{kind}"] == pytest.approx(float(row[f"exact_{kind}"]), abs=TOLERANCE, rel=0)
            for count in (250, 1000):
                expected = float(row[f"k{count}_{kind}"])
                assert result["sampled"][count][f"vus_{kind}"] == pytest.approx(expected, abs=TOLERANCE, rel=0)


def test_perfect_detection_example(capsys):
    from examples.perfect_detection import main

    main()
    exact, sampled, _ = capsys.readouterr().out.splitlines()
    assert float(exact.rsplit(" ", 1)[-1]) == pytest.approx(1)
    assert float(sampled.split(": ")[1].split()[0]) == pytest.approx(7 / 12, abs=1e-12, rel=0)
