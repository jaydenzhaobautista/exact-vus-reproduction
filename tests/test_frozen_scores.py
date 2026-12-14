"""Fast checks that do not require the release download or any model weights."""

import hashlib
import io
from zipfile import ZipFile

import numpy as np
import pytest

from experiments.frozen_scores import check_metrics, read_score, records


def test_all_series_have_the_same_eight_detector_runs():
    groups = records()
    assert len(groups) == 350
    for group in groups.values():
        assert {(r["model"], r["patchtst_seed"]) for r in group.values()} == {
            ("Sub_PCA", ""),
            ("Sub_IForest", ""),
            ("Sub_HBOS", ""),
            ("LOF", ""),
            ("Moirai2", ""),
            ("PatchTST", "2024"),
            ("PatchTST", "2025"),
            ("PatchTST", "2026"),
        }


def test_score_check_uses_the_original_npy_bytes():
    buf = io.BytesIO()
    np.save(buf, np.array([0.2, 0.9, 0.3]))
    data = buf.getvalue()
    row = {"n": "3", "score_sha256": hashlib.sha256(data).hexdigest()}
    with ZipFile(io.BytesIO(), "w") as z:
        z.writestr("original.npy", data)
        z.writestr("changed.npy", data[:-1] + bytes([data[-1] ^ 1]))
        np.testing.assert_array_equal(
            read_score(z, "original.npy", row), [0.2, 0.9, 0.3]
        )
        with pytest.raises(ValueError, match="checksum"):
            read_score(z, "changed.npy", row)


def test_repeated_seed_comparison_checks_both_reported_values():
    scores = np.array([0.2, 0.9, 0.3])
    labels = np.array([0, 1, 0])
    row = {"buffer": "0", "exact_pr": "1", "k250_pr": "1"}
    assert check_metrics(labels, scores, row, "fixture") == (2, 0.0)
    row["k250_pr"] = "0.8"
    with pytest.raises(ValueError, match="k250_pr"):
        check_metrics(labels, scores, row, "fixture")
