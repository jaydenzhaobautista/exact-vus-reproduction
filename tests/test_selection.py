"""Selection loss when a sampled grid cannot distinguish two detectors."""

import numpy as np
import pytest

pytest.importorskip("pandas")
from experiments.selection import TOL, analyze, selection_loss
from experiments.inputs import CACHED


def test_tie_credits_highest_exact_value_in_any_order():
    # YAHOO 693. The three sampled scores tie, but exact PR separates them.
    exact = np.array([[0.750, 1.000, 0.550], [0.750, 1.000, 0.550]])
    sampled = np.array([[0.5, 0.5 - TOL / 2, 0.5], [0.5, 0.5 - 2 * TOL, 0.5]])
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        np.testing.assert_allclose(
            selection_loss(exact[:, order], sampled[:, order]), [0.0, 0.25]
        )


def test_missing_score_cannot_win():
    with pytest.raises(ValueError, match="nonfinite"):
        selection_loss([[1, 0.75]], [[0.5, np.nan]])


def test_frozen_selection_counts(tmp_path):
    stats = analyze(CACHED, tmp_path)
    keys = ["statistical", "2024", "2025", "2026"]
    assert [stats[key]["changes"] for key in keys] == [19, 23, 21, 21]
    assert [stats[key]["gt01"] for key in keys] == [7, 8, 8, 7]
    assert stats["2024"]["extra_possible"] == 1
    assert stats["2024"]["neural_reversals"] == 13
    assert stats["2024"]["neural_mae"] == pytest.approx(
        {"PatchTST": 0.02411, "Moirai2": 0.02535}, abs=5e-6
    )
    assert stats["2024_clean"]["series"] == 315
    assert stats["2024_clean"]["changes"] == 22
    assert stats["distinct_pairs"]["n"] == 336
    assert stats["across_seeds"]["changes_all"] == 17
    assert stats["across_seeds"]["losses_gt_01_all"] == 6
