import numpy as np
import pytest

from exact_vus import rank_vus, sparse_vus
from exact_vus.thresholds import ScoreRanks, custom_counts, geometric_counts, uniform_counts


def test_tied_blocks_enter_whole_and_preserve_repetitions():
    ranks = ScoreRanks(np.array([4.0, 2.0, 4.0, 1.0, 2.0]))
    np.testing.assert_array_equal(ranks.order, [0, 2, 1, 4, 3])
    np.testing.assert_array_equal(ranks.positions, [0, 2, 1, 4, 3])
    np.testing.assert_array_equal(ranks.block_ends, [2, 4, 5])
    np.testing.assert_array_equal(ranks.include_ties(uniform_counts(5, 7)), [2, 2, 2, 4, 4, 4, 5])


def test_uniform_counts_follow_upstream_truncation():
    for length, count in [(2, 1), (7, 75), (257, 1000)]:
        expected = np.linspace(0, length - 1, count).astype(int) + 1
        np.testing.assert_array_equal(uniform_counts(length, count), expected)
    np.testing.assert_array_equal(geometric_counts(8, 5), [1, 1, 2, 4, 8])


@pytest.mark.parametrize(
    "counts", [[], [[1, 5]], [0, 5], [1, 4], [1.5, 5], [np.nan, 5], np.array([3, 1, 5], dtype=np.uint8)]
)
def test_invalid_custom_schedules(counts):
    with pytest.raises(ValueError, match="sorted 1-based"):
        custom_counts(5, counts)


def test_sampled_evaluators_include_the_same_ties_for_custom_counts():
    labels = [0, 1, 1, 0, 0]
    scores = [4, 2, 4, 1, 2]
    counts = uniform_counts(len(labels), 7)
    result = sparse_vus(labels, scores, 2, rank_schedules={"custom": counts})
    expected = rank_vus(labels, scores, 2, threshold_count=7)
    for key in ("vus_pr", "vus_roc"):
        assert result["sampled"]["custom"][key] == pytest.approx(expected[key])
