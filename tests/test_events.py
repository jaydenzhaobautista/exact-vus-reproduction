import numpy as np

from exact_vus import expanded_segments, segments
from exact_vus.events import BufferWeights


def test_contiguous_labels_make_inclusive_intervals():
    np.testing.assert_array_equal(segments([1, 1, 0, 1, 0, 1]), [[0, 1], [3, 3], [5, 5]])
    assert segments([0, 0]).shape == (0, 2)


def test_expansion_clips_at_both_ends_and_preserves_adjacent_events():
    intervals = segments([1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(expanded_segments(intervals, 6, 0), intervals)
    np.testing.assert_array_equal(expanded_segments(intervals, 6, 1), [[0, 1], [2, 5]])


def test_buffer_weights_include_clipped_and_overlapping_shoulders():
    labels = np.array([1, 0, 0, 1, 0, 1])
    weights = BufferWeights(segments(labels), np.arange(labels.size), labels)
    np.testing.assert_array_equal(weights.at_width(0), labels)
    np.testing.assert_array_equal(weights.at_width(1), labels)
    np.testing.assert_allclose(
        weights.at_width(2), [1, np.sqrt(0.5), np.sqrt(0.5), 1, 1, 1]
    )


def test_two_shoulders_from_the_same_side_saturate():
    labels = np.array([1, 0, 1, 0, 0])
    weights = BufferWeights(segments(labels), np.array([4]), labels[[4]])
    np.testing.assert_array_equal(weights.at_width(8), [1])
