"""Score ordering, tied blocks and one-based sampling schedules."""

import numpy as np


def _validate_count(count):
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Positive integer threshold count required")


def uniform_counts(length, count):
    """Reproduce upstream's zero-based floating-point grid, then shift to counts."""
    _validate_count(count)
    return np.linspace(0, length - 1, count).astype(np.intp) + 1


def geometric_counts(length, count):
    """Sample geometrically spaced ranks, retaining repeated counts."""
    _validate_count(count)
    return np.geomspace(1, length, count).astype(np.intp)


def custom_counts(length, counts):
    """Check a sorted, one-based schedule that covers the final score."""
    counts = np.asarray(counts)
    if (
        counts.ndim != 1 or not counts.size or counts.dtype.kind not in "biuf"
        or not np.isfinite(counts).all() or np.any(counts != np.floor(counts))
        or np.any(counts < 1) or np.any(counts > length)
        or np.any(counts[1:] < counts[:-1]) or counts[-1] != length
    ):
        raise ValueError("Schedules require sorted 1-based counts ending at n")
    return counts.astype(np.intp)


class ScoreRanks:
    """Stable descending ordering with zero-based positions and one-based block ends."""

    def __init__(self, scores):
        self.order = np.argsort(-scores, kind="stable")
        self.negated_scores = -scores[self.order]
        self.block_ends = np.r_[
            np.flatnonzero(self.negated_scores[1:] != self.negated_scores[:-1]) + 1,
            scores.size,
        ]
        self.positions = np.empty(scores.size, dtype=np.intp)
        self.positions[self.order] = np.arange(scores.size)

    def include_ties(self, counts):
        """Advance each count to the last score tied at that threshold."""
        return np.searchsorted(
            self.negated_scores, self.negated_scores[counts - 1], side="right"
        )
