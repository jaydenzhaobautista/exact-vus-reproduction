"""Inclusive event intervals and the soft weights of their shoulders."""

import numpy as np


def segments(y):
    """Return the inclusive starts and ends of contiguous positive labels."""
    changes = np.diff(np.r_[0, np.asarray(y, dtype=np.int8), 0])
    return np.column_stack(
        (np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1)
    )


def expanded_segments(seq, n, r):
    """Clip expansions to the series and merge overlaps, keeping adjacency separate."""
    if not len(seq):
        return np.empty((0, 2), dtype=np.intp)
    starts = np.maximum(seq[:, 0] - r, 0)
    ends = np.minimum(seq[:, 1] + r, n - 1)
    starts_of_groups = np.flatnonzero(np.r_[True, ends[:-1] < starts[1:]])
    ends_of_groups = np.r_[starts_of_groups[1:] - 1, len(seq) - 1]
    return np.column_stack((starts[starts_of_groups], ends[ends_of_groups]))


def _endpoint_distance(points, endpoints, indices):
    """Return the absolute distance to each indexed endpoint, or infinity."""
    present = (indices >= 0) & (indices < len(endpoints))
    nearest = endpoints[np.clip(indices, 0, len(endpoints) - 1)]
    return np.where(present, np.abs(points - nearest), np.inf)


class BufferWeights:
    """Precompute shoulder distances for the points a sweep visits."""

    def __init__(self, intervals, points, core):
        self.core = np.asarray(core, dtype=float)
        starts, ends = intervals.T
        left = np.searchsorted(ends, points, side="left") - 1
        right = np.searchsorted(starts, points, side="right")
        left_distance = _endpoint_distance(points, ends, left)
        right_distance = _endpoint_distance(points, starts, right)
        self.nearest = np.minimum(left_distance, right_distance)
        # The second closest endpoint can be on either side or on the same side.
        self.second_nearest = np.minimum(
            np.maximum(left_distance, right_distance),
            np.minimum(
                _endpoint_distance(points, ends, left - 1),
                _endpoint_distance(points, starts, right + 1),
            ),
        )

    def at_width(self, width):
        """Return core and shoulder mass at this integer buffer width."""
        radius = width // 2
        if radius == 0:
            return self.core
        weights = np.sqrt(np.maximum(0, 1 - self.nearest / width))
        weights[self.nearest > radius] = 0
        # Each active shoulder weighs at least sqrt(1/2). Two saturate at one.
        weights[(self.second_nearest <= radius) | (self.core == 1)] = 1
        return weights
