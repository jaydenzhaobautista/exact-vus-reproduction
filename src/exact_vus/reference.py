"""Full-rank VUS, retaining an independent sweep across all score levels."""

import numpy as np

from .events import BufferWeights, expanded_segments, segments
from .thresholds import ScoreRanks, uniform_counts


def _curve_areas(recall, false_positive_rate, precision):
    """Integrate a staircase PR curve and a piecewise linear ROC curve."""
    pr = np.sum(np.diff(np.r_[0, recall]) * precision)
    tpr = np.r_[0, recall, 1]
    fpr = np.r_[0, false_positive_rate, 1]
    roc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    return float(pr), float(roc)


def _event_coverage(intervals, ranks, threshold_indices):
    # An expanded interval counts once its highest-ranked point enters. Expanded
    # intervals do not overlap, so their total scan length is at most the series length.
    first_hits = np.array([ranks[start:stop + 1].min() for start, stop in intervals])
    hits_by_rank = np.bincount(first_hits, minlength=ranks.size)
    return np.cumsum(hits_by_rank)[threshold_indices] / len(first_hits)


def _mean_areas(areas):
    pr, roc = np.mean(areas, axis=0)
    return {"vus_pr": float(pr), "vus_roc": float(roc)}


def rank_vus(y, score, max_buffer=0, threshold_count=None, return_curves=False, sample_counts=()):
    """Sweep all distinct scores, or reproduce the upstream sampled sweep.

    Inputs are aligned one-dimensional labels and scores. Results give mean
    and per-width areas for widths 0 through max_buffer (inclusive). With an
    exact primary sweep, sample_counts adds sampled areas from the same
    full-rank curves. Optional curves retain the historical endpoint padding:
    recall and FPR have initial and terminal endpoints, precision only an
    initial endpoint.
    """
    labels = np.asarray(y)
    scores = np.asarray(score, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Finite equal-length vectors required")
    if not np.isin(labels, [0, 1]).all() or labels.sum() in (0, labels.size):
        raise ValueError("Both binary classes required")
    if not isinstance(max_buffer, (int, np.integer)) or max_buffer < 0:
        raise ValueError("Nonnegative integer buffer required")
    sample_counts = tuple(sample_counts)
    if sample_counts and threshold_count is not None:
        raise ValueError("sample_counts requires exact primary sweep")

    labels = labels.astype(np.int8)
    size = labels.size
    positives = float(labels.sum())
    intervals = segments(labels)
    ranks = ScoreRanks(scores)
    counts = ranks.block_ends
    if threshold_count is not None:
        counts = ranks.include_ties(uniform_counts(size, threshold_count))
    sample_indices = {
        count: np.searchsorted(counts, ranks.include_ties(uniform_counts(size, count)))
        for count in sample_counts
    }
    threshold_indices = counts - 1
    positives_found = np.cumsum(labels[ranks.order], dtype=float)[threshold_indices]
    weights = BufferWeights(intervals, np.arange(size), labels)

    per_buffer = []
    sampled = {count: [] for count in sample_indices}
    curves = []
    for width in range(max_buffer + 1):
        shoulder_weights = weights.at_width(width) - labels
        buffer_found = np.cumsum(shoulder_weights[ranks.order])[threshold_indices]
        true_positives = positives_found + buffer_found
        # The reference normalizes by the core positives plus half the buffer
        # mass captured by this prediction, so each threshold has its own denominator.
        positive_mass = positives + buffer_found / 2
        expanded = expanded_segments(intervals, size, width // 2)
        coverage = _event_coverage(expanded, ranks.positions, threshold_indices)
        recall = np.minimum(true_positives / positive_mass, 1) * coverage
        false_positive_rate = (counts - true_positives) / (size - positive_mass)
        precision = true_positives / counts
        per_buffer.append(_curve_areas(recall, false_positive_rate, precision))
        for count, indices in sample_indices.items():
            sampled[count].append(
                _curve_areas(recall[indices], false_positive_rate[indices], precision[indices])
            )
        if return_curves:
            curves.append((np.r_[0, recall, 1], np.r_[0, false_positive_rate, 1], np.r_[1, precision]))

    pr_by_width, roc_by_width = np.asarray(per_buffer).T
    result = {
        **_mean_areas(per_buffer),
        "per_buffer_pr": pr_by_width.copy(),
        "per_buffer_roc": roc_by_width.copy(),
        "sampled": {count: _mean_areas(areas) for count, areas in sampled.items()},
    }
    if return_curves:
        result["curves"] = curves
    return result
