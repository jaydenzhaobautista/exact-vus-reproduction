"""Exact VUS from the score blocks that add positive or buffer mass."""

from dataclasses import dataclass

import numpy as np

from .events import BufferWeights, expanded_segments, segments
from .thresholds import ScoreRanks, custom_counts, uniform_counts


def sparse_vus(y, score, max_buffer=0, sample_counts=(), rank_schedules=None):
    """Integrate exact VUS and optionally evaluate sampled one-based ranks."""
    return _sweep(y, score, max_buffer, sample_counts, rank_schedules, per_width=False)


def buffer_areas(y, score, max_buffer, sample_counts=()):
    """Return PR areas at each width for the fixed-buffer sensitivity study."""
    return _sweep(y, score, max_buffer, sample_counts, None, per_width=True)


@dataclass
class _SupportCurve:
    """Curve coordinates at the end of each block carrying positive mass."""

    counts: np.ndarray
    preceding_counts: np.ndarray
    true_positives: np.ndarray
    positive_mass: np.ndarray
    recall: np.ndarray
    false_positive_rate: np.ndarray


def _support_curve(size, positives, expanded, support_ranks, blocks, block_edges, core, weights):
    active_ranks = np.flatnonzero(weights > 0)
    active_blocks = blocks[active_ranks]
    last_in_block = np.r_[
        np.flatnonzero(active_blocks[1:] != active_blocks[:-1]), active_blocks.size - 1
    ]
    active_weights = weights[active_ranks]
    true_positives = np.cumsum(active_weights)[last_in_block]
    buffer_found = np.cumsum(active_weights - core[active_ranks])[last_in_block]
    positive_mass = positives + buffer_found / 2

    first_hits = np.array([support_ranks[start:stop + 1].min() for start, stop in expanded])
    accumulated_hits = np.cumsum(np.bincount(first_hits, minlength=weights.size))
    coverage = accumulated_hits[active_ranks[last_in_block]] / len(first_hits)
    recall = np.minimum(true_positives / positive_mass, 1) * coverage

    block_ids = active_blocks[last_in_block]
    counts = block_edges[block_ids + 1]
    false_positive_rate = (counts - true_positives) / (size - positive_mass)
    return _SupportCurve(
        counts, block_edges[block_ids], true_positives, positive_mass, recall, false_positive_rate
    )


def _exact_areas(curve, size, positives):
    previous_recall = np.r_[0, curve.recall[:-1]]
    previous_fpr = np.r_[0, curve.false_positive_rate[:-1]]
    previous_tp = np.r_[0, curve.true_positives[:-1]]
    previous_mass = np.r_[positives, curve.positive_mass[:-1]]

    # All predictions count in precision, including the skipped normal-only blocks.
    precision = curve.true_positives / curve.counts
    pr = np.sum((curve.recall - previous_recall) * precision)

    # Recall stays constant between active blocks. Integrate that segment up
    # to the prediction count just before the next active block, then use a
    # trapezoid for the tied block itself.
    before_fpr = (curve.preceding_counts - previous_tp) / (size - previous_mass)
    rectangles = previous_recall * (before_fpr - previous_fpr)
    trapezoids = (previous_recall + curve.recall) / 2 * (curve.false_positive_rate - before_fpr)
    roc = np.sum(rectangles + trapezoids) + 1 - curve.false_positive_rate[-1]
    return float(pr), float(roc)


def _sampled_areas(curve, counts, size, positives):
    # Between active blocks the counts change, while TP, recall and positive mass stay fixed.
    indices = np.searchsorted(curve.counts, counts, side="right")
    true_positives = np.r_[0, curve.true_positives][indices]
    positive_mass = np.r_[positives, curve.positive_mass][indices]
    recall = np.r_[0, curve.recall][indices]
    precision = true_positives / counts
    false_positive_rate = (counts - true_positives) / (size - positive_mass)
    recall_change = np.diff(np.r_[0, recall])

    pr = np.sum(recall_change * precision)
    skipped = np.maximum(0, counts - np.r_[0, counts[:-1]] - 1)
    bound = np.sum(recall_change * skipped / counts) + max(0, 1 - recall[-1])
    tpr = np.r_[0, recall, 1]
    fpr = np.r_[0, false_positive_rate, 1]
    roc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    return float(pr), float(roc), float(bound)


def _sweep(y, score, max_buffer, sample_counts, rank_schedules, *, per_width):
    labels = np.asarray(y)
    scores = np.asarray(score, dtype=float)
    if (
        labels.ndim != 1 or labels.shape != scores.shape
        or not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Finite aligned scores and binary labels required")
    size = labels.size
    positives = float(labels.sum())
    if not 0 < positives < size or not isinstance(max_buffer, (int, np.integer)) or max_buffer < 0:
        raise ValueError("Both classes and nonnegative integer buffer required")

    ranks = ScoreRanks(scores)
    schedules = {count: ranks.include_ties(uniform_counts(size, count)) for count in sample_counts}
    for key, counts in (rank_schedules or {}).items():
        schedules[key] = ranks.include_ties(custom_counts(size, counts))

    # Sort the maximum support once. All smaller widths reuse this same rank space.
    intervals = segments(labels)
    mask = np.zeros(size, dtype=bool)
    for start, stop in expanded_segments(intervals, size, max_buffer // 2):
        mask[start:stop + 1] = True
    in_support = mask[ranks.order]
    points = ranks.order[in_support]
    support_ranks = np.full(size, -1, dtype=np.intp)
    support_ranks[points] = np.arange(points.size)
    weights = BufferWeights(intervals, points, labels[points])
    block_edges = np.r_[0, ranks.block_ends]
    blocks = np.repeat(np.arange(ranks.block_ends.size), np.diff(block_edges))[in_support]

    pr_by_width = []
    roc_by_width = []
    sampled = {key: [] for key in schedules}
    for width in range(max_buffer + 1):
        expanded = expanded_segments(intervals, size, width // 2)
        curve = _support_curve(
            size, positives, expanded, support_ranks, blocks, block_edges,
            weights.core, weights.at_width(width),
        )
        pr, roc = _exact_areas(curve, size, positives)
        pr_by_width.append(pr)
        roc_by_width.append(roc)
        for key, counts in schedules.items():
            sampled[key].append(_sampled_areas(curve, counts, size, positives))

    if per_width:
        return {
            "per_buffer_pr": pr_by_width,
            "per_buffer_sampled": {key: [row[0] for row in areas] for key, areas in sampled.items()},
        }

    sample_results = {}
    for key, areas in sampled.items():
        pr, roc, bound = np.mean(areas, axis=0)
        sample_results[key] = {
            "vus_pr": float(pr),
            "vus_roc": float(roc),
            "pr_error_bound": float(bound),
        }
    return {
        "vus_pr": float(np.mean(pr_by_width)),
        "vus_roc": float(np.mean(roc_by_width)),
        "sampled": sample_results,
        "support_points": points.size,
    }
