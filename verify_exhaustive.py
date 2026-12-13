"""Compare both local sweeps to the pinned evaluator on all small binary series."""

import itertools
import json
from pathlib import Path

import numpy as np

from exact_vus import rank_vus, sparse_vus
from vendor import reference_metric

ROOT = Path(__file__).resolve().parent
TOLERANCE = 3e-12


def exhaustive_rows(lengths=range(2, 7)):
    """Yield comparison errors in the order used by the frozen report."""
    metric = reference_metric()
    rng = np.random.default_rng(414199)
    for length in lengths:
        for bits in itertools.product((0, 1), repeat=length):
            if not 0 < sum(bits) < length:
                continue
            labels = np.array(bits)
            indices = np.arange(length)
            score_patterns = {
                "ascending": indices.astype(float),
                "descending": -indices.astype(float),
                "constant": np.zeros(length),
                "tied": indices % 2,
                # The original loop drew once per pattern and used the fifth draw.
                "random": rng.normal(size=(5, length))[-1],
            }
            for kind, scores in score_patterns.items():
                for width in (0, 3, 5 * length):
                    upstream = metric.RangeAUC_volume_opt(labels, scores, width, length)
                    sparse = sparse_vus(
                        labels, scores, width,
                        sample_counts=(1, 2, length + 2),
                        rank_schedules={"custom": [1, length]},
                    )
                    full = rank_vus(labels, scores, width, sample_counts=(2, length + 2))
                    pr_error = abs(sparse["vus_pr"] - upstream[-1])
                    roc_error = abs(sparse["vus_roc"] - upstream[-2])
                    errors = [
                        pr_error, roc_error,
                        abs(full["vus_pr"] - upstream[-1]),
                        abs(full["vus_roc"] - upstream[-2]),
                    ]
                    for count in (2, length + 2):
                        for key in ("vus_pr", "vus_roc"):
                            errors.append(abs(sparse["sampled"][count][key] - full["sampled"][count][key]))
                    for sampled in sparse["sampled"].values():
                        error = abs(sampled["vus_pr"] - sparse["vus_pr"])
                        assert error <= sampled["pr_error_bound"] + TOLERANCE
                    yield {
                        "n": length, "labels": "".join(map(str, bits)), "scores": kind, "buffer": width,
                        "max_error": max(errors), "pr_error": pr_error, "roc_error": roc_error,
                    }


def main():
    rows = list(exhaustive_rows())
    max_error = max(row["max_error"] for row in rows)
    assert len(rows) == 1710 and max_error < TOLERANCE
    for row in rows:
        del row["pr_error"], row["roc_error"]
    output = ROOT / "results/exhaustive_verification.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(rows, indent=2))
    print("PASSED", len(rows), "max error", max_error, flush=True)


if __name__ == "__main__":
    main()
