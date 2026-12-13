"""Permanent exhaustive small-label and API regression checks."""

import itertools
import json
from pathlib import Path

import numpy as np

from exact_vus import rank_vus, sparse_vus

ROOT = Path(__file__).resolve().parent
from vendor import reference_metric

m = reference_metric()
rows = []
rng = np.random.default_rng(414199)
for n in range(2, 7):
    for bits in itertools.product([0, 1], repeat=n):
        y = np.array(bits)
        if y.min() == y.max():
            continue
        for kind in ["ascending", "descending", "constant", "tied", "random"]:
            s = {
                "ascending": np.arange(n, dtype=float),
                "descending": -np.arange(n, dtype=float),
                "constant": np.zeros(n),
                "tied": np.arange(n) % 2,
                "random": rng.normal(size=n),
            }[kind]
            for B in [0, 3, 5 * n]:
                a = m.RangeAUC_volume_opt(y, s, B, n)
                b = sparse_vus(
                    y,
                    s,
                    B,
                    sample_counts=[1, 2, n + 2],
                    rank_schedules={"custom": np.array([1, n])},
                )
                c = rank_vus(y, s, B, sample_counts=[2, n + 2])
                errs = [
                    abs(b["vus_pr"] - a[-1]),
                    abs(b["vus_roc"] - a[-2]),
                    abs(c["vus_pr"] - a[-1]),
                    abs(c["vus_roc"] - a[-2]),
                ]
                for k in [2, n + 2]:
                    for key in ["vus_pr", "vus_roc"]:
                        errs.append(abs(b["sampled"][k][key] - c["sampled"][k][key]))
                assert max(errs) < 3e-12
                for q in b["sampled"].values():
                    assert abs(q["vus_pr"] - b["vus_pr"]) <= q["pr_error_bound"] + 3e-12
                rows.append(
                    dict(
                        n=n,
                        labels="".join(map(str, bits)),
                        scores=kind,
                        buffer=B,
                        max_error=max(errs),
                    )
                )
for fn in [rank_vus, sparse_vus]:
    for y in [[0.2, 1.9], [0, 257], [0, 1, np.nan]]:
        try:
            fn(y, np.arange(len(y)))
            raise AssertionError("Invalid labels accepted")
        except ValueError:
            pass
(ROOT / "results/exhaustive_verification.json").write_text(json.dumps(rows, indent=2))
print("PASSED", len(rows), "max error", max(x["max_error"] for x in rows), flush=True)
