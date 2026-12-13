"""Report PR and ROC errors separately, with explicit independent oracles."""

from experiments.inputs import DATA, SCORES

import json
from pathlib import Path

import numpy as np
import pandas as pd

from exact_vus import sparse_vus
from verify_exhaustive import exhaustive_rows

ROOT = Path(__file__).resolve().parent
fixtures = [
    {key: value for key, value in row.items() if key != "max_error"}
    for row in exhaustive_rows()
]
real = []
for i, p in enumerate(sorted((ROOT / "results/cohort").glob("*/*.json"))):
    a = json.loads(p.read_text())
    y = pd.read_csv(DATA / "TSB-AD-U" / a["file"]).dropna().Label.to_numpy(int)
    s = np.load(SCORES / a["model"] / (Path(a["file"]).stem + ".npy"))
    b = sparse_vus(y, s, a["buffer"])
    real.append(
        dict(
            file=a["file"],
            model=a["model"],
            pr_error=abs(b["vus_pr"] - a["exact_pr"]),
            roc_error=abs(b["vus_roc"] - a["exact_roc"]),
        )
    )
    if i % 200 == 0:
        print("real", i, flush=True)
summary = {}
for name, rows in [
    ("unchanged_reference_all_ranks_fixtures", fixtures),
    ("cached_independent_full_sweep_real", real),
]:
    summary[name] = dict(
        checks=len(rows),
        max_pr_error=max(x["pr_error"] for x in rows),
        max_roc_error=max(x["roc_error"] for x in rows),
    )
    assert (
        summary[name]["max_pr_error"] < 3e-12 and summary[name]["max_roc_error"] < 3e-12
    )
(ROOT / "results/separate_correctness.json").write_text(
    json.dumps(dict(summary=summary, fixtures=fixtures, real=real), indent=2)
)
print(summary, flush=True)
