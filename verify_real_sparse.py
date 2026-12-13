import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from exact_vus import sparse_vus
from experiments.inputs import DATA, SCORES

ROOT = Path(__file__).resolve().parent
out = ROOT / "results/real_sparse_verification.json"
rows = json.loads(out.read_text()) if out.exists() else []
done = {(r["file"], r["model"]) for r in rows}
for p in sorted((ROOT / "results/cohort").glob("*/*.json")):
    a = json.loads(p.read_text())
    if a["status"] != "ok" or (a["file"], a["model"]) in done:
        continue
    y = pd.read_csv(DATA / "TSB-AD-U" / a["file"]).dropna().Label.to_numpy(int)
    s = np.load(SCORES / a["model"] / (Path(a["file"]).stem + ".npy"))
    start = time.perf_counter()
    b = sparse_vus(y, s, a["buffer"], sample_counts=[250, 1000])
    seconds = time.perf_counter() - start
    errors = [abs(b["vus_pr"] - a["exact_pr"]), abs(b["vus_roc"] - a["exact_roc"])]
    for k in [250, 1000]:
        for m in ["pr", "roc"]:
            errors.append(abs(b["sampled"][k]["vus_" + m] - a[f"k{k}_{m}"]))
    if max(errors) > 3e-10:
        raise AssertionError((a["file"], a["model"], max(errors)))
    rows.append(
        dict(
            file=a["file"],
            model=a["model"],
            max_error=max(errors),
            seconds=seconds,
            support_points=b["support_points"],
        )
    )
    if len(rows) % 50 == 0:
        print("verified", len(rows), flush=True)
(ROOT / "results/real_sparse_verification.json").write_text(json.dumps(rows, indent=2))
print("DONE", len(rows), max(r["max_error"] for r in rows), flush=True)
