"""Report all measured times and descriptive variation across three repetitions."""

import json

import numpy as np
import pandas as pd

from analysis_paths import analysis_paths

inputs, outputs = analysis_paths()
raw = json.loads((inputs / "stronger_runtime.json").read_text())
rows = []
for r in raw:
    if r["status"] != "ok":
        continue
    t = np.asarray(r["seconds"])
    median = float(np.median(t))
    rows.append(
        dict(
            file=r["file"],
            model=r["model"],
            method=r["method"],
            repetitions=len(t),
            median_ms=1000 * median,
            min_ms=1000 * float(t.min()),
            max_ms=1000 * float(t.max()),
            relative_range=float((t.max() - t.min()) / median),
        )
    )
d = pd.DataFrame(rows)
d.to_csv(outputs / "runtime_per_workload.csv", index=False)
e = d[d.method == "exact"].set_index(["file", "model"])
b = d[d.method == "compiled250"].set_index(["file", "model"])
report = {
    "workloads": len(e),
    "exact_median_relative_range": float(e.relative_range.median()),
    "compiled250_median_relative_range": float(b.relative_range.median()),
    "exact_max_relative_range": float(e.relative_range.max()),
    "compiled250_max_relative_range": float(b.relative_range.max()),
    "exact_max_below_compiled_min": int((e.max_ms < b.min_ms).sum()),
    "definition": "Within-workload relative range is (max-min)/median over the three repetitions; this is descriptive variation, not a confidence interval.",
}
(outputs / "runtime_dispersion.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
