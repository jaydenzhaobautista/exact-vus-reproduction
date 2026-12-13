import json

import numpy as np
import pandas as pd

from analysis_paths import analysis_paths
from experiments.selection import winner

inputs, outputs = analysis_paths()
x = pd.read_csv(inputs / "grid_comparison.csv")
out = {}
for k, z in x.groupby("grid"):
    sels = []
    for f, g in z.groupby("file"):
        if len(g) != 4:
            continue
        best = g.exact.max()
        pick = g.loc[winner(g, "pr", "exact"), "exact"]
        sels.append(best - pick)
    out[str(k)] = {
        "n": len(z),
        "mae": float(abs(z.error).mean()),
        "max_error": float(abs(z.error).max()),
        "winner_changes": int((np.array(sels) > 1e-10).sum()),
        "max_regret": float(max(sels)),
        "mean_bound": float(z.error_bound.mean()),
        "max_bound_violation": float((abs(z.error) - z.error_bound).max()),
    }
(outputs / "grid_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
