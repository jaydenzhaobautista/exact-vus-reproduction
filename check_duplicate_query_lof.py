import json
from pathlib import Path

import numpy as np

from experiments.inputs import verify_source

ROOT = Path(__file__).resolve().parent
verify_source()
from TSB_AD.model_wrapper import run_LOF

from experiments.lof import disable, enable

rng = np.random.default_rng(91994)
rows = []
for n in [30, 100, 1000, 5000]:
    for unique in [2, 5, 20]:
        for k in [5, 20]:
            x = rng.integers(0, unique, size=(n, 1)).astype(float)
            disable()
            a = run_LOF(x, n_neighbors=k, n_jobs=1)
            enable()
            b = run_LOF(x, n_neighbors=k, n_jobs=1)
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
            rows.append(
                dict(
                    n=n,
                    distinct=unique,
                    k=k,
                    max_absolute_error=float(abs(a - b).max()),
                    bitwise_equal=bool(np.array_equal(a, b)),
                )
            )
disable()
(ROOT / "results/duplicate_query_verification.json").write_text(
    json.dumps(rows, indent=2)
)
print("PASS", len(rows), max(r["max_absolute_error"] for r in rows), flush=True)
