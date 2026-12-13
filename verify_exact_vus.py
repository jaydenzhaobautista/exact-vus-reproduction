"""Compare complete curves against unchanged upstream for random/tied fixtures."""

import json
import time
from pathlib import Path

import numpy as np

from exact_vus import rank_vus

ROOT = Path(__file__).resolve().parent
from vendor import reference_metric

metric = reference_metric()
rng = np.random.default_rng(91724)
rows = []
for n in [19, 50, 101, 257]:
    for seed in range(5):
        y = (rng.random(n) < 0.2).astype(int)
        y[0] = 1
        y[-1] = 0
        for tied in [False, True]:
            x = rng.normal(size=n)
            if tied:
                x = np.round(x)
            for k in [17, n]:
                start = time.monotonic()
                a = metric.RangeAUC_volume_opt(y, x, windowSize=12, thre=k)
                b = rank_vus(y, x, 12, k, True)
                for w, (t, f, p) in enumerate(b["curves"]):
                    np.testing.assert_allclose(t, a[0][w], atol=2e-12, rtol=0)
                    np.testing.assert_allclose(f, a[1][w], atol=2e-12, rtol=0)
                    np.testing.assert_allclose(p, a[2][w], atol=2e-12, rtol=0)
                np.testing.assert_allclose(
                    [b["vus_roc"], b["vus_pr"]], a[-2:], atol=2e-12, rtol=0
                )
                if k == n:
                    exact = rank_vus(y, x, 12)
                    np.testing.assert_allclose(
                        [exact["vus_roc"], exact["vus_pr"]], a[-2:], atol=2e-12, rtol=0
                    )
                rows.append(
                    dict(n=n, seed=seed, tied=tied, thresholds=k, full_curve_match=True)
                )
(ROOT / "results/exact_verification.json").write_text(json.dumps(rows, indent=2))
print("Verified configurations:", len(rows), flush=True)
for n in [1000, 10000, 100000]:
    y = np.zeros(n, dtype=int)
    y[200:220] = 1
    x = np.linspace(-1, -0.1, n)
    x[200:220] = np.linspace(1, 2, 20)
    start = time.monotonic()
    r = rank_vus(y, x, 50)
    seconds = time.monotonic() - start
    a = rank_vus(y, x, 50, 250)
    print(
        dict(
            n=n,
            exact_vus_pr=r["vus_pr"],
            sampled_vus_pr=a["vus_pr"],
            exact_seconds=seconds,
        ),
        flush=True,
    )
