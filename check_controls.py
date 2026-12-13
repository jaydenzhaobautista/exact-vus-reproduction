import os

os.environ["NUMBA_NUM_THREADS"] = "1"
import json
from pathlib import Path

import numpy as np

from exact_vus import rank_vus
from vendor.compiled import load

ROOT = Path(__file__).resolve().parent
from vendor import reference_metric

m = reference_metric()
dta = load()
rng = np.random.default_rng(33919)
rows = []
for n in [37, 101, 509]:
    for tied in [False, True]:
        y = (rng.random(n) < 0.2).astype(int)
        y[:2] = [0, 1]
        s = rng.normal(size=n)
        if tied:
            s = np.round(s)
        for k in [17, 250, n]:
            for w in [0, 3, 16]:
                r = rank_vus(y, s, w, sample_counts=[k])
                q = r["sampled"][k]
                a = m.RangeAUC_volume_opt(y, s, w, thre=k)
                np.testing.assert_allclose(
                    [q["vus_roc"], q["vus_pr"]], a[-2:], atol=2e-12, rtol=0
                )
                b = dta.VolumeUnderPR(w, k)._compute(y, s)
                np.testing.assert_allclose(b, q["vus_pr"], atol=2e-12, rtol=0)
                rows.append(dict(n=n, tied=tied, k=k, w=w, passed=True))
(ROOT / "results/compiled_equivalence.json").write_text(json.dumps(rows, indent=2))
print("Compiled equivalence", len(rows), flush=True)
# Strict append intervention: old labels/scores never change, new normals rank below ALL old points.
base_n = 1000
y0 = np.zeros(base_n, dtype=int)
y0[200:220] = 1
s0 = np.linspace(-1, -0.1, base_n)
s0[200:220] = np.linspace(1, 2, 20)
rows = []
for n in [1000, 10000, 100000]:
    y = np.r_[y0, np.zeros(n - base_n, dtype=int)]
    s = np.r_[s0, np.linspace(-3, -2, n - base_n)]
    for w in [0, 50, 500]:
        r = rank_vus(y, s, w, sample_counts=[250, 1000])
        rows.append(
            dict(
                n=n,
                buffer=w,
                exact=r["vus_pr"],
                k250=r["sampled"][250]["vus_pr"],
                k1000=r["sampled"][1000]["vus_pr"],
            )
        )
        # Unchanged upstream replication of the largest headline at w=0.
        if w == 0:
            np.testing.assert_allclose(
                m.RangeAUC_volume_opt(y, s, w)[-1],
                r["sampled"][250]["vus_pr"],
                atol=2e-12,
            )
(ROOT / "results/append_control.json").write_text(json.dumps(rows, indent=2))
print(rows, flush=True)
