"""Runtime boundary check: dense labels and few score levels, no outcome filtering."""

import os

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[k] = "1"
import gc
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exact_vus import rank_vus, sparse_vus
from .timing import AllDistinct, dta

ROOT = Path(__file__).resolve().parents[1]
threadpool_limits(1)


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    dta.VolumeUnderPR(2, 250)._compute(np.array([0, 1, 0]), np.array([0.1, 0.5, 0.3]))
    rng = np.random.default_rng(813190)
    rows = []
    for density in [0.001, 0.1, 0.5, 0.99]:
        for kind in ["distinct", "four_levels"]:
            n = 100000
            B = 100
            y = (rng.random(n) < density).astype(int)
            s = rng.normal(size=n)
            if kind == "four_levels":
                s = np.digitize(s, [-1, 0, 1]).astype(float)
            reference = rank_vus(y, s, B, sample_counts=[250])
            methods = {
                "exact": lambda: sparse_vus(y, s, B)["vus_pr"],
                "compiled250": lambda: dta.VolumeUnderPR(B, 250)._compute(y, s),
            }
            if kind == "four_levels":
                methods["compiled_distinct"] = lambda: AllDistinct(B, 250)._compute(
                    y, s
                )
            times = {k: [] for k in methods}
            values = {}
            for rep in range(3):
                for k in rng.permutation(list(methods)):
                    gc.collect()
                    start = time.perf_counter()
                    values[k] = float(methods[k]())
                    times[k].append(time.perf_counter() - start)
            for k in methods:
                target = (
                    reference["sampled"][250]["vus_pr"]
                    if k == "compiled250"
                    else reference["vus_pr"]
                )
                np.testing.assert_allclose(values[k], target, atol=3e-12, rtol=0)
            support = sparse_vus(y, s, B)["support_points"]
            r = dict(
                n=n,
                buffer=B,
                density=density,
                positives=int(y.sum()),
                score_kind=kind,
                support_fraction=support / n,
                timings=times,
                values=values,
            )
            rows.append(r)
            (ROOT / "results/density_runtime.json").write_text(
                json.dumps(rows, indent=2)
            )
            print(
                density,
                kind,
                support / n,
                {k: float(np.median(v)) for k, v in times.items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
