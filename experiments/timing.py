"""Final fixed real timing cohort, stronger threshold schedules and exact baseline."""

from .inputs import DATA, SCORES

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
import hashlib
import inspect
import json
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from exact_vus import sparse_vus
from exact_vus.thresholds import geometric_counts
from vendor.compiled import load

ROOT = Path(__file__).resolve().parents[1]
threadpool_limits(1)
dta = load()


class Geometric(dta.VolumeUnderPR):
    def _uniform_threshold_sampling(self, score):
        ascending = np.sort(score)
        n = len(score)
        t = ascending[::-1][geometric_counts(n, 250) - 1]
        return t, (n - np.searchsorted(ascending, t, side="left")).astype(float)


class AllDistinct(dta.VolumeUnderPR):
    def _uniform_threshold_sampling(self, score):
        ascending = np.sort(score)
        t = np.unique(ascending)[::-1]
        return t, (len(score) - np.searchsorted(ascending, t, side="left")).astype(
            float
        )


def timeout(signum, frame):
    raise TimeoutError("30-second per-call cap")


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    signal.signal(signal.SIGALRM, timeout)
    dta.VolumeUnderPR(2, 250)._compute(np.array([0, 1, 0]), np.array([0.1, 0.5, 0.3]))
    chosen = json.loads((ROOT / "notes/real-timing-cohort.json").read_text())
    rows = []
    rng = np.random.default_rng(44112)
    for name in chosen:
        y = pd.read_csv(DATA / "TSB-AD-U" / name).dropna().Label.to_numpy(int)
        for model in ["Sub_PCA", "Sub_IForest", "Sub_HBOS", "LOF"]:
            a = json.loads(
                (
                    ROOT / "results/cohort" / model / (Path(name).stem + ".json")
                ).read_text()
            )
            s = np.load(SCORES / model / (Path(name).stem + ".npy"))
            B = a["buffer"]
            methods = {
                "exact": lambda: sparse_vus(y, s, B)["vus_pr"],
                "compiled250": lambda: dta.VolumeUnderPR(B, 250)._compute(y, s),
                "compiled1000": lambda: dta.VolumeUnderPR(B, 1000)._compute(y, s),
                "compiled4000": lambda: dta.VolumeUnderPR(B, 4000)._compute(y, s),
                "geometric250": lambda: Geometric(B, 250)._compute(y, s),
            }
            if len(y) <= 25000:
                methods["compiled_distinct"] = lambda: AllDistinct(B, 250)._compute(
                    y, s
                )
            times = {k: [] for k in methods}
            values = {}
            failures = {}
            for rep in range(3):
                for k in rng.permutation(list(methods)):
                    if k in failures:
                        continue
                    gc.collect()
                    start = time.perf_counter()
                    try:
                        signal.alarm(30)
                        values[k] = float(methods[k]())
                        times[k].append(time.perf_counter() - start)
                    except TimeoutError as e:
                        failures[k] = str(e)
                    finally:
                        signal.alarm(0)
            for k in methods:
                if k not in failures and k in ["exact", "compiled_distinct"]:
                    np.testing.assert_allclose(
                        values[k], a["exact_pr"], atol=3e-10, rtol=0
                    )
                rows.append(
                    dict(
                        file=name,
                        model=model,
                        n=len(y),
                        positives=int(y.sum()),
                        buffer=B,
                        method=k,
                        seconds=times[k],
                        median_seconds=float(np.median(times[k]))
                        if k not in failures
                        else None,
                        value=values.get(k),
                        status="timeout" if k in failures else "ok",
                        source_sha256=hashlib.sha256(
                            Path(inspect.getfile(sparse_vus)).read_bytes()
                        ).hexdigest(),
                    )
                )
            print(
                name,
                model,
                {
                    k: round(float(np.median(v)), 4) if v else "timeout"
                    for k, v in times.items()
                },
                flush=True,
            )
            (ROOT / "results/stronger_runtime.json").write_text(
                json.dumps(rows, indent=2)
            )


if __name__ == "__main__":
    main()
