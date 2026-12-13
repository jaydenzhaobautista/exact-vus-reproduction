"""Paired support/full-sweep ablation on the unchanged 48 real workloads."""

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
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from exact_vus import expanded_segments, rank_vus, segments, sparse_vus

ROOT = Path(__file__).resolve().parents[1]
threadpool_limits(1)


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    chosen = json.loads((ROOT / "notes/real-timing-cohort.json").read_text())
    rng = np.random.default_rng(315210)
    rows = []
    for name in chosen:
        y = pd.read_csv(DATA / "TSB-AD-U" / name).dropna().Label.to_numpy(int)
        seq = segments(y)
        for model in ["Sub_PCA", "Sub_IForest", "Sub_HBOS", "LOF"]:
            a = json.loads(
                (
                    ROOT / "results/cohort" / model / (Path(name).stem + ".json")
                ).read_text()
            )
            s = np.load(SCORES / model / (Path(name).stem + ".npy"))
            B = a["buffer"]
            seg = expanded_segments(seq, len(y), B // 2)
            support = int(np.sum(seg[:, 1] - seg[:, 0] + 1))
            methods = {
                "support": lambda: sparse_vus(y, s, B),
                "full": lambda: rank_vus(y, s, B),
            }
            times = {k: [] for k in methods}
            for rep in range(3):
                for k in rng.permutation(list(methods)):
                    gc.collect()
                    start = time.perf_counter()
                    z = methods[k]()
                    times[k].append(time.perf_counter() - start)
                    np.testing.assert_allclose(
                        [z["vus_pr"], z["vus_roc"]],
                        [a["exact_pr"], a["exact_roc"]],
                        atol=3e-12,
                        rtol=0,
                    )
            r = dict(
                file=name,
                model=model,
                n=len(y),
                buffer=B,
                original_events=len(seq),
                expanded_events=len(seg),
                support=support,
                support_fraction=support / len(y),
                distinct_scores=len(np.unique(s)),
                timings=times,
                speedup=float(np.median(times["full"]) / np.median(times["support"])),
            )
            rows.append(r)
            (ROOT / "results/runtime_ablation.json").write_text(
                json.dumps(rows, indent=2)
            )
            print(name, model, r["speedup"], flush=True)


if __name__ == "__main__":
    main()
