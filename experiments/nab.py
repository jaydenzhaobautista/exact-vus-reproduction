"""Align NAB predictions to their published evaluation windows."""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[k] = "1"
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from exact_vus import sparse_vus

from .inputs import NAB as ARCHIVE
from .inputs import RESULTS, ROOT, verify_source


def run(key):
    verify_source()
    from TSB_AD.utils.slidingWindows import find_length_rank

    with zipfile.ZipFile(ARCHIVE) as z:
        windows = json.loads(z.read("NAB-master/labels/combined_windows.json"))[key]
        d = pd.read_csv(io.BytesIO(z.read("NAB-master/data/" + key)))
        dates = pd.to_datetime(d.timestamp)
        y = np.zeros(len(d), bool)
        for a, b in windows:
            y |= ((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))).to_numpy()
        if not y.any() or y.all():
            return [dict(file=key, status="excluded_no_two_classes")]
        B = int(find_length_rank(d.value.to_numpy(), rank=1))
        rows = []
        suffix = "/" + key.rsplit("/", 1)[0] + "/"
        for path in z.namelist():
            if (
                "/results/" not in path
                or suffix not in path
                or not path.endswith("_" + key.rsplit("/", 1)[1])
            ):
                continue
            model = path.split("/")[2]
            raw = z.read(path)
            a = pd.read_csv(io.BytesIO(raw))
            row = dict(
                file=key,
                model=model,
                control=model in ["null", "random"],
                n=len(y),
                positives=int(y.sum()),
                buffer=B,
                score_file_sha256=hashlib.sha256(raw).hexdigest(),
            )
            try:
                if not np.array_equal(
                    pd.to_datetime(a.timestamp).to_numpy(), dates.to_numpy()
                ):
                    raise ValueError("Timestamp alignment mismatch")
                score = a.anomaly_score.to_numpy(float)
                start = time.perf_counter()
                r = sparse_vus(y, score, B, sample_counts=[250, 1000])
                row["seconds"] = time.perf_counter() - start
                row.update(
                    exact_pr=r["vus_pr"],
                    k250_pr=r["sampled"][250]["vus_pr"],
                    k1000_pr=r["sampled"][1000]["vus_pr"],
                    status="ok",
                )
            except Exception as e:
                row.update(status="failed", error=repr(e))
            rows.append(row)
        return rows


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        keys = [
            k
            for k in json.loads(z.read("NAB-master/labels/combined_windows.json"))
            if k.startswith("real")
        ]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        fs = {pool.submit(run, k): k for k in keys}
        for f in as_completed(fs):
            result = f.result()
            rows.extend(result)
            print(fs[f], len(result), flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/nab_replication.csv", index=False)
    print("DONE", len(rows), flush=True)
