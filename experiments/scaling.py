"""Controlled scaling of VUS evaluators on fixed, disjoint anomaly intervals."""

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .inputs import CACHED, RESULTS, ROOT

OUTPUT = RESULTS / "scaling"
CACHE = OUTPUT / "numba"
sys.dont_write_bytecode = True
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(CACHE)

import inspect

import numpy as np
from threadpoolctl import threadpool_limits

from exact_vus import rank_vus, segments, sparse_vus
from vendor.compiled import load


def source_hashes():
    files = {
        Path(inspect.getfile(inspect.unwrap(fn)))
        for fn in (load, sparse_vus, rank_vus, segments)
    }
    files.add(ROOT / "vendor/dtaianomaly_vus.py")
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}


METHODS = ("exact", "compiled250", "full")
SEED = 20261213
CENTER = dict(n=100_000, B=50, percent=10, events=10)
CASES = {"center": CENTER}
for axis, values in dict(
    n=(20_000, 500_000), B=(2, 250), percent=(1, 99), events=(1, 180)
).items():
    for value in values:
        CASES[f"{axis}_{value}"] = {**CENTER, axis: value}


def inputs(n, B, percent, events):
    # Spread disjoint enlarged intervals uniformly. Each loses B/2 points
    # from each end to obtain its original core, so the final support is exact.
    assert n * percent % 100 == B % 2 == 0
    m = n * percent // 100
    y = np.zeros(n, dtype=np.int64)
    y.fill(0)  # touch all input pages before the memory measurement
    for i in range(events):
        lo = i * n // events
        hi = (i + 1) * n // events
        size = (i + 1) * m // events - i * m // events
        assert B < size < hi - lo
        a = lo + (hi - lo - size) // 2
        y[a + B // 2 : a + size - B // 2] = 1
    score = np.random.default_rng(SEED).standard_normal(n)
    return y, score


def evaluate(method, y, s, B):
    if method == "exact":
        return sparse_vus(y, s, B)
    if method == "compiled250":
        return {"vus_pr": float(load().VolumeUnderPR(B, 250)._compute(y, s))}
    if method == "full":
        return rank_vus(y, s, B)
    raise KeyError(method)


def warm():
    import numba

    y, s = inputs(n=1000, B=2, percent=10, events=2)
    for method in METHODS:
        evaluate(method, y, s, 2)
    assert numba.get_num_threads() == 1
    gc.collect()


def peak_bytes():
    import resource

    assert sys.platform in ("darwin", "linux")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def memory_worker(key, method):
    args = CASES[key]
    y, s = inputs(**args)
    gc.collect()
    before = peak_bytes()
    result = evaluate(method, y, s, args["B"])
    after = peak_bytes()
    return dict(
        before_bytes=before,
        peak_bytes=after,
        increase_bytes=after - before,
        vus_pr=result["vus_pr"],
    )


def check(value, reference):
    assert np.isfinite(value) and abs(value - reference) <= 3e-12, (value, reference)


def timing(key, rng, repeats):
    args = CASES[key]
    y, s = inputs(**args)
    B = args["B"]
    out = {k: {"seconds": []} for k in METHODS}
    orders = []
    for _ in range(repeats):
        order = rng.permutation(METHODS).tolist()
        orders.append(order)
        for method in order:
            gc.collect()
            start = time.perf_counter_ns()
            result = evaluate(method, y, s, B)
            elapsed = (time.perf_counter_ns() - start) / 1e9
            record = out[method]
            record["seconds"].append(elapsed)
            for field in ("vus_pr", "vus_roc", "support_points"):
                if field in result:
                    check(result[field], record.setdefault(field, result[field]))
            del result
    for record in out.values():
        record["median_ms"] = float(np.median(record["seconds"]) * 1000)
    print(key, {k: round(v["median_ms"], 2) for k, v in out.items()}, flush=True)
    return dict(settings=args, order=orders, methods=out)


def verify_and_profile(key, row, memory_repeats):
    args = row["settings"]
    y, s = inputs(**args)
    n, B, p, e = (args[k] for k in ("n", "B", "percent", "events"))
    assert len(segments(y)) == e and len(np.unique(s)) == n
    assert int(y.sum()) == n * p // 100 - e * B
    methods = row["methods"]
    assert methods["exact"]["support_points"] == n * p // 100
    reference = rank_vus(y, s, B, sample_counts=(250,))
    row["absolute_errors"] = {}
    for method, record in methods.items():
        target = reference["sampled"][250] if method == "compiled250" else reference
        for field in ("vus_pr", "vus_roc"):
            if field in record:
                check(record[field], target[field])
                row["absolute_errors"][f"{method}_{field}"] = abs(
                    record[field] - target[field]
                )
        worker = [
            sys.executable,
            "-B",
            "-m",
            "experiments.scaling",
            "--memory",
            key,
            method,
        ]
        trials = record.setdefault("memory_trials", [])
        while len(trials) < memory_repeats:
            trials.append(
                json.loads(subprocess.check_output(worker, text=True, cwd=ROOT))
            )
        for trial in trials:
            check(trial["vus_pr"], target["vus_pr"])
            assert (
                trial["peak_bytes"] == trial["before_bytes"] + trial["increase_bytes"]
            )
        record["memory"] = {
            f: int(np.median([trial[f] for trial in trials]))
            for f in ("before_bytes", "peak_bytes", "increase_bytes")
        }
    print(
        "verified",
        key,
        {k: round(v["memory"]["peak_bytes"] / 2**20, 1) for k, v in methods.items()},
        "MiB",
        flush=True,
    )


def summarize(rows, filename):
    table = []
    for key in CASES:
        if key not in rows:
            continue
        row = rows[key]
        m = row["methods"]
        record = {"case": key, **row["settings"]}
        for method, data in m.items():
            record[method + "_ms"] = round(data["median_ms"], 4)
            for metric in ("peak", "increase"):
                record[f"{method}_{metric}_MiB"] = round(
                    data["memory"][metric + "_bytes"] / 2**20, 4
                )
        for method in ("compiled250", "full"):
            record[method + "_over_exact"] = round(
                m[method]["median_ms"] / m["exact"]["median_ms"], 4
            )
        table.append(record)
    with filename.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", nargs=2, metavar=("CASE", "METHOD"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--extend-memory",
        type=Path,
        help="reuse prior timings and collect remaining RSS readings",
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Summarize saved trials without measuring this computer",
    )
    args = parser.parse_args()
    if args.cached:
        rows = json.loads((CACHED / "scaling.json").read_text())["rows"]
        if set(rows) != set(CASES):
            raise ValueError("Expected all nine controlled scaling settings")
        for key, row in rows.items():
            if row["settings"] != CASES[key]:
                raise ValueError(f"Unexpected settings for {key}")
            for method in METHODS:
                rec = row["methods"][method]
                if len(rec["seconds"]) != 3 or len(rec["memory_trials"]) != 5:
                    raise ValueError(f"Incomplete trial set for {key}, {method}")
                rec["median_ms"] = float(1000 * np.median(rec["seconds"]))
                for field in ("peak_bytes", "increase_bytes"):
                    rec["memory"][field] = int(
                        np.median([x[field] for x in rec["memory_trials"]])
                    )
        out = ROOT / "output/replay"
        out.mkdir(parents=True, exist_ok=True)
        summarize(rows, out / "scaling.csv")
        print("Recomputed 9 scaling settings from 81 time and 135 memory measurements.")
        return
    import numba

    threadpool_limits(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    warm()
    if args.memory:
        print(json.dumps(memory_worker(*args.memory)))
        return
    stem = "smoke" if args.smoke else "scaling"
    rng = np.random.default_rng(SEED)
    rows = {}
    provenance = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        numba=numba.__version__,
        seed=SEED,
        threads=numba.get_num_threads(),
        threading_layer=numba.threading_layer(),
        sha256=source_hashes(),
    )
    if args.extend_memory:
        prior = json.loads(args.extend_memory.read_text())
        assert provenance == prior["metadata"] and not args.smoke
        rows = prior["rows"]
        assert rows.keys() == CASES.keys()
        for key, row in rows.items():
            assert row["settings"] == CASES[key]
            for record in row["methods"].values():
                if "memory_trials" not in record:
                    record["memory_trials"] = [record.pop("memory")]
    else:
        for key in ["B_2"] if args.smoke else rng.permutation(list(CASES)).tolist():
            rows[key] = timing(key, rng, 1 if args.smoke else 3)
    print(
        "Timed calls complete. Starting untimed checks and isolated RSS measurements.",
        flush=True,
    )
    for key, row in rows.items():
        verify_and_profile(key, row, 1 if args.smoke else 5)
    (OUTPUT / (stem + ".json")).write_text(
        json.dumps(dict(metadata=provenance, rows=rows), indent=2) + "\n"
    )
    summarize(rows, OUTPUT / (stem + ".csv"))


if __name__ == "__main__":
    main()
