"""Fit the four statistical detectors. A complete series can resume from disk."""

import os

for setting in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[setting] = "1"

import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from exact_vus import rank_vus

from .inputs import DATA, RESULTS, SCORES, TSB, input_hashes, sha256, verify_source

MODELS = ("Sub_PCA", "Sub_IForest", "Sub_HBOS", "LOF")
LONG_SERIES = "331_UCR_id_29_Facility_tr_50000_1st_837400.csv"


def fit(model, name, features):
    from TSB_AD import model_wrapper
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict

    np.random.seed(2024)
    random.seed(2024)
    params = Optimal_Uni_algo_HP_dict[model]
    if model == "LOF" and name == LONG_SERIES:
        # Only identical queries are reused. The training sample remains intact.
        from . import lof

        lof.enable()
        try:
            return model_wrapper.run_LOF(features, n_jobs=1, **params)
        finally:
            lof.disable()
    return getattr(model_wrapper, "run_" + model)(features, **params)


def evaluate(name, model, features, labels, width, digest):
    stem = Path(name).stem
    record = RESULTS / "cohort" / model / (stem + ".json")
    scores = SCORES / model / (stem + ".npy")
    if record.exists() and scores.exists():
        previous = json.loads(record.read_text())
        if (
            previous.get("status") == "ok"
            and previous["buffer"] == width
            and previous["data_sha256"] == digest
            and previous["score_sha256"] == sha256(scores)
        ):
            return previous
        raise ValueError(
            f"Stale checkpoint for {name}, {model}. Check the inputs and score files."
        )

    row = dict(
        file=name,
        model=model,
        n=len(labels),
        positives=int(labels.sum()),
        buffer=width,
        data_sha256=digest,
        score_cached=scores.exists(),
    )
    start = time.perf_counter()
    if scores.exists():
        values = np.load(scores, allow_pickle=False)
    else:
        values = np.asarray(fit(model, name, features))
    if values.shape != labels.shape or not np.isfinite(values).all():
        raise ValueError(f"Nonfinite or misaligned scores for {name}, {model}")
    if not row["score_cached"]:
        scores.parent.mkdir(parents=True, exist_ok=True)
        partial = scores.with_suffix(".part.npy")
        np.save(partial, values, allow_pickle=False)
        partial.replace(scores)
        if model == "LOF" and name == LONG_SERIES:
            row["execution_note"] = (
                "Identical nearest-neighbor query reuse. Full fitted sample retained."
            )
    row["detector_seconds"] = time.perf_counter() - start
    row["score_sha256"] = sha256(scores)

    start = time.perf_counter()
    metrics = rank_vus(labels, values, width, sample_counts=(250, 1000))
    row["metric_seconds"] = time.perf_counter() - start
    for area in ("pr", "roc"):
        row[f"exact_{area}"] = metrics[f"vus_{area}"]
        for count, result in metrics["sampled"].items():
            row[f"k{count}_{area}"] = result[f"vus_{area}"]
    row["status"] = "ok"
    record.parent.mkdir(parents=True, exist_ok=True)
    partial = record.with_suffix(".part")
    partial.write_text(json.dumps(row, indent=2) + "\n")
    partial.replace(record)
    return row


def process(name, expected_hash):
    verify_source()
    from TSB_AD.utils.slidingWindows import find_length_rank

    path = DATA / "TSB-AD-U" / name
    if sha256(path) != expected_hash:
        raise ValueError(f"Input hash mismatch for {name}")
    frame = pd.read_csv(path).dropna()
    features = frame.iloc[:, :-1].to_numpy(float)
    labels = frame.Label.to_numpy(int)
    with threadpool_limits(1):
        width = int(find_length_rank(features[:, :1], rank=1))
        return [
            evaluate(name, m, features, labels, width, expected_hash) for m in MODELS
        ]


def main():
    verify_source()
    expected = input_hashes()
    names = pd.read_csv(TSB / "Datasets/File_List/TSB-AD-U-Eva.csv").file_name.tolist()
    if set(names) != set(expected) or len(names) != len(expected):
        raise ValueError("The evaluation list differs from the frozen cohort.")
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(process, name, expected[name]): name for name in names}
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            print(f"{i}/{len(names)} {jobs[job]}", flush=True)


if __name__ == "__main__":
    main()
