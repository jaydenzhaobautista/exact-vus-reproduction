"""Verify the frozen score ZIP or recompute its VUS metrics from TSB-AD labels."""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from exact_vus import sparse_vus

from .inputs import CACHED, DATA, sha256
from .neural_replay import MODELS, TOLERANCE, read_rows

ARCHIVE_SHA256 = "cf25db30b96fdd5fc3cc9d654f13cd9c36f8edcc18bf644f0867dfab3082476e"


def records():
    """Derive archive paths and expected values from the original experiment logs."""
    primary = read_rows(CACHED / "cohort_completed.csv")
    lengths = {r["file"]: r["n"] for r in primary}
    rows = list(primary)
    for model in MODELS:
        metrics = {
            r["file"]: r for r in read_rows(CACHED / "modern" / f"{model}_verified.csv")
        }
        for row in read_rows(CACHED / "modern" / f"{model}_manifest.csv"):
            rows.append({**metrics[row["file"]], **row})
    rows.extend(read_rows(CACHED / "seeds/repeats.csv"))

    by_series = defaultdict(dict)
    for row in rows:
        name, model = row["file"], row["model"]
        seed = row.get("seed", "2024") if model == "PatchTST" else ""
        path = (
            Path("scores") / model / seed / Path(name).with_suffix(".npy")
        ).as_posix()
        by_series[name][path] = dict(row, n=lengths[name], patchtst_seed=seed)
    if len(by_series) != 350 or any(len(group) != 8 for group in by_series.values()):
        raise ValueError("Expected eight detector outputs for each of 350 series")
    return by_series


def check_manifest(archive, groups):
    expected = {path: row for group in groups.values() for path, row in group.items()}
    names = archive.namelist()
    if len(set(names)) != len(names) or set(names) != set(expected) | {
        "README.txt",
        "manifest.csv",
    }:
        raise ValueError("Unexpected, duplicate or missing archive member")
    manifest = csv.DictReader(io.StringIO(archive.read("manifest.csv").decode()))
    fields = (
        "file",
        "model",
        "patchtst_seed",
        "n",
        "buffer",
        "data_sha256",
        "score_sha256",
    )
    for item in manifest:
        path = item["path"]
        row = expected.pop(path, None)
        if row is None or any(item[key] != row[key] for key in fields):
            raise ValueError(f"Manifest mismatch for {path}")
    if expected:
        raise ValueError("Incomplete score manifest")


def read_score(archive, path, row):
    raw = archive.read(path)
    if hashlib.sha256(raw).hexdigest() != row["score_sha256"]:
        raise ValueError(f"Score checksum mismatch for {path}")
    score = np.load(io.BytesIO(raw), allow_pickle=False)
    if score.shape != (int(row["n"]),) or not np.isfinite(score).all():
        raise ValueError(f"Invalid score vector for {path}")
    return score


def check_metrics(labels, scores, row, path):
    result = sparse_vus(labels, scores, int(row["buffer"]), sample_counts=(250, 1000))
    errors = []
    for prefix, values in [
        ("exact", result),
        ("k250", result["sampled"][250]),
        ("k1000", result["sampled"][1000]),
    ]:
        for metric in ("pr", "roc"):
            key = f"{prefix}_{metric}"
            # The two additional PatchTST runs recorded only exact and 250-rank PR.
            if key not in row:
                continue
            error = abs(values["vus_" + metric] - float(row[key]))
            if not error <= TOLERANCE:
                raise ValueError(f"{path} differs from {key} by {error}")
            errors.append(error)
    return len(errors), max(errors)


def check_batch(task):
    filename, groups, evaluate = task
    if evaluate:
        import pandas as pd

    count, worst = 0, 0.0
    with ZipFile(filename) as archive:
        for name, group in groups:
            if evaluate:
                source = DATA / "TSB-AD-U" / name
                if not source.is_file():
                    raise FileNotFoundError(
                        f"{source} missing. Run python reproduce.py --download first."
                    )
                if {r["data_sha256"] for r in group.values()} != {sha256(source)}:
                    raise ValueError(f"Benchmark checksum mismatch for {name}")
                labels = pd.read_csv(source).dropna().Label.to_numpy(int)
            for path, row in group.items():
                scores = read_score(archive, path, row)
                if evaluate:
                    n, error = check_metrics(labels, scores, row, path)
                    count += n
                    worst = max(worst, error)
    return count, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to astad-frozen-scores-v1.zip")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Recompute the metrics using local benchmark labels",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel processes for evaluation"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if sha256(args.archive) != ARCHIVE_SHA256:
        raise ValueError(
            "Wrong archive or incomplete download. Check the v1 release checksum."
        )
    groups = records()
    with ZipFile(args.archive) as archive:
        check_manifest(archive, groups)

    items = sorted(groups.items())
    workers = min(args.workers, len(items)) if args.evaluate else 1
    if workers == 1:
        results = [check_batch((args.archive, items, args.evaluate))]
    else:
        # Each process opens the ZIP once and reads all eight outputs per series.
        tasks = [(args.archive, items[i::workers], True) for i in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(check_batch, tasks))
    print("Verified 2,800 original score arrays across 350 series.")
    if args.evaluate:
        count = sum(n for n, _ in results)
        if count != 14000:
            raise ValueError(f"Expected 14,000 recorded metrics, found {count}")
        print(
            f"Matched {count:,} metric values. Maximum absolute error {max(e for _, e in results):.3g}."
        )


if __name__ == "__main__":
    main()
