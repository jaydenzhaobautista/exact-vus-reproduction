"""Audit the frozen neural tables using the standard library."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

from .inputs import CACHED, sha256

MODELS = ("PatchTST", "Moirai2")
REPEAT_SEEDS = (2025, 2026)
METRICS = ("exact_pr", "exact_roc", "k250_pr", "k250_roc", "k1000_pr", "k1000_roc")
TOLERANCE = 3e-12


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def provenance():
    return json.loads((CACHED / "modern/provenance.json").read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    for filename, expected in provenance()["records"].items():
        _require(sha256(CACHED / filename) == expected, f"Changed neural record: {filename}")

    base = read_rows(CACHED / "cohort_completed.csv")
    cohort = {row["file"]: row for row in base}
    _require(len(base) == 1400 and len(cohort) == 350, "Unexpected statistical cohort size")
    tallies = {}
    model_order = None
    training = {}
    for model in MODELS:
        manifest = read_rows(CACHED / "modern" / f"{model}_manifest.csv")
        verified = read_rows(CACHED / "modern" / f"{model}_verified.csv")
        order = [row["file"] for row in manifest]
        _require(len(order) == 350 and set(order) == set(cohort), f"Incomplete {model} manifest")
        _require(model_order is None or order == model_order, "Neural series order differs by model")
        model_order = order
        results = {row["file"]: row for row in verified}
        _require(len(verified) == 350 and set(results) == set(cohort), f"Incomplete {model} metrics")
        for row in manifest:
            name = row["file"]
            recorded = cohort[name]
            result = results[name]
            for key in ("n", "positives", "buffer", "data_sha256"):
                _require(row[key] == recorded[key], f"Misaligned {key}: {model} {name}")
            for key in ("n", "positives", "buffer", "model"):
                _require(row[key] == result[key], f"Manifest and metrics differ: {model} {name}")
            _require(row["model"] == model and len(row["score_sha256"]) == 64, f"Invalid manifest: {name}")
            prefix = int(Path(name).stem.split("_tr_")[1].split("_")[0])
            alignment = row["train_prefix"], row["train_positives"]
            _require(int(alignment[0]) == prefix and 0 <= int(alignment[1]) <= int(row["positives"]), name)
            _require(training.setdefault(name, alignment) == alignment, f"Prefix mismatch: {name}")
            for metric in METRICS:
                _require(math.isfinite(float(result[metric])) and 0 <= float(result[metric + "_check"]) < TOLERANCE,
                         f"Evaluator disagreement: {model} {name} {metric}")
        tallies[model] = len(manifest)

    repeats = read_rows(CACHED / "seeds/repeats.csv")
    keys = {(row["file"], int(row["seed"])) for row in repeats}
    _require(keys == {(name, seed) for name in cohort for seed in REPEAT_SEEDS} and len(repeats) == 700,
             "Expected 350 repeated fits per additional seed")
    for row in repeats:
        name = row["file"]
        _require(row["model"] == "PatchTST" and row["data_sha256"] == cohort[name]["data_sha256"]
                 and row["buffer"] == cohort[name]["buffer"] and len(row["score_sha256"]) == 64,
                 f"Misaligned repeated fit: {name}")
        _require(all(math.isfinite(float(row[key])) for key in ("exact_pr", "k250_pr"))
                 and 0 <= float(row["max_discrepancy"]) < TOLERANCE, f"Evaluator disagreement: {name}")
    identity = read_rows(CACHED / "seeds/series_identity.csv")
    _require(len(identity) == 350 and {row["file"] for row in identity} == set(cohort)
             and len({row["signal_and_label_sha256"] for row in identity}) == 336, "Invalid series identities")
    return tallies | dict(sorted(Counter(int(row["seed"]) for row in repeats).items()))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
