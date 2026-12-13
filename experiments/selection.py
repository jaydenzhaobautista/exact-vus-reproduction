"""Compare sampled and exact winners without relying on detector row order."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .inputs import CACHED, DATA, ROOT

TOL = 1e-10
SEEDS = (2024, 2025, 2026)


def tied_maxima(values):
    """Identify every detector within tolerance of its row maximum."""
    return values.max(axis=1, keepdims=True) - values <= TOL


def sampled_winners(exact, sampled):
    """Credit the best exact score among all sampled winners within tolerance.

    Each row is one series and each column is a candidate detector. A switch
    counts only when every sampled maximizer misses the best exact value.
    """
    exact = np.asarray(exact, dtype=float)
    sampled = np.asarray(sampled, dtype=float)
    if exact.ndim != 2 or exact.shape != sampled.shape or not exact.shape[1]:
        raise ValueError("Expected two aligned series-by-detector matrices")
    if not np.isfinite(exact).all() or not np.isfinite(sampled).all():
        raise ValueError("Comparison contains missing or nonfinite detector scores")
    eligible = tied_maxima(sampled)
    return np.where(eligible, exact, -np.inf).argmax(axis=1)


def selection_loss(exact, sampled):
    """Measure loss in exact VUS-PR from selecting with the sampled grid."""
    winners = sampled_winners(exact, sampled)
    exact = np.asarray(exact, dtype=float)
    return exact.max(axis=1) - exact[np.arange(len(winners)), winners]


def winner(frame, sampled, exact):
    """Return the row label for the preferred detector in a single series."""
    position = sampled_winners([frame[exact].to_numpy()], [frame[sampled].to_numpy()])[
        0
    ]
    return frame.index[position]


def compare(rows, sampled="k250_pr", exact="exact_pr"):
    scores = rows.pivot(index="file", columns="model", values=exact)
    grid = rows.pivot(index="file", columns="model", values=sampled).reindex_like(
        scores
    )
    losses = pd.Series(selection_loss(scores, grid), index=scores.index)
    tied = tied_maxima(grid.to_numpy())
    worst = scores.max(axis=1) - scores.where(tied).min(axis=1)
    summary = {
        "ties": int((tied.sum(axis=1) > 1).sum()),
        "extra_possible": int(((losses <= TOL) & (worst > TOL)).sum()),
        "series": len(scores),
        "changes": int((losses > TOL).sum()),
        "gt01": int((losses > 0.01).sum()),
        "max_loss": float(losses.max()),
        "mean_exact": scores.mean().sort_values(ascending=False).to_dict(),
        "mean_sampled": grid.mean().sort_values(ascending=False).to_dict(),
    }
    if {"PatchTST", "Moirai2"} <= set(scores.columns):
        gap = scores.PatchTST - scores.Moirai2
        sampled_gap = grid.PatchTST - grid.Moirai2
        flipped = (
            (gap * sampled_gap < 0) & (gap.abs() > TOL) & (sampled_gap.abs() > TOL)
        )
        summary["neural_reversals"] = int(flipped.sum())
        summary["neural_mae"] = (
            (scores - grid).abs()[["PatchTST", "Moirai2"]].mean().to_dict()
        )
    return losses, summary


def signal_digest(name):
    frame = pd.read_csv(DATA / "TSB-AD-U" / name).dropna()
    signal = frame.iloc[:, 0].to_numpy("<f8").tobytes()
    labels = frame.Label.to_numpy("int8").tobytes()
    return hashlib.sha256(signal + labels).hexdigest()


def analyze(neural, output, check_inputs=False):
    output.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(CACHED / "cohort_completed.csv")
    if neural.resolve() == CACHED.resolve():
        forecasts = pd.read_csv(CACHED / "modern/Moirai2_verified.csv")
        first = pd.read_csv(CACHED / "modern/PatchTST_verified.csv")
        repeats = pd.read_csv(CACHED / "seeds/repeats.csv")
        manifest = pd.read_csv(CACHED / "modern/PatchTST_manifest.csv")
    else:
        # The offline scoring command writes one manifest per model and seed.
        def read_run(model, seed):
            frame = pd.read_csv(neural / model / str(seed) / "manifest.csv")
            if not frame.model.eq(model).all() or not frame.seed.eq(seed).all():
                raise ValueError(f"Unexpected model or seed for {model} {seed}")
            return frame

        forecasts = read_run("Moirai2", SEEDS[0])
        first = manifest = read_run("PatchTST", SEEDS[0])
        repeats = pd.concat([read_run("PatchTST", seed) for seed in SEEDS[1:]])
    clean = manifest.loc[manifest.train_positives == 0, "file"]
    if not manifest.file.is_unique or set(manifest.file) != set(original.file):
        raise ValueError("Training prefixes do not match the cohort")
    losses, summaries = {}, {}
    losses["statistical"], summaries["statistical"] = compare(original)
    for seed in SEEDS:
        patch = first if seed == SEEDS[0] else repeats[repeats.seed == seed]
        rows = pd.concat([original, forecasts, patch], ignore_index=True)
        if rows.file.nunique() != 350 or rows.model.nunique() != 6 or len(rows) != 2100:
            raise ValueError(f"Incomplete six-detector comparison for seed {seed}")
        if rows.groupby("file").buffer.nunique().ne(1).any():
            raise ValueError(f"Buffer mismatch for seed {seed}")
        key = str(seed)
        losses[key], summaries[key] = compare(rows)
        _, summaries[key + "_clean"] = compare(rows[rows.file.isin(clean)])

    frame = pd.DataFrame(losses)
    digest = pd.read_csv(CACHED / "seeds/series_identity.csv", index_col="file")[
        "signal_and_label_sha256"
    ]
    if not digest.index.is_unique or set(digest.index) != set(frame.index):
        raise ValueError("Signal keys do not match the cohort")
    if check_inputs:
        for name in frame.index:
            if signal_digest(name) != digest.loc[name]:
                raise ValueError(f"Signal or labels differ for {name}")
    unique = frame.loc[~digest.reindex(frame.index).duplicated()]
    summaries["distinct_pairs"] = {
        "n": len(unique),
        "changes": (unique > TOL).sum().to_dict(),
        "losses_gt_01": (unique > 0.01).sum().to_dict(),
    }
    across = frame[[str(s) for s in SEEDS]]
    summaries["across_seeds"] = {
        "changes_all": int((across.min(axis=1) > TOL).sum()),
        "losses_gt_01_all": int((across.min(axis=1) > 0.01).sum()),
        "changes_any": int((across.max(axis=1) > TOL).sum()),
    }
    frame["signal_and_label_sha256"] = digest
    frame.to_csv(output / "loss_by_series.csv")
    (output / "seed_results.json").write_text(json.dumps(summaries, indent=2) + "\n")
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--neural",
        type=Path,
        default=CACHED,
        help="Root of completed offline runs (defaults to the frozen tables)",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "output/replay")
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Recompute signal hashes from the local benchmark",
    )
    args = parser.parse_args()
    result = analyze(args.neural, args.out, args.check_inputs)
    for key in ("statistical", "2024", "2025", "2026"):
        row = result[key]
        print(key, row["changes"], "switches,", row["gt01"], "above 0.01")
    print("Across all seeds", result["across_seeds"])
