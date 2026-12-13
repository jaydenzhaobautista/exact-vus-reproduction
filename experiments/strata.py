"""Stratify frozen, four-detector TSB-AD-U results without fitting any model."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .inputs import CACHED, SCORES, ROOT
from .selection import TOL, compare, winner

KEY = ["file", "model"]


def read(path):
    # Preserve the original binary64 values even on pandas versions that parse
    # decimal CSV floats at reduced precision by default.
    scores = ("exact_pr", "k250_pr", "k1000_pr", "exact", "pr", "regret")
    return pd.read_csv(path, converters={key: float for key in scores})


def count_distinct(cohort, folder):
    rows = []
    for row in cohort.itertuples():
        raw = (folder / row.model / (Path(row.file).stem + ".npy")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.score_sha256:
            raise ValueError(f"Score digest mismatch for {row.file} {row.model}")
        scores = np.load(io.BytesIO(raw), allow_pickle=False).astype(
            np.float64, copy=False
        )
        assert scores.shape == (row.n,) and np.isfinite(scores).all()
        scores.sort()
        distinct = 1 + np.count_nonzero(scores[1:] != scores[:-1])
        rows.append((row.file, row.model, row.score_sha256, distinct))
    return pd.DataFrame(rows, columns=[*KEY, "score_sha256", "distinct"]).sort_values(
        KEY
    )


def summarize(z, label, group, k):
    return dict(
        k=k,
        split=label,
        group=group,
        series=len(z),
        outputs=4 * len(z),
        mae=z.mae.mean(),
        max_error=z.max_error.max(),
        changes=int((z.loss > TOL).sum()),
        losses_above_01=int((z.loss > 0.01).sum()),
        mean_loss=z.loss.mean(),
        max_loss=z.loss.max(),
    )


def analyze(rows, grid, selection, k):
    # Match the original ordering within each file, including ties for first.
    sampled = f"k{k}_pr"
    grid = grid[grid.grid == str(k)].set_index(KEY).sort_index()
    original = rows.set_index(KEY).sort_index()
    assert original.index.equals(grid.index)
    discrepancy = np.abs(
        original[["exact_pr", sampled]].to_numpy() - grid[["exact", "pr"]].to_numpy()
    ).max()
    assert discrepancy < 3e-10
    print(f"K={k} full/sparse max discrepancy (exact or sampled) {discrepancy:.3g}")
    g = rows.assign(error=(rows.exact_pr - rows[sampled]).abs()).groupby("file")
    series = g.agg(
        n=("n", "first"),
        positives=("positives", "first"),
        sum_distinct=("distinct", "sum"),
        mae=("error", "mean"),
        max_error=("error", "max"),
    )
    best = rows.loc[g.exact_pr.idxmax()].set_index("file")
    chosen = rows.loc[
        [winner(group, sampled, "exact_pr") for _, group in rows.groupby("file")]
    ].set_index("file")
    series["loss"], _ = compare(rows, sampled=sampled)
    previous = selection[selection.k == k].set_index("file").sort_index()
    assert series.index.equals(previous.index)
    assert (best.model == previous.exact_winner).all()
    assert (chosen.model == previous.sampled_winner).all()
    assert ((series.loss > TOL) == previous.changed).all()
    np.testing.assert_allclose(series.loss, previous.regret, rtol=0, atol=1e-14)
    # Each model contributes n scores. A tied block of size m contributes m-1 repeats.
    series["repeat_fraction"] = 1 - series.sum_distinct / (4 * series.n)
    splits = [
        ("prevalence", 100 * series.positives < series.n, "<1%", ">=1%"),
        ("length", series.n < 10000, "<10000", ">=10000"),
        ("repeat_fraction", series.sum_distinct > 3 * series.n, "<25%", ">=25%"),
    ]
    result = [summarize(series, "overall", "all", k)]
    for label, mask, low, high in splits:
        result.append(summarize(series[mask], label, low, k))
        result.append(summarize(series[~mask], label, high, k))
    # Distinguish within-family variation from the mix of sources in each bin.
    series["family"] = series.index.str.split("_").str[1]
    series["prevalence"] = np.where(100 * series.positives < series.n, "<1%", ">=1%")
    return series.assign(k=k), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=CACHED)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Use stored distinct counts in place of frozen score arrays.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "output/replay/strata")
    args = parser.parse_args()
    cohort = read(args.results / "cohort_completed.csv")
    assert len(cohort) == 1400 and cohort.status.eq("ok").all()
    assert set(cohort.model) == {"Sub_PCA", "LOF", "Sub_HBOS", "Sub_IForest"}
    assert cohort.file.nunique() == 350 and not cohort.duplicated(KEY).any()
    assert (
        cohort.groupby("file")[["n", "positives", "buffer"]].nunique().eq(1).all().all()
    )
    counts = (
        read(CACHED / "distinct.csv")
        if args.cached
        else count_distinct(cohort, args.scores)
    )
    rows = cohort.merge(counts, on=[*KEY, "score_sha256"], validate="one_to_one")
    assert len(rows) == len(cohort) and rows.distinct.between(1, rows.n).all()
    grid = read(args.results / "grid_comparison.csv")
    selection = read(args.results / "selection.csv")
    summaries, detail = [], []
    for k in (250, 1000):
        series, summary = analyze(rows, grid, selection, k)
        summaries.extend(summary)
        detail.append(series)
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.cached:
        counts.to_csv(args.out / "distinct.csv", index=False)
    combined = pd.concat(detail)
    combined.to_csv(args.out / "series.csv")
    breakdown = combined.groupby(["k", "family", "prevalence"])
    family_rows = [
        summarize(z, family, group, k) for (k, family, group), z in breakdown
    ]
    families = pd.DataFrame(family_rows).rename(columns={"split": "family"})
    families.to_csv(args.out / "families.csv", index=False)
    for k, z in families.groupby("k"):
        both = z.pivot(index="family", columns="group", values="mae").dropna()
        higher = (both["<1%"] > both[">=1%"]).sum()
        print(
            f"K={k} larger MAE below 1% in {higher}/{len(both)} families spanning both groups"
        )
    report = pd.DataFrame(summaries)
    report.to_csv(args.out / "summary.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
