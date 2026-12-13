"""Recalculate the seven manuscript tables and draw the three figures."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import pandas as pd

from .inputs import CACHED, ROOT
from .neural_replay import read_rows
from .selection import compare, winner
from .strata import analyze as analyze_strata
from .strata import read

TABLE_HEADERS = {
    "case_results": (
        "Series",
        "Points",
        "Positives",
        "Percent positive",
        "Buffer",
        "Sampled winner",
        "Exact winner",
        "Loss",
    ),
    "main": ("Grid", "MAE", "Maximum error", "Winner changes", "Maximum loss"),
    "strata": ("Group", "Series", "MAE", "Winner changes", "Losses above 0.01"),
    "workload_results": (
        "Series",
        "Points",
        "Buffer",
        "Support (%)",
        "Events",
        "Distinct scores",
        "Compiled / support",
        "Full / support",
    ),
    "runtime_results": ("Method", "Workloads", "Median ratio", "Ratio range"),
    "scaling": (
        "Setting",
        "Support (ms / MiB)",
        "Full (ms / MiB)",
        "Compiled (ms / MiB)",
    ),
    "buffer_results": (
        "Buffer",
        "MAE",
        "Winner changes",
        "Losses above 0.01",
        "Maximum loss",
    ),
}
DETECTORS = {"LOF": "LOF", "Sub_IForest": "IF", "Sub_HBOS": "HBOS", "Sub_PCA": "PCA"}
GRIDS = {
    "250": "Uniform 250",
    "1000": "Uniform 1,000",
    "4000": "Uniform 4,000",
    "geometric250": "Geometric 250",
}
SCALING = {
    "center": "Base",
    "n_20000": "n=20,000",
    "n_500000": "n=500,000",
    "B_2": "B=2",
    "B_250": "B=250",
    "percent_1": "1% support",
    "percent_99": "99% support",
    "events_1": "1 event",
    "events_180": "180 events",
}
STRATA = (
    "Positives <1%",
    "Positives ≥1%",
    "n<10,000",
    "n≥10,000",
    "Repeats <25%",
    "Repeats ≥25%",
)


def _series_name(filename):
    number, family, *_ = filename.split("_")
    return f"{family} {number}"


def _fraction(value):
    return f"{value:.5f}"[1:]


def _case_rows(cohort):
    losses, _ = compare(cohort)
    selected = losses[losses > 0.01].sort_values(ascending=False)
    for filename, loss in selected.items():
        rows = cohort[cohort.file == filename]
        sampled = rows.loc[winner(rows, "k250_pr", "exact_pr")]
        exact = rows.loc[rows.exact_pr.idxmax()]
        yield [
            _series_name(filename),
            f"{exact.n:,}",
            exact.positives,
            f"{100 * exact.positives / exact.n:.3f}",
            exact.buffer,
            DETECTORS[sampled.model],
            DETECTORS[exact.model],
            f"{loss:.5f}",
        ]


def _grid_rows(grid):
    for key, label in GRIDS.items():
        rows = grid[grid.grid == key]
        _, summary = compare(rows, sampled="pr", exact="exact")
        errors = (rows.exact - rows.pr).abs()
        yield [
            label,
            _fraction(errors.mean()),
            _fraction(errors.max()),
            summary["changes"],
            _fraction(summary["max_loss"]),
        ]
    yield ["Exact", 0, 0, 0, 0]


def _strata_rows(cohort, grid, cached):
    counts = read(cached / "distinct.csv")
    rows = cohort.merge(
        counts, on=["file", "model", "score_sha256"], validate="one_to_one"
    )
    if len(rows) != len(cohort):
        raise ValueError("Distinct counts do not cover the frozen cohort")
    _, summaries = analyze_strata(rows, grid, read(cached / "selection.csv"), 250)
    for label, row in zip(STRATA, summaries[1:], strict=True):
        yield [
            label,
            row["series"],
            _fraction(row["mae"]),
            row["changes"],
            row["losses_above_01"],
        ]


def _runtime_tables(cached):
    raw = json.loads((cached / "stronger_runtime.json").read_text())
    if len(raw) != 272 or any(
        row["status"] != "ok" or len(row["seconds"]) != 3 for row in raw
    ):
        raise ValueError("Unexpected real workload timing trials")
    times = {
        (row["file"], row["model"], row["method"]): median(row["seconds"])
        for row in raw
    }
    groups = defaultdict(list)
    for row in json.loads((cached / "runtime_ablation.json").read_text()):
        groups[row["file"]].append(row)

    workloads = []
    for name, rows in sorted(groups.items()):
        sample = rows[0]
        distinct = [row["distinct_scores"] for row in rows]
        compiled_ratio = median(
            times[name, row["model"], "compiled250"]
            / times[name, row["model"], "exact"]
            for row in rows
        )
        full_ratio = median(
            median(row["timings"]["full"]) / median(row["timings"]["support"])
            for row in rows
        )
        workloads.append(
            [
                _series_name(name),
                f"{sample['n']:,}",
                sample["buffer"],
                f"{100 * sample['support_fraction']:.1f}",
                sample["original_events"],
                f"{min(distinct):,}–{max(distinct):,}",
                f"{compiled_ratio:.2f}",
                f"{full_ratio:.2f}",
            ]
        )

    methods = []
    for kind, label in zip(
        (
            "compiled250",
            "compiled1000",
            "compiled4000",
            "geometric250",
            "compiled_distinct",
        ),
        (*GRIDS.values(), "All distinct scores"),
        strict=True,
    ):
        ratios = [
            elapsed / times[filename, model, "exact"]
            for (filename, model, method), elapsed in times.items()
            if method == kind
        ]
        methods.append(
            [
                label,
                len(ratios),
                f"{median(ratios):.2f}×",
                f"{min(ratios):.2f}–{max(ratios):.2f}",
            ]
        )
    return workloads, methods


def _scaling_rows(cached):
    trials = json.loads((cached / "scaling.json").read_text())["rows"]
    for key, label in SCALING.items():
        cells = [label]
        for method in ("exact", "full", "compiled250"):
            row = trials[key]["methods"][method]
            seconds = row["seconds"]
            peak_bytes = [trial["peak_bytes"] for trial in row["memory_trials"]]
            if len(seconds) != 3 or len(peak_bytes) != 5:
                raise ValueError(f"Missing scaling trials: {key}, {method}")
            cells.append(
                f"{median(seconds) * 1000:.1f} / {median(peak_bytes) / 2**20:.0f}"
            )
        yield cells


def _buffer_rows(cached):
    data = pd.DataFrame(read_rows(cached / "buffer_robustness.csv"))
    data = data.assign(
        buffer=data.buffer.astype(int),
        exact=data.exact.astype(float),
        sampled=data.sampled.astype(float),
    )
    for width, rows in data.groupby("buffer"):
        _, summary = compare(rows, sampled="sampled", exact="exact")
        errors = (rows.exact - rows.sampled).abs()
        yield [
            width,
            _fraction(errors.mean()),
            summary["changes"],
            summary["gt01"],
            _fraction(summary["max_loss"]),
        ]


def paper_tables(cached=CACHED):
    """Calculate and verify portable text cells against the paper snapshot."""
    cohort = read(cached / "cohort_completed.csv")
    grid = read(cached / "grid_comparison.csv")
    workloads, methods = _runtime_tables(cached)
    tables = {
        "case_results": list(_case_rows(cohort)),
        "main": list(_grid_rows(grid)),
        "strata": list(_strata_rows(cohort, grid, cached)),
        "workload_results": workloads,
        "runtime_results": methods,
        "scaling": list(_scaling_rows(cached)),
        "buffer_results": list(_buffer_rows(cached)),
    }
    expected = json.loads(
        (cached / "paper_table_rows.json").read_text(encoding="utf-8")
    )
    for name, rows in tables.items():
        actual = [[str(value) for value in row] for row in rows]
        if actual != expected[name]:
            raise ValueError(
                f"Table {name} differs from the checked paper rows: {actual}"
            )
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/report")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    tables = paper_tables()
    table_dir = args.out / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (table_dir / f"{name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(TABLE_HEADERS[name])
            writer.writerows(rows)
    print(
        f"Verified {sum(map(len, tables.values()))} rows across {len(tables)} tables."
    )
    if not args.tables_only:
        from .report_figures import draw_figures

        draw_figures(CACHED, args.out / "figures")
        print(f"Created three figures in {args.out / 'figures'}.")


if __name__ == "__main__":
    main()
