"""Replay frozen results, check the evaluator, or rerun public-data experiments."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from experiments.inputs import download

ROOT = Path(__file__).resolve().parent


def run(name, *options):
    if name.startswith("experiments."):
        subprocess.run([sys.executable, "-m", name, *options], cwd=ROOT, check=True)
        return
    subprocess.run([sys.executable, str(ROOT / name), *options], cwd=ROOT, check=True)


def replay():
    from experiments.selection import winner
    import numpy as np
    import pandas as pd

    cached = ROOT / "cached"
    out = ROOT / "output" / "replay"
    out.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((cached / "SHA256.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((cached / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cached measurement changed: {name}")
    run("analyze_cohort.py", "--cached")
    run("analyze_grid.py", "--cached")

    def compare(actual, expected):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for k in expected:
                compare(actual[k], expected[k])
        elif isinstance(expected, (int, float)):
            np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=0)
        else:
            assert actual == expected

    for name in ["cohort_summary.json", "grid_summary.json"]:
        compare(
            json.loads((out / name).read_text()),
            json.loads((ROOT / "cached" / name).read_text()),
        )
    summary = {}
    b = pd.read_csv(ROOT / "cached/buffer_robustness.csv")
    for width, g in b.groupby("buffer"):
        losses = []
        for _, h in g.groupby("file"):
            h = h.set_index("model")
            losses.append(h.exact.max() - h.loc[winner(h, "sampled", "exact"), "exact"])
        e = abs(g.exact - g.sampled)
        summary[str(width)] = {
            "n": len(g),
            "mae": float(e.mean()),
            "max_error": float(e.max()),
            "winner_changes": int((np.array(losses) > 1e-10).sum()),
            "max_regret": float(max(losses)),
            "regret_above_01": int((np.array(losses) > 0.01).sum()),
        }
    compare(summary, json.loads((ROOT / "cached/buffer_summary.json").read_text()))
    (out / "buffer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    raw = json.loads((ROOT / "cached/stronger_runtime.json").read_text())
    t = pd.DataFrame(
        [
            {**r, "median_seconds": float(np.median(r["seconds"]))}
            for r in raw
            if r["status"] == "ok"
        ]
    )
    p = t.pivot(index=["file", "model"], columns="method", values="median_seconds")
    timing = {}
    for method in p:
        ratios = (p[method] / p.exact).dropna()
        seconds = p[method].dropna()
        timing[method] = {
            "n": len(ratios),
            "median_ratio": float(ratios.median()),
            "min_ratio": float(ratios.min()),
            "max_ratio": float(ratios.max()),
            "exact_faster": int((ratios > 1).sum()),
            "median_seconds": float(seconds.median()),
        }
    compare(
        timing,
        json.loads((ROOT / "cached/stronger_runtime_summary.json").read_text())[
            "methods"
        ],
    )
    (out / "runtime_replayed.json").write_text(json.dumps(timing, indent=2) + "\n")
    nab = pd.read_csv(ROOT / "cached/nab_replication.csv")
    nab = nab[(nab.status == "ok") & (nab.control == False)]
    groups = [g for _, g in nab.groupby("file") if len(g) == 14]
    losses = [
        g.exact_pr.max() - g.loc[winner(g, "k250_pr", "exact_pr"), "exact_pr"]
        for g in groups
    ]
    ns = {
        "outputs": len(nab),
        "complete_comparisons": len(groups),
        "winner_changes": int(sum(v > 1e-10 for v in losses)),
        "mae": float(abs(nab.exact_pr - nab.k250_pr).mean()),
        "max_error": float(abs(nab.exact_pr - nab.k250_pr).max()),
    }
    assert (
        ns["outputs"] == 643
        and ns["complete_comparisons"] == 45
        and ns["winner_changes"] == 0
    )
    (out / "nab_summary.json").write_text(json.dumps(ns, indent=2) + "\n")
    run("summarize_timing.py", "--cached")
    compare(
        json.loads((out / "runtime_dispersion.json").read_text()),
        json.loads((ROOT / "cached/runtime_dispersion.json").read_text()),
    )
    run("experiments.neural_replay")
    run("experiments.selection")
    run("experiments.strata", "--cached")
    run("experiments.scaling", "--cached")
    run("make_figures.py", "--cached")
    run("make_mechanism.py", "--cached")
    print(
        "PASS: frozen cohort, grids, buffers and raw timing medians reproduce the reported summaries. NAB:",
        ns,
    )


def experiments():
    # Protect older checkouts where replay populated the inference directory.
    if (ROOT / "results/.cached-replay").exists():
        raise RuntimeError(
            "Use a fresh checkout for a full rerun, or move results/ aside first."
        )
    for name in [
        "experiments.detectors",
        "analyze_cohort.py",
        "experiments.grids",
        "analyze_grid.py",
        "experiments.buffers",
        "verify_real_sparse.py",
        "verify_cache_manifest.py",
        "experiments.timing",
        "summarize_timing.py",
        "experiments.ablation",
        "experiments.density",
        "verify_case.py",
        "make_figures.py",
        "make_mechanism.py",
    ]:
        run(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for option in [
        "cached",
        "demo",
        "check",
        "download",
        "download-nab",
        "experiments",
        "nab",
    ]:
        g.add_argument("--" + option, action="store_true")
    a = p.parse_args()
    if a.experiments or a.nab:
        (ROOT / "results").mkdir(exist_ok=True)
    if a.cached:
        replay()
    elif a.demo:
        run("demo.py")
    elif a.check:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "not external_data", "tests"],
            cwd=ROOT,
            check=True,
        )
    elif a.download:
        download()
    elif a.download_nab:
        download(True)
    elif a.experiments:
        experiments()
    elif a.nab:
        run("experiments.nab")


if __name__ == "__main__":
    main()
