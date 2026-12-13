"""Replay frozen results, check the evaluator, or rerun public-data experiments."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(name, *options):
    subprocess.run([sys.executable, str(ROOT / name), *options], cwd=ROOT, check=True)


def replay():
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
            losses.append(h.exact.max() - h.loc[h.sampled.idxmax(), "exact"])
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
    losses = [g.exact_pr.max() - g.loc[g.k250_pr.idxmax(), "exact_pr"] for g in groups]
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
    run("make_figures.py", "--cached")
    run("make_mechanism.py", "--cached")
    print(
        "PASS: frozen cohort, grids, buffers and raw timing medians reproduce the reported summaries. NAB:",
        ns,
    )


def download(nab=False):
    info = json.loads((ROOT / "input-archives.json").read_text())
    downloads = ROOT / ".downloads"
    downloads.mkdir(exist_ok=True)
    for key in ["nab"] if nab else ["tsbad_source", "tsbad_data"]:
        item = info[key]
        path = downloads / (key + ".zip")
        if not path.exists():
            request = urllib.request.Request(
                item["url"], headers={"User-Agent": "exact-vus-reproduction"}
            )
            with urllib.request.urlopen(request) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if (
            "sha256" in item
            and hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise RuntimeError(
                key
                + " archive differs from the recorded snapshot; inspect the source before rerunning."
            )
        if key == "nab":
            (ROOT / "data").mkdir(exist_ok=True)
            shutil.copy2(path, ROOT / "data/NAB.zip")
            continue
        destination = ROOT / ("vendor" if key == "tsbad_source" else "data")
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe archive path")
            z.extractall(destination)
    if not nab:
        with (ROOT / "cached/cohort_completed.csv").open(newline="") as stream:
            expected = {}
            for row in csv.DictReader(stream):
                if (
                    expected.setdefault(row["file"], row["data_sha256"])
                    != row["data_sha256"]
                ):
                    raise ValueError("Conflicting input hashes")
        if len(expected) != 350:
            raise ValueError("Expected 350 benchmark files")
        for name, digest in expected.items():
            assert (
                hashlib.sha256((ROOT / "data/TSB-AD-U" / name).read_bytes()).hexdigest()
                == digest
            ), name
        source = next((ROOT / "vendor").glob("TSB-AD-*"))
        assert (source / "TSB_AD/evaluation/basic_metrics.py").read_bytes() == (
            ROOT / "vendor/tsbad_basic_metrics.py"
        ).read_bytes()
        print(
            "PASS: 350 data files and the pinned evaluator source match the recorded hashes."
        )


def experiments():
    # Protect older checkouts where replay populated the inference directory.
    if (ROOT / "results/.cached-replay").exists():
        raise RuntimeError(
            "Use a fresh checkout for a full rerun, or move results/ aside first."
        )
    for name in [
        "run_cohort.py",
        "analyze_cohort.py",
        "check_grid.py",
        "analyze_grid.py",
        "buffer_robustness.py",
        "verify_real_sparse.py",
        "verify_cache_manifest.py",
        "benchmark_stronger.py",
        "summarize_timing.py",
        "benchmark_ablation.py",
        "benchmark_density.py",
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
        run("run_nab_replication.py")


if __name__ == "__main__":
    main()
