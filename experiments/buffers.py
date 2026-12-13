"""Fixed 0/50/100/500 buffer maxima on every frozen primary score array.

Expose per-width areas from the existing verified implementation without changing
its operations. One sweep to 500 produces prefix means for every requested B.
The ACF checkpoint is checked against the previously frozen result in each case.
"""

import os

for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[k] = "1"
import concurrent.futures
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exact_vus import exact

from .inputs import DATA, ROOT, SCORES

source = Path(exact.__file__).read_text()
DEST = ROOT / "results/buffer_cases"


def run(path):
    DEST.mkdir(parents=True, exist_ok=True)
    a = json.loads(path.read_text())
    name = a["file"]
    model = a["model"]
    out = DEST / (model + "__" + path.name)
    if out.exists():
        return json.loads(out.read_text())
    y = pd.read_csv(DATA / "TSB-AD-U" / name).dropna().Label.to_numpy(int)
    s = np.load(SCORES / model / (Path(name).stem + ".npy"))
    z = exact.buffer_areas(y, s, 500, (250,))
    ep = np.cumsum(z["per_buffer_pr"]) / np.arange(1, 502)
    sp = np.cumsum(z["per_buffer_sampled"][250]) / np.arange(1, 502)
    B = a["buffer"]
    np.testing.assert_allclose(
        [ep[B], sp[B]], [a["exact_pr"], a["k250_pr"]], atol=3e-12, rtol=0
    )
    r = dict(
        file=name,
        model=model,
        original_buffer=B,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        check_error=max(abs(ep[B] - a["exact_pr"]), abs(sp[B] - a["k250_pr"])),
        results={
            b: dict(exact=float(ep[b]), sampled=float(sp[b])) for b in [0, 50, 100, 500]
        },
    )
    out.write_text(json.dumps(r, indent=2))
    return r


if __name__ == "__main__":
    paths = sorted((ROOT / "results/cohort").glob("*/*.json"))
    assert len(paths) == 1400
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for i, r in enumerate(pool.map(run, paths)):
            rows.append(r)
            if i % 40 == 0:
                print(i + 1, "/1400", r["file"], flush=True)
    (ROOT / "results/buffer_robustness.json").write_text(json.dumps(rows, indent=2))
    flat = [
        dict(file=r["file"], model=r["model"], buffer=b, **v)
        for r in rows
        for b, v in r["results"].items()
    ]
    df = pd.DataFrame(flat)
    df.to_csv(ROOT / "results/buffer_robustness.csv", index=False)
    summary = {}
    for b, g in df.groupby("buffer"):
        changes = 0
        regrets = []
        large = 0
        for name, h in g.groupby("file"):
            e = h.set_index("model").exact
            s = h.set_index("model").sampled
            regret = float(e.max() - e.loc[s.idxmax()])
            changes += e.idxmax() != s.idxmax()
            large += regret > 0.01
            regrets.append(regret)
        summary[b] = dict(
            n=len(g),
            mae=float(abs(g.exact - g.sampled).mean()),
            max_error=float(abs(g.exact - g.sampled).max()),
            winner_changes=int(changes),
            max_regret=max(regrets),
            regret_above_01=int(large),
        )
    (ROOT / "results/buffer_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
