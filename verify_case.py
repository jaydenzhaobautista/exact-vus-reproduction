import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.inputs import DATA, SCORES
from vendor.compiled import load

ROOT = Path(__file__).resolve().parent
from vendor import reference_metric

m = reference_metric()
dta = load()
name = "260_IOPS_id_1_WebService_tr_5000_1st_11804.csv"
model = "Sub_PCA"
y = pd.read_csv(DATA / "TSB-AD-U" / name).Label.to_numpy(int)
s = np.load(SCORES / model / (Path(name).stem + ".npy"))
B = 8
rows = []
for impl, k, fn in [
    ("upstream", 250, lambda: m.RangeAUC_volume_opt(y, s, B, 250)[-1]),
    ("upstream", 1000, lambda: m.RangeAUC_volume_opt(y, s, B, 1000)[-1]),
    ("compiled", len(y), lambda: dta.VolumeUnderPR(B, len(y))._compute(y, s)),
    ("upstream", len(y), lambda: m.RangeAUC_volume_opt(y, s, B, len(y))[-1]),
]:
    start = time.perf_counter()
    v = fn()
    row = dict(
        file=name,
        model=model,
        implementation=impl,
        thresholds=k,
        value=float(v),
        seconds=time.perf_counter() - start,
    )
    rows.append(row)
    print(row, flush=True)
    (ROOT / "results/real_case_reference.json").write_text(json.dumps(rows, indent=2))
