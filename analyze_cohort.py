"""Descriptive, paired approximation and selection errors. No detector retraining."""

import itertools
import json

import pandas as pd

from analysis_paths import analysis_paths
from experiments.selection import winner

inputs, outputs = analysis_paths()
if inputs != outputs:
    good = pd.read_csv(
        inputs / "cohort_completed.csv",
        converters={name: float for name in ("exact_pr", "k250_pr", "k1000_pr")},
    )
else:
    records = [
        json.loads(p.read_text()) for p in sorted((inputs / "cohort").glob("*/*.json"))
    ]
    good = pd.DataFrame(records)
if (
    len(good) != 1400
    or not good.status.eq("ok").all()
    or good.file.nunique() != 350
    or good.model.nunique() != 4
    or good.duplicated(["file", "model"]).any()
):
    raise ValueError("Expected a complete 350-series by four-detector cohort")
summary = dict(completed=int(len(good)), models={})
for model, z in good.groupby("model"):
    d = z.exact_pr - z.k250_pr
    summary["models"][model] = dict(
        n=len(z),
        mean_exact=float(z.exact_pr.mean()),
        mean_k250=float(z.k250_pr.mean()),
        mean_absolute_error=float(abs(d).mean()),
        max_absolute_error=float(abs(d).max()),
        errors_above_01=int((abs(d) > 0.01).sum()),
        errors_above_05=int((abs(d) > 0.05).sum()),
    )
complete = good.groupby("file").filter(lambda z: len(z) == 4)
selections = []
pairs = []
for file, z in complete.groupby("file"):
    z = z.set_index("model")
    best = z.exact_pr.idxmax()
    for k in [250, 1000]:
        chosen = winner(z, f"k{k}_pr", "exact_pr")
        regret = float(z.loc[best, "exact_pr"] - z.loc[chosen, "exact_pr"])
        selections.append(
            dict(
                file=file,
                k=k,
                exact_winner=best,
                sampled_winner=chosen,
                regret=regret,
                changed=bool(regret > 1e-10),
                n=int(z.n.iloc[0]),
                positives=int(z.positives.iloc[0]),
            )
        )
        for a, b in itertools.combinations(z.index, 2):
            d = float(z.loc[a, "exact_pr"] - z.loc[b, "exact_pr"])
            s = float(z.loc[a, f"k{k}_pr"] - z.loc[b, f"k{k}_pr"])
            pairs.append(
                dict(
                    file=file,
                    k=k,
                    a=a,
                    b=b,
                    exact_margin=d,
                    sampled_margin=s,
                    reversed=bool(d * s < 0 and abs(d) > 1e-10 and abs(s) > 1e-10),
                )
            )
s = pd.DataFrame(selections)
p = pd.DataFrame(pairs)
summary["complete_series"] = int(complete.file.nunique())
summary["selection"] = {}
if len(s):
    for k, z in s.groupby("k"):
        summary["selection"][int(k)] = dict(
            changed=int(z.changed.sum()),
            max_regret=float(z.regret.max()),
            mean_regret_all=float(z.regret.mean()),
            regret_above_01=int((z.regret > 0.01).sum()),
            pair_reversals=int(p.loc[p.k == k, "reversed"].sum()),
            pair_count=int((p.k == k).sum()),
        )
    s.to_csv(outputs / "selection.csv", index=False)
    p.to_csv(outputs / "pairwise.csv", index=False)
good.to_csv(outputs / "cohort_completed.csv", index=False)

good["family"] = good.file.str.split("_").str[1]
good["ae"] = abs(good.exact_pr - good.k250_pr)
good.groupby("family").agg(
    n=("file", "nunique"),
    outputs=("model", "size"),
    mean_absolute_error=("ae", "mean"),
    max_absolute_error=("ae", "max"),
).to_csv(outputs / "error_by_family.csv")
if len(s):
    sf = s[s.k == 250].copy()
    sf["family"] = sf.file.str.split("_").str[1]
    sf.groupby("family").agg(
        n=("file", "size"), changed=("changed", "sum"), max_regret=("regret", "max")
    ).to_csv(outputs / "selection_by_family.csv")
(outputs / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
