import hashlib
import json
from pathlib import Path

from experiments.inputs import DATA, SCORES

ROOT = Path(__file__).resolve().parent
rows = []
data = {}
for p in sorted((ROOT / "results/cohort").glob("*/*.json")):
    a = json.loads(p.read_text())
    assert a["status"] == "ok"
    if a["file"] not in data:
        data[a["file"]] = hashlib.sha256(
            (DATA / "TSB-AD-U" / a["file"]).read_bytes()
        ).hexdigest()
    assert data[a["file"]] == a["data_sha256"]
    score = SCORES / a["model"] / (Path(a["file"]).stem + ".npy")
    assert hashlib.sha256(score.read_bytes()).hexdigest() == a["score_sha256"]
    rows.append((a["file"], a["model"]))
assert len(set(rows)) == 1400 and len(data) == 350
(ROOT / "results/cache_manifest_verification.json").write_text(
    json.dumps(
        dict(
            outputs=len(rows),
            series=len(data),
            all_data_hashes_match=True,
            all_score_hashes_match=True,
        ),
        indent=2,
    )
)
print("All 1400 score hashes and 350 data hashes match")
