"""Offline PatchTST reconstruction and Moirai block forecasts."""

import argparse
import csv
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .inputs import CACHED, DATA, RESULTS, TSB, sha256, verify_source
from .neural_replay import METRICS, MODELS, REPEAT_SEEDS, TOLERANCE, provenance, read_rows

PRIMARY_SEED = 2024
PATCH_WINDOW = 100
PATCH_STRIDE = 50
FORECAST_BLOCK = 64
FORECAST_CONTEXT = 128


def patch_starts(length):
    """Return stride-50 starts including a final right-aligned, unpadded window."""
    if length < PATCH_WINDOW:
        raise ValueError("PatchTST needs at least 100 points")
    last = length - PATCH_WINDOW
    starts = np.arange(0, last + 1, PATCH_STRIDE)
    return starts if starts[-1] == last else np.r_[starts, last]


def patch_scores(values, prefix, seed=PRIMARY_SEED):
    """Train TSB-AD's reconstruction network on the standardized prefix."""
    import torch
    from TSB_AD.models.PatchTST import PatchTST

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    detector = PatchTST(win_size=PATCH_WINDOW, use_cuda=False)
    network = detector.model
    train_values = values[:prefix]
    deviation = train_values.std()
    standardized = (values - train_values.mean()) / (deviation if deviation > 0 else 1.0)
    tensor = torch.tensor(standardized, dtype=torch.float32)
    windows = tensor.unfold(0, PATCH_WINDOW, 1).unsqueeze(-1)
    train = windows[patch_starts(prefix)]
    network.train()
    for _ in range(10):
        for indices in torch.randperm(len(train)).split(128):
            batch = train[indices]
            detector.model_optim.zero_grad()
            loss = detector.criterion(network(batch), batch)
            loss.backward()
            detector.model_optim.step()

    network.eval()
    total = np.zeros(len(values), dtype=float)
    coverage = np.zeros(len(values), dtype=int)
    with torch.inference_mode():
        starts = patch_starts(len(values))
        for offset in range(0, len(starts), 128):
            indices = starts[offset:offset + 128]
            batch = windows[indices]
            residuals = (network(batch) - batch).square().squeeze(-1).numpy()
            for start, residual in zip(indices, residuals):
                stop = start + PATCH_WINDOW
                total[start:stop] += residual
                coverage[start:stop] += 1
    if not coverage.all():
        raise ValueError("PatchTST windowing left uncovered observations")
    return total / coverage


def moirai_scores(values, predict):
    """Score aligned forecasts and backcast the first two blocks."""
    target = np.asarray(values, dtype=np.float32)
    if target.ndim != 1 or target.size < 2 * FORECAST_CONTEXT:
        raise ValueError("Moirai needs a vector with at least 256 observations")
    backcasts = np.stack([
        target[start:start + FORECAST_CONTEXT][::-1]
        for start in (FORECAST_BLOCK, 2 * FORECAST_BLOCK)
    ])
    past = np.lib.stride_tricks.sliding_window_view(target[:-1], FORECAST_CONTEXT)[::FORECAST_BLOCK]
    contexts = np.concatenate((backcasts, past))
    forecasts = np.concatenate([
        predict(contexts[start:start + 256]) for start in range(0, len(contexts), 256)
    ])
    if forecasts.shape != (len(contexts), FORECAST_BLOCK):
        raise ValueError("Moirai predictions must contain one median per target point")
    forecasts[:2] = forecasts[:2, ::-1]
    return np.abs(forecasts.ravel()[:target.size] - target)


def load_moirai(checkpoint):
    """Load the pinned local checkpoint and return a CPU median-forecast function."""
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    for name, expected in provenance()["sha256"]["moirai-2.0-R-small"].items():
        if sha256(checkpoint / name) != expected:
            raise ValueError(f"Unexpected Moirai checkpoint file: {name}")
    module = Moirai2Module.from_pretrained(str(checkpoint.resolve()), local_files_only=True).cpu().eval()
    model = Moirai2Forecast(
        prediction_length=FORECAST_BLOCK, context_length=FORECAST_CONTEXT, target_dim=1,
        feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0, module=module,
    ).cpu().eval()
    median = module.quantile_levels.index(0.5)

    def predict(contexts):
        batch = torch.as_tensor(contexts).unsqueeze(-1).contiguous()
        with torch.inference_mode():
            forecasts = model(
                past_target=batch,
                past_observed_target=torch.ones_like(batch, dtype=torch.bool),
                past_is_pad=torch.zeros(batch.shape[:2], dtype=torch.bool),
            )
        return forecasts[:, median].contiguous().numpy()

    return predict


def _read_series(data_root, row):
    import pandas as pd

    path = data_root / row["file"]
    if sha256(path) != row["data_sha256"]:
        raise ValueError(f"Input hash mismatch: {path.name}")
    frame = pd.read_csv(path).dropna()
    values = frame.iloc[:, 0].to_numpy(float)
    labels = frame["Label"].to_numpy(int)
    prefix = int(row["train_prefix"])
    if (
        len(values) != int(row["n"]) or not np.isfinite(values).all()
        or labels.sum() != int(row["positives"])
        or not 256 <= prefix <= len(values)
        or labels[:prefix].sum() != int(row["train_positives"])
    ):
        raise ValueError(f"Input alignment mismatch: {path.name}")
    return values, labels, prefix


def _measure(labels, scores, width):
    from exact_vus import rank_vus, sparse_vus

    args = (labels, scores, width)
    exact = sparse_vus(*args, sample_counts=(250, 1000))
    full = rank_vus(*args, sample_counts=(250, 1000))
    report = {}
    for key in METRICS:
        schedule, kind = key.split("_")
        first, second = exact, full
        if schedule != "exact":
            count = int(schedule[1:])
            first, second = exact["sampled"][count], full["sampled"][count]
        value = first[f"vus_{kind}"]
        discrepancy = abs(value - second[f"vus_{kind}"])
        if discrepancy >= TOLERANCE:
            raise ValueError(f"VUS evaluator discrepancy in {key}: {discrepancy}")
        report[key] = value
        report[key + "_check"] = discrepancy
    return report


def _atomic_write(path, write, mode):
    with NamedTemporaryFile(mode, dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def _write_rows(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def _run(args):
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[variable] = "1"
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2 if args.model == "PatchTST" else 3)
    torch.set_num_interop_threads(1)
    if args.model == "PatchTST":
        verify_source()
        path = TSB / "TSB_AD/models/PatchTST.py"
        if sha256(path) != provenance()["sha256"]["TSB-AD"]["PatchTST.py"]:
            raise ValueError("TSB-AD PatchTST source differs from the frozen revision")
        predict = None
    else:
        predict = load_moirai(args.checkpoint)

    output = args.output_dir / args.model / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    frozen = read_rows(CACHED / "modern" / f"{args.model}_manifest.csv")
    selected = set(args.series or [row["file"] for row in frozen])
    if not selected <= {row["file"] for row in frozen}:
        raise ValueError("Requested series is outside the frozen cohort")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for row in frozen:
            if row["file"] not in selected:
                continue
            values, labels, prefix = _read_series(args.data_root, row)
            path = output / Path(row["file"]).with_suffix(".npy")
            if path.exists():
                scores = np.load(path, allow_pickle=False)
            elif predict is None:
                scores = patch_scores(values, prefix, args.seed)
            else:
                scores = moirai_scores(values, predict)
            if scores.shape != labels.shape or not np.isfinite(scores).all() or (scores < 0).any():
                raise ValueError(f"Invalid score array for {row['file']}")
            if not path.exists():
                _atomic_write(path, lambda stream: np.save(stream, scores, allow_pickle=False), "wb")
            digest = sha256(path)
            results = _measure(labels, scores, int(row["buffer"]))
            rows.append(dict(row, seed=args.seed, score_sha256=digest, **results))
    # A single-case smoke run must never replace the manifest for a full run.
    name = "manifest.csv" if args.series is None else "selected.csv"
    _atomic_write(output / name, lambda stream: _write_rows(stream, rows), "w")
    print(f"{args.model} seed {args.seed}: verified {len(rows)} series in {output / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--data-root", type=Path, default=DATA / "TSB-AD-U")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "neural")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, choices=(PRIMARY_SEED, *REPEAT_SEEDS), default=PRIMARY_SEED)
    parser.add_argument("--series", nargs="+", metavar="FILE", help="Run only the named official series")
    args = parser.parse_args()
    if args.model == "Moirai2" and (args.checkpoint is None or args.seed != PRIMARY_SEED):
        parser.error("Moirai2 requires --checkpoint and has no additional training seeds")
    _run(args)


if __name__ == "__main__":
    main()
