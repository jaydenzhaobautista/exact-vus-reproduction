"""Pinned third-party evaluators for the replication scripts only."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checked_source(filename):
    """Verify the original bytes before loading a benchmark implementation."""
    path = HERE / filename
    metadata = json.loads((HERE / "provenance.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[filename]["sha256"]:
        raise ValueError(f"Source checksum mismatch for {filename}")
    return path


def reference_metric():
    """Create the unchanged TSB-AD evaluator for numerical comparisons."""
    checked_source("tsbad_basic_metrics.py")
    from .tsbad_basic_metrics import basic_metricor

    return basic_metricor()
