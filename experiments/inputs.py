"""Locations, pins, and integrity checks for the two benchmark inputs."""

import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from vendor import checked_source

ROOT = Path(__file__).resolve().parents[1]
CACHED = ROOT / "cached"
RESULTS = ROOT / "results"
DATA = Path(os.environ.get("VUS_DATA", ROOT / "data")).expanduser().resolve()
SCORES = Path(os.environ.get("VUS_SCORES", ROOT / "scores")).expanduser().resolve()
ARCHIVES = json.loads((ROOT / "input-archives.json").read_text())
TSB = (
    Path(
        os.environ.get(
            "TSBAD_SOURCE",
            ROOT / "vendor" / ("TSB-AD-" + ARCHIVES["tsbad_source"]["commit"]),
        )
    )
    .expanduser()
    .resolve()
)
NAB = Path(os.environ.get("NAB_ARCHIVE", DATA / "NAB.zip")).expanduser().resolve()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source():
    metric = TSB / "TSB_AD/evaluation/basic_metrics.py"
    if metric.read_bytes() != checked_source("tsbad_basic_metrics.py").read_bytes():
        raise ValueError("TSB-AD evaluator differs from the pinned source")
    if str(TSB) not in sys.path:
        sys.path.insert(0, str(TSB))


def input_hashes():
    expected = {}
    with (CACHED / "cohort_completed.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            name, digest = row["file"], row["data_sha256"]
            if expected.setdefault(name, digest) != digest:
                raise ValueError(f"Conflicting input hashes for {name}")
    if len(expected) != 350:
        raise ValueError("Expected 350 benchmark files")
    return expected


def verify_inputs():
    verify_source()
    for name, digest in input_hashes().items():
        if sha256(DATA / "TSB-AD-U" / name) != digest:
            raise ValueError(f"Benchmark input differs from the original: {name}")


def fetch_archive(key):
    spec = ARCHIVES[key]
    path = ROOT / ".downloads" / (key + ".zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(
            spec["url"], headers={"User-Agent": "exact-vus-reproduction"}
        )
        partial = path.with_suffix(".part")
        with (
            urllib.request.urlopen(request, timeout=120) as src,
            partial.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        partial.replace(path)
    if "sha256" in spec and sha256(path) != spec["sha256"]:
        raise ValueError(f"{key} archive differs from the frozen snapshot: {path}")
    return path


def extract(key, destination):
    with zipfile.ZipFile(fetch_archive(key)) as archive:
        if (
            key == "tsbad_source"
            and archive.comment.decode() != ARCHIVES[key]["commit"]
        ):
            raise ValueError("TSB-AD archive has an unexpected source revision")
        for member in archive.namelist():
            if (
                not (destination / member)
                .resolve()
                .is_relative_to(destination.resolve())
            ):
                raise ValueError("Unexpected path in the benchmark archive")
        archive.extractall(destination)


def download(nab=False):
    """Use existing local inputs when available. Never overwrite a supplied archive."""
    if nab:
        if not NAB.exists():
            NAB.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fetch_archive("nab"), NAB)
        if sha256(NAB) != ARCHIVES["nab"]["sha256"]:
            raise ValueError("NAB archive differs from the recorded snapshot")
        print("Verified the frozen NAB archive.")
        return

    if not TSB.exists():
        if "TSBAD_SOURCE" in os.environ:
            raise FileNotFoundError(TSB)
        extract("tsbad_source", ROOT / "vendor")
    if not (DATA / "TSB-AD-U").exists():
        extract("tsbad_data", DATA)
    verify_inputs()
    print("Verified 350 data files and the pinned TSB-AD evaluator.")
