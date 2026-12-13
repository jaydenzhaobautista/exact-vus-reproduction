"""Keep frozen inputs, replay products and resumable inference separate."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def analysis_paths():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Read frozen tables instead of inference outputs",
    )
    if parser.parse_args().cached:
        inputs = ROOT / "cached"
        outputs = ROOT / "output" / "replay"
    else:
        inputs = outputs = ROOT / "results"
    outputs.mkdir(parents=True, exist_ok=True)
    return inputs, outputs
