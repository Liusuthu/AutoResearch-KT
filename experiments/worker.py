"""Isolated five-fold evaluation for modules extending features, models or diagnostics."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np

from prepare import DATA
from research import read
from .evaluation import evaluate
from .pipeline import Pipeline, json_safe


def _evaluate_run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--test-predictions", type=Path)
    args = parser.parse_args()
    manifest = read(args.run / "manifest.json")
    expected = manifest["engine"]
    pipeline = Pipeline.from_manifest(manifest)
    if pipeline.manifest() != expected:
        raise ValueError("The experiment modules have changed")
    scores, probabilities = evaluate(args.source, pipeline.plugins, final=bool(args.test_predictions))
    if args.test_predictions:
        with np.load(DATA / "test.npz") as ds:
            mask = ds["y"][:, 1:] >= 0
        dense = np.full((5, *mask.shape), np.nan)
        dense[:, mask] = np.stack(probabilities)
        np.savez_compressed(args.test_predictions, p=dense)
    return json_safe(scores)


def main():
    # Reserve stdout for the single result consumed by runner.assess.
    # A plugin may print during import, training or diagnostics.
    with redirect_stdout(sys.stderr):
        scores = _evaluate_run()
    print(json.dumps(scores, allow_nan=False))


if __name__ == "__main__":
    main()
