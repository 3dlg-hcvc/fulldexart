"""Train the wrist comfort model.

    python scripts/train_wrist_comfort.py --out OUT [--data DIR] [--device cuda:0]

Reads the motion arrays of the priors' training data (scripts/build_prior_training_data.py; default
<prior_training_data>/motion) and the settings of configs/training/wrist_comfort.yaml. Writes OUT/wrist_comfort.pt, the
file the pipeline reads from <weights>/wrist_comfort/.
"""
import argparse
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fulldexart import config, paths  # noqa: E402
from fulldexart.priors.training import wrist_comfort  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--data", default=None, help="motion arrays (default: <prior_training_data>/motion)")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps (default: the configuration's)")
    ap.add_argument("--device", default=None, help="torch device (default: runtime.device of configs/pipeline)")
    a = ap.parse_args()
    runtime = config.load().runtime
    with open(os.path.join(REPO, "configs", "training", "wrist_comfort.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if a.steps:
        cfg["steps"] = a.steps
    data = a.data or os.path.join(paths.get("prior_training_data"), "motion")
    out = wrist_comfort.train(data, os.path.join(a.out, "wrist_comfort.pt"), cfg, a.device or runtime.device, seed=runtime.seed)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
