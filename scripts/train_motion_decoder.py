"""Train the motion prior decoder.

    python scripts/train_motion_decoder.py --out OUT [--data DIR] [--text DIR] [--gpus 4]

Reads the behaviour-split motion arrays and their text data (scripts/build_prior_training_data.py; default
<prior_training_data>/motion_behaviour and text_behaviour) and the settings of configs/training/motion_decoder.yaml.
Writes OUT/decoder.pt, the file the pipeline reads from <weights>/motion_prior/. With more than one GPU, one process per
GPU trains on its own batches (data parallel); the batch size is per GPU.
"""
import argparse
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fulldexart import config, paths  # noqa: E402
from fulldexart.priors.training import motion_decoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--data", default=None, help="motion arrays (default: <prior_training_data>/motion_behaviour)")
    ap.add_argument("--text", default=None, help="their text data (default: <prior_training_data>/text_behaviour)")
    ap.add_argument("--gpus", type=int, default=None, help="data-parallel GPUs (default: the configuration's)")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps (default: the configuration's)")
    ap.add_argument("--device", default=None, help="torch device with one GPU (default: runtime.device of configs/pipeline)")
    a = ap.parse_args()
    runtime = config.load().runtime
    with open(os.path.join(REPO, "configs", "training", "motion_decoder.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for k in ("gpus", "steps"):
        if getattr(a, k):
            cfg[k] = getattr(a, k)
    data = a.data or os.path.join(paths.get("prior_training_data"), "motion_behaviour")
    text = a.text or os.path.join(paths.get("prior_training_data"), "text_behaviour")
    out = motion_decoder.train(data, text, os.path.join(a.out, "decoder.pt"), cfg, a.device or runtime.device, seed=runtime.seed)
    if out:
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
