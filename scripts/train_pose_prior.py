"""Train the pose prior and write its release file.

    python scripts/train_pose_prior.py --out OUT [--data DIR] [--device cuda:0]

Reads the pose arrays of the priors' training data (scripts/build_prior_training_data.py; default
<prior_training_data>/pose) and the settings of configs/training/pose_prior.yaml. Writes the best training checkpoint
OUT/best.pt and, calibrated on held-out validation poses, OUT/pose_prior.pt, the file the pipeline reads from
<weights>/pose_prior/.
"""
import argparse
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fulldexart import config, paths  # noqa: E402
from fulldexart.priors.training import pose_prior, pose_prior_export  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--data", default=None, help="pose arrays (default: <prior_training_data>/pose)")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps (default: the configuration's)")
    ap.add_argument("--device", default=None, help="torch device (default: runtime.device of configs/pipeline)")
    a = ap.parse_args()
    runtime = config.load().runtime
    with open(os.path.join(REPO, "configs", "training", "pose_prior.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    calibration_poses = cfg.pop("calibration_poses")
    if a.steps:
        cfg["steps"] = a.steps
    data = a.data or os.path.join(paths.get("prior_training_data"), "pose")
    device = a.device or runtime.device
    ckpt = pose_prior.train(data, os.path.join(a.out, "best.pt"), cfg, device, seed=runtime.seed)
    out = pose_prior_export.export(ckpt, data, os.path.join(a.out, "pose_prior.pt"), calibration_poses, device)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
