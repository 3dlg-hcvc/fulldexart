"""Train one level of a plan hierarchy of the motion prior.

    python scripts/train_plan_model.py --level plan_coarse --out OUT [--data DIR] [--decoder FILE] [--device cuda:0]

Levels (configs/training/plan_model.yaml): plan_coarse and plan_fine form the plan hierarchy, body_coarse and body_fine
the body hierarchy. Training draws the prescribed quantities of each window from the decoder's task prior, so the
decoder is trained first (default: the released <weights>/motion_prior/decoder.pt). Reads the behaviour-split motion
arrays (default <prior_training_data>/motion_behaviour). Writes OUT/<level>.pt and the hierarchy file OUT/<plan|body>.json
naming its two levels, as the pipeline reads them from <weights>/motion_prior/plan/.
"""
import argparse
import json
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fulldexart import config, paths  # noqa: E402
from fulldexart.priors.training import plan_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--level", required=True, choices=["plan_coarse", "plan_fine", "body_coarse", "body_fine"],
                    help="level to train")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--data", default=None, help="motion arrays (default: <prior_training_data>/motion_behaviour)")
    ap.add_argument("--decoder", default=None, help="decoder weights (default: the released decoder)")
    ap.add_argument("--steps", type=int, default=None, help="optimiser steps (default: the level's)")
    ap.add_argument("--device", default=None, help="torch device (default: runtime.device of configs/pipeline)")
    a = ap.parse_args()
    runtime = config.load().runtime
    with open(os.path.join(REPO, "configs", "training", "plan_model.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = {**{k: v for k, v in cfg.items() if k != "levels"}, **cfg["levels"][a.level]}
    if a.steps:
        cfg["steps"] = a.steps
    data = a.data or os.path.join(paths.get("prior_training_data"), "motion_behaviour")
    os.makedirs(a.out, exist_ok=True)
    out = plan_model.train(data, a.decoder, os.path.join(a.out, f"{a.level}.pt"), cfg, a.device or runtime.device,
                           seed=runtime.seed)
    hier = a.level.split("_")[0]
    with open(os.path.join(a.out, f"{hier}.json"), "w", encoding="utf-8") as fh:
        json.dump({"levels": [f"{hier}_coarse.pt", f"{hier}_fine.pt"]}, fh)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
