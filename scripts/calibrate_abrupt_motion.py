"""Calibrate the abrupt-motion thresholds on real motion.

    python scripts/calibrate_abrupt_motion.py --out OUT [--data FILE]

Draws 4000 random 61-frame windows of the training split of the behaviour-split motion arrays (default
<prior_training_data>/motion_behaviour/train.npz) and writes OUT/abrupt_thresholds.npz, the file the pipeline reads from
<weights>/motion_prior/ (fulldexart.priors.abrupt_motion).
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fulldexart import paths  # noqa: E402
from fulldexart.priors import abrupt_motion  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--data", default=None, help="motion arrays of the training split (default: "
                    "<prior_training_data>/motion_behaviour/train.npz)")
    a = ap.parse_args()
    data = a.data or os.path.join(paths.get("prior_training_data"), "motion_behaviour", "train.npz")
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "abrupt_thresholds.npz")
    abrupt_motion.calibrate(data, out)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
