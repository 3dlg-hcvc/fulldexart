"""Evaluate a set of predictions on the ParaHome clips (paper Sec. 5.1): penetration, floor penetration and hand on part of the
kinematic motion, and the success, hand on part and trajectory error of its replay in simulation, in one finger-force case.

    python scripts/evaluate_parahome.py --predictions DIR --method-name NAME [--case pressing] [--workers N]

DIR holds <clip id>.npz in the format of fulldexart/evaluation/parahome/predictions.py (scripts/prepare_parahome.py writes the
ground truth in it). Cases: no_pressing, pressing (kinematic hands press near the part), own_forces (the method's finger forces and
wrist force feed-forward). Writes <out>/results/<NAME>/<case>/<clip>.json and summary.json, and prints the summary row.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart.evaluation.parahome import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", required=True, help="folder of <clip id>.npz")
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--case", default="pressing", choices=["no_pressing", "pressing", "own_forces"])
    ap.add_argument("--clips", default=None, help="comma-separated clip ids (default: the 72 evaluation clips)")
    ap.add_argument("--workers", type=int, default=None, help="simulations run in parallel (default: as many as the free memory and the CPU cores allow)")
    ap.add_argument("--out", default=None, help="working and results folder, the one prepare_parahome.py wrote (default: <outputs>/parahome of configs/paths.yaml)")
    ap.add_argument("--skip-kinematic", action="store_true", help="only the simulation-based metrics")
    a = ap.parse_args()
    s = evaluate.evaluate(a.predictions, a.method_name, a.case, a.out or evaluate.default_work(), a.clips.split(",") if a.clips else None,
                          a.workers, not a.skip_kinematic)
    print(json.dumps(s, indent=1))
    print(evaluate.table([s]))


if __name__ == "__main__":
    main()
