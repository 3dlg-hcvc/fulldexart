"""Prepare the ParaHome evaluation: the clip records (rebuilt from ParaHome by the clip rules, with the fixed base), the pipeline
input of each clip (start and end states of the part, interaction schema) and the ground truth in the prediction format.

    python scripts/prepare_parahome.py [--out DIR] [--clips ID,...]

Writes DIR/clips/<clip>.json, DIR/pipeline_inputs/<clip>.json, DIR/ground_truth/<clip>.npz (DIR: <outputs>/parahome).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart.evaluation.parahome import clips, evaluate, pipeline_input, predictions  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="output folder (default: <outputs>/parahome of configs/paths.yaml)")
    ap.add_argument("--clips", default=None, help="comma-separated clip ids (default: the 72 evaluation clips)")
    a = ap.parse_args()
    work = a.out or evaluate.default_work()
    ids = a.clips.split(",") if a.clips else sorted(i for v in clips.evaluation_clip_ids().values() for i in v)
    recs = evaluate.load_clips(work, ids)
    for d in ("pipeline_inputs", "ground_truth"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    for i in ids:
        with open(os.path.join(work, "pipeline_inputs", f"{i}.json"), "w", encoding="utf-8") as f:
            json.dump(pipeline_input.build(recs[i]), f, indent=1)
        np.savez(os.path.join(work, "ground_truth", f"{i}.npz"), **predictions.ground_truth(recs[i]))
        print(i, clips.interaction(recs[i]), recs[i]["frames"], flush=True)


if __name__ == "__main__":
    main()
