#!/usr/bin/env python3
"""Build the posture data of the key-pose selection (configs/paths.yaml `posture_data`) from the motion corpus and the
ParaHome recordings.

  openings  the ParaHome part openings: opening_poses.npz and the posture model E_data, opening_posture_model.json
  census    the low reaches of ParaHome, CIRCLE, OMOMO and AMASS: low_reach_census.npz and free_arm_census.npz
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from fulldexart import paths  # noqa: E402
from fulldexart.body_motion import posture_data as PD  # noqa: E402

STEPS = ("openings", "census")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="*", default=STEPS, metavar="{openings,census}", help="steps to run (default: all)")
    p.add_argument("--exclude-evaluation-performers", action=argparse.BooleanOptionalAction, default=True,
                   help="leave out the ParaHome performers of the evaluation clips")
    p.add_argument("--workers", type=int, default=2, help="processes that scan the corpus for low reaches")
    a = p.parse_args(argv)
    if set(a.steps) - set(STEPS):
        p.error(f"steps: {' and '.join(STEPS)}")
    corpus = paths.get("motion_corpus")
    out = paths.get("posture_data")
    os.makedirs(out, exist_ok=True)
    exclude = PD.excluded_sequences() if a.exclude_evaluation_performers else frozenset()
    for step in a.steps:
        if step == "openings":
            rows = PD.openings(corpus, exclude)
            np.savez_compressed(os.path.join(out, PD.OPENING_POSES), **PD.opening_poses(corpus, rows))
            model = PD.fit_opening_posture(rows)
            with open(os.path.join(out, PD.OPENING_POSTURE_MODEL), "w", encoding="utf-8") as f:
                json.dump(model, f, indent=1)
            print(f"openings: {len(rows)} from {len({r['seq'] for r in rows})} sequences; "
                  f"P(lean | h) = sigmoid((h - {model['h50']}) / {model['s']})", flush=True)
        else:
            events = []
            for source in PD.CENSUS_SOURCES:
                found = PD.low_reach_events(corpus, source, exclude, a.workers)
                print(f"census: {source} {len(found)} low reaches", flush=True)
                events += found
            census = PD.low_reach_census(corpus, events)
            np.savez_compressed(os.path.join(out, PD.LOW_REACH_CENSUS), **census)
            arm = PD.free_arm_census(census)
            np.savez_compressed(os.path.join(out, PD.FREE_ARM_CENSUS), **arm)
            print(f"census: {len(events)} low reaches; free arm table {len(arm['q'])} events", flush=True)


if __name__ == "__main__":
    main()
