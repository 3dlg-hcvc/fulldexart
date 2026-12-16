"""Build the training data of the learned priors from the motion corpus (scripts/build_motion_corpus.py).

    python scripts/build_prior_training_data.py [--steps pose,motion,text,embed,resplit] [--workers 16]

Steps, run in this order:
  pose     pose-prior frames                                 -> <prior_training_data>/pose/
  motion   motion-prior runs                                 -> motion/
  text     text descriptions aligned with the runs           -> text/
  embed    their sentence embeddings (one GPU, Kimodo)       -> text/emb_llm2vec.npy
  resplit  the behaviour split of the motion data            -> motion_behaviour/, text_behaviour/
Locations: configs/paths.yaml entries motion_corpus, prior_training_data, parahome (its text annotations) and, with
--redraw-behaviour-splits, kimodo_splits.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart import paths  # noqa: E402

STEPS = ("pose", "motion", "text", "embed", "resplit")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", default=",".join(STEPS), help="comma-separated steps to run")
    ap.add_argument("--workers", type=int, default=16, help="worker processes")
    ap.add_argument("--splits", default=None, help="split table of the corpus clips (default: the corpus's manifest/splits.parquet)")
    ap.add_argument("--behaviour-splits", default=None,
                    help="behaviour split table of the resplit step (default: data/motion_corpus/behaviour_splits.parquet)")
    ap.add_argument("--redraw-behaviour-splits", action="store_true",
                    help="draw the behaviour split from the corpus and Kimodo's split lists (seed 0)")
    a = ap.parse_args()
    steps = [s for s in a.steps.split(",") if s]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        ap.error(f"unknown steps {unknown}; choose from {list(STEPS)}")
    root = paths.get("motion_corpus")
    out = paths.get("prior_training_data")
    d = {k: os.path.join(out, k) for k in ("pose", "motion", "text", "motion_behaviour", "text_behaviour")}
    for step in STEPS:
        if step not in steps:
            continue
        print(f"== {step}", flush=True)
        if step == "pose":
            from fulldexart.priors.training_data import pose
            pose.build(d["pose"], root, a.splits, a.workers)
        elif step == "motion":
            from fulldexart.priors.training_data import motion
            motion.build(d["motion"], d["pose"], root, a.workers)
        elif step == "text":
            from fulldexart.priors.training_data import text
            text.build(d["text"], d["motion"], root, paths.get("parahome"))
        elif step == "embed":
            from fulldexart.priors.training_data import embed
            embed.embed(d["text"])
        else:
            from fulldexart.priors.training_data import resplit
            resplit.build(d["motion_behaviour"], d["text_behaviour"], d["motion"], d["text"], d["pose"], root,
                          a.behaviour_splits, a.redraw_behaviour_splits, a.workers)


if __name__ == "__main__":
    main()
