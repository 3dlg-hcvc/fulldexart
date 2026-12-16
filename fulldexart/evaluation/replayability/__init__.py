"""Simulation replayability of the generated trajectories (supplement, "Dataset construction details"): the hands of a pipeline run
are replayed against its part in the simulation-based evaluation, with the digit forces and the wrist force feed-forward of its
deformable hand simulation (the own-forces case). The replay succeeds when the part ends within 10 % of the motion range from where
the generated motion ends.

  clips.py          the evaluated clip of a run, cut by the clip rules of the ParaHome evaluation
  colliders.py      signed-distance grids of the part and of the rest of the object
  replay_inputs.py  the simulation input of a run
  evaluate.py       replay(run_dir), the record of one run's replay, and replayability(records), the share that succeeds
"""
from .evaluate import replay, replayability

__all__ = ["replay", "replayability"]
