"""The pipeline run of one interaction episode.

Grasp selection chooses a grasp candidate; the plan runs the pipeline steps on it (stance planning, body motion generation, the
deformable hand simulation); the simulation validation scores the run; a candidate that fails is recorded, and grasp selection
chooses again without it.

  context.py       the episode context of a plan (ctx): ctx.step(name, **options) runs one pipeline step, the output layout
  steps.py         the pipeline steps: each calls one component's entry and returns its result
  default_plan.py  the default plan: approach the object, reach, grasp, manipulate the part, release
  episode.py       the episode loop: grasp selection, the plan, simulation validation, selection again
  stop.py          where the simulated part stops being manipulated; the motion then ends there
  arm_check.py     whether a body motion's manipulation makes the active arm implausible
"""
from .episode import run_episode

__all__ = ["run_episode"]
