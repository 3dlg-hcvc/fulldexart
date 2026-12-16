"""The replay of one pipeline run and the replayability of a set of runs."""
import json
import shutil
from pathlib import Path

import numpy as np

from ..parahome import config
from ..parahome.evaluate import run_replay
from ..parahome.predictions import SIDE
from ..simulation import scoring
from . import replay_inputs

CASE = "own_forces"                 # the finger-force case: the digit forces and wrist force feed-forward of the simulated hand


def replay(run_dir, fresh=False):
    """The replay of a pipeline run (its folder with the generated motion and hand_sim/) -> record:
      excluded            why the run has no replay (then success is False and nothing else is given), else None
      success             the part ends within 10 % of the motion range from where the generated motion ends
      end_err_frac        its end error as a fraction of that range; trajectory_error: TE, the error's mean over the frames
      q_sim, q_gt         simulated and generated part states relative to the clip's first frame (rad / m)
      clip                frames [first, last] of the run and the part's moving pieces
      input               the replay input (dict of arrays, meta as JSON)
      digit_load_peak_n   the simulated hand's largest force per digit over the clip (thumb, index, middle, ring, little)
      error               why the simulation diverged, else None: the replay fails, and q_sim holds the part at its start
    The input, its grids and the result are kept in <run_dir>/replay and reused. fresh=True prepares and replays the run again in
    <run_dir>/replay_fresh."""
    work = Path(run_dir) / ("replay_fresh" if fresh else "replay")
    if fresh:
        shutil.rmtree(work, ignore_errors=True)
    if not (work / "input.npz").exists():
        why = replay_inputs.write(run_dir, work)
        if why is not None:
            return dict(excluded=why, success=False)
    with np.load(work / "input.npz") as z:
        inp = dict(z)
    meta = json.loads(str(inp["meta"]))
    result = work / "replay.json"
    if not result.exists():
        settings = work / "settings.json"
        settings.write_text(json.dumps(dict(config.settings()["simulation"], case=CASE, mass_kg=meta["mass_kg"])), encoding="utf-8")
        run_replay(str(work / "input.npz"), str(settings), str(result))
    res = json.loads(result.read_text(encoding="utf-8"))
    q_gt = inp["q_rel"].tolist()
    q_sim = [0.0] * len(q_gt) if "error" in res else res["q_sim"]
    side = next(s for s, name in SIDE.items() if name == meta["active_side"])
    return dict(excluded=None, success=bool(res.get("success")), end_err_frac=res.get("end_err_frac"), error=res.get("error"),
                trajectory_error=None if "error" in res else scoring.trajectory_error(q_sim, q_gt), q_sim=q_sim, q_gt=q_gt,
                clip=dict(frames=meta["frames"], pieces=meta["pieces"]), input=inp,
                digit_load_peak_n=inp[f"finger_force_{side}"].max(0).astype(float).tolist())


def replayability(records):
    """The replayability of a set of runs from their records: the share of replayed runs whose replay succeeds (a diverged replay
    fails; a run without a replay is left out) and their mean trajectory error."""
    used = [r for r in records if not r.get("excluded")]
    errors = [r["trajectory_error"] for r in used if r.get("trajectory_error") is not None]
    return dict(runs=len(used), excluded=len(records) - len(used), success=float(np.mean([bool(r["success"]) for r in used])) if used else None,
                trajectory_error=float(np.mean(errors)) if errors else None)
