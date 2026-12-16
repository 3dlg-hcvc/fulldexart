"""The pipeline's input for a ParaHome clip: the part's start and end states and the interaction schema (no dense trajectory).

The object is placed at the clip's fixed base pose with its moving part on the joint fitted to the recording; part states are
opening amounts (sign x (q - closed), x the joint scale for drawers): 0 = closed, rad for revolute joints, m for prismatic ones.
The start state is the part's state at the clip's first frame and the end state at its last frame (the state the simulation
compares with). The schema is the object category's schema for opening or closing the part (data/parahome/interactions.json);
its action is bound to the two states. The other parts of the object and every still scene object are given at their
first-frame poses (the object's parts relative to the fixed base as tracked, as the simulation starts them), and the
subject's SMPL-X shape for the output body.
"""
import numpy as np

from . import articulation, clips, config, dataset
from .kinematic import scene


def build(clip):
    s = config.settings()
    seq, part = clip["seq"], clip["part"]
    obj, pname = part.rsplit("_", 1)
    frames = np.arange(clip["frames"][0], clip["frames"][1] + 1)
    q = dataset.part_track(seq, part, frames)
    pp = s["parts"][part]
    jf = articulation.fit_joint(seq, part)
    T0 = np.asarray(clip["base"]["T"], float)
    opening = pp["sign"] * (q - pp["closed"]) * jf["scale"]
    direction = clips.interaction(clip)
    inter = config.data_file(s["parahome"]["interactions"])["parts"][part]
    ot = dataset.object_poses(seq)
    first = int(frames[0])
    base_inv = np.linalg.inv(np.asarray(ot[first][f"{obj}_base"], float))
    others = {}                                       # the object's other parts, posed on the fixed base as tracked
    for name in sorted(ot[first]):
        o, p = name.rsplit("_", 1)
        if o == obj and p not in ("base", pname):
            others[p] = {"pose": (T0 @ base_inv @ np.asarray(ot[first][name], float)).tolist()}
    prm, _ = dataset.smplx_fit(seq)
    return {
        "clip": clip["id"],
        "fps": s["parahome"]["fps"],
        "object": {"name": obj, "category": inter["category"], "base_pose": T0.tolist(),
                   "meshes": {p: dataset.mesh_path(obj, p) for p in ["base", pname] + sorted(others)}},
        "part": {"name": pname, "label": inter["label"],
                 "joint": {"type": jf["kind"], "axis": (T0[:3, :3] @ jf["axis"]).tolist(), "pivot": (T0[:3, :3] @ jf["pivot"] + T0[:3, 3]).tolist(),
                           "unit": "rad" if jf["kind"] == "revolute" else "m"},
                 "pose_at_start": (T0 @ base_inv @ np.asarray(ot[first][part], float)).tolist()},
        "interaction_schema": inter[direction],
        "action": "open" if direction == "opening" else "close",
        "start_state": float(opening[0]),
        "end_state": float(opening[-1]),
        "other_parts": others,
        "scene": [{"name": f"{o}_{p}", "mesh": dataset.mesh_path(o, p), "pose": np.asarray(Ts[0]).tolist()}
                  for o, p, Ts in scene(clip, frames, ot) if o != obj],
        "subject": {"gender": str(prm["gender"]), "betas": np.asarray(prm["beta"], float).reshape(-1).tolist()},
    }
