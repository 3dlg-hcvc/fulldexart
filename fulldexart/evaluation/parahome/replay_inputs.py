"""The simulation input of one ParaHome clip and one prediction (an .npz read by simulation/replay.py).

Object: the part's joint in the world (the fitted axis and pivot placed by the clip's fixed base), the base pose, the part's pose at
the clip's first frame, the ground-truth joint values relative to it, the joint range, the recording's closed limit, and the
signed-distance grids of the digital twins (part 2 mm, base 3 mm). Hands: both hands are always simulated (choosing them from the
recording would tell a method which hands the person used): rig geometry, per-frame targets, pressing gates, the flexion axes of
the finger joints, and the method's own finger forces and wrist wrench when it gives them.
"""
import json
import os

import numpy as np

from ..metrics import sdf
from ..simulation import hands, pressing, scoring
from . import articulation, config, dataset, predictions


def grid(cache, obj, part, voxel):
    """the baked grid of a digital-twin part (baked on first use)."""
    out = sdf.grid_path(cache, f"{obj}_{part}", voxel)
    if not os.path.exists(out):
        v, f = dataset.load_obj(dataset.mesh_path(obj, part))
        sdf.bake(v, f, voxel, out)
    return out


def build(clip, pred, cache):
    """the replay input (dict of arrays) of clip record `clip` and prediction `pred` (predictions.load)."""
    s = config.settings()
    sim, vox = s["simulation"], s["kinematic"]["grid_voxel_m"]
    seq, part = clip["seq"], clip["part"]
    obj, pname = part.rsplit("_", 1)
    frames = np.arange(clip["frames"][0], clip["frames"][1] + 1)
    prm, _ = dataset.smplx_fit(seq)
    m = predictions.body_motion(pred)
    own = predictions.own_timing(pred)
    mano = predictions.has_mano_hands(pred)
    n = len(m["transl"])
    if n != len(frames) and not own:
        raise ValueError(f"{clip['id']}: {n} frames for a {len(frames)}-frame clip")
    q_gt = dataset.part_track(seq, part, frames)
    T0 = np.asarray(clip["base"]["T"])
    jf = articulation.fit_joint(seq, part)
    ot = dataset.object_poses(seq)
    rel0 = np.linalg.inv(np.asarray(ot[int(frames[0])][f"{obj}_base"])) @ np.asarray(ot[int(frames[0])][part])
    pp = s["parts"][part]
    meta = dict(clip=clip["id"], seq=seq, part=part, kind=jf["kind"], fps=sim["fps"], frames=[int(frames[0]), int(frames[-1])],
                own_timing=own, range=pp["joint_range"], q0=float(q_gt[0]), closed_limit=articulation.closed_limit(seq, part, pp["sign"]))
    out = dict(meta=json.dumps(meta), base_sdf=grid(cache, obj, "base", vox["base"]), part_sdf=grid(cache, obj, pname, vox["part"]),
               axis=T0[:3, :3] @ jf["axis"], pivot=T0[:3, :3] @ jf["pivot"] + T0[:3, 3], q_rel=(q_gt - q_gt[0]) * jf["scale"],
               base_T=T0, part_T0=T0 @ rel0, sides=np.array(["L", "R"]))
    part_state = np.asarray(pred["part_state"], float) if own else None
    if own:
        out["part_state"] = part_state
    # the evaluated hand surface and the part on its trajectory (the given one, or the method's own)
    vertex_ids = hands.mano_vertex_ids(config.location("mano_smplx_vertex_ids"))
    smplx_file = config.smplx_file(prm["gender"])
    betas = np.asarray(prm["beta"])
    if not mano:
        V, offsets = hands.smplx_surface(smplx_file, betas, m)
    P = pressing.part_poses(out["axis"], out["pivot"], out["part_T0"], part_state if own else out["q_rel"], jf["kind"] == "revolute")
    part_grid = sdf.Grid(out["part_sdf"])
    fallback = scoring.moving_frames(part_state) if own else np.ones(n, bool)
    axes = config.data_file(s["parahome"]["finger_flexion_axes"])
    ps = sim["pressing"]
    for side, name in predictions.SIDE.items():
        if mano:
            k = lambda x: pred[f"mano_{name}_{x}"]          # noqa: E731
            geo, q = hands.mano_hand_rig(config.mano_file(side), k("global_orient"), k("hand_pose"), k("transl"), side)
            surf, off = hands.mano_surface(config.mano_file(side), k("global_orient"), k("hand_pose"), k("transl"), side,
                                           bool(pred.get("mano_pose_correctives", False)))
            use_corr = bool(pred.get("mano_pose_correctives", False))
        else:
            geo, q = hands.smplx_hand_rig(smplx_file, config.mano_file(side), vertex_ids, betas, m, side)
            ids = np.asarray(vertex_ids[hands.SIDES[side]["mano"]], int)
            surf, off, use_corr = V[:, ids], offsets[:, ids], True
        gate, geo["hand_vertices"] = pressing.pressing_and_skin(part_grid, P, surf, off, geo, use_corr, fallback, ps["distance_m"], ps["ramp_frames"])
        out.update({f"hand_{side}_{key}": v for key, v in geo.items()})
        out[f"hand_{side}_targets"] = q
        out[f"pressing_gate_{side}"] = gate
        out[f"flexion_axes_{side}"] = np.asarray(axes[name], float)
        for key in (f"finger_force_{name}", f"wrist_force_{name}", f"wrist_torque_{name}"):
            if key in pred:
                out[key.replace(f"_{name}", f"_{side}")] = np.asarray(pred[key], float).astype(np.float32)
    return out


def write(clip, pred, cache, path):
    arrays = build(clip, pred, cache)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path
