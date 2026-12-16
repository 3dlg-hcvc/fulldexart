"""Kinematic metrics of a prediction on a ParaHome clip (metrics.kinematic on ParaHome's scene).

The body is the prediction's SMPL-X body on the subject's shape; a method's own MANO hands replace the body's hand vertices. The
moving part follows the ground-truth joint values on the fitted joint of the clip's fixed base; for a method with its own timing it
follows the method's own part motion from the recorded start state. The scene is every tracked object part that stays still over
the clip (within kinematic.scene_still; held or carried objects are left out), including the object's base at its fixed pose;
the floor is ParaHome's z = 0 plane. Solids are signed-distance grids of the digital twins: the moving part and the other parts of
articulated objects 2 mm, their bases 3 mm, other objects 5 mm.
"""
import os

import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation

from ..metrics import kinematic, sdf
from ..simulation import hands, scoring
from . import articulation, config, dataset, predictions

FLOOR = 0.0
ARTICULATED = {"microwave", "refrigerator", "sink", "drawer", "gasstove", "washingmachine", "laptop", "trashbin"}
_grids = {}


def grid(cache, obj, part):
    vox = config.settings()["kinematic"]["grid_voxel_m"]
    voxel = (vox["part"] if part != "base" else vox["base"]) if obj in ARTICULATED else vox["other"]
    if (obj, part) not in _grids:
        out = sdf.grid_path(cache, f"{obj}_{part}", voxel)
        if not os.path.exists(out):
            v, f = dataset.load_obj(dataset.mesh_path(obj, part))
            sdf.bake(v, f, voxel, out)
        _grids[(obj, part)] = sdf.Grid(out)
    return _grids[(obj, part)]


def body_vertices(seq, pred, n):
    """(T, 10475, 3) vertices of the predicted body, with the method's own MANO hands in place of the body's hands."""
    prm, _ = dataset.smplx_fit(seq)
    m = predictions.body_motion(pred)
    bm = smplx.create(config.smplx_file(prm["gender"]), model_type="smplx", num_betas=20, use_pca=False, flat_hand_mean=True, batch_size=n)
    g = lambda k: torch.tensor(m[k], dtype=torch.float32)          # noqa: E731
    with torch.no_grad():
        o = bm(betas=torch.tensor(np.asarray(prm["beta"]), dtype=torch.float32).reshape(1, -1).expand(n, -1), global_orient=g("global_orient"),
               body_pose=g("body_pose"), left_hand_pose=g("hand_pose")[:, :45], right_hand_pose=g("hand_pose")[:, 45:], transl=g("transl"))
    V = o.vertices.numpy().astype(float)
    if predictions.has_mano_hands(pred):
        ids = hands.mano_vertex_ids(config.location("mano_smplx_vertex_ids"))
        for side, name in predictions.SIDE.items():
            k = lambda x: pred[f"mano_{name}_{x}"]                  # noqa: E731
            V[:, np.asarray(ids[hands.SIDES[side]["mano"]], int)] = hands.mano_surface(
                config.mano_file(side), k("global_orient"), k("hand_pose"), k("transl"), side, bool(pred.get("mano_pose_correctives", False)))[0]
    return V, np.asarray(bm.faces, np.int64)


def scene(clip, frames, ot):
    """(object, part, per-frame world poses) of every tracked part that stays still over the clip, but the moving part."""
    still_m, still_deg = config.settings()["kinematic"]["scene_still"]
    obj = clip["part"].rsplit("_", 1)[0]
    out = []
    for name in sorted(ot[int(frames[0])].keys()):
        if name == clip["part"]:
            continue
        o, p = name.rsplit("_", 1)
        if o == obj and p == "base":
            out.append((o, p, [np.asarray(clip["base"]["T"], float)] * len(frames)))     # the clip's fixed base
            continue
        Ts = [np.asarray(ot[int(f)][name], float) if int(f) in ot else None for f in frames]
        Ts = [T if T is not None else next(t for t in Ts if t is not None) for T in Ts]
        shift = max(np.linalg.norm(T[:3, 3] - Ts[0][:3, 3]) for T in Ts)
        rot = max(np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ Ts[0][:3, :3].T).as_rotvec())) for T in Ts)
        if shift < still_m and rot < still_deg:
            out.append((o, p, Ts))
    return out


def evaluate(clip, pred, cache):
    """the kinematic metrics of prediction `pred` (predictions.load) on clip record `clip`."""
    seq, part = clip["seq"], clip["part"]
    obj, pname = part.rsplit("_", 1)
    frames = np.arange(clip["frames"][0], clip["frames"][1] + 1)
    own = predictions.own_timing(pred)
    n = len(pred["transl"])
    if n != len(frames) and not own:
        raise ValueError(f"{clip['id']}: {n} frames for a {len(frames)}-frame clip")
    V, faces = body_vertices(seq, pred, n)
    ids = hands.mano_vertex_ids(config.location("mano_smplx_vertex_ids"))
    hand_ids = np.concatenate([np.asarray(ids["left_hand"], int), np.asarray(ids["right_hand"], int)])
    ot = dataset.object_poses(seq)
    q = dataset.part_track(seq, part, frames)
    jf = articulation.fit_joint(seq, part)
    moving = np.zeros(n, bool)
    if not own:
        for a, b in clip["pieces"]:
            moving[a - clip["frames"][0]: b - clip["frames"][0] + 1] = True
        objs = [(f"{o}_{p}", grid(cache, o, p), Ts) for o, p, Ts in scene(clip, frames, ot)]
    else:          # the method's own part motion from the recorded start state; the still scene at its first-frame pose
        own_q = np.asarray(pred["part_state"], float)
        q = q[0] + (own_q if jf["kind"] == "revolute" else own_q / jf["scale"])
        moving = scoring.moving_frames(own_q)
        objs = [(f"{o}_{p}", grid(cache, o, p), [Ts[0]] * n) for o, p, Ts in scene(clip, frames, ot)]
    pv, pf = dataset.load_obj(dataset.mesh_path(obj, pname))
    out = kinematic.compute(dict(vertices=V, faces=faces, hand_ids=hand_ids),
                            part=dict(grid=grid(cache, obj, pname), poses=np.array(articulation.part_poses(jf, np.asarray(clip["base"]["T"], float), q)),
                                      surface_v=pv, surface_f=pf, moving=moving),
                            scene=objs, floor=FLOOR, near=config.settings()["kinematic"]["hand_on_part_m"])
    return dict(out, scene=[name for name, _, _ in objs])
