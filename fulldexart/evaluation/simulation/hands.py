"""The simulated hands of an evaluated motion: rig geometry at the bind pose (hand_rig.HandRig) and per-frame targets, and the
evaluated hand surface (the pressing rule's contact test).

Two hand sources: the hands of the SMPL-X body (the subject's shaped body: the MANO-topology hand vertices of SMPL-X, skinned to
the wrist and the 15 finger joints) or a method's own MANO hands (stock MANO, zero shape, flat hand mean). Targets (T, 51): wrist
offset from its bind position, wrist world rotation, 15 finger rotations. Needs torch and smplx.
"""
import pickle

import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation

from .hand_rig import HAND_PARENTS

SIDES = {"L": dict(wrist=20, fingers=25, mano="left_hand", pose=slice(0, 45)),
         "R": dict(wrist=21, fingers=40, mano="right_hand", pose=slice(45, 90))}


def mano_vertex_ids(path):
    """the SMPL-X vertex ids of the MANO hands: {"left_hand": (778,), "right_hand": (778,)}."""
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def smplx_hand_rig(smplx_file, mano_file, vertex_ids, betas, motion, side):
    """rig geometry of one hand of the SMPL-X body at the flat bind pose, and its targets. motion: global_orient (T, 3), body_pose
    (T, 63), transl (T, 3), hand_pose (T, 90: left, right)."""
    s = SIDES[side]
    bm = smplx.create(smplx_file, model_type="smplx", num_betas=20, use_pca=False, flat_hand_mean=True, use_face_contour=False)
    betas = torch.tensor(np.asarray(betas), dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        v_shaped = (bm.v_template + smplx.lbs.blend_shapes(betas, bm.shapedirs))[0]
        J = smplx.lbs.vertices2joints(bm.J_regressor, v_shaped[None])[0]
        n = len(motion["transl"])
        aa = np.concatenate([motion["global_orient"], motion["body_pose"], np.zeros((n, 9)), motion["hand_pose"]], 1).reshape(n, -1, 3)
        rot = smplx.lbs.batch_rodrigues(torch.tensor(aa.reshape(-1, 3), dtype=torch.float32)).reshape(n, -1, 3, 3)
        posed, A = smplx.lbs.batch_rigid_transform(rot, J[None].expand(n, -1, -1), bm.parents)
    v_shaped, J, posed, A = v_shaped.numpy().astype(float), J.numpy().astype(float), posed.numpy().astype(float), A.numpy().astype(float)
    ids = np.asarray(vertex_ids[s["mano"]], int)
    selected = np.array([s["wrist"], *range(s["fingers"], s["fingers"] + 15)])
    w_all = bm.lbs_weights.numpy()[ids].astype(float)
    w = w_all[:, selected].copy()
    w[:, 0] += w_all.sum(1) - w.sum(1)            # forearm weight near the wrist rides with the wrist
    w /= w.sum(1, keepdims=True)
    wrist = J[s["wrist"]]
    bind = np.tile(np.eye(4), (16, 1, 1))
    bind[:, :3, 3] = J[selected] - wrist          # flat bind pose: identity rotations, wrist-centred
    relative = bind.copy()
    for i in range(1, 16):
        relative[i] = np.linalg.inv(bind[HAND_PARENTS[i]]) @ bind[i]
    mano = smplx.create(mano_file, model_type="mano", is_rhand=side == "R", use_pca=False)
    geo = dict(hand_vertices=v_shaped[ids], hand_faces=np.asarray(mano.faces, np.int64), skin_weights=w, bind_transforms=bind,
               relative_bind_transforms=relative, hand_parents=HAND_PARENTS, hand_wrist=wrist)
    q = np.zeros((n, 51))
    q[:, :3] = posed[:, s["wrist"]] + motion["transl"] - wrist
    q[:, 3:6] = Rotation.from_matrix(A[:, s["wrist"], :3, :3]).as_rotvec()
    q[:, 6:] = motion["hand_pose"][:, s["pose"]]
    return geo, q


def mano_hand_rig(mano_file, global_orient, hand_pose, transl, side):
    """rig geometry of a method's own MANO hand at its rest pose, and its targets (MANO rotates about its root joint J0, so the
    root's offset from rest is transl)."""
    mano = smplx.create(mano_file, model_type="mano", is_rhand=side == "R", use_pca=False, flat_hand_mean=True)
    with torch.no_grad():
        v = mano.v_template.numpy().astype(float)
        J = smplx.lbs.vertices2joints(mano.J_regressor, mano.v_template[None])[0].numpy().astype(float)
    w = mano.lbs_weights.numpy().astype(float)
    bind = np.tile(np.eye(4), (16, 1, 1))
    bind[:, :3, 3] = J - J[0]
    relative = bind.copy()
    for i in range(1, 16):
        relative[i] = np.linalg.inv(bind[HAND_PARENTS[i]]) @ bind[i]
    geo = dict(hand_vertices=v, hand_faces=np.asarray(mano.faces, np.int64), skin_weights=w, bind_transforms=bind,
               relative_bind_transforms=relative, hand_parents=HAND_PARENTS, hand_wrist=J[0])
    q = np.zeros((len(transl), 51))
    q[:, :3] = np.asarray(transl, float)
    q[:, 3:6] = np.asarray(global_orient, float)
    q[:, 6:] = np.asarray(hand_pose, float)
    return geo, q


def smplx_surface(smplx_file, betas, motion):
    """the evaluated SMPL-X body per frame (T, 10475, 3), with its pose correctives, and the pose-corrective offsets alone."""
    n = len(motion["transl"])
    bm = smplx.create(smplx_file, model_type="smplx", num_betas=20, use_pca=False, flat_hand_mean=True, batch_size=n)
    g = lambda k: torch.tensor(np.asarray(motion[k]), dtype=torch.float32)        # noqa: E731
    with torch.no_grad():
        out = bm(betas=torch.tensor(np.asarray(betas), dtype=torch.float32).reshape(1, -1).expand(n, -1), global_orient=g("global_orient"),
                 body_pose=g("body_pose"), left_hand_pose=g("hand_pose")[:, :45], right_hand_pose=g("hand_pose")[:, 45:], transl=g("transl"))
        aa = torch.cat([g("global_orient"), g("body_pose"), torch.zeros(n, 9), g("hand_pose")], 1).reshape(-1, 3)
        rot = smplx.lbs.batch_rodrigues(aa).reshape(n, -1, 3, 3)
        feat = (rot[:, 1:] - torch.eye(3)).reshape(n, -1)
        offsets = torch.matmul(feat, bm.posedirs).reshape(n, -1, 3)
    return out.vertices.numpy().astype(float), offsets.numpy().astype(float)


def mano_surface(mano_file, global_orient, hand_pose, transl, side, pose_correctives):
    """a method's own MANO hand per frame (T, 778, 3), with pose correctives only when the method has them, and the pose-corrective
    offsets alone."""
    n = len(transl)
    mano = smplx.create(mano_file, model_type="mano", is_rhand=side == "R", use_pca=False, flat_hand_mean=True, batch_size=n)
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)                # noqa: E731
    with torch.no_grad():
        rot = smplx.lbs.batch_rodrigues(torch.cat([t(global_orient), t(hand_pose)], 1).reshape(-1, 3)).reshape(n, -1, 3, 3)
        offsets = torch.matmul((rot[:, 1:] - torch.eye(3)).reshape(n, -1), mano.posedirs).reshape(n, -1, 3)
        if not pose_correctives:
            mano.posedirs.zero_()
        V = mano(global_orient=t(global_orient), hand_pose=t(hand_pose), transl=t(transl), betas=torch.zeros(n, 10)).vertices
    return V.numpy().astype(float), offsets.numpy().astype(float)
