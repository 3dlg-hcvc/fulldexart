"""The ParaHome prediction of a pipeline run (the evaluation's prediction format, fulldexart/evaluation/parahome/predictions.py).

A run gives the generated body motion in the solver frame (y up, the room centroid at the origin, the floor at y = 0) for the body
shape it was generated with, and the deformable hand simulation's records of the active hand. The prediction gives, per run frame:
  body        the generated joint rotations in ParaHome's world for the clip's subject: global_orient turned into the world,
              body_pose as generated (with the exact wrist), the hand poses with the flat hand mean, and transl placing the
              subject's pelvis joint on the generated body's pelvis joint;
  hands       stock MANO hands (mano_hand): the simulated hand on the simulated frames, the body's hands elsewhere; the body's
              active arm ends exactly at the simulated wrist and its fingers are the simulated fingers on the simulated frames;
  forces      the normal force of each digit of the simulated hand on the part (cosim_forces) and the wrist force feed-forward
              (wrist_force); zero for the other hand;
  part_state  the simulated joint value relative to the start state along the evaluated joint axis (the method's own timing).
Run files: <run>/manipulation_motion_full.npz (the body motion) and <run>/hand_sim/follow.npz + report.json (the simulation).
"""
import json
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from fulldexart import config, paths
from fulldexart.pipeline import cosim_forces, wrist_force, mano_hand
from fulldexart.scene.episode_frame import world_to_solver

SUBJECT_BETAS = 20      # shape coefficients of the prediction's body (the evaluation's SMPL-X)
RUN_BETAS = 300         # shape coefficients of the generated body
SOLVER_FRAME = "right_handed_yup_v1"

_MODELS = {}


def smplx_model(gender, num_betas, flat_hand_mean, batch_size=1):
    """SMPL-X (<smplx_models>/SMPLX_<GENDER>.npz) without PCA hands for `batch_size` poses (smplx builds the batch size in);
    single-pose models are kept for reuse."""
    import smplx
    key = (gender, num_betas, flat_hand_mean)
    if batch_size == 1 and key in _MODELS:
        return _MODELS[key]
    f = os.path.join(paths.get("smplx_models"), f"SMPLX_{gender.upper()}.npz")
    m = smplx.create(f, model_type="smplx", gender=gender, num_betas=num_betas, use_pca=False, flat_hand_mean=flat_hand_mean,
                     batch_size=int(batch_size)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    if batch_size == 1:
        _MODELS[key] = m
    return m


def posed(model, betas, go, bp, tl, lh, rh):
    """SMPL-X forward with zero jaw, eyes and expression: (n, k) arrays -> vertices (n, 10475, 3), joints (n, 127, 3) tensors."""
    def tensor(x):
        return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x, np.float32))
    go, bp, tl, lh, rh = (tensor(x) for x in (go, bp, tl, lh, rh))
    n = len(go)
    go, bp, tl, lh, rh = (x.reshape(n, -1) for x in (go, bp, tl, lh, rh))
    z3 = torch.zeros(n, 3)
    b = tensor(betas).reshape(1, -1).expand(n, -1)
    with torch.no_grad():
        o = model(betas=b, global_orient=go, body_pose=bp, transl=tl, left_hand_pose=lh, right_hand_pose=rh, jaw_pose=z3,
                  leye_pose=z3, reye_pose=z3, expression=torch.zeros(n, model.num_expression_coeffs), return_verts=True)
    return o.vertices, o.joints


def body_joints(model, betas, go, bp, tl, lh, rh):
    return posed(model, betas, go, bp, tl, lh, rh)[1].numpy().astype(np.float64)


def rest_pelvis(gender, num_betas, betas):
    """the rest pose's pelvis joint J0 (SMPL-X turns the root about it, then adds transl)."""
    z = np.zeros((1, 3))
    _, J = posed(smplx_model(gender, num_betas, True, 1), betas, z, np.zeros((1, 63)), z, np.zeros((1, 45)), np.zeros((1, 45)))
    return J[0, 0].numpy().astype(np.float64)


def subject_shape(subject):
    """(gender, betas (SUBJECT_BETAS,)) of the clip's subject {"gender", "betas"}."""
    betas = np.asarray(subject["betas"], np.float64).reshape(-1)
    if len(betas) > SUBJECT_BETAS and np.abs(betas[SUBJECT_BETAS:]).max() > 0:
        raise ValueError(f"{len(betas)} shape coefficients given, the prediction's body takes {SUBJECT_BETAS}")
    b = np.zeros(SUBJECT_BETAS, np.float64)
    b[:min(len(betas), SUBJECT_BETAS)] = betas[:SUBJECT_BETAS]
    return str(subject["gender"]).lower(), b


def prediction(episode_dir, run_dir, subject, joint):
    """the prediction (dict of arrays) of the pipeline run `run_dir` of interaction episode `episode_dir`. subject: the clip's
    subject {"gender", "betas"}; joint: the evaluated joint of the clip's part {"type", "axis", "pivot"}, world frame (both as the
    clip's pipeline input gives them)."""
    with np.load(os.path.join(run_dir, "manipulation_motion_full.npz")) as f:
        z = dict(f)
    if str(z.get("coord_system")) != SOLVER_FRAME:
        raise ValueError(f"{run_dir}: the body motion is not in the solver frame ({SOLVER_FRAME})")
    hj = json.loads(str(z["native_smplx_hand_json"])) if "native_smplx_hand_json" in z else {}
    gender = str(hj.get("gender", "male")).lower()
    betas = np.asarray(z["production_betas"], np.float64).reshape(-1)
    betas = np.pad(betas, (0, max(0, RUN_BETAS - len(betas))))[:RUN_BETAS]
    go_s = np.asarray(z["global_orient"], np.float64)
    bp = np.asarray(z["body_pose"], np.float64).copy()
    tl_s = np.asarray(z["transl"], np.float64)
    lh_s = np.asarray(z["left_hand_pose"], np.float64)
    rh_s = np.asarray(z["right_hand_pose"], np.float64)
    F = len(go_s)
    side = str(z["active_side"])
    with np.load(os.path.join(run_dir, "hand_sim", "follow.npz")) as f:
        follow = dict(f)
    with open(os.path.join(run_dir, "hand_sim", "report.json"), encoding="utf-8") as f:
        report = json.load(f)
    world = np.linalg.inv(world_to_solver(episode_dir))
    A, b = world[:3, :3], world[:3, 3]

    # hands: the body's hands mapped onto MANO, the simulated hand on the simulated frames
    mo = smplx_model(gender, RUN_BETAS, False, 1)
    mF = smplx_model(gender, RUN_BETAS, False, F)
    lh_b = lh_s + mo.left_hand_mean.detach().numpy().astype(np.float64).reshape(45)[None]
    rh_b = rh_s + mo.right_hand_mean.detach().numpy().astype(np.float64).reshape(45)[None]
    vids = mano_hand.hand_vertex_ids()
    Jp = body_joints(mF, betas, go_s, bp, tl_s, lh_s, rh_s)
    hands, maps = mano_hand.hands(follow, mo, betas, go_s, bp, lh_b, rh_b, Jp, A, b, vids, posed, side)
    frames = np.asarray(follow["frames"], int)

    # exact wrist: the body's arm ends at the simulated wrist (targets with MANO's rest root to 1e-6 m); the hands follow the
    # changed body
    C, t, J0 = maps[side]
    G_t, p_t = mano_hand.wrist_targets(hands, side, frames, C, t, np.round(J0, 6), A, b)
    bp = mano_hand.exact_wrist(mo, betas, go_s, bp, tl_s, side, frames, G_t, p_t)
    Jp = body_joints(mF, betas, go_s, bp, tl_s, lh_s, rh_s)
    simulated = {k: hands[side][k][frames].copy() for k in ("global_orient", "hand_pose", "transl")}
    hands, _ = mano_hand.hands(follow, mo, betas, go_s, bp, lh_b, rh_b, Jp, A, b, vids, posed, side)
    if not all(np.array_equal(hands[side][k][frames], v) for k, v in simulated.items()):
        raise RuntimeError("the active hand on the simulated frames differs from the simulated hand")
    (lh_b if side == "left" else rh_b)[frames] = hands[side]["hand_pose"][frames]

    # body in the world for the subject
    go_w = (Rot.from_matrix(A) * Rot.from_rotvec(go_s)).as_rotvec()
    pelvis = (rest_pelvis(gender, RUN_BETAS, betas)[None] + tl_s) @ A.T + b
    s_gender, s_betas = subject_shape(subject)
    transl = pelvis - rest_pelvis(s_gender, SUBJECT_BETAS, s_betas)[None]
    f32 = np.float32
    out = dict(global_orient=np.asarray(go_w, f32), body_pose=np.asarray(bp, f32), transl=np.asarray(transl, f32),
               left_hand_pose=np.asarray(lh_b, f32), right_hand_pose=np.asarray(rh_b, f32))
    for s in ("left", "right"):
        for k in ("global_orient", "hand_pose", "transl"):
            out[f"mano_{s}_{k}"] = np.asarray(hands[s][k], f32)
    out["mano_pose_correctives"] = np.asarray(bool(report.get("meta", {}).get("correctives", False)))

    # forces and the part's own timing
    other = "right" if side == "left" else "left"
    out[f"finger_force_{side}"] = np.asarray(cosim_forces.digit_forces(follow, report, F), f32)
    out[f"finger_force_{other}"] = np.zeros((F, 5), f32)
    out["part_state"] = np.asarray(cosim_forces.part_state(follow, report["meta"]["joint_frame"], joint["axis"], F), f32)
    for s, (force, torque) in wrist_force.wrist_feed_forward(out["part_state"], joint, follow, report).items():
        out[f"wrist_force_{s}"], out[f"wrist_torque_{s}"] = force, torque
    return out


def export_prediction(episode_dir, run_dir, subject, joint, out_path=None, cfg=None):
    """prediction() with the configured CPU threads (pipeline.export.threads); written to `out_path` (.npz) when given."""
    cfg = cfg or config.load()
    threads = torch.get_num_threads()
    torch.set_num_threads(int(cfg.pipeline.export.threads))
    try:
        out = prediction(episode_dir, run_dir, subject, joint)
    finally:
        torch.set_num_threads(threads)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = f"{out_path}.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, **out)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_path)
    return out
