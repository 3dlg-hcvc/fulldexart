"""The prediction format of the ParaHome evaluation: one <clip id>.npz per clip.

Body (required), SMPL-X of the clip's subject (ParaHome's gender and 20 shape coefficients; flat hand mean, no PCA, zero jaw,
eyes and expression), in ParaHome's world (z up, metres), 30 fps, frame 0 = the clip's first frame:
  global_orient (T, 3), body_pose (T, 63), transl (T, 3), left_hand_pose (T, 45), right_hand_pose (T, 45)   axis-angle
Own MANO hands (optional; when given, they replace the body's hands in every metric and in the simulation): stock MANO, zero shape,
flat hand mean, the posed root joint at J0 + transl:
  mano_left_global_orient (T, 3), mano_left_hand_pose (T, 45), mano_left_transl (T, 3), and mano_right_*
  mano_pose_correctives ()           whether the hand surface includes MANO's pose correctives (default: false)
Forces (optional; used by the "own forces" case):
  finger_force_left / _right (T, 5)  N, the normal force each digit presses on the part with: thumb, index, middle, ring, little
  wrist_force_left / _right (T, 3)   N, world frame: the hand's force on the part (the wrist force feed-forward)
  wrist_torque_left / _right (T, 3)  N m, world frame, about the wrist joint
Own timing (optional): a method that sets its own timing (it receives only the start and end states) gives
  part_state (T,)                    the part's joint value relative to the clip's start state (rad / m) along the evaluated joint
                                     axis; T is then the method's own length
Arrays keep their dtype.
"""

import numpy as np

BODY = ("global_orient", "body_pose", "transl", "left_hand_pose", "right_hand_pose")
SIDE = {"L": "left", "R": "right"}


def load(path):
    """a prediction as a dict of arrays, checked against the format above."""
    z = dict(np.load(path, allow_pickle=False))
    missing = [k for k in BODY if k not in z]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    n = len(z["transl"])
    for k, w in (("global_orient", 3), ("body_pose", 63), ("transl", 3), ("left_hand_pose", 45), ("right_hand_pose", 45)):
        if z[k].shape != (n, w):
            raise ValueError(f"{path}: {k} has shape {z[k].shape}, expected ({n}, {w})")
    if has_mano_hands(z):
        for s in SIDE.values():
            for k, w in (("global_orient", 3), ("hand_pose", 45), ("transl", 3)):
                if z[f"mano_{s}_{k}"].shape != (n, w):
                    raise ValueError(f"{path}: mano_{s}_{k} has shape {z[f'mano_{s}_{k}'].shape}, expected ({n}, {w})")
    for s in SIDE.values():
        for k, w in ((f"finger_force_{s}", 5), (f"wrist_force_{s}", 3), (f"wrist_torque_{s}", 3)):
            if k in z and (z[k].shape != (n, w) or not np.isfinite(z[k]).all()):
                raise ValueError(f"{path}: {k} must be ({n}, {w}) and finite")
        if f"finger_force_{s}" in z and (z[f"finger_force_{s}"] < 0).any():
            raise ValueError(f"{path}: finger_force_{s} must be non-negative")
    if "part_state" in z and z["part_state"].shape != (n,):
        raise ValueError(f"{path}: part_state must be ({n},)")
    return z


def has_mano_hands(z):
    return any(k.startswith("mano_left_") for k in z)


def own_timing(z):
    return "part_state" in z


def body_motion(z):
    """the SMPL-X parameters as the simulation and the metrics take them (hand_pose: left 45 | right 45)."""
    return dict(global_orient=z["global_orient"], body_pose=z["body_pose"], transl=z["transl"],
                hand_pose=np.concatenate([z["left_hand_pose"], z["right_hand_pose"]], 1))


def ground_truth(clip):
    """the clip's ground truth in the prediction format: ParaHome's SMPL-X fit over the clip's frames."""
    from . import dataset
    frames = np.arange(clip["frames"][0], clip["frames"][1] + 1)
    _, pose = dataset.smplx_fit(clip["seq"])
    m = {k: np.asarray(pose[k])[frames] for k in ("global_orient", "body_pose", "transl", "hand_pose")}
    return dict(global_orient=m["global_orient"], body_pose=m["body_pose"], transl=m["transl"],
                left_hand_pose=m["hand_pose"][:, :45], right_hand_pose=m["hand_pose"][:, 45:])
