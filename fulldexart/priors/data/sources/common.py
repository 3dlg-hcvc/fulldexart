"""Shared parts of the dataset readers: the manifest row and the unified clip of an SMPL-X dataset.

The reader of an SMPL-X dataset returns a motion dict:

    gender, betas (B,), v_template (V,3) or None, global_orient (T,3), body_pose (T,21,3),
    left_hand_pose / right_hand_pose (T,15,3) or None (flat hand mean, full axis-angle), transl (T,3), fps,
    up ('y' | 'z'), hand_quality ('tracked' | 'none'), optionally postprocess (a note on filtering applied by the reader)

`canonical_smplx` turns it into a unified clip: 30 Hz, Z up, floor at z = 0 from the foot landmarks.
"""
from __future__ import annotations

import numpy as np

from fulldexart.priors.models.smplx_body import FOOT_LMS, LANDMARK_NAMES, LM, get_smplx

from ..geometry import TARGET_FPS, Y_TO_Z, floor_height, resample_linear, resample_rotvec, rotate_root

HAND_LMS = [LM[n] for n in LANDMARK_NAMES if any(t in n for t in ("index1", "middle1", "pinky1"))]


def manifest_row(**kw) -> dict:
    """Manifest row with every column; missing fields are None."""
    row = dict(clip_id=None, source=None, dataset=None, subject=None, gender=None,
               fps_src=None, n_frames_src=None, duration_s=None, raw_path=None,
               cat1=None, cat2=None, cat3=None, text=None, is_mirror=False, mirror_of=None,
               hand_quality=None, quality_flags="", height_m=None, weight_kg=None, age=None, extra=None)
    row.update(kw)
    if row["duration_s"] is None and row["n_frames_src"] and row["fps_src"]:
        row["duration_s"] = (row["n_frames_src"] - 1) / row["fps_src"]
    return row


def hand_quality_from_pose(lh: np.ndarray | None, rh: np.ndarray | None, thresh: float = 0.02) -> str:
    """'none' if both hands are (nearly) constant over the clip, i.e. not tracked."""
    if lh is None or rh is None:
        return "none"
    s = max(float(np.asarray(lh).reshape(len(lh), -1).std(0).mean()),
            float(np.asarray(rh).reshape(len(rh), -1).std(0).mean()))
    return "none" if s < thresh else "tracked"


def canonical_smplx(m: dict, clip_id: str, source: str, device: str = "cuda", dst_fps: float = TARGET_FPS) -> dict:
    fps = float(m["fps"])
    go = np.asarray(m["global_orient"], np.float64).reshape(-1, 3)
    T = go.shape[0]
    bp = np.asarray(m["body_pose"], np.float64).reshape(T, 21, 3)
    lh = m.get("left_hand_pose")
    rh = m.get("right_hand_pose")
    lh = np.zeros((T, 15, 3)) if lh is None else np.asarray(lh, np.float64).reshape(T, 15, 3)
    rh = np.zeros((T, 15, 3)) if rh is None else np.asarray(rh, np.float64).reshape(T, 15, 3)
    tr = np.asarray(m["transl"], np.float64).reshape(T, 3)
    betas = np.asarray(m["betas"], np.float32).reshape(-1)[:20]
    vt = m["v_template"]
    gender = m["gender"]
    body = get_smplx(gender, device)

    if m["up"] == "y":
        pel = body.rest_pelvis(betas, vt)
        go, tr = rotate_root(go, tr, Y_TO_Z, pel)

    go30 = resample_rotvec(go, fps, dst_fps)
    bp30 = resample_rotvec(bp, fps, dst_fps)
    lh30 = resample_rotvec(lh, fps, dst_fps)
    rh30 = resample_rotvec(rh, fps, dst_fps)
    tr30 = resample_linear(tr, fps, dst_fps)

    V, _ = body.forward(go30, bp30.reshape(-1, 63), tr30, betas, lh30.reshape(-1, 45),
                        rh30.reshape(-1, 45), v_template=vt)
    L = body.landmarks(V).cpu().numpy()
    del V
    fz = floor_height(L[:, FOOT_LMS, 2])
    tr30[:, 2] -= fz
    L[:, :, 2] -= fz

    obs = np.ones(len(LANDMARK_NAMES), bool)
    hq = m["hand_quality"]
    if hq == "none":
        obs[HAND_LMS] = False
    return dict(
        clip_id=clip_id, source=source, embodiment="smplx", fps=np.float32(dst_fps),
        gender=gender, transl=tr30, landmarks=L.astype(np.float32), valid=np.ones(len(tr30), bool),
        fit_err=np.zeros(len(tr30), np.float32), route="native", obs_mask=obs,
        global_orient=go30, body_pose=bp30, left_hand_pose=lh30, right_hand_pose=rh30,
        hand_valid=np.full(len(tr30), hq != "none"), hand_quality=hq, betas=betas,
        v_template=None if vt is None else np.asarray(vt, np.float32),
        floor_offset=np.float32(fz))
