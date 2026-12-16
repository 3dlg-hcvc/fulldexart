"""ParaHome: human-object interaction in a home, SMPL-X (20 betas, flat hand mean, full axis-angle hands, left hand
first), 30 fps, Z up.

Layout (paths entry `parahome`): <parahome>/smplx_seq/s<N>/{smplx_pose,smplx_params}.pkl, seq/s<N>/text_annotation.json,
seq/s<N>/object_in_scene.json, metadata.json (performer -> sequences). ParaHome's SMPL-X fits are per-frame fits to
inertial body capture and gloves and carry high-frequency jitter; the reader applies a zero-phase low-pass to the
SMPL-X parameters (body 5 Hz, hands 4 Hz).
"""
from __future__ import annotations

import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from fulldexart import paths

from .common import manifest_row

NAME = "parahome"
FPS = 30.0
SMOOTH_BODY_HZ, SMOOTH_HAND_HZ = 5.0, 4.0


def root() -> Path:
    return Path(paths.get("parahome"))


@lru_cache(maxsize=1)
def _participants() -> dict:
    p = root() / "metadata.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text(encoding="utf-8"))
    return {s: pid for pid, seqs in m.items() for s in seqs}


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _texts(seq: str) -> list[str]:
    p = root() / "seq" / seq / "text_annotation.json"
    if not p.exists():
        return []
    try:
        t = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    out = []
    if isinstance(t, dict):
        for v in t.values():
            out.append(v if isinstance(v, str) else json.dumps(v))
    elif isinstance(t, list):
        out = [x if isinstance(x, str) else json.dumps(x) for x in t]
    return out


def index() -> list[dict]:
    rows = []
    parts = _participants()
    for d in sorted((root() / "smplx_seq").glob("s*")):
        pose_p, par_p = d / "smplx_pose.pkl", d / "smplx_params.pkl"
        if not pose_p.exists():
            continue
        with open(par_p, "rb") as fh:
            par = pickle.load(fh)
        with open(pose_p, "rb") as fh:
            pose = pickle.load(fh)
        n = int(pose["transl"].shape[0])
        texts = _texts(d.name)
        objs = []
        op = root() / "seq" / d.name / "object_in_scene.json"
        if op.exists():
            try:
                o = json.loads(op.read_text(encoding="utf-8"))
                objs = list(o.keys()) if isinstance(o, dict) else list(o)
            except Exception:  # noqa: BLE001
                pass
        rows.append(manifest_row(
            clip_id=d.name, source=NAME, dataset="ParaHome", subject=parts.get(d.name, d.name),
            gender=str(par["gender"]), fps_src=FPS, n_frames_src=n, raw_path=d.relative_to(root()).as_posix(),
            cat1="home_interaction", cat2=None, text=" | ".join(texts)[:2000] or None,
            hand_quality="tracked", extra=json.dumps({"objects": objs})))
    return rows


def load(row: dict) -> dict:
    d = os.path.join(root(), row["raw_path"])
    with open(os.path.join(d, "smplx_pose.pkl"), "rb") as fh:
        pose = pickle.load(fh)
    with open(os.path.join(d, "smplx_params.pkl"), "rb") as fh:
        par = pickle.load(fh)
    from ..geometry import lowpass_zero_phase, smooth_rotvec
    T = int(pose["transl"].shape[0])
    hp = smooth_rotvec(_np(pose["hand_pose"]).reshape(T, 30, 3), FPS, SMOOTH_HAND_HZ)
    return dict(
        gender=str(par["gender"]), betas=_np(par["beta"]).reshape(-1)[:20], v_template=None,
        global_orient=smooth_rotvec(_np(pose["global_orient"]).reshape(T, 3), FPS, SMOOTH_BODY_HZ),
        body_pose=smooth_rotvec(_np(pose["body_pose"]).reshape(T, 21, 3), FPS, SMOOTH_BODY_HZ),
        left_hand_pose=hp[:, :15], right_hand_pose=hp[:, 15:],
        transl=lowpass_zero_phase(_np(pose["transl"]).reshape(T, 3), FPS, SMOOTH_BODY_HZ),
        fps=FPS, up="z", hand_quality="tracked",
        postprocess=f"lowpass body {SMOOTH_BODY_HZ:g} Hz / hands {SMOOTH_HAND_HZ:g} Hz (zero-phase)")
