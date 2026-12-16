"""CIRCLE: reaching and transition motions in a furnished apartment, AMASS-style SMPL-X (MoSh), 120 fps, Y up.

Layout (paths entry `circle`): <circle>/movement/s<N>[_left]/<scene>/<repetition>/<take>/<take>.npz with vr_data.json
(discard / mislabel flags). Folders s<N>_left hold subject N reaching with the left hand. The hands carry only a few
markers, so MoSh++ left the fingers at MANO's mean pose: hand_quality 'none'.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from fulldexart import paths

from .common import manifest_row

NAME = "circle"


def root() -> Path:
    return Path(paths.get("circle"))


def index() -> list[dict]:
    rows = []
    for f in sorted((root() / "movement").glob("*/*/*/*/*.npz")):
        rel = f.relative_to(root() / "movement")
        sfolder, scene = rel.parts[0], rel.parts[1]
        take = rel.parts[3]
        sbj = sfolder.replace("_left", "")
        kind = take.split("_", 1)[1] if "_" in take else take
        flags = []
        vr = f.parent / "vr_data.json"
        if vr.exists():
            try:
                j = json.loads(vr.read_text(encoding="utf-8"))
                if j.get("discard"):
                    flags.append("discard")
                if j.get("mislabel"):
                    flags.append("mislabel")
            except Exception:  # noqa: BLE001
                flags.append("vr_json_unreadable")
        with np.load(f) as d:
            n = int(d["trans"].shape[0])
            fps = float(d["mocap_frame_rate"])
            g = str(d["gender"])
        rows.append(manifest_row(
            clip_id=rel.with_suffix("").as_posix(), source=NAME, dataset="CIRCLE", subject=sbj,
            gender=g, fps_src=fps, n_frames_src=n, raw_path=f.relative_to(root()).as_posix(),
            cat1=kind.replace("A_", "").replace("B_", "").replace("C_", ""), cat2=scene.split("_")[0],
            cat3="left_hand" if sfolder.endswith("_left") else "right_hand",
            text=f"{kind.replace('_', ' ')} in {scene}", hand_quality="none",
            quality_flags=",".join(flags)))
    return rows


def load(row: dict) -> dict:
    d = np.load(os.path.join(root(), row["raw_path"]))
    T = d["trans"].shape[0]
    ph = d["pose_hand"].reshape(T, 30, 3)
    return dict(
        gender=str(d["gender"]), betas=d["betas"][:20], v_template=None,
        global_orient=d["root_orient"], body_pose=d["pose_body"].reshape(T, 21, 3),
        left_hand_pose=ph[:, :15], right_hand_pose=ph[:, 15:], transl=d["trans"],
        fps=float(d["mocap_frame_rate"]), up="y", hand_quality="none")
