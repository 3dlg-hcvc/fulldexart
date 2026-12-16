"""GRAB: whole-body grasping, SMPL-X with per-subject template meshes, 120 fps, Z up.

Layout (paths entry `grab`): <grab>/grab/s<N>/<take>.npz and <grab>/tools/subject_meshes/<gender>/s<N>.ply,
s<N>_betas.npy. `fullpose` (165) already contains the hand mean, so it is used with flat_hand_mean=True and full
axis-angle hands. The personalised v_template keeps the exact subject geometry.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from fulldexart import paths

from .common import manifest_row

NAME = "grab"
INTENTS = {"lift", "pass", "offhand", "inspect"}


def root() -> Path:
    return Path(paths.get("grab"))


def _subject_files(sbj: str, gender: str):
    base = root() / "tools" / "subject_meshes" / gender
    return base / f"{sbj}.ply", base / f"{sbj}_betas.npy"


@lru_cache(maxsize=32)
def _vtemp(path: str) -> np.ndarray:
    import trimesh
    return np.asarray(trimesh.load(path, process=False).vertices, np.float32)


def index() -> list[dict]:
    rows = []
    for f in sorted((root() / "grab").glob("s*/*.npz")):
        sbj = f.parent.name
        take = f.stem
        with np.load(f, allow_pickle=True) as d:
            n = int(d["n_frames"])
            fps = float(d["framerate"])
            g = str(d["gender"])
            obj = str(d["obj_name"])
            intent = str(d["motion_intent"])
        cat1 = intent if intent in INTENTS else "use"
        rows.append(manifest_row(
            clip_id=f"{sbj}/{take}", source=NAME, dataset="GRAB", subject=sbj, gender=g,
            fps_src=fps, n_frames_src=n, raw_path=f.relative_to(root()).as_posix(), cat1=cat1, cat2=intent, cat3=obj,
            text=f"{intent} {obj.replace('_', ' ')}", hand_quality="tracked"))
    return rows


def load(row: dict) -> dict:
    d = np.load(os.path.join(root(), row["raw_path"]), allow_pickle=True)
    b = d["body"].item()
    p = b["params"]
    fp = p["fullpose"]
    T = fp.shape[0]
    g = str(d["gender"])
    ply, bet = _subject_files(str(d["sbj_id"]), g)
    vt = _vtemp(str(ply)) if ply.exists() else None
    betas = np.load(bet).reshape(-1) if bet.exists() else np.zeros(10, np.float32)
    return dict(
        gender=g, betas=betas, v_template=vt, global_orient=fp[:, :3],
        body_pose=fp[:, 3:66].reshape(T, 21, 3), left_hand_pose=fp[:, 75:120].reshape(T, 15, 3),
        right_hand_pose=fp[:, 120:165].reshape(T, 15, 3), transl=p["transl"],
        fps=float(d["framerate"]), up="z", hand_quality="tracked")
