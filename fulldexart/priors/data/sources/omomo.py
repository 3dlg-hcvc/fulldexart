"""OMOMO: full-body manipulation of large objects (17 subjects, 15 objects), SMPL-X body without finger capture, 30 fps.

Layout (paths entry `omomo`): the release's {train,test}_diffusion_manip_seq_joints24.p (joblib). `index()` splits them
once into one npz per sequence under <motion_corpus>/sources/omomo/, so that loading a take is cheap.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from fulldexart import paths

from .common import manifest_row

NAME = "omomo"
FPS = 30.0
PICKLES = ("test_diffusion_manip_seq_joints24.p", "train_diffusion_manip_seq_joints24.p")
KEEP = ("betas", "gender", "trans", "root_orient", "pose_body", "trans2joint", "obj_trans",
        "obj_rot", "obj_scale", "obj_com_pos", "seq_name")


def root() -> Path:
    return Path(paths.get("omomo"))


def cache() -> Path:
    return Path(paths.get("motion_corpus")) / "sources" / NAME


def _find_pickles():
    return sorted(p for name in PICKLES for p in root().rglob(name))


def _split_cache():
    import joblib
    out_dir = cache()
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in _find_pickles():
        split = "train" if "train" in p.name else "test"
        marker = out_dir / f".done_{p.name}"
        if marker.exists():
            continue
        data = joblib.load(p)
        for k, v in data.items():
            name = str(v.get("seq_name", k))
            out = {kk: np.asarray(v[kk]) for kk in KEEP if kk in v}
            out["split"] = np.asarray(split)
            np.savez(out_dir / f"{name}.npz", **out)
        marker.touch()


def index() -> list[dict]:
    if not _find_pickles() and not cache().exists():
        return []
    _split_cache()
    rows = []
    for f in sorted(cache().glob("*.npz")):
        with np.load(f, allow_pickle=True) as d:
            n = int(d["trans"].shape[0])
            g = str(d["gender"]) if "gender" in d.files else "neutral"
            split = str(d["split"])
        m = re.match(r"(sub\d+)_(.+?)_(\d+)$", f.stem)
        sbj, obj = (m.group(1), m.group(2)) if m else (f.stem.split("_")[0], "unknown")
        rows.append(manifest_row(
            clip_id=f.stem, source=NAME, dataset="OMOMO", subject=sbj, gender=g, fps_src=FPS,
            n_frames_src=n, raw_path=f.name, cat1="object_manipulation", cat2=obj,
            text=f"manipulate {obj}", hand_quality="none", extra=f'{{"split": "{split}"}}'))
    return rows


def load(row: dict) -> dict:
    d = np.load(os.path.join(cache(), row["raw_path"]), allow_pickle=True)
    T = d["trans"].shape[0]
    return dict(gender=str(d["gender"]), betas=np.asarray(d["betas"]).reshape(-1)[:20], v_template=None,
                global_orient=d["root_orient"], body_pose=d["pose_body"].reshape(T, 21, 3),
                left_hand_pose=None, right_hand_pose=None, transl=d["trans"], fps=FPS, up="z",
                hand_quality="none")
