"""BONES-SEED: SOMA-skeleton BVH (SOMA Proportional: per-actor skeleton) with a per-actor MHR identity, 120 fps, Y up.

Layout (paths entry `seed`): <seed>/metadata/seed_metadata_v004.parquet, <seed>/soma_shapes/soma_proportion_fit_mhr_params/
<actor>.npz and the extracted soma_proportional.tar.gz (<seed>/soma_proportional/bvh/<date>/<take>.bvh). Mirrored takes
(*_M) are indexed with mirror_of pointing at the original; they are not independent examples (same actor and performance).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from fulldexart import paths

from .common import manifest_row

NAME = "seed"
VARIANT = "soma_proportional"
FPS = 120.0


def root() -> Path:
    return Path(paths.get("seed"))


def _num(v):
    try:
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v
    except Exception:  # noqa: BLE001
        return v


def index() -> list[dict]:
    import pandas as pd
    df = pd.read_parquet(root() / "metadata" / "seed_metadata_v004.parquet")
    rows = []
    for r in df.itertuples(index=False):
        name = r.filename
        orig = name[:-2] if r.is_mirror and name.endswith("_M") else name
        texts = [t for t in (r.content_natural_desc_1, r.content_natural_desc_2,
                             r.content_natural_desc_3, r.content_natural_desc_4) if isinstance(t, str)]
        extra = dict(take=r.take_name, short=r.content_short_description,
                     technical=r.content_technical_description, style=r.content_uniform_style,
                     body_position=r.content_body_position, horizontal_move=int(r.content_horizontal_move),
                     vertical_move=int(r.content_vertical_move), props=str(r.content_props),
                     complex_action=int(r.content_complex_action), repeated=int(r.content_repeated_action),
                     is_neutral=_num(r.is_neutral), texts=texts,
                     actor=dict(height_cm=int(r.actor_height_cm), weight_kg=int(r.actor_weight_kg),
                                age=int(r.actor_age_yr), shoulder_span_cm=int(r.actor_shoulder_span_cm),
                                hips_height_cm=int(r.actor_hips_height_cm), profession=r.actor_profession))
        rows.append(manifest_row(
            clip_id=name, source=NAME, dataset=f"SEED/{r.package}", subject=r.actor_uid,
            gender={"F": "female", "M": "male"}.get(r.actor_gender, "neutral"),
            fps_src=FPS, n_frames_src=int(r.move_duration_frames),
            raw_path=getattr(r, f"move_{VARIANT}_path"),
            cat1=r.package, cat2=r.category, cat3=r.content_type_of_movement,
            text=texts[0] if texts else r.content_short_description,
            is_mirror=bool(r.is_mirror), mirror_of=orig if r.is_mirror else None,
            hand_quality="tracked", height_m=r.actor_height_cm / 100.0, weight_kg=float(r.actor_weight_kg),
            age=float(r.actor_age_yr), extra=json.dumps(extra)))
    return rows


@lru_cache(maxsize=1024)
def actor_identity(actor: str) -> dict:
    p = root() / "soma_shapes" / "soma_proportion_fit_mhr_params" / f"{actor}.npz"
    with np.load(p) as d:
        return {k: d[k].astype(np.float32) for k in d.files}


def fast_parse_bvh_motion(text: str):
    """Vectorised equivalent of Kimodo's BVH motion parser (kimodo.skeleton.bvh.parse_bvh_motion): joints in hierarchy
    order excluding names containing 'Root', root translation = the first remaining joint's position channels
    (cm -> m), rotations from the native Euler order.
    -> (local rotation matrices (T,J,3,3) float64, root translation (T,3), fps)."""
    from scipy.spatial.transform import Rotation
    head, _, motion = text.partition("MOTION")
    joints = []                       # (name, channel offset, channel names)
    off = 0
    for line in head.splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0] in ("ROOT", "JOINT"):
            joints.append([tok[1], None, None])
        elif tok[0] == "CHANNELS":
            joints[-1][1] = off
            joints[-1][2] = tok[2:]
            off += int(tok[1])
    lines = motion.strip().split("\n", 2)
    n_frames = int(lines[0].split()[-1])
    frame_time = float(lines[1].split()[-1])
    data = np.fromstring(lines[2], dtype=np.float64, sep=" ").reshape(n_frames, off)
    kept = [j for j in joints if "Root" not in j[0]]
    root_joint = kept[0]
    pos_idx = [root_joint[1] + i for i, c in enumerate(root_joint[2]) if c.endswith("position")]
    rot_ch = [c for c in root_joint[2] if c.endswith("rotation")]
    order = "".join(c[0] for c in rot_ch)
    cols = []
    for name, o, ch in kept:
        cols.append([o + ch.index(c) for c in rot_ch])
    eul = np.deg2rad(data[:, np.asarray(cols)])                            # (T,J,3)
    Rm = Rotation.from_euler(order, eul.reshape(-1, 3)).as_matrix().reshape(n_frames, len(kept), 3, 3)
    return Rm, data[:, pos_idx] * 0.01, 1.0 / frame_time


@lru_cache(maxsize=1)
def _skel77():
    from kimodo.skeleton.registry import build_skeleton
    return build_skeleton(77)


def parse_bvh(path) -> tuple[np.ndarray, np.ndarray, float]:
    """-> (local rotations (T,77,3,3) relative to the SOMA standard T-pose, root (T,3) in m, fps)."""
    import torch
    sk = _skel77()
    text = Path(path).read_text(encoding="utf-8")
    lr, rt, fps = fast_parse_bvh_motion(text)
    lr, _ = sk.to_standard_tpose(torch.from_numpy(lr))
    return lr.cpu().numpy().astype(np.float32), rt.astype(np.float32), float(fps)


def load(row: dict) -> dict:
    lr, rt, fps = parse_bvh(os.path.join(root(), row["raw_path"]))
    ident = actor_identity(row["subject"])
    return dict(local_rot=lr, root=rt, fps=fps, up="y", gender=row["gender"],
                identity_model_type="mhr", identity_coeffs=ident["identity_params"].reshape(-1),
                scale_params=ident["scale_params"].reshape(-1))
