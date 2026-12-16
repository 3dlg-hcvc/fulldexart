"""AMASS: MoSh++ fits of many motion-capture datasets, SMPL-X gender-specific release, Z up.

Layout (paths entry `amass`): <amass>/<Subset>/<subject>/<take>_stageii.npz. The 23 subsets of the corpus are indexed:
the 22 of the training tiers and GRAB (posture only, tiers.py; flagged duplicate_of_grab: the captures of the GRAB dataset).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from fulldexart import paths

from ..tiers import tier_of
from .common import hand_quality_from_pose, manifest_row

NAME = "amass"
# subsets whose marker sets cover the fingers (MoSh++ solved the MANO pose); the others have constant mean-pose fingers
HAND_TRACKED = {"GRAB", "TCDHands"}


def root() -> Path:
    return Path(paths.get("amass"))


def _is_motion(p: Path) -> bool:
    n = p.name
    # MoSh++ writes <motion>_stageii.npz (motions) and <subject>_stagei.npz / shape.npz (shape only)
    return n.endswith(".npz") and not n.endswith("shape.npz") and not n.endswith("_stagei.npz")


def index() -> list[dict]:
    rows = []
    prim = root()
    for f in sorted(prim.rglob("*.npz")):
        if not _is_motion(f):
            continue
        rel = f.relative_to(prim)
        subset, subject = rel.parts[0], rel.parts[1] if len(rel.parts) > 2 else "unknown"
        if tier_of(f"amass/{subset}") == "excluded":
            continue
        try:
            with np.load(f) as d:
                if "trans" not in d.files:
                    continue
                n = int(d["trans"].shape[0])
                fps = float(d["mocap_frame_rate"]) if "mocap_frame_rate" in d.files else 120.0
                g = str(d["gender"]) if "gender" in d.files else "neutral"
        except Exception as e:  # noqa: BLE001
            rows.append(manifest_row(clip_id=f"{subset}/{rel.with_suffix('')}", source=NAME,
                                     dataset=f"AMASS/{subset}", subject=f"{subset}/{subject}",
                                     raw_path=rel.as_posix(), quality_flags=f"unreadable:{e}"))
            continue
        stem = rel.with_suffix("").as_posix().replace("_stageii", "")
        rows.append(manifest_row(
            clip_id=stem, source=NAME, dataset=f"AMASS/{subset}", subject=f"{subset}/{subject}",
            gender=g, fps_src=fps, n_frames_src=n, raw_path=rel.as_posix(),
            cat1=subset, cat2=None, hand_quality="tracked" if subset in HAND_TRACKED else "none",
            quality_flags="duplicate_of_grab" if subset == "GRAB" else ""))
    return rows


def load(row: dict) -> dict:
    d = np.load(os.path.join(root(), row["raw_path"]))
    T = d["trans"].shape[0]
    ph = d["pose_hand"].reshape(T, 30, 3) if "pose_hand" in d.files else None
    lh, rh = (ph[:, :15], ph[:, 15:]) if ph is not None else (None, None)
    return dict(
        gender=str(d["gender"]), betas=d["betas"][:20], v_template=None,
        global_orient=d["root_orient"], body_pose=d["pose_body"].reshape(T, 21, 3),
        left_hand_pose=lh, right_hand_pose=rh, transl=d["trans"],
        fps=float(d["mocap_frame_rate"]), up="z",
        hand_quality=hand_quality_from_pose(lh, rh))
