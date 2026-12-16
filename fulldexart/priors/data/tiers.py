"""Training tiers and wrist reliability of the corpus, per source group.

group = the source, or "amass/<subset>" for AMASS (the first component of the clip id).
tier  = the smallest curated tier that contains the group: A ⊂ A+ ⊂ B ⊂ C; "posture_only" for AMASS's GRAB subset, which
        no training tier uses (fulldexart.body_motion.posture_data reads it); "excluded" for any other group.
wrist = whether the group's wrist rotations are trusted (the wrist part of the pose prior is trained on them).
"""
from __future__ import annotations

TIER_ORDER = ["A", "A+", "B", "C"]

TIER_A = {"grab", "omomo"} | {f"amass/{s}" for s in (
    "CMU", "BMLmovi", "Eyes_Japan_Dataset", "HDM05", "HUMAN4D", "ACCAD", "SOMA", "TotalCapture",
    "PosePrior", "SFU", "MoSh", "Transitions")}
# usable wrists, faster or noisier motion
TIER_A_PLUS = {f"amass/{s}" for s in ("BMLrub", "DanceDB", "DFaust", "SSM", "CNRS", "HumanEva", "TCDHands")}
# SEED: SMPL-X wrists carry the SOMA -> SMPL-X conversion error; ParaHome: wrists from inertial capture
TIER_B = {"seed", "parahome"}
# wrists unobserved or regularized: body only
TIER_C = {"circle"} | {f"amass/{s}" for s in ("KIT", "WEIZMANN", "EKUT")}

# outside every training tier: the captures of GRAB, which the tiers read from GRAB's own release
POSTURE_ONLY = {"amass/GRAB"}

WRIST_UNTRUSTED = TIER_C | {"parahome"}
# groups whose wrists are judged per clip (wrist jitter check of the pose-prior data), not per group
WRIST_CLIP_FILTERED = {"seed"}


def group_of(source: str, clip_id: str) -> str:
    if source == "amass":
        return "amass/" + clip_id.split("/", 1)[0]
    return source


def tier_of(group: str) -> str:
    for t, s in (("A", TIER_A), ("A+", TIER_A_PLUS), ("B", TIER_B), ("C", TIER_C)):
        if group in s:
            return t
    return "posture_only" if group in POSTURE_ONLY else "excluded"
