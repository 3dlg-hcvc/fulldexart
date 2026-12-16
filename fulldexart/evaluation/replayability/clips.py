"""The evaluated clip of a generated trajectory: one opening or closing motion of its part, cut by the clip rules of the ParaHome
evaluation (parahome/clips.py, rules 1-3 and 6; thresholds in configs/evaluation.yaml, parahome.clip_rules). The trajectory is one
text segment, so consecutive motions in the same direction are one motion; the first hand-driven motion is evaluated.
"""
import numpy as np
from scipy.spatial import cKDTree

from ..parahome import clips as clip_rules
from ..simulation.replay import TIP

# SMPL-X joints of each hand: the wrist, the 15 finger joints and the 5 fingertips
HAND_JOINTS = {"left": [20, *range(25, 40), *range(66, 71)], "right": [21, *range(40, 55), *range(71, 76)]}


class HandPartDistance:
    """near(part, f): distance (m) of the nearest joint of either hand to the part's surface at frame f. joints: the body's SMPL-X
    joints (T, J, 3); on the simulated frames the active hand is the simulated one (its 16 joints and fingertip vertices). samples:
    points on the part's surface at its start pose; poses (T, 4, 4) carry the start pose to frame f. World frame."""

    def __init__(self, joints, side, follow, rig, targets, samples, poses):
        self.hands = np.concatenate([joints[:, HAND_JOINTS[s]] for s in ("left", "right")], 1)
        first = 0 if side == "left" else len(HAND_JOINTS["left"])
        tips = list(TIP.values())
        for k, f in enumerate(np.asarray(follow["frames"], int)):
            simulated = [rig.transforms(targets[f])[:, :3, 3], follow["mano_vertices_deformed"][k][tips]]
            self.hands[f, first:first + len(HAND_JOINTS[side])] = np.concatenate(simulated)
        self.tree, self.poses = cKDTree(samples), poses

    def near(self, _part, f):
        return float(self.tree.query(clip_rules.local(self.poses[f], self.hands[f]))[0].min())


def motions(q, kind):
    """the part's motions (start, end, settle, sign, pieces) from its joint values q (rad / m)."""
    r = clip_rules.rules()
    out = []
    for a, b in (p for ab in clip_rules.segments(q, kind) for p in clip_rules.split_reversals(q, *ab, r["min_excursion"][kind])):
        sign = int(np.sign(q[b] - q[a]))
        if out and out[-1]["sign"] == sign:
            out[-1]["end"] = int(b)
            out[-1]["pieces"].append([int(a), int(b)])
        else:
            out.append(dict(part=None, start=int(a), end=int(b), sign=sign, pieces=[[int(a), int(b)]]))
    for m in out:
        seg = q[m["start"]:m["end"] + 1] * m["sign"]
        m["settle"] = m["start"] + int(np.argmax(seg - seg[0] >= r["settle_fraction"] * (seg.max() - seg[0])))
    return out


def evaluated_clip(q, kind, distance):
    """the first hand-driven motion's clip {frames [first, last], pieces}, or None. distance: a HandPartDistance."""
    r = clip_rules.rules()
    T, ms = len(q), motions(q, kind)
    for m in ms:
        others = [o for o in ms if o is not m]
        lo = max([o["end"] + 1 for o in others if o["end"] < m["start"]], default=0)
        hi = min([o["start"] - 1 for o in others if o["start"] > m["settle"]], default=T - 1)
        held = m["settle"] + r["hold_max_frames"]
        release = clip_rules.release_frame(m, distance, T)
        stop = held if release is None else min(release, held)
        moving = range(m["start"], m["settle"] + 1)
        if np.mean([distance.near(None, f) < r["contact_distance_m"] for f in moving]) >= r["hand_driven_fraction"]:
            return dict(frames=[max(lo, m["start"] - r["pre_frames"]), min(hi, T - 1, stop + r["post_frames"])], pieces=m["pieces"])
    return None
