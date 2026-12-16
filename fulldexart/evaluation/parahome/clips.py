"""ParaHome evaluation clips: one clip = one opening or closing motion of one part (paper supplement, "ParaHome data details").

Rules, in order (thresholds in configs/evaluation.yaml, parahome.clip_rules):
  1. Motions per part from its joint values: 5-frame mean speed above joint_speed, runs closer than gap_frames merged, kept if the
     part travels at least min_excursion; a run that reverses by that much without a pause is split at the turning point.
  2. Each motion is assigned to the annotated text segment it overlaps most (none: dropped); consecutive motions of a part in the
     same direction within one text segment are one motion. The part settles when it first reaches settle_fraction of its travel.
  3. Window: from pre_frames before the part moves to post_frames after the hand lets go (every glove joint farther than
     release_distance_m for release_frames), at most hold_max_frames after the part settles; it never reaches into another part's
     motion. A motion that overlaps another part's motion is dropped (several parts articulated). For objects people move
     (movable_objects), the approach and the tail keep only frames where the base stays near its pose at the motion.
  4. A microwave opening starts where a hand touches the door without touching the control panel (the button press and the spring
     pop are cut); an opening where no hand touches the door is dropped.
  5. The base is fixed: a clip whose base moves (its positions span base_shift_m, or holding it fixed moves the 90th percentile
     hand-object distance by more than base_follow_m: the hands follow it) is dropped; otherwise the base's tracked motion is
     tracker noise and is replaced by one constant pose (the mean over the frames where the part is still), the part keeping its
     motion relative to the base.
  6. Hand-driven: a glove joint within contact_distance_m of the moving part on at least hand_driven_fraction of the frames from
     the motion's start to when it settles; otherwise the part moved on its own and the clip is dropped.
A clip record: id (<sequence>_<first frame>_<part>), seq, part, kind, frames [first, last], pieces (the part's moving runs),
settle, q (joint values at the motion's start and when it settles), base (the constant base pose T), subject.
"""
import functools

import numpy as np
from scipy.spatial import cKDTree

from . import config, dataset

HANDS = dataset.HANDS


@functools.lru_cache(maxsize=None)
def rules():
    return config.settings()["parahome"]["clip_rules"]


def segments(q, kind):
    """rule 1: moving runs of a joint track."""
    r = rules()
    qs = np.convolve(np.pad(q, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    moving = np.abs(np.diff(qs, prepend=qs[0])) > r["joint_speed"][kind]
    out, start, last = [], None, None
    for t in np.flatnonzero(moving):
        if start is None:
            start = last = t
        elif t - last <= r["gap_frames"]:
            last = t
        else:
            out.append((start, last))
            start = last = t
    if start is not None:
        out.append((start, last))
    return [(s, e) for s, e in out if np.ptp(q[s:e + 1]) >= r["min_excursion"][kind]]


def overlap(a0, a1, b0, b1):
    """overlap in frames of inclusive [a0, a1] and [b0, b1]."""
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def split_reversals(x, a, b, exc):
    """split [a, b] at turning points where the part reverses by at least exc."""
    seg = x[a:b + 1]
    for i in (int(np.argmax(seg)), int(np.argmin(seg))):
        if 0 < i < len(seg) - 1 and abs(seg[i] - seg[0]) >= exc and abs(seg[i] - seg[-1]) >= exc:
            return split_reversals(x, a, a + i, exc) + split_reversals(x, a + i + 1, b, exc)
    return [(a, b)]


def load_sequence(seq):
    """(frames, joint track per articulated part, text segments)."""
    T = dataset.n_frames(seq)
    q = {}
    for part, d in dataset.joint_states(seq).items():
        x = np.full(T, np.nan)
        for f, v in d.items():
            if int(f) < T:
                x[int(f)] = v
        if not np.isnan(x).all():
            q[part] = np.where(np.isnan(x), np.nanmedian(x), x)
    return T, q, dataset.text_segments(seq)


def motions(q, text):
    """rules 1-2: motions per part, assigned to text segments, same-direction runs merged."""
    r = rules()
    out = []
    for part, x in q.items():
        kind = dataset.kind(part)
        ms = []
        for a, b in (p for ab in segments(x, kind) for p in split_reversals(x, *ab, r["min_excursion"][kind])):
            ov = [overlap(a, b, t0, t1 - 1) for t0, t1, _ in text]
            ms.append(dict(part=part, kind=kind, start=int(a), end=int(b), sign=int(np.sign(x[b] - x[a])),
                           text=int(np.argmax(ov)) if ov and max(ov) > 0 else None, pieces=[[int(a), int(b)]]))
        merged = []
        for m in ms:
            p = merged[-1] if merged else None
            if p and p["text"] is not None and p["text"] == m["text"] and p["sign"] == m["sign"]:
                p["end"] = m["end"]
                p["pieces"].append([m["start"], m["end"]])
            else:
                merged.append(m)
        for m in merged:
            seg = x[m["start"]:m["end"] + 1] * m["sign"]
            reach = seg - seg[0] >= r["settle_fraction"] * (seg.max() - seg[0])
            m["settle"] = m["start"] + int(np.argmax(reach))
            m["q0"], m["q1"] = float(x[m["start"]]), float(x[m["settle"]])
        out += merged
    return sorted(out, key=lambda m: m["start"])


def local(T, pts):
    Ti = np.linalg.inv(np.asarray(T))
    return pts @ Ti[:3, :3].T + Ti[:3, 3]


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class Geometry:
    """area-sampled surfaces of the digital twins (KD-trees), and the microwave's control panel."""

    def __init__(self):
        self.trees = {}
        door = dataset.surface_samples(dataset.mesh_path("microwave", "part1"), 6000)
        base = dataset.surface_samples(dataset.mesh_path("microwave", "base"), 12000)
        ji = dataset.joint_info()["microwave"]["part1"]
        axis = np.asarray(ji["axis"], float).reshape(3)
        axis /= np.linalg.norm(axis)
        pivot = np.asarray(ji["pivot"], float).reshape(3)

        def rdist(x):
            v = x - pivot
            return np.linalg.norm(v - np.outer(v @ axis, axis), axis=1)
        # control panel: base surface beyond the door's free edge, within 3 cm of the door's front plane (the door is a slab;
        # its thinnest principal direction is the front normal)
        c = door.mean(0)
        n = np.linalg.svd(door - c, full_matrices=False)[2][2]
        n = n if (c - base.mean(0)) @ n > 0 else -n
        panel = base[(rdist(base) > rdist(door).max() + 0.005) & ((base - c) @ n > ((door - c) @ n).max() - 0.03)]
        self.trees["microwave_panel"] = cKDTree(panel)

    def tree(self, key):
        if key not in self.trees:
            obj, part = key.rsplit("_", 1)
            self.trees[key] = cKDTree(dataset.surface_samples(dataset.mesh_path(obj, part)))
        return self.trees[key]

    def hand_dist(self, key, T, jp):
        """per hand: its nearest glove joint's distance to surface `key` posed by T."""
        return {h: float(self.tree(key).query(local(T, jp[idx]))[0].min()) for h, idx in HANDS.items()}


class Recording:
    """one recording's tracks, with per-frame hand-to-part distances cached."""

    def __init__(self, seq, geo):
        self.seq, self.geo = seq, geo
        self.ot = dataset.object_poses(seq)
        self.jp = dataset.glove_joints(seq)
        self.cache = {}

    def dist(self, key, f, pose_key=None):
        k = (key, f)
        if k not in self.cache:
            self.cache[k] = self.geo.hand_dist(key, self.ot[f][pose_key or key], self.jp[f])
        return self.cache[k]

    def near(self, part, f):
        return min(self.dist(part, f).values())


def pull_start(m, rec):
    """rule 4: the first frame of a microwave opening with a hand on the door and off the panel."""
    contact = rules()["contact_distance_m"]
    for f in range(m["start"], m["end"] + 1):
        door = rec.dist("microwave_part1", f)
        panel = rec.dist("microwave_panel", f, "microwave_base")
        if [h for h in HANDS if door[h] < contact and panel[h] >= contact]:
            return f
    return None


def release_frame(m, rec, T):
    """the first frame at / after the part settles where no glove joint is within the release distance for release_frames."""
    r = rules()
    run = 0
    for f in range(m["settle"], min(T, m["settle"] + r["hold_max_frames"] + r["release_frames"])):
        run = run + 1 if rec.near(m["part"], f) > r["release_distance_m"] else 0
        if run == r["release_frames"]:
            return f - r["release_frames"] + 1
    return None


def base_still(rec, m, start, end):
    """rule 3: trim the approach / tail to frames where the base stays near its pose at the motion."""
    still_m, still_deg = rules()["base_still"]
    key = f"{m['part'].rsplit('_', 1)[0]}_base"

    def near(f, ref):
        A, B = np.asarray(rec.ot[f][key]), np.asarray(rec.ot[ref][key])
        return np.linalg.norm(A[:3, 3] - B[:3, 3]) <= still_m and rot_deg(A[:3, :3], B[:3, :3]) <= still_deg
    a = m["start"]
    while a > start and near(a - 1, m["start"]):
        a -= 1
    b = m["settle"]
    while b < end and near(b + 1, m["settle"]):
        b += 1
    return a, b


def static_base(c, rec):
    """rule 5: sets c["base"]["T"] (the constant base pose); returns "base_moves" when the base moves, else None."""
    r = rules()
    obj = c["part"].rsplit("_", 1)[0]
    a, b = c["frames"]
    fr = list(range(a, b + 1))
    Tb = np.array([np.asarray(rec.ot[f][f"{obj}_base"]) for f in fr])
    still = [i for i, f in enumerate(fr) if not c["motion"][0] <= f <= c["motion"][1]]
    ref = still if len(still) >= 5 else list(range(len(fr)))
    u, _, vt = np.linalg.svd(Tb[ref, :3, :3].mean(0))
    R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    t = np.median(Tb[ref, :3, 3], axis=0)
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R, t
    pos = Tb[:, :3, 3]
    travel = float(np.linalg.norm(pos.max(0) - pos.min(0)))
    rot = max(rot_deg(R, T[:3, :3]) for T in Tb)
    c["base"] = dict(T=np.round(T0, 6).tolist())
    if travel == 0 and rot == 0:
        return None
    if travel >= r["base_shift_m"]:
        return "base_moves"
    # do the hands follow the base? nearest glove joint to the object (base or part), tracked vs constant base
    before, after = [], []
    for i in range(0, len(fr), 2):
        f = fr[i]
        Tp = np.asarray(rec.ot[f][c["part"]])
        Tp_new = T0 @ np.linalg.inv(Tb[i]) @ Tp
        pb, pa = min(rec.geo.hand_dist(c["part"], Tp, rec.jp[f]).values()), min(rec.geo.hand_dist(c["part"], Tp_new, rec.jp[f]).values())
        bb, ba = min(rec.geo.hand_dist(f"{obj}_base", Tb[i], rec.jp[f]).values()), min(rec.geo.hand_dist(f"{obj}_base", T0, rec.jp[f]).values())
        before.append(min(pb, bb))
        after.append(min(pa, ba))
    before, after = np.array(before), np.array(after)
    touch = before < 0.03
    if touch.any() and float(np.percentile(after[touch], 90)) - float(np.percentile(before[touch], 90)) > r["base_follow_m"]:
        return "base_moves"
    return None


def sequence_clips(seq, geo):
    """every clip of a recording that passes rules 1-6."""
    r = rules()
    T, q, text = load_sequence(seq)
    ms = motions(q, text)
    rec = Recording(seq, geo)
    clips = []
    for m in ms:
        if m["text"] is None:
            continue
        c = dict(seq=seq, part=m["part"], kind=m["kind"], motion=[m["start"], m["end"]], settle=m["settle"], pieces=m["pieces"],
                 sign=m["sign"], q=[m["q0"], m["q1"]], label=text[m["text"]][2])
        others = [o for o in ms if o is not m]
        conc = [o for o in others if o["part"] != m["part"] and overlap(o["start"], o["settle"], m["start"], m["settle"])]
        lo = max([o["end"] + 1 for o in others if o["end"] < m["start"]], default=0)
        hi = min([o["start"] - 1 for o in others if o["start"] > m["settle"]], default=T - 1)
        start = max(lo, m["start"] - r["pre_frames"])
        rel = release_frame(m, rec, T)
        stop = min(rel if rel is not None else m["settle"] + r["hold_max_frames"], m["settle"] + r["hold_max_frames"])
        end = min(hi, T - 1, stop + r["post_frames"])
        if m["part"].rsplit("_", 1)[0] in r["movable_objects"]:
            start, end = base_still(rec, m, start, end)
        c["frames"] = [start, end]
        if conc:
            continue
        drive_from = m["start"]
        if m["part"] == "microwave_part1" and m["sign"] > 0:
            f = pull_start(m, rec)
            if f is None:
                continue
            c["frames"] = [f, end]
            drive_from = f
        moving = range(drive_from, max(drive_from, m["settle"]) + 1)
        c["hand_on_part_frac"] = round(float(np.mean([rec.near(m["part"], f) < r["contact_distance_m"] for f in moving])), 3)
        if static_base(c, rec):
            continue
        if c["hand_on_part_frac"] < r["hand_driven_fraction"]:
            continue
        c["id"] = f"{seq}_{c['frames'][0]:05d}_{c['part']}"
        c["subject"] = dataset.performers().get(seq)
        clips.append(c)
    return clips


def held_out_clips(geo=None):
    """every clip of the held-out performers (configs/evaluation.yaml parahome.test_performers)."""
    geo = geo or Geometry()
    test = set(config.settings()["parahome"]["test_performers"])
    return [c for s in dataset.sequences() if dataset.performers().get(s) in test for c in sequence_clips(s, geo)]


def evaluation_clip_ids():
    """the evaluated clips (data/parahome/evaluation_clips.json): {interaction: [clip id, ...]}."""
    return config.data_file(config.settings()["parahome"]["clips"])["interactions"]


def clip_records(ids):
    """the records of the given clip ids, rebuilt from ParaHome by the rules above."""
    geo = Geometry()
    by_seq = {}
    for i in ids:
        by_seq.setdefault(i.split("_")[0], []).append(i)
    out = {}
    for seq, want in sorted(by_seq.items()):
        got = {c["id"]: c for c in sequence_clips(seq, geo)}
        for i in want:
            if i not in got:
                raise KeyError(f"{i}: no such clip under the clip rules")
            out[i] = got[i]
    return [out[i] for i in ids]


def interaction(c):
    """'opening' when the clip moves its part away from the closed state, else 'closing'."""
    p = config.settings()["parts"][c["part"]]
    return "opening" if p["sign"] * (c["q"][1] - c["q"][0]) > 0 else "closing"
