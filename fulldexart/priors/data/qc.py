"""Motion quality check of the unified SMPL-X clips: per-frame artifact flags and keep masks.

measure(d) gives continuous per-frame metrics (30 Hz). decide(m) turns them into a per-frame flag bitmask, the keep mask of
the pose prior (flags dilated, short kept runs dropped, calibration poses trimmed), the keep mask of the motion models
(which also removes skating and treadmill gait) and a clip decision (keep / partial / drop).
Everything is measured on the clip in its world frame (Z up, metres, floor at z = 0, 30 Hz). Mesh-based metrics
(penetration, lowest body point) are computed every MESH_STRIDE frames and held in between.
"""
from __future__ import annotations

import numpy as np
import torch

from fulldexart.priors.models.smplx_body import LM

from .regions import REGIONS, smplx_regions, smplx_rest_vertices

MESH_STRIDE = 3                     # 10 Hz for the mesh-based metrics

# flag bits (uint16 per frame)
BITS = {
    "invalid": 0,       # source marked the frame invalid
    "penetration": 1,   # forearm/palm deep inside torso/pelvis/head/thighs, or one leg inside the other
    "floor_pen": 2,     # a sole deep below the floor
    "hover": 3,         # no body part near the floor for longer than a jump (stairs, platforms, drift)
    "skate": 4,         # a flat foot on the floor sliding
    "pop": 5,           # a landmark jumps (single-frame acceleration spike: marker swap, fit pop)
    "joint_limit": 6,   # anatomically impossible knee/elbow (hyperextension, side-bend)
    "calib_pose": 7,    # T-/A-pose calibration frames at the start or end of the take
    "frozen": 8,        # body exactly static (padding / duplicated frames)
    "foot_spin": 9,     # ankle/foot rotating implausibly fast
    "treadmill": 10,    # gait without travel (treadmill): legs walk/run, pelvis does not move
    "limb_twist": 11,   # an elbow/knee needs > 90 deg of upper-arm/thigh twist to become a hinge
}
# artifacts that leave the pose itself valid: the frames are kept for the pose prior and removed for the motion models
# (root velocity and foot contact are wrong)
MOTION_ONLY = {"skate", "treadmill"}

THRESH = {
    "pen_depth_m": 0.050,           # penetration deeper than this (arm vs body); 1-3 cm is soft-tissue contact
    "legleg_depth_m": 0.040,        # shin/foot inside the other leg
    "pen_min_count": 30,            # ... with at least this many (subsampled) vertices > 1 cm inside
    "floor_pen_m": 0.040,           # sole below the floor by more than this
    "hover_height_m": 0.080,        # lowest body point above this ...
    "hover_min_s": 0.60,            # ... for longer than this (ballistic flight of a big jump ~0.5 s)
    "skate_contact_m": 0.030,       # foot landmark within this of the floor = contact
    "skate_speed_mps": 0.50,        # median horizontal speed of a planted foot landmark over its contact
    "skate_min_frames": 6,          # a contact must last this long (0.2 s) to count as planted
    "pop_accel_mps2": 220.0,        # landmark acceleration spike
    "foot_spin_dps": 1400.0,        # ankle/foot local angular speed
    "limb_twist_deg": 90.0,         # twist needed to make an elbow/knee a hinge (prior.canon)
    "knee_hyper_deg": 25.0,         # knee extension beyond straight
    "knee_side_deg": 45.0,          # shin out of the knee's hinge plane: catastrophic only
    "elbow_side_deg": 70.0,         # forearm out of the elbow's hinge plane: catastrophic only
    "elbow_hyper_deg": 30.0,        # elbow extension beyond straight
    "frozen_speed_mps": 1e-4,
    "frozen_min_s": 1.0,
    "calib_search_s": 6.0,          # look for calibration poses in the first/last seconds
    "calib_extend_max_s": 2.0,      # extend the trim through the arm lowering / raising, at most this
    "calib_extend_dps": 30.0,       # ... while the arm elevation changes faster than this
    "dilate_s": 0.10,               # grow every flagged run by this on both sides
    "min_segment_s": 0.5,           # kept runs shorter than this are dropped (loaders pick windows inside runs)
    "min_keep_s": 1.0,              # clip dropped when less than this survives ...
    "min_keep_frac": 0.5,           # ... or less than this fraction
}

# SMPL-X body_pose indices (joint index - 1)
KNEE = {"l": 3, "r": 4}
ANKLE = {"l": 6, "r": 7}
FOOT = {"l": 9, "r": 10}
ELBOW = {"l": 17, "r": 18}
FOOT_LM = [LM[n] for n in ("l_toe", "r_toe", "l_heel", "r_heel")]


# ------------------------------------------------------------------ geometry helpers

def _normals(V, F):
    fn = torch.cross(V[:, F[:, 1]] - V[:, F[:, 0]], V[:, F[:, 2]] - V[:, F[:, 0]], dim=-1)
    n = torch.zeros_like(V)
    for k in range(3):
        n.index_add_(1, F[:, k], fn)
    return n / (n.norm(dim=-1, keepdim=True) + 1e-12)


class _Sets:
    """Vertex subsets for the penetration tests (SMPL-X topology, subsampled for speed)."""

    def __init__(self, device):
        lab = smplx_regions()
        rest = smplx_rest_vertices()
        R = {r: i for i, r in enumerate(REGIONS)}
        isin = lambda names: np.isin(lab, [R[n] for n in names])  # noqa: E731
        # fingers excluded: untracked (mean-pose) fingers sink into the hip in normal hands-on-hips poses
        limb = np.nonzero(isin(["forearm", "palm"]))[0][::2]
        body = np.nonzero(isin(["torso_front", "torso_back", "pelvis", "thigh", "head"]))[0][::2]
        left = rest[:, 0] > 0
        lower = isin(["shin", "foot"])
        leg = isin(["thigh", "shin", "foot"])
        t = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
        self.limb, self.body = t(limb), t(body)
        # distal leg (shin/foot) of one side vs the whole other leg; thigh-thigh contact is normal
        self.ll = [(t(np.nonzero(lower & left)[0][::2]), t(np.nonzero(leg & ~left)[0][::2])),
                   (t(np.nonzero(lower & ~left)[0][::2]), t(np.nonzero(leg & left)[0][::2]))]


_SETS: dict = {}


def _depth(P, B, NB, near=0.12, k=3):
    """(K,p,3) points vs (K,b,3) surface points with normals -> per frame (depth, count):
    depth = robust max penetration (m): the k-th deepest point, so isolated sign flips of the
    nearest-vertex-normal test (armpit, folds) do not count; count = points deeper than 1 cm.
    A point is inside when the nearest body point's normal and the 3 nearest normals agree."""
    d = torch.cdist(P, B)
    dist, j = d.topk(3, dim=-1, largest=False)
    q = torch.gather(B, 1, j[..., 0, None].expand(-1, -1, 3))
    sd = torch.stack([((P - torch.gather(B, 1, j[..., i, None].expand(-1, -1, 3)))
                       * torch.gather(NB, 1, j[..., i, None].expand(-1, -1, 3))).sum(-1) for i in range(3)], -1)
    inside = (sd < 0).all(-1) & (dist[..., 0] < near)
    depth = torch.where(inside, -((P - q) * torch.gather(NB, 1, j[..., 0, None].expand(-1, -1, 3))).sum(-1),
                        torch.zeros_like(dist[..., 0]))
    top = depth.topk(min(k, depth.shape[-1]), dim=-1).values[..., -1]
    return top, (depth > 0.01).sum(-1)


def mesh_metrics(d: dict, frames: np.ndarray, device: str = "cuda", chunk: int = 96):
    """Arm-body / leg-leg penetration depth and lowest body point for the given frames."""
    from fulldexart.priors.models.smplx_body import get_smplx
    if device not in _SETS:
        _SETS[device] = _Sets(device)
    S = _SETS[device]
    b = get_smplx(d.get("gender", "neutral"), device)
    F = torch.as_tensor(np.asarray(b.faces, np.int64), device=device)
    pen, ll, low, pc, lc = [], [], [], [], []
    for s in range(0, len(frames), chunk):
        fr = frames[s:s + chunk]
        with torch.no_grad():
            V, _ = b.forward(d["global_orient"][fr], d["body_pose"][fr].reshape(-1, 63), d["transl"][fr],
                             d["betas"], d["left_hand_pose"][fr].reshape(-1, 45),
                             d["right_hand_pose"][fr].reshape(-1, 45), v_template=d.get("v_template"))
            N = _normals(V, F)
            dp, cp = _depth(V[:, S.limb], V[:, S.body], N[:, S.body])
            pen.append(dp); pc.append(cp)
            (d1, c1), (d2, c2) = [_depth(V[:, a], V[:, c], N[:, c]) for a, c in S.ll]
            ll.append(torch.maximum(d1, d2)); lc.append(torch.maximum(c1, c2))
            low.append(V[..., 2].amin(-1))
    cat = lambda x: torch.cat(x).cpu().numpy()  # noqa: E731
    return cat(pen), cat(ll), cat(low), cat(pc), cat(lc)


# ------------------------------------------------------------------ kinematic metrics

def _ang_speed(aa, fps):
    """(T,...,3) axis-angle -> (T,...) angular speed (deg/s) of the local rotation."""
    from scipy.spatial.transform import Rotation as R
    sh = aa.shape[:-1]
    r = R.from_rotvec(aa.reshape(-1, 3))
    q = r.as_quat().reshape(*sh, 4)
    dot = np.abs((q[1:] * q[:-1]).sum(-1)).clip(0, 1)
    w = np.degrees(2 * np.arccos(dot)) * fps
    return np.concatenate([w[:1], w], 0)


def _runs(m):
    """Boolean array -> list of (start, end) of True runs (end exclusive)."""
    m = np.asarray(m, bool)
    if not m.any():
        return []
    dm = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.nonzero(dm == 1)[0], np.nonzero(dm == -1)[0]))


def treadmill(L, fps=30.0, win_s=2.0, pel_thr=0.20, back_thr=0.25, stance_z=0.06, min_stance=0.10):
    """Gait without travel (treadmill).  In a sliding window: the pelvis' median planar speed is
    below pel_thr while, for BOTH feet, the frames in stance (lowest of toe/heel within stance_z of
    the floor; at least min_stance of the window) slide backwards: median forward velocity of the
    foot < -back_thr.  On the ground a stance foot is still; on a belt it moves back at belt speed.
    Clips shorter than the window are judged as one window."""
    T = len(L)
    if T < int(0.6 * fps):
        return np.zeros(T, bool)
    v = np.gradient(L, 1.0 / fps, axis=0)
    left = L[:, LM["l_hip"], :2] - L[:, LM["r_hip"], :2]
    fwd = np.stack([left[:, 1], -left[:, 0]], 1)            # left rotated -90 deg about +z = forward
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    pel = np.linalg.norm(v[:, 0, :2], axis=1)
    ff, st = [], []
    for s in "lr":
        t_, h_ = LM[f"{s}_toe"], LM[f"{s}_heel"]
        ff.append(((0.5 * (v[:, t_, :2] + v[:, h_, :2])) * fwd).sum(1))
        st.append(np.minimum(L[:, t_, 2], L[:, h_, 2]) < stance_z)
    win = min(int(win_s * fps), T)
    h = win // 2
    out = np.zeros(T, bool)
    for c in (range(h, T - (win - h) + 1, 5) if T > win else [h]):
        sl = slice(c - h, c - h + win)
        if np.median(pel[sl]) >= pel_thr:
            continue
        ok = True
        for k in range(2):
            s_ = st[k][sl]
            if s_.mean() < min_stance or np.median(ff[k][sl][s_]) > -back_thr:
                ok = False
                break
        if ok:
            out[sl] = True
    return out


def measure(d: dict, device: str = "cuda") -> dict:
    """Continuous per-frame metrics of one SMPL-X clip (dict from format.load_clip)."""
    fps = float(d["fps"])
    L = d["landmarks"].astype(np.float64)
    T = len(L)
    bp = d["body_pose"].reshape(T, 21, 3).astype(np.float64)
    m = {"fps": fps, "T": T, "valid": d["valid"].astype(bool)}
    dt = 1.0 / fps
    # landmarks: velocity / acceleration (central differences)
    v = np.gradient(L, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    m["lm_speed_max"] = np.linalg.norm(v, axis=-1).max(1)
    m["lm_accel_max"] = np.linalg.norm(a, axis=-1).max(1)
    # feet
    fz = L[:, FOOT_LM, 2]
    m["foot_min_z"] = fz.min(1)
    # skating: a flat foot (toe and heel both within skate_contact_m of the floor) sliding: median
    # horizontal speed of the foot centre over a contact lasting >= skate_min_frames.  A swinging
    # foot is never flat near the floor, so gait is not flagged.
    sk = np.zeros(T)
    for s_ in "lr":
        toe, heel = LM[f"{s_}_toe"], LM[f"{s_}_heel"]
        flat = (L[:, toe, 2] < THRESH["skate_contact_m"]) & (L[:, heel, 2] < THRESH["skate_contact_m"])
        sp = np.linalg.norm(0.5 * (v[:, toe, :2] + v[:, heel, :2]), axis=1)
        for s0, e0 in _runs(flat):
            if e0 - s0 >= THRESH["skate_min_frames"]:
                sk[s0:e0] = np.maximum(sk[s0:e0], np.median(sp[s0:e0]))
    m["skate_speed"] = sk
    m["treadmill"] = treadmill(L, fps).astype(np.float32)
    # joint angular speeds
    w = _ang_speed(bp, fps)                                   # (T,21)
    m["joint_speed_max"] = w.max(1)
    m["foot_spin"] = w[:, [ANKLE["l"], ANKLE["r"], FOOT["l"], FOOT["r"]]].max(1)
    # knee / elbow as hinges, twist-invariant: direction of the distal segment in the proximal
    # segment's frame (R @ rest bone direction).  side = angle out of the hinge plane,
    # hyper = extension beyond straight (signed angle in the plane, negative flexion).
    from scipy.spatial.transform import Rotation as Rot
    kh, ks, eh, es = [], [], [], []
    for s in "lr":
        dk = Rot.from_rotvec(bp[:, KNEE[s]]).apply([0.0, -1.0, 0.0])      # shin; hinge axis = x
        ks.append(np.degrees(np.arcsin(np.clip(np.abs(dk[:, 0]), 0, 1))))
        kh.append(-np.degrees(np.arctan2(-dk[:, 2], -dk[:, 1])))          # flexion moves the shin to -z
        sgn = 1.0 if s == "l" else -1.0
        de = Rot.from_rotvec(bp[:, ELBOW[s]]).apply([sgn, 0.0, 0.0])       # forearm; hinge axis = y
        es.append(np.degrees(np.arcsin(np.clip(np.abs(de[:, 1]), 0, 1))))
        eh.append(-np.degrees(np.arctan2(de[:, 2], sgn * de[:, 0])))       # flexion moves it to +z
    m["knee_hyper"], m["knee_side"] = np.max(kh, 0), np.max(ks, 0)
    from fulldexart.priors.models.canon import RAMP, canonicalize
    _, ci = canonicalize(bp, pronation=False)
    lt = np.zeros(T)
    for k in ("elbow_twist_l", "elbow_twist_r", "knee_twist_l", "knee_twist_r"):
        sep = ci[k.replace("twist", "sep")]
        lt = np.maximum(lt, np.where(sep > RAMP[1], np.abs(ci[k]), 0.0))
    m["limb_twist"] = lt.astype(np.float32)
    m["elbow_hyper"], m["elbow_side"] = np.max(eh, 0), np.max(es, 0)
    # calibration-pose likeness: both arms raised sideways (T 90 deg, A ~45 deg), elbows straight,
    # nearly still
    up = L[:, LM["neck"]] - L[:, LM["pelvis"]]
    up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-9
    elev, straight = [], []
    for s in "lr":
        ua = L[:, LM[f"{s}_elbow"]] - L[:, LM[f"{s}_shoulder"]]
        fa = L[:, LM[f"{s}_wrist"]] - L[:, LM[f"{s}_elbow"]]
        cu = (ua * -up).sum(1) / (np.linalg.norm(ua, axis=1) + 1e-9)
        elev.append(np.degrees(np.arccos(np.clip(cu, -1, 1))))      # 0 = arm hanging, 90 = T
        cf = (ua * fa).sum(1) / (np.linalg.norm(ua, axis=1) * np.linalg.norm(fa, axis=1) + 1e-9)
        straight.append(np.degrees(np.arccos(np.clip(cf, -1, 1))))  # 0 = straight elbow
    m["arm_elev_min"] = np.min(elev, 0)
    m["elbow_bend_max"] = np.max(straight, 0)
    # mesh-based (every MESH_STRIDE frames, held)
    fr = np.arange(0, T, MESH_STRIDE)
    pen, ll, low, pc, lc = mesh_metrics(d, fr, device)
    idx = np.minimum(np.arange(T) // MESH_STRIDE, len(fr) - 1)
    m["pen_depth"], m["legleg_depth"], m["body_min_z"] = pen[idx], ll[idx], low[idx]
    m["pen_count"], m["legleg_count"] = pc[idx].astype(np.float32), lc[idx].astype(np.float32)
    return m


# ------------------------------------------------------------------ decisions

def _dilate(mask, r):
    if r <= 0 or not mask.any():
        return mask
    k = np.ones(2 * r + 1)
    return np.convolve(mask.astype(float), k, "same") > 0


def decide(m: dict) -> dict:
    th = THRESH
    fps, T = m["fps"], m["T"]
    fl = np.zeros(T, np.uint16)
    def setb(name, mask):  # noqa: E306
        fl[np.asarray(mask, bool)] |= np.uint16(1 << BITS[name])
    setb("invalid", ~m["valid"])
    setb("penetration", ((m["pen_depth"] > th["pen_depth_m"]) & (m["pen_count"] >= th["pen_min_count"]))
         | ((m["legleg_depth"] > th["legleg_depth_m"]) & (m["legleg_count"] >= th["pen_min_count"])))
    setb("floor_pen", m["foot_min_z"] < -th["floor_pen_m"])
    hov = np.zeros(T, bool)
    for s, e in _runs(m["body_min_z"] > th["hover_height_m"]):
        if (e - s) / fps > th["hover_min_s"]:
            hov[s:e] = True
    setb("hover", hov)
    setb("skate", m["skate_speed"] > th["skate_speed_mps"])
    setb("limb_twist", np.asarray(m["limb_twist"]) > th["limb_twist_deg"])
    setb("treadmill", np.asarray(m["treadmill"]) > 0.5)
    setb("pop", m["lm_accel_max"] > th["pop_accel_mps2"])
    setb("foot_spin", m["foot_spin"] > th["foot_spin_dps"])
    setb("joint_limit", (m["knee_hyper"] > th["knee_hyper_deg"]) | (m["knee_side"] > th["knee_side_deg"])
         | (m["elbow_side"] > th["elbow_side_deg"]) | (m["elbow_hyper"] > th["elbow_hyper_deg"]))
    fz = np.zeros(T, bool)
    for s, e in _runs(m["lm_speed_max"] < th["frozen_speed_mps"]):
        if (e - s) / fps >= th["frozen_min_s"]:
            fz[s:e] = True
    setb("frozen", fz)
    # calibration poses: leading / trailing runs of T/A-pose-like, still frames
    calib = (m["arm_elev_min"] > 35) & (m["elbow_bend_max"] < 25) & (m["lm_speed_max"] < 0.6)
    cp = np.zeros(T, bool)
    n = int(th["calib_search_s"] * fps)
    for s, e in _runs(calib):
        if s <= 2 and e <= n + int(fps):
            cp[:e] = True
        if e >= T - 2 and s >= T - n - int(fps):
            cp[s:] = True
    # extend through the transition: after a leading calibration pose while the arms are still
    # lowering, before a trailing one while they are still rising (smoothed elevation rate)
    el = np.convolve(np.asarray(m["arm_elev_min"], np.float64), np.ones(5) / 5, "same")
    rate = np.gradient(el) * fps
    cap = int(th["calib_extend_max_s"] * fps)
    if cp.any():
        runs_cp = _runs(cp)
        s0, e0 = runs_cp[0]
        if s0 == 0:
            e = e0
            lim = min(T, e0 + cap)
            while e < lim and (e < e0 + 3 or rate[e] < -th["calib_extend_dps"]):     # >= 0.1 s margin
                e += 1
            cp[:e] = True
        s1, e1 = runs_cp[-1]
        if e1 == T:
            s_ = s1
            lim = max(0, s1 - cap)
            while s_ > lim and (s_ > s1 - 3 or rate[s_ - 1] > th["calib_extend_dps"]):
                s_ -= 1
            cp[s_:] = True
    setb("calib_pose", cp)
    bad = fl != 0
    motion_bits = sum(1 << BITS[n] for n in MOTION_ONLY)
    bad_static = (fl & ~np.uint16(motion_bits)) != 0
    r = int(round(th["dilate_s"] * fps))
    def mask(bad_):  # noqa: E306
        keep_ = ~_dilate(bad_, r)
        for s, e in _runs(keep_):
            if (e - s) / fps < th["min_segment_s"]:
                keep_[s:e] = False
        return keep_
    keep, keep_motion = mask(bad_static), mask(bad)
    kept_s = keep.sum() / fps
    decision = ("drop" if kept_s < th["min_keep_s"] or keep.mean() < th["min_keep_frac"]
                else "keep" if keep.all() else "partial")
    per = {name: float(((fl >> b) & 1).mean()) for name, b in BITS.items()}
    return {"flags": fl, "keep": keep, "keep_motion": keep_motion, "kept_motion_s": float(keep_motion.sum() / fps),
            "kept_s": float(kept_s), "total_s": T / fps,
            "decision": decision, "frac": per, "segments": len(_runs(keep))}


def check_clip(d: dict, device: str = "cuda") -> tuple[dict, dict]:
    """-> (arrays of qc/<source>/<clip_id>.npz, row of manifest/qc.parquet) of one SMPL-X clip. The file holds the
    flags, the keep masks and the metrics (float16)."""
    m = measure(d, device=device)
    r = decide(m)
    arrays = dict(flags=r["flags"], keep=r["keep"], keep_motion=r["keep_motion"], valid=m["valid"], fps=m["fps"], T=m["T"],
                  **{f"m_{k}": np.asarray(v, np.float16) for k, v in m.items() if isinstance(v, np.ndarray) and v.dtype != bool})
    row = {"uid": f"{d['source']}:{d['clip_id']}", "qc_decision": r["decision"],
           "qc_kept_frac": r["kept_s"] / max(r["total_s"], 1e-9),
           "qc_kept_motion_frac": r["kept_motion_s"] / max(r["total_s"], 1e-9),
           "qc_kept_s": r["kept_s"], "qc_segments": r["segments"]}
    row.update({f"qc_{k}": v for k, v in r["frac"].items()})
    return arrays, row
