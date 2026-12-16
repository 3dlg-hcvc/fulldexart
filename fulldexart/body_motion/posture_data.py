"""Posture data of the key-pose selection: how people stand when they reach, measured on the motion corpus and the
ParaHome recordings (paths entry `posture_data`; built by scripts/build_posture_data.py).

  opening_poses.npz           the body at the moment a ParaHome performer starts to open an articulated part
  opening_posture_model.json  the posture model E_data fitted to those moments
  low_reach_census.npz        low reaches in ParaHome, CIRCLE, OMOMO and AMASS
  free_arm_census.npz         the arm without a task during the one-handed low reaches

Measures (neutral body, z up, cm and degrees): h = the reaching wrist's height over the ankles' midpoint, d = its distance
ahead of that midpoint along the facing, knee flexion, trunk lean from vertical (positive forward), pelvis height over the
ankles, pelvis distance ahead of the ankles.
"""
from __future__ import annotations

import functools
import json
import os

import numpy as np

from fulldexart import paths

OPENING_POSES = "opening_poses.npz"
OPENING_POSTURE_MODEL = "opening_posture_model.json"
LOW_REACH_CENSUS = "low_reach_census.npz"
FREE_ARM_CENSUS = "free_arm_census.npz"

# annotation prefix -> the parts that may move during the segment
OPENINGS = {"open cabinet": ("sink_part1", "sink_part2"), "open refrigerator": ("refrigerator_part1", "refrigerator_part2"),
            "open freezer": ("refrigerator_part1", "refrigerator_part2"), "open microwave": ("microwave_part1",),
            "open washing machine": ("washingmachine_part1",)}
CENSUS_SOURCES = ("parahome", "circle", "omomo", "amass")
AMASS_CLIPS = 6000          # AMASS clips scanned for low reaches (a seeded sample)
LEAN_KNEE_MAX = 75.0        # openings with more knee flexion are squats, outside the lean mode


def path(name: str) -> str:
    return os.path.join(paths.get("posture_data"), name)


def load(name: str) -> dict:
    """the arrays of a posture data file."""
    with np.load(path(name), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@functools.lru_cache(maxsize=1)
def opening_posture_model() -> dict:
    """E_data: (pelvis ahead, trunk lean, knee) = B^T [h, d, 1] + e, e ~ N(0, Si^-1), weighted by
    P(lean mode | h) = sigmoid((h - h50) / s)."""
    with open(path(OPENING_POSTURE_MODEL), encoding="utf-8") as f:
        return json.load(f)


def source_id(dataset: str, clip: str, frame: int) -> str:
    return f"{dataset}:{clip}:{int(frame)}"


# ---------------------------------------------------------------------------------------------------------------- build

def _fk():
    from fulldexart.priors.models.fk import FK
    return FK()


def _joints(fk, go, bp):
    """neutral-body joints (B, 22, 3), z up, of axis-angle global orients (B, 3) and body poses (B, 21 x 3). One thread: the
    batched products then round the same way whatever the machine's thread count."""
    import torch
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            P = fk(torch.tensor(go, dtype=torch.float32), torch.tensor(bp, dtype=torch.float32))
    finally:
        torch.set_num_threads(n)
    return (P[0] if isinstance(P, tuple) else P).numpy()


def _flex(P, a, b, c):
    u = P[:, a] - P[:, b]
    v = P[:, c] - P[:, b]
    return 180 - np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))


def _corpus_clips(corpus: str, source: str) -> list[str]:
    """clip ids of a corpus source, in the order of their clip files' names."""
    from fulldexart.priors.training_data.corpus import clip_file, manifest
    m = manifest(corpus, ["source", "clip_id"])
    ids = [c for c in m.clip_id[m.source == source].astype(str) if os.path.exists(clip_file(corpus, source, c))]
    return sorted(ids, key=lambda c: c + ".npz")


def _clip(corpus: str, source: str, clip_id: str):
    from fulldexart.priors.training_data.corpus import clip_file
    return np.load(clip_file(corpus, source, clip_id), allow_pickle=False)


def excluded_sequences() -> set[str]:
    """ParaHome sequences of the performers of the evaluation clips."""
    from fulldexart.evaluation.parahome import dataset
    from fulldexart.priors.data.splits import evaluation_performers
    held = evaluation_performers()
    return {s for s, p in dataset.performers().items() if p in held}


def _opening_measures(P):
    lft = P[:, 1] - P[:, 2]
    lft[:, 2] = 0
    lft /= np.linalg.norm(lft, axis=1, keepdims=True)
    fwd = np.cross(lft, np.array([0., 0., 1.]))
    mid = 0.5 * (P[:, 7] + P[:, 8])
    ahead = ((P[:, 0] - mid) * fwd).sum(1) * 100
    up = P[:, 12] - P[:, 0]
    lean = np.degrees(np.arctan2((up * fwd).sum(1), up[:, 2]))
    knee = 0.5 * (_flex(P, 1, 4, 7) + _flex(P, 2, 5, 8))
    reach_l = ((P[:, 20] - P[:, 0]) * fwd).sum(1)
    reach_r = ((P[:, 21] - P[:, 0]) * fwd).sum(1)
    w = np.where(reach_l > reach_r, 20, 21)
    Wr = P[np.arange(len(P)), w]
    return dict(h=(Wr[:, 2] - mid[:, 2]) * 100, d=((Wr - mid) * fwd).sum(1) * 100, pelvis_h=(P[:, 0, 2] - mid[:, 2]) * 100,
                knee=knee, lean=lean, ahead=ahead)


def openings(corpus: str, exclude=frozenset()) -> list[dict]:
    """every annotated part opening of ParaHome at its first moving frame: the part with the largest joint range in the
    segment (from 15 frames before it) is the moving part; its first frame whose joint step exceeds 5 % of the largest
    step (and 1e-3) is the onset. -> rows (seq, label, part, frame, the measures at that frame)"""
    from fulldexart.evaluation.parahome import dataset
    fk = _fk()
    rows = []
    for seq in sorted(dataset.sequences()):
        if seq in exclude:
            continue
        segs = [(a, b, lab, cand) for a, b, t in dataset.text_segments(seq) for lab, cand in OPENINGS.items()
                if t.strip().lower().startswith(lab)]
        if not segs:
            continue
        js = dataset.joint_states(seq)
        z = _clip(corpus, "parahome", seq)
        P = _joints(fk, z["global_orient"], z["body_pose"])
        n = len(P)
        for a, b, lab, cand in segs:
            f0 = max(a - 15, 0)
            best = None
            for k in cand:
                if k not in js:
                    continue
                v = np.array([js[k].get(f, np.nan) for f in range(f0, min(b + 1, n))], float)
                if np.isnan(v).all():
                    continue
                dv = np.abs(np.diff(v))
                if not np.isfinite(dv).any():
                    continue
                mv = np.where(dv > max(1e-3, 0.05 * np.nanmax(dv)))[0]
                amp = float(np.nanmax(v) - np.nanmin(v))
                if len(mv) and (best is None or amp > best[1]):
                    best = (f0 + int(mv[0]), amp, k)
            if best is None or best[0] >= n:
                continue
            m = _opening_measures(P[[best[0]]])
            rows.append(dict(seq=seq, label=lab, part=best[2], frame=best[0], **{k: float(v[0]) for k, v in m.items()}))
    return rows


def opening_poses(corpus: str, rows: list[dict]) -> dict:
    """the body pose of each opening, its reaching hand (the wrist further ahead along the facing) and its measures."""
    fk = _fk()
    GO, BP, HAND = [], [], []
    clip = (None, None)
    for r in rows:
        if clip[0] != r["seq"]:
            z = _clip(corpus, "parahome", r["seq"])
            clip = (r["seq"], (np.asarray(z["global_orient"], np.float64),
                               np.asarray(z["body_pose"], np.float64).reshape(len(z["body_pose"]), 63)))
        go, bp = clip[1][0][r["frame"]], clip[1][1][r["frame"]]
        P = _joints(fk, go[None], bp[None])[0]
        lft = P[1] - P[2]
        lft[2] = 0
        lft /= np.linalg.norm(lft)
        fwd = np.cross(lft, [0., 0., 1.])
        HAND.append("L" if ((P[20] - P[0]) @ fwd) > ((P[21] - P[0]) @ fwd) else "R")
        GO.append(go)
        BP.append(bp)
    col = lambda k: np.asarray([r[k] for r in rows], np.float32)  # noqa: E731
    return dict(go_z=np.asarray(GO, np.float32), body_pose=np.asarray(BP, np.float32), hand=np.asarray(HAND), h=col("h"),
                d=col("d"), knee=col("knee"), lean=col("lean"), pelvis_h=col("pelvis_h"),
                seq=np.asarray([r["seq"] for r in rows]), frame=np.asarray([r["frame"] for r in rows], np.int32),
                label=np.asarray([r["label"] for r in rows]))


def fit_opening_posture(rows: list[dict]) -> dict:
    """E_data from the openings (measures at 0.01 cm / deg): the lean-mode linear Gaussian by least squares on the
    openings with knee flexion up to LEAN_KNEE_MAX, and P(lean mode | h) by logistic regression over all openings."""
    g = lambda k: np.round(np.array([r[k] for r in rows]), 2)  # noqa: E731
    H, D, K, L, A = g("h"), g("d"), g("knee"), g("lean"), g("ahead")
    sq = K > LEAN_KNEE_MAX
    m = ~sq
    X = np.stack([H[m], D[m], np.ones(m.sum())], 1)
    Y = np.stack([A[m], L[m], K[m]], 1)
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    S = np.cov((Y - X @ B).T, ddof=X.shape[1])
    x = (H - 50.) / 10.
    y = m.astype(float)
    w = np.array([0., 0.])
    lam = 1e-3                      # a small ridge: the two modes are nearly separable in h
    for _ in range(200):
        p = 1 / (1 + np.exp(-np.clip(w[0] + w[1] * x, -30, 30)))
        grad = np.array([(y - p).sum(), ((y - p) * x).sum()]) - lam * w
        hess = -np.array([[(p * (1 - p)).sum(), (p * (1 - p) * x).sum()],
                          [(p * (1 - p) * x).sum(), (p * (1 - p) * x * x).sum()]]) - lam * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return dict(B=np.round(B, 4).tolist(), Si=np.round(np.linalg.inv(S), 8).tolist(),
                h50=round(float(50. - 10. * w[0] / w[1]), 2), s=round(float(10. / w[1]), 3))


def _low_reaches(P, st):
    """low reaches of one clip's joints P (T, 22, 3) at every st-th frame: local minima of the lower wrist's height h
    below 75 cm, the hand more than 10 cm ahead, the ankles level within 6 cm (feet on the floor), at least 1 s apart,
    with the hand rising by 5 cm or more within 2 s on both sides."""
    mid = 0.5 * (P[:, 7] + P[:, 8])
    lft = P[:, 1] - P[:, 2]
    lft[:, 2] = 0
    lft /= np.linalg.norm(lft, axis=1, keepdims=True) + 1e-9
    fwd = np.cross(lft, np.array([0., 0., 1.]))
    hl = (P[:, 20, 2] - mid[:, 2]) * 100
    hr = (P[:, 21, 2] - mid[:, 2]) * 100
    h = np.minimum(hl, hr)
    W = P[np.arange(len(P)), np.where(hl < hr, 20, 21)]
    d = ((W - mid) * fwd).sum(1) * 100
    lvl = np.abs(P[:, 7, 2] - P[:, 8, 2]) * 100
    knee = 0.5 * (_flex(P, 1, 4, 7) + _flex(P, 2, 5, 8))
    up = P[:, 12] - P[:, 0]
    lean = np.degrees(np.arctan2((up * fwd).sum(1), up[:, 2]))
    ph = (P[:, 0, 2] - mid[:, 2]) * 100
    out, last = [], -100
    for t in range(1, len(h) - 1):
        if h[t] <= h[t - 1] and h[t] < h[t + 1] and h[t] < 75 and d[t] > 10 and lvl[t] < 6 and t - last >= 10:
            if h[max(0, t - 20):t].max() - h[t] < 5 or h[t:t + 20].max() - h[t] < 5:
                continue
            last = t
            out.append(dict(frame=int(t * st), h=round(float(h[t]), 1), d=round(float(d[t]), 1), knee=round(float(knee[t]), 1),
                            lean=round(float(lean[t]), 1), pelvis_h=round(float(ph[t]), 1)))
    return out


def _clip_low_reaches(job):
    corpus, source, clip_id = job
    import torch
    torch.set_num_threads(1)
    z = _clip(corpus, source, clip_id)
    st = max(1, int(round(float(z["fps"]) / 10)))       # ~10 Hz
    go, bp = z["global_orient"][::st], z["body_pose"][::st]
    if len(go) < 10:
        return []
    P = _joints(_fk_cached(), go, bp).astype(np.float64)
    return _low_reaches(P, st)


@functools.lru_cache(maxsize=1)
def _fk_cached():
    return _fk()


def low_reach_events(corpus: str, source: str, exclude=frozenset(), workers: int = 2) -> list[dict]:
    """the low reaches of every clip of a corpus source (AMASS: a seeded sample of AMASS_CLIPS clips), in clip order."""
    from concurrent.futures import ProcessPoolExecutor
    clips = _corpus_clips(corpus, source)
    if source == "amass" and len(clips) > AMASS_CLIPS:
        clips = [clips[i] for i in sorted(np.random.default_rng(0).choice(len(clips), AMASS_CLIPS, replace=False))]
    if source == "parahome":
        clips = [c for c in clips if c not in exclude]
    with ProcessPoolExecutor(workers) as ex:
        found = ex.map(_clip_low_reaches, [(corpus, source, c) for c in clips], chunksize=16)
        return [dict(ds=source, clip=c, **e) for c, evs in zip(clips, found) for e in evs]


def low_reach_census(corpus: str, events: list[dict]) -> dict:
    """the body pose of every low reach, its lower hand and its measures, with the spine curl (pelvis -> spine3 ->
    neck angle) and the neutral body's leg length."""
    fk = _fk()
    GO, BP, HAND = [], [], []
    by_clip = {}
    for e in events:
        by_clip.setdefault((e["ds"], e["clip"]), []).append(e)
    for (ds, clip), evs in by_clip.items():
        z = _clip(corpus, ds, clip)
        t = np.array([e["frame"] for e in evs])
        go = np.asarray(z["global_orient"], np.float32)[t]
        bp = np.asarray(z["body_pose"], np.float32)[t].reshape(len(t), -1)
        Pj = _joints(fk, go, bp)
        HAND += list(np.where(Pj[:, 20, 2] < Pj[:, 21, 2], "L", "R"))
        GO.append(go)
        BP.append(bp)
    col = lambda k: np.asarray([e[k] for e in events], np.float32)  # noqa: E731
    out = dict(go_z=np.concatenate(GO), body_pose=np.concatenate(BP), hand=np.asarray(HAND),
               ds=np.asarray([e["ds"] for e in events]), clip=np.asarray([e["clip"] for e in events]),
               frame=np.asarray([e["frame"] for e in events], np.int32), h=col("h"), d=col("d"), knee=col("knee"),
               lean=col("lean"), pelvis_h=col("pelvis_h"))
    P = _joints(fk, out["go_z"], out["body_pose"]).astype(np.float64)
    lft = P[:, 1] - P[:, 2]
    lft[:, 2] = 0
    lft /= np.linalg.norm(lft, axis=1, keepdims=True)
    fwd = np.cross(lft, [0., 0., 1.])
    a, b = P[:, 6] - P[:, 0], P[:, 12] - P[:, 6]
    out["ahead"] = (((P[:, 0] - 0.5 * (P[:, 7] + P[:, 8])) * fwd).sum(1) * 100).astype(np.float32)
    out["curl"] = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1))
                             ).astype(np.float32)
    N = _joints(fk, np.zeros((1, 3)), np.zeros((1, 63)))[0]
    out["neutral_leg_cm"] = np.float32(0.5 * (np.linalg.norm(N[1] - N[4]) + np.linalg.norm(N[4] - N[7])
                                              + np.linalg.norm(N[2] - N[5]) + np.linalg.norm(N[5] - N[8])) * 100)
    return out


def free_arm_census(census: dict) -> dict:
    """the arm without a task in the low reaches: one-handed events (the free wrist not at the reaching hand's height
    within 10 cm and 70 cm of it while ahead of its shoulder) outside OMOMO, whose object lifts hold the object with both
    hands. Per event: the free arm's collar / shoulder (heading frame) / elbow / wrist rotations mirrored to a left arm,
    the free wrist relative to its shoulder (q), trunk pitch and knee flexion; event weights v give every dataset the same
    mass in each 10 cm band of hand height, with Scott's-rule kernel bandwidths."""
    from scipy.spatial.transform import Rotation as R
    hand, ds = census["hand"], census["ds"]
    h, knee = census["h"].astype(float), census["knee"].astype(float)
    J = _joints(_fk(), census["go_z"], census["body_pose"].reshape(-1, 21, 3))
    idx = np.arange(len(J))
    aw, fw = np.where(hand == "L", 20, 21), np.where(hand == "L", 21, 20)
    fs = fw - 4
    up = np.array([0, 0, 1.])
    tr = J[:, 12] - J[:, 0]
    pitch = np.degrees(np.arccos(np.clip((tr @ up) / np.linalg.norm(tr, axis=1), -1, 1)))
    lat = J[:, 16] - J[:, 17]
    lat = lat - (lat @ up)[:, None] * up
    lat /= np.linalg.norm(lat, axis=1, keepdims=True)
    fwd = np.cross(lat, up)
    rel = J[idx, fw] - J[idx, fs]
    ah = (J[idx, aw] - J[:, 7:9].mean(1)) @ up
    fh = (J[idx, fw] - J[:, 7:9].mean(1)) @ up
    two = (np.abs(fh - ah) < 0.10) & (np.linalg.norm(J[idx, fw] - J[idx, aw], axis=1) < 0.70) & ((rel * fwd).sum(1) > 0.05)
    keep = (~two) & (ds != "omomo") & (h >= 0)

    go_z = census["go_z"].astype(np.float64)
    bp = census["body_pose"].astype(np.float64).reshape(-1, 21, 3)
    Rm = lambda v: R.from_rotvec(v).as_matrix()  # noqa: E731
    G3 = (R.from_euler("x", 90, degrees=True).inv() * R.from_rotvec(go_z)).as_matrix() @ Rm(bp[:, 2]) @ Rm(bp[:, 5]) @ Rm(bp[:, 8])
    lat3 = G3[:, :, 0].copy()
    lat3[:, 1] = 0
    lat3 /= np.linalg.norm(lat3, axis=1, keepdims=True)
    Yinv = R.from_euler("y", np.pi / 2 - np.arctan2(lat3[:, 0], lat3[:, 2])).as_matrix()   # the shoulder line to +x
    freeL = hand == "R"
    arm = np.where(freeL[:, None], np.array([12, 15, 17, 19])[None], np.array([13, 16, 18, 20])[None])
    Lc, Ls, Le, Lw = [Rm(bp[idx, arm[:, i]]) for i in range(4)]
    Gs = Yinv @ (G3 @ Lc @ Ls)
    M = np.diag([-1., 1., 1.])
    mir = lambda A: np.where(freeL[:, None, None], A, M @ A @ M)  # noqa: E731
    Qc, Qs, Qe, Qw = [R.from_matrix(mir(A)).as_quat() for A in (Lc, Gs, Le, Lw)]

    band = np.floor(h / 10.).astype(int)
    v = np.zeros(len(h))
    for b in np.unique(band[keep]):
        for d in np.unique(ds[keep & (band == b)]):
            m = keep & (band == b) & (ds == d)
            v[m] = 1. / m.sum()
    v /= v.sum()
    neff = 1. / (v[keep] ** 2).sum()
    sp = np.sqrt((v * (pitch - (v * pitch).sum()) ** 2).sum()) * neff ** (-1. / 6)
    sk = np.sqrt((v * (knee - (v * knee).sum()) ** 2).sum()) * neff ** (-1. / 6)
    q = np.stack([(rel * lat).sum(1) * np.where(freeL, 1., -1.), rel @ up, (rel * fwd).sum(1)], 1)
    sq = float(np.sqrt((v[:, None] * (q - (v[:, None] * q).sum(0)) ** 2).sum(0).mean()) * neff ** (-1. / 9))
    return dict(q=q[keep].astype(np.float32), bandwidth_q=np.array(sq), collar=Qc[keep].astype(np.float32),
                shoulder=Qs[keep].astype(np.float32), elbow=Qe[keep].astype(np.float32), wrist=Qw[keep].astype(np.float32),
                pitch=pitch[keep].astype(np.float32), knee=knee[keep].astype(np.float32), v=v[keep].astype(np.float64),
                ds=ds[keep], bandwidth=np.array([sp, sk]))
