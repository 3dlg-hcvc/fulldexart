"""Training arrays of the pose prior (<prior_training_data>/pose/), from the corpus clips the priors train on.

Per clip (corpus.training_clips):
  frames  the clip's valid frames kept by its QC `keep` mask, at 10 Hz (30 Hz frames are redundant for a static density)
  state   pelvis height, root tilt and the 21 local joint rotations (fulldexart.priors.models.state) after the
          limb-twist canonicalisation (fulldexart.priors.models.canon; hinge tolerance 10 deg, forearm twist split)
  ctx     body proportions from the landmarks: stature and 7 segment lengths relative to it (upper arm, forearm, thigh,
          shin, shoulder width, hip width, torso)
  wrist   the wrist block trains on the clip when its group's wrists are trusted and, in groups judged per clip, its wrists
          are neither static nor jittery (wrist / elbow jitter ratio above the 95th percentile of the trusted groups)
  weight  balanced sampling weight: group mass ~ sqrt(hours), subject mass within the group ~ sqrt(hours), uniform per
          frame, stationary frames x0.3
Writes {train,val,test}.npz, clips.parquet (one row per clip) and meta.json (reference rotations, chart standardisation
and body-proportion statistics of the train split).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fulldexart.priors.data.tiers import WRIST_CLIP_FILTERED
from fulldexart.priors.models.smplx_body import LM
from fulldexart.priors.models.format import load_clip
from fulldexart.priors.models.canon import canonicalize
from fulldexart.priors.models.state import BLOCK_DIMS, BLOCKS, MAX_DIM, STATE_VERSION, Charts, chordal_mean_quat, frames_to_state

from . import corpus

HZ = 10.0
STRIDE = int(round(30 / HZ))          # 30 Hz clips -> 10 Hz frames
CANON_TOL = 10.0                      # hinge tolerance (deg) of the limb-twist canonicalisation
CTX_NAMES = ["stature", "upper_arm", "forearm", "thigh", "shin", "shoulder_w", "hip_w", "torso"]
SPLITS = ("train", "val", "test")


def proportions(L):
    """stature (90th percentile of the head-top height) and 7 segment lengths / stature (medians over the frames)."""
    g = lambda a, b: np.median(np.linalg.norm(L[:, LM[a]] - L[:, LM[b]], axis=-1))  # noqa: E731
    stat = float(np.percentile(L[:, LM["head_top"], 2], 90))
    segs = [0.5 * (g("l_shoulder", "l_elbow") + g("r_shoulder", "r_elbow")), 0.5 * (g("l_elbow", "l_wrist") + g("r_elbow", "r_wrist")),
            0.5 * (g("l_hip", "l_knee") + g("r_hip", "r_knee")), 0.5 * (g("l_knee", "l_ankle") + g("r_knee", "r_ankle")),
            g("l_shoulder", "r_shoulder"), g("l_hip", "r_hip"), g("pelvis", "neck")]
    return np.array([stat] + [s / max(stat, 1e-3) for s in segs], np.float32)


def wrist_stats(bp):
    """static (wrist angle std < 1 deg) and jitter ratio (wrist / elbow mean angular 2nd difference)."""
    from scipy.spatial.transform import Rotation as R
    def hf(a):  # noqa: E306
        r = R.from_rotvec(a); d1 = (r[1:] * r[:-1].inv()).as_rotvec()
        return np.degrees(np.linalg.norm(d1[1:] - d1[:-1], axis=1)).mean() if len(d1) > 2 else 0.0
    st, jr = [], []
    for w, e in ((19, 17), (20, 18)):
        st.append(np.degrees(np.linalg.norm(bp[:, w], axis=1)).std() < 1.0)
        jr.append(hf(bp[:, w]) / max(hf(bp[:, e]), 1e-6))
    return bool(any(st)), float(max(jr))


def clip_frames(clip, qc):
    """the pose-prior frames of one clip (clip file, QC mask file); None when the clip is unreadable or keeps no frame."""
    try:
        d = load_clip(clip)
    except Exception:  # noqa: BLE001
        return None
    T = len(d["transl"])
    keep = d["valid"].astype(bool)
    if os.path.exists(qc):
        with np.load(qc) as z:
            if len(z["keep"]) == T:
                keep &= z["keep"]
    L = d["landmarks"]
    bp = d["body_pose"].reshape(T, 21, 3)
    static, jr = wrist_stats(bp[keep] if keep.sum() > 10 else bp)
    idx = np.nonzero(keep)[0][::STRIDE]
    if len(idx) == 0:
        return None
    rot, _ = canonicalize(bp[idx], tol=CANON_TOL, pronation=True)
    s = frames_to_state(d["global_orient"][idx], rot, L[idx, 0, 2])
    speed = np.linalg.norm(np.gradient(L, 1 / 30.0, axis=0), axis=-1).mean(1)[idx]
    return {"root_h": s["root_h"], "root_tilt": s["root_tilt"], "rot": s["rot"], "ctx": proportions(L[keep] if keep.any() else L),
            "static_wrist": static, "wrist_jitter": jr, "stationary": speed < 0.10, "n": len(idx)}


def _clip_frames(job):
    return clip_frames(*job)


def build(out, root, splits=None, workers=16):
    """the pose-prior arrays of the corpus at `root` -> `out` (splits: see corpus.training_clips)."""
    sel = corpus.training_clips(root, splits)
    jobs = [(corpus.clip_file(root, s, c), corpus.qc_file(root, s, c)) for s, c in zip(sel.source, sel.clip_id)]
    print(f"{len(jobs)} clips", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        found = list(ex.map(_clip_frames, jobs, chunksize=32))
    res, rows = [], []
    for m, r in zip(sel.itertuples(index=False), found):
        if r is None:
            continue
        res.append(r)
        rows.append(dict(uid=m.uid, group=m.group, subject=str(m.subject), split=m.split, wrist_trusted=bool(m.wrist_trusted),
                         static_wrist=r["static_wrist"], wrist_jitter=r["wrist_jitter"], n=r["n"]))
    meta_df = pd.DataFrame(rows)
    # clip-level wrist filter: p95 jitter of the clips of trusted groups
    ref = meta_df[meta_df.wrist_trusted & ~meta_df.group.isin(WRIST_CLIP_FILTERED)]
    jthr = float(np.percentile(ref.wrist_jitter, 95)) if len(ref) else np.inf
    filt = meta_df.group.isin(WRIST_CLIP_FILTERED) & (meta_df.static_wrist | (meta_df.wrist_jitter > jthr))
    meta_df["wrist_ok"] = meta_df.wrist_trusted & ~filt
    os.makedirs(out, exist_ok=True)
    groups = sorted(meta_df.group.unique())
    # reference rotations + standardisation from the train split
    tr = [r for r, m in zip(res, rows) if m["split"] == "train"]
    rot_tr = np.concatenate([r["rot"] for r in tr])
    sub = rot_tr[np.random.default_rng(0).choice(len(rot_tr), min(len(rot_tr), 200000), replace=False)]
    ref_q = np.stack([chordal_mean_quat(sub[:, j]) for j in range(21)])
    import torch
    ch = Charts(ref_q, np.zeros((len(BLOCKS), MAX_DIM)), np.ones((len(BLOCKS), MAX_DIM)))
    with torch.no_grad():
        tok, _ = ch.to_tokens(torch.as_tensor(np.concatenate([r["root_h"] for r in tr]))[:len(sub)],
                              torch.as_tensor(np.concatenate([r["root_tilt"] for r in tr]))[:len(sub)], torch.as_tensor(sub))
    mu = tok.mean(0).numpy(); sd = tok.std(0).numpy()
    for i, d in enumerate(BLOCK_DIMS):
        mu[i, d:], sd[i, d:] = 0.0, 1.0
    sd = np.maximum(sd, 1e-3)
    ctx_all = np.stack([r["ctx"] for r in tr])
    meta = {"tier": "C", "hz": HZ, "state_version": STATE_VERSION, "canon": True, "canon_tol": CANON_TOL, "canon_pronation": True,
            "groups": groups, "ctx_names": CTX_NAMES, "ref_q": ref_q.tolist(), "chart_mu": mu.tolist(), "chart_sd": sd.tolist(),
            "ctx_mu": ctx_all.mean(0).tolist(), "ctx_sd": (ctx_all.std(0) + 1e-6).tolist(), "wrist_jitter_thr": jthr,
            "n_clips": {s: int((meta_df.split == s).sum()) for s in SPLITS}}
    wrist_ok = meta_df.set_index("uid").wrist_ok
    for split in SPLITS:
        rs = [(r, m) for r, m in zip(res, rows) if m["split"] == split]
        if not rs:
            continue
        # balanced weights
        md = pd.DataFrame([m for _, m in rs]); md["h"] = md.n / HZ / 3600
        gH = md.groupby("group").h.sum(); sH = md.groupby(["group", "subject"]).h.sum()
        gmass = np.sqrt(gH) / np.sqrt(gH).sum()
        w_list = []
        for (r, m) in rs:
            smass_in_g = np.sqrt(sH.loc[(m["group"], m["subject"])]) / np.sqrt(sH.loc[m["group"]]).sum()
            w = gmass[m["group"]] * smass_in_g / (m["n"] * 1.0)
            ww = np.full(m["n"], w, np.float64); ww[r["stationary"]] *= 0.3
            w_list.append(ww)
        w = np.concatenate(w_list); w /= w.sum()
        np.savez(os.path.join(out, f"{split}.npz"),
                 root_h=np.concatenate([r["root_h"] for r, _ in rs]), root_tilt=np.concatenate([r["root_tilt"] for r, _ in rs]),
                 rot=np.concatenate([r["rot"] for r, _ in rs]),
                 ctx=np.concatenate([np.repeat(r["ctx"][None], r["n"], 0) for r, _ in rs]),
                 wrist_ok=np.concatenate([np.full(r["n"], bool(wrist_ok[m["uid"]])) for r, m in rs]),
                 group=np.concatenate([np.full(r["n"], groups.index(m["group"]), np.int16) for r, m in rs]),
                 clip=np.concatenate([np.full(r["n"], i, np.int32) for i, (r, _) in enumerate(rs)]),
                 weight=w.astype(np.float64), uids=np.array([m["uid"] for _, m in rs]))
        print(f"{split}: {len(rs)} clips, {len(w)} frames, wrist_ok {np.mean([bool(wrist_ok[m['uid']]) for _, m in rs]):.2f}", flush=True)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=1))
    meta_df.to_parquet(os.path.join(out, "clips.parquet"), index=False)
    print("wrote", out, "| wrist jitter threshold", round(jthr, 2), flush=True)
