"""Training arrays of the motion prior (<prior_training_data>/motion/), from the clips of the pose-prior arrays.

Same clips, split, wrist trust, body proportions and canonicalisation as the pose-prior arrays (whose meta.json also
provides the charts, so both priors measure a pose alike), with the frames kept at 30 Hz as contiguous runs: maximal
stretches of the clip's valid frames kept by its QC `keep_motion` mask (which also removes motion-only artifacts such as
skating and treadmill walking) of at least 0.5 s. Per frame: pelvis height, root tilt, 21 local rotations, heading (rad
about world z) and pelvis xy (m, relative to the run's first frame). Per run: clip index, start, length and sampling mass
(balanced as the pose-prior weights: group ~ sqrt(hours), subject ~ sqrt(hours), uniform in time). meta.json adds the
increment scales of every motion block at a set of lags (fulldexart.priors.models.motion).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fulldexart.priors.models.format import load_clip
from fulldexart.priors.models.canon import canonicalize
from fulldexart.priors.models.motion import LAGS, increment_scales
from fulldexart.priors.models.state import frames_to_state

from . import corpus
from .pose import CANON_TOL, SPLITS, proportions

FPS = 30.0
MIN_RUN = 0.5                         # shortest kept run (s)


def clip_runs(clip, qc, unfiltered=False):
    """the runs of one clip (clip file, QC mask file); unfiltered: every frame as one run, without the validity or QC
    mask (the benchmark's test takes, resplit.py). None when the clip is unreadable or keeps no run."""
    try:
        d = load_clip(clip)
    except Exception:  # noqa: BLE001
        return None
    T = len(d["transl"])
    keep = np.ones(T, bool) if unfiltered else d["valid"].astype(bool)
    if not unfiltered and os.path.exists(qc):
        with np.load(qc) as z:
            if len(z["keep_motion"]) == T:
                keep &= z["keep_motion"]
    # runs of consecutive kept frames
    e = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
    starts, ends = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
    ok = (ends - starts) >= (1 if unfiltered else int(round(MIN_RUN * 30)))
    starts, ends = starts[ok], ends[ok]
    if len(starts) == 0:
        return None
    L = d["landmarks"]
    bp = d["body_pose"].reshape(T, 21, 3)
    idx = np.concatenate([np.arange(s, t) for s, t in zip(starts, ends)])
    rot, _ = canonicalize(bp[idx], tol=CANON_TOL, pronation=True)
    s = frames_to_state(d["global_orient"][idx], rot, L[idx, 0, 2])
    pos = L[idx, 0, :2].astype(np.float64)
    lens = ends - starts
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for o, n in zip(off, lens):
        pos[o:o + n] -= pos[o]                     # float32-safe: relative to the run start
    head = np.unwrap(s["heading"].astype(np.float64))
    return {"root_h": s["root_h"], "root_tilt": s["root_tilt"], "rot": s["rot"].astype(np.float32),
            "heading": head.astype(np.float32), "pos": pos.astype(np.float32), "run_len": lens,
            "ctx": proportions(L[keep] if keep.any() else L), "n": len(idx)}


def _clip_runs(job):
    return clip_runs(*job)


def build(out, pose_dir, root, workers=16):
    """the motion-prior arrays of the clips of the pose-prior arrays in `pose_dir` (corpus at `root`) -> `out`."""
    with open(os.path.join(pose_dir, "meta.json"), encoding="utf-8") as f:
        smeta = json.load(f)
    clips = pd.read_parquet(os.path.join(pose_dir, "clips.parquet"))
    ids = [u.split(":", 1) for u in clips.uid]
    jobs = [(corpus.clip_file(root, s, c), corpus.qc_file(root, s, c)) for s, c in ids]
    print(f"{len(jobs)} clips", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        res = [(u, r) for u, r in zip(clips.uid, ex.map(_clip_runs, jobs, chunksize=32)) if r is not None]
    info = clips.set_index("uid")
    groups = smeta["groups"]
    os.makedirs(out, exist_ok=True)
    meta = {k: v for k, v in smeta.items() if k not in ("n_clips", "hz")}
    meta.update({"fps": FPS, "min_run": MIN_RUN, "qc_mask": "keep_motion"})
    for split in SPLITS:
        rs = [(u, r) for u, r in res if info.loc[u, "split"] == split]
        if not rs:
            continue
        md = pd.DataFrame([{"uid": u, "group": info.loc[u, "group"], "subject": info.loc[u, "subject"], "n": r["n"]} for u, r in rs])
        md["h"] = md.n / 30 / 3600
        gH = md.groupby("group").h.sum(); sH = md.groupby(["group", "subject"]).h.sum()
        gmass = np.sqrt(gH) / np.sqrt(gH).sum()
        run_clip, run_len, run_mass = [], [], []
        for ci, ((_, r), m) in enumerate(zip(rs, md.itertuples())):
            smass = np.sqrt(sH.loc[(m.group, m.subject)]) / np.sqrt(sH.loc[m.group]).sum()
            per_frame = gmass[m.group] * smass / m.n
            for n in r["run_len"]:
                run_clip.append(ci); run_len.append(n); run_mass.append(per_frame * n)
        run_len = np.array(run_len, np.int64)
        run_start = np.concatenate([[0], np.cumsum(run_len)[:-1]])
        mass = np.array(run_mass); mass /= mass.sum()
        np.savez(os.path.join(out, f"{split}.npz"),
                 root_h=np.concatenate([r["root_h"] for _, r in rs]), root_tilt=np.concatenate([r["root_tilt"] for _, r in rs]),
                 rot=np.concatenate([r["rot"] for _, r in rs]), heading=np.concatenate([r["heading"] for _, r in rs]),
                 pos=np.concatenate([r["pos"] for _, r in rs]),
                 run_start=run_start, run_len=run_len, run_clip=np.array(run_clip, np.int32), run_mass=mass,
                 ctx=np.stack([r["ctx"] for _, r in rs]),
                 wrist_ok=np.array([bool(info.loc[u, "wrist_ok"]) for u, _ in rs]),
                 group=np.array([groups.index(g) for g in md.group], np.int16), uids=np.array(md.uid.tolist()))
        print(f"{split}: {len(rs)} clips, {len(run_len)} runs, {run_len.sum()} frames ({run_len.sum() / 30 / 3600:.1f} h)", flush=True)
    # increment scales per block and lag (train split), for the temporal charts
    z = np.load(os.path.join(out, "train.npz"))
    meta["inc_scale"] = increment_scales(z, meta, LAGS).tolist()
    meta["lags"] = list(LAGS)
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=1))
    print("wrote", out, flush=True)
