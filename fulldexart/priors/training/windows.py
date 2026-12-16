"""Training windows of the motion arrays (scripts/build_prior_training_data.py, motion/ and motion_behaviour/).

A window is up to N+1 frames of one run at a stride s (dt = s/30 s); runs are drawn by their balanced sampling mass and
mirrored left / right with a given probability, except clips whose orientation the split fixes.
"""
import json
from pathlib import Path

import numpy as np
import torch

from fulldexart.priors.models.motion import STRIDES, mirror_world
from fulldexart.priors.models.state import mirror_rot, mirror_tilt


def load_split(path, device):
    """The arrays of one split (.npz) as tensors on the device."""
    z = np.load(path)
    t = lambda k, dt=torch.float32: torch.as_tensor(z[k], dtype=dt, device=device)  # noqa: E731
    return {"root_h": t("root_h"), "root_tilt": t("root_tilt"), "rot": t("rot"), "heading": t("heading"), "pos": t("pos"),
            "run_start": t("run_start", torch.long), "run_len": t("run_len", torch.long), "run_clip": t("run_clip", torch.long),
            "run_mass": t("run_mass", torch.float64), "ctx": t("ctx"), "wrist_ok": t("wrist_ok", torch.bool), "group": t("group", torch.long)} | \
        ({"mirror_mode": t("mirror_mode", torch.long)} if "mirror_mode" in z.files else {})


def mirror_mask(D, w, p, gen):
    """Mirror each window with probability p, except clips whose orientation is fixed (mirror_mode 1: always mirrored, 2:
    never; the behaviour split trains on one version of such a take)."""
    m = torch.rand(w["clip"].shape[0], device=w["clip"].device, generator=gen) < p
    if "mirror_mode" in D:
        mm = D["mirror_mode"][w["clip"]]
        m = torch.where(mm == 1, torch.ones_like(m), torch.where(mm == 2, torch.zeros_like(m), m))
    return m


def sample_windows(D, B, N, gen, strides=None, n_fixed=None, target=None):
    """-> dict of index tensors: idx (B,N+1) frame indices (clamped past the window end), n (B,) valid frames, stride (B,),
    clip (B,), run (B,), rstart (B,) the window's start in its run, and the target-frame fields tgt_on (B,) (always off),
    tgt_idx (B,), tgt_steps (B,)."""
    dev = D["rot"].device
    r = torch.multinomial(D["run_mass"].float(), B, replacement=True, generator=gen)
    L = D["run_len"][r]
    st = torch.as_tensor(STRIDES if strides is None else strides, device=dev)
    s = st[torch.randint(len(st), (B,), device=dev, generator=gen)]
    s = torch.minimum(s, L - 1)
    avail = (L - 1) // s + 1
    n = torch.clamp(avail, max=N + 1)
    if n_fixed is not None:
        n = torch.clamp(n, max=n_fixed)
    on = torch.rand(B, device=dev, generator=gen) < 0.0 if target is None else torch.full((B,), bool(target), device=dev)
    u = torch.rand(B, device=dev, generator=gen)
    n_t = 2 + (u * (n - 1).float()).long().clamp(max=(n - 2).clamp_min(0))          # uniform in [2, n]
    n = torch.where(on, n_t, n)
    ext = torch.clamp(avail - n, min=0, max=2 * N)
    g = n - 1 + (torch.rand(B, device=dev, generator=gen) * (ext + 1).float()).long().clamp(max=ext)
    g = torch.where(on, g, n - 1)
    span = torch.maximum(n - 1, g) * s
    start = D["run_start"][r] + (torch.rand(B, device=dev, generator=gen) * (L - span).float()).long().clamp(max=L - span - 1)
    k = torch.arange(N + 1, device=dev)[None]
    idx = start[:, None] + torch.minimum(k, (n - 1)[:, None]) * s[:, None]
    return {"idx": idx, "n": n, "stride": s, "clip": D["run_clip"][r], "tgt_on": on, "tgt_idx": start + g * s, "tgt_steps": g,
            "run": r, "rstart": start - D["run_start"][r]}


def load_text(path, split, device):
    """Text data of one split: sentence embeddings (N,4096) on the device, the mirror map, clip texts, and the segment
    table grouped by run."""
    d = Path(path)
    z = np.load(d / f"{split}.npz")
    segs = {}
    for r, a_, b_, t, c, m in zip(z["seg_run"], z["seg_start"], z["seg_end"], z["seg_text"], z["seg_chain"], z["seg_mid"]):
        segs.setdefault(int(r), []).append((int(a_), int(b_), int(t), bool(c), int(m)))
    return {"emb": torch.as_tensor(np.load(d / "emb_llm2vec.npy").astype(np.float32), device=device),
            "mirror": torch.as_tensor(np.load(d / "mirror.npy"), device=device),
            "clip_text": torch.as_tensor(z["clip_text"], device=device), "segs": segs,
            "texts": json.loads((d / "texts.json").read_text(encoding="utf-8"))}


def window_text(TX, w, mirror=None, gen=None, chains=False, p_drop=0.0):
    """Text of each window -> (embedding (B,4096), has (B,) bool). The clip's sentence or, for segment-annotated runs, the
    action segment containing the window's centre, or (chains) a two-action text whose transition the window spans; for
    clips that have both, one of the two with probability 1/2. Mirrored windows get the mirrored text; dropped with
    probability p_drop (classifier-free)."""
    B = w["clip"].shape[0]
    dev = w["clip"].device
    tid = TX["clip_text"][w["clip"]].clone()
    span = (w["n"] - 1) * w["stride"]
    for b in torch.nonzero(torch.as_tensor([int(r) in TX["segs"] for r in w["run"].tolist()], device=dev))[:, 0].tolist():
        w0 = int(w["rstart"][b]); w1 = w0 + int(span[b]); c = (w0 + w1) // 2
        single = [t for a_, b_, t, ch, m in TX["segs"][int(w["run"][b])] if not ch and a_ <= c < b_]
        chain = [t for a_, b_, t, ch, m in TX["segs"][int(w["run"][b])] if ch and a_ <= w0 and w1 <= b_ and w0 + 10 <= m <= w1 - 10]
        cand = (chain if chains and chain and (not single or torch.rand((), generator=gen, device=dev) < 0.5) else single)
        if int(tid[b]) >= 0:                                       # the clip also has a sentence: one or the other
            if cand and torch.rand((), generator=gen, device=dev) < 0.5:
                tid[b] = cand[int(torch.randint(len(cand), (), generator=gen, device=dev))]
            continue
        tid[b] = cand[int(torch.randint(len(cand), (), generator=gen, device=dev))] if cand else -1
    if mirror is not None:
        tid = torch.where(mirror & (tid >= 0), TX["mirror"][tid.clamp_min(0)], tid)
    has = tid >= 0
    if p_drop > 0:
        has &= torch.rand(B, device=dev, generator=gen) >= p_drop
    return TX["emb"][tid.clamp_min(0)], has


def gather(prior, D, w, mirror=None, noise=0.0):
    """Window tensors -> (tok, lj, pos, head, target dict), mirrored per window."""
    idx, ti = w["idx"], w["tgt_idx"]
    allidx = torch.cat([idx, ti[:, None]], 1)
    rh, tl, rot = D["root_h"][allidx], D["root_tilt"][allidx], D["rot"][allidx]
    pos, head = D["pos"][allidx], D["heading"][allidx]
    if mirror is not None:
        m = mirror
        rot = torch.where(m[:, None, None, None], mirror_rot(rot), rot)
        tl = torch.where(m[:, None, None], mirror_tilt(tl), tl)
        mp, mh = mirror_world(pos, head)
        pos = torch.where(m[:, None, None], mp, pos); head = torch.where(m[:, None], mh, head)
    tok, lj = prior.tokens(rh, tl, rot)
    if noise > 0:
        tok = tok + torch.randn_like(tok) * noise / prior.charts.sd
    tgt = {"tok": tok[:, -1], "pos": pos[:, -1], "head": head[:, -1], "steps": w["tgt_steps"], "on": w["tgt_on"]}
    return tok[:, :-1], lj[:, :-1], pos[:, :-1], head[:, :-1], tgt
