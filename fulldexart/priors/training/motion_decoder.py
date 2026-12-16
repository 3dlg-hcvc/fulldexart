"""Training of the motion prior decoder (fulldexart.priors.models.decoder.EEBridgePrior).

Windows of the motion arrays (up to N+1 frames of one run at a stride, no target frame). Each window prescribes quantities
drawn from its own frames by the training prior of tasks (draw_obs: wrists, feet, head, pelvis, full-body key
frames, text), and the frames are ordered as the sampler orders them for a drawn task (in-between, open end, forward,
random). The loss is the exact NLL of every frame given the frames before it in that order (nats per frame, per-block
means, untrusted wrists masked). Validation (fixed windows): forward orders at strides 1 / 4 / 15 / 30, dyadic orders at
strides 1 / 4, the pair density of frames 30 apart, and dyadic windows with dense / sparse / foot / all / three-point
observations. The checkpoint with the lowest mean of the stride-4 forward and stride-1 dyadic NLL is kept.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

from fulldexart.priors.models.fk import FK, orient
from fulldexart.priors.models.limb_chart import LIMBS
from fulldexart.priors.models.motion_bridge import BIG, dyadic_ranks
from fulldexart.priors.models.decoder import HEAD, LIMB_KEYS, EEBridgePrior, task_ranks
from .windows import gather, load_split, load_text, mirror_mask, sample_windows, window_text

KINDS = ("forward", "dyadic", "ends_random", "random")


def make_ranks(n, kind, N, dyad, gen):
    """n (B,) valid frames, kind (B,) index into KINDS -> rank (B,N+1) (BIG on padding), valid (B,N+1)."""
    B = n.shape[0]
    dev = n.device
    ar = torch.arange(N + 1, device=dev)[None].expand(B, -1)
    valid = ar < n[:, None]
    fwd = ar.clone()
    dy = dyad[n]                                                              # (B,N+1)
    key = torch.rand(B, N + 1, device=dev, generator=gen)
    key[:, 0] = -2.0
    last = (n - 1)[:, None]
    key_er = torch.where(ar == last, torch.full_like(key, -1.0), key)
    key = torch.where(valid, key, torch.full_like(key, 9.0))
    key_er = torch.where(valid, key_er, torch.full_like(key_er, 9.0))
    rnd = key.argsort(1).argsort(1)
    er = key_er.argsort(1).argsort(1)
    rank = torch.stack([fwd, dy, er, rnd], 0)[kind, torch.arange(B, device=dev)]
    return torch.where(valid, rank, torch.full_like(rank, BIG)), valid


TEXT = {}                   # id(split dict) -> its text data; "drop", "chains"
EE_MODES = ("mix", "none", "hands_dense", "hands_sparse", "feet_contact", "all_dense", "vr3")


def pattern_obs(prior, fk, tok, pos, head, valid, mode, gen, wrist_ok, stride, extra=None):
    """Validation observation patterns drawn from the window's own frames; mode (B,) index into EE_MODES.
    "mix" draws, per group, a frame pattern (off / dense / sparse every k in 3..10 frames / random frames at a rate of
    5..50 % / foot contacts, ankle slower than 0.2 m/s) and the sides:
        hands  off .35 dense .35 sparse .2 random .1; orientation with the position with p .7 (trusted wrists only)
        feet   off .5 dense .1 sparse .1 random .1 contact .2; orientation with p .5
        elbows / knees (only with their hand / foot)   off .8 dense .1 sparse .1
        head orientation   off .7 dense .15 sparse .15; head position at the same frames with p .6
        pelvis position + heading + height   off .5 dense .3 sparse .2; tilt at the same frames with p .3
    Fixed modes: hands_dense / hands_sparse (positions + orientations, the pelvis at those frames with p .5),
    feet_contact (+ the pelvis path), all_dense (everything, both sides), vr3 (head and both hands, position +
    orientation, every frame: three-point tracking)."""
    B, n = tok.shape[:2]
    dev = tok.device
    with torch.no_grad():
        h, tilt, rot = prior.charts.from_tokens(tok.reshape(B * n, *tok.shape[2:]))
        J, G = fk(orient(head.reshape(-1), tilt), rot, rotations=True)
        J = J.view(B, n, 22, 3) + torch.cat([pos, h.view(B, n, 1)], -1)[:, :, None]
        G = G.view(B, n, 22, 3, 3)
    ends = [LIMBS[L][0][3] for L in LIMB_KEYS]
    mids = [LIMBS[L][0][2] for L in LIMB_KEYS]
    ar = torch.arange(n, device=dev)[None]
    rnd = lambda *sh: torch.rand(*sh, device=dev, generator=gen)  # noqa: E731

    def draw(p):
        return torch.multinomial(torch.tensor(p, device=dev), B, replacement=True, generator=gen)

    def pattern(kind, contact=None):                                       # kind (B,) -> frames (B,n)
        k = torch.randint(3, 11, (B, 1), device=dev, generator=gen)
        off = (rnd(B, 1) * k).long()
        fr = (kind == 1)[:, None] | ((kind == 2)[:, None] & ((ar - off) % k == 0)) | \
            ((kind == 3)[:, None] & (rnd(B, n) < rnd(B, 1) * 0.45 + 0.05))
        if contact is not None:
            fr = fr | ((kind == 4)[:, None] & contact)
        return fr & valid

    def sides():
        both, one = rnd(B) < 0.5, torch.randint(0, 2, (B,), device=dev, generator=gen)
        return torch.stack([both | (one == 0), both | (one == 1)], -1)
    # foot contact: ankle speed below 0.2 m/s (per side)
    dt = (stride.float() / 30.0)[:, None, None]
    fa = J[:, :, ends[2:]]
    v = (fa[:, 1:] - fa[:, :-1]).norm(dim=-1) / dt
    sp = torch.minimum(torch.cat([v[:, :1], v], 1), torch.cat([v, v[:, -1:]], 1))
    contact = sp < 0.2                                                      # (B,n,2)
    mix = mode == 0
    sel = lambda m, x, y: torch.where(m, x, y)  # noqa: E731
    z = torch.zeros(B, dtype=torch.long, device=dev)
    vr = mode == 6
    hk = sel(mix, draw([0.35, 0.35, 0.2, 0.1]), sel(mode == 2, z + 1, sel(mode == 3, z + 2, sel((mode == 5) | vr, z + 1, z))))
    fkd = sel(mix, draw([0.5, 0.1, 0.1, 0.1, 0.2]), sel(mode == 4, z + 4, sel(mode == 5, z + 1, z)))
    mk = sel(mix, draw([0.8, 0.1, 0.1]), z)
    headk = sel(mix, draw([0.7, 0.15, 0.15]), sel((mode == 5) | vr, z + 1, z))
    pk = sel(mix, draw([0.5, 0.3, 0.2]), sel((mode == 4) | (mode == 5), z + 1, z))
    all_ = ((mode == 5) | vr)[:, None]
    hs, fs = sides() | all_, sides() | all_
    hand_fr, mid_fr, head_fr = pattern(hk), pattern(mk), pattern(headk)
    foot_fr = torch.stack([pattern(fkd, contact[..., 0]), pattern(fkd, contact[..., 1])], -1)
    end_on = torch.cat([hand_fr[..., None] & hs[:, None], foot_fr & fs[:, None]], -1)          # (B,n,4)
    hrot = sel(mix, rnd(B) < 0.7, torch.ones(B, dtype=torch.bool, device=dev)) & wrist_ok
    frot = sel(mix, rnd(B) < 0.5, torch.ones(B, dtype=torch.bool, device=dev))
    end_rot_on = end_on & torch.stack([hrot, hrot, frot, frot], -1)[:, None]
    mid_on = end_on & mid_fr[..., None] & (mk > 0)[:, None, None]
    pel_on = pattern(pk)
    hand_pel = ((mode == 2) | (mode == 3))[:, None] & (rnd(B, 1) < 0.5) & end_on[..., :2].any(-1)
    pel_on = pel_on | hand_pel
    tilt_on = pel_on & (sel(mix, rnd(B) < 0.3, mode == 5))[:, None]
    out = {"_ee": True, "end": J[:, :, ends], "end_on": end_on, "end_rot": G[:, :, ends], "end_rot_on": end_rot_on,
           "mid": J[:, :, mids], "mid_on": mid_on, "head_rot": G[:, :, HEAD], "head_rot_on": head_fr,
           "head_pos": J[:, :, HEAD], "head_pos_on": head_fr & sel(mix, rnd(B) < 0.6, (mode == 5) | vr)[:, None],
           "pelvis_xy": pos, "pelvis_h": h.view(B, n), "pelvis_head": head, "pelvis_on": pel_on,
           "pelvis_tilt": tilt.view(B, n, 2), "pelvis_tilt_on": tilt_on}
    if extra is not None:
        out.update(extra_obs(out, rot.view(B, n, 21, 3), pos, head, valid, mix, gen, **extra))
    return out


UPPER = [3, 6, 9, 12, 15, 13, 14, 16, 17, 18, 19, 20, 21]                  # spine, neck, head, collars, arms (22-joint ids)
LIMB_JOINTS = [[16, 18, 20], [17, 19, 21], [1, 4, 7], [2, 5, 8]]


def extra_obs(o, rot, pos, head, valid, mix, gen, w=None, TX=None, mirror=None, text_drop=0.15, chains=False):
    """Further observations of a pattern: joint rotations (p .25: an upper-body keyframe, one limb or 1-6 random joints, on
    dense, sparse or random frames); partial pelvis references (of the windows with pelvis references, .25 position
    only, .1 heading only, .1 height only); pelvis budgets (p .4 each: travel, m of horizontal path, and turn, rad of
    heading change, of the window as an episode, given as the actual value x f, f = 1 with p .3, else log-uniform in
    [1, 3]); the window's sentence (mirrored with the window), dropped with p text_drop."""
    B, n = pos.shape[:2]
    dev = pos.device
    rnd = lambda *sh: torch.rand(*sh, device=dev, generator=gen)  # noqa: E731
    ar = torch.arange(n, device=dev)[None]
    # joint rotations
    kind = torch.where(mix, torch.multinomial(torch.tensor([0.75, 0.1, 0.1, 0.05], device=dev), B, replacement=True, generator=gen),
                       torch.zeros(B, dtype=torch.long, device=dev))
    jmask = torch.zeros(B, 21, dtype=torch.bool, device=dev)
    jmask[kind == 1] |= torch.isin(torch.arange(1, 22, device=dev), torch.tensor(UPPER, device=dev))[None]
    limb = torch.randint(0, 4, (B,), device=dev, generator=gen)
    for k, js in enumerate(LIMB_JOINTS):
        sel_ = (kind == 2) & (limb == k)
        jmask[sel_] |= torch.isin(torch.arange(1, 22, device=dev), torch.tensor(js, device=dev))[None]
    nj = torch.randint(1, 7, (B,), device=dev, generator=gen)
    rk = torch.rand(B, 21, device=dev, generator=gen).argsort(-1).argsort(-1)
    jmask |= (kind == 3)[:, None] & (rk < nj[:, None])
    fk_ = torch.multinomial(torch.tensor([0.5, 0.3, 0.2], device=dev), B, replacement=True, generator=gen)
    k = torch.randint(3, 11, (B, 1), device=dev, generator=gen)
    off = (rnd(B, 1) * k).long()
    frames = ((fk_ == 0)[:, None] | ((fk_ == 1)[:, None] & ((ar - off) % k == 0)) | ((fk_ == 2)[:, None] & (rnd(B, n) < 0.3))) & valid
    out = {"rot": rot, "rot_on": frames[..., None] & jmask[:, None]}
    # partial pelvis: move part of the full references to a single part
    pel = o["pelvis_on"]
    u = rnd(B)[:, None]
    part = pel & mix[:, None]
    out["pelvis_xy_on"] = part & (u < 0.25)
    out["pelvis_head_on"] = part & (u >= 0.25) & (u < 0.35)
    out["pelvis_h_on"] = part & (u >= 0.35) & (u < 0.45)
    out["pelvis_on"] = pel & ~(part & (u < 0.45))
    # budgets over the valid frames
    vv = valid[:, 1:] & valid[:, :-1]
    act_t = ((pos[:, 1:] - pos[:, :-1]).norm(dim=-1) * vv).sum(1)
    dh = head[:, 1:] - head[:, :-1]
    act_h = (torch.atan2(torch.sin(dh), torch.cos(dh)).abs() * vv).sum(1)
    for key, act, floor in (("travel", act_t, 0.01), ("turn", act_h, 0.02)):
        f = torch.where(rnd(B) < 0.3, torch.ones_like(act), torch.exp(rnd(B) * np.log(3.0)))
        out["budget_" + key], out["budget_" + key + "_on"] = act * f + floor, mix & (rnd(B) < 0.4)
    # text
    if TX is not None and w is not None:
        emb, has = window_text(TX, w, mirror, gen, chains, text_drop)
        out["text"], out["text_on"] = emb, has
    return out


ROT_GROUPS = ([3, 6, 9], [12, 15], [13, 16, 18, 20], [14, 17, 19, 21], [1, 4, 7, 10], [2, 5, 8, 11])   # 22-joint ids


def draw_obs(prior, fk, tok, pos, head, valid, gen, wrist_ok, stride, extra=None, whole_p=0.0, sparse_p=0.0):
    """The training prior of tasks: one distribution over the observations of every controllable quantity, drawn from
    the window's own frames. The channels: hand / foot position and orientation (per side), elbow / knee (with its
    hand / foot), head orientation, head position, pelvis position / heading / height, pelvis tilt, and the local
    rotations of six joint groups (spine, neck + head, each arm, each leg).
    Per window a density s = u^2 (u uniform; s = 0 with p .15: unconstrained) makes every channel active with
    probability s (joint groups s / 2); left / right channels are tied (same activation and frames) with p .5, the
    three pelvis parts are one reference (observed by all frames) with p .5, an orientation takes its position's frames
    with p .5. An active channel's frames come from one family: all frames, random frames (rate log-uniform in
    [.03, .5]), every k frames (k in 2..15, random phase), one span (10-60 % of the window), or (feet) the contact
    frames (ankle slower than 0.2 m/s). Pelvis budgets with p .3 each, text as in extra_obs. Every pattern of
    pattern_obs / extra_obs is a special case; the task order then comes from decoder.task_ranks.
    whole_p: share of the constrained windows that also get full-body keyframes (every rotation, the full pelvis and its
    tilt on one more frame pattern); these frames are known frames, first in the task order (decoder.whole_frames).
    sparse_p: share of the windows that keep only sparse anchors: 1..9 random frames (not frame 0) of one target (both
    hands, one hand, both feet, the pelvis position, or the pelvis position + heading; hand / foot orientations with
    p .5), with the budgets and text as usual."""
    B, n = tok.shape[:2]
    dev = tok.device
    rnd = lambda *sh: torch.rand(*sh, device=dev, generator=gen)  # noqa: E731
    with torch.no_grad():
        h, tilt, rot = prior.charts.from_tokens(tok.reshape(B * n, *tok.shape[2:]))
        J, G = fk(orient(head.reshape(-1), tilt), rot, rotations=True)
        J = J.view(B, n, 22, 3) + torch.cat([pos, h.view(B, n, 1)], -1)[:, :, None]
        G = G.view(B, n, 22, 3, 3)
    ends = [LIMBS[L][0][3] for L in LIMB_KEYS]
    mids = [LIMBS[L][0][2] for L in LIMB_KEYS]
    ar = torch.arange(n, device=dev)[None]
    dt = (stride.float() / 30.0)[:, None, None]
    fa = J[:, :, ends[2:]]
    v = (fa[:, 1:] - fa[:, :-1]).norm(dim=-1) / dt
    contact = torch.minimum(torch.cat([v[:, :1], v], 1), torch.cat([v, v[:, -1:]], 1)) < 0.2       # (B,n,2)
    u = rnd(B)
    s = torch.where(rnd(B) < 0.15, torch.zeros_like(u), u * u)
    nv = valid.sum(1, keepdim=True).float()

    def frames(contact_=None):
        """(B,n) frames of one channel for every window."""
        fam = torch.randint(0, 5 if contact_ is not None else 4, (B, 1), device=dev, generator=gen)
        lo = torch.full_like(nv, 0.03)
        rate = torch.exp(torch.log(lo) + rnd(B, 1) * torch.log(0.5 / lo))
        k = torch.randint(2, 16, (B, 1), device=dev, generator=gen)
        ph = (rnd(B, 1) * k).long()
        st = (rnd(B, 1) * nv).long()
        ln = ((0.1 + 0.5 * rnd(B, 1)) * nv).long().clamp_min(1)
        f = (fam == 0) | ((fam == 1) & (rnd(B, n) < rate)) | ((fam == 2) & ((ar - ph) % k == 0)) | ((fam == 3) & (ar >= st) & (ar < st + ln))
        if contact_ is not None:
            f = f | ((fam == 4) & contact_)
        return f & valid

    def active(scale=1.0):
        return rnd(B) < s * scale

    def pair(contact_=None):
        """(B,n,2) frames of a left / right channel pair."""
        tie = rnd(B) < 0.5
        a0 = active(); a1 = torch.where(tie, a0, active())
        f0 = frames(None if contact_ is None else contact_[..., 0])
        f1 = torch.where(tie[:, None], f0, frames(None if contact_ is None else contact_[..., 1]))
        return torch.stack([f0 & a0[:, None], f1 & a1[:, None]], -1)
    hand, foot = pair(), pair(contact)
    end_on = torch.cat([hand, foot], -1)                                           # (B,n,4)

    def orientation(pos_on):
        own = pair() if pos_on.shape[-1] == 2 else None
        same = rnd(B) < 0.5
        return torch.where(same[:, None, None], pos_on & active()[:, None, None], own)
    hrot = orientation(hand) & wrist_ok[:, None, None]
    frot = orientation(foot)
    end_rot_on = torch.cat([hrot, frot], -1)
    mid_on = torch.cat([pair(), pair()], -1) & end_on
    head_rot_on = frames() & active()[:, None]
    head_pos_on = frames() & active()[:, None]
    full = rnd(B) < 0.5
    pel = frames() & active()[:, None]
    parts = [frames() & active()[:, None] for _ in range(3)]                       # xy, heading, height alone
    pelvis_on = pel & full[:, None]
    tilt_on = frames() & active()[:, None]
    rot_on = torch.zeros(B, n, 21, dtype=torch.bool, device=dev)
    for grp in ROT_GROUPS:
        fg = frames() & active(0.5)[:, None]
        for j in grp:
            rot_on[:, :, j - 1] |= fg
    if whole_p > 0:                                                                # full-body keyframes (known frames)
        kf = frames() & (rnd(B) < whole_p)[:, None] & (s > 0)[:, None]
        rot_on = rot_on | kf[..., None]
        pel, pelvis_on, tilt_on = pel | kf, pelvis_on | kf, tilt_on | kf
    if sparse_p > 0:                                                               # sparse anchors only
        sp = rnd(B) < sparse_p
        ch = torch.randint(0, 5, (B,), device=dev, generator=gen)                 # both hands, one hand, feet, xy, xy + heading
        kk = torch.randint(1, 10, (B, 1), device=dev, generator=gen)
        sc = torch.where(valid & (ar > 0), rnd(B, n), torch.full((B, n), 2.0, device=dev))
        fk_ = (sc.argsort(1).argsort(1) < kk) & valid & (ar > 0)                  # (B,n) k random frames
        clr = lambda m: m & ~sp.view(B, *([1] * (m.dim() - 1)))                   # noqa: E731
        end_on, end_rot_on, mid_on = clr(end_on), clr(end_rot_on), clr(mid_on)
        head_rot_on, head_pos_on, tilt_on, rot_on = clr(head_rot_on), clr(head_pos_on), clr(tilt_on), clr(rot_on)
        pel, pelvis_on = clr(pel), clr(pelvis_on)
        parts = [clr(x) for x in parts]
        side = torch.randint(0, 2, (B,), device=dev, generator=gen)
        two, one_, ft = sp & (ch == 0), sp & (ch == 1), sp & (ch == 2)
        end_on = end_on.clone()
        end_on[..., 0] |= fk_ & (two | (one_ & (side == 0)))[:, None]
        end_on[..., 1] |= fk_ & (two | (one_ & (side == 1)))[:, None]
        end_on[..., 2] |= fk_ & ft[:, None]
        end_on[..., 3] |= fk_ & ft[:, None]
        rot_too = (rnd(B) < 0.5) & sp
        add_rot = end_on & rot_too[:, None, None]
        add_rot[..., :2] &= wrist_ok[:, None, None]
        end_rot_on = end_rot_on | add_rot
        full = full & ~sp
        parts[0] = parts[0] | (fk_ & (sp & (ch >= 3))[:, None])
        parts[1] = parts[1] | (fk_ & (sp & (ch == 4))[:, None])
    out = {"_ee": True, "end": J[:, :, ends], "end_on": end_on, "end_rot": G[:, :, ends], "end_rot_on": end_rot_on,
           "mid": J[:, :, mids], "mid_on": mid_on, "head_rot": G[:, :, HEAD], "head_rot_on": head_rot_on,
           "head_pos": J[:, :, HEAD], "head_pos_on": head_pos_on, "pelvis_xy": pos, "pelvis_h": h.view(B, n), "pelvis_head": head,
           "pelvis_on": pelvis_on, "pelvis_tilt": tilt.view(B, n, 2), "pelvis_tilt_on": tilt_on,
           "rot": rot.view(B, n, 21, 3), "rot_on": rot_on,
           "pelvis_xy_on": parts[0] & ~full[:, None], "pelvis_head_on": parts[1] & ~full[:, None], "pelvis_h_on": parts[2] & ~full[:, None]}
    # pelvis budgets of the window as an episode, text
    vv = valid[:, 1:] & valid[:, :-1]
    act_t = ((pos[:, 1:] - pos[:, :-1]).norm(dim=-1) * vv).sum(1)
    dh = head[:, 1:] - head[:, :-1]
    act_h = (torch.atan2(torch.sin(dh), torch.cos(dh)).abs() * vv).sum(1)
    for key, act_, floor in (("travel", act_t, 0.01), ("turn", act_h, 0.02)):
        f = torch.where(rnd(B) < 0.3, torch.ones_like(act_), torch.exp(rnd(B) * np.log(3.0)))
        out["budget_" + key], out["budget_" + key + "_on"] = act_ * f + floor, rnd(B) < 0.3
    if extra is not None and extra.get("TX") is not None:
        emb, has = window_text(extra["TX"], extra["w"], extra["mirror"], gen, extra["chains"], extra["text_drop"])
        out["text"], out["text_on"] = emb, has
    return out


def task_nll(prior, D, w, mirror, noise, fk, gen, task_p):
    """The training loss: observations from the training prior of tasks (draw_obs), the task order derived from them
    (decoder.task_ranks, the sampler's own ordering), then the exact NLL of every frame (B,n,blocks) and its mask."""
    tok, lj, pos, head, _ = gather(prior, D, w, mirror, noise)
    ctx = D["ctx"][w["clip"]]
    B, n1 = tok.shape[:2]
    valid = torch.arange(n1, device=tok.device)[None] < w["n"][:, None]
    wok = D["wrist_ok"][w["clip"]]
    extra = {"w": w, "TX": TEXT.get(id(D)), "mirror": mirror, "text_drop": TEXT.get("drop", 0.15), "chains": TEXT.get("chains", False)}
    obs = draw_obs(prior, fk, tok, pos, head, valid, gen, wok, w["stride"], extra, 0.0, 0.0)
    mode = torch.multinomial(task_p, B, replacement=True, generator=gen)
    K = torch.randint(2, 9, (B,), device=tok.device, generator=gen)
    seen = prior.obs_frames(obs)    # the sampler's anchor-first order
    rank = task_ranks(mode, seen & valid, valid, K, gen, first=prior.whole_frames(obs) & valid)
    nll = prior.sequence_nll(tok, lj, pos, head, w["stride"], ctx, rank, valid, obs)
    mask = (valid & (rank > 0)).float()[..., None].expand(-1, -1, prior.nm_layout).clone()
    mask[..., prior.wrist_idx] *= wok[:, None, None].float()
    return nll, mask


def bridge_nll(prior, D, w, rank, valid, mirror=None, noise=0.0, obs_kind=None, fk=None, gen=None, sub=0):
    """The exact NLL of windows in a given frame order (validation), with the observation pattern obs_kind (EE_MODES
    index per window) or none. sub > 0: the network pass in sub-batches of `sub` windows (memory); the observations are
    drawn for the whole batch, so the numbers do not depend on it."""
    tok, lj, pos, head, _ = gather(prior, D, w, mirror, noise)
    ctx = D["ctx"][w["clip"]]
    wok = D["wrist_ok"][w["clip"]]
    obs = None
    if obs_kind is not None:
        extra = {"w": w, "TX": TEXT.get(id(D)), "mirror": mirror, "text_drop": TEXT.get("drop", 0.15), "chains": TEXT.get("chains", False)}
        obs = pattern_obs(prior, fk, tok, pos, head, valid, obs_kind, gen, wok, w["stride"], extra)
    B = tok.shape[0]
    if sub and B > sub:
        cut = lambda v, s: v[s] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v  # noqa: E731
        nll = torch.cat([prior.sequence_nll(tok[s], lj[s], pos[s], head[s], w["stride"][s], ctx[s], rank[s], valid[s],
                                            None if obs is None else {k: cut(v, s) for k, v in obs.items()})
                         for s in (slice(i, i + sub) for i in range(0, B, sub))])
    else:
        nll = prior.sequence_nll(tok, lj, pos, head, w["stride"], ctx, rank, valid, obs)
    mask = (valid & (rank > 0)).float()[..., None].expand(-1, -1, prior.nm_layout).clone()
    mask[..., prior.wrist_idx] *= wok[:, None, None].float()
    return nll, mask


VAL_SETS = {"f1": ((1,), "forward"), "f4": ((4,), "forward"), "f15": ((15,), "forward"), "f30": ((30,), "forward"),
            "d1": ((1,), "dyadic"), "d4": ((4,), "dyadic")}


def train(data, text, out, cfg, device, seed=0):
    """Train on the motion arrays in `data` (train.npz, val.npz, meta.json) and their text data `text` with the settings
    `cfg` (configs/training/motion_decoder.yaml); writes the best checkpoint to `out` (.pt) and returns its path (on the
    first process; None on the others)."""
    import lightning as Lg                                  # (the plan trainer imports this module without it)
    torch.manual_seed(seed)
    data, out = Path(data), Path(out)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    gpus, N, val_n = cfg["gpus"], cfg["N"], cfg["val_n"]
    rank = int(os.environ.get("LOCAL_RANK", 0))                 # this process's GPU (Lightning starts one process per GPU)
    dev = torch.device(f"cuda:{rank}") if gpus > 1 else torch.device(device)
    tr = load_split(data / "train.npz", dev)
    va = load_split(data / "val.npz", dev)
    out.parent.mkdir(parents=True, exist_ok=True)
    dyad = torch.full((N + 2, N + 1), BIG, dtype=torch.long, device=dev)
    for n in range(1, N + 2):
        dyad[n, :n] = dyadic_ranks(n, dev)
    g = torch.Generator(device=dev); g.manual_seed(1234)                 # fixed validation windows
    vwin = {}
    for k, (s, kind) in VAL_SETS.items():
        w = sample_windows(va, val_n, N, g, strides=s, n_fixed=33 if kind == "forward" else 61, target=False)
        kidx = torch.full((val_n,), KINDS.index(kind), device=dev)
        vwin[k] = (w, *make_ranks(w["n"], kidx, N, dyad, g))
    w2 = sample_windows(va, val_n, N, g, strides=(30,), n_fixed=2, target=False)
    vwin["k2"] = (w2, *make_ranks(w2["n"], torch.zeros(val_n, dtype=torch.long, device=dev), N, dyad, g))
    prior = EEBridgePrior(meta, width=cfg["width"], depth=cfg["depth"], dec_depth=cfg["dec_depth"], heads=cfg["heads"],
                          K=cfg["K"], dropout=cfg["dropout"], N=N).to(dev)
    TEXT[id(tr)], TEXT[id(va)] = load_text(text, "train", dev), load_text(text, "val", dev)
    TEXT["chains"] = True
    prior.fit_ee_scales(tr)
    fk = FK(dev).to(dev)
    for k, kind in (("d1_dense", 2), ("d1_sparse", 3), ("d1_feet", 4), ("d1_all", 5), ("d1_vr3", 6)):   # with observations
        w = sample_windows(va, val_n, N, g, strides=(1,), n_fixed=61, target=False)
        r_, v_ = make_ranks(w["n"], torch.full((val_n,), 1, device=dev), N, dyad, g)
        vwin[k] = (w, r_, v_, torch.full((val_n,), kind, device=dev))
    print(f"params {sum(p.numel() for p in prior.parameters()) / 1e6:.2f}M", flush=True)
    task_p = torch.tensor([float(x) for x in cfg["task_p"]], device=dev)
    args = {**cfg, "seed": seed}

    def step_loss(gen):
        w = sample_windows(tr, cfg["bs"], N, gen)
        m = mirror_mask(tr, w, cfg["mirror_p"], gen)
        nll, mask = task_nll(prior, tr, w, m, cfg["noise"], fk, gen, task_p)
        return (nll * mask).sum((0, 1)) / mask.sum((0, 1)).clamp_min(1)

    class Module(Lg.LightningModule):
        def __init__(self):
            super().__init__()
            self.prior = prior
            self.best = float("inf")
            self.gen = None

        def train_dataloader(self):
            return torch.utils.data.DataLoader(range(cfg["steps"] * 1000), batch_size=1000)      # step counter only

        def on_train_start(self):
            # one window stream per process
            self.gen = torch.Generator(device=dev); self.gen.manual_seed(seed * 100003 + 7919 * self.global_rank)

        def training_step(self, _, i):
            loss = step_loss(self.gen).sum()
            if i % 500 == 0:
                print(f"step {self.global_step}: train nll/frame {float(loss):.3f}", flush=True)
            return loss

        def on_train_batch_end(self, outputs, batch, i):
            step = int(self.global_step)
            if step % cfg["val_every"] == 0 or step == cfg["steps"]:
                self.evaluate(step)

        @torch.no_grad()
        def evaluate(self, step):
            vsub = max(16, int(256 * (96 / N) * (256 / cfg["width"])))       # network sub-batch for the memory
            self.prior.eval()
            val = {}
            for k, (w, rank_, valid, *ok) in vwin.items():
                pers = []
                gv = torch.Generator(device=dev); gv.manual_seed(5)
                for s in range(0, val_n, 256):
                    sl = slice(s, s + 256)
                    ws = {kk: v[sl] for kk, v in w.items()}
                    oks = ok[0][sl] if ok else torch.full((len(rank_[sl]),), EE_MODES.index("none"), dtype=torch.long, device=dev)
                    nll, mask = bridge_nll(self.prior, va, ws, rank_[sl], valid[sl], obs_kind=oks, fk=fk, gen=gv, sub=vsub)
                    pers.append(((nll * mask).sum((0, 1)), mask.sum((0, 1))))
                num = sum(p[0] for p in pers); den = sum(p[1] for p in pers).clamp_min(1)
                val[k] = float((num / den).sum())
            score = 0.5 * (val["f4"] + val["d1"])                          # the selection score
            print(f"step {step}: " + "  ".join(f"{k}={v:.2f}" for k, v in val.items()) + f"  select={score:.2f}", flush=True)
            if self.trainer.is_global_zero and score < self.best:
                torch.save({"state_dict": self.prior.state_dict(), "meta": meta, "args": args, "step": step, "val": score}, out)
            self.best = min(self.best, score)
            self.prior.train()

        def configure_optimizers(self):
            opt = torch.optim.AdamW(self.prior.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.03,
                                                      anneal_strategy="cos")
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

    trainer = Lg.Trainer(max_steps=cfg["steps"], accelerator="gpu", devices=gpus if gpus > 1 else [dev.index or 0],
                         strategy="ddp_find_unused_parameters_true" if gpus > 1 else "auto", logger=False,
                         enable_checkpointing=False, gradient_clip_val=1.0, enable_progress_bar=False)
    trainer.fit(Module())
    return out if rank == 0 else None
