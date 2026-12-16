"""Weak conditions on a window's plan: constraints on the plan's joint positions (pelvis, wrists, ankles) and the pelvis
heading that must hold on SOME frame of an interval (reach, heading_reach) or on EVERY frame of it (hold, stay inside /
outside a region, keep a facing direction, face a point), each with a tolerance.

The plan sampler steers its draws towards them (plan_model.ARLevel._weak_shape: the spline bases moved into the
conditions) and draws again the frames and windows that miss them (plan_model.HierPlan.sample); there is no hard
guarantee: check() measures what a draw satisfies.

Kinds (frames: an interval [a, b] of the window, inclusive; positions in metres, angles in radians):
    reach          some frame: |joint - pos| <= tol over the axes        ("the right hand at p between frames 40 and 55")
    hold           every frame: |joint - pos| <= tol                      ("keep the left hand on the counter at p")
    region_in      every frame: the joint inside an oriented box (2D: z unbounded) (+ tol outside allowed)
    region_out     every frame: the joint outside it (up to tol inside)   (a keep-out zone for one joint)
    heading        every frame: the facing direction within tol of a direction
    heading_reach  some frame: the facing direction within tol of a direction
    face           every frame: the facing direction within tol of the direction to a point (pos, xy)

Input form (world frame, frames of the segment; generation.generate_prefill's window key "weak", see parse()):
    {"type": "reach", "joint": "right_wrist", "frames": [40, 55], "pos": [x, y, z], "tol": 0.05}            # axes "xyz"
    {"type": "hold", "joint": "pelvis", "frames": [10, 30], "pos": [x, y, z], "tol": 0.1, "axes": "xy"}
    {"type": "region_in", "joint": "pelvis", "frames": [0, 60], "center": [x, y], "half": [hx, hy], "yaw": 0.0}
    {"type": "region_out", "joint": "right_wrist", "frames": [0, 60], "center": [x, y, z], "half": [hx, hy, hz]}
    {"type": "heading", "frames": [20, 50], "dir": [dx, dy], "tol": 0.2}
    {"type": "face", "frames": [20, 50], "pos": [x, y], "tol": 0.3}

Internal form: a dict of tensors (P,K) in the world frame (parse) or in the plan's window frame (to_frame: frame 0's pelvis
at the origin, heading 0): typ, joint (long), a, b (long frames), pos (P,K,3), half (P,K,3), yaw (P,K; regions: the box's
yaw; heading kinds: the target in the pelvis-heading convention, facing (sin h, -cos h)), tol (P,K), axes (P,K,3) bool,
valid (P,K) bool.
"""
from __future__ import annotations

import math

import torch

TYPES = ("reach", "hold", "region_in", "region_out", "heading", "heading_reach", "face")
NT = 8                                                                  # type slots (one spare)
JOINTS = ("pelvis", "left_wrist", "right_wrist", "left_ankle", "right_ankle")
NJ = 6                                                                  # joint slots (one spare)
ALIAS = {"lwrist": "left_wrist", "rwrist": "right_wrist", "lankle": "left_ankle", "rankle": "right_ankle",
         "left_hand": "left_wrist", "right_hand": "right_wrist", "left_foot": "left_ankle", "right_foot": "right_ankle", "root": "pelvis"}
EXISTS = (0, 5)                                                         # reach, heading_reach: some frame; the rest every frame
POS_T, REG_T, HEAD_T, FACE_T = (0, 1), (2, 3), (4, 5), (6,)             # TYPES indices: position, region, heading, face kinds
D = NT + NJ + 19 + 13 + 1
E = 19


def wrap(a):
    """Angles wrapped to [-pi, pi)."""
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def _tf(t, n):
    """Frames (...) -> (...,9) time features (as plan_model.ARLevel._tf)."""
    tf = t.float() / (n - 1)
    k = torch.arange(1, 5, device=t.device)
    return torch.cat([torch.sin(tf[..., None] * k * math.pi), torch.cos(tf[..., None] * k * math.pi), tf[..., None]], -1)


def empty(P, K, dev):
    """A token dict (P,K) of invalid conditions (padding)."""
    z = lambda *s: torch.zeros(P, K, *s, device=dev)  # noqa: E731
    return {"typ": torch.zeros(P, K, dtype=torch.long, device=dev), "joint": torch.zeros(P, K, dtype=torch.long, device=dev),
            "a": torch.zeros(P, K, dtype=torch.long, device=dev), "b": torch.zeros(P, K, dtype=torch.long, device=dev),
            "pos": z(3), "half": z(3), "yaw": z(), "tol": z(), "axes": torch.ones(P, K, 3, dtype=torch.bool, device=dev),
            "valid": torch.zeros(P, K, dtype=torch.bool, device=dev)}


# ------------------------------------------------------------------ trajectories and per-frame tests

def traj_raw(R, cond):
    """Raw plan values (P,T,C) (the plan levels' coordinates, plan_model.ARLevel; T frames) -> window-frame points
    (P,T,5,3) (pelvis, left / right wrist, left / right ankle; JOINTS order) and the pelvis heading (P,T)."""
    rb = cond["rb"]
    pel = rb["pel"][:, :1] + R[..., 0:3]
    ank = rb["ank"][:, :1] + R[..., 4:10].unflatten(-1, (2, 3))
    wr = rb["wr"][:, :1] + R[..., 16:22].unflatten(-1, (2, 3))
    return torch.cat([pel[:, :, None], wr, ank], 2), R[..., 3]


def _box_sd(p, wk):
    """Points (P,T,K,3) -> signed distance (P,T,K) to each token's box (pos centre, half extents, yaw; axes z off: 2D)
    and the points in the box's frame divided by its half extents (P,T,K,3)."""
    d = p - wk["pos"][:, None]
    cy, sy = torch.cos(wk["yaw"])[:, None], torch.sin(wk["yaw"])[:, None]
    loc = torch.stack([cy * d[..., 0] + sy * d[..., 1], -sy * d[..., 0] + cy * d[..., 1], d[..., 2]], -1)
    half = torch.where(wk["axes"], wk["half"], torch.full_like(wk["half"], 1e3))[:, None]
    q = loc.abs() - half
    return q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0), loc / half.clamp_min(1e-3)


def _joint_pts(pts, wk):
    """Points (P,T,5,3) -> each token's joint (P,T,K,3)."""
    P, T = pts.shape[:2]
    K = wk["joint"].shape[1]
    return pts.gather(2, wk["joint"].clamp_max(4)[:, None, :, None].expand(P, T, K, 3))   # (P,T,K,3)


def frame_violation(wk, pts, head):
    """Per window, frame and condition: how far the frame is from meeting the condition's per-frame test (P,T,K) (m or
    rad; <= 0 met).  pts (P,T,5,3) (JOINTS order), head (P,T) the pelvis heading, in the tokens' frame (e.g. traj_raw
    for window-frame tokens)."""
    p = _joint_pts(pts, wk)
    ax = wk["axes"].float()[:, None]
    tol = wk["tol"][:, None]
    d = ((p - wk["pos"][:, None]) * ax).norm(dim=-1)
    sd, _ = _box_sd(p, wk)
    dh = wrap(head[:, :, None] - wk["yaw"][:, None]).abs()
    pel = pts[:, :, 0]
    phi = torch.atan2(wk["pos"][:, None, :, 1] - pel[:, :, None, 1], wk["pos"][:, None, :, 0] - pel[:, :, None, 0])
    df = wrap(phi - (head[:, :, None] - math.pi / 2)).abs()                 # facing (sin h, -cos h) = angle h - pi / 2
    t = wk["typ"][:, None]
    v = torch.where(t <= 1, d, torch.where(t == 2, sd, torch.where(t == 3, -sd, torch.where(t == 6, df, dh))))
    return v - tol


def check(wk, pts, head, frames=None):
    """-> violation (P,K) (0: met; reach kinds: the closest frame's miss, the others: the worst frame's) and met (P,K)
    (invalid tokens: met).  frames (T,): the frames pts holds (default 0..T-1)."""
    P, T = head.shape
    fr = torch.arange(T, device=head.device) if frames is None else frames
    v = frame_violation(wk, pts, head).clamp_min(0)                         # (P,T,K)
    inside = (fr[None, :, None] >= wk["a"][:, None]) & (fr[None, :, None] <= wk["b"][:, None])
    ex = (wk["typ"] == EXISTS[0]) | (wk["typ"] == EXISTS[1])
    vmin = torch.where(inside, v, torch.full_like(v, 1e3)).amin(1)
    vmax = torch.where(inside, v, torch.zeros_like(v)).amax(1)
    viol = torch.where(ex, vmin, vmax)
    viol = torch.where(wk["valid"], viol, torch.zeros_like(viol))
    return viol, viol <= 1e-6


def plan_violation(wk, pl):
    """A decoded plan (plan_model.HierPlan.sample / decode: world pos (P,T,2), h, head, ank (P,T,2,3), wr) and world-frame
    tokens with the plan's frames -> summed violation (P,) and met (P,K)."""
    pts = torch.cat([torch.cat([pl["pos"], pl["h"].reshape(*pl["pos"].shape[:2], 1)], -1)[:, :, None], pl["wr"], pl["ank"]], 2)
    v, met = check(wk, pts, pl["head"])
    return v.sum(-1), met


# ------------------------------------------------------------------ conditions from their input form

def _axes(s):
    """Axes string ("xy", "xyz", ...; None: "xyz") -> [x, y, z] flags."""
    s = s or "xyz"
    return [c in s for c in "xyz"]


def parse(conds, dev):
    """Conditions in their input form (a list of dicts, world frame; module docstring) -> token dict (1,K) in the world
    frame with the given frames (to_frame converts it to a window)."""
    K = max(len(conds), 1)
    wk = empty(1, K, dev)
    for k, c in enumerate(conds):
        t = c["type"]
        if t not in TYPES:
            raise ValueError(f"weak condition type {t!r}: one of {TYPES}")
        ti = TYPES.index(t)
        jn = ALIAS.get(c.get("joint", "pelvis"), c.get("joint", "pelvis"))
        if jn not in JOINTS:
            raise ValueError(f"weak condition joint {jn!r}: one of {JOINTS}")
        if ti >= 4 and jn != "pelvis":
            raise ValueError(f"{t}: the pelvis heading (no joint)")
        fr = c["frames"]
        a, b = (int(fr), int(fr)) if isinstance(fr, (int, float)) else (int(fr[0]), int(fr[-1]))
        if b < a:
            raise ValueError(f"weak condition frames {fr}: [first, last]")
        wk["typ"][:, k], wk["joint"][:, k], wk["a"][:, k], wk["b"][:, k] = ti, JOINTS.index(jn), a, b
        wk["valid"][:, k] = True
        if ti in POS_T:
            p = list(c["pos"]) + [0.0] * (3 - len(c["pos"]))
            wk["pos"][:, k] = torch.tensor(p, dtype=torch.float32, device=dev)
            wk["tol"][:, k] = float(c.get("tol", 0.05))
            ax = _axes(c.get("axes", "xyz" if len(c["pos"]) == 3 else "xy"))
            wk["axes"][:, k] = torch.tensor(ax, device=dev)
        elif ti in REG_T:
            ctr = list(c["center"])
            hf = list(c["half"])
            is3 = len(hf) == 3 and hf[2] is not None
            wk["pos"][:, k] = torch.tensor(ctr + [0.0] * (3 - len(ctr)), dtype=torch.float32, device=dev)
            wk["half"][:, k] = torch.tensor([hf[0], hf[1], hf[2] if is3 else 0.0], dtype=torch.float32, device=dev)
            wk["yaw"][:, k] = float(c.get("yaw", 0.0))
            wk["tol"][:, k] = float(c.get("tol", 0.0))
            wk["axes"][:, k] = torch.tensor([True, True, is3], device=dev)
        elif ti in HEAD_T:
            dx, dy = c["dir"][:2]
            wk["yaw"][:, k] = math.atan2(dy, dx) + math.pi / 2              # facing (sin h, -cos h): h = angle + pi / 2
            wk["tol"][:, k] = float(c.get("tol", 0.2))
        else:
            p = list(c["pos"])[:2]
            wk["pos"][:, k] = torch.tensor(p + [0.0], dtype=torch.float32, device=dev)
            wk["tol"][:, k] = float(c.get("tol", 0.3))
            wk["axes"][:, k] = torch.tensor([True, True, False], device=dev)
    return wk


def parse_batch(lists, dev):
    """Per window a list of conditions in their input form (or None, or a token dict (1,K) in the world frame) -> one
    token dict (W,K) (world frame; windows with fewer padded with invalid tokens), or None when no window has any."""
    tok = lambda c: isinstance(c, dict) and "typ" in c  # noqa: E731
    if not any((tok(c) or bool(c)) for c in lists):
        return None
    K = max((c["typ"].shape[1] if tok(c) else len(c or [])) for c in lists)
    parts = [({k: v.to(dev) for k, v in c.items()} if tok(c) else parse(c, dev)) if (tok(c) or c) else empty(1, K, dev) for c in lists]
    out = {}
    for k in parts[0]:
        out[k] = torch.cat([torch.cat([p[k], empty(1, K - p[k].shape[1], dev)[k]], 1) if p[k].shape[1] < K else p[k] for p in parts], 0)
    return out


def window_tokens(wk, s0, n, starts=None):
    """Tokens (W,K) with segment frames -> those of the window [s0, s0 + n - 1] (frames shifted by s0): every-frame kinds
    clipped to it; a some-frame kind (reach, heading_reach) only in the window holding most of its interval (the first of
    them, so one that holds all of it; starts: every window's first frame; clipped)."""
    out = {k: v.clone() for k, v in wk.items()}
    a, b = wk["a"] - s0, wk["b"] - s0
    valid = wk["valid"] & (b >= 0) & (a <= n - 1)
    if starts is not None and len(starts) > 1:
        ovs = torch.stack([((wk["b"] - s).clamp(max=n - 1) - (wk["a"] - s).clamp(min=0) + 1).clamp_min(0) for s in starts], 0)
        mine = ovs.argmax(0) == list(starts).index(s0)
        ex = (wk["typ"] == EXISTS[0]) | (wk["typ"] == EXISTS[1])
        valid = valid & (~ex | mine)
    out["a"], out["b"], out["valid"] = a.clamp(0, n - 1), b.clamp(0, n - 1), valid
    return out


def to_frame(wk, frame, n=None):
    """World-frame tokens (P,K) -> the window frame (o (P,2), psi (P,)); the frames are kept (window_tokens shifts them).
    With n: a token whose interval misses [0, n-1] is switched off and the others are clipped to it (a reach whose
    interval is cut may then ask for its frame inside the window: callers pass each reach to the window that holds its
    interval)."""
    o, psi = frame
    out = {k: v.clone() for k, v in wk.items()}
    c, s = torch.cos(psi)[:, None], torch.sin(psi)[:, None]
    d = wk["pos"][..., :2] - o[:, None]
    out["pos"] = torch.cat([torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1), wk["pos"][..., 2:]], -1)
    out["yaw"] = wrap(wk["yaw"] - psi[:, None])
    out["a"], out["b"] = wk["a"] - 0, wk["b"] - 0
    if n is not None:
        out["valid"] = wk["valid"] & (out["b"] >= 0) & (out["a"] <= n - 1)
        out["a"], out["b"] = out["a"].clamp(0, n - 1), out["b"].clamp(0, n - 1)
    return out


def summary(wk, met):
    """Satisfaction rates per kind -> dict {kind: (rate %, count)}."""
    out = {}
    for ti, t in enumerate(TYPES):
        m = wk["valid"] & (wk["typ"] == ti)
        if bool(m.any()):
            out[t] = (float(met[m].float().mean() * 100), int(m.sum()))
    m = wk["valid"]
    if bool(m.any()):
        out["all"] = (float(met[m].float().mean() * 100), int(m.sum()))
    return out
