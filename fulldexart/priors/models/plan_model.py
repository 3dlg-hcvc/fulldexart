"""Plan model of the motion prior: the trajectories of the key joints (the plan) over a window of 61 frames (2 s at 30 Hz)
between two given keyframes.  The decoder (decoder.EEBridgePrior) then generates the full body given the plan.

Plan per frame (22 channels, in the window frame: frame 0's pelvis at the origin, its heading 0):
    pelvis x, y, height, heading | left ankle xyz | right ankle xyz | left foot | right foot | left wrist xyz | right wrist xyz,
each foot as its heading change since frame 0 and its swing (2).  Positions and the pelvis heading are taken relative to
frame 0 (the heading continuous in time), so a joint that stands still is a constant; every channel is standardized by one
scale.

The plan model predicts in two stages (levels, ARLevel) given the first and last frames: every 4th frame, then the
remaining frames.  Each channel of a frame is the value of a cubic Hermite spline between the nearest known values before
and after it plus a residual that the level predicts; the splines are re-fit after each new frame.  The levels are
transformers conditioned on the end frames, the body proportions and the prescribed quantities (task_obs).  HierPlan chains
the levels; its log-likelihood is the sum of theirs.  Sampling can also steer the plan towards weak conditions (weak:
reach or hold a point, stay inside / outside a region, keep a heading).

Hierarchies are loaded by name (generation.generate_prefill(plan=...)): "plan" for the plan pass, "body" for the body
passes, whose levels are trained with noisy history frames (ARLevel.nll_x).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fulldexart.priors.models.fk import FK, orient
from fulldexart.priors.models.state import quat_to_rotvec, rotvec_to_quat

NCH = 16                # plan channels without the wrists (pelvis 4, ankles 6, feet 6); the wrists add 6
ANKLES = (7, 8)
WRISTS = (20, 21)
TASK_EXTRA = 175        # per-frame features of the prescribed quantities beyond the plan channels (task_obs): head orientation 7,
                        # head position 4, hand orientations 14, joint rotations 147, pelvis tilt 3
# the plan channels of each side (left, right): ankle position, foot, wrist position
CH_SIDE = {"ank": ((4, 5, 6), (7, 8, 9)), "foot": ((10, 11, 12), (13, 14, 15)), "wr": ((16, 17, 18), (19, 20, 21))}


def _wrapped_nll(head, h, x, period):
    """(B,) -log density of x (B,1) on a circle of `period` (standardized units) under the 1-d mixture `head` wrapped onto
    it: sum over the shifts x + m period, |m| <= 3 (the rest is below float precision for spreads under a period)."""
    logits, mu, L = head.params(h)
    sd = L[..., 0, 0]                                                       # (B,K)
    sh = torch.arange(-3, 3 + 1, device=x.device, dtype=x.dtype) * period
    z = (x[:, None, :1] + sh[None, None] - mu) / sd[..., None]              # (B,K,7 shifts)
    comp = -0.5 * z ** 2 - torch.log(sd)[..., None] - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp((F.log_softmax(logits, -1)[..., None] + comp).flatten(1), -1)


# ------------------------------------------------------------------ rotations

def rotmat_to_quat(Rm):
    """(...,3,3) -> (...,4) xyzw, w >= 0 (Shepperd's method)."""
    m00, m11, m22 = Rm[..., 0, 0], Rm[..., 1, 1], Rm[..., 2, 2]
    tr = m00 + m11 + m22
    cands = [
        torch.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1], 1 + tr], -1),
        torch.stack([1 + m00 - m11 - m22, Rm[..., 0, 1] + Rm[..., 1, 0], Rm[..., 0, 2] + Rm[..., 2, 0], Rm[..., 2, 1] - Rm[..., 1, 2]], -1),
        torch.stack([Rm[..., 0, 1] + Rm[..., 1, 0], 1 - m00 + m11 - m22, Rm[..., 1, 2] + Rm[..., 2, 1], Rm[..., 0, 2] - Rm[..., 2, 0]], -1),
        torch.stack([Rm[..., 0, 2] + Rm[..., 2, 0], Rm[..., 1, 2] + Rm[..., 2, 1], 1 - m00 - m11 + m22, Rm[..., 1, 0] - Rm[..., 0, 1]], -1),
    ]
    key = torch.stack([tr, m00, m11, m22], -1).argmax(-1)
    q = torch.stack(cands, -2).gather(-2, key[..., None, None].expand(*key.shape, 1, 4))[..., 0, :]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(q[..., 3:] < 0, -q, q)


def quat_to_rotmat(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def so3_log(Rm):
    return quat_to_rotvec(rotmat_to_quat(Rm))


def so3_exp(v):
    return quat_to_rotmat(rotvec_to_quat(v))


def rot_z(a):
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(*a.shape, 3, 3)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


_R0Q = (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))          # the SMPL-X rest orientation (x, y, z, w)


def foot_tw_sw(Rm):
    """Foot rotations (...,3,3) -> heading about world z (...) and swing (...,2): R R0^-1 = Rz(yaw) S(swing), the chart the
    pelvis uses (fk.orient); a foot that only turns about the vertical keeps its swing, a still foot is constant."""
    from fulldexart.priors.models.state import quat_conj, quat_mul
    q = quat_mul(rotmat_to_quat(Rm), quat_conj(torch.tensor(_R0Q, dtype=Rm.dtype, device=Rm.device).expand(*Rm.shape[:-2], 4)))
    qi = quat_conj(q)
    tw = torch.stack([torch.zeros_like(qi[..., 0]), torch.zeros_like(qi[..., 0]), qi[..., 2], qi[..., 3]], -1)
    tw = tw / tw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    yaw = -2.0 * torch.atan2(tw[..., 2], tw[..., 3])
    sw = quat_to_rotvec(quat_mul(tw, q))[..., :2]
    return yaw, sw


def foot_from_tw_sw(yaw, sw):
    """Inverse of foot_tw_sw."""
    from fulldexart.priors.models.state import quat_mul
    qz = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
    qs = rotvec_to_quat(torch.cat([sw, torch.zeros_like(sw[..., :1])], -1))
    q = quat_mul(quat_mul(qz, qs), torch.tensor(_R0Q, dtype=sw.dtype, device=sw.device).expand(*sw.shape[:-1], 4))
    return quat_to_rotmat(q)


def unwrap_t(a):
    """Angles (P,n,...) continuous along dim 1."""
    return torch.cat([a[:, :1], a[:, :1] + torch.cumsum(wrap(a[:, 1:] - a[:, :-1]), 1)], 1)


# ------------------------------------------------------------------ plan <-> residual

def world_plan(fk, s):
    """State dict (P,n,...) (h (P,n,1), tilt, rot, pos, head) -> world plan: pelvis pos (P,n,2), h (P,n), head (P,n), ankles
    (P,n,2,3), foot rotations (P,n,2,3,3), wrists (P,n,2,3) and their rotations, and the joints (P,n,22,3)."""
    sh = s["h"].shape[:2]
    J, G = fk(orient(s["head"].reshape(-1), s["tilt"].reshape(-1, 2)), s["rot"].reshape(-1, 21, 3), rotations=True)
    J = J.view(*sh, 22, 3) + torch.cat([s["pos"], s["h"].reshape(*sh, 1)], -1)[:, :, None]
    G = G.view(*sh, 22, 3, 3)
    return {"pos": s["pos"], "h": s["h"].reshape(sh), "head": s["head"], "ank": J[:, :, list(ANKLES)],
            "frot": G[:, :, list(ANKLES)], "J": J, "wr": J[:, :, list(WRISTS)], "wrot": G[:, :, list(WRISTS)]}


def to_window(wp):
    """World plan -> the window frame (frame 0's pelvis at the origin, heading 0) and the frame (o (P,2), psi (P,))."""
    o, psi = wp["pos"][:, 0], wp["head"][:, 0]
    Rt = rot_z(-psi)                                                       # (P,3,3)
    d = lambda p: torch.cat([p[..., :2] - o.view(-1, *([1] * (p.dim() - 2)), 2), p[..., 2:]], -1)  # noqa: E731
    rotp = lambda p: (Rt.view(-1, *([1] * (p.dim() - 2)), 3, 3) @ d(p)[..., None])[..., 0]          # noqa: E731
    pel = torch.cat([wp["pos"], wp["h"][..., None]], -1)                   # (P,n,3)
    out = {"pel": rotp(pel), "head": wp["head"] - psi[:, None], "ank": rotp(wp["ank"]),
           "frot": Rt[:, None, None] @ wp["frot"], "J": rotp(wp["J"]) if "J" in wp else None}
    if "wr" in wp:
        out["wr"], out["wrot"] = rotp(wp["wr"]), Rt[:, None, None] @ wp["wrot"]
    return out, (o, psi)


def from_window(cp, frame):
    """Inverse of to_window (without the joints)."""
    o, psi = frame
    Rw = rot_z(psi)
    back = lambda p: torch.cat([(Rw.view(-1, *([1] * (p.dim() - 2)), 3, 3) @ p[..., None])[..., 0][..., :2]  # noqa: E731
                                + o.view(-1, *([1] * (p.dim() - 2)), 2), p[..., 2:]], -1)
    pel = back(cp["pel"])
    out = {"pos": pel[..., :2], "h": pel[..., 2], "head": cp["head"] + psi[:, None], "ank": back(cp["ank"]),
           "frot": Rw[:, None, None] @ cp["frot"]}
    if "wr" in cp:
        out["wr"] = back(cp["wr"])
    return out


def interp_base(cp, n):
    """The window's base: the first and last frames interpolated (positions / heading linearly, the heading the short way
    round; foot orientations by slerp).  cp: window-frame plan with frames 0 and n-1 -> base dict (P,n,...)."""
    a = torch.linspace(0, 1, n, device=cp["pel"].device)
    lerp = lambda x: x[:, :1] + (x[:, n - 1:n] - x[:, :1]) * a.view(1, n, *([1] * (x.dim() - 2)))  # noqa: E731
    head0, head1 = cp["head"][:, 0], cp["head"][:, 0] + wrap(cp["head"][:, n - 1] - cp["head"][:, 0])
    R0, R1 = cp["frot"][:, 0], cp["frot"][:, n - 1]                         # (P,2,3,3)
    w = so3_log(R0.transpose(-1, -2) @ R1)                                  # (P,2,3)
    Rb = R0[:, None] @ so3_exp(w[:, None] * a.view(1, n, 1, 1))             # (P,n,2,3,3)
    out = {"pel": lerp(cp["pel"]), "head": head0[:, None] + (head1 - head0)[:, None] * a[None], "ank": lerp(cp["ank"]), "frot": Rb}
    if "wr" in cp:
        out["wr"] = lerp(cp["wr"])
    return out


def residual(cp, base, wrap_head=True):
    """(P,n,16) raw residuals of the window-frame plan from its base (+ the wrists: (P,n,22))."""
    rr = so3_log(base["frot"].transpose(-1, -2) @ cp["frot"])               # (P,n,2,3)
    dh = cp["head"] - base["head"]
    hands = [(cp["wr"] - base["wr"]).flatten(-2)] if ("wr" in base and "wr" in cp) else []
    return torch.cat([cp["pel"] - base["pel"], (wrap(dh) if wrap_head else dh)[..., None],
                      (cp["ank"] - base["ank"]).flatten(-2), rr.flatten(-2)] + hands, -1)


def compose(res, base):
    """Inverse of residual: (P,n,16) or (P,n,22) + base -> window-frame plan."""
    P, n = res.shape[:2]
    out = {"pel": base["pel"] + res[..., 0:3], "head": base["head"] + res[..., 3], "ank": base["ank"] + res[..., 4:10].view(P, n, 2, 3),
           "frot": base["frot"] @ so3_exp(res[..., 10:16].view(P, n, 2, 3))}
    if res.shape[-1] > NCH:                                                # + the wrists' positions
        out["wr"] = base["wr"] + res[..., 16:22].view(P, n, 2, 3)
    return out


def base_features(base):
    """(P,n,23) per-frame base features for the network: pelvis xyz, heading sin / cos, ankles, foot orientations (6D)
    (+ the wrists: (P,n,29))."""
    P, n = base["pel"].shape[:2]
    return torch.cat([base["pel"], torch.sin(base["head"])[..., None], torch.cos(base["head"])[..., None],
                      base["ank"].flatten(-2), base["frot"][..., :2].flatten(-3)] + ([base["wr"].flatten(-2)] if "wr" in base else []), -1)


# ------------------------------------------------------------------ network

class Block(nn.Module):
    def __init__(self, W, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(W, elementwise_affine=False), nn.LayerNorm(W, elementwise_affine=False)
        self.att = nn.MultiheadAttention(W, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(W, 4 * W), nn.GELU(approximate="tanh"), nn.Linear(4 * W, W))
        self.ada = nn.Linear(W, 6 * W)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, mask=None):
        s1, b1, g1, s2, b2, g2 = self.ada(F.silu(c))[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.att(h, h, h, need_weights=False, attn_mask=mask)[0]
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


def tau_embed(tau, W):
    half = W // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device) / half)
    a = tau[:, None] * 1000.0 * f[None]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class PlanFM(nn.Module):
    """The plan's coordinates, shared by the plan levels (ARLevel): condition (the end frames -> the window frame, the
    references and the network's conditions), encode (a window's motion -> standardized plan channels), decode (back to the
    world), and load (a level or a hierarchy).  Its own network is a flow-matching transformer over the window's frames
    (velocity, sample_x, log_prob_x); the levels replace its output with their own."""

    def __init__(self, n=61, width=384, depth=8, heads=6, ctx_dim=8, scale=None):
        """n: frames of the window; width / depth / heads: the transformer; ctx_dim: size of the body proportions;
        scale (n, C): the scales that standardize the plan channels."""
        super().__init__()
        self.n, self.W = n, width
        self.nch, self.fdim = NCH + 6 * 1 + (0), 23 + 6 * 1
        self.args = {"n": n, "width": width, "depth": depth, "heads": heads, "ctx_dim": ctx_dim, "pred": "v", "rep": "relsw", "hands": 1, "body": 0}
        self.register_buffer("scale", torch.ones(n, self.nch) if scale is None else torch.as_tensor(scale, dtype=torch.float32))
        self.fk = FK("cpu")
        m = n - 2
        self.inp = nn.Linear(self.nch + self.fdim + 9, width)
        self.pos_emb = nn.Parameter(torch.randn(m, width) * 0.02)
        self.end_in = nn.Linear(66 + 2, width)                              # an end frame's joints + which end
        self.tmlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.cmlp = nn.Linear(ctx_dim, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.nf = nn.LayerNorm(width, elementwise_affine=False)
        self.ada_f = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, self.nch)
        for lin in (self.ada_f, self.out):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    # ---- conditioning
    def condition(self, A, B, ctx):
        """End frames (state dicts (P,...), as decoder.EEBridgePrior.inbetween's A / B), ctx (P,8) the body proportions ->
        cond dict: the window frame ("frame"), the end frames' interpolation and its features ("base", "feat"), the end
        joints in the window frame ("J"), the context ("ctx"), the references of the plan channels ("rb": frame 0's
        positions and heading, the slerped feet), the last frame's plan channels ("r_end") and frame 0's foot headings
        ("yaw0")."""
        n = self.n
        ends = {k: torch.stack([A[k], B[k]], 1) for k in ("h", "tilt", "rot", "pos", "head")}   # (P,2,...)
        ends["h"] = ends["h"].reshape(len(ends["head"]), 2, 1)
        wp = world_plan(self.fk, ends)
        cp, frame = to_window(wp)
        P = cp["pel"].shape[0]
        full = {k: torch.zeros(P, n, *v.shape[2:], device=v.device, dtype=v.dtype) for k, v in cp.items()
                if k != "J"}
        for k in full:
            full[k][:, 0], full[k][:, n - 1] = cp[k][:, 0], cp[k][:, 1]
        base = interp_base(full, n)
        cond = {"frame": frame, "base": base, "feat": base_features(base), "J": cp["J"], "ctx": ctx}
        rb = {"pel": full["pel"][:, :1].expand(-1, n, -1), "head": torch.zeros_like(base["head"]),
              "ank": full["ank"][:, :1].expand(-1, n, -1, -1), "frot": base["frot"]}
        rb["wr"] = full["wr"][:, :1].expand(-1, n, -1, -1)
        full["head"][:, n - 1] = base["head"][:, n - 1]                # the last frame's heading the short way round
        cond["rb"], cond["r_end"] = rb, residual(full, rb, wrap_head=False)[:, n - 1]
        y0, _ = foot_tw_sw(full["frot"][:, 0])                     # (P,2)
        y1, s1 = foot_tw_sw(full["frot"][:, n - 1])
        cond["yaw0"] = y0
        cond["r_end"] = torch.cat([cond["r_end"][:, :10], torch.stack([wrap(y1 - y0), s1[..., 0], s1[..., 1]], -1).flatten(-2),
                                   cond["r_end"][:, 16:]], -1)
        return cond

    def _unwrap(self, cp):
        """The window's pelvis heading continuous in time."""
        h = cp["head"]
        return dict(cp, head=torch.cat([h[:, :1], h[:, :1] + torch.cumsum(wrap(h[:, 1:] - h[:, :-1]), 1)], 1))

    def encode(self, s, cond, full=False):
        """Full-window state dict (P,n,...) -> standardized plan channels of frames 1..n-2 (P,n-2,22) (full: of every
        frame): positions and the pelvis heading relative to frame 0, each foot's heading change since frame 0 and swing."""
        wp = world_plan(self.fk, s)
        cp, _ = to_window(wp)
        r = residual(self._unwrap(cp), cond["rb"], wrap_head=False)
        yaw, sw = foot_tw_sw(cp["frot"])                                # (P,n,2), (P,n,2,2)
        dyaw = unwrap_t(yaw) - yaw[:, :1]
        r = torch.cat([r[..., :10], torch.stack([dyaw, sw[..., 0], sw[..., 1]], -1).flatten(-2), r[..., 16:]], -1)
        return (r / self.scale) if full else (r / self.scale)[:, 1:-1]

    def decode(self, x, cond):
        """(P,n-2,22) standardized plan channels -> world plan (P,n,...) (pos, h, head, ank, frot, wr)."""
        P = x.shape[0]
        last = x.new_zeros(P, 1, self.nch) if cond["r_end"] is None else cond["r_end"][:, None] / self.scale[-1]
        res = torch.cat([x.new_zeros(P, 1, self.nch), x, last], 1) * self.scale
        cp = compose(res, cond["rb"])
        f = res[..., 10:16].view(P, -1, 2, 3)
        if x.shape[1] > 0:
            f = f.clone(); f[:, 0] = 0.0                               # frame 0: the given foot exactly
        y0 = cond["yaw0"][:, None]
        fr0 = foot_from_tw_sw(y0 + f[..., 0], f[..., 1:])
        yA, sA = foot_tw_sw(cond["rb"]["frot"][:, :1])                 # frame 0's own swing (rb's slerp starts at A)
        fr0[:, 0] = foot_from_tw_sw(yA[:, 0], sA[:, 0])
        cp["frot"] = fr0
        world = from_window(cp, cond["frame"])
        return world

    # ---- velocity field
    def velocity(self, x, tau, cond):
        P, m = x.shape[:2]
        n = self.n
        tf = torch.arange(1, n - 1, device=x.device, dtype=x.dtype) / (n - 1)
        fe = torch.cat([torch.sin(tf[:, None] * torch.arange(1, 5, device=x.device) * math.pi),
                        torch.cos(tf[:, None] * torch.arange(1, 5, device=x.device) * math.pi), tf[:, None]], -1)  # (m,9)
        h = self.inp(torch.cat([x, cond["feat"][:, 1:-1], fe[None].expand(P, -1, -1)], -1)) + self.pos_emb[None]
        Jn = cond["J"].reshape(P, 2, 66)
        e = self.end_in(torch.cat([Jn, torch.eye(2, device=x.device)[None].expand(P, -1, -1)], -1))
        z = torch.cat([e, h], 1)
        c = self.tmlp(tau_embed(tau.expand(P) if tau.dim() == 0 else tau, self.W)) + self.cmlp(cond["ctx"])
        for blk in self.blocks:
            z = blk(z, c)
        sh, sc = self.ada_f(F.silu(c))[:, None].chunk(2, -1)
        o = self.out(self.nf(z[:, 2:]) * (1 + sc) + sh)
        return o

    # ---- sampling and likelihood
    @torch.no_grad()
    def sample_x(self, cond, steps=32, gen=None, temperature=1.0):
        P, m = cond["feat"].shape[0], self.n - 2
        x = torch.randn(P, m, self.nch, device=cond["feat"].device, generator=gen) * temperature
        ts = torch.linspace(0, 1, steps + 1, device=x.device)
        for i in range(steps):                                                  # RK4
            t0, dt = ts[i], ts[i + 1] - ts[i]
            k1 = self.velocity(x, t0, cond)
            k2 = self.velocity(x + 0.5 * dt * k1, t0 + 0.5 * dt, cond)
            k3 = self.velocity(x + 0.5 * dt * k2, t0 + 0.5 * dt, cond)
            k4 = self.velocity(x + dt * k3, t0 + dt, cond)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    @torch.no_grad()
    def sample(self, A, B, ctx, steps=32, gen=None, temperature=1.0):
        cond = self.condition(A, B, ctx)
        return self.decode(self.sample_x(cond, steps, gen, temperature), cond)

    def log_prob_x(self, x1, cond, steps=32, probes=4, gen=None):
        """(P,) log density of standardized plan channels x1 (P,n-2,C) under the probability-flow ODE (backwards from tau 1
        to 0, RK4; the divergence by Hutchinson's estimator with `probes` Rademacher vectors fixed along the path: unbiased)."""
        P = x1.shape[0]
        zs = (torch.randint(0, 2, (probes,) + x1.shape, device=x1.device, generator=gen).float() * 2 - 1)

        def f(x, t):
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                v = self.velocity(x, t, cond)
                div = 0.0
                for i in range(probes):
                    g = torch.autograd.grad((v * zs[i]).sum(), x, retain_graph=i < probes - 1)[0]
                    div = div + (g * zs[i]).sum((1, 2))
            return v.detach(), div / probes

        x, intdiv = x1.clone(), torch.zeros(P, device=x1.device)
        ts = torch.linspace(1, 0, steps + 1, device=x1.device)
        for i in range(steps):
            t0, dt = ts[i], ts[i + 1] - ts[i]                                   # dt < 0
            k1, d1 = f(x, t0)
            k2, d2 = f(x + 0.5 * dt * k1, t0 + 0.5 * dt)
            k3, d3 = f(x + 0.5 * dt * k2, t0 + 0.5 * dt)
            k4, d4 = f(x + dt * k3, t0 + dt)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            intdiv = intdiv + (-dt) / 6 * (d1 + 2 * d2 + 2 * d3 + d4)          # int_0^1 div v dtau
        logp0 = -0.5 * (x ** 2).sum((1, 2)) - 0.5 * x[0].numel() * math.log(2 * math.pi)
        return logp0 - intdiv

    def log_prob(self, s, A, B, ctx, steps=32, probes=4, gen=None):
        """(P,) log density (nats) of a full window's plan (state dict s (P,n,...)) given its end frames, in the plan's
        coordinates (metres, radians; each foot as its heading change and swing)."""
        cond = self.condition(A, B, ctx)
        x1 = self.encode(s, cond)
        return self.log_prob_x(x1, cond, steps, probes, gen) - torch.log(self.scale[1:-1]).sum()

    @classmethod
    def load(cls, path, device="cpu", ema=True):
        """A plan level (.pt: an ARLevel, its weight average by default) or a hierarchy (.json: {"levels": level files in
        its folder, coarse to fine}: a HierPlan).  A level's stored switches must equal LEVEL_SWITCHES."""
        if str(path).endswith(".json"):                                   # a hierarchy of level files: HierPlan
            import json
            from pathlib import Path
            spec = json.loads(Path(path).read_text(encoding="utf-8"))               # level files, in the hierarchy file's folder
            return HierPlan.load([Path(path).parent / p for p in spec["levels"]], device)
        ck = torch.load(path, map_location=device, weights_only=False)
        args = dict(ck["args"])
        off = {k: args.pop(k, v) for k, v in LEVEL_SWITCHES.items()}
        off = {k: v for k, v in off.items() if v != LEVEL_SWITCHES[k]}
        if off:
            raise ValueError(f"{path}: a plan model with other switches {off}")
        m = ARLevel(**args).to(device)
        sd = ck["ema"] if (ema and "ema" in ck) else ck["state_dict"]
        m.load_state_dict(sd)
        m.fk = FK(device)
        return m.eval()


# the model switches stored in a plan level's arguments, at the values this code implements (load checks them)
LEVEL_SWITCHES = {"kind": "level", "order2": False, "hermite": True, "rep": "relsw", "hands": 1, "chain": False, "tasks": 1,
                  "text": 0, "body": 0, "boxes": 0, "feet_first": 0, "body_tasks": 0, "box_gate": 0, "weak": 0}


class ARLevel(PlanFM):
    """One level (stage) of the plan model: the frames at multiples of `s` that are not known yet (the known frames:
    multiples of the coarser level's spacing S, and the last frame), drawn left to right.  Each channel of a frame is the
    value of a cubic Hermite spline from the channel's latest value to its next known value (_tbase) plus a residual; a
    frame's residuals are drawn block by block (blocks of channels, blocks_idx), each block from a full-covariance
    mixture of K Gaussians given the blocks before it, so the level's likelihood is exact (the product of the blocks'
    conditionals).  The transformer sees the level's earlier frames, every known frame (context tokens), the end frames'
    joints, the prescribed quantities of every frame (tokens) and the body proportions.  Prescribed values (task_obs) are
    known values of their channels: the splines run through them, they are set rather than drawn, and a block whose
    channels are all prescribed has no density term, so the density is that of the free channels given the prescribed
    ones.  The plan model's levels have (s, S) = (4, n - 1), then (1, 4)."""

    def __init__(self, n=61, s=1, S=60, width=384, depth=8, heads=6, ctx_dim=8, scale=None, dscale=None, K=8):
        """n: frames of the window; s: this level's spacing; S: the coarser level's spacing (n - 1: only the end frames are
        known); width / depth / heads: the transformer; ctx_dim: size of the body proportions; scale (n, C): the plan
        channels' scales; dscale (C,): the scales of a frame's residuals from its spline base; K: mixture components per
        block."""
        super().__init__(n, width, depth, heads, ctx_dim, scale)
        from fulldexart.priors.models.model import MoGHead
        assert (n - 1) % s == 0 and S % s == 0 and ((n - 1) % S == 0 or S == n - 1)
        self.s, self.S = s, S
        self.ml = (n - 1) // s + 1
        self.args = {"n": n, "s": s, "S": S, "width": width, "depth": depth, "heads": heads, "ctx_dim": ctx_dim, "K": K, "kind": "level",
                     "order2": False, "hermite": True, "rep": "relsw", "hands": 1, "chain": False, "body": 0}
        self.register_buffer("dscale", torch.ones(self.nch) if dscale is None else torch.as_tensor(dscale, dtype=torch.float32))
        fr = torch.arange(self.ml) * s
        known = (fr % S == 0) | (fr == n - 1)
        kfr = fr[known]                                                    # the known frames of this level (incl. 0, n-1)
        nxt = torch.searchsorted(kfr, fr)                                  # index of the next known frame at or after each
        self.register_buffer("fr", fr, persistent=False)
        self.register_buffer("known", known, persistent=False)
        self.register_buffer("kfr", kfr, persistent=False)
        self.register_buffer("nxt", nxt.clamp_max(len(kfr) - 1), persistent=False)
        self.args["tasks"] = 1
        # a position's input: the previous level frame, its change, what is left to the next known frame (C each), the base
        # features, time features (11), the spline bases' inputs (_tbase, 2C)
        self.inp = nn.Linear(self.nch * (5) + self.fdim + 11, width)
        self.kin = nn.Linear(self.nch + 9, width)                          # a known frame's token: its channels, time
        km = torch.zeros(n, dtype=torch.bool); km[kfr] = True
        self.register_buffer("kmask", km, persistent=False)
        am = torch.zeros(self.nch, dtype=torch.bool)                       # circular channels (_cw): none in the plan
        self.register_buffer("angm", am, persistent=False)
        fo = 2 * self.nch + TASK_EXTRA                                     # a frame's prescribed quantities (_task_feat)
        self.otok = nn.Linear(fo, width)                                   # added to the position predicting the frame
        self.oin = nn.Linear(fo + 9, width)                                # one token per frame
        self.args["text"] = 0
        self.args["boxes"] = 0
        self.weak_base = 0                                                 # > 0: the bases moved into the weak conditions
                                                                           # (_weak_shape; generation sets 3 on the first
                                                                           # level of a window with weak conditions)
        self.pos_emb = nn.Parameter(torch.randn(self.ml, width) * 0.02)
        self.head = MoGHead(width, self.nch, K)                            # one head over all channels, replaced by
        blocks = [[0, 1], [2], [3], [4, 5, 6], [10, 11, 12], [7, 8, 9], [13, 14, 15], [16, 17, 18], [19, 20, 21]]  # the
        self.blocks_idx = blocks                                           # per-block heads: one block per prescribable
        self.bwrap = [len(b) == 1 and bool(self.angm[b[0]]) for b in blocks]   # quantity; circular blocks: wrapped
        prev = [sum(len(b) for b in blocks[:k]) for k in range(len(blocks))]    # mixtures
        self.bproj = nn.ModuleList([nn.Linear(width + pv, width) for pv in prev])
        self.bheads = nn.ModuleList([MoGHead(width, len(b), K) for b in blocks])
        del self.head
        del self.out, self.tmlp                                            # (PlanFM's flow-matching output and time embedding)

    # ---- host copies of the level's index buffers (fr, known, kfr, nxt) and whether any channel is circular: the sampler
    # reads them as Python values, and reading a device tensor waits for every queued kernel
    def _host(self):
        h = self.__dict__.get("_host_c")
        if h is None or h[0] is not self.fr:
            h = self.__dict__["_host_c"] = (self.fr, self.fr.tolist(), self.known.tolist(), self.kfr.tolist(), self.nxt.tolist(),
                                            bool(self.angm.any()))
        return h

    def _wch(self, dev):
        """_WCH (the plan channels of each weak.JOINTS joint) as a device tensor, built once per device (building it from a
        list waits for the device)."""
        c = self.__dict__.setdefault("_wch_c", {})
        k = str(dev)
        if k not in c:
            c[k] = torch.tensor(self._WCH, device=dev)
        return c[k]

    def _fs(self, js, dev):
        """The level frames of positions js as a device tensor, built once per (js, device)."""
        c = self.__dict__.setdefault("_fs_c", {})
        k = (tuple(int(j) for j in js), str(dev))
        if k not in c:
            frh = self._host()[1]
            c[k] = torch.as_tensor([frh[j] for j in js], device=dev)
        return c[k]

    _WK_KEYS = ("typ", "joint", "a", "b", "tol", "pos", "axes", "valid", "yaw", "half")   # the token keys _weak_shape reads

    def _weak_shape_fast(self, b, R, cond, fs, om=None):
        """_weak_shape as a CUDA-graph replay per input signature (fastgraph.Graphed: the same kernels; eager with autograd /
        on CPU / when a key it reads is missing)."""
        wk, rb = cond.get("weak"), cond.get("rb")
        if wk is None or rb is None or any(k not in wk for k in self._WK_KEYS) or any(k not in rb for k in ("pel", "wr", "ank")):
            return self._weak_shape(b, R, cond, fs, om)
        fade = om is not None
        g = self.__dict__.setdefault("_ws_g", {})
        if fade not in g:
            from fulldexart.priors.models.fastgraph import Graphed
            nk = len(self._WK_KEYS)

            def f(b_, R_, fs_, om_, *lv):
                c_ = {"weak": dict(zip(self._WK_KEYS, lv[:nk])), "rb": dict(zip(("pel", "wr", "ank"), lv[nk:nk + 3]))}
                return self._weak_shape(b_, R_, c_, fs_, om_ if fade else None)
            g[fade] = Graphed(f, "weak_shape", min_calls=8)                 # (captured from a signature's 8th call: a
                                                                            # capture costs several eager calls)
        return g[fade](b, R, fs, om if fade else b.new_zeros(1), *(wk[k] for k in self._WK_KEYS), rb["pel"], rb["wr"], rb["ank"])

    def _stack(self, z, c, mask, c0, has=None, kv=None, pad=None, whas=None, wkv=None, wpad=None):
        """_hidden's transformer stack: the blocks and the final adaptive norm -> the states of the tokens from c0 on (the
        predicting positions)."""
        for li, blk in enumerate(self.blocks):
            z = blk(z, c, mask)
            if wkv is not None:
                z = z + whas * self.wkatt[li](self.wkn(z), wkv, wkv, key_padding_mask=wpad, need_weights=False)[0]
        sh, sc_ = self.ada_f(F.silu(c))[:, None].chunk(2, -1)
        return self.nf(z[:, c0:]) * (1 + sc_) + sh

    def _stack_fast(self, z, c, mask, c0):
        """_stack as a CUDA-graph replay per input signature (the same kernels; eager with autograd)."""
        bg, wg = False, False
        g = self.__dict__.setdefault("_stack_g", {})
        key = (c0, bg, wg)
        if key not in g:
            from fulldexart.priors.models.fastgraph import Graphed

            def f(z_, c_, m_, has_, kv_, pad_, whas_, wkv_, wpad_):
                return self._stack(z_, c_, m_, c0, has_ if bg else None, kv_ if bg else None, pad_ if bg else None,
                                   whas_ if wg else None, wkv_ if wg else None, wpad_ if wg else None)
            g[key] = Graphed(f, f"plan_stack{c0}", min_calls=8)             # (8th call: see _weak_shape_fast)
        dz = z.new_zeros(1)
        return g[key](z, c, mask, None if bg else dz, None if bg else dz, None if bg else dz, None if wg else dz,
                      None if wg else dz, None if wg else dz)

    @staticmethod
    def _tf(f, n):
        tf = f / (n - 1)
        k = torch.arange(1, 5, device=f.device)
        return torch.cat([torch.sin(tf[:, None] * k * math.pi), torch.cos(tf[:, None] * k * math.pi), tf[:, None]], -1)  # (.,9)

    def dense(self, x1, cond):
        """Frames 1..n-2 standardized (P,n-2,C) -> all frames (P,n,C): frame 0 zero, the last frame the given one."""
        P = x1.shape[0]
        return torch.cat([x1.new_zeros(P, 1, self.nch), x1, (cond["r_end"] / self.scale[1])[:, None]], 1)

    def _hidden(self, X, cond, i, extra=None):
        """X (P,n,C) all frames (standardized; the level's known frames filled, its own up to position i-1 filled) ->
        hidden states (P,i,W) predicting the level positions 1..i.  extra (P,>=i,2C): the spline bases' per-position inputs
        (_tbase); the prescribed quantities of every frame enter as tokens and at the positions that predict them."""
        P, n, dev = X.shape[0], self.n, X.device
        sc = self.scale[1]
        lv = X[:, self.fr[:i]] * sc                                        # raw level values at positions 0..i-1
        dprev = torch.cat([lv.new_zeros(P, 1, self.nch), self._cw(lv[:, 1:] - lv[:, :-1])], 1) / self.dscale
        f = self.fr[1:i + 1]                                               # frames predicted by tokens 1..i
        nk = self.kfr[self.nxt[1:i + 1]]                                   # their next known frame
        togo = self._cw(X[:, nk] * sc - lv) / sc                           # from the previous level frame to it
        fe = torch.cat([self._tf(f.float(), n), ((nk - f).float() / self.S)[:, None], ((n - 1 - f).float() / (n - 1))[:, None]], -1)
        ins = [X[:, self.fr[:i]], dprev, togo, cond["feat"][:, f], fe[None].expand(P, -1, -1)] + ([extra[:, :i]])
        h = self.inp(torch.cat(ins, -1).clamp(-30, 30)) + self.pos_emb[None, 1:i + 1]
        kt = self.kin(torch.cat([X[:, self.kfr], self._tf(self.kfr.float(), n)[None].expand(P, -1, -1)], -1))
        e = self.end_in(torch.cat([cond["J"].reshape(P, 2, 66), torch.eye(2, device=dev)[None].expand(P, -1, -1)], -1))
        of = self._task_feat(cond)                                     # (P,n,F)
        h = h + self.otok(of[:, f])
        ot = self.oin(torch.cat([of, self._tf(torch.arange(n, device=dev).float(), n)[None].expand(P, -1, -1)], -1))
        z = torch.cat([e, kt, ot, h], 1)
        c0 = 2 + len(self.kfr) + n
        mask = torch.zeros(c0 + i, c0 + i, dtype=torch.bool, device=dev)
        mask[c0:, c0:] = torch.ones(i, i, dtype=torch.bool, device=dev).triu(1)
        mask[:c0, c0:] = True                                              # context tokens see only context
        c = self.cmlp(cond["ctx"])
        # the stack as one CUDA-graph replay (_stack_fast)
        return self._stack_fast(z, c, mask, c0)

    def _base(self, lv):
        """Raw level values at positions 0..m-1 (P,m,C) -> the bases of positions 1..m: the previous value."""
        return lv

    def _hermite(self, R, js):
        """R (P,n,C) raw frames (the level's earlier frames and every known frame filled), level positions js (list) ->
        (P,len(js),C) bases: the cubic Hermite curve from the previous level frame to the next known frame, one level step
        along.  Velocities per level step: at the previous frame from the two level frames before (from frame 0, the mean
        velocity to the next known frame); at the known frame the central difference of the known frames around it
        (one-sided at the last frame).  _tbase gives the same bases when nothing is prescribed."""
        s, kfr = self.s, self._host()[3]                                   # (host copies)
        frh, nxh = self._host()[1], self._host()[4]
        out = []
        for j in js:
            fp, q = frh[j - 1], nxh[j]
            fk = kfr[q]
            r = (fk - fp) / s
            p0, p1 = R[:, fp], R[:, fk]
            v0 = R[:, fp] - R[:, frh[j - 2]] if j >= 2 else (p1 - p0) / r
            kp, kn = kfr[q - 1], (kfr[q + 1] if q + 1 < len(kfr) else None)
            v1 = (R[:, kn] - R[:, kp]) / ((kn - kp) / s) if kn is not None else (R[:, fk] - R[:, kp]) / ((fk - kp) / s)
            u = 1.0 / r
            h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
            out.append(h00 * p0 + h10 * r * v0 + h01 * p1 + h11 * r * v1)
        return torch.stack(out, 1)

    def task_obs(self, obs, cond, x_real=None):
        """Prescribed quantities -> what the plan sees (cond["tobs"]).  obs: a decoder observation dict
        (decoder.normalize_obs; world values, as the decoder takes them); cond: condition(A, B, ctx).
        -> om (P,n,C) the plan channels prescribed per frame (pelvis position / height / heading, ankle positions, foot
        orientations, wrist positions; also a joint's channels on frames where the pelvis, its tilt and the joint rotations
        of the joint's chain are prescribed - full-body keyframes determine all of them), ov (P,n,C) their values (raw plan
        coordinates; x_real (P,n-2,C) standardized, in training: the real values), rest (P,n,TASK_EXTRA) the other
        prescribed quantities as features (head orientation and position, hand orientations, joint rotations, pelvis
        tilt; window frame), and obs's text embedding and its flag ("text", "text_on"), passed through (the levels do not
        read them)."""
        P, n, C = cond["feat"].shape[0], self.n, self.nch
        dev = cond["feat"].device
        o, psi = cond["frame"]
        Rt = rot_z(-psi)                                                    # (P,3,3) world -> window frame

        def wpos(p_):
            q = torch.cat([p_[..., :2] - o.view(P, *([1] * (p_.dim() - 2)), 2), p_[..., 2:]], -1)
            return (Rt.view(P, *([1] * (p_.dim() - 2)), 3, 3) @ q[..., None])[..., 0]

        def wrot(R_):
            return Rt.view(P, *([1] * (R_.dim() - 3)), 3, 3) @ R_
        b = lambda k: obs[k].bool()                                         # noqa: E731
        om = torch.zeros(P, n, C, dtype=torch.bool, device=dev)
        full = b("pelvis_on")
        for c, k in ((0, "pelvis_xy_on"), (1, "pelvis_xy_on"), (2, "pelvis_h_on"), (3, "pelvis_head_on")):
            om[..., c] = full | b(k)
        for side in (0, 1):
            for c in CH_SIDE["ank"][side]:
                om[..., c] |= b("end_on")[:, :, 2 + side]
            for c in CH_SIDE["foot"][side]:
                om[..., c] |= b("end_rot_on")[:, :, 2 + side]
            for c in CH_SIDE["wr"][side]:
                om[..., c] |= b("end_on")[:, :, side]
        ro = b("rot_on")                                                    # (P,n,21): joints 1..21
        pel_all = (full | (b("pelvis_xy_on") & b("pelvis_h_on") & b("pelvis_head_on"))) & b("pelvis_tilt_on")
        det = {}                                                            # (kind, side) -> (P,n) fixed by rotations
        for side, (chain, ank) in enumerate((((0, 3), 6), ((1, 4), 7))):    # hip, knee | ankle
            det[("ank", side)] = pel_all & ro[..., list(chain)].all(-1)
            det[("foot", side)] = det[("ank", side)] & ro[..., ank]
        for side, chain in enumerate(((2, 5, 8, 12, 15, 17), (2, 5, 8, 13, 16, 18))):   # spine, collar, shoulder, elbow
            det[("wr", side)] = pel_all & ro[..., list(chain)].all(-1)
        for (kind, side), m in det.items():
            for c in CH_SIDE[kind][side]:
                om[..., c] |= m
        if x_real is not None:
            ov = torch.cat([x_real.new_zeros(P, 1, C), x_real, (cond["r_end"] / self.scale[1])[:, None]], 1) * self.scale[1]
        else:
            ov = self._obs_values(obs, cond, det, wpos, wrot)
        om[:, 0] = False
        om[:, n - 1] = False                                                # the end frames are known anyway

        def six(R_):
            return R_[..., :2].flatten(-2)
        fm = lambda k: obs[k].float()[..., None]                            # noqa: E731
        hand = []
        for k in (0, 1):
            mk = obs["end_rot_on"][:, :, k, None].float()
            hand += [six(wrot(obs["end_rot"][:, :, k])) * mk, mk]
        jr = six(so3_exp(obs["rot"])) * obs["rot_on"][..., None].float()  # (P,n,21,6)
        rest = torch.cat([six(wrot(obs["head_rot"])) * fm("head_rot_on"), fm("head_rot_on"), wpos(obs["head_pos"]) * fm("head_pos_on"),
                          fm("head_pos_on")] + hand + [jr.flatten(-2), obs["rot_on"].float(), obs["pelvis_tilt"] * fm("pelvis_tilt_on"),
                                                       fm("pelvis_tilt_on")], -1)
        out = {"om": om, "ov": ov, "rest": rest, "text": obs["text"], "text_on": obs["text_on"].bool()}
        return out

    def _obs_values(self, obs, cond, det, wpos, wrot):
        """task_obs when sampling: the prescribed world values in the plan's raw coordinates (P,n,C).  Angles take the
        branch nearest the end frames' linear interpolation (the heading, the feet's yaw)."""
        P, n, C = cond["feat"].shape[0], self.n, self.nch
        dev = cond["feat"].device
        rb = cond["rb"]
        ov = torch.zeros(P, n, C, device=dev)
        ov[..., 0:3] = wpos(torch.cat([obs["pelvis_xy"], obs["pelvis_h"][..., None]], -1)) - rb["pel"]
        hm = obs["pelvis_on"].bool() | obs["pelvis_head_on"].bool()
        ov[..., 3] = self._unwrap_obs(obs["pelvis_head"] - cond["frame"][1][:, None], hm, cond["base"]["head"]) - rb["head"]
        a = torch.linspace(0, 1, n, device=dev)[None, :, None]
        ref = a * cond["r_end"][:, None, [10, 13]]                         # the feet's yaw change, linearly
        fmask = obs["end_rot_on"][:, :, 2:4].bool()

        def feet(ank_w, frot_w, mk):
            yaw, sw = foot_tw_sw(wrot(frot_w))
            dy = torch.stack([self._unwrap_obs(yaw[..., k] - cond["yaw0"][:, None, k], mk[..., k], ref[..., k]) for k in (0, 1)], -1)
            return (wpos(ank_w) - rb["ank"]), torch.stack([dy, sw[..., 0], sw[..., 1]], -1)   # (P,n,2,3) each
        ank, ft = feet(obs["end"][:, :, 2:4], obs["end_rot"][:, :, 2:4], fmask)
        ov[..., 4:10], ov[..., 10:16] = ank.flatten(-2), ft.flatten(-2)
        ov[..., 16:22] = (wpos(obs["end"][:, :, 0:2]) - rb["wr"]).flatten(-2)
        if any(bool(m.any()) for m in det.values()):                       # channels fixed by prescribed rotations
            st = {"h": obs["pelvis_h"][..., None], "tilt": obs["pelvis_tilt"], "rot": obs["rot"], "pos": obs["pelvis_xy"],
                  "head": obs["pelvis_head"]}
            wp = world_plan(self.fk, st)
            ankd, ftd = feet(wp["ank"], wp["frot"], torch.stack([det[("foot", 0)], det[("foot", 1)]], -1) | fmask)
            vals = {"ank": ankd, "foot": ftd}
            vals["wr"] = wpos(wp["wr"]) - rb["wr"]
            for (kind, side), m in det.items():
                for k_, c in enumerate(CH_SIDE[kind][side]):
                    ov[..., c] = torch.where(m, vals[kind][:, :, side, k_], ov[..., c])
        return ov

    @staticmethod
    def _unwrap_obs(a, m, ref):
        """Prescribed angles a (P,n) on frames m (P,n) -> their continuous values: each the branch nearest the previous
        prescribed one if it is at most 10 frames back (dense paths unwrap exactly; under pi in a third of a second),
        else nearest ref (P,n), the end frames' interpolation; frame 0 is the reference's (0)."""
        P, n = a.shape
        out = ref.clone()
        last_v, last_t = ref[:, 0].clone(), torch.zeros(P, dtype=torch.long, device=a.device)
        for t in range(1, n):
            r = torch.where(t - last_t <= 10, last_v, ref[:, t])
            v = r + wrap(a[:, t] - r)
            mt = m[:, t]
            out[:, t] = torch.where(mt, v, out[:, t])
            last_v, last_t = torch.where(mt, v, last_v), torch.where(mt, torch.full_like(last_t, t), last_t)
        return out

    _WCH = ((0, 1, 2), (16, 17, 18), (19, 20, 21), (4, 5, 6), (7, 8, 9))    # weak.JOINTS -> their plan channels

    def _weak_shape(self, b, R, cond, fs, om=None):
        """The spline bases b (P,J,C raw) of frames fs (J,) moved into the window's weak conditions (weak_base > 0;
        cond["weak"], window frame).  On a frame f inside the interval of an every-frame condition, the base's joint /
        heading is projected into the allowed set (hold: within 0.7 tol of the target; region_in: inside the box by
        min(3 cm, 30 % of its half size); region_out: 3 cm outside it; heading / face: within 0.7 tol); before the interval
        it moves a share s / (a - f + s) of the way to that projection, so the condition is approached by its first frame a.
        A reach (reach, heading_reach) not met yet on the earlier frames of its interval (this level's and the known ones)
        pulls its joint / heading towards the target, a share s / (t - f + s) of the way with t the interval's middle (all
        of it from the middle on).  The plan's draws then centre on plans that meet the conditions; the bases stay a
        deterministic function of the earlier frames and the conditions, so the plan's density stays exact.
        weak_base >= 2: on a coarser level (s > 1) each interval is widened to the level frames around it, so that the
        finer level passes through it between them.  weak_base >= 3 with om (P,n,C) the caller's prescribed channels: the
        shift fades out within two level steps of a frame where that joint (for the heading kinds: the pelvis heading) is
        prescribed, where the exact values and the moved bases would pull the plan apart.
        R (P,n,C): raw frames, those before each frame of fs filled (each base depends only on them, so all at once)."""
        from fulldexart.priors.models.weak import wrap as wwrap
        wk = cond["weak"]
        rb = cond["rb"]
        P, J = b.shape[:2]
        n, dev, s = self.n, b.device, self.s
        ar = torch.arange(P, device=dev)
        ref = torch.cat([rb["pel"][:, 0][:, None], rb["wr"][:, 0], rb["ank"][:, 0]], 1)        # (P,5,3) frame-0 joints
        chs = self._wch(dev)                                                # (5,3) the plan channels of each joint
        t = torch.arange(n, device=dev)
        grid = (t % s == 0) | self.kmask                                   # this level's frames and the known ones
        F_ = fs[None]                                                       # (1,J)
        fprev = (fs - 1).clamp_min(0)
        fade_on = om is not None and int(getattr(self, "weak_base", 0)) >= 3

        def fade(pres):                                                     # (P,n) prescribed -> (P,J): 0 on a prescribed frame,
            dd = (t[None, None, :] - fs[None, :, None]).abs().float()       # 1 from two level steps away
            dd = torch.where(pres[:, None, :], dd, torch.full_like(dd, 1e4))
            return (dd.amin(-1) / (2.0 * s)).clamp(max=1.0)
        b = b.clone()
        for k in range(wk["typ"].shape[1]):
            typ, jt = wk["typ"][:, k], wk["joint"][:, k].clamp_max(4)
            a0, b0, tol, p = wk["a"][:, k], wk["b"][:, k], wk["tol"][:, k], wk["pos"][:, k]
            a_, b_ = a0, b0
            if s > 1 and int(getattr(self, "weak_base", 0)) >= 2:          # (weak_base >= 2) a coarser level: its frames
                a_ = (a0 // s) * s                                          # around the interval, so that the finer level
                b_ = (((b0 + s - 1) // s) * s).clamp(max=n - 1)             # passes through it between them
            ax, val = wk["axes"][:, k], wk["valid"][:, k]
            on = val[:, None] & (a_[:, None] <= F_) & (b_[:, None] >= F_)  # (P,J)
            chj = chs[jt]                                                   # (P,3)
            refj = ref[ar, jt]
            cj = chj[:, None, :].expand(P, J, 3)
            q = refj[:, None] + b.gather(2, cj)                             # (P,J,3) the base joints (window frame)
            axf = ax.float()[:, None]
            pp = p[:, None]
            # hold: into the ball of 0.7 tol (over the axes)
            dlt = (q - pp) * axf
            dn = dlt.norm(dim=-1, keepdim=True)
            inball = q - dlt + dlt * (0.7 * tol[:, None, None] / dn.clamp_min(1e-6)).clamp(max=1.0)
            # regions: the box's frame
            cy, sy = torch.cos(wk["yaw"][:, k])[:, None], torch.sin(wk["yaw"][:, k])[:, None]
            dv = q - pp
            loc = torch.stack([cy * dv[..., 0] + sy * dv[..., 1], -sy * dv[..., 0] + cy * dv[..., 1], dv[..., 2]], -1)
            half = wk["half"][:, k][:, None].expand(P, J, 3)
            axe = ax[:, None].expand(P, J, 3)
            hin = (half - torch.minimum(torch.full_like(half, 0.03), 0.3 * half)).clamp_min(0)
            lin = torch.where(axe, torch.maximum(torch.minimum(loc, hin), -hin), loc)
            hout = half + 0.03
            inside = ((loc.abs() < hout) | ~axe).all(-1)
            pen = torch.where(axe, hout - loc.abs(), torch.full_like(loc, 1e3))
            ia = pen.argmin(-1, keepdim=True)
            sgn = torch.where(loc.gather(2, ia) >= 0, 1.0, -1.0)
            lout = loc.scatter(2, ia, sgn * hout.gather(2, ia))
            lout = torch.where(inside[..., None], lout, loc)
            back = lambda l_: pp + torch.stack([cy * l_[..., 0] - sy * l_[..., 1], sy * l_[..., 0] + cy * l_[..., 1], l_[..., 2]], -1)  # noqa: E731
            t1, t2 = (typ == 1)[:, None, None], (typ == 2)[:, None, None]
            proj = torch.where(t1, inball, torch.where(t2, back(lin), back(lout)))
            allk = ((typ == 1) | (typ == 2) | (typ == 3))[:, None]
            pre = val[:, None] & (F_ < a_[:, None])                         # before the interval: a share of the way there,
            wpre = (float(s) / (a_[:, None] - F_ + s).float()).clamp(max=1.0)[..., None]   # arriving by its first frame
            q2 = torch.where((on & allk)[..., None], proj, torch.where((pre & allk)[..., None], q + (proj - q) * wpre, q))
            # reach: not met yet on the interval's earlier frames -> towards the target, arriving by the middle
            rj = R.gather(2, chj[:, None, :].expand(P, n, 3)) + refj[:, None]   # (P,n,3) the joint's frames
            dist = ((rj - p[:, None]) * ax.float()[:, None]).norm(dim=-1)
            inint = (t[None] >= a0[:, None]) & (t[None] <= b0[:, None]) & grid[None]   # (met: on the interval itself)
            metc = torch.cummax((inint & (dist <= tol[:, None])).int(), 1).values.bool()  # met at or before each frame
            met = metc[:, fprev] & (F_ > 0)                                 # (P,J) before f
            pend = val[:, None] & ~met & (F_ <= b_[:, None])
            tarr = torch.maximum(F_.expand(P, J), ((a_ + b_) // 2)[:, None])
            w = (float(s) / (tarr - F_ + s).float()).clamp(max=1.0)[..., None]
            q2 = torch.where((pend & (typ == 0)[:, None])[..., None], q + (inball - q) * w, q2)
            if fade_on:                                                     # (weak_base >= 3) faded near the joint's prescribed frames
                pres = om.gather(2, chj[:, None, :].expand(P, n, 3)).any(-1)    # (P,n)
                q2 = q + (q2 - q) * fade(pres)[..., None]
            b = b.scatter(2, cj, q2 - refj[:, None])
            # heading kinds (the pelvis heading channel 3, continuous: changed by the wrapped difference)
            h = b[..., 3]
            pel = ref[:, 0][:, None] + b[..., 0:3]
            yw = wk["yaw"][:, k]
            th = torch.where((typ == 6)[:, None], torch.atan2(p[:, None, 1] - pel[..., 1], p[:, None, 0] - pel[..., 0]) + math.pi / 2, yw[:, None])
            dh = wwrap(h - th)
            hc = h - dh + torch.maximum(torch.minimum(dh, 0.7 * tol[:, None]), -0.7 * tol[:, None])
            hr = R[:, :, 3]
            methc = torch.cummax((inint & (wwrap(hr - yw[:, None]).abs() <= tol[:, None])).int(), 1).values.bool()
            meth = methc[:, fprev] & (F_ > 0)
            pendh = val[:, None] & ~meth & (F_ <= b_[:, None]) & (typ == 5)[:, None]
            hk = ((typ == 4) | (typ == 6))[:, None]
            h2 = torch.where(on & hk, hc, torch.where(pre & hk, h + (hc - h) * wpre[..., 0], h))
            h2 = torch.where(pendh, h + (hc - h) * w[..., 0], h2)
            if fade_on:
                h2 = h + (h2 - h) * fade(om[..., 3])
            b = torch.cat([b[..., :3], h2[..., None], b[..., 4:]], -1)
        return b

    def _weak_frame(self, X, cond, f):
        """(P,) how far frame f of X (P,n,C) standardized is from meeting the window's every-frame weak conditions active on
        it (hold, region_in / region_out, heading, face; weak.frame_violation), summed (m / rad)."""
        from fulldexart.priors.models.weak import EXISTS, frame_violation, traj_raw
        wk = cond["weak"]
        pts, hd = traj_raw(X[:, f:f + 1] * self.scale[1], cond)
        v = frame_violation(wk, pts, hd)[:, 0].clamp_min(0)                # (P,K)
        on = wk["valid"] & (wk["typ"] != EXISTS[0]) & (wk["typ"] != EXISTS[1]) & (wk["a"] <= f) & (wk["b"] >= f)
        return (v * on.float()).sum(-1)

    def _cw(self, x):
        """Differences (...,C): the circular channels wrapped to (-pi, pi] (the short way round)."""
        return torch.where(self.angm, wrap(x), x) if self._host()[5] else x      # (host flag: any circular channel)

    def _task_feat(self, cond):
        """(P,n,2C + TASK_EXTRA) per-frame features of the prescribed quantities (cond["tobs"]): the standardized values
        where prescribed (else 0), the masks, and the other prescribed quantities."""
        t = cond["tobs"]
        return torch.cat([torch.where(t["om"], t["ov"] / self.scale[1], torch.zeros_like(t["ov"])), t["om"].float(), t["rest"]], -1)

    def _tbase(self, R, om, js, cond=None):
        """Per-channel Hermite bases.  R (P,n,C) raw frames (the level's earlier frames, the coarser levels' and every
        prescribed value filled), om (P,n,C) prescribed, level positions js -> bases (P,len(js),C) and the network's extra
        inputs (P,len(js),2C): the base's change from the previous level frame and the time to each channel's next known
        frame.  As _hermite, with each channel's known frames the coarser levels' plus its prescribed ones: the curve runs
        from the channel's latest value before the frame (the previous level frame, or a prescribed value after it) to its
        next known value; without prescribed values it is _hermite exactly.  With weak_base > 0 and weak conditions in
        cond, the bases are moved into them (_weak_shape)."""
        P, n, C = R.shape
        dev, s = R.device, self.s
        K = om | self.kmask[None, :, None]
        t = torch.arange(n, device=dev)[None, :, None].expand(P, n, C)
        prevK = torch.cummax(torch.where(K, t, torch.full_like(t, -1)), 1).values               # last known frame <= t
        nextK = torch.flip(torch.cummin(torch.flip(torch.where(K, t, torch.full_like(t, n)), [1]), 1).values, [1])   # first >= t
        at = lambda T_, idx: T_.gather(1, idx[:, None, :])[:, 0]           # noqa: E731  (P,C) at per-channel frames
        sc = self.scale[1]
        out, ex = [], []
        frh = self._host()[1]                                              # (host copies)
        for j in js:
            f = frh[j]
            fp = torch.maximum(prevK[:, f - 1], torch.full((P, C), f - s, device=dev, dtype=torch.long))
            has0 = fp >= s
            fq = (fp - s).clamp_min(0)
            fp2 = torch.maximum(at(prevK, fq), (fq // s) * s)              # a value at least one level step before it
            fk = nextK[:, f]                                               # next known at or after f (f itself if prescribed)
            kp = at(prevK, fk - 1)
            hasn = fk < n - 1
            kn = at(nextK, (fk + 1).clamp_max(n - 1))
            p0, p1r = at(R, fp), at(R, fk)
            p1 = p0 + self._cw(p1r - p0)                                   # circular channels: the short way round
            r = (fk - fp).float() / s
            u = (f - fp).float() / (fk - fp).float()
            v0 = torch.where(has0, self._cw(p0 - at(R, fp2)) / ((fp - fp2).clamp_min(1).float() / s), (p1 - p0) / r)
            v1 = torch.where(hasn, self._cw(at(R, kn) - at(R, kp)) / ((kn - kp).clamp_min(1).float() / s),
                             self._cw(p1r - at(R, kp)) / ((fk - kp).clamp_min(1).float() / s))
            h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
            b = h00 * p0 + h10 * r * v0 + h01 * p1 + h11 * r * v1
            out.append(b)
            ex.append((R[:, f - s], (fk - f).float() / self.S))
        Bs = torch.stack(out, 1)
        if getattr(self, "weak_base", 0) and cond is not None and cond.get("weak") is not None:   # weak conditions: the bases
            Bs = self._weak_shape_fast(Bs, R, cond, self._fs(js, dev), om)   # moved into them
        exs = []
        for q_, (rp, tk) in enumerate(ex):
            b = Bs[:, q_]
            exs.append(torch.cat([self._cw(b - rp) / sc, tk] + ([]) + ([]), -1))
        return Bs, torch.stack(exs, 1)

    def nll_x(self, x1, cond):
        """(P,) -log p of this level's frames given the coarser ones and the prescribed quantities (cond["tobs"]), in the
        raw plan coordinates: the density of the free channels given the prescribed ones.  In training with hist_noise > 0
        (the levels of the "body" hierarchy), the history the network sees is noisy and the targets are clean."""
        X = self.dense(x1, cond)
        P, i = X.shape[0], self.ml - 1
        R = X * self.scale[1]
        om = cond["tobs"]["om"]
        Rin = R                                                         # the history the network conditions on
        hn = float(getattr(self, "hist_noise", 0.0)) if self.training else 0.0
        if hn > 0:                                                      # (training only: the level's own free frames
            fr_free = self.fr[1:][~self.known[1:]]                      # perturbed by hn x a typical step, the targets
            mfree = torch.zeros(self.n, dtype=torch.bool, device=X.device)   # clean: drifts in the model's own draws are
            mfree[fr_free] = True                                       # steered back, not continued)
            Rin = R + torch.randn_like(R) * hn * self.dscale * (mfree[None, :, None] & ~om).float()
        base, extra = self._tbase(Rin, om, range(1, self.ml), cond)
        h = self._hidden(X if hn <= 0 else Rin / self.scale[1], cond, i, extra)
        d = self._cw(R[:, self.fr[1:]] - base) / self.dscale
        kn = om[:, self.fr[1:]]                                           # the prescribed channels of each position
        hf, df, kf = h.reshape(P * i, -1), d.reshape(P * i, self.nch), kn.reshape(P * i, self.nch)
        nll, seen = 0.0, []
        for b, idx in enumerate(self.blocks_idx):                          # prescribed blocks: given, no term
            hb = self.bproj[b](torch.cat([hf] + ([df[:, seen].clamp(-30, 30)] if seen else []), -1))
            nb = (_wrapped_nll(self.bheads[b], hb, df[:, idx], 2 * math.pi / float(self.dscale[idx[0]])) if self.bwrap[b]
                  else self.bheads[b].nll(hb, df[:, idx]))
            nll = nll + nb * (~kf[:, idx].all(-1)).float()
            seen = seen + idx
        free = (~self.known[1:])[None].float()
        jac = ((~kn).float() * torch.log(self.dscale)).sum(-1)
        return ((nll.view(P, i) + jac) * free).sum(1)

    def log_prob(self, s, A, B, ctx, **kw):
        """(P,) log density of this level's frames given the real coarser ones (nats, raw plan coordinates)."""
        cond = self.condition(A, B, ctx)
        return -self.nll_x(self.encode(s, cond), cond)

    @torch.no_grad()
    def fill(self, X, cond, temperature=1.0, hier=None):
        """X (P,n,C) standardized with the coarser frames known -> a copy with this level's frames drawn, left to right.
        On each frame the prescribed channels (cond["tobs"]) are set and the other blocks drawn in turn, each from its
        mixture given the blocks before it.  temperature: a number, or a dict of group temperatures "pelvis", "feet",
        "wrists" (a group not given takes "plan", else "body", else 0).  hier (the HierPlan) carries the sampling options:
        hier.still (a free wrist kept still relative to the pelvis over an interval; generation window key "still"): mode
        "resample" draws the wrist's blocks K times and keeps one with weight exp(-lam * speed), mode "gauss" draws them
        from the wrist block's mixture multiplied by exp(-lam * speed^2); hier.weak_frame_tries: a frame that misses an
        every-frame weak condition active on it has its blocks drawn again, up to that many times, keeping the least
        violation (cheap: only the blocks' heads run again, not the network)."""
        from fulldexart.priors.models.fastsample import check as fs_check                           # deferred checks (fastsample)
        from fulldexart.priors.models.fastgraph import dix
        X = X.clone()
        sc = self.scale[1]
        npb = sum(1 for idx in self.blocks_idx if max(idx) < NCH + 6 * 1)  # the plan channels' blocks come first

        def group(b):                                                       # pelvis (pos, height, heading), feet (ankles,
            idx = self.blocks_idx[b]                                        # orientations), wrists; any later block: "body"
            if max(idx) <= 3:
                return "pelvis"
            if max(idx) <= 15:
                return "feet"
            return "wrists" if b < npb else "body"
        if isinstance(temperature, dict):                                   # {"plan": T} sets pelvis / feet / wrists
            tg = {g: temperature.get(g, temperature.get("plan", temperature.get("body", 0.0))) for g in ("pelvis", "feet", "wrists")}
            tg["body"] = temperature.get("body", temperature.get("plan", 0.0))
            Tb = lambda b: tg[group(b)]                                     # noqa: E731
        else:
            Tb = lambda b: temperature                                      # noqa: E731
        om, ov = cond["tobs"]["om"], cond["tobs"]["ov"]
        X = torch.where(om, ov / sc, X)
        extras = []
        # host copies: the level's frames / known flags, and per frame whether every channel of every window is
        # prescribed (om is fixed during the fill: read from the device once)
        _, frh, knh, kfrh, nxth, _ = self._host()
        om_all = om.flatten(2).all(-1).all(0).tolist() if om.dim() >= 3 else None
        for i in range(1, self.ml):
            base_i, ex_i = self._tbase(X * sc, om, [i], cond)
            extras.append(ex_i)
            f = frh[i]
            kn = om[:, f]
            if knh[i] or (om_all[f] if om_all is not None else bool(kn.all())):
                continue
            h = self._hidden(X, cond, i, torch.cat(extras, 1))[:, -1]
            xk = (ov[:, f] - base_i[:, 0]) / self.dscale
            stg_ = None
            st_g = getattr(hier, "still", None) if hier is not None else None
            if st_g is not None and st_g.get("mode") == "gauss":
                # hier.still, mode "gauss": the free wrist drawn from its block's mixture (the model's density at
                # temperature 1) multiplied by exp(-lam * speed^2), speed = how fast the wrist moves relative to the pelvis
                # (its offset carried with the pelvis' turn) since this level's previous frame - a Gaussian tilt, exact
                # per component (tilted means and covariances, weights times each component's likelihood of the still
                # position) - then drawn as the head draws (the same random numbers)
                on_g = (st_g["j"] > 0) & (st_g["a"] <= f) & (f <= st_g["b"])
                if bool(on_g.any()):
                    sg_ = int(st_g["j"][on_g][0])                               # 1 left / 2 right (one side per frame)
                    on_g = on_g & (st_g["j"] == sg_)
                    wc_ = list(CH_SIDE["wr"][sg_ - 1])
                    blk_ = next(b_ for b_, ix_ in enumerate(self.blocks_idx) if list(ix_) == wc_)
                    fp_g = frh[i - 1]
                    k_g = 2.0 * (30.0 / float(f - fp_g)) ** 2                  # lam * speed^2 = lam * k_g / 2 * |dx|^2

                    def stg_sample(b, hb, T, d, rows, _on=on_g, _wc=wc_, _s=sg_, _fp=fp_g, _k=k_g):
                        from fulldexart.priors.models.fastsample import cat_logits as _cat
                        r_ = torch.arange(d.shape[0], device=d.device) if rows is None else rows
                        on = _on[r_]
                        wcs = dix(_wc, d.device)
                        raw_f = base_i[r_, 0] + d * self.dscale                 # the pelvis blocks precede the wrist's
                        raw_p = X[r_, _fp] * sc
                        pel0, wr0 = cond["rb"]["pel"][r_, 0], cond["rb"]["wr"][r_, 0, _s - 1]
                        pf_, pp_ = pel0 + raw_f[:, 0:3], pel0 + raw_p[:, 0:3]
                        v_ = (wr0 + raw_p[:, wcs]) - pp_                         # the wrist's offset from the pelvis
                        dh = wrap(raw_f[:, 3] - raw_p[:, 3])                     # turned with the pelvis' heading
                        c_, s_ = torch.cos(dh), torch.sin(dh)
                        v2 = torch.stack([c_ * v_[:, 0] - s_ * v_[:, 1], s_ * v_[:, 0] + c_ * v_[:, 1], v_[:, 2]], -1)
                        dstar = ((pf_ + v2 - wr0) - base_i[r_, 0][:, wcs]) / self.dscale[wcs]     # (R,3) the still draw
                        lam_r = torch.where(on, st_g["lam"][r_], torch.zeros_like(st_g["lam"][r_]))
                        prec = (lam_r * _k)[:, None] * self.dscale[wcs][None] ** 2               # (R,3) d units
                        anc_ = st_g.get("anchor")
                        if anc_ is not None and "lam_a" in st_g:                 # + lam_a * |offset - the anchor's offset|^2
                            an = anc_[r_, f] if anc_.dim() == 3 else anc_[r_]    # (per frame: where the held arm puts it;
                            ramp_ = ((f - st_g["a"][r_] + 1).float() / 8.0).clamp(0.0, 1.0)   # eased in over 8 frames;
                            ca_, sa_ = torch.cos(raw_f[:, 3]), torch.sin(raw_f[:, 3])   # frame's heading): one Gaussian with
                            va_ = torch.stack([ca_ * an[:, 0] - sa_ * an[:, 1], sa_ * an[:, 0] + ca_ * an[:, 1], an[:, 2]], -1)
                            dsa_ = ((pf_ + va_ - wr0) - base_i[r_, 0][:, wcs]) / self.dscale[wcs]   # the speed term
                            la_ = torch.where(on, st_g["lam_a"][r_] * ramp_, torch.zeros_like(st_g["lam_a"][r_]))
                            pa_ = (2.0 * la_)[:, None] * self.dscale[wcs][None] ** 2
                            dstar = (prec * dstar + pa_ * dsa_) / (prec + pa_).clamp_min(1e-12)
                            prec = prec + pa_
                        hd_ = self.bheads[b]
                        logits, mu, L = hd_.params(hb)
                        S = L @ L.transpose(-1, -2)
                        Sinv = torch.linalg.inv(S)
                        Pm = torch.diag_embed(prec)[:, None]                                     # (R,1,3,3)
                        Sp = torch.linalg.inv(Sinv + Pm)
                        Sp = 0.5 * (Sp + Sp.transpose(-1, -2))
                        mup = (Sp @ (Sinv @ mu[..., None] + Pm @ dstar[:, None, :, None]))[..., 0]
                        Ssum = S + torch.diag_embed(1.0 / prec.clamp_min(1e-9))[:, None]
                        df_ = (dstar[:, None] - mu)[..., None]
                        logN = -0.5 * (df_.transpose(-1, -2) @ torch.linalg.solve(Ssum, df_))[..., 0, 0] - 0.5 * torch.logdet(Ssum)
                        logw = F.log_softmax(logits, -1) + torch.where(on[:, None], logN, torch.zeros_like(logN))
                        kk_ = _cat(logw / hd_.logit_T)
                        ix_ = torch.arange(hb.shape[0], device=hb.device)
                        eps = torch.randn(hb.shape[0], hd_.d, 1, device=hb.device) * T
                        Lp = torch.linalg.cholesky(Sp)
                        out = mup[ix_, kk_] + (Lp[ix_, kk_] @ eps).squeeze(-1)
                        out = hd_._pick(logw, mup, T, out)
                        if rows is None and bool(on.any()):                      # (stats, the frame's own draws only: the speed
                            sp_ = lambda dd_: (((wr0 + base_i[r_, 0][:, wcs] + dd_ * self.dscale[wcs]) - pf_ - v2).norm(dim=-1)   # noqa: E731
                                               * (30.0 / float(f - _fp)))        # of the untilted heaviest component's mean
                            m0_ = mu[ix_, logits.argmax(-1)]                     # (no random draw) and of the kept draw)
                            st_g["n"] = st_g.get("n", 0) + int(on.sum())
                            st_g["phi_first"] = st_g.get("phi_first", 0.0) + float(sp_(m0_)[on].sum())
                            st_g["phi"] = st_g.get("phi", 0.0) + float(sp_(out)[on].sum())
                        return out
                    stg_ = {"blk": blk_, "sample": stg_sample}

            def draw(d, b0, rows=None):
                """d (R,C) with the blocks before b0 set (rows: a subset of the windows) -> d with the blocks from b0 on
                    drawn (blocks whose channels are all prescribed: set), and the shift of their bases from base_i (zeros)."""
                hh = h if rows is None else h[rows]
                kk, xx = (kn, xk) if rows is None else (kn[rows], xk[rows])
                seen = [c for idx in self.blocks_idx[:b0] for c in idx]
                shift = torch.zeros_like(d)
                for b, idx_l in enumerate(self.blocks_idx[b0:], b0):        # prescribed blocks set, the others drawn
                    idx = dix(idx_l, d.device)                              # (cached device index tensors)
                    hb = self.bproj[b](torch.cat([hh] + ([d[:, dix(seen, d.device)].clamp(-30, 30)] if seen else []), -1))
                    if stg_ is not None and b == stg_["blk"]:               # (still, "gauss": the tilted draw)
                        dd = stg_["sample"](b, hb, Tb(b), d, rows)
                    else:
                        dd = self.bheads[b].sample(hb, Tb(b))
                    if self.bwrap[b]:                                      # a draw of the wrapped mixture: wrap the draw
                        dd = wrap(dd * self.dscale[idx]) / self.dscale[idx]
                    d[:, idx] = torch.where(kk[:, idx].all(-1, keepdim=True), xx[:, idx], dd)
                    seen = seen + idx_l
                return d, shift
            d, shf = draw(h.new_zeros(h.shape[0], self.nch), 0)
            X[:, f] = torch.where(kn, ov[:, f] / sc, self._cw(base_i[:, 0] + d * self.dscale + shf) / sc)
            st_ = getattr(hier, "still", None) if hier is not None else None
            if st_ is not None and st_.get("mode", "resample") == "resample":
                # hier.still, mode "resample": the plan's own draws tilted towards a still free wrist: on a row's frames
                # inside its interval the wrist's block (and the blocks after it) is drawn K times from the heads and one
                # draw kept with weight exp(-lam * phi), phi = the wrist's speed relative to the pelvis since this level's
                # previous frame (m/s) - the frame then follows p(plan) exp(-lam * phi): the likelihood is the model's (its
                # own draws, the earlier blocks kept), the motion is penalised
                on_ = (st_["j"] > 0) & (st_["a"] <= f) & (f <= st_["b"])
                if bool(on_.any()):
                    from fulldexart.priors.models.weak import traj_raw as _traj
                    fp_ = frh[i - 1]
                    rr_ = torch.arange(X.shape[0], device=X.device)
                    jj_ = st_["j"].clamp(1, 2)                                     # weak.JOINTS: 1 left / 2 right wrist
                    pp_ = _traj(X[:, fp_:fp_ + 1] * sc, cond)[0][:, 0]             # (P,5,3) window frame
                    relp_ = pp_[rr_, jj_] - pp_[:, 0]

                    def phi_(xf_):
                        p_ = _traj(xf_[:, None] * sc, cond)[0][:, 0]
                        return ((p_[rr_, jj_] - p_[:, 0]) - relp_).norm(dim=-1) * (30.0 / float(f - fp_))
                    wblk_ = {s_ + 1: next(b_ for b_, ix_ in enumerate(self.blocks_idx) if list(ix_) == list(CH_SIDE["wr"][s_]))
                             for s_ in (0, 1)}
                    b0_ = min(wblk_[int(s_)] for s_ in torch.unique(jj_[on_]).tolist())
                    cm_ = torch.zeros(self.nch, dtype=torch.bool, device=X.device)
                    cm_[[c_ for ix_ in self.blocks_idx[b0_:] for c_ in ix_]] = True   # the redrawn channels
                    T_st, Tb_prev = st_.get("T"), Tb
                    if T_st is not None:                                            # (the redraws' own temperature)
                        Tb = lambda b, _t=float(T_st), _p=Tb_prev: _t if b >= b0_ else _p(b)   # noqa: E731
                    X0_, d0_ = X[:, f].clone(), d.clone()
                    cX_, cD_ = ([X0_], [d0_]) if T_st is None else ([], [])
                    while len(cX_) < max(int(st_["K"]), 1):
                        d2_, sh2_ = draw(d0_.clone(), b0_)
                        sh2_ = torch.where(cm_, sh2_, shf)
                        cX_.append(torch.where(kn, ov[:, f] / sc, self._cw(base_i[:, 0] + d2_ * self.dscale + sh2_) / sc))
                        cD_.append(d2_)
                    Tb = Tb_prev
                    PH_ = torch.stack([phi_(x_) for x_ in cX_], 1)                 # (P,K)
                    if st_.get("greedy"):
                        k_ = PH_.argmin(1)
                    else:
                        k_ = torch.multinomial(torch.softmax(-st_["lam"][:, None] * PH_, 1), 1)[:, 0]
                    Xc_, Dc_ = torch.stack(cX_, 1)[rr_, k_], torch.stack(cD_, 1)[rr_, k_]
                    X[:, f] = torch.where(on_[:, None], Xc_, X0_)
                    d = torch.where(on_[:, None], Dc_, d0_)
                    phi_first_ = phi_(X0_)
                    st_["n"] = st_.get("n", 0) + int(on_.sum())
                    st_["phi_first"] = st_.get("phi_first", 0.0) + float(phi_first_[on_].sum())
                    st_["phi"] = st_.get("phi", 0.0) + float(PH_[rr_, k_][on_].sum())
            wft = int(getattr(hier, "weak_frame_tries", 0) or 0) if hier is not None else 0
            if wft > 0 and "weak" in cond:                                  # the frame given its every-frame weak conditions
                vf = self._weak_frame(X, cond, f)                           # (rejection: its blocks drawn again,
                for _ in range(wft):                                        # keeping the least violation)
                    bad = torch.nonzero(vf > 1e-6)[:, 0]
                    if len(bad) == 0:
                        break
                    d2, sh2 = draw(d[bad].clone(), 0, bad)
                    X2 = X[bad].clone()
                    X2[:, f] = torch.where(kn[bad], ov[bad, f] / sc, self._cw(base_i[bad, 0] + d2 * self.dscale + sh2) / sc)
                    v2 = self._weak_frame(X2, _rows(cond, bad, X.shape[0]), f)
                    better = v2 < vf[bad]
                    rb = bad[better]
                    X[rb, f], d[rb], vf[rb] = X2[better, f], d2[better], v2[better]
                self.weak_frame_left = getattr(self, "weak_frame_left", 0) + int((vf > 1e-6).sum())
        fs_check()                                                      # deferred checks (fastsample)
        return X


def _rows(v, rows, P):
    """A condition dict (nested dicts / tuples of tensors) restricted to the windows `rows` (tensors whose first dimension
    is the batch P)."""
    if torch.is_tensor(v):
        return v[rows] if v.dim() > 0 and v.shape[0] == P else v
    if isinstance(v, dict):
        return {k: _rows(x, rows, P) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return type(v)(_rows(x, rows, P) for x in v)
    return v


class HierPlan(nn.Module):
    """Levels of ARLevel models, coarse to fine, as one plan model: exact log-likelihood = the sum of the levels'.  The
    caller may set sampling options as attributes (still: see ARLevel.fill)."""

    def __init__(self, levels):
        super().__init__()
        self.levels = nn.ModuleList(levels)
        self.n = levels[0].n
        self.fk = levels[0].fk

    def condition(self, A, B, ctx, obs=None, boxes=None, weak=None):
        """End frames A / B (state dicts), ctx (P,8) the body proportions -> the levels' condition dict (PlanFM.condition).
        obs (a decoder observation dict, decoder.normalize_obs; world values): the prescribed quantities (cond["tobs"],
        ARLevel.task_obs).  weak: weak conditions (a weak token dict (P,K), world frame, frames of this window) ->
        cond["weak"] in the window frame, for the bases' shaping (ARLevel._weak_shape) and the rejection of sample.
        boxes is not used."""
        cond = self.levels[0].condition(A, B, ctx)
        lv0 = self.levels[0]
        if obs is not None:
            cond["tobs"] = lv0.task_obs(obs, cond)
        if weak is not None:                                                # (read by the bases' shaping when weak_base > 0
            from fulldexart.priors.models.weak import to_frame                                      # and by sample's rejection)
            cond["weak"] = to_frame({k: v.to(cond["feat"].device) for k, v in weak.items()}, cond["frame"], self.n)
        return cond

    def encode(self, s, cond):
        return self.levels[0].encode(s, cond)

    def decode(self, x, cond):
        return self.levels[0].decode(x, cond)

    def nll_x(self, x1, cond):
        return sum(lv.nll_x(x1, cond) for lv in self.levels)

    def log_prob(self, s, A, B, ctx, obs=None, **kw):
        cond = self.condition(A, B, ctx, obs)
        return -self.nll_x(self.encode(s, cond), cond)

    @torch.no_grad()
    def sample_x(self, cond, steps=None, gen=None, temperature=1.0):
        """The levels in turn draw their frames (ARLevel.fill) -> standardized frames 1..n-2 (P,n-2,C) (steps, gen: not
        used)."""
        P = cond["feat"].shape[0]
        X = self.levels[0].dense(cond["feat"].new_zeros(P, self.n - 2, self.levels[0].nch), cond)
        for lv in self.levels:
            X = lv.fill(X, cond, temperature, hier=self)
        return X[:, 1:-1]

    def weak_violation(self, X, cond):
        """Standardized frames 1..n-2 (P,n-2,C) -> (P,) the summed violation of the window's weak conditions (0: all met;
        weak.check) and (P,K) which are met."""
        from fulldexart.priors.models.weak import check, traj_raw
        lv0 = self.levels[0]
        pts, hd = traj_raw(lv0.dense(X, cond) * lv0.scale[1], cond)
        v, met = check(cond["weak"], pts, hd)
        return v.sum(-1), met

    @torch.no_grad()
    def sample(self, A, B, ctx, steps=None, gen=None, temperature=1.0, obs=None, boxes=None, weak=None, weak_tries=0,
               weak_frame_tries=0):
        """End frames A / B, ctx the body proportions, obs the prescribed quantities (condition) -> the world plan
        (decode).  temperature: as ARLevel.fill.  weak: weak conditions (condition); weak_frame_tries > 0: every frame
        that misses an every-frame condition active on it (hold, regions, heading, face) has its blocks drawn again, up
        to that many times, keeping the least violation (cheap: only the heads run again); weak_tries > 0: windows whose
        draw still misses one are drawn again whole, up to weak_tries times, keeping the draw with the least violation
        (self.weak_left: windows still missing one).  steps, gen and boxes are not used."""
        cond = self.condition(A, B, ctx, obs, boxes, weak)
        return self.decode(self.sample_x_weak(cond, temperature, weak_tries, weak_frame_tries), cond)

    @torch.no_grad()
    def sample_x_weak(self, cond, temperature=1.0, weak_tries=0, weak_frame_tries=0):
        """sample_x with the weak conditions' rejection (sample); self.weak_frame_left: frames still missing one."""
        self.weak_frame_tries = int(weak_frame_tries) if "weak" in cond else 0
        for lv in self.levels:
            lv.weak_frame_left = 0
        try:
            X = self._sample_x_weak(cond, temperature, weak_tries)
        finally:
            self.weak_frame_tries = 0
        self.weak_frame_left = sum(int(getattr(lv, "weak_frame_left", 0)) for lv in self.levels)
        return X

    def _sample_x_weak(self, cond, temperature, weak_tries):
        X = self.sample_x(cond, temperature=temperature)
        self.weak_left = 0
        if "weak" in cond and int(weak_tries) > 0:
            v, _ = self.weak_violation(X, cond)
            for _ in range(int(weak_tries)):
                bad = torch.nonzero(v > 1e-6)[:, 0]
                if len(bad) == 0:
                    break
                cb = _rows(cond, bad, X.shape[0])
                X2 = self.sample_x(cb, temperature=temperature)
                v2, _ = self.weak_violation(X2, cb)
                better = v2 < v[bad]
                X[bad[better]], v[bad[better]] = X2[better], v2[better]
            self.weak_left = int((v > 1e-6).sum())
        return X

    @classmethod
    def load(cls, paths, device="cpu"):
        return cls([PlanFM.load(p, device) for p in paths]).eval()
