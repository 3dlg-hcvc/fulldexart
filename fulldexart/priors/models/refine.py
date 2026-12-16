"""Motion segments: their world joints (joints, used by the motion prior's sampler), foot contacts (planted) and a
constrained refinement of a segment under a temporal prior (refine).

A segment is a dict of (B,F) tensors in the data world (Z up, floor z = 0): h (pelvis height), tilt (2),
rot (21,3 canonical local rotations), pos (pelvis xy), head (heading).  `refine` minimises

    constraint terms (Gaussian: wrists sigma 1 cm, hand orientations rot_sigma_deg, pelvis xy / height 2 cm,
          heading 3 deg, at given frames)
  + lam * temporal-prior NLL (motion, stride 1, target = last frame; or, when `p` is the any-order
          prior of motion_bridge, its NLL in the endpoints-first midpoint order)
  + gam * 1e-4 * squared joint-position acceleration
  + kap * foot-contact term: horizontal speed^2 of foot joints on frames where they are planted in the
          starting segment (height < 5 cm and speed < 0.3 m/s, soft), and depth^2 of any foot joint below the floor

over a cubic spline with a control point every `knot` frames (no high-frequency content can be added: the
temporal NLL alone has jittery optima).  Frames 0 and F-1 stay fixed.
"""
from __future__ import annotations

import numpy as np
import torch

from fulldexart.priors.models.fk import FK, orient
from fulldexart.priors.models.motion import MAX_DIM, NM

FPS = 30.0
WR = (20, 21)
FEET = (7, 8, 10, 11)        # ankles, feet (22-joint indices)


class Seq(torch.nn.Module):
    def __init__(self, init, fixed_mask, knot=1, pin_ends=False):
        super().__init__()
        self.knot = knot
        self.pin_ends = pin_ends     # spline: first / last control point = 0, so the delta is continuous into fixed ends
        F = next(iter(init.values())).shape[1]
        self.init = {k: v.clone() for k, v in init.items()}
        self.m = fixed_mask
        if knot > 1:
            nk = (F - 1) // knot + 1
            self.v = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.zeros(v.shape[0], nk, *v.shape[2:], device=v.device)) for k, v in init.items()})
            t = torch.arange(F, device=next(iter(init.values())).device, dtype=torch.float32) / knot
            self.i0 = t.floor().long().clamp(max=nk - 2); self.u = (t - self.i0.float())
        else:
            self.v = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone()) for k, v in init.items()})

    def _spline(self, c):
        if self.pin_ends:
            z = torch.zeros_like(c[:, :1])
            c = torch.cat([z, c[:, 1:-1], z], 1)
        P = torch.cat([2 * c[:, :1] - c[:, 1:2], c, 2 * c[:, -1:] - c[:, -2:-1]], 1)
        i, u = self.i0, self.u.view(1, -1, *([1] * (c.dim() - 2)))
        p0, p1, p2, p3 = P[:, i], P[:, i + 1], P[:, i + 2], P[:, i + 3]
        return 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)

    def get(self):
        out = {}
        for k, p in self.v.items():
            m = self.m.view(1, -1, *([1] * (self.init[k].dim() - 2)))
            val = self.init[k] + self._spline(p) if self.knot > 1 else p
            out[k] = torch.where(m, self.init[k], val)
        return out


def joints(fk, s, rotations=False):
    """World joints (B,F,22,3) of a segment (and global joint rotations (B,F,22,3,3) with rotations=True)."""
    B, F = s["h"].shape
    go = orient(s["head"], s["tilt"]).reshape(B * F, 3)
    out = fk(go, s["rot"].reshape(B * F, 21, 3), rotations=rotations)
    J, G = out if rotations else (out, None)
    J = J.view(B, F, 22, 3) + torch.cat([s["pos"], s["h"][..., None]], -1)[:, :, None]
    return (J, G.view(B, F, 22, 3, 3)) if rotations else J


def motion_nll(p, s, ctx, tgt):
    """Sum over frames 1..F-1 of the temporal NLL (stride 1, sliding windows of N+1, >= N/2 history)."""
    tok, lj = p.tokens(s["h"][..., None], s["tilt"], s["rot"])
    B, F = s["h"].shape
    N = p.net.N
    tot = tok.new_zeros(B)
    st = 0
    while True:
        e = min(F, st + N + 1)
        n = e - st
        tg = None
        if tgt is not None:
            tg = dict(tgt, steps=torch.full((B,), F - 1 - st, device=tok.device, dtype=torch.long),
                      on=torch.ones(B, dtype=torch.bool, device=tok.device))
        h, d, prev, scale = p.window_inputs(tok[:, st:e], s["pos"][:, st:e], s["head"][:, st:e],
                                            torch.ones(B, dtype=torch.long, device=tok.device), ctx, tg)
        M = B * (n - 1)
        nl = p.frame_nll(h[:, :-1].reshape(M, -1), d.reshape(M, NM, MAX_DIM), prev.reshape(M, NM, MAX_DIM),
                         (scale if scale.dim() == 4 else scale[:, None].expand(-1, n - 1, -1, -1)).reshape(M, NM, MAX_DIM), lj[:, st + 1:e].reshape(M, -1)).sum(-1).view(B, n - 1)
        k0 = 0 if st == 0 else N // 2 - 1
        tot = tot + nl[:, k0:].sum(1)
        if e == F:
            break
        st += N // 2
    return tot


def bridge_nll(p, s, ctx):
    """Sum over frames 1..F-1 of the any-order temporal prior's NLL (motion_bridge) in the endpoints-first
    recursive-midpoint order: every frame scored given both keyframes and the frames already placed between them
    (one parallel pass).  F <= the model's window (97 frames)."""
    from fulldexart.priors.models.motion_bridge import dyadic_ranks
    tok, lj = p.tokens(s["h"][..., None], s["tilt"], s["rot"])
    B, F = s["h"].shape
    rank = dyadic_ranks(F, tok.device)[None].expand(B, -1).contiguous()
    valid = torch.ones(B, F, dtype=torch.bool, device=tok.device)
    stride = torch.ones(B, dtype=torch.long, device=tok.device)
    return p.sequence_nll(tok, lj, s["pos"], s["head"], stride, ctx, rank, valid).sum((1, 2))


def planted(J, h0=0.05, v0=0.3):
    """(B,F,4) soft contact weights of the foot joints from joint positions (B,F,22,3)."""
    f = J[:, :, list(FEET)]
    sp = torch.zeros_like(f[..., 0])
    sp[:, 1:] = (f[:, 1:, :, :2] - f[:, :-1, :, :2]).norm(dim=-1) * FPS
    sp[:, 0] = sp[:, 1]
    return torch.sigmoid((h0 - f[..., 2]) / 0.01) * torch.sigmoid((v0 - sp) / 0.05)


def refine(p, init, ctx, wrist_targets=None, wrist_mask=None, root_targets=None, root_mask=None, lam=0.1, gam=10.0,
           kap=0.0, knot=4, steps=400, lr=0.01, contacts=None, fk=None, hand_rot_targets=None, hand_rot_mask=None,
           rot_sigma_deg=10.0, pin_ends=False):
    """init: segment dict (B,F); wrist_targets (B,F,22,3) world joints with wrist_mask (B,F,22) {0,1};
    root_targets dict(pos (B,F,2), h (B,F), head (B,F)) with root_mask (B,F); contacts (B,F,4) planted weights
    (default: from the starting segment when kap > 0); hand_rot_targets (B,F,2,3,3) world rotations of the
    left / right wrist joints (the hand frame) with hand_rot_mask (B,F,2), Gaussian in the angle with
    rot_sigma_deg (||R - R*||_F^2 = 4 (1 - cos angle) ~ 2 angle^2); pin_ends: zero spline delta at frames 0 / F-1
    (without it the free end control points put a step between the fixed end frame and its neighbour).
    -> refined segment dict."""
    fk = fk or FK(init["h"].device).to(init["h"].device)
    B, F = init["h"].shape
    dev = init["h"].device
    fixed = torch.zeros(F, dtype=torch.bool, device=dev); fixed[0] = fixed[-1] = True
    S = Seq(init, fixed, knot, pin_ends=pin_ends).to(dev)
    opt = torch.optim.Adam(S.parameters(), lr=lr)
    tok_b, _ = p.tokens(init["h"][:, -1, None], init["tilt"][:, -1], init["rot"][:, -1])
    tgt = {"tok": tok_b, "pos": init["pos"][:, -1], "head": init["head"][:, -1]}
    if kap > 0 and contacts is None:
        with torch.no_grad():
            contacts = planted(joints(fk, init))
    for _ in range(steps):
        s = S.get()
        if hand_rot_targets is not None:
            J, G = joints(fk, s, rotations=True)
        else:
            J = joints(fk, s)
        loss = torch.zeros(B, device=dev)
        if hand_rot_targets is not None:
            d2 = ((G[:, :, list(WR)] - hand_rot_targets) ** 2).sum((-1, -2)) / 2        # ~ angle^2
            loss = loss + (d2 * hand_rot_mask).sum((1, 2)) / (2 * np.radians(rot_sigma_deg) ** 2)
        if wrist_targets is not None:
            loss = loss + (((J - wrist_targets) ** 2).sum(-1) * wrist_mask).sum((1, 2)) / (2 * 0.01 ** 2)
        if root_targets is not None:
            loss = loss + (((s["pos"] - root_targets["pos"]) ** 2).sum(-1) * root_mask).sum(1) / (2 * 0.02 ** 2)
            loss = loss + (((s["h"] - root_targets["h"]) ** 2) * root_mask).sum(1) / (2 * 0.02 ** 2)
            dh = torch.atan2(torch.sin(s["head"] - root_targets["head"]), torch.cos(s["head"] - root_targets["head"]))
            loss = loss + ((dh ** 2) * root_mask).sum(1) / (2 * np.radians(3) ** 2)
        if lam > 0:
            loss = loss + lam * (bridge_nll(p, s, ctx) if hasattr(p, "sequence_nll") else motion_nll(p, s, ctx, tgt))
        if gam > 0:
            acc = (J[:, 2:] - 2 * J[:, 1:-1] + J[:, :-2]) * FPS * FPS
            loss = loss + gam * (acc ** 2).sum((1, 2, 3)) * 1e-4
        if kap > 0:
            f = J[:, :, list(FEET)]
            vel = (f[:, 1:, :, :2] - f[:, :-1, :, :2]) * FPS
            loss = loss + kap * ((vel ** 2).sum(-1) * contacts[:, 1:]).sum((1, 2))
            loss = loss + kap * 100.0 * (torch.relu(-f[..., 2]) ** 2).sum((1, 2))
        opt.zero_grad(); loss.sum().backward(); opt.step()
    return {k: v.detach() for k, v in S.get().items()}


def lowpass(p, s, cutoff=6.0, order=4):
    """Zero-phase Butterworth low-pass of a segment in the temporal prior's chart tokens and root position /
    heading; the end frames are restored exactly by a linear correction.  Applied after `refine`, it removes the
    residual jitter."""
    from scipy.signal import butter, filtfilt
    B, F = s["h"].shape
    tok, _ = p.tokens(s["h"][..., None], s["tilt"], s["rot"])
    b, a_ = butter(order, cutoff / (FPS / 2))
    out = {}
    for k, x in (("tok", tok), ("pos", s["pos"]), ("head", s["head"])):
        xn = x.detach().cpu().numpy()
        y = filtfilt(b, a_, xn, axis=1, padlen=min(3 * max(len(a_), len(b)), F - 1), padtype="odd")
        w = np.linspace(0, 1, F).reshape((1, F) + (1,) * (xn.ndim - 2))
        y = y + (1 - w) * (xn[:, :1] - y[:, :1]) + w * (xn[:, -1:] - y[:, -1:])
        out[k] = torch.as_tensor(y, dtype=x.dtype, device=x.device)
    h, tilt, rot = p.charts.from_tokens(out["tok"].reshape(B * F, *out["tok"].shape[2:]))
    return {"h": h.view(B, F), "tilt": tilt.view(B, F, 2), "rot": rot.view(B, F, 21, 3), "pos": out["pos"], "head": out["head"]}
