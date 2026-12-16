"""The wrist comfort model: an exact density of the wrist pose relative to the stance (pelvis position and heading),

    c(H) = -log p(H | stance, body proportions, feet planted)

the wrist comfort cost, which ranks grasp placements and stances before any body is solved.  The body is
marginalised out: pelvis height, legs, spine and arm are whatever mocap people do to put the hand there.

H = the SMPL-X wrist joint (20 left / 21 right) of the neutral skeleton: world position and world rotation of the
joint frame.  Features (6): position in the pelvis heading frame (x, y planar relative to the pelvis, z absolute
above the floor), and the rotation R_head^T R_wrist in a log chart about that side's mean hand orientation.  The
density is a conditional neural spline flow (zuko) with the SO(3) log-Jacobian, so it is a density on
R^3 x SO(3) in nats.  Both hands are modelled with a side flag (training data mirrored for augmentation; queries
are not mirrored, because the neutral skeleton's left and right bone offsets differ enough to move a mirrored
hand by ~2 cm).  Context: standardised body proportions (8), feet planted, side (0 right, 1 left).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from fulldexart.priors.models.state import log_jacobian, quat_to_rotvec


def rotmat_to_quat(Rm):
    """(…,3,3) -> (…,4) xyzw with w >= 0 (Shepperd's method: stable for every rotation; differentiable per branch)."""
    m00, m11, m22 = Rm[..., 0, 0], Rm[..., 1, 1], Rm[..., 2, 2]
    tr = m00 + m11 + m22
    if torch.is_grad_enabled() and Rm.requires_grad:
        # with autograd the direct expressions: a shared subexpression would sum its gradients in another order (equal
        # up to rounding, not bitwise)
        cands = [
            torch.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1], 1 + tr], -1),
            torch.stack([1 + m00 - m11 - m22, Rm[..., 0, 1] + Rm[..., 1, 0], Rm[..., 0, 2] + Rm[..., 2, 0], Rm[..., 2, 1] - Rm[..., 1, 2]], -1),
            torch.stack([Rm[..., 0, 1] + Rm[..., 1, 0], 1 - m00 + m11 - m22, Rm[..., 1, 2] + Rm[..., 2, 1], Rm[..., 0, 2] - Rm[..., 2, 0]], -1),
            torch.stack([Rm[..., 0, 2] + Rm[..., 2, 0], Rm[..., 1, 2] + Rm[..., 2, 1], 1 - m00 - m11 + m22, Rm[..., 1, 0] - Rm[..., 0, 1]], -1),
        ]
    else:
        # without autograd the six off-diagonal sums / differences are computed once (bitwise identical)
        d21, d02, d10 = Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1]
        s01, s02, s12 = Rm[..., 0, 1] + Rm[..., 1, 0], Rm[..., 0, 2] + Rm[..., 2, 0], Rm[..., 1, 2] + Rm[..., 2, 1]
        cands = [
            torch.stack([d21, d02, d10, 1 + tr], -1),
            torch.stack([1 + m00 - m11 - m22, s01, s02, d21], -1),
            torch.stack([s01, 1 - m00 + m11 - m22, s12, d02], -1),
            torch.stack([s02, s12, 1 - m00 - m11 + m22, d10], -1),
        ]
    key = torch.stack([tr, m00, m11, m22], -1).argmax(-1)
    q = torch.stack(cands, -2).gather(-2, key[..., None, None].expand(*key.shape, 1, 4))[..., 0, :]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(q[..., 3:] < 0, -q, q)


def quat_to_rotmat(q):
    x, y, z, w = q.unbind(-1)
    if torch.is_grad_enabled() and q.requires_grad:      # with autograd: the direct expression (see rotmat_to_quat)
        return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)
    # each product computed once (9 multiplications, not 18): the same float operations per entry (bitwise identical)
    xx, yy, zz, xy, xz, yz, xw, yw, zw = x * x, y * y, z * z, x * y, x * z, y * z, x * w, y * w, z * w
    return torch.stack([1 - 2 * (yy + zz), 2 * (xy - zw), 2 * (xz + yw),
                        2 * (xy + zw), 1 - 2 * (xx + zz), 2 * (yz - xw),
                        2 * (xz - yw), 2 * (yz + xw), 1 - 2 * (xx + yy)], -1).view(*q.shape[:-1], 3, 3)


def heading_frame(pos_hand, rot_hand, pelvis_xy, heading):
    """World hand pose -> (position (…,3), rotation (…,3,3)) in the pelvis heading frame (z stays absolute)."""
    c, s = torch.cos(heading), torch.sin(heading)
    Rz = torch.stack([c, -s, torch.zeros_like(c), s, c, torch.zeros_like(c), torch.zeros_like(c), torch.zeros_like(c),
                      torch.ones_like(c)], -1).view(*heading.shape, 3, 3)
    d = torch.cat([pos_hand[..., :2] - pelvis_xy, pos_hand[..., 2:]], -1)
    p = (Rz.transpose(-1, -2) @ d[..., None])[..., 0]
    p = torch.cat([p[..., :2], pos_hand[..., 2:]], -1)
    return p, Rz.transpose(-1, -2) @ rot_hand


class HandComfort(nn.Module):
    def __init__(self, meta, transforms=6, hidden=(256, 256), bins=8):
        super().__init__()
        import zuko
        self.meta = meta
        self.register_buffer("mu", torch.tensor(meta["feat_mu"], dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(meta["feat_sd"], dtype=torch.float32))
        self.register_buffer("q0", torch.tensor(meta["q0"], dtype=torch.float32))                # (2,4) mean orientation right / left
        self.register_buffer("ctx_mu", torch.tensor(meta["ctx_mu"], dtype=torch.float32))
        self.register_buffer("ctx_sd", torch.tensor(meta["ctx_sd"], dtype=torch.float32))
        self.flow = zuko.flows.NSF(features=6, context=len(meta["ctx_mu"]) + 2, transforms=transforms, bins=bins,
                                   hidden_features=list(hidden))
        self.calib = None

    def features(self, p, Rrel, side):
        """(…,3), (…,3,3) heading-frame hand pose, side (…,) 0 right / 1 left -> standardised features (…,6),
        log-Jacobian (…,)."""
        R0 = quat_to_rotmat(self.q0[side.long()])
        v = quat_to_rotvec(rotmat_to_quat(R0.transpose(-1, -2) @ Rrel))
        x = torch.cat([p, v], -1)
        return (x - self.mu) / self.sd, log_jacobian(v)

    def nll_rel(self, p, Rrel, ctx, planted, side):
        """Heading-frame hand pose -> NLL (nats)."""
        xs, lj = self.features(p, Rrel, side)
        c = torch.cat([(ctx - self.ctx_mu) / self.ctx_sd, planted.float()[..., None], side.float()[..., None]], -1)
        return -self.flow(c).log_prob(xs) + torch.log(self.sd).sum() + lj

    def score(self, hand_pos, hand_rot, pelvis_xy, heading, ctx=None, side="right", planted=True):
        """World hand pose (B,3) / (B,3,3) (Z up, floor z=0; wrist joint of the neutral SMPL-X skeleton), pelvis
        planar position (B,2) and heading (B,) -> comfort cost (B,) = -log p in nats (lower = more typical).
        Differentiable in all inputs."""
        p, Rrel = heading_frame(hand_pos, hand_rot, pelvis_xy, heading)
        B = p.shape[0]
        c = self.ctx_mu.expand(B, -1) if ctx is None else ctx
        pl = torch.full((B,), bool(planted), device=p.device) if isinstance(planted, bool) else planted
        sd = torch.full((B,), 1 if side == "left" else 0, device=p.device)
        return self.nll_rel(p, Rrel, c, pl, sd)

    def percentile(self, nll):
        """Percentile of held-out real hands (both sides, planted feet) with the same or lower cost."""
        t = torch.as_tensor(self.meta["calib"], device=nll.device)
        return torch.searchsorted(t, nll.contiguous()).float() / len(t) * 100


def load_hand_comfort(path=None, device="cuda"):
    """The wrist comfort model of `path` (default: the released weights/wrist_comfort/wrist_comfort.pt)."""
    from fulldexart.priors.models.paths import weights_file
    ck = torch.load(path or weights_file("wrist_comfort/wrist_comfort.pt"), map_location=device, weights_only=False)
    a = ck["args"]
    m = HandComfort(ck["meta"], transforms=a["transforms"], hidden=tuple(a["hidden"]), bins=a["bins"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()
