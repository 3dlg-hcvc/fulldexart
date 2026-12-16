"""Two-bone limb charts: the decoder's limb parametrization (reach d, bend h, twist tau, swivel phi), in which every
prescribed quantity (a hand / foot position or orientation, an elbow / knee position) is a coordinate of the decoder's
state, so it is written into the state and comes out exact by design.

For a chain parent -> base -> mid -> end (arm: collar, shoulder, elbow, wrist; leg: pelvis, hip, knee, ankle), the 9
local rotation dofs of base + mid + end map one-to-one to
    z    (2)  reach d: direction of base -> end in the parent frame (sphere chart centred on a rest direction r0 whose
              antipode never occurs)
    w    (2)  bend h: direction of the forearm / shin in the base frame, as tangent coordinates at the upper-arm / thigh
              direction (log map; basis: flexion direction, then its normal).  |w| is the angle between the two
              bones, so |base -> end| depends on |w| alone (and on the bone lengths): a target distance is a circle in w
    tau  (1)  twist: rotation of the mid joint about the forearm / shin
    psi  (1)  swivel phi: azimuth of the mid joint's hinge axis about base -> end (reference parallel-transported from
              r0, so it is smooth through straight limbs)
    q    (3)  end joint (hand / foot) orientation in the parent frame
A target end position fixes z and |w| (the angle on the circle is left to the model); a target orientation is a value
of q; a target mid-joint position (elbow / knee) fixes psi.  Singular only at physically impossible configurations
(forearm folded onto the upper arm, base -> end opposite r0).
"""
from __future__ import annotations

import math

import torch

from fulldexart.priors.models.ik import _axis_angle, _rotation_between, _rotvec

_WRAP = lambda x: torch.atan2(torch.sin(x), torch.cos(x))  # noqa: E731

# name: (parent, base, mid, end joint indices (22-joint)), hinge axis (base frame at rest), flexion sign, chart centre r0
LIMBS = {
    "arm_l": ((13, 16, 18, 20), (0.0, 1.0, 0.0), -1.0, (1.0, 0.0, 0.0)),
    "arm_r": ((14, 17, 19, 21), (0.0, 1.0, 0.0), 1.0, (-1.0, 0.0, 0.0)),
    "leg_l": ((0, 1, 4, 7), (1.0, 0.0, 0.0), 1.0, (0.0, -1.0, 0.0)),
    "leg_r": ((0, 2, 5, 8), (1.0, 0.0, 0.0), 1.0, (0.0, -1.0, 0.0)),
    # spine2 -> spine3 -> neck -> head: head position (relative to the spine3 joint) and orientation as coordinates;
    # the "hinge" is only the basis convention (nodding axis), the neck is not constrained to it
    "torso": ((6, 9, 12, 15), (1.0, 0.0, 0.0), 1.0, (0.0, 1.0, 0.0)),
}


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def _perp_unit(v, ax):
    return _unit(v - (v * ax).sum(-1, keepdim=True) * ax)


def sphere_log(b, v, t1, t2):
    """Unit vectors b (base point), v -> tangent coordinates (…,2) of v at b in the basis t1, t2 (angle * direction)."""
    c = (b * v).sum(-1).clamp(-1, 1)
    w = v - c[..., None] * b
    wn = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ang = torch.atan2(wn[..., 0], c)
    w = w / wn
    return torch.stack([(w * t1).sum(-1), (w * t2).sum(-1)], -1) * ang[..., None]


def sphere_exp(b, z, t1, t2):
    ang = z.norm(dim=-1, keepdim=True)
    w = (z[..., :1] * t1 + z[..., 1:] * t2) / ang.clamp_min(1e-12)
    return torch.cos(ang) * b + torch.sin(ang) * w


class LimbChart(torch.nn.Module):
    def __init__(self, fk, limb):
        super().__init__()
        (par, b, m, e), h, fs, r0 = LIMBS[limb]
        J = fk.J
        self.limb = limb
        u0, f0 = (J[m] - J[b]).clone(), (J[e] - J[m]).clone()
        hv = torch.tensor(h)
        self.register_buffer("u0", u0)                                             # base -> mid, base frame at rest
        self.register_buffer("f0", f0)                                             # mid -> end, mid frame at rest
        self.register_buffer("h", hv)
        uh = _unit(u0)
        b1 = _perp_unit(fs * torch.cross(hv, _unit(f0), dim=0), uh)               # flexion direction of the forearm
        self.register_buffer("uh", uh); self.register_buffer("b1", b1); self.register_buffer("b2", torch.cross(uh, b1, dim=0))
        r0 = torch.tensor(r0)
        a1 = torch.tensor([0.0, 0.0, 1.0]) if abs(float(r0[2])) < 0.9 else torch.tensor([0.0, 1.0, 0.0])
        a1 = _perp_unit(a1, r0)
        self.register_buffer("r0", r0); self.register_buffer("a1", a1); self.register_buffer("a2", torch.cross(r0, a1, dim=0))
        self.register_buffer("href", _perp_unit(hv, r0))                           # swivel reference at r0
        lu, lf = u0.norm(), f0.norm()
        self.register_buffer("lens", torch.stack([lu, lf]))

    def _x(self, v, n):
        return v.expand(n, 3)

    def dir_coords(self, p):
        """Base -> end vector(s) (B,3) in the parent frame -> z (B,2)."""
        B = p.shape[0]
        return sphere_log(self._x(self.r0, B), _unit(p), self._x(self.a1, B), self._x(self.a2, B))

    def dir_from(self, z):
        B = z.shape[0]
        return sphere_exp(self._x(self.r0, B), z, self._x(self.a1, B), self._x(self.a2, B))

    def azimuth(self, v, ph):
        """Signed angle about unit ph (B,3) of v (B,3), from the swivel reference transported from r0 to ph."""
        ref = (_rotation_between(self._x(self.r0, ph.shape[0]), ph) @ self.href[None, :, None])[..., 0]
        ref = _perp_unit(ref, ph)
        vp = v - (v * ph).sum(-1, keepdim=True) * ph
        return torch.atan2((torch.cross(ref, vp, dim=-1) * ph).sum(-1), (ref * vp).sum(-1))

    def bend_from_dist(self, dist):
        """|w| (angle between the bones) at which |base -> end| = dist, and whether dist is reachable (else clamped)."""
        lu, lf = self.lens[0], self.lens[1]
        arg = (dist ** 2 - lu ** 2 - lf ** 2) / (2 * lu * lf)
        # clamp: straight at most, and at most 176 deg between the bones (fully folded back is singular; knees reach
        # about 175 deg in deep squats and kneeling)
        return torch.acos(arg.clamp(-1, 1)).clamp(max=3.07), (arg <= 1 + 1e-6) & (arg >= math.cos(3.07))

    def _mid(self, w, tau):
        B = w.shape[0]
        f = sphere_exp(self._x(self.uh, B), w, self._x(self.b1, B), self._x(self.b2, B))
        return _axis_angle(f, tau) @ _rotation_between(self._x(_unit(self.f0), B), f)

    def coords(self, Rb, Rm, Re):
        """Local rotation matrices (B,3,3) of base, mid, end -> dict z (B,2), w (B,2), tau (B,), psi (B,), q (B,3,3);
        also p (B,3), base -> end in the parent frame."""
        B = Rb.shape[0]
        f = _unit((Rm @ self.f0[None, :, None])[..., 0])
        w = sphere_log(self._x(self.uh, B), f, self._x(self.b1, B), self._x(self.b2, B))
        Tw = Rm @ _rotation_between(self._x(_unit(self.f0), B), f).transpose(-1, -2)       # rotation about f
        tau = (_rotvec(Tw) * f).sum(-1)
        p = (Rb @ (self.u0[None, :, None] + Rm @ self.f0[None, :, None]))[..., 0]
        ph = _unit(p)
        psi = self.azimuth((Rb @ self.h[None, :, None])[..., 0], ph)
        return dict(z=self.dir_coords(p), w=w, tau=tau, psi=psi, q=Rb @ Rm @ Re, p=p)

    def decode_coords(self, z, w, tau, psi, q):
        """Inverse of `coords` -> Rb, Rm, Re (B,3,3)."""
        Rm = self._mid(w, tau)
        v = self.u0[None] + (Rm @ self.f0[None, :, None])[..., 0]
        ph = self.dir_from(z)
        Rb0 = _rotation_between(v, ph)
        psi0 = self.azimuth((Rb0 @ self.h[None, :, None])[..., 0], ph)
        Rb = _axis_angle(ph, _WRAP(psi - psi0)) @ Rb0
        Re = Rm.transpose(-1, -2) @ Rb.transpose(-1, -2) @ q
        return Rb, Rm, Re

    def swivel_for_mid(self, z, w, tau, e_t):
        """psi that puts the mid joint on the half-plane (about base -> end) of the target e_t (B,3), the mid joint's
        position relative to the base joint in the parent frame."""
        B = z.shape[0]
        zero = torch.zeros(B, device=z.device)
        Rb, _, _ = self.decode_coords(z, w, tau, zero, torch.eye(3, device=z.device).expand(B, 3, 3))
        ph = self.dir_from(z)
        a0 = self.azimuth((Rb @ self.u0[None, :, None])[..., 0], ph)
        return _WRAP(self.azimuth(e_t, ph) - a0)
