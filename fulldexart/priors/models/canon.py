"""Anatomical canonicalisation of SMPL-X body poses (twist re-assignment; the mesh of the forearm,
hand, shin and foot is unchanged).

SMPL-X gives elbows and knees 3 rotational DOF.  A real elbow/knee is a hinge (+ axial rotation), but
"upper-arm twist + elbow bent sideways" produces the same forearm as "no twist + elbow bent forward",
and mocap fits pick either arbitrarily.  A density fitted to such data cannot tell a broken
(sideways) elbow from a normal one.  Canonicalisation removes that freedom:

1. hinge:   R_prox' = R_prox T_u(a),  R_joint' = T_u(-a) R_joint   (T_u = rotation about the proximal
            bone axis u).  The product is unchanged, so everything distal keeps its exact world pose;
            only the proximal segment's skin rotates about its own axis.  a is chosen so that the
            distal bone lies on the joint's hinge cone (every direction reachable from its rest
            direction by rotating about SMPL-X's own hinge axis: elbow y, knee x) on the flexion
            side, with the smallest twist.  When the distal bone is nearly colinear with the
            proximal axis the twist is ill-posed and is ramped out (below 15 deg).
2. forearm axial rotation: total = elbow twist + wrist twist (about the forearm axis) is split
            PRONATION_SPLIT : (1 - PRONATION_SPLIT) between elbow and wrist (the hand keeps its pose).

Joint frames of SMPL-X are world-aligned at rest; bone axes are taken from the neutral rest skeleton.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation as R

PRONATION_SPLIT = 0.5
RAMP = (5.0, 15.0)          # distal-vs-proximal axis angle (deg) where the correction fades in

# body_pose indices (SMPL-X joint index - 1)
SIDES = {
    "l": {"collar": 12, "shoulder": 15, "elbow": 17, "wrist": 19, "hip": 0, "knee": 3, "ankle": 6},
    "r": {"collar": 13, "shoulder": 16, "elbow": 18, "wrist": 20, "hip": 1, "knee": 4, "ankle": 7},
}
# SMPL-X joint indices for the rest skeleton
JIDX = {"l": {"shoulder": 16, "elbow": 18, "wrist": 20, "hip": 1, "knee": 4, "ankle": 7},
        "r": {"shoulder": 17, "elbow": 19, "wrist": 21, "hip": 2, "knee": 5, "ankle": 8}}
# SMPL-X hinge axes (joint-local, world-aligned at rest) and the sign of flexion about them:
# elbow flexion brings the forearm forward (+z): -y rotation for the left arm, +y for the right;
# knee flexion brings the shin backwards (-z): +x rotation
HINGE = {"elbow": np.array([0.0, 1.0, 0.0]), "knee": np.array([1.0, 0.0, 0.0])}
FLEX_SIGN = {("elbow", "l"): -1.0, ("elbow", "r"): 1.0, ("knee", "l"): 1.0, ("knee", "r"): 1.0}


@lru_cache(maxsize=1)
def rest_axes():
    """Unit bone axes of the neutral SMPL-X rest skeleton: {side: {upper, fore, thigh, shin}}."""
    from fulldexart.priors.models.paths import smplx_file
    d = np.load(smplx_file("neutral"), allow_pickle=True)
    J = d["J_regressor"] @ d["v_template"]
    n = lambda v: v / np.linalg.norm(v)  # noqa: E731
    out = {}
    for s, j in JIDX.items():
        out[s] = {"upper": n(J[j["elbow"]] - J[j["shoulder"]]), "fore": n(J[j["wrist"]] - J[j["elbow"]]),
                  "thigh": n(J[j["knee"]] - J[j["hip"]]), "shin": n(J[j["ankle"]] - J[j["knee"]])}
    return out


def _axis_rot(axis, deg):
    return R.from_rotvec(np.outer(np.radians(deg), axis))


def _hinge(bp, prox, joint, u, f, h, flex_sign, tol=0.0):
    """Re-assign twist between the proximal segment (rotation `prox`) and the hinge `joint`.

    u: proximal bone axis, f: distal bone axis at rest, h: the joint's hinge axis (SMPL-X local:
    elbow y, knee x), all in the joint's frame.  Valid distal directions are R_h(theta) f (the cone
    around h through the rest direction).  Twisting the proximal segment by -a about u moves the
    distal bone by +a about u; a is the smallest twist that puts it on that cone with flexion on
    the anatomical side (no hyperextension beyond 30 deg; mild hyperextension of straight limbs is kept). Returns the
    off-cone angle before (deg), the twist a (deg) and the distance of the distal bone from the proximal axis (deg);
    modifies bp."""
    Rp, Rj = R.from_rotvec(bp[:, prox]), R.from_rotvec(bp[:, joint])
    d = Rj.apply(f)
    target = f @ h
    off = np.degrees(np.arcsin(np.clip(d @ h, -1, 1)) - np.arcsin(np.clip(target, -1, 1)))
    ud = d @ u
    A = d @ h - ud * (u @ h)
    B = np.cross(u, d) @ h
    C = ud * (u @ h)
    rho = np.sqrt(A ** 2 + B ** 2) + 1e-12
    phi = np.arctan2(B, A)
    c = np.clip((target - C) / rho, -1, 1)
    cands = np.stack([phi + np.arccos(c), phi - np.arccos(c)], 1)          # rad, two solutions
    cands = (cands + np.pi) % (2 * np.pi) - np.pi
    fperp = f - (f @ h) * h

    def rot_about_u(v, ang):                      # Rodrigues, vectorised over frames
        c_, s_ = np.cos(ang)[:, None], np.sin(ang)[:, None]
        return v * c_ + np.cross(u, v) * s_ + np.outer(v @ u, u) * (1 - c_)

    score = []
    for k in range(2):
        dd = rot_about_u(d, cands[:, k])
        dp = dd - np.outer(dd @ h, h)
        th = np.degrees(np.arctan2(np.cross(fperp, dp) @ h, dp @ fperp)) * flex_sign
        # the smallest twist, unless it leaves the joint hyperextended beyond 30 deg (then flexion side);
        # mild hyperextension of nearly straight limbs is normal and must not trigger a ~180 deg flip
        score.append(np.degrees(np.abs(cands[:, k])) + 3.0 * np.clip(-th - 30.0, 0, None))
    best = np.where(score[0] <= score[1], cands[:, 0], cands[:, 1])
    a = np.degrees(best)
    sep = np.degrees(np.arccos(np.clip(ud, -1, 1)))                      # distal vs proximal axis
    w = np.clip((sep - RAMP[0]) / (RAMP[1] - RAMP[0]), 0, 1)            # ill-posed when colinear
    a = a * w
    if tol > 0:                                   # keep moderate off-hinge angles, correct only the excess
        a = a * np.clip((np.abs(off) - tol) / np.maximum(np.abs(off), 1e-6), 0, 1)
    bp[:, prox] = (Rp * _axis_rot(u, -a)).as_rotvec()
    bp[:, joint] = (_axis_rot(u, a) * Rj).as_rotvec()
    return off, a, sep


def _twist_split(q, axis, left: bool):
    """Split rotations into twist about `axis` and swing.  left=False: q = swing * twist (twist in the
    child frame); left=True: q = twist * swing (twist in the parent frame).  Returns twist angle (deg)
    and swing Rotation."""
    if left:
        tw, sw = _twist_split(q.inv(), axis, left=False)
        return -tw, sw.inv()
    x = q.as_quat()
    p = (x[:, :3] @ axis)[:, None] * axis
    t = np.concatenate([p, x[:, 3:]], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    T = R.from_quat(t)
    ang = np.degrees(T.as_rotvec() @ axis)
    return ang, q * T.inv()


def canonicalize(body_pose: np.ndarray, hinge=True, pronation=True, split: float = PRONATION_SPLIT, tol: float = 0.0):
    """(T,21,3) or (T,63) SMPL-X body_pose -> (canonical (T,21,3), info dict of per-frame arrays)."""
    bp = np.array(body_pose, np.float64).reshape(-1, 21, 3)
    ax = rest_axes()
    info = {}
    for s, J in SIDES.items():
        A = ax[s]
        if hinge:
            info[f"elbow_off_{s}"], info[f"elbow_twist_{s}"], info[f"elbow_sep_{s}"] = _hinge(
                bp, J["shoulder"], J["elbow"], A["upper"], A["fore"], HINGE["elbow"], FLEX_SIGN[("elbow", s)], tol)
            info[f"knee_off_{s}"], info[f"knee_twist_{s}"], info[f"knee_sep_{s}"] = _hinge(
                bp, J["hip"], J["knee"], A["thigh"], A["shin"], HINGE["knee"], FLEX_SIGN[("knee", s)], tol)
        if pronation:
            f = A["fore"]
            Re, Rw = R.from_rotvec(bp[:, J["elbow"]]), R.from_rotvec(bp[:, J["wrist"]])
            ge, Se = _twist_split(Re, f, left=False)          # elbow = swing * twist(forearm axis)
            bw, Sw = _twist_split(Rw, f, left=True)           # wrist = twist(forearm axis) * swing
            tot = ge + bw
            bp[:, J["elbow"]] = (Se * _axis_rot(f, split * tot)).as_rotvec()
            bp[:, J["wrist"]] = (_axis_rot(f, (1 - split) * tot) * Sw).as_rotvec()
            info[f"forearm_twist_{s}"] = tot
    return bp.astype(np.float32), info


# ------------------------------------------------------------------ differentiable (torch) version

def canonicalize_torch(body_pose, hinge=True, pronation=True, split: float = PRONATION_SPLIT, tol: float = 0.0):
    """Torch version of `canonicalize` (same result to float precision), differentiable almost everywhere
    (the choice between the two hinge solutions is piecewise; the colinear ramp is continuous).
    body_pose (B,21,3) or (B,63) axis-angle -> canonical (B,21,3). The pose prior's energy uses it, so the energy is
    invariant to how twist is split between a limb segment and its hinge."""
    import torch
    from fulldexart.priors.models.state import quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat
    bp = body_pose.reshape(-1, 21, 3)
    dev, dt = bp.device, bp.dtype
    ax = rest_axes()
    T_ = lambda v: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)  # noqa: E731
    q = list(rotvec_to_quat(bp).unbind(1))                 # 21 x (B,4); rebuilt at the end

    def apply(qq, v):                                      # rotate vectors v (B,3) or (3,) by quaternions qq (B,4)
        v = v.expand(qq.shape[0], 3)
        w, xyz = qq[:, 3:], qq[:, :3]
        t = 2 * torch.cross(xyz, v, dim=-1)
        return v + w * t + torch.cross(xyz, t, dim=-1)

    def axis_q(axis, deg):                                 # rotation by deg (B,) about a constant axis
        h = torch.deg2rad(deg)[:, None] / 2
        return torch.cat([torch.sin(h) * axis[None], torch.cos(h)], -1)

    def hinge_(prox, joint, u, f, h, flex_sign):
        u, f, h = T_(u), T_(f), T_(h)
        d = apply(q[joint], f)
        target = f @ h
        off = torch.rad2deg(torch.asin((d @ h).clamp(-1 + 1e-06, 1 - 1e-06)) - torch.asin(target.clamp(-1 + 1e-06, 1 - 1e-06)))
        ud = d @ u
        A = d @ h - ud * (u @ h)
        B = torch.cross(u.expand_as(d), d, dim=-1) @ h
        C = ud * (u @ h)
        rho = torch.sqrt(A ** 2 + B ** 2 + 1e-12)
        phi = torch.atan2(B, A)
        ac = torch.acos(((target - C) / rho).clamp(-1 + 1e-06, 1 - 1e-06))
        cands = [phi + ac, phi - ac]
        cands = [torch.atan2(torch.sin(c), torch.cos(c)) for c in cands]      # wrap to (-pi, pi]
        fperp = f - (f @ h) * h
        score = []
        for c in cands:
            cc, ss = torch.cos(c)[:, None], torch.sin(c)[:, None]
            dd = d * cc + torch.cross(u.expand_as(d), d, dim=-1) * ss + (d @ u)[:, None] * u * (1 - cc)
            dp = dd - (dd @ h)[:, None] * h
            th = torch.rad2deg(torch.atan2(torch.cross(fperp.expand_as(dp), dp, dim=-1) @ h, dp @ fperp)) * flex_sign
            score.append(torch.rad2deg(c.abs()) + 3.0 * (-th - 30.0).clamp_min(0))
        a = torch.rad2deg(torch.where(score[0] <= score[1], cands[0], cands[1]))
        sep = torch.rad2deg(torch.acos(ud.clamp(-1 + 1e-06, 1 - 1e-06)))
        a = a * ((sep - RAMP[0]) / (RAMP[1] - RAMP[0])).clamp(0, 1)
        if tol > 0:
            a = a * ((off.abs() - tol) / off.abs().clamp_min(1e-6)).clamp(0, 1)
        q[prox] = quat_mul(q[prox], axis_q(u, -a))
        q[joint] = quat_mul(axis_q(u, a), q[joint])

    def twist_split(qq, axis):                             # qq = swing * twist(axis): twist angle (deg), swing quat
        p = (qq[:, :3] @ axis)[:, None] * axis[None]
        t = torch.cat([p, qq[:, 3:]], -1)
        t = t / (t.norm(dim=-1, keepdim=True) + 1e-12)
        ang = torch.rad2deg(quat_to_rotvec(t) @ axis)
        return ang, quat_mul(qq, quat_conj(t))

    for s, J in SIDES.items():
        A_ = ax[s]
        if hinge:
            hinge_(J["shoulder"], J["elbow"], A_["upper"], A_["fore"], HINGE["elbow"], FLEX_SIGN[("elbow", s)])
            hinge_(J["hip"], J["knee"], A_["thigh"], A_["shin"], HINGE["knee"], FLEX_SIGN[("knee", s)])
        if pronation:
            f = T_(A_["fore"])
            ge, Se = twist_split(q[J["elbow"]], f)                            # elbow = swing * twist
            bwi, Swi = twist_split(quat_conj(q[J["wrist"]]), f)              # wrist^-1 = swing' * twist'
            bw, Sw = -bwi, quat_conj(Swi)                                     # wrist = twist(bw) * swing
            tot = ge + bw
            q[J["elbow"]] = quat_mul(Se, axis_q(f, split * tot))
            q[J["wrist"]] = quat_mul(axis_q(f, (1 - split) * tot), Sw)
    return quat_to_rotvec(torch.stack(q, 1))
