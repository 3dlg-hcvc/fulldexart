"""Exact end-effector projection for generated frames: two-bone IK that puts a wrist on its target while keeping
everything the model sampled that the target does not determine.

For each constrained arm, with the shoulder joint fixed:
  - the elbow flexes about its own SMPL-X hinge axis by the angle (closed form) that makes the shoulder-wrist distance
    equal the target's, so the elbow stays exactly on its hinge;
  - the whole arm then turns about the shoulder by the minimal rotation that aims it at the target, which changes the
    sampled swivel as little as possible;
  - the hand keeps its sampled world orientation (or takes the target orientation when one is given), i.e. the wrist's
    local rotation absorbs the change.
Everything outside the arm is untouched.  Unreachable targets are clamped to the reachable shell (and reported).
"""
from __future__ import annotations

import torch

from fulldexart.priors.models.fk import orient
from fulldexart.priors.models.state import quat_to_rotvec, rotvec_to_quat

ARM = {"left": (13, 16, 18, 20), "right": (14, 17, 19, 21)}     # collar, shoulder, elbow, wrist (22-joint indices)
HINGE = torch.tensor([[0.0], [1.0], [0.0]])                      # elbow hinge axis in its local frame (canon.HINGE["elbow"])


def _rotmat(rv):
    from fulldexart.priors.models.wrist_comfort import quat_to_rotmat
    return quat_to_rotmat(rotvec_to_quat(rv))


def _rotvec(R):
    from fulldexart.priors.models.wrist_comfort import rotmat_to_quat
    return quat_to_rotvec(rotmat_to_quat(R))


def _axis_angle(axis, ang):
    """(…,3) unit axis, (…,) angle -> (…,3,3)."""
    return _rotmat(axis * ang[..., None])


def _rotation_between(a, b):
    """Minimal rotation taking direction a to direction b (…,3) -> (…,3,3)."""
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    ax = torch.cross(a, b, dim=-1)
    s = ax.norm(dim=-1)
    c = (a * b).sum(-1).clamp(-1, 1)
    ang = torch.atan2(s, c)
    ax = ax / s.clamp_min(1e-08)[..., None]
    return _axis_angle(ax, ang)


def project_wrists(fk, h, tilt, rot, pos, head, target, on, target_rot=None):
    """One frame per row.  h (P,), tilt (P,2), rot (P,21,3) body pose, pos (P,2), head (P,); target (P,2,3) world wrist
    positions (left, right), on (P,2) bool; target_rot optional (P,2,3,3) world hand rotations.
    -> rot (P,21,3) with the arms projected, reach_clamped (P,2) bool."""
    P = h.shape[0]
    go = orient(head, tilt)
    J, G = fk(go, rot, rotations=True)                                        # pelvis at the origin
    root = torch.cat([pos, h[:, None]], -1)
    J = J + root[:, None]
    rot = rot.clone()
    clamped = torch.zeros(P, 2, dtype=torch.bool, device=h.device)
    for s, side in enumerate(("left", "right")):
        m = on[:, s]
        if not bool(m.any()):
            continue
        ci, si, ei, wi = ARM[side]
        S, E, W = J[:, si], J[:, ei], J[:, wi]
        T = target[:, s]
        Gs, Ge, Gw = G[:, si], G[:, ei], G[:, wi]
        # 1) elbow flexion about the SMPL-X hinge axis (elbow-local y, pre-multiplied in the upper-arm frame, as in
        #    canon), solved in closed form so that |wrist - shoulder| equals the target distance
        n = (Gs @ HINGE.to(Gs))[..., 0]                                                 # world hinge axis (P,3)
        e, w = E - S, W - E
        wpar = (w * n).sum(-1, keepdim=True) * n
        wperp = w - wpar
        A_ = (e * wpar).sum(-1); B_ = (e * wperp).sum(-1); C_ = (e * torch.cross(n, w, dim=-1)).sum(-1)
        d = (T - S).norm(dim=-1)
        K_ = (d ** 2 - (e ** 2).sum(-1) - (w ** 2).sum(-1)) / 2
        R_ = (B_ ** 2 + C_ ** 2).sqrt().clamp_min(1e-9)
        arg = (K_ - A_) / R_
        clamped[:, s] = m & (arg.abs() > 1)
        phi = torch.atan2(C_, B_)
        ac = torch.acos(arg.clamp(-1, 1))
        d1, d2 = phi + ac, phi - ac
        wrap = lambda x: torch.atan2(torch.sin(x), torch.cos(x))  # noqa: E731
        delta = torch.where(wrap(d1).abs() <= wrap(d2).abs(), wrap(d1), wrap(d2))   # the smaller flexion change
        Rh = _axis_angle(n, delta)                                               # world rotation about the hinge axis at E
        w2 = (Rh @ w[..., None])[..., 0]
        Ge2 = Rh @ Ge
        # 2) aim the whole arm at the target with the minimal rotation about the shoulder (keeps the hinge exactly)
        R1 = _rotation_between(e + w2, T - S)
        Gs2 = R1 @ Gs
        Ge2 = R1 @ Ge2
        Gw2 = target_rot[:, s] if target_rot is not None else Gw
        parent_s = G[:, ci]
        loc_s = parent_s.transpose(-1, -2) @ Gs2
        loc_e = Gs2.transpose(-1, -2) @ Ge2
        loc_w = Ge2.transpose(-1, -2) @ Gw2
        new = torch.stack([_rotvec(loc_s), _rotvec(loc_e), _rotvec(loc_w)], 1)   # (P,3,3) rotvecs
        idx = [si - 1, ei - 1, wi - 1]                                           # body_pose slots
        rot[:, idx] = torch.where(m[:, None, None], new, rot[:, idx])
    return rot, clamped
