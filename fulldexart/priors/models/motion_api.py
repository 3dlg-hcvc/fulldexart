"""heading_tilt_torch: a global orientation split into its heading about the world vertical and its tilt, in torch
(the differentiable form of state.heading_tilt).
"""
from __future__ import annotations

import math

import torch

from fulldexart.priors.models.state import quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat

_R0 = torch.tensor([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)])          # +90 deg about x


def heading_tilt_torch(global_orient):
    """(B,3) axis-angle -> heading (B,) rad, tilt (B,2); the torch form of state.heading_tilt."""
    q = quat_mul(rotvec_to_quat(global_orient), quat_conj(_R0.to(global_orient)).expand(len(global_orient), 4))
    qi = quat_conj(q)
    tw = torch.stack([torch.zeros_like(qi[:, 0]), torch.zeros_like(qi[:, 0]), qi[:, 2], qi[:, 3]], -1)
    tw = tw / (tw.norm(dim=-1, keepdim=True) + 1e-12)
    s = quat_mul(tw, q)
    psi = -2 * torch.atan2(tw[:, 2], tw[:, 3])
    return psi, quat_to_rotvec(s)[:, :2]
