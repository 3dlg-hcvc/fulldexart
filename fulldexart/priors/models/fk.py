"""Forward kinematics of the 22 SMPL-X body joint centres of the neutral body (betas 0), in torch, differentiable."""
from __future__ import annotations

import numpy as np
import torch


class FK(torch.nn.Module):
    def __init__(self, dev="cpu"):
        super().__init__()
        from fulldexart.priors.models.paths import smplx_file
        m = np.load(smplx_file("neutral"), allow_pickle=True)
        J = (m["J_regressor"] @ m["v_template"])[:22]
        par = m["kintree_table"][0][:22].astype(np.int64); par[0] = -1
        self.register_buffer("J", torch.tensor(J - J[0], dtype=torch.float32, device=dev))
        self.par = par.tolist()

    def _rotmats(self, go, bp):
        """The local rotation matrices (B,22,3,3) of forward(); without autograd each quaternion product is computed once
        (bitwise identical to the direct expression)."""
        from fulldexart.priors.models.state import rotvec_to_quat
        q = rotvec_to_quat(torch.cat([go[:, None], bp.reshape(-1, 21, 3)], 1))
        x, y, z, w = q.unbind(-1)
        if torch.is_grad_enabled() and q.requires_grad:  # with autograd: the direct expression (see wrist_comfort.rotmat_to_quat)
            return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                                2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                                2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:2], 3, 3)
        xx, yy, zz, xy, xz, yz, xw, yw, zw = x * x, y * y, z * z, x * y, x * z, y * z, x * w, y * w, z * w
        return torch.stack([1 - 2 * (yy + zz), 2 * (xy - zw), 2 * (xz + yw),
                            2 * (xy + zw), 1 - 2 * (xx + zz), 2 * (yz - xw),
                            2 * (xz - yw), 2 * (yz + xw), 1 - 2 * (xx + yy)], -1).view(*q.shape[:2], 3, 3)

    def forward_sub(self, go, bp, joints):
        """forward() for the joints in `joints` (must be closed under parents): dicts joint -> position (B,3) with the
        pelvis at the origin, global rotation (B,3,3); the same operations as forward() for them."""
        Rm = self._rotmats(go, bp)
        G, P = {0: Rm[:, 0]}, {0: self.J[0].expand(len(Rm), 3)}
        for j in sorted(joints):
            if j == 0:
                continue
            p = self.par[j]
            G[j] = G[p] @ Rm[:, j]; P[j] = P[p] + (G[p] @ (self.J[j] - self.J[p])[:, None])[..., 0]
        return P, G

    def forward(self, go, bp, rotations=False):
        """go (B,3) global orient rotvec, bp (B,21,3) -> joints (B,22,3) with the pelvis at the origin
        (and, with rotations=True, the global joint rotation matrices (B,22,3,3))."""
        Rm = self._rotmats(go, bp)
        q = Rm
        G, P = [Rm[:, 0]], [self.J[0].expand(len(q), 3)]
        for j in range(1, 22):
            p = self.par[j]
            G.append(G[p] @ Rm[:, j]); P.append(P[p] + (G[p] @ (self.J[j] - self.J[p])[:, None])[..., 0])
        return (torch.stack(P, 1), torch.stack(G, 1)) if rotations else torch.stack(P, 1)


def orient(head, tilt):
    """(…) heading, (…,2) tilt -> global orient rotvec (…,3): R = Rz(head) S(tilt) R0 (state.R0)."""
    from fulldexart.priors.models.motion import _const                                            # q0 built once per device / dtype
    q0 = _const(("orient_q0", str(head.device), head.dtype),
                lambda: torch.tensor([np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)], device=head.device, dtype=head.dtype))
    return orient_with(head, tilt, q0)


def orient_with(head, tilt, q0):
    """orient() with its constant quaternion q0 (4,) given (built once by graphed callers: a host -> device copy cannot be
    captured in a CUDA graph); the same operations."""
    from fulldexart.priors.models.state import quat_mul, quat_to_rotvec, rotvec_to_quat
    sh = head.shape
    qz = torch.stack([torch.zeros_like(head), torch.zeros_like(head), torch.sin(head / 2), torch.cos(head / 2)], -1)
    qs = rotvec_to_quat(torch.cat([tilt, torch.zeros_like(tilt[..., :1])], -1))
    q0 = q0.expand(*sh, 4)
    return quat_to_rotvec(quat_mul(quat_mul(qz, qs), q0))
