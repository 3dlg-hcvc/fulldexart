"""Pose state, anatomical blocks and charts of the body priors.

State per frame (SMPL-X, canonical world frame Z up, floor z = 0):
  root_h     pelvis height above the floor (m)
  root_tilt  2-D: rotation vector of the root's tilt w.r.t. gravity (heading removed exactly by a
             swing-twist split about the world vertical; zero = upright rest orientation)
  joints     the 21 SMPL-X local body rotations (wrists included), each in a tangent chart
             x = log(R_ref^T R) about a per-joint reference rotation R_ref (data mean)
Blocks (16), in the autoregressive order: pelvis height, pelvis tilt, spine, hips, knees, ankles, neck and head,
shoulders (collar + shoulder: the girdles), elbows, wrists; left and right interleaved; the wrists are the suffix so
masking them is an exact marginalisation.
Densities are on SO(3): log p(R) = log p(x) - log J(|x|), J(t) = 2 (1 - cos t) / t^2 (Haar measure
in exponential coordinates); `log_jacobian` returns the correction per block.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

STATE_VERSION = 2          # layout tag stored with the training data: the toes are not in the blocks

# SMPL-X body joint names, body_pose index = joint index - 1
JOINTS = ["l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3",
          "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder",
          "l_elbow", "r_elbow", "l_wrist", "r_wrist"]
J = {n: i for i, n in enumerate(JOINTS)}
MIRROR_PERM = [J[n.replace("l_", "#").replace("r_", "l_").replace("#", "r_")] if n[:2] in ("l_", "r_") else J[n] for n in JOINTS]

# (name, [joints], kind) ; kind "root_h" (1 dim), "root_tilt" (2 dims), "rot" (3 dims / joint)
BLOCKS = [
    ("root_h", [], "root_h"),
    ("root_tilt", [], "root_tilt"),
    ("spine", ["spine1", "spine2", "spine3"], "rot"),
    ("hip_l", ["l_hip"], "rot"), ("hip_r", ["r_hip"], "rot"),
    ("knee_l", ["l_knee"], "rot"), ("knee_r", ["r_knee"], "rot"),
    # the toes (SMPL-X l_foot / r_foot) are left out: most marker sets do not capture them, so they sit at zero in
    # most frames, which would put a spike in the density
    ("ankle_l", ["l_ankle"], "rot"), ("ankle_r", ["r_ankle"], "rot"),
    ("neck_head", ["neck", "head"], "rot"),
    ("girdle_l", ["l_collar", "l_shoulder"], "rot"), ("girdle_r", ["r_collar", "r_shoulder"], "rot"),
    ("elbow_l", ["l_elbow"], "rot"), ("elbow_r", ["r_elbow"], "rot"),
    ("wrist_l", ["l_wrist"], "rot"), ("wrist_r", ["r_wrist"], "rot"),
]
BLOCK_NAMES = [b[0] for b in BLOCKS]
BLOCK_DIMS = [1 if k == "root_h" else 2 if k == "root_tilt" else 3 * len(js) for _, js, k in BLOCKS]
WRIST_BLOCKS = [BLOCK_NAMES.index("wrist_l"), BLOCK_NAMES.index("wrist_r")]
MAX_DIM = max(BLOCK_DIMS)
# rest global orientation of an upright SMPL-X body in our Z-up world (SMPL-X is Y-up)
R0 = R.from_euler("x", 90, degrees=True)


def heading_tilt(global_orient: np.ndarray):
    """(T,3) axis-angle -> heading (T,) rad about world z, tilt (T,2) horizontal rotation vector.
    global R = Rz(heading) * S * R0 with S a rotation about a horizontal axis."""
    Rg = R.from_rotvec(global_orient) * R0.inv()
    q = Rg.inv().as_quat()                                   # x,y,z,w ; R^T = S^T Rz(-psi)
    tw = np.stack([np.zeros(len(q)), np.zeros(len(q)), q[:, 2], q[:, 3]], 1)
    tw /= np.linalg.norm(tw, axis=1, keepdims=True) + 1e-12  # twist about z (right side of R^T)
    Tw = R.from_quat(tw)
    S = (Rg.inv() * Tw.inv()).inv()                           # S^T = R^T Tw^-1
    psi = -Tw.as_rotvec()[:, 2]
    tilt = S.as_rotvec()[:, :2]
    return psi, tilt


def tilt_to_orient(heading: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    S = R.from_rotvec(np.concatenate([tilt, np.zeros((len(tilt), 1))], 1))
    return (R.from_euler("z", np.asarray(heading)[:, None]) * S * R0).as_rotvec()


def frames_to_state(global_orient, body_pose, pelvis_z):
    """-> dict root_h (T,1), root_tilt (T,2), rot (T,21,3) raw local rotation vectors, heading (T,)."""
    psi, tilt = heading_tilt(np.asarray(global_orient, np.float64))
    return {"root_h": np.asarray(pelvis_z, np.float32)[:, None], "root_tilt": tilt.astype(np.float32),
            "rot": np.asarray(body_pose, np.float32).reshape(-1, 21, 3), "heading": psi.astype(np.float32)}


def mirror_rot(rot: torch.Tensor) -> torch.Tensor:
    """Sagittal mirror of local rotations (…,21,3): swap left/right, (x,y,z) -> (x,-y,-z)."""
    m = rot[..., MIRROR_PERM, :]
    return torch.stack([m[..., 0], -m[..., 1], -m[..., 2]], -1)


def mirror_tilt(tilt: torch.Tensor) -> torch.Tensor:
    """Tilt axis in the heading frame (lateral axis x): (x, y) -> (x, -y)."""
    return torch.stack([tilt[..., 0], -tilt[..., 1]], -1)


# ------------------------------------------------------------------ rotation helpers (torch)

def rotvec_to_quat(v):
    th = v.norm(dim=-1, keepdim=True)
    half = 0.5 * th
    k = torch.where(th > 1e-6, torch.sin(half) / th.clamp_min(1e-12), 0.5 - th ** 2 / 48)
    return torch.cat([v * k, torch.cos(half)], -1)                       # x,y,z,w


def quat_to_rotvec(q):
    q = torch.where(q[..., 3:4] < 0, -q, q)
    s = q[..., :3].norm(dim=-1, keepdim=True)
    th = 2 * torch.atan2(s, q[..., 3:4])
    k = torch.where(s > 1e-6, th / s.clamp_min(1e-12), 2.0 + s ** 2 / 3)
    return q[..., :3] * k


def quat_mul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_conj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


def log_jacobian(x3: torch.Tensor) -> torch.Tensor:
    """log J(|x|) for rotation vectors (…,3) in a tangent chart; J = 2 (1 - cos t) / t^2."""
    t = x3.norm(dim=-1).clamp_max(np.pi - 1e-4)
    # 2 (1 - cos t) / t^2 = sinc(t / 2pi)^2 (torch.sinc(x) = sin(pi x) / (pi x)); the direct form
    # cancels to 0 in float32 for t ~ 1e-4 (log J = -inf)
    return 2 * torch.log(torch.sinc(t / (2 * np.pi)))


class Charts(torch.nn.Module):
    """Maps the raw state to per-block chart coordinates (padded to MAX_DIM) and back.

    ref_q (21,4): reference rotation per joint (chordal mean of the training data);
    mean / std per block dim: standardisation of the chart coordinates (affine, so its log-det is a
    constant per block, std_logdet, added to the NLL)."""

    def __init__(self, ref_q: np.ndarray, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("ref_q", torch.as_tensor(ref_q, dtype=torch.float32))
        self.register_buffer("mu", torch.as_tensor(mean, dtype=torch.float32))      # (16, MAX_DIM)
        self.register_buffer("sd", torch.as_tensor(std, dtype=torch.float32))

    def raw_blocks(self, root_h, root_tilt, rot):
        """-> list of 16 tensors (B, d_j): chart coordinates before standardisation, and the SO(3)
        log-Jacobian per block (B,)."""
        q = rotvec_to_quat(rot)                                              # (B,21,4)
        x = quat_to_rotvec(quat_mul(quat_conj(self.ref_q).expand_as(q), q))  # log(R_ref^T R)
        out, lj = [], []
        for name, js, kind in BLOCKS:
            if kind == "root_h":
                out.append(root_h); lj.append(torch.zeros_like(root_h[:, 0]))
            elif kind == "root_tilt":
                out.append(root_tilt)
                # tilt is a 2-D chart of rotations about horizontal axes: J(t) for t = |tilt|
                lj.append(log_jacobian(torch.cat([root_tilt, torch.zeros_like(root_tilt[:, :1])], -1)))
            else:
                from fulldexart.priors.models.fastgraph import dix                                 # (a cached device index tensor)
                idx = dix([J[n] for n in js], x.device)
                out.append(x[:, idx].reshape(len(x), -1))
                lj.append(log_jacobian(x[:, idx]).sum(-1))
        return out, torch.stack(lj, -1)

    def to_tokens(self, root_h, root_tilt, rot):
        """-> tokens (B,16,MAX_DIM) standardised and zero-padded, log-Jacobian (B,16)."""
        blocks, lj = self.raw_blocks(root_h, root_tilt, rot)
        B = root_h.shape[0]
        tok = root_h.new_zeros(B, len(BLOCKS), MAX_DIM)
        for i, b in enumerate(blocks):
            d = b.shape[-1]
            tok[:, i, :d] = (b - self.mu[i, :d]) / self.sd[i, :d]
        return tok, lj

    def std_logdet(self) -> torch.Tensor:
        """(16,) sum of log sd per block (NLL in raw chart units = NLL_std + this)."""
        return torch.stack([torch.log(self.sd[i, :d]).sum() for i, d in enumerate(BLOCK_DIMS)])

    def _tok_index(self, device):
        """Flat gather / scatter indices of from_tokens' rotation blocks, built once per device."""
        key = str(device)
        if getattr(self, "_tok_idx", (None,))[0] != key:
            si, sk, dst = [], [], []
            for i, (name, js, kind) in enumerate(BLOCKS):
                if kind != "rot":
                    continue
                for a, n in enumerate(js):
                    for c in range(3):
                        si.append(i); sk.append(3 * a + c); dst.append(3 * J[n] + c)
            mk = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
            self._tok_idx = (key, mk(si), mk(sk), mk(dst))
        return self._tok_idx[1:]

    def from_tokens(self, tok):
        """Standardised tokens (B,16,MAX_DIM) -> root_h (B,1), root_tilt (B,2), rot (B,21,3)."""
        # the rotation blocks de-standardised in one gather (the same elementwise tok * sd + mu per coordinate) and
        # scattered into the 21 joints
        B = tok.shape[0]
        if torch.is_grad_enabled() and tok.requires_grad:   # with autograd: block by block (see wrist_comfort.rotmat_to_quat)
            return self._from_tokens_ref(tok)
        si, sk, dst = self._tok_index(tok.device)
        rot_chart = tok.new_zeros(B, 63)
        rot_chart[:, dst] = tok[:, si, sk] * self.sd[si, sk] + self.mu[si, sk]
        rot_chart = rot_chart.view(B, 21, 3)
        i_h, i_t = BLOCK_NAMES.index("root_h"), BLOCK_NAMES.index("root_tilt")
        root_h = tok[:, i_h, :1] * self.sd[i_h, :1] + self.mu[i_h, :1]
        root_tilt = tok[:, i_t, :2] * self.sd[i_t, :2] + self.mu[i_t, :2]
        q = quat_mul(self.ref_q.expand(B, -1, -1), rotvec_to_quat(rot_chart))
        return root_h, root_tilt, quat_to_rotvec(q)

    def _from_tokens_ref(self, tok):
        """from_tokens block by block, used with autograd."""
        B = tok.shape[0]
        rot_chart = tok.new_zeros(B, 21, 3)
        root_h = root_tilt = None
        for i, (name, js, kind) in enumerate(BLOCKS):
            d = BLOCK_DIMS[i]
            v = tok[:, i, :d] * self.sd[i, :d] + self.mu[i, :d]
            if kind == "root_h":
                root_h = v
            elif kind == "root_tilt":
                root_tilt = v
            else:
                rot_chart[:, [J[n] for n in js]] = v.reshape(B, len(js), 3)
        q = quat_mul(self.ref_q.expand(B, -1, -1), rotvec_to_quat(rot_chart))
        return root_h, root_tilt, quat_to_rotvec(q)


def chordal_mean_quat(rotvecs: np.ndarray) -> np.ndarray:
    """(N,3) -> (4,) quaternion (x,y,z,w) of the chordal L2 mean rotation."""
    return R.from_rotvec(rotvecs).mean().as_quat()
