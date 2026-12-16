"""SMPL-X forward kinematics and the common landmark set.

Convention for every SMPL-X clip of the training data: ``flat_hand_mean=True`` and full axis-angle hands (15 joints each);
sources with PCA hands or a non-flat hand mean are converted in their loaders.

The common landmarks are defined once on the SMPL-X surface: SMPL-X joint regressor rows plus a few surface vertices (toes,
heels, head top, nose).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import smplx

from fulldexart.priors.models.paths import smplx_file

# (name, kind, index): kind "j" = SMPL-X regressor joint, "v" = SMPL-X vertex id
LANDMARKS = [
    ("pelvis", "j", 0), ("l_hip", "j", 1), ("r_hip", "j", 2),
    ("spine_low", "j", 3), ("spine_mid", "j", 6), ("chest", "j", 9),
    ("neck", "j", 12), ("head", "j", 15),
    ("l_collar", "j", 13), ("r_collar", "j", 14),
    ("l_shoulder", "j", 16), ("r_shoulder", "j", 17),
    ("l_elbow", "j", 18), ("r_elbow", "j", 19),
    ("l_wrist", "j", 20), ("r_wrist", "j", 21),
    ("l_index1", "j", 25), ("l_middle1", "j", 28), ("l_pinky1", "j", 31),
    ("r_index1", "j", 40), ("r_middle1", "j", 43), ("r_pinky1", "j", 46),
    ("l_knee", "j", 4), ("r_knee", "j", 5),
    ("l_ankle", "j", 7), ("r_ankle", "j", 8),
    ("l_toe", "v", 5770), ("r_toe", "v", 8463),       # big toes
    ("l_heel", "v", 8846), ("r_heel", "v", 8635),
    ("head_top", "v", 9003), ("nose", "v", 9120),
]
LANDMARK_NAMES = [n for n, _, _ in LANDMARKS]
LM = {n: i for i, n in enumerate(LANDMARK_NAMES)}
FOOT_LMS = [LM[n] for n in ("l_toe", "r_toe", "l_heel", "r_heel", "l_ankle", "r_ankle")]


@lru_cache(maxsize=None)
def landmark_regressor() -> np.ndarray:
    """(L, 10475) dense matrix: landmarks = R @ smplx_vertices (gender independent)."""
    d = np.load(smplx_file("neutral"), allow_pickle=True)
    J = d["J_regressor"]
    J = J.toarray() if hasattr(J, "toarray") else np.asarray(J)
    Rm = np.zeros((len(LANDMARKS), J.shape[1]), np.float32)
    for i, (_, kind, idx) in enumerate(LANDMARKS):
        if kind == "j":
            Rm[i] = J[idx]      # SMPL-X J_regressor has 55 rows incl. finger bases
        else:
            Rm[i, idx] = 1.0
    return Rm


class SMPLXBody:
    """Batched SMPL-X FK for one gender.  All inputs are numpy/torch (T, ...)."""

    def __init__(self, gender: str = "neutral", device: str = "cuda", num_betas: int = 20):
        self.gender = gender
        self.device = torch.device(device)
        self.num_betas = num_betas
        self.model = smplx.SMPLX(
            str(smplx_file(gender)), gender=gender, use_pca=False,
            flat_hand_mean=True, num_betas=num_betas, num_expression_coeffs=10,
            use_face_contour=False, batch_size=1).to(self.device).eval()
        self.faces = self.model.faces.astype(np.int64)
        self.R_lm = torch.from_numpy(landmark_regressor()).to(self.device)

    def _t(self, x, T, dim):
        if x is None:
            return torch.zeros(T, dim, device=self.device)
        x = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=torch.float32,
                            device=self.device)
        return x.reshape(T, -1) if x.shape[0] == T else x.reshape(1, -1).expand(T, -1)

    @torch.no_grad()
    def forward(self, global_orient, body_pose, transl=None, betas=None, left_hand_pose=None,
                right_hand_pose=None, v_template=None, chunk: int = 2048):
        T = int(np.asarray(global_orient).shape[0]) if not torch.is_tensor(global_orient) else global_orient.shape[0]
        outs_v, outs_j = [], []
        b = self._t(betas, T, self.num_betas)
        if b.shape[1] < self.num_betas:
            b = torch.nn.functional.pad(b, (0, self.num_betas - b.shape[1]))
        b = b[:, :self.num_betas]
        args = dict(global_orient=self._t(global_orient, T, 3), body_pose=self._t(body_pose, T, 63),
                    transl=self._t(transl, T, 3), left_hand_pose=self._t(left_hand_pose, T, 45),
                    right_hand_pose=self._t(right_hand_pose, T, 45), betas=b)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            n = e - s
            kw = {k: v[s:e] for k, v in args.items()}
            z3 = torch.zeros(n, 3, device=self.device)
            extra = {}
            if v_template is not None:
                vt = torch.as_tensor(v_template, dtype=torch.float32, device=self.device)
                extra["v_template"] = vt.reshape(1, -1, 3).expand(n, -1, -1)
            out = self.model(**kw, jaw_pose=z3, leye_pose=z3, reye_pose=z3,
                             expression=torch.zeros(n, 10, device=self.device), return_verts=True, **extra)
            outs_v.append(out.vertices)
            outs_j.append(out.joints[:, :55])
        V = torch.cat(outs_v)
        return V, torch.cat(outs_j)

    def landmarks(self, V: torch.Tensor) -> torch.Tensor:
        return torch.einsum("lv,tvc->tlc", self.R_lm, V)

    @torch.no_grad()
    def rest_pelvis(self, betas=None, v_template=None) -> np.ndarray:
        """Pelvis joint position in the zero pose (needed to rotate the world frame)."""
        z = np.zeros((1, 3), np.float32)
        _, J = self.forward(z, np.zeros((1, 63), np.float32), z, betas, v_template=v_template)
        return J[0, 0].cpu().numpy()


_BODIES: dict = {}


def get_smplx(gender: str = "neutral", device: str = "cuda", num_betas: int = 20) -> SMPLXBody:
    g = (gender or "neutral").lower()
    g = {"m": "male", "f": "female", "n": "neutral"}.get(g, g)
    if g not in ("male", "female", "neutral"):
        g = "neutral"
    key = (g, device, num_betas)
    if key not in _BODIES:
        _BODIES[key] = SMPLXBody(g, device, num_betas)
    return _BODIES[key]
