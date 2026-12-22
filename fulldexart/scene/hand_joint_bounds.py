"""Anatomical limits of the finger joints of a MANO hand.

The rotation of each joint is split along three axes of its rest frame: flexion, spread and the bone itself; each component has a
range.
"""

import numpy as np
import torch


class HandJointBounds:
    """The limits for the hand of a fit (its shape and side)."""

    def __init__(self, engine, frame="bone"):
        """``frame``: 'bone' splits every joint along its bone and the palm; 'mano' splits the ten hinge joints (the two outer joints of each
        finger, the two of the thumb) along MANO's own axes (_mano_hinges), 'mano_all' all fifteen.
        """
        p = dict(engine.params, global_orient=np.zeros(3), transl=np.zeros(3), hand_pose=np.zeros(45))
        with torch.no_grad():
            (v, j) = engine.K.mano_forward(p, "cpu")
        from fulldexart.body_motion.anatomical import MANO_JOINT_NAMES, build_dof_spec

        self.names = MANO_JOINT_NAMES[1:]
        axis = j[4] - j[0]
        radial = j[1] - j[7]
        palmar = torch.linalg.cross(radial, axis)
        if not bool(p.get("is_rhand", True)):
            palmar = -palmar
        palmar = palmar / palmar.norm().clamp_min(1e-09)
        tips = {3: 320, 6: 443, 9: 671, 12: 554, 15: 744}
        bases = []
        lo = []
        hi = []
        for spec in build_dof_spec():
            k = spec.mano_joint
            bone = (v[tips[k]] if k in tips else j[k + 1]) - j[k]
            bone = bone / bone.norm().clamp_min(1e-09)
            flex = torch.linalg.cross(bone, palmar)
            flex = flex / flex.norm().clamp_min(1e-09)
            spread = torch.linalg.cross(bone, flex)
            bases.append(torch.stack([flex, spread, bone]))
            lower = [-np.radians(10)] * 3
            upper = [np.radians(10)] * 3
            for dof in spec.dofs:
                i = {"flexion": 0, "abduction": 1, "axial": 2}[dof.kind]
                lower[i] = dof.lower
                upper[i] = dof.upper
            lo.append(lower)
            hi.append(upper)
        self.basis = torch.stack(bases)
        self.lower = torch.tensor(lo, dtype=torch.float32)
        self.upper = torch.tensor(hi, dtype=torch.float32)
        if frame not in ("bone", "mano", "mano_all"):
            raise ValueError(f"unknown joint frame {frame!r}")
        self.frame = frame
        if frame != "bone":
            self._mano_hinges(bool(p.get("is_rhand", True)), all_joints=frame == "mano_all")

    def _mano_hinges(self, is_rhand, k_sd=2.5, all_joints=False):
        """The ten hinge joints in the principal rotation axes of MANO's pose data.

        Flexion is the first axis of the joint's block of hands_components and keeps its anatomical range; the other two components stay
        within ``k_sd`` standard deviations of MANO's mean hand. The knuckles and the base of the thumb, which also spread, keep the
        bone frame unless ``all_joints``. A left hand mirrors the right one's axes (x, -y, -z).
        """
        import pickle
        from fulldexart.grasp_synthesis.grasp_taxonomy.mano_prior import mano_file

        d = pickle.load(open(mano_file(), "rb"), encoding="latin1")
        C = np.asarray(d["hands_components"], np.float64)
        mean = np.asarray(d["hands_mean"], np.float64)
        M = np.ones(3) if is_rhand else np.array([1.0, -1.0, -1.0])
        basis = self.basis.clone()
        lo = self.lower.clone()
        hi = self.upper.clone()
        for j in range(15):
            if j % 3 == 0 and (not all_joints):
                continue
            (_, s, vt) = np.linalg.svd(C[:, 3 * j : 3 * j + 3], full_matrices=False)
            (a1, a2) = (vt[0] * M, vt[1] * M)
            if float(a1 @ basis[j, 0].double().numpy()) < 0:
                a1 = -a1
            a3 = np.cross(a1, a2)
            frame = np.stack([a1, a2, a3])
            mu = frame @ (mean[3 * j : 3 * j + 3] * M)
            basis[j] = torch.tensor(frame, dtype=basis.dtype)
            lo[j, 1:] = torch.tensor(mu[1:] - k_sd * s[1:], dtype=lo.dtype)
            hi[j, 1:] = torch.tensor(mu[1:] + k_sd * s[1:], dtype=hi.dtype)
        (self.basis, self.lower, self.upper) = (basis, lo, hi)

    def components(self, hp):
        """The (flexion, spread, bone) component of each joint, angles wrapped to +-180 degrees."""
        rv = hp.reshape(15, 3)
        angle = rv.norm(dim=-1, keepdim=True)
        wrapped = torch.remainder(angle + np.pi, 2 * np.pi) - np.pi
        rv = rv * torch.where(angle < 1e-06, torch.ones_like(angle), wrapped / angle.clamp_min(1e-09))
        return torch.einsum("jdc,jc->jd", self.basis, rv)

    def margins(self, hp):
        """The distance of every component to its two limits (negative outside)."""
        q = self.components(hp)
        return torch.cat([(q - self.lower).flatten(), (self.upper - q).flatten()])

    def project(self, hp):
        """The pose with every component clamped to its range."""
        # Bounds are fixed for the entire fit. Reports still use the CPU copy.
        if getattr(self, "_project_key", None) != (hp.device, hp.dtype):
            self._project_bounds = (self.basis.to(hp), self.lower.to(hp), self.upper.to(hp))
            self._project_key = (hp.device, hp.dtype)
        basis, lower, upper = self._project_bounds
        rv = hp.reshape(15, 3)
        angle = rv.norm(dim=-1, keepdim=True)
        wrapped = torch.remainder(angle + np.pi, 2 * np.pi) - np.pi
        rv = rv * torch.where(angle < 1e-06, torch.ones_like(angle), wrapped / angle.clamp_min(1e-09))
        q = torch.einsum("jdc,jc->jd", basis, rv)
        q = torch.maximum(lower, torch.minimum(upper, q))
        return torch.einsum("jdc,jd->jc", basis, q).reshape_as(hp)

    def report(self, hp):
        """Every component with its range, and the largest violation (degrees)."""
        q = self.components(hp).detach()
        violation = torch.maximum(self.lower - q, q - self.upper).clamp_min(0)
        return dict(
            valid=bool(violation.max() < 1e-05),
            maximum_violation_deg=float(torch.rad2deg(violation.max())),
            joints=[
                dict(
                    name=n,
                    angles_deg=torch.rad2deg(q[i]).tolist(),
                    lower_deg=torch.rad2deg(self.lower[i]).tolist(),
                    upper_deg=torch.rad2deg(self.upper[i]).tolist(),
                    violation_deg=float(torch.rad2deg(violation[i].max())),
                )
                for (i, n) in enumerate(self.names)
            ],
        )
