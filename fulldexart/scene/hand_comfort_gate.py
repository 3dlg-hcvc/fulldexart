"""The comfort of a grasping wrist for a body that stands at a given place.

The learned wrist comfort model gives the negative log likelihood of a wrist pose given the pelvis position, the heading, the body
proportions and the feet on the floor, and its percentile among real held-out hands. The wrist pose is read from the hand's
joints: the five knuckles are rigid with the wrist, so a rigid fit of their offsets to those of the same body's hand in its
zero pose gives the wrist's rotation. Joints are in the z-up world (MANO order: wrist, index, middle, pinky, ring, thumb). The
model takes heights above the floor, so the height of the episode's floor is subtracted.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

KNUCKLES = (1, 4, 7, 10, 13)  # first joints of index, middle, pinky, ring and thumb


def episode_floor_z(episode) -> float:
    """The height of the floor in the scene of an episode."""
    from fulldexart.scene.episode_frame import frame_metadata_path, load_room_frame

    return load_room_frame(frame_metadata_path(episode))[1]


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation R that minimizes |R a_i - b_i| over the rows."""
    h = a.T @ b
    (u, _s, vt) = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


class HandComfort:
    """The comfort model with the proportions and the zero-pose hands of an episode's body."""

    def __init__(self, episode: Path, device: str = "cpu"):
        import torch
        from fulldexart.priors.models.api import PosePrior
        from fulldexart.priors.models.wrist_comfort import load_hand_comfort

        self.torch = torch
        self.model = load_hand_comfort(device="cpu")
        self.floor_z = episode_floor_z(episode)
        with np.load(Path(episode) / "stage2/manipulation_seed_motion.npz", allow_pickle=True) as z:
            betas = np.asarray(z["production_betas"], np.float32).reshape(1, -1)
            gender = str(np.asarray(z.get("gender", z.get("production_gender", "male"))).reshape(()))
        prior = PosePrior.load(device="cpu", canonicalize_inputs=True)
        self.ctx = prior.proportions_from_smplx(betas[:, :10], gender=gender)
        from fulldexart.scene import native_smplx_hand as NH

        context = NH.episode_context(episode)
        self.canonical = {}
        for side in ("right", "left"):
            params = dict(
                native_smplx_hand=context,
                is_rhand=side == "right",
                scale=1.0,
                hand_pose=np.zeros(45, np.float32),
                global_orient=np.zeros(3, np.float32),
                transl=np.zeros(3, np.float32),
            )
            with torch.no_grad():
                (_v, j) = NH.forward(params, device)
            j = j.cpu().numpy().astype(np.float64)
            self.canonical[side] = j[list(KNUCKLES)] - j[0]

    def wrist(self, joints_zup: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation) of the wrist from the joints of a hand."""
        joints = np.asarray(joints_zup, np.float64).reshape(-1, 3)
        return (joints[0], kabsch(self.canonical[side], joints[list(KNUCKLES)] - joints[0]))

    def score(self, joints_zup, side: str, pelvis_xy, heading: float) -> dict:
        """dict(nats, percentile) of a hand for a body with its pelvis at `pelvis_xy` and the given heading."""
        torch = self.torch
        (pos, rot) = self.wrist(joints_zup, side)
        pos = pos - np.array([0.0, 0.0, self.floor_z])
        with torch.no_grad():
            cost = self.model.score(
                torch.tensor(pos[None], dtype=torch.float32),
                torch.tensor(rot[None], dtype=torch.float32),
                torch.tensor(np.asarray(pelvis_xy, np.float32)[None]),
                torch.tensor([float(heading)], dtype=torch.float32),
                self.ctx,
                side=side,
                planted=True,
            )
            pct = self.model.percentile(cost)
        return dict(nats=round(float(cost[0]), 2), percentile=round(float(pct[0]), 1))


def stance_frame(S, case, root_joints_yup: np.ndarray, global_orient_yup) -> tuple[np.ndarray, float]:
    """(pelvis xy, heading) in the z-up world of a body given in the solver frame (y-up)."""
    import torch
    from scipy.spatial.transform import Rotation as R
    from fulldexart.priors.models.motion_api import heading_tilt_torch

    to_world = lambda p: np.asarray(S._from_solver(case, np.asarray(p, float).reshape(-1, 3)))
    pelvis = to_world(root_joints_yup)[0]
    origin = to_world(np.zeros(3))[0]
    rot_sw = np.stack([to_world(e)[0] - origin for e in np.eye(3)], 1)
    go = (R.from_matrix(rot_sw) * R.from_rotvec(np.asarray(global_orient_yup, float).reshape(3))).as_rotvec()
    (head, _) = heading_tilt_torch(torch.tensor(go[None], dtype=torch.float32))
    return (pelvis[:2], float(head.reshape(-1)[0]))
