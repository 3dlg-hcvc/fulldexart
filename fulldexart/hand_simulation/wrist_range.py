"""Wrist range of the body (numpy): the wrist terms of the hand-part co-simulation's arm and the grasp selection's wrist check.

The local wrist rotation L = R_forearm^T R_hand (3x3; both global rotations in one frame: the forearm is the SMPL-X elbow
joint, the hand the wrist joint or the palm) splits into a twist about c0 (the forearm axis at rest), then the remaining swing's
rotation-vector components along c1 and c2. For a palm-down T-pose hand c1 is the body's forward axis (flexion / extension) and
c2 the vertical (radial / ulnar deviation). The axes are fixed in the forearm's frame (rows of AXES_REST, the rest pose), so the
components are not linear in world rotations far from rest: evaluate them on the candidate rotation itself.

Bands (deg; per component (lo, hi)), from the wrist rotations of the motion prior's training motions:
  ROM      the range of real wrists: P0.1 / P99.9 over all frames; ROM_TOTAL: P99.9 of the whole rotation angle
  COMFORT  the comfortable range: P2.5 / P97.5 over low reaching frames (arm at least 0.8 extended, raised at least 45 deg,
           wrist below the pelvis); COMFORT_TOTAL: P97.5 of the whole rotation angle there
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

AXES_REST = {
    "left": np.array([[0.9957332611083984, 0.0097685307264328, 0.09175938367843628],
                      [-0.09197758138179779, 0.02490800805389881, 0.9954495429992676],
                      [0.0074385362677276134, -0.999642014503479, 0.025700217112898827]]),
    "right": np.array([[-0.997951090335846, 0.06135493516921997, -0.018146207556128502],
                       [-0.01647658832371235, 0.027609819546341896, 0.9994829893112183],
                       [0.06182422861456871, 0.9977341294288635, -0.026542330160737038]]),
}
ROM = {"left": ((-79.8, 58.8), (-47.2, 84.3), (-50.3, 53.1)), "right": ((-77.4, 72.5), (-90.3, 53.8), (-48.5, 52.1))}
ROM_TOTAL = {"left": 94.0, "right": 98.0}
COMFORT = {"left": ((-58.3, 19.2), (-18.8, 48.0), (-23.8, 27.6)), "right": ((-24.3, 67.0), (-51.5, 22.8), (-26.9, 25.1))}
COMFORT_TOTAL = {"left": 67.0, "right": 73.7}


def _quat(Rm):
    """(...,3,3) -> (...,4) x, y, z, w with w >= 0."""
    sh = Rm.shape[:-2]
    q = R.from_matrix(np.asarray(Rm, np.float64).reshape(-1, 3, 3)).as_quat().reshape(*sh, 4)
    return q * np.where(q[..., 3:4] < 0, -1., 1.)


def components(L, side):
    """Local wrist rotations (...,3,3) -> (...,4) deg: twist about c0, swing components along c1 and c2, the whole angle."""
    ax = AXES_REST[side]
    q = _quat(L)
    p = (q[..., :3] * ax[0]).sum(-1)
    tw = 2 * np.arctan2(p, q[..., 3])
    tw = np.arctan2(np.sin(tw), np.cos(tw))
    qt = np.concatenate([p[..., None] * ax[0], q[..., 3:4]], -1)
    qt = qt / np.maximum(np.linalg.norm(qt, axis=-1, keepdims=True), 1e-12)
    x1, y1, z1, w1 = np.moveaxis(q, -1, 0)
    x2, y2, z2, w2 = -qt[..., 0], -qt[..., 1], -qt[..., 2], qt[..., 3]               # swing = q * conj(twist)
    sq = np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                   w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)
    sq = sq * np.where(sq[..., 3:4] < 0, -1., 1.)
    vn = np.linalg.norm(sq[..., :3], axis=-1, keepdims=True)
    sw = sq[..., :3] / np.maximum(vn, 1e-12) * (2 * np.arctan2(vn, sq[..., 3:4]))
    total = 2 * np.arctan2(np.linalg.norm(q[..., :3], axis=-1), q[..., 3])
    return np.degrees(np.stack([tw, (sw * ax[1]).sum(-1), (sw * ax[2]).sum(-1), total], -1))


def margins(L, side, band="comfort"):
    """Local wrist rotations (...,3,3) -> (...,3,2) deg left per component toward [negative, positive] before the band's
    edge (negative: past it), and (...,) deg left on the whole angle. band: "comfort" or "rom"."""
    c = components(L, side)
    B = np.asarray((COMFORT if band == "comfort" else ROM)[side], np.float64)
    tmax = (COMFORT_TOTAL if band == "comfort" else ROM_TOTAL)[side]
    return np.stack([c[..., :3] - B[:, 0], B[:, 1] - c[..., :3]], -1), tmax - c[..., 3]
