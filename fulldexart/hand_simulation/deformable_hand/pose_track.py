"""The start guess of the next solve along a motion: the last two states extrapolated along the new pose
change, the stuck contact patch kept in place (pose_predictor).
"""

import numpy as np
from scipy.spatial.transform import Rotation

LEVER = 0.01


def pose_predictor(solver, hist, R, t):
    """The start guess for pose (R, t): the last two states extrapolated by the share of the last pose change that
    the new one repeats; without a history, the stuck contact patch kept and the rest moved with the bones."""
    R1, t1, s1 = hist[-1]
    if len(hist) >= 2:
        R2, t2, s2 = hist[-2]
        d_last = np.r_[t1 - t2, LEVER * Rotation.from_matrix(R1 @ R2.T).as_rotvec()]
        d_new = np.r_[t - t1, LEVER * Rotation.from_matrix(R @ R1.T).as_rotvec()]
        nl = float(d_last @ d_last)
        w = float(np.clip(d_new @ d_last / nl, 0.0, 2.0)) if nl > 0 else 0.0
        if w > 0.05:
            return (s1.x + w * (s1.x - s2.x), s1.t + w * (s1.t - s2.t))
    if s1.lam is None:
        return None
    dR = R @ s1.R.T
    gx = (s1.x - solver.pivot - s1.t) @ dR.T + solver.pivot + t
    on = s1.lam > 0
    gx[solver.contact.ids[on]] = s1.x[solver.contact.ids[on]]
    return (gx, np.asarray(t, float).copy())
