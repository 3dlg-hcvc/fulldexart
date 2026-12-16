"""Mirrored postures for the starts of the key body poses."""

import numpy as np
from scipy.spatial.transform import Rotation as R

RX = R.from_euler("x", 90, degrees=True)
PAIRS = [(0, 1), (3, 4), (6, 7), (9, 10), (12, 13), (15, 16), (17, 18), (19, 20)]


def mirror_z(go_z, bp):
    bp = np.asarray(bp, np.float64).reshape(21, 3).copy()
    for a, b in PAIRS:
        bp[[a, b]] = bp[[b, a]]
    bp[:, 1:] *= -1.0
    Rg = R.from_rotvec(np.asarray(go_z, np.float64).reshape(3)).as_matrix()
    f = Rg @ np.array([0.0, 0.0, 1.0])
    f[2] = 0.0
    f /= max(np.linalg.norm(f), 1e-09)
    n = np.cross(f, [0.0, 0.0, 1.0])
    n /= max(np.linalg.norm(n), 1e-09)
    Mw = np.eye(3) - 2.0 * np.outer(n, n)
    Mb = np.diag([-1.0, 1.0, 1.0])
    return (R.from_matrix(Mw @ Rg @ Mb).as_rotvec(), bp)
