"""Where people hold the arm they are not reaching with: recorded postures of the idle arm, looked up by the body's lean
and height.
"""

import numpy as np
from fulldexart.body_motion import posture_data as PD
from scipy.spatial.transform import Rotation as R

M = np.diag([-1.0, 1.0, 1.0])
_Z = None


def table():
    global _Z
    if _Z is None:
        z = PD.load(PD.FREE_ARM_CENSUS)
        _Z = dict(z)
        _Z["s_p"] = float(z["bandwidth"][0])
        _Z["s_k"] = float(z["bandwidth"][1])
    return _Z


def target(pitch, knee, q_ref=None):
    Z = table()
    w0 = Z["v"] * np.exp(-0.5 * ((Z["pitch"] - pitch) / Z["s_p"]) ** 2 - 0.5 * ((Z["knee"] - knee) / Z["s_k"]) ** 2)
    w = w0
    if q_ref is not None:
        d2 = ((Z["q"] - np.asarray(q_ref, np.float64)[None]) ** 2).sum(1)
        s = float(Z["bandwidth_q"])
        for _ in range(8):
            w = w0 * np.exp(-0.5 * (d2 - d2.min()) / s**2)
            if float(w.sum()) ** 2 / max(float((w**2).sum()), 1e-30) >= 20.0:
                break
            s *= 1.5
    w = w / max(float(w.sum()), 1e-12)
    return dict(
        n_eff=float(1.0 / (w**2).sum()),
        **{k: R.from_quat(Z[k]).mean(weights=w) for k in ("collar", "shoulder", "elbow", "wrist")},
    )


def hang_median(pitch, knee):
    Z = table()
    w = Z["v"] * np.exp(-0.5 * ((Z["pitch"] - pitch) / Z["s_p"]) ** 2 - 0.5 * ((Z["knee"] - knee) / Z["s_k"]) ** 2)
    c = 1.0 + Z["q"][:, 1].astype(np.float64) / np.linalg.norm(Z["q"].astype(np.float64), axis=1)
    o = np.argsort(c)
    return float(c[o][int(np.searchsorted(np.cumsum(w[o]) / float(w.sum()), 0.5))])


def mirrored(r):
    return R.from_matrix(M @ r.as_matrix() @ M)


def features(J):
    J = np.asarray(J, np.float64)
    up = J[12] - J[0]
    p = float(np.degrees(np.arccos(np.clip(up[1] / np.linalg.norm(up), -1.0, 1.0))))

    def ang(u, v):
        return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))

    k = 0.5 * (180.0 - ang(J[1] - J[4], J[7] - J[4]) + (180.0 - ang(J[2] - J[5], J[8] - J[5])))
    return (p, k)
