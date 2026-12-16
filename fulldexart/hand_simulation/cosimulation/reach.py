"""The release within the body's arm reach.

The wrist's distance from the body's shoulder, from the body motion: the release planner keeps it below a fraction of the arm's
length, and the plan's largest reach is reported.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

SH = {False: (16, 18, 20), True: (17, 19, 21)}


def reach_data(st):
    """The body's arm: the shoulder's path and the arm's length from the body motion."""
    br = str(st.call['seat']['body_run'])
    b = st.call['b']
    z = np.load(Path(br) / 'manipulation_motion_full.npz', allow_pickle=True)
    J = np.asarray(z['smplx_joints'], float)
    Wt_w, Wt_s = (np.asarray(b['wrist_T_world'], float), np.asarray(b['wrist_T_solver'], float))
    M = Wt_w[0] @ np.linalg.inv(Wt_s[0])
    Jw = J @ M[:3, :3].T + M[:3, 3]
    s, e, w = SH[bool(st.is_r)]
    fr = np.asarray(b['frames'], int)
    chk = float(np.linalg.norm(Jw[np.clip(fr, 0, len(Jw) - 1), w] - Wt_w[:, :3, 3], axis=1).max()) * 1000.0
    if chk > 5.0:
        raise ValueError(f"body pass wrist vs bundle wrist {chk:.1f} mm: not the bundle's body")
    L = float(np.linalg.norm(Jw[0, e] - Jw[0, s]) + np.linalg.norm(Jw[0, w] - Jw[0, e]))
    return dict(
        S_all=Jw[:, s],
        W_all=Jw[:, w],
        L=L,
        dbody=np.linalg.norm(Jw[:, w] - Jw[:, s], axis=1),
        body_run=br,
        check_mm=round(chk, 3),
    )


def wrist_reach_offset(st, f0):
    """The body's wrist joint in the simulated hand's root frame."""
    b = st.call['b']
    fr = list(np.asarray(b['frames'], int))
    i = fr.index(f0) if f0 in fr else int(np.clip(f0, 0, len(fr) - 1))
    D = np.linalg.inv(np.asarray(b['palm_T_world'], float)[i]) @ np.asarray(b['wrist_T_world'], float)[i]
    PD = np.asarray(st.P0, float) @ D
    return np.asarray(st.R0, float).T @ (PD[:3, 3] - np.asarray(st.p0, float))


def plan_reach_ratio(st, ad, res, f0, v):
    """The release plan's reach: its largest wrist distance over the arm's length, the frames beyond it, the excess."""
    J0m = st.J0 if st.is_r else np.array([-1.0, 1.0, 1.0]) * st.J0
    n = len(ad['S_all'])
    rows = []
    for f, (rv, tr) in sorted(res['root'].items()):
        p = np.asarray(tr, float) + J0m
        wpt = p + Rot.from_rotvec(np.asarray(rv, float)).as_matrix() @ v
        k = int(np.clip(f, 0, n - 1))
        rows.append(
            (f, float(np.linalg.norm(wpt - ad['S_all'][k])) / ad['L'], float(np.linalg.norm(wpt - ad['W_all'][k])) * 1000.0)
        )
    r = np.array([x[1] for x in rows]) if rows else np.zeros(0)
    bad = r > 0.995
    return dict(
        frames=len(rows),
        reach_max=round(float(r.max()), 3) if len(r) else None,
        frames_beyond=int(bad.sum()),
        excess_mm=round(float(((r - 1.0) * ad['L'] * 1000.0)[bad].max()), 1) if bad.any() else 0.0,
        sim_vs_body_wrist_mm=round(max([x[2] for x in rows] or [0.0]), 1),
        f0=int(f0),
    )
