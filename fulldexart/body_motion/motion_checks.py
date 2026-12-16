"""Checks of a drawn motion's body (walking direction, height of the pelvis, idle arm, bounce, gait), for choosing among
the samples.
"""

import numpy as np

(FWD_RISE, BACK_CM, RIDE_MM) = (15.0, 8.0, 17.6)
(PATH_S, STRAY) = (38.0, 25.0)
SWING_CM = 9.0
(WALK_V_REST, WALK_SWING, WALK_STEP_CM, WALK_FLIGHT) = (0.8, 20, 75.0, 3)
(WALK_LEAN_CM, WALK_GLIDE_CM) = (11.0, 2.0)
(WALK_KICK_CM, WALK_KICK_DEG) = (43.0, 46.0)
(WALK_SOFT_DEG, WALK_SOFT_CM) = (40.6, 7.0)
WALK_OVER_CM = 8.0


def walk_dir(P, r0):
    w = P[r0] - P[max(r0 - 40, 0)]
    L = float(np.linalg.norm(w))
    return w / L if L > 1e-06 else None


def fwd_back(P, r0, m0, d):
    if d is None:
        return (0.0, 0.0)
    wlo = max(r0 - 20, 1)
    vf = np.diff(P, axis=0) * 1000 @ d
    s = vf[wlo:m0]
    if not len(s):
        return (0.0, 0.0)
    fr = np.where(s > 0, s - np.maximum(np.minimum.accumulate(s), 0.0), 0.0)
    prog = (P - P[m0]) @ d
    i = int(np.argmax(prog[wlo : m0 + 1])) + wlo
    return (float(fr.max()), float(prog[i] - prog[i : m0 + 1].min()) * 100)


def ride(P, A, m0, d=None):
    a = max(m0 - 44, 0)
    vv = np.diff(P[a : m0 + 1], axis=0) * 1000
    if d is not None:
        vv = vv - np.minimum(vv @ d, 0.0)[:, None] * d[None]
    vp = np.linalg.norm(vv, axis=1)
    va = np.linalg.norm(np.diff(A[a : m0 + 1], axis=0), axis=2) * 1000
    pl = (va < 5.0).all(1)
    if len(vp) < 3:
        return 0.0
    vs = np.convolve(vp, np.ones(3) / 3.0, mode="same")
    pl3 = pl & np.r_[pl[0], pl[:-1]] & np.r_[pl[1:], pl[-1]]
    return float(vs[pl3].max()) if pl3.any() else 0.0


def free_arm(J, r0, m0, m1, side):
    fw = 21 if side.startswith("l") else 20
    fs = fw - 4
    up = np.array([0.0, 1.0, 0.0])
    w = slice(m0, m1 + 1)
    lat = J[w, 16] - J[w, 17]
    lat = lat - (lat @ up)[:, None] * up
    lat = lat / np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-09)
    fwd = np.cross(lat, up)
    rel = J[w, fw] - J[w, fs]
    q = np.stack([(rel * lat).sum(1), (rel * fwd).sum(1), rel[:, 1]], 1)
    path = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    dur = max((m1 - m0) / 30.0, 0.1)
    wr = (J[r0 : len(J) - 1, fw, 1] - J[r0 : len(J) - 1, fs, 1]) * 100
    return (
        path / dur * 100,
        float(np.linalg.norm(q - np.median(q, axis=0), axis=1).max()) * 100,
        int((wr > 0.0).sum()),
    )


def bounce(J, r0):
    y = J[:, 0, 1]
    (a, b) = (12, r0 - 16)
    if b - a < 21:
        return 0.0
    return max((float(y[i : i + 20].max() - y[i : i + 20].min()) for i in range(a, b - 19))) * 100


def _runs(m):
    (out, s) = ([], None)
    for i, v in enumerate(m):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(m) - 1))
    return out


def gait(J, f_s, flight=0):
    T = min(len(J), int(f_s) + 1)
    J = J[:T]
    pel = J[:, 0]
    dall = pel[-1] - pel[0]
    dall[1] = 0.0
    dall = dall / max(float(np.linalg.norm(dall)), 1e-09)
    wdir = np.zeros((T, 3))
    for t in range(T):
        dv = pel[min(T - 1, t + 8)] - pel[max(0, t - 8)]
        dv = dv.copy()
        dv[1] = 0.0
        n_ = float(np.linalg.norm(dv))
        wdir[t] = dv / n_ if n_ > 0.04 else dall
    mid = {"L": 0.5 * (J[:, 7] + J[:, 10]), "R": 0.5 * (J[:, 8] + J[:, 11])}
    steps = []
    for k, o in (("L", "R"), ("R", "L")):
        g = mid[k][:, [0, 2]]
        v = np.zeros(T)
        v[1:-1] = np.linalg.norm(g[2:] - g[:-2], axis=1) / 2.0 * 30.0
        if T > 1:
            v[0] = np.linalg.norm(g[1] - g[0]) * 30.0
            v[-1] = np.linalg.norm(g[-1] - g[-2]) * 30.0
        m = v > 0.2
        for a, b in _runs(~m):
            if a > 0 and b < T - 1 and (b - a + 1 <= 2):
                m[a : b + 1] = True
        for a, b in _runs(m):
            (s0, e_) = (max(a - 1, 0), min(b + 1, T - 1))
            trav = float(np.linalg.norm((mid[k][e_] - mid[k][s0])[[0, 2]]))
            if trav >= 0.1:
                steps.append((a, b - a + 1, float((mid[k][e_] - mid[o][e_]) @ wdir[e_]) * 100.0, k))
    steps.sort()
    path = float(np.linalg.norm(np.diff(pel[:, [0, 2]], axis=0), axis=1).sum())
    first = steps[0][0] if steps else T
    v_rest = path / max((T - 1 - first) / 30.0, 0.001)
    swing = max([s[1] for s in steps], default=0)
    step = max([s[2] for s in steps], default=0.0)
    fail = [
        n
        for (n, c) in (
            ("late start", v_rest > WALK_V_REST),
            ("long swing", swing >= WALK_SWING),
            ("lunge", step > WALK_STEP_CM),
            ("off the floor", float(flight or 0) >= WALK_FLIGHT),
        )
        if c
    ]
    lean = glide = None
    if steps:
        (a0, n0, _, k0) = steps[0]
        lean = float((pel[a0] - pel[0]) @ dall) * 100.0
        (an, ba) = (7, 10) if k0 == "L" else (8, 11)
        e0 = min(a0 + n0 + 1, T)
        glide = float(np.minimum(J[a0:e0, an, 1] - J[0, an, 1], J[a0:e0, ba, 1] - J[0, ba, 1]).max()) * 100.0
        foot0 = (mid[k0][a0:e0] - mid[k0][0]) @ dall
        pel0 = (pel[a0:e0] - pel[0]) @ dall
        kick = float((foot0 - pel0).max()) * 100.0
        over = float((foot0 - foot0[-1]).max()) * 100.0
        (hi, kn) = (1, 4) if k0 == "L" else (2, 5)
        th = J[a0:e0, kn] - J[a0:e0, hi]
        thigh = float(
            np.degrees(np.arccos(np.clip(-th[:, 1] / np.maximum(np.linalg.norm(th, axis=1), 1e-09), -1.0, 1.0))).max()
        )
        fail = fail + [
            n
            for (n, c) in (
                ("late foot", lean > WALK_LEAN_CM),
                ("glide", glide < WALK_GLIDE_CM),
                ("kick", kick > WALK_KICK_CM or thigh > WALK_KICK_DEG or over > WALK_OVER_CM),
            )
            if c
        ]
    soft = int(thigh > WALK_SOFT_DEG) + int(glide > WALK_SOFT_CM) if steps else 0
    return dict(
        fail=fail,
        soft=soft,
        first=int(first),
        v_rest=round(v_rest, 2),
        swing=int(swing),
        step_cm=round(step, 1),
        flight=flight,
        lean_cm=None if lean is None else round(lean, 1),
        first_clear_cm=None if glide is None else round(glide, 1),
        kick_cm=round(kick, 1) if steps else None,
        thigh_deg=round(thigh, 1) if steps else None,
    )


def flags(J, r0, m0, m1, side):
    J = np.asarray(J, np.float64)
    (r0, m0, m1) = (int(r0), int(m0), int(m1))
    P = J[:, 0][:, [0, 2]]
    d = walk_dir(P, r0)
    (fr, back) = fwd_back(P, r0, m0, d)
    rd = ride(P, J[:, [7, 8]][:, :, [0, 2]], m0, d=d)
    (ps, st, wf) = free_arm(J, r0, m0, m1, side)
    bo = bounce(J, r0)
    fail = [
        n
        for (n, v) in (
            ("Q17", round(fr, 1) >= FWD_RISE and round(back, 1) >= BACK_CM),
            ("Q18", round(rd, 1) > RIDE_MM),
            ("Q19", ps > PATH_S or st > STRAY or wf >= 10),
            ("bounce", round(bo, 1) >= SWING_CM),
        )
        if v
    ]
    return dict(
        fail=fail,
        fwd_rise=round(fr, 1),
        back_cm=round(back, 1),
        ride_mm=round(rd, 1),
        path_s=round(ps, 1),
        stray=round(st, 1),
        wr_fr=wf,
        bounce_cm=round(bo, 1),
    )
