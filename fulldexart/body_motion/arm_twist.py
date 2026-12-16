"""The twist of the forearm as one continuous quantity: elbow and wrist both turn about the forearm's axis, and only
their sum is visible in the hand. The sum is kept continuous in time and divided between the two joints within their
ranges.
"""

import math
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation as R

ELBOW_TWIST_DEG = (-50.0, 70.0)


def _wrap(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def twist(rv, a):
    q = R.from_rotvec(np.asarray(rv, np.float64)).as_quat()
    return _wrap(2.0 * np.arctan2(q[:, :3] @ a, q[:, 3]))


def total(bp, ei, wi, a, anchor):
    b = np.asarray(bp, np.float64).reshape(len(bp), -1, 3)
    w = _wrap(twist(b[:, ei], a) + twist(b[:, wi], a))
    u = np.unwrap(w)
    return u - 2.0 * math.pi * round((u[anchor] - w[anchor]) / (2.0 * math.pi))


def gauge(bp, ei, wi, a, wrist_rng, elbow_rng, anchor, margin=math.radians(2.0), ease=math.radians(20.0)):
    b = np.array(bp, np.float64).reshape(len(bp), -1, 3)
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    T = total(b, ei, wi, a, anchor)
    (lo_w, hi_w) = (wrist_rng[0] + margin, wrist_rng[1] - margin)
    (lo_e, hi_e) = elbow_rng
    th_s = np.clip(0.5 * T, np.maximum(lo_w, T - hi_e), np.minimum(hi_w, T - lo_e))
    th_s = np.clip(th_s, lo_w, hi_w)
    (wrist_twist, elbow_twist) = (twist(b[:, wi], a), twist(b[:, ei], a))

    def out_of(x, lo, hi):
        return np.clip(np.maximum(lo - x, x - hi) / ease, 0.0, 1.0)

    w = np.maximum(out_of(wrist_twist, lo_w, hi_w), out_of(elbow_twist, lo_e, hi_e))
    w = uniform_filter1d(maximum_filter1d(w, 21, mode="nearest"), 21, mode="nearest")
    th = wrist_twist + w * _wrap(th_s - wrist_twist)
    tau = _wrap(wrist_twist - th)
    Tw = R.from_rotvec(tau[:, None] * a[None])
    b[:, ei] = (R.from_rotvec(b[:, ei]) * Tw).as_rotvec()
    b[:, wi] = (Tw.inv() * R.from_rotvec(b[:, wi])).as_rotvec()
    return (
        b,
        dict(
            T_deg=[round(math.degrees(float(T.min())), 1), round(math.degrees(float(T.max())), 1)],
            moved_deg=round(math.degrees(float(np.abs(tau).max())), 1),
        ),
    )


def route(
    bp,
    ei,
    wi,
    a,
    f_in,
    f_out,
    lo,
    hi,
    near=math.radians(25.0),
    near_w=math.radians(30.0),
    slack=math.radians(10.0),
    bend=math.radians(100.0),
):
    b = np.array(bp, np.float64).reshape(len(bp), -1, 3)
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    F = len(b)
    T = total(b, ei, wi, a, int(f_in))
    info = {}
    Wq = R.from_rotvec(b[:, wi])
    Wa = np.linalg.norm(b[:, wi], axis=1)
    for name, idx in (("reach", np.arange(int(f_in), -1, -1)), ("release", np.arange(int(f_out), F))):
        if len(idx) < 3:
            continue
        U = T[idx]
        rest = _wrap(U[-1])
        k = U[-1] - rest
        (hi_, lo_) = (max(hi, U[0] + slack), min(lo, U[0] - slack))
        over = float(Wa[idx[1:]].max())
        if (
            abs(k) < 1e-06
            and (not ((U[1:] > hi_) | (U[1:] < lo_)).any())
            and (over <= max(bend, float(Wa[idx[0]]) + slack))
        ):
            continue
        Uk = U - k
        dW = (Wq[int(idx[-1])].inv() * Wq[idx]).magnitude()
        m = len(U) - 1
        while m > 1 and abs(Uk[m - 1] - rest) <= near and (dW[m - 1] <= near_w):
            m -= 1
        x = np.arange(m + 1) / float(max(m, 1))
        s = x**3 * (10.0 - 15.0 * x + 6.0 * x * x)
        fr = idx[: m + 1]
        (e0, e1) = (twist(b[int(fr[0]) : int(fr[0]) + 1, ei], a)[0], twist(b[int(fr[-1]) : int(fr[-1]) + 1, ei], a)[0])
        e_now = np.unwrap(twist(b[fr, ei], a))
        e_now = e_now - 2.0 * math.pi * round((e_now[0] - e0) / (2.0 * math.pi))
        b[fr, ei] = (
            R.from_rotvec(b[fr, ei]) * R.from_rotvec((e0 + _wrap(e1 - e0) * s - e_now)[:, None] * a[None])
        ).as_rotvec()
        (Wh, Ws) = (Wq[int(fr[0])], Wq[int(fr[-1])])
        rel = (Wh.inv() * Ws).as_rotvec()
        b[fr, wi] = (Wh * R.from_rotvec(s[:, None] * rel[None])).as_rotvec()
        info[name] = dict(
            frames=[int(min(fr[0], fr[-1])), int(max(fr[0], fr[-1]))],
            wound_turns=int(round(k / (2.0 * math.pi))),
            T_was_deg=[round(math.degrees(float(U.min())), 1), round(math.degrees(float(U.max())), 1)],
            wrist_was_deg=round(math.degrees(over), 1),
            wrist_turn_deg=round(math.degrees(float(np.linalg.norm(rel))), 1),
        )
    return (b, info)
