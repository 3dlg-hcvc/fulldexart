"""The closing arm's drop to its rest when the plain drop is not clear.

The plain drop slerps the closing arm's four joints (collar, shoulder, elbow, wrist) from the grip pose a to the stance's rest pose b.
Here the drop is a family of joint-space paths with the plain drop as its first member:
  path   per joint a quadratic Bezier on SO(3) (de Casteljau: q(u) = slerp(slerp(a, c, u), slerp(c, b, u), u)); the control pose c at
         the geodesic midpoint gives the plain slerp. Members turn the shoulder's control pose by d (deg, parent frame) and move the
         shoulder's and the elbow's control poses along their own geodesic (the joint leads or lags). Smooth by construction, at rest
         at both ends.
  rest   when the stance's rest itself is not clear: the nearest clear rest, the shoulder turned by the smallest r (deg) and the elbow
         kept bent by the smallest share e of its drop that frees the hand.
Nothing is drawn at random: fixed direction sets and magnitudes. The rest candidates are tried in order of their joint-space deviation,
the path members in order of how far their hand goes from the plain drop's hand path, and the nearest misses are refined by a pattern
search; the first clear member is taken, so a plain drop that is clear is kept. 'Clear' is the caller's test.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R_


def _dirs():
    """26 directions: the axes, the face diagonals and the corners of the cube."""
    out = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if (x, y, z) != (0, 0, 0):
                    v = np.array([x, y, z], float); out.append(v / np.linalg.norm(v))
    return out


def _sl(ra, rb, u):
    """Slerp of rotations (single or arrays of equal length) at u (scalar or array): ra * exp(u log(ra^-1 rb))."""
    rv = (ra.inv() * rb).as_rotvec()
    return ra * R_.from_rotvec(rv * np.asarray(u, np.float64).reshape(-1, 1) if np.ndim(rv) == 2 else rv * float(u))


def bezier_pose(a, b, slots, us, shoulder_deg=(0., 0., 0.), shoulder_phase=0., elbow_phase=0.):
    """(n, 21, 3) body poses: b everywhere, the arm joints `slots` (collar, shoulder, elbow, wrist) on their Bezier a -> b."""
    us = np.asarray(us, np.float64); n = len(us)
    pose = np.repeat(np.asarray(b, np.float64).reshape(1, 21, 3), n, 0)
    for i, sl in enumerate(slots):
        ra, rb = R_.from_rotvec(a[sl]), R_.from_rotvec(b[sl])
        rc = _sl(ra, rb, 0.5 + (shoulder_phase if i == 1 else elbow_phase if i == 2 else 0.))
        if i == 1 and np.any(shoulder_deg):
            rc = R_.from_rotvec(np.radians(np.asarray(shoulder_deg, float))) * rc
        rep = lambda r: R_.from_rotvec(np.repeat(r.as_rotvec().reshape(1, 3), n, 0))  # noqa: E731
        p_ = _sl(rep(ra), rep(rc), us); q_ = _sl(rep(rc), rep(rb), us)
        pose[:, sl] = _sl(p_, q_, us).as_rotvec()
    return pose


def rest_pose(a, b, slots, shoulder_deg=(0., 0., 0.), elbow_keep=0.):
    """The rest b with the shoulder turned by shoulder_deg (parent frame) and the elbow kept bent by elbow_keep of its drop."""
    b2 = np.asarray(b, np.float64).reshape(21, 3).copy()
    if np.any(shoulder_deg):
        b2[slots[1]] = (R_.from_rotvec(np.radians(np.asarray(shoulder_deg, float))) * R_.from_rotvec(b2[slots[1]])).as_rotvec()
    if elbow_keep > 0.:
        b2[slots[2]] = _sl(R_.from_rotvec(a[slots[2]]), R_.from_rotvec(b2[slots[2]]), 1. - float(elbow_keep)).as_rotvec()
    return b2


def path_candidates(mags=(20., 40., 60.), phases=(0., -0.35, 0.35)):
    """[(shoulder_deg (3,), shoulder_phase, elbow_phase, deviation)] in ascending deviation; the first is the plain drop."""
    out = []
    for d in [np.zeros(3)] + [d_ for d_ in _dirs() if np.count_nonzero(d_) != 2]:      # the 6 axes and the 8 corners
        for m in ((0.,) if not d.any() else mags):
            for ps in phases:
                for pe in phases:
                    out.append((d * m, ps, pe, m / 40. + abs(ps) / 0.35 + abs(pe) / 0.35))
    return sorted(out, key=lambda c: c[3])


def rest_candidates(mags=(4., 8., 12., 16., 20., 25., 30.), keeps=(0., 0.1, 0.2, 0.3)):
    """[(shoulder_deg (3,), elbow_keep, deviation)] in ascending deviation; the first is the stance's rest."""
    out = []
    for d in [np.zeros(3)] + _dirs():
        for m in ((0.,) if not d.any() else mags):
            for k in keeps:
                out.append((d * m, k, m / 20. + k / 0.2))
    return sorted(out, key=lambda c: c[2])


def search(a, b, slots, us, hand_of, judge, rest_free, ref=None, n_path=None, n_rest=300, chunk=64, n_refine=5):
    """a, b (21, 3): the arm at the grip / at the stance's rest (body_pose rows); hand_of(poses (m, 21, 3)) -> (m, 4, 4) world motions
    of the hand; judge(Gs (n, 4, 4)) -> (ok, info, D); rest_free(G (4, 4)) -> depth m (0: the hand and the closure at that rest are
    clear); ref (3,): a world point of the hand at the grip, so the path members are tried in order of how far they take it from the
    plain drop's path (without ref: in order of their joint-space deviation).
    -> (D, info) of the first clear member (info['member']: plain / path / rest+path), or (None, info)."""
    a = np.asarray(a, np.float64).reshape(21, 3); b = np.asarray(b, np.float64).reshape(21, 3)
    info = dict(tried_rest=0, tried_path=0)
    # the rest: the stance's, or the nearest clear one
    rc = rest_candidates()[:n_rest]
    b_use, rest_c = None, None
    for i0 in range(0, len(rc), chunk):
        ch = rc[i0:i0 + chunk]
        Gs = hand_of(np.stack([rest_pose(a, b, slots, c[0], c[1]) for c in ch]))
        for c, G in zip(ch, Gs):
            info['tried_rest'] += 1
            if rest_free(G) <= 0.:
                b_use, rest_c = rest_pose(a, b, slots, c[0], c[1]), c
                break
        if b_use is not None:
            break
    if b_use is None:
        return None, dict(info, result='no clear rest near the stance\'s rest')
    info['rest'] = dict(shoulder_deg=[round(float(x), 1) for x in rest_c[0]], elbow_keep=rest_c[1], deviation=round(rest_c[2], 2))
    # the path to it: every member's hand path, ordered by its distance from the plain drop's
    pc = path_candidates()
    if n_path:
        pc = pc[:n_path]
    Gall = []
    for i0 in range(0, len(pc), chunk):
        ch = pc[i0:i0 + chunk]
        P = np.concatenate([bezier_pose(a, b_use, slots, us, c[0], c[1], c[2]) for c in ch])
        Gall.append(np.asarray(hand_of(P)).reshape(len(ch), len(us), 4, 4))
    Gall = np.concatenate(Gall)
    if ref is not None:
        pr = Gall[:, :, :3, :3] @ np.asarray(ref, np.float64) + Gall[:, :, :3, 3]            # (C, n, 3)
        dev = np.linalg.norm(pr - pr[0][None], axis=-1).max(1)
        order = np.argsort(dev, kind='stable')
    else:
        dev = np.array([c[3] for c in pc]); order = np.arange(len(pc))
    best = None; fails = []
    for i in order:
        c, G = pc[int(i)], Gall[int(i)]
        info['tried_path'] += 1
        ok, det, D = judge(G)
        if ok:
            return D, dict(info, result='ok', path=dict(shoulder_deg=[round(float(x), 1) for x in c[0]], shoulder_phase=c[1], elbow_phase=c[2], deviation=round(c[3], 2), hand_dev_m=round(float(dev[int(i)]), 3)), judge=det,
                           member=('plain' if (c[3] == 0. and rest_c[2] == 0.) else 'path' if rest_c[2] == 0. else 'rest+path'))
        fails.append((det.get('total', 1e9), int(i), det))
        if best is None or det.get('total', 1e9) < best[0]:
            best = (det.get('total', 1e9), c, det)
    # no member is clear: the nearest misses refined in the family's own five parameters (pattern search on the test's measure:
    # the depth at the first frame that is not clear plus the frames left; steps 10 deg / 0.15 of a phase, halved twice)
    lim_d, lim_p = 75., 0.45
    info['tried_refine'] = 0
    for tot0, i, det0 in sorted(fails, key=lambda f: f[0])[:int(n_refine)]:
        x = np.r_[np.asarray(pc[i][0], float), pc[i][1], pc[i][2]]; f_x = tot0
        for step_d, step_p in ((10., 0.15), (5., 0.075), (2.5, 0.0375)):
            for _ in range(6):
                trial = []
                for j in range(5):
                    for sgn in (-1., 1.):
                        y = x.copy(); y[j] += sgn * (step_d if j < 3 else step_p)
                        if np.linalg.norm(y[:3]) <= lim_d and abs(y[3]) <= lim_p and abs(y[4]) <= lim_p:
                            trial.append(y)
                if not trial:
                    break
                P = np.concatenate([bezier_pose(a, b_use, slots, us, y[:3], y[3], y[4]) for y in trial])
                Gt = np.asarray(hand_of(P)).reshape(len(trial), len(us), 4, 4)
                res = []
                for y, G in zip(trial, Gt):
                    info['tried_refine'] += 1
                    ok, det, D = judge(G)
                    if ok:
                        hd = None
                        if ref is not None:
                            pr_ = G[:, :3, :3] @ np.asarray(ref, np.float64) + G[:, :3, 3]
                            hd = round(float(np.linalg.norm(pr_ - (Gall[0][:, :3, :3] @ np.asarray(ref, np.float64) + Gall[0][:, :3, 3]), axis=-1).max()), 3)
                        return D, dict(info, result='ok', path=dict(shoulder_deg=[round(float(v), 1) for v in y[:3]], shoulder_phase=round(float(y[3]), 3), elbow_phase=round(float(y[4]), 3), refined=True, hand_dev_m=hd), judge=det,
                                       member=('path' if rest_c[2] == 0. else 'rest+path'))
                    res.append((det.get('total', 1e9), y, det))
                    if det.get('total', 1e9) < best[0]:
                        best = (det.get('total', 1e9), (y[:3], float(y[3]), float(y[4])), det)
                tb, yb, _ = min(res, key=lambda r: r[0])
                if tb < f_x - 1e-9:
                    x, f_x = yb, tb
                else:
                    break
    return None, dict(info, result='no clear path', closest=dict(shoulder_deg=[round(float(x), 1) for x in best[1][0]], shoulder_phase=best[1][1], elbow_phase=best[1][2], judge=best[2]))
