"""A held tool in use (body motion generation with the carry's hold table, hold_table.npz): rules general for any tool held and used in
the air.

  trunk     the person stands up to use it: after generation the spine's slow part eases to the standing pose's over the lift and back
            over the put-down; the generated fast part stays, and a slow sway at the low back rides on it
  put-down  the pick-up played back: the object returns to where it stood, the hand on it as it was, so the key body pose there is the pick-up's
  wrist     a hand holding a rigid tool in the air is not constrained by the world and the use pose carries a sway and a change of aim
            across strokes: the wrist conditions on the plateau are thinned
  head      the window's head conditions on the hold are dropped; gaze_targets gives the look a target through the hold: the tool while it
            is picked and brought up, the point it acts on (the first surface along its aim) through the use, the tool again for the
            put-down. Shifts run at people's speed (GRAB flashlight_on, 35 head shifts: peak 0.661 deg/s per deg + 63.8 deg/s; a
            minimum-jerk shift takes 1.875 x amplitude / peak).
"""
import math
import zlib

import numpy as np

SPINE_ROWS = [2, 5, 8]  # body_pose rows of spine1-3
SLOW_SIGMA = 12.        # frames: what counts as the trunk's slow part
WRIST_EVERY = 6         # frames between wrist conditions on the plateau
PEAK = (0.661, 63.787)  # head shift peak speed (deg/s) = a x amplitude (deg) + b
# the standing person's slow sway at the low back (spine1): GRAB camera_takepicture quiet holds, chest RMS p25-p50 6.3-8.7 mm in 2-s windows;
# low-passed white noise, sigma 24 frames, 2.0 deg per axis (pitch, roll): about 4 mm RMS at the chest, speed p50 near 8 mm/s
TRUNK_SWAY = dict(deg=2.0, sigma=24.)


def _table(a):
    t = np.load(a.hold_upright, allow_pickle=True)
    return t, [int(x) for x in np.asarray(t['plateau']).reshape(-1)]


def extend_window(e, a, bw):
    """The generation window of a held tool: the put-down's key body pose is the pick-up's (the object returns where it stood), the wrist
    conditions on the plateau every WRIST_EVERY frames, the head conditions of the hold dropped. -> bw."""
    win = bw['win']
    t, (k0, k1) = _table(a)
    T = np.asarray(t['T'], float)
    f_c, f_o = int(bw['f_c']), int(bw['f_o'])
    info = {}
    kf = win.get('keyframes')
    if kf is not None and np.abs(T[-1] - T[0]).max() < 1e-5:
        fk = [int(x) for x in np.asarray(kf['frames']).reshape(-1)]
        if f_c in fk:
            i0 = fk.index(f_c)
            vals = {key: np.array(kf[key], np.float64, copy=True) for key in ('global_orient', 'body_pose', 'pelvis')}
            if f_o in fk:
                for v in vals.values():
                    v[fk.index(f_o)] = v[i0]
            else:
                fk = fk + [f_o]
                vals = {key: np.concatenate([v, v[i0:i0 + 1]]) for key, v in vals.items()}
                o = np.argsort(fk)
                fk = [fk[i] for i in o]
                vals = {key: v[o] for key, v in vals.items()}
            kf = dict(kf, frames=fk, **vals)
            win['keyframes'] = kf
            bw.update(keyframes=kf)
            info['put_down_is_pick'] = True
    wr = win.get('wrists')
    if wr is not None:
        fr_w = [int(f) for f in wr['frames']]
        a_, b_ = f_c + k0, f_c + k1
        keep = [i for i, f in enumerate(fr_w) if not (a_ < f < b_) or (f - a_) % WRIST_EVERY == 0]
        wr2 = {k_: (v_ if v_ is None else ([fr_w[i] for i in keep] if k_ == 'frames' else np.asarray(v_)[keep])) for k_, v_ in wr.items()}
        win['wrists'] = wr2
        bw.update(wrists=wr2)
        info['wrist_prompts'] = [len(fr_w), len(keep)]
    h = win.get('head')
    if h is not None and 'frames' in h:
        keep = [i for i, f in enumerate(h['frames']) if int(f) <= f_c or int(f) >= f_o]
        win['head'] = {k_: ([h['frames'][i] for i in keep] if k_ == 'frames' else (np.asarray(v_)[keep] if hasattr(v_, '__len__') and not isinstance(v_, str) and len(v_) == len(h['frames']) else v_)) for k_, v_ in h.items()}
        info['head_prompts'] = [len(h['frames']), len(keep)]
    bw['conditions'] = dict(bw.get('conditions') or {}, hold_upright=dict(info, plateau=[f_c + k0, f_c + k1]))
    return bw


def _mj(x):
    x = np.clip(x, 0., 1.)
    return x ** 3 * (10. - 15. * x + 6. * x * x)


def trunk_up(e, a, seq, f_c):
    """seq (generated, the pose prior's canonical pose): the spine's slow part to the standing pose's over the hold, plus the slow sway
    (seeded by the episode). -> info."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation as R
    from scipy.spatial.transform import Slerp
    from fulldexart.priors.models.canon import canonicalize
    t, (k0, k1) = _table(a)
    N = len(np.asarray(t['T']))
    bp = np.array(seq['body_pose'], np.float64, copy=True)
    shape = bp.shape
    F = shape[0]
    bp = bp.reshape(F, 21, 3)
    cb, _ = canonicalize(np.asarray(e.arrival['body_pose'], np.float64).reshape(1, 21, 3), tol=10.0, pronation=True)
    cb = np.asarray(cb, np.float64).reshape(21, 3)
    w = np.zeros(F)
    for k in range(N):
        if f_c + k < F:
            w[f_c + k] = float(_mj(k / max(k0, 1))) * (1. - float(_mj((k - k1) / max(N - 1 - k1, 1))))
    moved = 0.
    for r in SPINE_ROWS:
        Rg = R.from_rotvec(bp[:, r])
        q = Rg.as_quat()
        for i in range(1, F):
            if q[i] @ q[i - 1] < 0:
                q[i] = -q[i]
        qs = gaussian_filter1d(q, SLOW_SIGMA, axis=0, mode='nearest')
        L = R.from_quat(qs / np.linalg.norm(qs, axis=1, keepdims=True))
        fast = L.inv() * Rg
        Rt = R.from_rotvec(cb[r])
        for f in np.flatnonzero(w > 0):
            Lf = Slerp([0., 1.], R.concatenate([L[int(f)], Rt]))([float(w[f])])[0]
            n_ = (Lf * fast[int(f)]).as_rotvec()
            moved = max(moved, float(np.degrees(np.linalg.norm((R.from_rotvec(n_) * Rg[int(f)].inv()).as_rotvec()))))
            bp[f, r] = n_
    sg_ = float(TRUNK_SWAY['sigma']); pad_ = int(4 * sg_)
    n_s = gaussian_filter1d(np.random.default_rng(zlib.crc32(f'{e.key}|trunk'.encode()) & 0x7fffffff).standard_normal((F + 2 * pad_, 2)), sg_, axis=0)[pad_:pad_ + F] * math.sqrt(2. * math.sqrt(math.pi) * sg_) * math.radians(float(TRUNK_SWAY['deg']))
    sway_ = R.from_rotvec(np.stack([n_s[:, 0] * w, np.zeros(F), n_s[:, 1] * w], 1))     # pitch and roll in the pelvis's frame
    bp[:, SPINE_ROWS[0]] = (sway_ * R.from_rotvec(bp[:, SPINE_ROWS[0]])).as_rotvec()
    seq['body_pose'] = bp.reshape(shape).astype(np.asarray(seq['body_pose']).dtype)
    return dict(plateau=[f_c + k0, f_c + k1], largest_turn_deg=round(moved, 1), sway=dict(TRUNK_SWAY))


def _shift_frames(amp_deg, fps=30.):
    return max(int(round(fps * 1.875 * amp_deg / (PEAK[0] * amp_deg + PEAK[1]))), 6)


def gaze_targets(e, a, bw, F, f_c, f_o):
    """The look's target per frame (prior frame, z up, floor 0): the window's target to the grasp, the tool carried by the hold path, the
    aim points from before the first stroke to after the last, the tool again. -> (targets (F, 3), last frame of the look, info)."""
    from fulldexart.scene import episode_frame as FL
    t, (k0, k1) = _table(a)
    T = np.asarray(t['T'], float)
    st = [[int(x) for x in s] for s in np.asarray(t['strokes']).reshape(-1, 2)]
    W4 = np.asarray(FL.world_to_solver(e.E), np.float64)
    to_p = lambda X: np.asarray(e.to_z(np.asarray(X, np.float64).reshape(-1, 3) @ W4[:3, :3].T + W4[:3, 3]), np.float64).reshape(-1, 3)  # noqa: E731
    tool = np.r_[np.asarray(t['tool_pt'], np.float64).reshape(3), 1.]
    tool_p = to_p(np.einsum('kij,j->ki', T, tool)[:, :3])
    aim_p = to_p(t['aim_pts'])
    N = len(T)
    tg0 = np.asarray(bw['gaze_target'], np.float64).reshape(3)
    # the standing head: the pick-up's is bent over the object, and from there tool and aim read far apart
    _, Jst = e.fk([dict(e.arrival, body_pose=np.asarray(e.arrival['body_pose']).reshape(63))])
    head = np.asarray(e.to_z(np.asarray(Jst[0], np.float64)[15][None]), np.float64).reshape(3)
    ang = lambda p, q: float(np.degrees(np.arccos(np.clip(((p - head) / np.linalg.norm(p - head)) @ ((q - head) / np.linalg.norm(q - head)), -1., 1.))))  # noqa: E731
    amp_up = ang(tool_p[st[0][0]], aim_p[0]); amp_dn = ang(tool_p[st[-1][1]], aim_p[-1])
    n_up, n_dn = _shift_frames(amp_up), _shift_frames(amp_dn)
    aim_k = np.repeat(aim_p[:1], N, 0)
    for j in range(1, len(st)):
        b0, b1 = st[j - 1][1], st[j][0]
        s_ = _mj((np.arange(N) - b0) / max(b1 - b0, 1))[:, None]
        aim_k = (1. - s_) * aim_k + s_ * aim_p[j]
    w = _mj((np.arange(N) - (st[0][0] - n_up)) / n_up) * (1. - _mj((np.arange(N) - st[-1][1]) / n_dn))
    path = (1. - w[:, None]) * tool_p + w[:, None] * aim_k
    out = np.repeat(tg0[None], F, 0)
    ease = 8
    for k in range(N):
        f = f_c + k
        if f >= F:
            break
        s_ = float(_mj(k / ease))
        out[f] = (1. - s_) * tg0 + s_ * path[k]
    if f_c + N < F:
        out[f_c + N:] = path[-1]
    info = dict(shift_up=dict(amp_deg=round(amp_up, 1), frames=n_up, start=f_c + st[0][0] - n_up), shift_down=dict(amp_deg=round(amp_dn, 1), frames=n_dn, start=f_c + st[-1][1]),
                aim_points_prior=[[round(float(x), 3) for x in p] for p in aim_p], source='held tool look')
    return out, F - 2, info
