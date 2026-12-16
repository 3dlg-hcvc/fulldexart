"""Timeline of the bimanual bottle opening as pure geometry (no body, no motion generation).

One hand picks the bottle up from its support and holds it in front of the body; the other hand unscrews the cap in several
twists with re-grasps between them (or pulls the cork), keeps the closure in its hand and moves it aside. The bottle's pose is
kinematic: it rides the holding hand.

plan(...) returns per-frame arrays (30 fps, the episode's world frame, z up):
  bottle_T (F, 4, 4)   the bottle's pose (at rest on the support, carried to the hold pose, held)
  cap_T (F, 4, 4)      the closure's pose (on the bottle, turned and lifted by its joint, then carried aside)
  wrist_p / wrist_R    {side: (F, 3) / (F, 3, 3)} wrist targets (NaN where that hand is free)
  contact              {side: (F,) bool} the hand holds its part
  closure              (F,) the closure joint's progress 0 .. 1
  segments             {name: [f0, f1]}: walk, reach_body, lift, lift_carry, reach_cap, strokes (list), carry_away, hold

The lift and the carry form one reach of the bottle on a minimum-jerk profile timed by its peak speed (and by its peak turning
speed); the closing hand grasps the closure shortly after the bottle arrives. The turn of a screw cap is shared between the
two hands: the holding hand turns the bottle against the cap by a share of every twist (about a line along the bottle's axis
through the holding hand) and back over each re-grasp; a pulled cork rises while the bottle sinks by the holding hand's share.
A screw cap rises at its thread's pitch while it turns and comes off the neck along the axis afterwards. A re-grasp releases,
turns the hand back in the air and closes again (20 / 60 / 20 % of its frames).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

SETTLE = 6            # frames between the grasp of the bottle and its lift
LIFT_M = 0.10         # the carry leaves the support straight up by this much before it turns toward the hold
REACH_CAP = 24        # frames of the closing hand's reach (its segment ends at the closure grasp)
PULL = 24             # frames of a cork's pull
AWAY = 24             # frames of the closure's way aside when no carry is given
LIFT_OFF = 0.012      # the closing hand rises this much off the closure while it turns back over a re-grasp


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def minjerk(x):
    """The minimum-jerk profile 10x^3 - 15x^4 + 6x^5: zero velocity and acceleration at both ends."""
    x = np.clip(x, 0., 1.)
    return x * x * x * (10. - 15. * x + 6. * x * x)


def stroke_timing(n, twist, regrasp, vary=0., seed=0):
    """Per-stroke twist and re-grasp frame counts, each varied by up to +-vary of its nominal length (seeded)."""
    if vary <= 0:
        return [int(twist)] * n, [int(regrasp)] * max(n - 1, 0)
    rng = np.random.default_rng(int(seed))
    tw = [max(6, int(round(twist * (1. + vary * u)))) for u in rng.uniform(-1., 1., n)]
    rg = [max(5, int(round(regrasp * (1. + vary * u)))) for u in rng.uniform(-1., 1., max(n - 1, 0))]
    return tw, rg


def rt(Rm, p):
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = p
    return T


def turn_about_line(T, axis, point, ang):
    """T (4x4) turned about the line through `point` along `axis` by ang (rad), all in T's parent frame."""
    a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    Rr = R.from_rotvec(a * float(ang)).as_matrix()
    p = np.asarray(point, np.float64)
    return rt(Rr, p - Rr @ p) @ T


def interp_T(T0, T1, w):
    """A rigid pose between T0 and T1 at w (rotation slerp, translation lerp)."""
    sl = Slerp([0., 1.], R.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))
    return rt(sl([float(w)]).as_matrix()[0], (1. - w) * T0[:3, 3] + w * T1[:3, 3])


def interp_T_about(T0, T1, w, c):
    """interp_T with the translation interpolated at the point c rather than at the world origin: the image of c runs on the
    straight line between its two images while the rotation slerps about it (two motions of something far from the origin)."""
    Tc = np.eye(4); Tc[:3, 3] = np.asarray(c, np.float64)
    Tci = np.eye(4); Tci[:3, 3] = -Tc[:3, 3]
    return Tc @ interp_T(Tci @ T0 @ Tc, Tci @ T1 @ Tc, w) @ Tci


def closure_rel(axis, axis_point, kind, angle, lift, s, thread_pitch=None):
    """The closure in the bottle's frame at progress s (0 .. 1): a screw turns about the axis by s * angle and rises along it at
    the thread's pitch (m per turn; without one, s * lift); a cork travels s * lift along the axis."""
    a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    if kind == 'screw':
        Rr = R.from_rotvec(a * angle * s).as_matrix()
        rise = lift * s if thread_pitch is None else float(thread_pitch) * angle * s / (2. * np.pi)
        return rt(Rr, np.asarray(axis_point) - Rr @ np.asarray(axis_point) + a * rise)
    return rt(np.eye(3), a * lift * s)


def carry_curve(p0, p1, rise, n=400):
    """The bottle's path from the support to the hold: a cubic Bezier leaving p0 straight up by `rise` and running into p1.
    -> (points (n, 3), arc length (n,))."""
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    c1 = p0 + np.array([0., 0., 1.5 * float(rise)])
    c2 = p1 + 0.35 * (c1 - p1)
    u = np.linspace(0., 1., n)[:, None]
    X = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * p1
    return X, np.r_[0., np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]


def stroke_sizes(total, n, first=1., vary=0., seed=0):
    """n twist sizes summing to total: the first scaled by `first` relative to the others' mean, the others varied by up to
    +-vary (seeded)."""
    w = np.ones(int(n))
    if vary > 0:
        w = w * (1. + float(vary) * np.random.default_rng(int(seed) + 1).uniform(-1., 1., int(n)))
    w[0] = float(first) * (w[1:].mean() if n > 1 else 1.)
    return float(total) * w / w.sum()


def counter_turn(F, strokes, amps, share, f_wind, f_end, ez, hold=0):
    """(F,) the bottle's turn about its axis relative to the hold pose: +share a_k / 2 at twist k's start, -share a_k / 2 at its
    end (against the cap), back over each re-grasp, wound in from f_wind and released by f_end, every leg on the profile ez;
    kept for `hold` frames after the last twist (the cap is still on the neck)."""
    kn = [(int(f_wind), 0.)]
    for (a0, a1), a_k in zip(strokes, amps):
        kn += [(int(a0), .5 * share * a_k), (int(a1), -.5 * share * a_k)]
    if hold > 0:
        kn.append((int(strokes[-1][1]) + int(hold), kn[-1][1]))
    kn.append((max(int(f_end), kn[-1][0] + 1), 0.))
    phi = np.zeros(F)
    for (t0, v0), (t1, v1) in zip(kn[:-1], kn[1:]):
        for t in range(t0, min(t1, F - 1) + 1):
            phi[t] = v0 + (v1 - v0) * float(ez((t - t0) / max(t1 - t0, 1)))
    return phi


def plan(bottle_rest, hold_T, axis, axis_point, kind, angle, lift, hold_side, close_side, walk_end, reach, n_strokes, twist,
         twist_first, regrasp, grip_settle, cap_lag, carry_peak_mps, carry_peak_dps, away_world, vary=0., seed=0, grip_phase=None,
         stroke_amps=None, counter_share=0., counter_pivot=None, thread_pitch=None, bottle_T=None, away_rel=None, hold=16,
         counter_hold=0):
    """The timeline (module docstring).
    bottle_rest / hold_T (4, 4): the bottle's pose on the support / held; axis, axis_point: the closure joint in the bottle's frame
    (screw: rotation about it with the rise along it; pull: travel along it); angle (rad) and lift (m): the joint's turn and lift or
    travel; walk_end, reach: frames of the walk and of the reach to the bottle; n_strokes twists of twist frames (the first
    twist_first) with regrasp frames between them, varied by +-vary (seeded); grip_settle: frames on the cap before the first twist;
    cap_lag: the closure grasp this many frames after the bottle reaches the hold; carry_peak_mps / carry_peak_dps: the carry's
    peak speed and peak turning speed; away_world dict(up=(3,), lat=(3,)): the closure's way aside without a given carry (up off the
    neck, then toward the closing hand's side); grip_phase (rad): every twist centred on the grip turned by it about the axis (the
    closure is round, so the grip's angle about it is free); stroke_amps: the twists' sizes (rad); counter_share: the holding
    hand's share of every twist (a pull: of the travel); counter_pivot: a point of the bottle's frame the counter-turn pivots about;
    thread_pitch (m per turn); bottle_T (F, 4, 4): the bottle's pose per frame given, everything else planned on it; away_rel
    (n + 1, 4, 4): the closure's carry aside as world transforms relative to the freed closure (away_rel[0] = I); hold: frames held
    at the end; counter_hold: frames the bottle keeps its counter-turn after the last twist."""
    ez = minjerk
    away = AWAY
    if away_rel is not None:
        away_rel = np.asarray(away_rel, np.float64)
        away = len(away_rel) - 1
    f_grasp = walk_end + reach
    f_lift0 = f_grasp + SETTLE
    # one reach of the bottle: its length at the minimum-jerk peak speed (peak = 1.875 x the mean), the turn on the same clock
    curve = carry_curve(bottle_rest[:3, 3], hold_T[:3, 3], LIFT_M)
    n_c = 1.875 * curve[1][-1] / float(carry_peak_mps) * 30.
    if carry_peak_dps:
        turn_ = float(np.degrees(R.from_matrix(hold_T[:3, :3] @ bottle_rest[:3, :3].T).magnitude()))
        n_c = max(n_c, 1.875 * turn_ / float(carry_peak_dps) * 30.)
    f_hold = f_lift0 + int(np.ceil(n_c))
    f_lift1 = f_hold
    f_cap = f_hold + int(cap_lag)
    strokes = []
    f = f_cap + int(grip_settle)
    if kind == 'screw':
        tw_, rg_ = stroke_timing(n_strokes, twist, regrasp, vary, seed)
        tw_[0] = int(twist_first)
        for k in range(n_strokes):
            strokes.append([f, f + tw_[k]])                     # the twist (contact); then the re-grasp (no contact)
            f = f + tw_[k] + (rg_[k] if k < n_strokes - 1 else 0)
    else:
        strokes.append([f, f + PULL]); f = f + PULL
    f_free = f
    f_away = f_free + away
    F = f_away + hold + 1
    seg = dict(walk=[0, walk_end], reach_body=[walk_end, f_grasp], lift=[f_lift0, f_lift1], lift_carry=[f_lift0, f_hold],
               reach_cap=[f_cap - REACH_CAP, f_cap], strokes=strokes, carry_away=[f_free, f_away], hold=[f_away, F - 1])
    amps = np.asarray(stroke_amps, np.float64) if stroke_amps is not None else (
        np.full(len(strokes), float(angle) / max(len(strokes), 1)) if kind == 'screw' else np.zeros(len(strokes)))
    if kind == 'screw' and abs(float(amps.sum()) - float(angle)) > 1e-6:
        raise ValueError(f'stroke_amps sum to {amps.sum()}, the turn is {angle}')
    A_cum = np.r_[0., np.cumsum(amps)]
    if bottle_T is not None:
        bottle_T = np.asarray(bottle_T, np.float64)
        if len(bottle_T) != F:
            raise ValueError(f'bottle_T has {len(bottle_T)} frames, the timing {F}')
    else:
        # the bottle: at rest until the lift, one bell over the whole curve (arc length) with the turn on the same clock, then held
        bottle_T = np.zeros((F, 4, 4))
        X_, s_ = curve
        for t in range(F):
            if t <= f_lift0:
                bottle_T[t] = bottle_rest
            elif t <= f_hold:
                u_ = ez((t - f_lift0) / max(f_hold - f_lift0, 1))
                p_ = np.array([np.interp(u_ * s_[-1], s_, X_[:, j]) for j in range(3)])
                bottle_T[t] = interp_T(bottle_rest, hold_T, u_); bottle_T[t][:3, 3] = p_
            else:
                bottle_T[t] = hold_T
        if counter_share > 0 and kind != 'screw':
            # a pull: two arms pulling apart give way alike, so the bottle sinks by the holding hand's share while the stopper rises
            # by the rest, and comes back once the stopper is out
            a_w = np.asarray(axis, np.float64) / np.linalg.norm(axis); (a0_, a1_) = strokes[0]
            for t in range(a0_, F):
                d_ = float(counter_share) * float(lift) * (ez((t - a0_) / max(a1_ - a0_, 1)) if t <= a1_ else 1. - ez((t - a1_) / max(f_away - a1_, 1)))
                if d_ != 0.:
                    bottle_T[t] = bottle_T[t] @ rt(np.eye(3), -d_ * a_w)
        if counter_share > 0 and kind == 'screw':
            # the holding hand's share of every twist, about a line along the bottle's axis through counter_pivot (bottle frame)
            phi = counter_turn(F, strokes, amps, float(counter_share), max(strokes[0][0] - 14, f_hold - 8), f_away, ez, hold=int(counter_hold))
            piv = np.zeros(3) if counter_pivot is None else np.asarray(counter_pivot, np.float64)
            for t in range(F):
                if phi[t] != 0.:
                    bottle_T[t] = bottle_T[t] @ turn_about_line(np.eye(4), axis, piv, phi[t])
    # the closure's progress: it rises over each twist (screw: by the twist's size) or the pull and holds over the re-grasps
    s = np.zeros(F)
    per = 1. / max(len(strokes), 1)
    for k, (a0, a1) in enumerate(strokes):
        s0_, s1_ = ((A_cum[k] / angle, A_cum[k + 1] / angle) if kind == 'screw' else (k * per, (k + 1) * per))
        for t in range(a0, F):
            s[t] = s0_ + (s1_ - s0_) * ez((t - a0) / max(a1 - a0, 1)) if t <= a1 else max(s[t], s1_)
    cap_T = np.zeros((F, 4, 4))
    cap_free = bottle_T[f_free] @ closure_rel(axis, axis_point, kind, angle, lift, 1., thread_pitch)
    for t in range(F):
        if t <= f_free:
            cap_T[t] = bottle_T[t] @ closure_rel(axis, axis_point, kind, angle, lift, s[t], thread_pitch)
        elif away_rel is not None:                              # the given carry aside, then held
            cap_T[t] = away_rel[min(t - f_free, len(away_rel) - 1)] @ cap_free
        else:                                                   # up off the neck first, then to the side (world)
            w = (t - f_free) / max(away, 1)
            T_ = cap_free.copy()
            T_[:3, 3] = (cap_free[:3, 3] + ez(w / 0.45) * np.asarray(away_world['up'], float)
                         + ez((w - 0.3) / 0.7) * np.asarray(away_world['lat'], float))
            cap_T[t] = T_
    # wrists
    W = {sd: dict(p=np.full((F, 3), np.nan), R=np.full((F, 3, 3), np.nan)) for sd in (hold_side, close_side)}
    contact = {sd: np.zeros(F, bool) for sd in (hold_side, close_side)}
    for t in range(f_grasp, F):                                 # the holding hand: on the bottle from the grasp to the end
        W[hold_side]['p'][t], W[hold_side]['R'][t] = bottle_T[t][:3, 3], bottle_T[t][:3, :3]
        contact[hold_side][t] = True
    # the closing hand: on the closure over each twist / the pull and after it comes off. Over a re-grasp it turns back about the
    # axis by one twist with the fingers open (the closure stays), rising off it a little, so twist k grips the closure turned
    # back by the twists before it
    a_b = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    p_c = np.asarray(axis_point, np.float64)

    def turn_about(ang):                                              # the grip turned about the axis line (closure frame)
        Rr = R.from_rotvec(a_b * ang).as_matrix()
        return rt(Rr, p_c - Rr @ p_c)
    if grip_phase is None:
        g_ang = [-float(A_cum[k]) for k in range(len(strokes))]
    else:                                                             # each twist centred on the grip turned by grip_phase
        g_ang = [float(grip_phase) - float(A_cum[k]) - .5 * float(amps[k]) for k in range(len(strokes))]
    grips = [turn_about(g_) for g_ in g_ang]
    for t in range(f_cap, strokes[0][0]):                             # on the closure before the first twist
        Tw = cap_T[t] @ grips[0]
        W[close_side]['p'][t], W[close_side]['R'][t] = Tw[:3, 3], Tw[:3, :3]
        contact[close_side][t] = True
    for k, (a0, a1) in enumerate(strokes):
        for t in range(a0, a1 + 1):
            Tw = cap_T[t] @ grips[k]
            W[close_side]['p'][t], W[close_side]['R'][t] = Tw[:3, 3], Tw[:3, :3]
            contact[close_side][t] = True
        if k + 1 < len(strokes):
            b0, b1 = a1, strokes[k + 1][0]
            for t in range(b0 + 1, b1):
                u_ = (t - b0) / max(b1 - b0, 1)
                # release, turn back in the air, come down and close (20 / 60 / 20 %), on the closure's pose of this frame and
                # the bottle's axis of this frame (the bottle may move)
                w = ez((u_ - 0.2) / 0.6)
                rise_ = LIFT_OFF * min(float(ez(u_ / 0.2)), float(ez((1. - u_) / 0.2)))
                Ti = cap_T[t] @ (turn_about(w * (g_ang[k + 1] - g_ang[k])) @ grips[k])
                Ti[:3, 3] = Ti[:3, 3] + (bottle_T[t][:3, :3] @ a_b) * rise_
                W[close_side]['p'][t], W[close_side]['R'][t] = Ti[:3, 3], Ti[:3, :3]
    for t in range(f_free, F):                                        # the closure kept in the hand, carried aside, held
        Tw = cap_T[t] @ grips[-1]
        W[close_side]['p'][t], W[close_side]['R'][t] = Tw[:3, 3], Tw[:3, :3]
        contact[close_side][t] = True
    return dict(F=F, bottle_T=bottle_T, cap_T=cap_T, wrist_p={k: v['p'] for k, v in W.items()},
                wrist_R={k: v['R'] for k, v in W.items()}, contact=contact, closure=s, segments=seg, grip_angles=g_ang,
                stroke_amps=amps.tolist())
