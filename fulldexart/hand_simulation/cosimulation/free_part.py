"""The part under its own dynamics: during the approach, while the hand settles, and after the release starts.

setup_free_part frees the part over the whole simulated window (its joint stops, friction and inertia from the part model); the
approach predicts and balances it frame by frame; the release starts when the part is at rest (rest_state, at_rest).
"""

import numpy as np

from fulldexart.hand_simulation.cosimulation.contact_solve import solve_theta


def _q(st, v):
    return float(np.degrees(v)) if st.joint.kind == 'revolute' else float(v) * 1000.0


def setup_free_part(st):
    """Frees the part over the simulated window: its joint stops, friction and inertia. Returns what was set."""
    info = dict(on=True)
    if st.pm is None or st.joint.kind not in ('revolute', 'prismatic'):
        info.update(applied=False, why=f'no part model / joint {st.joint.kind}: the part follows the base rules')
        st._free_part = None
        return info
    lo, hi, src = st._joint_limits()
    tp = np.asarray(st.theta_presc, float)
    lo2, hi2 = (min(float(lo), float(tp.min())), max(float(hi), float(tp.max())))
    st._jlim = (lo2, hi2, f'{src} + the prescription')
    rng0 = tuple((float(x) for x in st.theta_range))
    st.theta_range = (lo2, hi2)
    rp0 = st.release_part
    st.release_part = 'free'
    st._free_part = dict(approach=[], seat=None)
    info.update(
        applied=True,
        stops=[round(_q(st, lo2), 4), round(_q(st, hi2), 4)],
        stops_source=st._jlim[2],
        joint_range=[round(_q(st, lo), 4), round(_q(st, hi), 4)],
        theta_range_before=[round(_q(st, x), 4) for x in rng0],
        release_part_before=rp0,
        unit='deg' if st.joint.kind == 'revolute' else 'mm',
    )
    return info


def approach_part_prediction(st, f):
    """The free part at approach frame f before the hand acts: the last state advanced one frame."""
    if st.last_f is None:
        st.theta_prev, st.omega_prev = (float(st.theta_presc[min(f, len(st.theta_presc) - 1)]), 0.0)
    st._free_part['prev'] = (float(st.theta_prev), float(st.omega_prev))
    st._rel_tau_hand = 0.0
    return float(st._release_part_advance())


def approach_part_balance(st, f, tk, go, tr, hp, ev, theta_pred):
    """The free part where the approaching hand touches it: the implicit balance of the contact and the part's
    dynamics from its last state, and the hand evaluated there. Returns (position, evaluation, record)."""
    th_p, om_p = st._free_part['prev']
    nd = ev.get('node') or {}
    x = nd.get('x')
    rec = dict(pred=round(_q(st, theta_pred), 4), prev=round(_q(st, th_p), 4))
    if x is None or not len(x):
        rec['contact'] = False
        st._free_part['approach'].append(dict(frame=int(f), theta=rec['pred'], contact=False))
        return (theta_pred, ev, rec)
    fn = (
        np.linalg.norm(np.asarray(nd.get('normal_force'), float).reshape(-1, 3), axis=1)
        if nd.get('normal_force') is not None
        else None
    )
    X = np.asarray(x, float).reshape(-1, 3)
    w = fn if fn is not None and fn.sum() > 1e-09 else np.ones(len(X))
    xc = (X * w[:, None]).sum(0) / w.sum()
    lever = max(float(st.joint.lever(xc)), 0.005) if st.joint.kind == 'revolute' else 1.0
    lo, hi = st.theta_range
    mo0 = st.joint.drive(tk, ev)
    S = float(mo0['drive_total']) - float(st.pm.tau_req(theta_pred, 0.0, 0.0))
    if abs(float(st.omega_prev)) < 1e-09 and abs(S) <= float(st.pm.tau_c):
        rec.update(contact=True, stuck=True, theta=rec['pred'], drive=round(float(mo0['drive_total']), 5), static_net=round(S, 5))
        st._free_part['approach'].append(dict(frame=int(f), theta=rec['pred'], contact=True, stuck=True, drive=rec['drive']))
        return (theta_pred, ev, rec)
    theta, sv = solve_theta(
        st.ST,
        st.call,
        dict(history=None),
        np.asarray(go, float),
        np.asarray(hp, float).reshape(-1),
        np.asarray(tr, float),
        th_p,
        om_p,
        theta_pred,
        st.pm,
        st.mu,
        st.scale,
        st.dt,
        lever,
        (lo, hi),
        theta_ref=theta_pred,
        from_prev=True,
    )
    theta = float(theta)
    st.theta_prev, st.omega_prev = (theta, (theta - th_p) / st.dt)
    ev2 = tk.evaluate(
        dict(global_orient=np.asarray(go, float), hand_pose=np.asarray(hp, float).reshape(-1), transl=np.asarray(tr, float)),
        part_pose=st.joint.pose(theta),
    )
    mo1 = st.joint.drive(tk, ev2)
    rec.update(
        contact=True,
        theta=round(_q(st, theta), 4),
        lever_m=round(lever, 4),
        drive_pred=round(float(mo0['drive_total']), 5),
        drive=round(float(mo1['drive_total']), 5),
        bracketed=bool(sv.get('bracketed')),
        at_stop=bool(sv.get('at_stop')),
        widened=bool(sv.get('widened')),
        n_eval=len(sv.get('theta_deg') or []),
    )
    st._free_part['approach'].append(
        dict(
            frame=int(f),
            theta=rec['theta'],
            contact=True,
            drive=rec['drive'],
            drive_pred=rec['drive_pred'],
            at_stop=rec['at_stop'],
        )
    )
    return (theta, ev2, rec)


def seat_part_angle(st, f):
    """The free part on the contact's first frame: where the approach left it, advanced one frame."""
    th_p, om_p = (float(st.theta_prev), float(st.omega_prev))
    st._rel_tau_hand = 0.0
    th = float(st._release_part_advance())
    st.theta_prev, st.omega_prev = (th_p, om_p)
    st._free_part['seat'] = dict(
        frame=int(f), theta=round(_q(st, th), 4), presc=round(_q(st, float(st.theta_presc[f])), 4), prev=round(_q(st, th_p), 4)
    )
    return th


def rest_state(st):
    """The release's wait for the part to come to rest: its record for this run (made on first use)."""
    ra = getattr(st, '_rest_state', None)
    if ra is None:
        tp = np.asarray(st.theta_presc, float)
        m0, m1 = (int(st.m0), int(st.m1))
        ext = abs(float(tp[min(m1 - 1, len(tp) - 1)]) - float(tp[min(m0, len(tp) - 1)]))
        if ext <= 0:
            ext = float(tp.max() - tp.min())
        eps = max(0.005 * ext, 0.0001)
        end = min(m1 + int(st.release_frames), len(tp))
        ra = st._rest_state = dict(
            m1_plan=m1,
            rf_plan=int(st.release_frames),
            travel=ext,
            eps=eps,
            frames_needed=16,
            cap=int(end - 16),
            hist=[],
            palm=None,
            forearm=None,
            extended=[],
            decided=None,
        )
    return ra


def at_rest(st, ra):
    """Whether the part moved less than the rest threshold over the last 6 frames, and by how much."""
    h = [t for _, t in ra['hist'][-6:]]
    if len(h) < 2:
        return (True, 0.0)
    dev = max((abs(x - h[0]) for x in h[1:]))
    return (bool(dev < ra['eps']), float(dev))


def part_speed(st, ra):
    """The part's speed over the last frame (deg/s or mm/s)."""
    h = ra['hist']
    if len(h) < 2:
        return None
    v = abs(h[-1][1] - h[-2][1]) * 30.0
    return round(float(np.degrees(v)) if st.joint.kind == 'revolute' else v * 1000.0, 3)
