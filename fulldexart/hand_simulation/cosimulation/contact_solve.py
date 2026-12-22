"""One manipulation frame: the part's position and the wrist where the contact forces balance.

With the fingers given, the learned contact law gives the force the hand puts on the part. solve_theta finds the part's angle
(or slide) where the contact's moment about the joint meets the part's resistance (part.PartModel); solve_offset finds the
offset of the compliant wrist from the body's path where the contact wrench meets the arm's spring (arm.py); balance alternates
the two. grasp_hold_alpha tells how much of a carried part's load the contacts can hold. grip_targets gives the fingers' force
targets for the next frame from the load the part needs (human grip-force regulation).
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation.arm import offset_root
from fulldexart.hand_simulation.cosimulation.fields import _field_of
from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, root_position
from fulldexart.hand_simulation.cosimulation.part import call_joint

HOLD_CAPS = dict(thumb=25.0, index=15.0, middle=15.0, ring=15.0, little=15.0, palm=40.0)


def _hold_alpha(nd, tk, hold, F_d, F_w, nd_d, mu, per=5, k=8):
    """The share of the planned need a grip can hold: the largest factor (<= 1) on the need that the contacts' forces
    could balance within their friction cones."""
    if nd.get('x') is None or not len(nd['x']):
        return None
    x, n, grp = (np.asarray(nd['x'], float), np.asarray(nd['normal'], float), np.asarray(nd['group']))
    w = np.linalg.norm(np.asarray(nd['normal_force'], float), axis=1)
    drive_ids = [tk.group_names.index(g) for g in hold['drive_groups']]
    P_, N_, D_ = ([], [], [])
    for gi, g in enumerate(tk.group_names):
        idx = np.flatnonzero((grp == gi) & (w > 0.001))
        if gi in drive_ids or not len(idx):
            continue
        pick = [int(idx[np.argmax(w[idx])])]
        while len(pick) < min(per, len(idx)):
            dist = np.min(np.linalg.norm(x[idx][:, None] - x[pick][None], axis=2), 1)
            if dist.max() < 0.002:
                break
            pick.append(int(idx[int(np.argmax(dist))]))
        P_ += [x[i] for i in pick]
        N_ += [n[i] for i in pick]
        D_ += [g] * len(pick)
    if len(P_) < 2:
        return 0.0
    X, Nn = (np.array(P_), np.array(N_))
    Nn = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)
    a = -Nn
    t1 = np.cross(a, [1.0, 0.0, 0.0])
    bad = np.linalg.norm(t1, axis=1) < 1e-06
    t1[bad] = np.cross(a[bad], [0.0, 1.0, 0.0])
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(a, t1)
    th = 2.0 * np.pi * np.arange(k) / k
    E = a[:, None] + mu * (np.cos(th)[None, :, None] * t1[:, None] + np.sin(th)[None, :, None] * t2[:, None])
    c = X.mean(0)
    Ef = E.reshape(-1, 3)
    Et = np.cross(np.repeat(X - c, k, 0), Ef)
    com = np.asarray(hold['com'], float)
    W = np.asarray(F_w, float) + np.asarray(F_d, float)
    Tq = np.cross(com - c, np.asarray(F_w, float))
    if nd_d.get('x') is not None and len(nd_d['x']):
        Tq = Tq + np.cross(np.asarray(nd_d['x'], float) - c, -np.asarray(nd_d['force'], float)).sum(0)
    nv = len(X) * k + 1
    cost = np.zeros(nv)
    cost[-1] = -1.0
    Aeq = np.zeros((6, nv))
    Aeq[:3, :-1] = Ef.T
    Aeq[3:, :-1] = Et.T
    Aeq[:3, -1] = W
    Aeq[3:, -1] = Tq
    ds = sorted(set(D_))
    rows = np.repeat(np.array([ds.index(g) for g in D_]), k)
    Aub = csr_matrix((np.ones(len(X) * k), (rows, np.arange(len(X) * k))), shape=(len(ds), nv))
    r = linprog(
        cost,
        A_ub=Aub,
        b_ub=np.array([HOLD_CAPS.get(g, 15.0) for g in ds]),
        A_eq=Aeq,
        b_eq=np.zeros(6),
        bounds=[(0, None)] * (len(X) * k) + [(0, 50)],
        method='highs',
    )
    return round(float(r.x[-1]), 3) if r.status == 0 else 0.0


RELAX_A_MAX, RELAX_FRAMES = (0.7, 10)


def solve_offset(
    ST,
    call,
    prev,
    go_b,
    tr_b,
    hp,
    delta0,
    theta,
    theta_ref,
    arm,
    mu,
    scale,
    iters=6,
    h=(0.003, 0.0002),
    max_step=(np.radians(2.0), 0.002),
    tol=(0.05, 0.003),
    delta_from=None,
    max_frame=(np.radians(2.0), 0.002),
    part_pose=None,
    ref_pose=None,
):
    """The compliant wrist's offset from the body's path where the contact wrench on the hand balances the arm's
    restoring wrench, the fingers given and the part at theta: Newton on the 6 offsets with a forward-difference Jacobian of one
    batched evaluation of 7 poses per iteration, steps capped at max_step, a step that raises the residual halved from the best
    iterate; the best iterate is kept (force / 1 N + torque / 0.05 N m). The offset stays within max_frame of the frame's start, so the
    hand cannot jump off its course within a frame."""
    grid = call['grid']
    sdf = _field_of(grid, call.get('grid_far'), call.get('hold'))
    is_r = call['is_rhand']
    joint = call_joint(call)
    tk = ST.Tracker(
        sdf=sdf,
        is_rhand=is_r,
        scale=scale,
        mu=mu,
        history=prev['history'],
        history_part_pose=joint.pose(theta_ref) if ref_pose is None else ref_pose,
    )
    part = joint.pose(theta) if part_pose is None else part_pose
    J0 = np.asarray(ST.hand_regions().model.joints[0], float)
    hv = np.r_[[h[0]] * 3, [h[1]] * 3]
    delta, best, n = (np.asarray(delta0, float).copy(), None, 0)
    base = np.asarray(delta0 if delta_from is None else delta_from, float)

    def clamp(d):
        dr, dt_ = (d[:3] - base[:3], d[3:] - base[3:])
        nr, nt = (np.linalg.norm(dr), np.linalg.norm(dt_))
        if nr > max_frame[0]:
            dr = dr * max_frame[0] / nr
        if nt > max_frame[1]:
            dt_ = dt_ * max_frame[1] / nt
        return np.r_[base[:3] + dr, base[3:] + dt_]

    delta = clamp(delta)
    step_scale = 1.0
    for n in range(1, iters + 1):
        D = [delta] + [delta + hv[i] * np.eye(6)[i] for i in range(6)]
        P = []
        for d_ in D:
            go_, tr_ = offset_root(go_b, tr_b, d_, is_r, J0)
            P.append(dict(global_orient=go_, hand_pose=hp, transl=tr_))
        W = np.zeros((7, 6))
        if tk.freeze(P[0], part_pose=part, halo_mm=8.0, halo_only=True):
            evs = tk.evaluate_batch(P, part_pose=part, graph='own', node=False, extras=False)
            W = np.array([np.r_[ev['force'], ev['torque']] if ev is not None else np.zeros(6) for ev in evs])
        Fa, Ta = arm.wrench(delta)
        r = W[0] + np.r_[Fa, Ta]
        score = np.linalg.norm(r[:3]) + np.linalg.norm(r[3:]) / 0.05
        if best is None or score < best[0]:
            best = (score, delta.copy(), r.copy(), W[0].copy(), np.r_[Fa, Ta], (W[1:] - W[0]).T / hv)
            step_scale = 1.0
        else:
            step_scale *= 0.5
        if np.linalg.norm(best[2][:3]) < tol[0] and np.linalg.norm(best[2][3:]) < tol[1]:
            break
        Jr = best[5] + arm.jacobian(best[1])
        step = np.linalg.lstsq(Jr, -best[2], rcond=None)[0] * step_scale
        sc = max(np.linalg.norm(step[:3]) / max_step[0], np.linalg.norm(step[3:]) / max_step[1], 1.0)
        delta = clamp(best[1] + step / sc)
    score, delta, r, wc, wa, _ = best
    return (
        delta,
        dict(
            iters=n,
            residual_force_n=float(np.linalg.norm(r[:3])),
            residual_torque_nm=float(np.linalg.norm(r[3:])),
            contact_force_n=wc[:3].tolist(),
            contact_torque_nm=wc[3:].tolist(),
            arm_force_n=wa[:3].tolist(),
            arm_torque_nm=wa[3:].tolist(),
        ),
    )


def balance(
    ST,
    call,
    prev,
    go_b,
    tr_b,
    hp,
    delta,
    theta0,
    theta_ref,
    theta_prev,
    omega_prev,
    theta_c,
    pm,
    mu,
    scale,
    dt,
    lever,
    theta_range,
    coupled,
    arm,
    outer=3,
    delta_frame=None,
    from_prev=False,
):
    """The frame's mechanical balance with the fingers given: the part's position (coupled mode: the contact drives it
    against its resistance) and the compliant wrist's offset, alternating when both are free. Returns (theta, delta, position solve,
    offset solve)."""
    is_r = call['is_rhand']
    J0 = np.asarray(ST.hand_regions().model.joints[0], float)
    theta, solve, comp = (theta0, None, None)
    delta = np.zeros(6) if delta is None else np.asarray(delta, float).copy()
    both = coupled and arm is not None
    for k in range(outer if both else 1):
        if coupled:
            go_, tr_ = offset_root(go_b, tr_b, delta, is_r, J0) if arm is not None else (go_b, tr_b)
            theta, solve = solve_theta(
                ST,
                call,
                prev,
                go_,
                hp,
                tr_,
                theta_prev,
                omega_prev,
                theta_c if k == 0 else theta,
                pm,
                mu,
                scale,
                dt,
                lever,
                theta_range,
                theta_ref=theta_ref,
                from_prev=from_prev,
            )
        if arm is not None:
            d_old = delta.copy()
            delta, comp = solve_offset(
                ST, call, prev, go_b, tr_b, hp, delta, theta, theta_ref, arm, mu, scale, delta_from=delta_frame
            )
            if (
                both
                and k > 0
                and (np.degrees(np.linalg.norm(delta[:3] - d_old[:3])) < 0.05)
                and (np.linalg.norm(delta[3:] - d_old[3:]) < 0.0001)
            ):
                break
    if both:
        go_, tr_ = offset_root(go_b, tr_b, delta, is_r, J0)
        theta, solve = solve_theta(
            ST,
            call,
            prev,
            go_,
            hp,
            tr_,
            theta_prev,
            omega_prev,
            theta,
            pm,
            mu,
            scale,
            dt,
            lever,
            theta_range,
            theta_ref=theta_ref,
            from_prev=from_prev,
        )
    return (theta, delta, solve, comp)


GRIP_CAP_USER = dict(thumb=25.0, index=15.0, middle=15.0, ring=15.0, little=15.0, palm=40.0)
GRIP_CAP = 8.0


def grasp_hold_alpha(nd, F_need, T_need, c, mu=1.0, K=8, cap=10.0):
    """The largest factor alpha (<= cap) for which forces inside the friction cones of the contact nodes
    (8-sided pyramids), each node's normal force at most the one the fingers apply now, produce alpha times the load on the part.
    0 without contact."""
    if nd is None or nd.get('x') is None or (not len(nd['x'])):
        return (0.0, 0)
    x = np.asarray(nd['x'], float)
    fn = np.asarray(nd['normal_force'], float)
    Nn = np.linalg.norm(fn, axis=1)
    keep = Nn > 0.0001
    if not keep.any():
        return (0.0, 0)
    x, fn, Nn = (x[keep], fn[keep], Nn[keep])
    a = -fn / Nn[:, None]
    t1 = np.cross(a, np.array([1.0, 0.0, 0.0]))
    bad = np.linalg.norm(t1, axis=1) < 1e-06
    t1[bad] = np.cross(a[bad], np.array([0.0, 1.0, 0.0]))
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(a, t1)
    th = 2.0 * np.pi * np.arange(K) / K
    E = a[:, None, :] + float(mu) * (np.cos(th)[None, :, None] * t1[:, None, :] + np.sin(th)[None, :, None] * t2[:, None, :])
    n = len(x)
    Ef = E.reshape(-1, 3)
    Et = np.cross(np.repeat(x - np.asarray(c, float), K, axis=0), Ef)
    nv = n * K + 1
    cost = np.zeros(nv)
    cost[-1] = -1.0
    Aeq = np.zeros((6, nv))
    Aeq[:3, : n * K] = Ef.T
    Aeq[3:, : n * K] = Et.T
    Aeq[:3, -1] = -np.asarray(F_need, float)
    Aeq[3:, -1] = -np.asarray(T_need, float)
    rows = np.repeat(np.arange(n), K)
    cols = np.arange(n * K)
    Aub = csr_matrix((np.ones(n * K), (rows, cols)), shape=(n, nv))
    res = linprog(cost, A_ub=Aub, b_ub=Nn, A_eq=Aeq, b_eq=np.zeros(6), bounds=[(0, None)] * (n * K) + [(0, cap)], method='highs')
    return (float(res.x[-1]) if res.status == 0 else 0.0, int(n))


def grip_targets(
    groups,
    opposing,
    prev_targets,
    mu,
    margin,
    floor,
    f_task=None,
    f_net=None,
    side_normals=None,
    group_floor=0.0,
    law='task',
    boost=None,
    rise=1.0,
    fall=0.25,
    cap=GRIP_CAP,
    f_task_sides=None,
    loaded=None,
):
    """Per-group force targets for the next frame from human grip-force regulation: the normal force is the load over
    the friction limit with a safety margin, (1 + margin) load / mu, never below a floor, shared by the opposing sides with the
    least internal squeeze; targets rise and fall at a limited rate and stay under each group's cap."""
    if law == 'both':
        kw = dict(
            mu=mu,
            margin=margin,
            floor=floor,
            f_task=f_task,
            f_net=f_net,
            side_normals=side_normals,
            boost=boost,
            rise=rise,
            fall=fall,
            cap=cap,
            f_task_sides=f_task_sides,
            group_floor=group_floor,
            loaded=loaded,
        )
        t1, i1 = grip_targets(groups, opposing, prev_targets, law='task', **kw)
        t2, i2 = grip_targets(groups, opposing, prev_targets, law='net', **kw)
        out = {g: max(t1[g], t2[g]) for g in t1}
        info = dict(i2 if i2['group_force_wanted_max_n'] >= i1['group_force_wanted_max_n'] else i1)
        info.update(law='both', task=i1, net=i2, capped=bool(i1['capped'] or i2['capped']))
        return (out, info)
    n_sides = len(opposing)
    F = f_task if law == 'task' else f_net if law == 'net' else None
    if (
        law == 'task'
        and f_task_sides is not None
        and (side_normals is not None)
        and all((n is not None for n in side_normals))
        and all((v is not None for v in f_task_sides))
    ):
        along = [float(np.asarray(v) @ np.asarray(n)) for v, n in zip(f_task_sides, side_normals)]
        t_s = [float(np.linalg.norm(np.asarray(v) - a * np.asarray(n))) for v, a, n in zip(f_task_sides, along, side_normals)]
        need_n = [max(floor, (1.0 + margin) * t / mu) for t in t_s]
        S = max((nn - a for nn, a in zip(need_n, along)))
        N_s = [S + a for a in along]
        F = np.sum(np.asarray(f_task_sides, float), axis=0)
    elif F is not None and side_normals is not None and all((n is not None for n in side_normals)):
        share = np.asarray(F, float) / n_sides
        along = [float(share @ np.asarray(n)) for n in side_normals]
        t_s = [float(np.linalg.norm(share - a * np.asarray(n))) for a, n in zip(along, side_normals)]
        need_n = [max(floor, (1.0 + margin) * t / mu) for t in t_s]
        S = max((nn - a for nn, a in zip(need_n, along)))
        N_s = [S + a for a in along]
    elif F is not None:
        t_s = [float(np.linalg.norm(F)) / n_sides] * n_sides
        S = max(floor, (1.0 + margin) * t_s[0] / mu)
        N_s = [S] * n_sides
    else:
        t_s = [sum((float(groups.get(g, {}).get('tangential_n', 0.0)) for g in side)) for side in opposing]
        S = max((max(floor, (1.0 + margin) * t / mu) for t in t_s))
        N_s = [S] * n_sides
    if boost:
        S += float(boost)
        N_s = [n_ + float(boost) for n_ in N_s]
    out, capped, want_max = ({}, False, 0.0)
    for side, n_, t_ in zip(opposing, N_s, t_s):
        n_div_ = len(side) if loaded is None else sum((1 for g in side if g in loaded)) or len(side)
        tot = float(np.hypot(n_, t_)) / n_div_
        tot = max(tot, float(group_floor or 0.0))
        want_max = max(want_max, tot)
        for g in side:
            old = prev_targets.get(g, tot)
            tg = min(max(tot, old - fall), old + rise)
            cap_g = float(cap.get(g, 8.0)) if isinstance(cap, dict) else float(cap)
            if tg > cap_g:
                tg, capped = (cap_g, True)
            out[g] = tg
    return (
        out,
        dict(
            law=law,
            load=None if F is None else np.asarray(F, float).tolist(),
            squeeze_wanted_n=float(S),
            boost_n=None if boost is None else float(boost),
            side_normal_wanted_n=[float(x) for x in N_s],
            side_load_tangential_n=[float(x) for x in t_s],
            group_force_wanted_max_n=want_max,
            capped=capped,
        ),
    )


def solve_theta(
    ST,
    call,
    prev,
    go_f,
    hp,
    tr_f,
    theta_prev,
    omega_prev,
    theta_c,
    pm,
    mu,
    scale,
    dt,
    lever_m,
    theta_range,
    theta_ref=None,
    fine=(0.006, 0.001),
    wide=(0.025, 0.004),
    polish=2,
    from_prev=False,
):
    """The part's position where the contact's generalised force about its joint meets its resistance on the planned
    path, the fingers given and the stick history kept. Rotating the part by d equals rotating the hand by -d, so one batch of hand
    poses against the fixed part samples the force; a sweep around the planned position, widened until it brackets the balance, is
    then polished inside the bracket."""
    b, grid = (call['b'], call['grid'])
    a = np.asarray(b['axis_dir_world'], float)
    a = a / np.linalg.norm(a)
    sdf = _field_of(grid, call.get('grid_far'), call.get('hold'))
    theta_ref = theta_prev if theta_ref is None else theta_ref
    joint = call_joint(call)
    Rp, tp = joint.pose(theta_ref)
    tk = ST.Tracker(sdf=sdf, is_rhand=call['is_rhand'], scale=scale, mu=mu, history=prev['history'], history_part_pose=(Rp, tp))
    J0 = np.asarray(ST.hand_regions().model.joints[0], float)
    R_root = Rot.from_rotvec(np.asarray(go_f, float)).as_matrix()
    p_root = root_position(tr_f, call['is_rhand'], J0)
    lo, hi = theta_range

    def need(th):
        om = (th - theta_prev) / dt
        return pm.tau_req(th, om, (om - omega_prev) / dt)

    def batch(thetas):
        thetas = np.asarray(thetas, float)
        poses = []
        for th in thetas:
            Rm, tm = joint.hand_motion(th - theta_ref)
            poses.append(
                dict(
                    global_orient=Rot.from_matrix(Rm @ R_root).as_rotvec(),
                    hand_pose=hp,
                    transl=Rm @ p_root + tm - (J0 if call['is_rhand'] else M_LEFT * J0),
                )
            )
        off = np.abs(thetas - theta_ref)
        drv = np.zeros(len(thetas))
        halo = 5.0 + 1000.0 * max(lever_m, 0.005) * off.max()
        if tk.freeze(poses[int(np.argmin(off))], part_pose=(Rp, tp), halo_mm=halo, halo_only=True):
            evs = tk.evaluate_batch(poses, part_pose=(Rp, tp), graph='own', node=True, extras=False)
            drv = np.array([joint.drive(tk, ev)['drive_total'] if ev is not None else 0.0 for ev in evs])
        return (drv - np.array([need(th) for th in thetas]), drv)

    def crossing(th, res):
        k = np.flatnonzero(np.sign(res[:-1]) != np.sign(res[1:]))
        if not len(k):
            return (None, None, None)
        w = res[k] / (res[k] - res[k + 1])
        roots = th[k] + w * (th[k + 1] - th[k])
        falling = res[k] > res[k + 1]
        pick = np.flatnonzero(falling) if falling.any() else np.arange(len(k))
        j = pick[int(np.argmin(np.abs(roots[pick] - theta_c)))]
        return (float(roots[j]), bool(falling[j]), int(k[j]))

    def merge(th, res, drv, th2):
        th2 = np.asarray([t for t in th2 if not np.isclose(t, th).any()])
        if not len(th2):
            return (th, res, drv)
        r2, d2 = batch(th2)
        o = np.argsort(np.r_[th, th2])
        return (np.r_[th, th2][o], np.r_[res, r2][o], np.r_[drv, d2][o])

    lev = max(lever_m, 0.005) if joint.kind == 'revolute' else 1.0
    th = np.unique(np.clip(theta_c + np.arange(-fine[0], fine[0] + 1e-12, fine[1]) / lev, lo, hi))
    if from_prev:
        tp0 = float(np.clip(theta_prev, lo, hi))
        gap_ = []
        if tp0 < th[0] or tp0 > th[-1]:
            a_, b_ = (tp0, float(th[0])) if tp0 < th[0] else (float(th[-1]), tp0)
            gap_ = np.arange(a_, b_, max(fine[1] / lev, (b_ - a_) / 48.0))
        th = np.unique(np.r_[th, gap_, tp0])
        dir_p = [1]

        def crossing(th, res):
            i0 = int(np.argmin(np.abs(th - tp0)))
            s0 = bool(res[i0] >= 0)
            d = 1 if s0 else -1
            dir_p[0] = d
            j = i0
            while 0 <= j + d < len(th):
                if bool(res[j + d] >= 0) != s0:
                    k = min(j, j + d)
                    w = res[k] / (res[k] - res[k + 1])
                    return (float(th[k] + w * (th[k + 1] - th[k])), bool(res[k] > res[k + 1]), int(k))
                j += d
            return (None, None, None)

    res, drv = batch(th)
    root, stable, k = crossing(th, res)
    widened = False
    if root is None and call.get('hold'):
        root = float(np.clip(theta_prev, lo, hi))
    elif root is None:
        widened = True
        sgn = -1.0 if (res < 0).all() else 1.0
        if from_prev:
            sgn = float(dir_p[0])
        edge = th[0] if sgn < 0 else th[-1]
        th, res, drv = merge(
            th, res, drv, np.unique(np.clip(edge + sgn * np.arange(wide[1], wide[0] + 1e-12, wide[1]) / lev, lo, hi))
        )
        root, stable, k = crossing(th, res)
    for _ in range(polish if root is not None and k is not None else 0):
        th, res, drv = merge(th, res, drv, np.linspace(th[k], th[k + 1], 8)[1:-1])
        root, stable, k = crossing(th, res)
    if root is None:
        root = float(th[0] if res.max() < 0 else th[-1])
        if from_prev:
            root = float(th[-1] if dir_p[0] > 0 else th[0])
    at_stop = bool(np.isclose(root, lo) or np.isclose(root, hi))
    return (
        float(root),
        dict(
            theta_deg=np.degrees(th).round(4).tolist(),
            residual=np.round(res, 4).tolist(),
            drive=np.round(drv, 4).tolist(),
            bracketed=stable is not None,
            stable=stable,
            widened=widened,
            at_stop=at_stop,
            center_deg=float(np.degrees(theta_c)),
            ref_deg=float(np.degrees(theta_ref)),
            **dict(from_prev=True, prev_deg=float(np.degrees(theta_prev))) if from_prev else {},
        ),
    )
