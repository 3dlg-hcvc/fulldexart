"""Unloading before the release: the grip lets its force down while the part stays.

From the first release frame the fingers open along their flexion until each group's force falls below a margin, at a limited
rate and number of frames, so that the part does not jump when the hand leaves.
"""

import time

import numpy as np

from fulldexart.hand_simulation.cosimulation.hand_fit import root_position
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS


def _group_depths(st, Xr, pose_p):
    """Per finger group, its greatest depth in the part (mm)."""
    R_p, t_p = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
    d = st._part_sdf_np((np.asarray(Xr, float) - t_p) @ R_p)
    return {g: float(d[ix].min()) for g, ix in st._digit_vertex_groups().items() if len(ix)}


def unload_plan(st, f):
    """The unloading plan from the release's first frame: how far each finger opens (along its flexion, and along the
    knuckle paths) until every group's force is below the margin, over a limited number of frames."""
    ST, Rot = (st.ST, st.Rot)
    t0 = time.perf_counter()
    margin = float(st.unload_margin_mm) * 0.001
    max_deg, rate = (20.0, float(st.unload_rate_deg))
    n_min, n_max = (int(float(st.unload_min_frames)), int(float(st.unload_max_frames)))
    tk = ST.Tracker(sdf=st.sdf, is_rhand=st.is_r, scale=st.scale, mu=st.mu)
    row0, out0 = st.rows[-1]
    go0 = np.asarray(row0['pose']['global_orient'], float).copy()
    tr0 = np.asarray(row0['pose']['transl'], float).copy()
    P0r = np.asarray(out0['palm_T_world_realized'], float).copy()
    h0 = np.asarray(st._release_fingers(), float).reshape(15, 3).copy()
    hr = np.asarray(st._relaxed_hand(tk), float).reshape(15, 3)
    pose_p = st.joint.pose(float(st.theta_prev))
    digits = [g for g in GROUPS if g != 'palm']
    jix = {g: [j - 1 for j in GROUPS[g]] for g in digits}
    app = [
        np.asarray((r_.get('pose') or {}).get('hand_pose'), float).reshape(15, 3)
        for r_, o_ in st.rows
        if r_.get('approach') and (r_.get('pose') or {}).get('hand_pose') is not None
    ]
    cands = []
    for back in (1, 2, 3, 4, 6, 8, 12):
        if len(app) >= back:
            cands.append((f'approach-{back}', app[-back]))
    if app:
        cands.append(('approach-first', app[0]))
    cands.append(('relaxed', hr))
    if st.unload_knuckle_paths:
        try:
            Jm = np.asarray(ST.hand_regions().model.joints, float).reshape(-1, 3)[:16]
            if not st.is_r:
                Jm = Jm * np.array([-1.0, 1.0, 1.0])
            lifts = {n_: h0.copy() for n_ in ('knuckle-a+', 'knuckle-a-', 'knuckle-b+', 'knuckle-b-')}
            for g in GROUPS:
                if g == 'palm':
                    continue
                jp, jc = (GROUPS[g][0], GROUPS[g][1])
                R0 = Rot.from_rotvec(h0[jp - 1])
                bone = R0.apply(Jm[jc] - Jm[jp])
                bone = bone / max(float(np.linalg.norm(bone)), 1e-09)
                e_ = np.array([0.0, 1.0, 0.0]) if abs(bone[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
                a1 = np.cross(bone, e_)
                a1 = a1 / max(float(np.linalg.norm(a1)), 1e-09)
                a2 = np.cross(bone, a1)
                for n_, ax in (('knuckle-a+', a1), ('knuckle-a-', -a1), ('knuckle-b+', a2), ('knuckle-b-', -a2)):
                    lifts[n_][jp - 1] = (Rot.from_rotvec(np.radians(max_deg) * ax) * R0).as_rotvec()
            cands = [(n_, t_) for n_, t_ in lifts.items()] + cands
        except Exception as exc:
            print(f'unload: no knuckle paths ({type(exc).__name__}: {str(exc)[:160]})', flush=True)
    fr = np.linspace(0.1, 1.0, 10)

    def slerp_to(tgt, a):
        return (
            Rot.from_rotvec(float(a) * (Rot.from_rotvec(tgt) * Rot.from_rotvec(h0).inv()).as_rotvec()) * Rot.from_rotvec(h0)
        ).as_rotvec()

    def depth_of(hp):
        ev = tk.evaluate(dict(global_orient=go0, hand_pose=np.asarray(hp, float).reshape(-1), transl=tr0), part_pose=pose_p)
        return _group_depths(st, ev['mano_vertices_rigid'], pose_p)

    d0 = depth_of(h0)
    table = {}
    for name, tgt in cands:
        ang = np.degrees(np.linalg.norm((Rot.from_rotvec(tgt) * Rot.from_rotvec(h0).inv()).as_rotvec(), axis=1))
        if float(ang.max()) < 0.2:
            continue
        table[name] = (tgt, ang, [depth_of(slerp_to(tgt, a)) for a in fr])
    dig, choice = ({}, {})
    for g in digits:
        rec = dict(depth0_mm=round(d0.get(g, 1.0) * 1000.0, 2))
        if d0.get(g, 1.0) >= margin:
            rec.update(needed=False, joint_deg=0.0, path=None, fraction=0.0, capped=False)
            dig[g] = rec
            continue
        best_clear, best_gain = (None, None)
        for name, (tgt, ang, DD) in table.items():
            amax = float(ang[jix[g]].max())
            if amax < 0.2:
                continue
            worst = d0.get(g, 1.0)
            for a, dd in zip(fr, DD):
                d = dd.get(g, 1.0)
                worst = min(worst, d)
                deg = float(a) * amax
                if deg > max_deg + 1e-09 or worst < d0.get(g, 1.0) - 0.0003:
                    break
                if d >= margin:
                    if best_clear is None or deg < best_clear[0]:
                        best_clear = (deg, name, float(a), d)
                    break
                if best_gain is None or d > best_gain[3]:
                    best_gain = (deg, name, float(a), d)
        if best_clear is not None:
            deg, name, a, d = best_clear
            tgt_, ang_, _ = table[name]
            lo_, hi_ = (max(float(a) - float(fr[1] - fr[0]), 0.0), float(a))
            for _ in range(4):
                mid = 0.5 * (lo_ + hi_)
                dm = depth_of(slerp_to(tgt_, mid)).get(g, 1.0)
                if dm >= margin:
                    hi_, d = (mid, dm)
                else:
                    lo_ = mid
            a = hi_
            deg = float(a) * float(ang_[jix[g]].max())
            rec.update(needed=True, clears=True, capped=False)
        elif best_gain is not None and best_gain[3] >= d0.get(g, 1.0) + 0.0003:
            deg, name, a, d = best_gain
            rec.update(needed=True, clears=False, capped=True)
        else:
            rec.update(needed=True, clears=False, capped=True, joint_deg=0.0, path=None, fraction=0.0, no_path=True)
            dig[g] = rec
            continue
        rec.update(joint_deg=round(deg, 2), path=name, fraction=round(a, 3), depth_plan_mm=round(d * 1000.0, 2))
        choice[g] = (name, a)
        dig[g] = rec
    tgt_all, frac = (h0.copy(), np.zeros(15))
    for g, (name, a) in choice.items():
        for j in jix[g]:
            tgt_all[j] = table[name][0][j]
            frac[j] = a

    def pose_at(share):
        out = h0.copy()
        for g in choice:
            for j in jix[g]:
                Ra = Rot.from_rotvec(h0[j])
                out[j] = (
                    Rot.from_rotvec(float(share.get(g, 0.0)) * frac[j] * (Rot.from_rotvec(tgt_all[j]) * Ra.inv()).as_rotvec())
                    * Ra
                ).as_rotvec()
        return out

    d1 = depth_of(pose_at({g: 1.0 for g in choice}))
    for g in digits:
        dig[g]['depth_mm'] = round(d1.get(g, 1.0) * 1000.0, 2)
    top = max([dig[g]['joint_deg'] for g in digits] + [0.0])
    n = 0 if top <= 1e-06 else int(min(max(int(np.ceil(top / max(rate, 1e-06))), n_min), n_max))
    n_room = max(int(st.release_frames) - 16, 0)
    plan = dict(
        frame=int(f),
        margin_mm=margin * 1000.0,
        max_deg=max_deg,
        rate_deg=rate,
        frames=int(min(n, n_room)),
        frames_wanted=int(n),
        joint_deg_max=round(float(top), 2),
        digits=dig,
        palm_depth0_mm=round(d0.get('palm', 1.0) * 1000.0, 2),
        palm_depth_mm=round(d1.get('palm', 1.0) * 1000.0, 2),
        cleared=bool(all((d1.get(g, 1.0) >= margin - 5e-05 for g in digits))),
        capped=[g for g in digits if dig[g].get('capped')],
        paths=[name for name in table],
        approach_rows=len(app),
        seconds=round(time.perf_counter() - t0, 2),
        unit='the co-sim part field, rigid skin (mano_vertices_rigid)',
    )
    state = dict(
        go0=go0,
        tr0=tr0,
        P0r=P0r,
        h0=h0,
        hr=hr,
        pose_at=pose_at,
        digits=list(choice),
        d0=d0,
        share={g: 0.0 for g in choice},
        held=[],
    )
    return (plan, state)


def unload_frame(st, f, palm_T_world, U):
    """One unloading frame: the planned fingers evaluated with the contact law while the part stays."""
    ST, Rot = (st.ST, st.Rot)
    tic = time.perf_counter()
    S, plan = (U['state_'], U['plan'])
    k, n = (int(U['k']), int(plan['frames']))
    x = min(1.0, (k + 1) / float(n))
    s = x * x * (3.0 - 2.0 * x)
    P = np.asarray(st.Wt[min(f, len(st.Wt) - 1)] if palm_T_world is None else palm_T_world, float)
    th0, om0, adv0 = (float(st.theta_prev), float(st.omega_prev), getattr(st, '_rel_adv_f', None))
    theta = st._release_part_advance()
    try:
        pose_p = st.joint.pose(theta)
        tk = ST.Tracker(sdf=st.sdf, is_rhand=st.is_r, scale=st.scale, mu=st.mu)
        prev = dict(S['share'])
        lev = {g: prev[g] if g in S['held'] else float(s) for g in S['digits']}
        go_f, tr_f, Pp = (S['go0'], S['tr0'], S['P0r'])
        hp = S['pose_at'](lev)
        ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
        Xr = np.asarray(ev['mano_vertices_rigid'], float)
        dg = _group_depths(st, Xr, pose_p)
        worse = [g for g in S['digits'] if g not in S['held'] and dg.get(g, 1.0) < S['d0'].get(g, 1.0) - 0.0005]
        if worse:
            S['held'] = list(S['held']) + worse
            lev = {g: prev[g] if g in S['held'] else float(s) for g in S['digits']}
            hp = S['pose_at'](lev)
            ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
            Xr = np.asarray(ev['mano_vertices_rigid'], float)
            dg = _group_depths(st, Xr, pose_p)
        S['share'] = dict(lev)
        fx_min = float(st._fixed_sdf(Xr).min()) if st.fixed is not None else None
    except Exception:
        st.theta_prev, st.omega_prev, st._rel_adv_f = (th0, om0, adv0)
        raise
    bad = [g for g, x_ in dg.items() if x_ < -0.001]
    sp = dict(global_orient=np.asarray(go_f, float), hand_pose=hp.reshape(-1), transl=np.asarray(tr_f, float))
    if st.release_part == 'free':
        st._release_part_moment(tk, ev)
    st.hp_cur = sp['hand_pose']
    st.delta = np.zeros(6)
    grp = {
        g: {
            kk_: float(v[kk_]) if isinstance(v.get(kk_), (int, float, np.floating)) else v.get(kk_)
            for kk_ in (
                'force_n',
                'normal_n',
                'tangential_n',
                'friction_ratio',
                'slip_fraction',
                'sliding',
                'area_mm2',
                'nail_clearance_mm',
                'bone_clearance_mm',
            )
        }
        for g, v in ev['groups'].items()
    }
    qd = np.degrees if st.joint.kind == 'revolute' else lambda q_: 1000.0 * q_
    th_p = float(st.theta_presc[min(f, len(st.theta_presc) - 1)])
    off_t = Pp[:3, 3] - P[:3, 3]
    off_r = Rot.from_matrix(Pp[:3, :3] @ P[:3, :3].T).as_rotvec()
    esc = dict(
        s_mm=0.0,
        body_mm=round(float(np.linalg.norm(off_t)) * 1000.0, 1),
        k_eff=int(k),
        lev={g: round(v, 4) for g, v in lev.items()},
        relax=0.0,
        blend=0.0,
        blend_held=False,
        depth_mm={g: round(x_ * 1000.0, 1) for g, x_ in dg.items()},
        fixed_min_mm=None if fx_min is None else round(fx_min * 1000.0, 2),
        boost=0.0,
        k_open=None,
        handback_w=None,
        morph_w=None,
        tp=False,
        unload=True,
    )
    row = dict(
        frame=f,
        release=True,
        theta_presc_deg=float(qd(th_p)),
        theta_deg=float(qd(theta)),
        theta_settle_deg=float(qd(theta)),
        lag_deg=float(qd(th_p - theta)),
        tau_need=0.0,
        tau_need_model=0.0,
        drive_total=0.0,
        residual=0.0,
        penetration_mm=float(ev.get('penetration_mm', 0.0)),
        groups=grp,
        release_passes=1,
        release_pushed_mm=0.0,
        release_unresolved=list(bad),
        release_open_w=0.0,
        release_relax_held=False,
        release_escape=esc,
        release_end=False,
        unload=dict(k=int(k), of=int(n), share=round(float(s), 4), held=list(S['held']), **{'plan': plan} if k == 0 else {}),
        pose=dict(global_orient=sp['global_orient'].tolist(), hand_pose=sp['hand_pose'].tolist(), transl=sp['transl'].tolist()),
        seconds=time.perf_counter() - tic,
        offset_rot_deg=np.degrees(off_r).tolist(),
        offset_trans_mm=(off_t * 1000.0).tolist(),
        offset_rot_deg_norm=float(np.degrees(np.linalg.norm(off_r))),
        offset_trans_mm_norm=float(np.linalg.norm(off_t) * 1000.0),
    )
    out_f = dict(
        mano_vertices_settled_rigid=ev['mano_vertices_rigid'],
        mano_vertices_deformed=ev['mano_vertices_deformed'],
        mano_displacement=(ev['mano_vertices_deformed'] - ev['mano_vertices_rigid']).astype(np.float32),
        mano_pressure_kpa=ev['mano_pressure_kpa'],
        mano_contact=ev['mano_contact'],
        palm_T_world_realized=Pp.astype(np.float64),
        offset_rot=off_r.copy(),
        offset_trans=off_t.copy(),
        contact_force=np.asarray(ev['force'], float),
        contact_torque=np.asarray(ev['torque'], float),
        wrist_point=root_position(sp['transl'], st.is_r, st.J0),
    )
    st.rows.append((row, out_f))
    st.last_f = f
    st.m1, st.release_frames = (int(f + 1), int(st.release_frames - 1))
    if st.verbose:
        print(
            f"f {f} (unload {k + 1}/{n}): levels {esc['lev']}, rigid depth {esc['depth_mm']} mm, theta {row['theta_deg']:.3f}, forces { {g: round(v['force_n'], 2) for g, v in grp.items() if (v.get('force_n') or 0) > 0.01} } | {row['seconds']:.2f} s",
            flush=True,
        )
    flags = dict(lost=False, below_floor=False, nail_on_part=False, over_8n=False, sliding=False, release=True)
    out = dict(
        frame=f,
        theta_deg=row['theta_deg'],
        theta_presc_deg=row['theta_presc_deg'],
        lag_deg=row['lag_deg'],
        pose=row['pose'],
        palm_T_world_realized=Pp,
        offset_rot=off_r.copy(),
        offset_trans=off_t.copy(),
        wrist_point=out_f['wrist_point'],
        contact_force=out_f['contact_force'],
        contact_torque=out_f['contact_torque'],
        groups=grp,
        side_normal_n=[0.0] * len(st.opposing),
        flags=flags,
        drive=0.0,
        need=0.0,
        residual=0.0,
        wrist=None,
        row=row,
    )
    out.update(out_f)
    return out
