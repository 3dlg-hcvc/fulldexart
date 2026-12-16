"""The release's first frames: the contacts separate along their normals before the hand turns away.

begin_separation records the grip's contact (each group's pad, its normal and depth); every frame then opens each group along
its normal on a schedule, with the fingers and the wrist's back-off found by one least-squares solve, until all groups are
clear of the part.
"""

import time

import numpy as np
import torch

from fulldexart.hand_simulation.cosimulation.hand_fit import root_position
from fulldexart.hand_simulation.deformable_hand import obstacles
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS

NEAR_MM = 10.0
FIXED_MARGIN_MM = 1.0
CLEAR_PAST_MM = 0.5
ANCHOR = 0.01
SMOOTH = 0.0005


def _smoothstep_1(x):
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _rod(v, dt):
    """Rotation matrices of a batch of rotation vectors (torch)."""
    th = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-24)
    k = v / th
    K = torch.zeros(v.shape[0], 3, 3, dtype=dt)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = (-k[:, 2], k[:, 1], k[:, 2])
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (-k[:, 0], -k[:, 1], k[:, 0])
    s_, c_ = (torch.sin(th)[:, :, None], torch.cos(th)[:, :, None])
    return torch.eye(3, dtype=dt)[None] + s_ * K + (1.0 - c_) * (K @ K)


class _Hand:
    """The simulated hand's skin posed differentiably: linear blend skinning of its nodes, its scale and a left hand's
    mirror, at a given root and finger pose."""

    def __init__(self, st, tk):
        self.torch = torch
        self.dt = torch.float64
        m = tk.hr.model
        self.m = m
        self.sgn = np.ones(3) if st.is_r else np.array([1.0, -1.0, -1.0])
        self.Mv = np.ones(3) if st.is_r else np.array([-1.0, 1.0, 1.0])
        self.X = self.T(m.skin_vertices)
        self.W = self.T(m.node_weights[: m.n_skin])
        self.J = self.T(m.joints)
        self.par = [int(x) for x in m.parents]
        self.scale = float(st.scale)

    def T(self, a):
        return self.torch.as_tensor(np.asarray(a, float), dtype=self.dt)

    def at(self, go, tr, hp15, idx):
        """World positions of the skin nodes idx at root (go, tr) and fingers hp15."""
        hp15 = hp15 if torch.is_tensor(hp15) else self.T(np.asarray(hp15, float).reshape(15, 3))
        root_t = self.T(np.asarray(tr, float) * self.Mv)
        cw = self.J[0] + root_t
        Rroot = _rod(self.T(np.asarray(go, float).reshape(3) * self.sgn)[None], self.dt)[0]
        rel = _rod(hp15 * self.T(self.sgn), self.dt)
        Rw, Tw = ([None] * 16, [None] * 16)
        Rw[0], Tw[0] = (Rroot, self.J[0] + root_t)
        for j in range(1, 16):
            pj = self.par[j]
            Rw[j] = Rw[pj] @ rel[j - 1]
            Tw[j] = Rw[pj] @ (self.J[j] - self.J[pj]) + Tw[pj]
        Rw = torch.stack(Rw)
        Tw = torch.stack(Tw)
        A = torch.cat([Rw.reshape(16, 9), Tw - torch.einsum('jab,jb->ja', Rw, self.J)], 1)
        B = self.W[idx] @ A
        x = torch.einsum('pab,pb->pa', B[:, :9].reshape(-1, 3, 3), self.X[idx]) + B[:, 9:]
        x = cw + self.scale * (x - cw)
        return x * self.T(self.Mv)


def _part_field(st, tk, pose_p, hand):
    """The part's signed distance (m) and its gradient at world points (torch)."""
    Rp, tp = (hand.T(np.asarray(pose_p[0], float)), hand.T(np.asarray(pose_p[1], float)))

    def f(x):
        d, g = tk.base.query_t((x - tp) @ Rp)
        return (d, g @ Rp.T)

    return f


def _fixed_field(st, hand):
    """The fixed parts' signed distance (m) at world points (torch); None without them."""
    if st.fixed is None:
        return None
    o, sp_, V = st.fixed
    G = obstacles.GridSDF(np.asarray(o, float), float(sp_), np.asarray(V, float))
    lo = hand.T(np.asarray(o, float))
    hi = hand.T(np.asarray(o, float) + float(sp_) * (np.array(np.asarray(V).shape) - 1))

    def f(x):
        d, _ = G.query_t(x)
        inb = ((x >= lo) & (x <= hi)).all(-1)
        return torch.where(inb, d, torch.ones_like(d))

    return f


def _bones(st, hand, rows_js):
    """Each finger joint's bone direction at rest (its twist axis)."""
    Jr = np.asarray(hand.m.joints, float)
    par = hand.par
    out = np.zeros((15, 3))
    for j in range(1, 16):
        ch = [k for k in range(16) if par[k] == j]
        e = Jr[ch[0]] - Jr[j] if ch else Jr[j] - Jr[par[j]]
        out[j - 1] = e / max(np.linalg.norm(e), 1e-09)
    return out * hand.sgn


def begin_separation(st, f):
    """The separation's plan at the release's first frame: the grip's groups near the part, each with its pad,
    normal and depth, and the frames it needs. None when no group is near the part."""
    t0 = time.perf_counter()
    ST = st.ST
    N = max(int(float(st.release_open_frames)), 1)
    tk = ST.Tracker(sdf=st.sdf, is_rhand=st.is_r, scale=st.scale, mu=st.mu)
    hand = _Hand(st, tk)
    row_l, out_l = st.rows[-1]
    go0 = np.asarray(row_l['pose']['global_orient'], float).copy()
    tr0 = np.asarray(row_l['pose']['transl'], float).copy()
    h0 = np.asarray(st._release_fingers(), float).reshape(15, 3).copy()
    P0r = np.asarray(out_l['palm_T_world_realized'], float).copy()
    theta0 = float(st.theta_prev)
    pose_p = st.joint.pose(theta0)
    fpart = _part_field(st, tk, pose_p, hand)
    ffix = _fixed_field(st, hand)
    m = hand.m
    nS = m.n_skin
    usable = np.asarray(tk.usable, bool)[:nS]
    gof = np.asarray(tk.group_of)[:nS]
    names = list(tk.group_names)
    with torch.no_grad():
        X0 = hand.at(go0, tr0, h0, torch.arange(nS))
        d0_t, g0_t = fpart(X0)
        d0, g0 = (d0_t.numpy(), g0_t.numpy())
        fd0 = ffix(X0).numpy() if ffix is not None else np.ones(nS)
    X0n = X0.numpy()
    ev0 = tk.evaluate(dict(global_orient=go0, hand_pose=h0.reshape(-1), transl=tr0), part_pose=pose_p)
    nd = ev0.get('node') or {}
    w_node = np.zeros(nS)
    p_node = np.zeros(nS)
    n_node = np.zeros((nS, 3))
    P_ON = ST.P_ON_KPA
    if nd.get('x') is not None and len(nd['x']):
        sk = np.asarray(nd['index'], int)
        wv = np.asarray(nd['pressure_kpa'], float) * np.asarray(nd['area_mm2'], float) * 0.001
        with torch.no_grad():
            _, gn = fpart(hand.T(np.asarray(nd['x'], float)))
        gn = gn.numpy()
        gn = gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
        ok = (sk >= 0) & (sk < nS) & (wv > 0)
        np.add.at(w_node, sk[ok], wv[ok])
        np.maximum.at(p_node, sk[ok], np.asarray(nd['pressure_kpa'], float)[ok])
        np.add.at(n_node, sk[ok], gn[ok])
        nn_ = np.linalg.norm(n_node, axis=1, keepdims=True)
        n_node = np.where(nn_ > 1e-12, n_node / np.maximum(nn_, 1e-12), 0.0)
    W_tot = float(w_node.sum())
    nm_vec = (w_node[:, None] * n_node).sum(0)
    nm_len = float(np.linalg.norm(nm_vec))
    n_m = nm_vec / nm_len if nm_len > 1e-12 else np.zeros(3)
    grp = {}
    for gi, g in enumerate(names):
        sel = gof == gi
        if not sel.any():
            continue
        depth = float(d0[sel].min())
        info = dict(gi=gi, depth=depth, in_band=bool(depth < 0.003), W=float(w_node[gof == gi].sum()))
        near = np.flatnonzero((gof == gi) & ((d0 < NEAR_MM * 0.001) | (fd0 < NEAR_MM * 0.001)))
        info['near'] = near
        info['near_floor'] = np.minimum(d0[near], 0.003)
        info['near_ffloor'] = np.minimum(fd0[near], FIXED_MARGIN_MM * 0.001)
        info['fdepth'] = float(fd0[sel].min())
        if info['in_band']:
            pr_ = np.flatnonzero(sel & (d0 < 0.003) & (p_node > P_ON))
            patch = pr_ if len(pr_) >= 3 else np.flatnonzero(sel & (d0 < 0.003))
            wp = w_node[patch]
            if wp.sum() > 0:
                nv = (wp[:, None] * n_node[patch]).sum(0)
            else:
                nv = g0[patch].mean(0)
            info['patch'] = patch
            info['n'] = nv / max(float(np.linalg.norm(nv)), 1e-12)
            info['c'] = X0n[patch].mean(0)
        grp[g] = info
    band = {g: v for g, v in grp.items() if v['in_band']}
    gv = st._digit_vertex_groups()
    Xr = np.asarray(ev0['mano_vertices_rigid'], float)
    dm_ = st._part_sdf_np((Xr - np.asarray(pose_p[1], float)) @ np.asarray(pose_p[0], float))
    mano0 = {g: round(float(dm_[ix].min()) * 1000.0, 2) for g, ix in gv.items() if len(ix)}
    mano_in = [g for g, v in mano0.items() if v < 3.0]
    info = dict(
        on=True,
        frame=int(f),
        band_mm=3.0,
        frames=N,
        theta_deg=round(float(np.degrees(theta0)), 3),
        depth_mm={g: round(v['depth'] * 1000.0, 2) for g, v in grp.items()},
        mano_depth_mm=mano0,
        in_band=sorted(band),
        W_n={g: round(v['W'], 3) for g, v in grp.items() if v['W'] > 0},
        W_total_n=round(W_tot, 3),
        n_mean=[round(float(x), 4) for x in n_m],
        n_mean_agreement=round(nm_len / max(W_tot, 1e-12), 3),
        patch_normal={g: [round(float(x), 4) for x in v['n']] for g, v in band.items()},
        patch_nodes={g: int(len(v['patch'])) for g, v in band.items()},
    )
    if not band and (not mano_in):
        info.update(
            applied=False, why='no finger group inside the band at the release', seconds=round(time.perf_counter() - t0, 2)
        )
        return (None, info)
    if not band:
        info.update(
            applied=False,
            why='skin nodes clear; MANO-only band entries ' + ','.join(mano_in),
            seconds=round(time.perf_counter() - t0, 2),
        )
        return (None, info)
    Fb, Lb, Hb = (np.zeros((15, 3, 3)), np.zeros((15, 3)), np.zeros((15, 3)))
    for g, js in GROUPS.items():
        if g == 'palm':
            continue
        rows_ = [j - 1 for j in js]
        F_, L_, H_ = st._natural_box_digit(g, h0)
        Fb[rows_], Lb[rows_], Hb[rows_] = (F_, L_, H_)
    plan = dict(
        f_start=int(f),
        N=N,
        B=0.003,
        go0=go0,
        tr0=tr0,
        h0=h0,
        P0r=P0r,
        theta0=theta0,
        pose_p=pose_p,
        grp=grp,
        n_m=n_m,
        X0=X0n,
        d0=d0,
        fd0=fd0,
        usable=usable,
        gof=gof,
        names=names,
        box=(Fb, Lb, Hb),
        bones=_bones(st, hand, None),
        h_prev=h0.copy(),
        t_prev=np.zeros(3),
        s_prev=0.0,
        frames=[],
        fixed_on=True,
        fixed_tol=float(float(st.fixed[1]) * 1000.0 if st.fixed is not None else 2.0) * 0.001,
        cap_deg=float(float(st.release_cap_deg) if float(st.release_cap_deg) > 0 else 6.0),
        tk=tk,
        hand=hand,
        fpart=fpart,
        ffix=ffix,
    )
    info.update(applied=True, seconds=round(time.perf_counter() - t0, 2))
    return (plan, info)


def _separation_targets(pl, k):
    """Frame k of the separation: its progress and each group's target opening and distance."""
    w = 2.0 * _smoothstep_1((k + 1) / pl['N'])
    B = pl['B']
    e, d = ({}, {})
    for g, v in pl['grp'].items():
        dep = v['depth']
        unload = min(dep, 0.0) * (1.0 - min(w, 1.0))
        clear = (B + CLEAR_PAST_MM * 0.001) * min(w - 1.0, 1.0) if w > 1.0 else -np.inf
        e[g] = max(unload, clear, min(dep, B))
        d[g] = max(e[g] - dep, 0.0)
    return (w, e, d)


def _separation_root_fit(pl, d):
    """The wrist's back-off along the mean contact normal that the groups ask for this frame: the weighted
    least-squares separation projected on that normal, never negative."""
    n_m = pl['n_m']
    num = den = 0.0
    for g, v in pl['grp'].items():
        if v['in_band'] and v['W'] > 0:
            num += v['W'] * d[g] * float(np.dot(v['n'], n_m))
            den += v['W']
    s = max(num / den, 0.0) if den > 0 else 0.0
    why = 'least squares'
    pv = pl['grp'].get('palm')
    if pv is not None and pv['in_band'] and (float(np.linalg.norm(n_m)) > 0):
        c_ = float(np.dot(pv['n'], n_m))
        if c_ > 0.2 and s * c_ < d['palm']:
            s, why = (d['palm'] / c_, 'palm')
    return (s, why)


def _separation_ik(st, pl, go, e, d, s_ls, iters):
    """One separation frame as one least-squares solve over the finger joints (inside their opening range) and the
    wrist's back-off: each group's pad moves along its normal, not along the surface, no node goes deeper, and the joints and the
    twist about the bones change little."""
    hand = pl['hand']
    T = hand.T
    Fb, Lb, Hb = (T(x) for x in pl['box'])
    sgn_t = T(hand.sgn)
    h0_t = T(pl['h0'])
    hp_t = T(pl['h_prev'])
    bones_t = T(pl['bones'])
    n_t = T(pl['n_m'])
    digits = [g for g in GROUPS if g != 'palm' and g in pl['grp']]
    rows_all = sorted((j - 1 for g in digits for j in GROUPS[g]))
    idx_all, seg = ([], {})
    n0 = 0
    for g in list(pl['grp']):
        v = pl['grp'][g]
        parts = []
        if v['in_band'] and g != 'palm':
            parts.append(('patch', v['patch']))
        if len(v['near']):
            parts.append(('near', v['near']))
        for kind, ix in parts:
            seg[g, kind] = (n0, n0 + len(ix))
            idx_all.append(ix)
            n0 += len(ix)
    s_prev = float(pl['s_prev'])
    if not idx_all:
        return (pl['h_prev'].copy(), max(s_ls, s_prev), dict(evals=0))
    idx_t = torch.as_tensor(np.concatenate(idx_all))
    tgt, floor, ffloor = ({}, {}, {})
    for g, v in pl['grp'].items():
        if v['in_band'] and g != 'palm':
            tgt[g] = (T(v['c']), T(v['n']), float(d[g]))
        if len(v['near']):
            floor[g] = T(np.full(len(v['near']), e[g])) if v['in_band'] else T(v['near_floor'])
            ffloor[g] = T(np.full(len(v['near']), min(v['fdepth'], FIXED_MARGIN_MM * 0.001) - pl['fixed_tol']))
    cprev = torch.einsum('jdc,jc->jd', Fb, hp_t * sgn_t)
    cap = float(np.radians(pl['cap_deg']))
    lo_ = torch.maximum(Lb, cprev - cap)
    hi_ = torch.maximum(torch.minimum(Hb, cprev + cap), lo_ + 1e-06)
    t0_ = torch.clamp((cprev - lo_) / (hi_ - lo_), 0.001, 0.999)

    def qpose(u_):
        c_ = lo_ + (hi_ - lo_) * torch.sigmoid(u_)
        return torch.einsum('jdc,jd->jc', Fb, c_) * sgn_t

    delta = torch.log(t0_ / (1 - t0_)).detach().clone().requires_grad_(True)
    y0 = max((s_ls - s_prev) * 1000.0, 0.05)
    sv = T([y0 + np.log(-np.expm1(-y0))]).clone().requires_grad_(True)
    fp, ff = (pl['fpart'], pl['ffix'])
    stat = {}

    def objective():
        q = qpose(delta)
        s_mm = s_prev * 1000.0 + torch.nn.functional.softplus(sv[0])
        x = hand.at(go, pl['tr0'], q, idx_t) + s_mm * 0.001 * n_t
        loss = torch.zeros((), dtype=hand.dt)
        slide, short, ll_max, lf_max = (0.0, 0.0, 0.0, 0.0)
        for g in pl['grp']:
            if (g, 'patch') in seg:
                a, b = seg[g, 'patch']
                c_, n_, d_ = tgt[g]
                dc = (x[a:b].mean(0) - c_) * 1000.0
                dn = (dc * n_).sum()
                sl = ((dc - dn * n_) ** 2).sum()
                sh = torch.relu(d_ * 1000.0 - dn) ** 2
                loss = loss + sl + sh + 0.1 * torch.relu(dn - d_ * 1000.0) ** 2
                slide, short = (max(slide, float(sl)), max(short, float(sh)))
            if (g, 'near') in seg:
                a, b = seg[g, 'near']
                dx, _ = fp(x[a:b])
                ll = ((torch.relu(floor[g] - dx) * 1000.0) ** 2).sum()
                loss = loss + ll
                ll_max = max(ll_max, float(ll))
                if ff is not None and pl['fixed_on']:
                    lf = ((torch.relu(ffloor[g] - ff(x[a:b])) * 1000.0) ** 2).sum()
                    loss = loss + lf
                    lf_max = max(lf_max, float(lf))
        dd = torch.rad2deg(q - h0_t)
        twist = (dd * bones_t).sum(-1)
        dp_ = torch.rad2deg(q - hp_t)
        loss = (
            loss
            + 0.002 * (dd[rows_all] ** 2).sum()
            + 0.05 * (twist[rows_all] ** 2).sum()
            + ANCHOR * (s_mm - s_ls * 1000.0) ** 2
            + SMOOTH * (dp_[rows_all] ** 2).sum()
        )
        stat.update(
            slide_sq_mm2=round(slide, 4),
            short_sq_mm2=round(short, 4),
            floor_sq_mm2=round(ll_max, 4),
            fixed_sq_mm2=round(lf_max, 4),
            loss=round(float(loss), 4),
        )
        return loss

    nthr = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        opt = torch.optim.LBFGS(
            [delta, sv],
            lr=1.0,
            max_iter=int(iters),
            tolerance_grad=1e-07,
            tolerance_change=1e-07,
            history_size=20,
            line_search_fn='strong_wolfe',
        )

        def closure():
            opt.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        opt.step(closure)
        n_ev = int(opt.state[opt._params[0]].get('func_evals', 0))
        with torch.no_grad():
            objective()
            hp = qpose(delta).numpy().copy()
            s_out = s_prev + float(torch.nn.functional.softplus(sv[0])) * 0.001
    finally:
        torch.set_num_threads(nthr)
    return (hp, s_out, dict(stat, evals=n_ev))


def separation_step(st, pl, f, palm_T_world=None, palm_ahead_T_world=None):
    """One separation frame: its plan evaluated with the contact law and recorded; returns (answer, all groups clear)."""
    tic = time.perf_counter()
    Rot, is_r, J0 = (st.Rot, st.is_r, st.J0)
    k = f - pl['f_start']
    P = np.asarray(st.Wt[min(f, len(st.Wt) - 1)] if palm_T_world is None else palm_T_world, float)
    theta = st._release_part_advance()
    pose_p = st.joint.pose(theta)
    if abs(float(theta) - pl['theta0']) > 1e-09:
        pl['pose_p'] = pose_p
        pl['fpart'] = _part_field(st, pl['tk'], pose_p, pl['hand'])
    w, e, d = _separation_targets(pl, k)
    s_ls, why = _separation_root_fit(pl, d)
    go = pl['go0']
    hp, s_, iinfo = _separation_ik(st, pl, go, e, d, s_ls, 100)
    t_ = s_ * pl['n_m']
    tr = pl['tr0'] + t_
    rinfo = dict(s_mm=round(s_ * 1000.0, 3), s_ls_mm=round(s_ls * 1000.0, 3), why=why)
    pl['h_prev'], pl['t_prev'], pl['s_prev'] = (hp.copy(), np.asarray(t_, float).copy(), float(s_))
    tk = pl['tk']
    ev = tk.evaluate(dict(global_orient=go, hand_pose=hp.reshape(-1), transl=tr), part_pose=pose_p)
    hand = pl['hand']
    with torch.no_grad():
        Xk = hand.at(go, tr, hp, torch.arange(hand.m.n_skin)).numpy()
        dk = pl['fpart'](hand.T(Xk))[0].numpy()
    gmin, pn, ptan = ({}, {}, {})
    for g, v in pl['grp'].items():
        sel = pl['gof'] == v['gi']
        gmin[g] = float(dk[sel].min())
        if v['in_band']:
            dc = Xk[v['patch']].mean(0) - v['c']
            pn[g] = round(float(np.dot(dc, v['n'])) * 1000.0, 2)
            ptan[g] = round(float(np.linalg.norm(dc - np.dot(dc, v['n']) * v['n'])) * 1000.0, 2)
    Xr = np.asarray(ev['mano_vertices_rigid'], float)
    gv = st._digit_vertex_groups()
    R_p, t_p = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
    dm_ = st._part_sdf_np((Xr - t_p) @ R_p)
    dg = {g: float(dm_[ix].min()) for g, ix in gv.items() if len(ix)}
    fx_min = float(st._fixed_sdf(Xr).min()) if st.fixed is not None else None
    B = pl['B']
    clear = bool(min(gmin.values()) >= B - 1e-06 and min(dg.values()) >= B - 1e-06)
    bad = [g for g, x_ in dg.items() if x_ < -0.001]
    sp = dict(global_orient=np.asarray(go, float), hand_pose=hp.reshape(-1), transl=np.asarray(tr, float))
    if st.release_part == 'free':
        st._release_part_moment(tk, ev)
    Pp = np.asarray(pl['P0r'], float).copy()
    Pp[:3, 3] = Pp[:3, 3] + t_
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
    nf = dict(
        k=int(k),
        w=round(float(w), 4),
        root=rinfo,
        t_mm=[round(float(x) * 1000.0, 3) for x in t_],
        e_mm={g: round(x_ * 1000.0, 2) for g, x_ in e.items()},
        d_mm={g: round(x_ * 1000.0, 2) for g, x_ in d.items() if pl['grp'][g]['in_band']},
        skin_min_mm={g: round(x_ * 1000.0, 2) for g, x_ in gmin.items()},
        patch_normal_mm=pn,
        patch_along_mm=ptan,
        ik=iinfo,
        clear=clear,
    )
    if k == 0:
        nf['start'] = pl.get('info')
    esc = dict(
        s_mm=round(float(np.linalg.norm(t_)) * 1000.0, 1),
        body_mm=round(float(np.linalg.norm(off_t)) * 1000.0, 1),
        k_eff=int(k),
        lev={},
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
        normal_first=nf,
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
        wrist_point=root_position(sp['transl'], is_r, J0),
    )
    st.rows.append((row, out_f))
    st.last_f = f
    pl['frames'].append(
        dict(
            f=int(f),
            k=int(k),
            w=round(float(w), 3),
            s_mm=rinfo['s_mm'],
            skin_min_mm=nf['skin_min_mm'],
            mano_min_mm={g: round(x_ * 1000.0, 2) for g, x_ in dg.items()},
            patch_normal_mm=pn,
            patch_along_mm=ptan,
            force_n={g: round(float(v.get('force_n') or 0.0), 3) for g, v in ev['groups'].items()},
            clear=clear,
            ik_iters=iinfo.get('iters'),
            seconds=round(row['seconds'], 2),
        )
    )
    if st.verbose:
        fs = {g: round(float(v.get('force_n') or 0.0), 2) for g, v in ev['groups'].items() if (v.get('force_n') or 0.0) > 0.005}
        print(
            f"f {f} (release {k}, normal-first): w {w:.2f}, root {rinfo['s_mm']} mm along n, skin min { {g: round(x_ * 1000.0, 1) for g, x_ in gmin.items() if x_ < 0.02} } mm, patch normal {pn} along {ptan} mm, forces {fs}, clear {clear}, ik {iinfo} | {row['seconds']:.1f} s",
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
    return (out, clear)


def _shifted_release(self, nf, fn):
    """A release step whose window starts where the separation ended, the window's end kept."""
    m1_, rf_ = (self.m1, self.release_frames)
    self.m1 = int(nf['m1_plan'])
    self.release_frames = int(nf['m1'] + nf['rf'] - nf['m1_plan'])
    try:
        return fn()
    finally:
        self.m1, self.release_frames = (m1_, rf_)
