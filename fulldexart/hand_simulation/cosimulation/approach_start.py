"""Where the approach starts: outside the part, and early enough that the body's own path stays clear.

resolve_start moves the hand's start by the least translation that clears every skin and bone node of the part;
project_realised repeats it for the palm the body actually brings; widen_approach_window starts the window earlier when the
body's path enters the part before the fingers close.
"""

import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation import approach_planner


def _smoothstep(x):
    """Smooth step from 0 to 1 (zero slope at both ends)."""
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _fib(n):
    """n unit directions spread over the sphere (Fibonacci)."""
    i = np.arange(n, dtype=np.float64) + 0.5
    ph = np.arccos(1.0 - 2.0 * i / n)
    th = np.pi * 3.23606797749979 * i
    return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)


def _cone(u, n, half_rad):
    """n unit directions inside the cone of half-angle half_rad about u, and u itself."""
    u = np.asarray(u, float) / max(float(np.linalg.norm(u)), 1e-12)
    i = np.arange(n, dtype=np.float64) + 0.5
    cz = 1.0 - (1.0 - np.cos(half_rad)) * i / n
    sz = np.sqrt(np.maximum(1.0 - cz * cz, 0.0))
    th = np.pi * 3.23606797749979 * i
    loc = np.stack([np.cos(th) * sz, np.sin(th) * sz, cz], 1)
    a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return np.concatenate([u[None], loc[:, :1] * e1 + loc[:, 1:2] * e2 + loc[:, 2:3] * u], 0)


def _points_at(pl, comps, Rc, pc):
    """The hand's skin and bone nodes posed with finger components comps at the root (Rc, pc), in world coordinates."""
    t = pl.t
    XS, WS, rig, XB, JB = pl._nodes()
    with torch.no_grad():
        Rrel_f, _ = pl._rel(t(comps))
        Rr0, rt0 = pl._root_model(t(np.asarray(Rc, float)), t(np.asarray(pc, float)))
        Rrel = torch.cat([Rr0[None], Rrel_f], 0)
        Rw, Tw = pl._fk(Rrel, rt0)
        xs, xb = pl._points(Rw, Tw, XS, WS, rig, XB, JB)
        cw = Tw[0]
        return (pl._to_caller(xs, cw), pl._to_caller(xb, cw))


def _tight_links(pl, ctx, dS, dB):
    """The least clearance per hand link (mm), for the report."""
    lab = np.asarray(ctx['skin_label'])
    jb = np.asarray(ctx['bone_joint'])
    dS, dB = (dS.detach().cpu().numpy(), dB.detach().cpu().numpy())
    ls = {approach_planner.LINK_NAMES[j]: round(float(dS[lab == j].min()), 2) for j in range(16) if (lab == j).any()}
    lb = {approach_planner.LINK_NAMES[j]: round(float(dB[jb == j].min()), 2) for j in range(16) if (jb == j).any()}
    return (ls, lb)


def _start_shift_search(pl, ctx, xs, xb, pR, pt, frame, field_src, t0):
    """The least translation of the start that clears every node of the part by the planner's margins: the
    shortest over sampled directions, then refined. Returns (translation or None, record)."""
    t = pl.t
    pR, pt = (t(np.asarray(pR, float)), t(np.asarray(pt, float)))
    mS, mB = (float(ctx['margin_skin_mm']), float(ctx['margin_bone_mm']))
    with torch.no_grad():
        dS = pl._fields(xs, pR, pt) * 1000.0
        dB = pl._fields(xb, pR, pt) * 1000.0
        s0, b0 = (float(dS.min()), float(dB.min()))
        ls0, lb0 = _tight_links(pl, ctx, dS, dB)
        info = dict(
            on=True,
            frame=int(frame),
            margin_skin_mm=mS,
            margin_bone_mm=mB,
            skin_min_mm=round(s0, 2),
            bone_min_mm=round(b0, 2),
            skin_links_mm={k: v for k, v in ls0.items() if v < mS + 5.0},
            bone_links_mm={k: v for k, v in lb0.items() if v < mB + 5.0},
            field=field_src,
            fixed_field=ctx.get('fixed_field') is not None,
            applied=False,
        )
        if s0 >= mS and b0 >= mB:
            info.update(why='clear', seconds=round(time.perf_counter() - t0, 2))
            return (None, info)
        keepS = dS < mS + 60.0 + 1.0
        keepB = dB < mB + 60.0 + 1.0
        X = torch.cat([xs[keepS], xb[keepB]], 0)
        thr = torch.cat(
            [
                torch.full((int(keepS.sum()),), mS, device=X.device, dtype=X.dtype),
                torch.full((int(keepB.sum()),), mB, device=X.device, dtype=X.dtype),
            ]
        )

        def trace(U):
            U_ = t(U)
            N = len(U)
            s = torch.zeros(N, device=X.device, dtype=X.dtype)
            done = torch.zeros(N, dtype=torch.bool, device=X.device)
            vbest = torch.full((N,), float('inf'), device=X.device, dtype=X.dtype)
            sbest = torch.zeros(N, device=X.device, dtype=X.dtype)
            chunk = max(1, int(1000000 // max(len(X), 1)))
            for _ in range(602):
                act = ~done & (s <= 60.0)
                if not bool(act.any()):
                    break
                idx = torch.nonzero(act).flatten()
                v = torch.empty(len(idx), device=X.device, dtype=X.dtype)
                for c0 in range(0, len(idx), chunk):
                    ii = idx[c0 : c0 + chunk]
                    P = X[None] + s[ii, None, None] * 0.001 * U_[ii, None, :]
                    d = pl._fields(P, pR, pt) * 1000.0
                    v[c0 : c0 + len(ii)] = (thr[None] - d).amax(1)
                better = v < vbest[idx]
                vbest[idx] = torch.where(better, v, vbest[idx])
                sbest[idx] = torch.where(better, s[idx], sbest[idx])
                ok = v <= 0
                done[idx[ok]] = True
                s[idx[~ok]] = s[idx[~ok]] + torch.clamp(v[~ok], min=0.1)
            return (
                torch.where(done, s, torch.full_like(s, float('inf'))).cpu().numpy(),
                vbest.cpu().numpy(),
                sbest.cpu().numpy(),
            )

        U1 = _fib(256)
        s1, v1, sb1 = trace(U1)
        i1 = int(np.argmin(s1))
        found = np.isfinite(s1[i1])
        if found:
            half = 2.0 * np.sqrt(4.0 * np.pi / 256)
            U2 = _cone(U1[i1], 128, half)
            s2, v2, sb2 = trace(U2)
            i2 = int(np.argmin(s2))
            u, smm = (U2[i2], float(s2[i2])) if s2[i2] < s1[i1] else (U1[i1], float(s1[i1]))
        info.update(
            search=dict(
                dirs=256,
                refine=128 if found else 0,
                max_mm=60.0,
                step_mm=0.1,
                nodes=int(len(X)),
                coarse_best_mm=round(float(s1[i1]), 2) if found else None,
                coarse_clear_dirs=int(np.isfinite(s1).sum()),
            )
        )
        if not found:
            j = int(np.argmin(v1))
            info.update(
                why='no direction clears within the cap: not applied (unresolved)',
                best_shortfall_mm=round(float(v1[j]), 2),
                best_dir=[round(float(x), 4) for x in U1[j]],
                best_at_mm=round(float(sb1[j]), 2),
                seconds=round(time.perf_counter() - t0, 2),
            )
            return (None, info)
        smm = smm + 0.05
        tstar = u * smm * 0.001
        Tt = t(tstar)
        dS1 = pl._fields(xs + Tt, pR, pt) * 1000.0
        dB1 = pl._fields(xb + Tt, pR, pt) * 1000.0
        info.update(
            applied=True,
            moved_mm=round(smm, 2),
            dir=[round(float(x), 4) for x in u],
            t_mm=[round(float(x) * 1000.0, 2) for x in tstar],
            skin_min_after_mm=round(float(dS1.min()), 2),
            bone_min_after_mm=round(float(dB1.min()), 2),
            seconds=round(time.perf_counter() - t0, 2),
        )
        return (tstar, info)


def _start_shift_planner(self, PB):
    """The approach planner's model and fields for this start, made once."""
    ctx = self._approach_context__base(PB)
    if int(self.fa) > 0:
        ctx = dict(ctx, fixed_field=None)
    pl = approach_planner.ApproachPlanner(ctx, device='cuda' if torch.cuda.is_available() else 'cpu', verbose=False)
    self._start_depen_planner, self._start_depen_context = (pl, ctx)
    return (pl, ctx)


def resolve_start(self, PB):
    """The start moved out of the part for the body's planned palms; returns (translation or None, record)."""
    t0 = time.perf_counter()
    pl, ctx = _start_shift_planner(self, PB)
    xs, xb = _points_at(pl, pl._comps_of(ctx['h0']), np.asarray(ctx['root_R'])[2], np.asarray(ctx['root_p'])[2])
    pR, pt = ctx['part_poses'][0]
    t_, info = _start_shift_search(pl, ctx, xs, xb, pR, pt, self.fa, getattr(self, 'sdf_app_src', None), t0)
    if t_ is None and info.get('why') == 'clear':
        info['why'] = 'start clear'
    if t_ is not None:
        info['blend'] = dict(kind='smoothstep over the window', frames=int(len(PB)))
    return (t_, info)


def project_realised(self, f, P, palm_ref):
    """The start moved out of the part for the palm the body brings on the approach's first frame."""
    t0 = time.perf_counter()
    pl, ctx = (getattr(self, '_start_depen_planner', None), getattr(self, '_start_depen_context', None))
    if pl is None:
        if self.P0 is None:
            ref = self.Wt[self.m0] if palm_ref is None else palm_ref
            self.P0 = np.asarray(ref, float).copy()
            self.P0inv = np.linalg.inv(self.P0)
        pl, ctx = _start_shift_planner(self, [np.asarray(self.Wt[g], float) for g in range(self.fa, self.m0)])
    go_b, tr_b = self._root_at(f, P)
    plan = getattr(self, '_approach_plan', None)
    hp = plan['hp'][f] if isinstance(plan, dict) and f in plan.get('hp', {}) else self.app_hp_start
    xs, xb = _points_at(
        pl,
        pl._comps_of(np.asarray(hp, float).reshape(15, 3)),
        Rot.from_rotvec(np.asarray(go_b, float)).as_matrix(),
        np.asarray(tr_b, float) + np.asarray(self.J0m, float),
    )
    pR, pt = self.joint.pose(float(self.theta_presc[min(f, len(self.theta_presc) - 1)]))
    t2, info = _start_shift_search(pl, ctx, xs, xb, pR, pt, f, getattr(self, 'sdf_app_src', None), t0)
    pp = getattr(self, '_approach_plan', None)
    if isinstance(pp, dict) and f in pp.get('palms', {}):
        info['realised_vs_planned_palm_mm'] = round(
            float(np.linalg.norm(np.asarray(P, float)[:3, 3] - np.asarray(pp['palms'][f], float)[:3, 3])) * 1000.0, 2
        )
    return (t2, info)


def _body_clearance_reader(st):
    """The body's own hand's least clearance to the part per frame (mm)."""
    ST = st.ST
    b = st.call['b']
    tk = ST.Tracker(sdf=st.sdf, is_rhand=st.is_r, scale=st.scale, mu=st.mu)
    P0w = np.asarray(st.Wt[min(st.m0, len(st.Wt) - 1)], float)
    P0wi = np.linalg.inv(P0w)
    hm = np.asarray(ST._mano().m0['hands_mean'], float).reshape(15, 3)
    hm = hm if st.is_r else hm * [1.0, -1.0, -1.0]
    J0m = st.J0 if st.is_r else np.array([-1.0, 1.0, 1.0]) * st.J0
    fld = st.sdf_app if not isinstance(st.sdf_app, tuple) else ST._grid(st.sdf_app[0], st.sdf_app[1], st.sdf_app[2])
    PV, PF = (np.asarray(st.PV, float), np.asarray(st.PF))
    kd = cKDTree(np.concatenate([PV, PV[PF].mean(1)]) if len(PF) else PV)
    gs = [fld.fine, fld.far] if hasattr(fld, 'fine') and hasattr(fld, 'far') else [fld]
    boxes = [
        (
            np.asarray(g.origin, float) + 0.5 * float(g.spacing),
            np.asarray(g.origin, float) + float(g.spacing) * (np.array(np.asarray(g.values).shape, float) - 1.5),
        )
        for g in gs
    ]

    def clear_at(f):
        f = int(np.clip(f, 0, len(st.Wt) - 1))
        D = np.asarray(st.Wt[f], float) @ P0wi
        Rr = D[:3, :3] @ st.R0
        pr = D[:3, :3] @ st.p0 + D[:3, 3]
        hp = np.asarray(b['hand_pose_smplx'][min(f, len(b['hand_pose_smplx']) - 1)], float).reshape(15, 3) + hm
        _, cw, xs = tk._pose(dict(global_orient=Rot.from_matrix(Rr).as_rotvec(), hand_pose=hp.reshape(-1), transl=pr - J0m))
        xc = tk._to_c(xs[tk.usable], cw)
        pp = st.joint.pose(float(st.theta_presc[min(f, len(st.theta_presc) - 1)]))
        q = (xc - np.asarray(pp[1], float)) @ np.asarray(pp[0], float)
        d = np.asarray(fld.query(q)[0], float).copy()
        inb = np.zeros(len(q), bool)
        for lo, hi in boxes:
            inb |= np.all((q >= lo) & (q <= hi), axis=1)
        if (~inb).any():
            d[~inb] = kd.query(q[~inb])[0]
        return float(np.min(d)) * 1000.0

    return clear_at


def widen_approach_window(st):
    """The approach window started earlier where the body's path enters the part before the fingers close."""
    t0 = time.perf_counter()
    info = dict(on=True, fa_before=int(st.fa), m0=int(st.m0), changed=False)
    if not (st.approach_frames > 0 and st.fa < st.m0 and ('hand_pose_smplx' in st.call['b'])):
        info.update(why='no planned approach window (or no body fingers)')
        return info
    f_lo = max(int(st.m0) - int(float(st.m0)), 0)
    clear_at = _body_clearance_reader(st)
    scan = {f: round(clear_at(f), 2) for f in range(int(st.fa), max(int(st.m0) - 8, int(st.fa)))}
    hit = [f for f, c in scan.items() if c < 1.0]
    info.update(scan_mm=scan, margin_skin_mm=1.0, closing_from=int(st.m0) - 8, lead=8)
    if not hit:
        info.update(why="the body's path stays clear before the closing phase", seconds=round(time.perf_counter() - t0, 2))
        return info
    f_hit = min(hit)
    fa = max(f_hit - 8, f_lo)
    c = clear_at(fa)
    while fa > f_lo and c < 20.0:
        fa -= 1
        c = clear_at(fa)
    info.update(first_body_hit=int(f_hit), body_hit_mm=scan[f_hit], start_clear_mm=round(c, 2))
    if fa >= st.fa:
        info.update(why='no earlier start available', seconds=round(time.perf_counter() - t0, 2))
        return info
    ST = st.ST
    hm = np.asarray(ST._mano().m0['hands_mean'], float).reshape(15, 3)
    hm = hm if st.is_r else hm * [1.0, -1.0, -1.0]
    hpa = np.asarray(st.call['b']['hand_pose_smplx'][fa], float).reshape(15, 3) + hm
    st.fa = int(fa)
    st.app_hp_start = np.asarray(hpa, float).reshape(-1)
    st.hp_cur = st.app_hp_start.copy()
    if isinstance(getattr(st, 'app_window', None), dict):
        st.app_window['frames'] = int(st.m0 - st.fa)
    info.update(changed=True, fa_after=int(fa), seconds=round(time.perf_counter() - t0, 2))
    return info
