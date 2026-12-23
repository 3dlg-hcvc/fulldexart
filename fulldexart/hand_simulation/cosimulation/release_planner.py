"""The release as one trajectory of the whole hand: the hand breaks its contacts and rejoins the body.

The trajectory starts in the realised grip and ends on the body's hand with its fingers relaxed, both with matching velocity; the
frame where it joins the body is chosen among several. A digit (or the palm) may never press deeper than it has already come
out, so contacts only open; each digit moves toward the relaxed hand on a monotone schedule; the wrist's speed, acceleration
and turn rate stay within the range of people's releases. ReleasePlanner optimises it with the approach planner's hand model and
fields.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation.approach_planner import ApproachPlanner, rodrigues
from fulldexart.hand_simulation.deformable_hand import obstacles


def basis(K, n):
    """Smooth functions on frames 0 .. K that are zero, with zero slope, at both ends (each scaled to peak 1)."""
    x = np.arange(K + 1) / K
    P = np.stack([x**2 * (1 - x) ** 2 * np.polynomial.legendre.legval(2 * x - 1, np.eye(n)[j]) for j in range(n)], 1)
    Q, _ = np.linalg.qr(P[1:K])
    B = np.zeros((K + 1, n))
    B[1:K] = Q
    return B / np.maximum(np.abs(B).max(0, keepdims=True), 1e-09)


def hermite(p0, v0, p1, v1, K):
    t = (np.arange(K + 1) / K)[:, None]
    return (2 * t**3 - 3 * t**2 + 1) * p0 + (t**3 - 2 * t**2 + t) * K * v0 + (-2 * t**3 + 3 * t**2) * p1 + (t**3 - t**2) * K * v1


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def jr_inv(xi):
    th = float(np.linalg.norm(xi))
    S = skew(xi)
    if th < 1e-06:
        return np.eye(3) + 0.5 * S
    return np.eye(3) + 0.5 * S + (1.0 / th**2 - (1 + math.cos(th)) / (2 * th * math.sin(th))) * (S @ S)


class ReleasePlanner(ApproachPlanner):
    """Plans one release. ctx adds to the approach planner's geometry the frames from the grip (f0) to the join, the
    hand's state before and after, the body's hand at the join, the digits of every joint and the start candidates. reach limits the
    wrist's distance from the shoulder, body_turn lets the hand's turn follow the body's."""

    def __init__(self, ctx, reach=None, body_turn=False, **kw):
        super().__init__(ctx, **kw)
        self.reach, self.body_turn = (reach, bool(body_turn))

    def _reach_for(self, K):
        r = self.reach
        n = len(r['S_all'])
        idx = np.clip(np.arange(int(r['f0']), int(r['f0']) + int(K) + 1), 0, n - 1)
        thr = np.maximum(float(r['frac']) * float(r['L']), np.asarray(r['dbody'], float)[idx]) * 1000.0
        return dict(S=np.asarray(r['S_all'], float)[idx], thr=thr, v=np.asarray(r['v'], float))

    def _fixed_field2_query(self, xc):
        fx = self.ctx.get('fixed_field2')
        if fx is None:
            return None
        if not hasattr(self, '_fixed_field2'):
            o, sp_, V = fx
            self._fixed_field2 = obstacles.GridSDF(np.asarray(o, float), float(sp_), np.asarray(V, float))
            self._fixed_field2_lo = self.t(np.asarray(o, float) + 1e-06)
            self._fixed_field2_hi = self.t(np.asarray(o, float) + float(sp_) * (np.array(np.asarray(V).shape) - 1) - 1e-06)
        xf = xc.reshape(-1, 3)
        inb = ((xf >= self._fixed_field2_lo) & (xf <= self._fixed_field2_hi)).all(-1)
        d = self._fixed_field2.distance_t(xf)
        return torch.where(inb, d, torch.ones_like(d)).reshape(xc.shape[:-1])

    def _fixed_only(self, xc):
        d = super()._fixed_only(xc)
        d2 = self._fixed_field2_query(xc)
        return d if d2 is None else torch.minimum(d, d2)

    def _fields(self, xc, part_R, part_t):
        d = super()._fields(xc, part_R, part_t)
        d2 = self._fixed_field2_query(xc)
        return d if d2 is None else torch.minimum(d, d2)

    def clearance(self, X, part_pose):
        with torch.no_grad():
            pR, pT = (self.t(part_pose[0]), self.t(part_pose[1]))
            return (
                (self._fields(self.t(X), pR[None].expand(len(X), -1, -1), pT[None].expand(len(X), -1)) * 1000.0)
                .amin(-1)
                .cpu()
                .numpy()
            )

    def clearance_at(self, R, p, h, part_pose):
        """The least distance (mm) of the hand's skin to the part and the fixed parts at the given states."""
        XS, WS, rig, XB, JB = self._nodes(self.skin_idx, self.bone_idx)
        with torch.no_grad():
            Rf, _ = self._rel(self.t(self._comps_of(h)))
            Rr0, rt0 = self._root_model(self.t(np.asarray(R, float)), self.t(np.asarray(p, float)))
            Rw, Tw = self._fk(torch.cat([Rr0[..., None, :, :], Rf[None].expand(len(R), -1, -1, -1)], -3), rt0)
            xs, _ = self._points(Rw, Tw, XS, WS, rig, XB[:1] * 0, JB[:1])
            X = self._to_caller(xs, Tw[..., 0, :])
            pR, pT = (self.t(part_pose[0]), self.t(part_pose[1]))
            return (self._fields(X, pR[None].expand(len(X), -1, -1), pT[None].expand(len(X), -1)) * 1000.0).amin(-1).cpu().numpy()

    def base_path(self):
        """A candidate's base path from the grip to the join, with the fingers' opening schedule."""
        c = self.ctx
        K = int(c['K'])
        p0, p1 = (np.asarray(c['p0'], float), np.asarray(c['p1'], float))
        v0 = p0 - np.asarray(c['p_pre'][1], float)
        v1 = np.asarray(c['p_post'][0], float) - p1
        P = hermite(p0, v0, p1, v1, K)
        R0, R1 = (Rot.from_matrix(np.asarray(c['R0'], float)), Rot.from_matrix(np.asarray(c['R1'], float)))
        xi = (R0.inv() * R1).as_rotvec()
        self.turn_info = None
        Rbody = c.get('R_body')
        if self.body_turn and Rbody is not None and (len(Rbody) == K + 1):
            Rq = Rot.from_matrix(np.asarray(Rbody, float))
            prev = np.zeros(3)
            for k in range(1, K + 1):
                r = (Rq[0].inv() * Rq[k]).as_rotvec()
                th = float(np.linalg.norm(r))
                if th > 1e-09:
                    r = min(
                        ((th + 2 * math.pi * n) * r / th for n in (-1, 0, 1)), key=lambda q_: float(np.linalg.norm(q_ - prev))
                    )
                prev = r
            rho_b = (R0.inv() * Rq[0]).apply(prev)
            th = float(np.linalg.norm(xi))
            short = xi.copy()
            if th > 1e-09:
                xi = min(((th + 2 * math.pi * n) * xi / th for n in (-1, 0, 1)), key=lambda q_: float(np.linalg.norm(q_ - rho_b)))
            self.turn_info = dict(
                shortest_deg=round(math.degrees(th), 1),
                body_turn_deg=round(math.degrees(float(np.linalg.norm(rho_b))), 1),
                taken_deg=round(math.degrees(float(np.linalg.norm(xi))), 1),
                body_way=bool(float(np.linalg.norm(xi - short)) > 1e-06),
            )
        w0 = R0.inv().apply((R0 * Rot.from_matrix(np.asarray(c['R_pre'][1], float)).inv()).as_rotvec())
        w1 = jr_inv(xi) @ R1.inv().apply((Rot.from_matrix(np.asarray(c['R_post'][0], float)) * R1.inv()).as_rotvec())
        rho = hermite(np.zeros(3), w0, xi, w1, K)
        Rb = (R0 * Rot.from_rotvec(rho)).as_matrix()
        return (Rb, P)

    def window_motion(self, res, tail_R, tail_p, tail_h):
        """The motion measure over the whole release window, the plan and then the body's ride to its end."""
        c = self.ctx
        XS, WS, rig, XB, JB = self._nodes(self.skin_idx, self.bone_idx)
        sub = torch.as_tensor(np.linspace(0, XS.shape[0] - 1, min(160, XS.shape[0])).astype(int), device=self.dev)
        Rall = np.concatenate([np.stack(c['R_pre']), np.asarray(res['root_R'], float), np.stack(tail_R)])
        pall = np.concatenate([np.stack(c['p_pre']), np.asarray(res['root_p'], float), np.stack(tail_p)])
        cm = np.concatenate(
            [
                np.stack([self._comps_of(h) for h in c['h_pre']]),
                np.asarray(res['comps'], float),
                np.stack([self._comps_of(h) for h in tail_h]),
            ]
        )
        with torch.no_grad():
            Rf, _ = self._rel(self.t(cm))
            Rr0, rt0 = self._root_model(self.t(Rall), self.t(pall))
            Rw, Tw = self._fk(torch.cat([Rr0[..., None, :, :], Rf], -3), rt0)
            xs, _ = self._points(Rw, Tw, XS[sub], WS[sub], rig[sub], XB[:1] * 0, JB[:1])
            X = self._to_caller(xs, Tw[..., 0, :]) * 1000.0
            return float(((X[2:] - 2 * X[1:-1] + X[:-2]) ** 2).sum(-1).mean(-1).sum())

    def plan_release(self, iters=800, budget_s=120.0, w_col_max=1000.0):
        """The plan: the start candidates optimised with the contact, monotonicity and rate rules; the
        cheapest one that meets them is chosen, else the one with the least excess."""
        c, dev, t = (self.ctx, self.dev, self.t)
        T0 = time.perf_counter()
        K = int(c['K'])
        Rb_np, Pb_np = self.base_path()
        Rb, Pb = (t(Rb_np), t(Pb_np))
        comp0, comp1 = (self._comps_of(c['h0']), self._comps_of(c['h1']))
        comp_pre = np.stack([self._comps_of(h) for h in c['h_pre']])
        dig = np.asarray(c['digit_of_joint'], int)
        nD = int(c['n_digits'])
        n_b = int(np.clip(round(2.0 * (K / 30.0) * float(c['band_hz'])), 2, max(K - 3, 2)))
        Bm = t(basis(K, n_b))
        Bs = t(basis(K, n_b))[:K]
        inits = c['inits']
        Bn = len(inits)
        Bnp = basis(K, n_b)
        pinv = np.linalg.pinv(Bnp[1:K])
        Cp0 = np.zeros((Bn, n_b, 3))
        Cr0 = np.zeros((Bn, n_b, 3))
        prof = np.zeros((Bn, K))
        x = (np.arange(K) + 0.5) / K
        for b, (name, Ti, Ri, op) in enumerate(inits):
            if Ti is not None:
                Cp0[b] = pinv @ np.asarray(Ti, float)[1:K]
            if Ri is not None:
                Cr0[b] = pinv @ np.asarray(Ri, float)[1:K]
            prof[b] = np.log(
                np.maximum(
                    1.0 if op == 'even' else 6 * np.clip((x - 0.25) / 0.75, 0, 1) * (1 - np.clip((x - 0.25) / 0.75, 0, 1)), 0.01
                )
                * np.ones(K)
            )
        Cp = t(Cp0).requires_grad_(True)
        Cr = t(Cr0).requires_grad_(True)
        Cd = t(np.zeros((Bn, n_b, nD))).requires_grad_(True)
        prof_t = t(prof)
        comp0_t, dcomp_t = (t(comp0), t(comp1 - comp0))
        dig_t = torch.as_tensor(dig, device=dev)
        XS, WS, rig, XB, JB = self._nodes(self.skin_idx, self.bone_idx)
        nS = XS.shape[0]
        sub = torch.as_tensor(np.linspace(0, nS - 1, min(160, nS)).astype(int), device=dev)
        XSm, WSm, rigm = (XS[sub], WS[sub], rig[sub])
        z_b = XB[:1] * 0
        j_b = JB[:1]
        pR = t(np.stack([np.asarray(p[0], float) for p in c['part_poses']]))
        pT = t(np.stack([np.asarray(p[1], float) for p in c['part_poses']]))
        mS, mB = (float(c['margin_skin_mm']), float(c['margin_bone_mm']))

        def states(Rv, pv, comps):
            Rrel_f, _ = self._rel(comps)
            Rr0, rt0 = self._root_model(Rv, pv)
            Rrel = torch.cat([Rr0[..., None, :, :], Rrel_f], -3)
            return self._fk(Rrel, rt0)

        def caller(Rw, Tw, Xs_, Ws_, rg_, Xb_, Jb_):
            xs, xb = self._points(Rw, Tw, Xs_, Ws_, rg_, Xb_, Jb_)
            cw = Tw[..., 0, :]
            return (self._to_caller(xs, cw), self._to_caller(xb, cw))

        Rpre, ppre = (t(np.stack(c['R_pre'])), t(np.stack(c['p_pre'])))
        Rpost, ppost = (t(np.stack(c['R_post'])), t(np.stack(c['p_post'])))
        cpre, cpost = (t(comp_pre), t(np.stack([comp1, comp1])))
        with torch.no_grad():
            Rw_, Tw_ = states(Rpre, ppre, cpre)
            xpre, _ = caller(Rw_, Tw_, XSm, WSm, rigm, z_b, j_b)
            Rw_, Tw_ = states(Rpost, ppost, cpost)
            xpost, _ = caller(Rw_, Tw_, XSm, WSm, rigm, z_b, j_b)
        with torch.no_grad():
            Rw_, Tw_ = states(t(np.asarray(c['R0'], float))[None], t(np.asarray(c['p0'], float))[None], t(comp0)[None])
            x0s, x0b = caller(Rw_, Tw_, XS, WS, rig, XB, JB)
            d0 = [
                self._part_only(x0s, pR[:1], pT[:1])[0] * 1000.0,
                self._fixed_only(x0s)[0] * 1000.0,
                self._part_only(x0b, pR[:1], pT[:1])[0] * 1000.0,
                self._fixed_only(x0b)[0] * 1000.0,
            ]
        rb_ = None if self.reach is None else self._reach_for(K)
        if rb_ is not None:
            rb_S, rb_thr, rb_v = (t(rb_['S']), t(rb_['thr']), t(rb_['v']))
        opt = torch.optim.Adam([Cp, Cr, Cd], lr=1.0)
        lim_v, lim_a, lim_w = (c.get('rate_v_mm'), c.get('rate_a_mm'), c.get('rate_w_deg'))
        tol_f = float(c.get('resolution_mm', 2.0))
        gmap = np.full(16, nD)
        gmap[1:] = dig
        gS = torch.as_tensor(gmap[np.asarray(c['skin_label'])[self.skin_idx]], device=dev)
        gB = torch.as_tensor(gmap[np.asarray(c['bone_joint'])[self.bone_idx]], device=dev)

        def deepest(d, gid):
            idx = gid.expand_as(d)
            return torch.full(d.shape[:-1] + (nD + 1,), 1000000000.0, device=dev, dtype=d.dtype).scatter_reduce(
                -1, idx, d, reduce='amin'
            )

        # Distances at the initial grip are fixed for the whole window.
        start_depth = [deepest(d, gid) for d, gid in zip(d0, (gS, gS, gB, gB))]

        def thr0(depth, tol, margin, gid):
            return torch.clamp(depth - tol, max=margin)[gid]

        def thr(d, depth, tol, margin, gid):
            history = torch.cat([depth[None, None].expand(d.shape[0], 1, -1), deepest(d, gid)], 1)
            e_ = torch.cummax(history, 1)[0][:, 1:]
            return torch.clamp(e_ - tol, max=margin).gather(2, gid.expand_as(d))

        def chords(cX, da, tt, read, tol):
            sq = torch.zeros(Bn, device=dev, dtype=cX.dtype)
            wr = torch.zeros(Bn, device=dev, dtype=cX.dtype)
            with torch.no_grad():
                L0 = (cX[:, 1:] - cX[:, :-1]).norm(dim=-1) * 1000.0
                oa, ob = (da[:, :-1] > 900, da[:, 1:] > 900)
                lb = torch.where(oa, da[:, 1:] - L0, torch.where(ob, da[:, :-1] - L0, 0.5 * (da[:, :-1] + da[:, 1:] - L0)))
                b_, k_, n_ = ((lb < tt) & ~(oa & ob)).nonzero(as_tuple=True)
            if len(b_) == 0:
                return (sq, wr)
            with torch.no_grad():
                Mn = int(min(max(math.ceil(float(L0[b_, k_, n_].amax()) / (2.0 * tol)), 2), 32))
                lam = (torch.arange(Mn, device=dev, dtype=cX.dtype) + 0.5) / Mn
            xa, xe = (cX[b_, k_, n_], cX[b_, k_ + 1, n_])
            dd = read((xa[:, None] + lam[None, :, None] * (xe - xa)[:, None]).reshape(1, -1, 3)).reshape(-1, Mn)
            vv = torch.relu(tt[b_, k_, n_][:, None] - dd)
            sq = sq.index_add(0, b_, hub(vv).mean(-1) * (1.0 + (xe - xa).norm(dim=-1) * 1000.0))
            with torch.no_grad():
                wr = wr.scatter_reduce(0, b_, vv.amax(-1), reduce='amax')
            return (sq, wr)

        t0S, t0B = (
            (thr0(start_depth[0], 0.5, mS, gS), thr0(start_depth[1], tol_f, mS, gS)),
            (thr0(start_depth[2], 0.5, mB, gB), thr0(start_depth[3], tol_f, mB, gB)),
        )
        c_h = mB + float(c.get('thin_mm', 4.0))

        def hub(v):
            return torch.where(v < c_h, v * v, 2.0 * c_h * v - c_h * c_h)

        # The geometry and per-frame field queries have fixed shapes throughout
        # this solve. Chord subdivision below depends on the current trajectory.
        lift = None
        if c.get('lift_mm') is not None and int(c.get('lift_K', -1)) == K and K > 1:
            lift = t(np.asarray(c['lift_mm'], float))[1:K]

        def trajectory(Cp, Cr, Cd):
            Toff = torch.einsum('kn,bnd->bkd', Bm, Cp)
            Roff = rodrigues(torch.deg2rad(torch.einsum('kn,bnd->bkd', Bm, Cr)))
            Rall = Roff @ Rb[None]
            pall = Pb[None] + Toff * 0.001
            inc = torch.softmax(prof_t[:, :, None] + torch.einsum('kn,bnd->bkd', Bs, Cd) * 0.2, dim=1)
            sg = torch.cat([torch.zeros_like(inc[:, :1]), torch.cumsum(inc, 1)], 1)
            comps = comp0_t[None, None] + sg[:, :, dig_t][..., None] * dcomp_t[None, None]
            Rw, Tw = states(Rall, pall, comps)
            xm, _ = caller(Rw, Tw, XSm, WSm, rigm, z_b, j_b)
            xall = torch.cat([xpre[None].expand(Bn, -1, -1, -1), xm, xpost[None].expand(Bn, -1, -1, -1)], 1) * 1000.0
            acc = xall[:, 2:] - 2 * xall[:, 1:-1] + xall[:, :-2]
            motion = (acc**2).sum(-1).mean(-1).sum(-1)
            xs, xb = caller(Rw[:, 1:K], Tw[:, 1:K], XS, WS, rig, XB, JB)
            pRk, pTk = (pR[None, 1:K].expand(Bn, -1, -1, -1), pT[None, 1:K].expand(Bn, -1, -1))
            dSp, dBp = (self._part_only(xs, pRk, pTk) * 1000.0, self._part_only(xb, pRk, pTk) * 1000.0)
            dSf, dBf = (self._fixed_only(xs) * 1000.0, self._fixed_only(xb) * 1000.0)
            with torch.no_grad():
                tSp, tSf, tBp, tBf = (
                    thr(dSp, start_depth[0], 0.5, mS, gS),
                    thr(dSf, start_depth[1], tol_f, mS, gS),
                    thr(dBp, start_depth[2], 0.5, mB, gB),
                    thr(dBf, start_depth[3], tol_f, mB, gB),
                )
                if lift is not None:
                    L_ = lift
                    tg_ = torch.clamp(start_depth[0][None] + L_, max=mS)
                    tSp = torch.maximum(tSp, torch.where(L_ > 0, tg_, torch.full_like(tg_, -1000000000.0))[:, gS][None])
            vS = torch.maximum(torch.relu(tSp - dSp), torch.relu(tSf - dSf))
            vB = torch.maximum(torch.relu(tBp - dBp), torch.relu(tBf - dBf))
            lS = 1.0 + (xs[:, 2:] - xs[:, :-2]).norm(dim=-1) * 500.0 if xs.shape[1] > 2 else torch.ones_like(vS)
            lB = 1.0 + (xb[:, 2:] - xb[:, :-2]).norm(dim=-1) * 500.0 if xb.shape[1] > 2 else torch.ones_like(vB)
            if xs.shape[1] > 2:
                lS = torch.cat([lS[:, :1], lS, lS[:, -1:]], 1)
                lB = torch.cat([lB[:, :1], lB, lB[:, -1:]], 1)
            col = (hub(vS) * lS).sum((-1, -2)) + (hub(vB) * lB).sum((-1, -2))
            xKs, xKb = caller(Rw[:, K : K + 1], Tw[:, K : K + 1], XS, WS, rig, XB, JB)
            cS = torch.cat([x0s[None].expand(Bn, 1, -1, -1), xs, xKs], 1)
            cB = torch.cat([x0b[None].expand(Bn, 1, -1, -1), xb, xKb], 1)
            with torch.no_grad():
                pKR, pKT = (pR[None, K : K + 1].expand(Bn, -1, -1, -1), pT[None, K : K + 1].expand(Bn, -1, -1))
                first = lambda d_: d_[None, None].expand(Bn, 1, -1)
                daSp = torch.cat([first(d0[0]), dSp, self._part_only(xKs, pKR, pKT) * 1000.0], 1)
                daBp = torch.cat([first(d0[2]), dBp, self._part_only(xKb, pKR, pKT) * 1000.0], 1)
                daSf = torch.cat([first(d0[1]), dSf, self._fixed_only(xKs) * 1000.0], 1)
                daBf = torch.cat([first(d0[3]), dBf, self._fixed_only(xKb) * 1000.0], 1)
                ttSp = torch.cat([first(t0S[0]), tSp], 1)
                ttBp = torch.cat([first(t0B[0]), tBp], 1)
                ttSf = torch.cat([first(t0S[1]), tSf], 1)
                ttBf = torch.cat([first(t0B[1]), tBf], 1)
            # Rate and reach depend only on this trajectory. Replay their
            # derivatives here, keeping each penalty separate for the final sum.
            penalties = []
            reach_r = torch.zeros(Bn, device=dev, dtype=Pb.dtype)
            rate_r = torch.ones(Bn, device=dev, dtype=cS.dtype)
            if lim_v is not None:
                Pc_ = torch.cat([ppre[None].expand(Bn, -1, -1), pall, ppost[None].expand(Bn, -1, -1)], 1) * 1000.0
                st_ = (Pc_[:, 1:] - Pc_[:, :-1]).norm(dim=-1)
                ac_ = (Pc_[:, 2:] - 2 * Pc_[:, 1:-1] + Pc_[:, :-2]).norm(dim=-1)
                Rc_ = torch.cat([Rpre[None].expand(Bn, -1, -1, -1), Rall, Rpost[None].expand(Bn, -1, -1, -1)], 1)
                Rd_ = Rc_[:, 1:] @ Rc_[:, :-1].transpose(-1, -2)
                an_ = torch.rad2deg(
                    torch.acos(torch.clamp((Rd_[..., 0, 0] + Rd_[..., 1, 1] + Rd_[..., 2, 2] - 1.0) * 0.5, -0.999999, 0.999999))
                )
                penalties.extend([(torch.relu(st_ - lim_v) ** 2).sum(-1),
                                  (torch.relu(ac_ - lim_a) ** 2).sum(-1),
                                  (torch.relu(an_ - lim_w) ** 2).sum(-1)])
                with torch.no_grad():
                    rate_r = torch.maximum(torch.maximum(st_.amax(-1) / lim_v, ac_.amax(-1) / lim_a), an_.amax(-1) / lim_w)
            if rb_ is not None:
                wr_ = pall + torch.einsum('bkij,j->bki', Rall, rb_v)
                dist_ = (wr_ - rb_S[None]).norm(dim=-1) * 1000.0
                if K > 1:
                    penalties.append((torch.relu(dist_[:, 1:K] - rb_thr[None, 1:K]) ** 2).sum(-1))
                    with torch.no_grad():
                        reach_r = (dist_[:, 1:K] / rb_thr[None, 1:K]).amax(-1)
                        rate_r = torch.maximum(rate_r, reach_r)
            return (Rall.detach(), pall.detach(), comps.detach(), sg.detach(), motion, col, cS, cB,
                    daSp, daBp, daSf, daBf, ttSp, ttBp, ttSf, ttBf, rate_r, reach_r, *penalties)

        evaluate = self._trajectory_replay(trajectory, (Cp, Cr, Cd), iters)
        for it in range(iters):
            frac = it / max(iters - 1, 1)
            for g in opt.param_groups:
                g['lr'] = 0.05 + 0.475 * (1 + math.cos(math.pi * frac))
            w_col = min(w_col_max, w_col_max ** min(1.0, frac / 0.5))
            opt.zero_grad()
            (Rall, pall, comps, sg, motion, col, cS, cB,
             daSp, daBp, daSf, daBf, ttSp, ttBp, ttSf, ttBf, rate_r, reach_r, *penalties) = evaluate(Cp, Cr, Cd)
            # The subdivision thresholds are stop-gradient outputs.
            ttSp, ttBp, ttSf, ttBf = (x.detach() for x in (ttSp, ttBp, ttSf, ttBf))
            read_p = lambda x_: self._part_only(x_, pR[:1], pT[:1]) * 1000.0
            read_f = lambda x_: self._fixed_only(x_) * 1000.0
            cSp, wSp = chords(cS, daSp, ttSp, read_p, 0.5)
            cBp, wBp = chords(cB, daBp, ttBp, read_p, 0.5)
            col = col + cSp + cBp
            wP = torch.maximum(wSp, wBp)
            wF = torch.zeros_like(wP)
            if c.get('fixed_field') is not None:
                cSf, wSf = chords(cS, daSf, ttSf, read_f, 0.5 * tol_f)
                cBf, wBf = chords(cB, daBf, ttBf, read_f, 0.5 * tol_f)
                col = col + cSf + cBf
                wF = torch.maximum(wSf, wBf)
            # Preserve the sum order after the adaptive chord penalties.
            for penalty in penalties:
                col = col + penalty
            cost = motion + w_col * col
            cost.sum().backward()
            opt.step()
            if time.perf_counter() - T0 > budget_s and it > 50:
                break
        with torch.no_grad():
            vp = torch.maximum(torch.maximum(torch.relu(ttSp[:, 1:] - daSp[:, 1:-1]).amax((-1, -2)), torch.relu(ttBp[:, 1:] - daBp[:, 1:-1]).amax((-1, -2))), wP)
            vf = torch.maximum(torch.maximum(torch.relu(ttSf[:, 1:] - daSf[:, 1:-1]).amax((-1, -2)), torch.relu(ttBf[:, 1:] - daBf[:, 1:-1]).amax((-1, -2))), wF)
            vp = np.nan_to_num(vp.cpu().numpy(), nan=1000000000.0)
            vf = np.nan_to_num(vf.cpu().numpy(), nan=1000000000.0)
            mot = np.nan_to_num(motion.cpu().numpy(), nan=1e18)
        units = np.floor(np.maximum(vp / 0.5, vf / tol_f)).astype(int)
        rr = np.nan_to_num(rate_r.detach().cpu().numpy(), nan=1000000000.0)
        over = rr > 1.05
        cross = np.zeros(Bn)
        cfn = c.get('cross_fn')
        if cfn is not None:
            with torch.no_grad():
                cc_ = float(c.get('cross_clear_mm', 5.0))
                cross = np.asarray(
                    cfn(cS.detach().cpu().numpy(), (d0[1] >= cc_).cpu().numpy(), (d0[0] >= cc_).cpu().numpy()), float
                )
        unclear = (cross >= float(c.get('cross_share', 0.02570694087403599))) | (vp > mB + 0.5)
        order = sorted(
            range(Bn),
            key=lambda b: (bool(unclear[b]), bool(over[b]), float(rr[b]) if over[b] else 0.0, int(units[b]), float(mot[b])),
        )
        bi = order[0]
        with torch.no_grad():
            R_ = Rall[bi].cpu().numpy()
            p_ = pall[bi].cpu().numpy()
            cm = comps[bi].cpu().numpy()
            s_ = sg[bi].cpu().numpy()
        names = [i_[0] for i_ in inits]
        ret_ = dict(
            hand_pose=np.stack([self._hp_of(x_) for x_ in cm]),
            root_R=R_,
            root_p=p_,
            comps=cm,
            schedule=s_,
            chosen=names[bi],
            order=[names[b] for b in order],
            viol_mm={names[b]: round(float(max(vp[b], vf[b])), 3) for b in range(Bn)},
            viol_part_mm={names[b]: round(float(vp[b]), 3) for b in range(Bn)},
            viol_fixed_mm={names[b]: round(float(vf[b]), 3) for b in range(Bn)},
            units={names[b]: int(units[b]) for b in range(Bn)},
            unclear=bool(unclear[bi]),
            cross_share=round(float(cross[bi]), 4),
            motion={names[b]: round(float(mot[b]), 1) for b in range(Bn)},
            n_basis=n_b,
            iters=it + 1,
            seconds=round(time.perf_counter() - T0, 1),
            rate_ratio=round(float(rr[bi]), 3),
            rate_all={names[b]: round(float(rr[b]), 2) for b in range(Bn)},
        )
        if rb_ is not None:
            ret_.update(
                reach_ratio=round(float(reach_r[bi]), 3), reach_all={names[b]: round(float(reach_r[b]), 3) for b in range(Bn)}
            )
        if c.get('want_cands'):
            with torch.no_grad():
                ret_['cands'] = [
                    dict(
                        name=names[b],
                        root_R=Rall[b].cpu().numpy(),
                        root_p=pall[b].cpu().numpy(),
                        comps=comps[b].cpu().numpy(),
                        hand_pose=np.stack([self._hp_of(x_) for x_ in comps[b].cpu().numpy()]),
                        unclear=bool(unclear[b]),
                        over=bool(over[b]),
                        rate=float(rr[b]),
                        units=int(units[b]),
                        motion=float(mot[b]),
                        cross=float(cross[b]),
                    )
                    for b in order
                ]
        return ret_
