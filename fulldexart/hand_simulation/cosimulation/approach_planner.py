"""The approach as one trajectory of the whole hand: a batched trajectory optimisation on the GPU.

Over the approach frames the optimisation moves the palm (a rigid offset from the body's root at each frame) and every finger
joint along MANO's anatomical axes; the other components follow a smooth blend. The start is the body's hand, the end the
grasp's first settled hand, both with matching velocity. The cost is the motion's squared acceleration and jerk, the depth of the
hand's skin and bones inside the part and the fixed parts (beyond 1 mm for the skin, 2 mm for the bones, eased at the two
ends), the natural range of every joint and a pull of the palm toward the body's path. Adam runs on a batch of start
candidates (straight, opened, closing late, offset along the part's normal or upwards) and the cheapest feasible one is kept.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from fulldexart.hand_simulation.deformable_hand import obstacles
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS

M_LEFT = np.array([-1.0, 1.0, 1.0])
LINK_NAMES = [
    'palm',
    'index1',
    'index2',
    'index3',
    'middle1',
    'middle2',
    'middle3',
    'little1',
    'little2',
    'little3',
    'ring1',
    'ring2',
    'ring3',
    'thumb1',
    'thumb2',
    'thumb3',
]


def _free_mask():
    m = np.zeros((15, 3), bool)
    for g, js in GROUPS.items():
        if g == 'palm':
            continue
        r = [j - 1 for j in js]
        if g == 'thumb':
            m[r[0], :] = True
            m[r[1], :2] = True
            m[r[2], 0] = True
        else:
            m[r[0], :2] = True
            m[r[1], 0] = True
            m[r[2], 0] = True
    return m


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([z, -v[..., 2], v[..., 1]], -1),
            torch.stack([v[..., 2], z, -v[..., 0]], -1),
            torch.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def rodrigues(r):
    th2 = (r * r).sum(-1, keepdim=True)
    th = torch.sqrt(th2 + 1e-12)
    K = _skew(r)
    small = th < 0.0001
    a = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / th2.clamp_min(1e-12))
    I = torch.eye(3, dtype=r.dtype, device=r.device).expand(K.shape)
    return I + a[..., None] * K + b[..., None] * (K @ K)


def _vee_skewpart(R):
    return 0.5 * torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)


def _smoothstep(x):
    """Smooth step from 0 to 1 (zero slope at both ends)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


class ApproachPlanner:
    """Plans one approach. ctx holds the hand model (joints, natural joint axes and ranges, skin and bone nodes), the
    body's roots and fingers per frame, the goal hand and root, the part's poses and field, and the fixed parts' field."""

    def __init__(self, ctx, device='cuda', dtype=torch.float32, n_skin=6000, n_bone=3000, seed=0, verbose=True):
        self.ctx, self.dev, self.dt, self.verbose = (ctx, torch.device(device), dtype, verbose)
        rng = np.random.default_rng(seed)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.dev)
        self.t = t
        self.J = t(ctx['J'])
        self.parents = [int(p) for p in ctx['parents']]
        self.sc = float(ctx['scale'])
        self.is_r = bool(ctx['is_r'])
        self.Mt = t(np.ones(3) if self.is_r else M_LEFT)
        sk_all, bn_all = (np.asarray(ctx['skin_X']), np.asarray(ctx['bone_X']))
        self.skin_idx = np.sort(rng.choice(len(sk_all), min(n_skin, len(sk_all)), replace=False))
        self.bone_idx = np.sort(rng.choice(len(bn_all), min(n_bone, len(bn_all)), replace=False))
        self.Fm = t(ctx['Fm'])
        self.free = torch.as_tensor(_free_mask(), device=self.dev)
        self.K = int(ctx['K'])
        self._goal_floor = None

    def _trajectory_replay(self, trajectory, inputs, iters):
        """Capture the fixed-shape trajectory and its derivative once per planning window."""
        dev = self.dev
        if dev.type != 'cuda' or iters < 64:
            return trajectory
        # Third-party fields may use host reads or variable-size queries.
        from fulldexart.hand_simulation.cosimulation.fields import _FieldMin, _HoldApproach
        if not isinstance(self.ctx['part_field'], (obstacles.GridSDF, _FieldMin, _HoldApproach)):
            return trajectory
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                return trajectory
            sample = tuple(x.detach().clone().requires_grad_() for x in inputs)
            try:
                return torch.cuda.make_graphed_callables(trajectory, sample, num_warmup_iters=2)
            except RuntimeError as exc:
                if self.verbose:
                    print(f'Trajectory running eagerly ({str(exc).splitlines()[0]})', flush=True)
                return trajectory

    def _nodes(self, idx_skin=None, idx_bone=None):
        c = self.ctx
        ks = slice(None) if idx_skin is None else idx_skin
        kb = slice(None) if idx_bone is None else idx_bone
        XS = self.t(np.asarray(c['skin_X'])[ks])
        WS = self.t(np.asarray(c['skin_W'])[ks])
        rig = np.asarray(c['skin_rigid_joint'])[ks]
        XB = self.t(np.asarray(c['bone_X'])[kb])
        JB = torch.as_tensor(np.asarray(c['bone_joint'])[kb], dtype=torch.long, device=self.dev)
        return (XS, WS, torch.as_tensor(rig, device=self.dev), XB, JB)

    def _fk(self, Rrel, root_t):
        J = self.J
        Rw, Tw = ([None] * 16, [None] * 16)
        for j in range(16):
            p = self.parents[j]
            if p < 0:
                Rw[j] = Rrel[..., 0, :, :]
                Tw[j] = J[0] + root_t
            else:
                Rw[j] = Rw[p] @ Rrel[..., j, :, :]
                Tw[j] = (Rw[p] @ (J[j] - J[p])[:, None])[..., 0] + Tw[p]
        return (torch.stack(Rw, -3), torch.stack(Tw, -2))

    def _points(self, Rw, Tw, XS, WS, rig, XB, JB):
        J = self.J
        A = torch.cat([Rw.reshape(*Rw.shape[:-3], 16, 9), Tw - (Rw @ J[:, :, None])[..., 0]], -1)
        B = torch.einsum('nj,...jk->...nk', WS, A)
        xs = (B[..., :9].reshape(*B.shape[:-1], 3, 3) @ XS[:, :, None])[..., 0] + B[..., 9:]
        # Each plan reuses the same skin and motion subsamples. Resolve
        # rigid rows once instead of synchronizing on a CUDA mask every step.
        cache = self.__dict__.setdefault('_rigid_rows', {})
        if rig not in cache:
            if len(cache) >= 4:
                cache.clear()
            rr = torch.nonzero(rig >= 0).flatten()
            cache[rig] = rr, rig[rr].long()
        rr, jr = cache[rig]
        if len(rr):
            xr = (Rw.index_select(-3, jr) @ (XS[rr] - J[jr])[:, :, None])[..., 0] + Tw.index_select(-2, jr)
            xs = xs.index_copy(-2, rr, xr)
        xb = (Rw.index_select(-3, JB) @ (XB - J[JB])[:, :, None])[..., 0] + Tw.index_select(-2, JB)
        return (xs, xb)

    def _to_caller(self, x, cw):
        return (cw[..., None, :] + self.sc * (x - cw[..., None, :])) * self.Mt

    def _part_boxes(self):
        if not hasattr(self, '_pboxes'):
            pf = self.ctx['part_field']
            gs = [pf.fine, pf.far] if hasattr(pf, 'fine') and hasattr(pf, 'far') else [pf] if hasattr(pf, 'origin') else []
            bx = []
            for g in gs:
                o = np.asarray(g.origin, float)
                sp_ = float(g.spacing)
                n_ = np.array(np.asarray(g.values).shape, float)
                bx.append((self.t(o + 0.5 * sp_), self.t(o + sp_ * (n_ - 1.5))))
            self._pboxes = bx
        return self._pboxes

    def _part_distance(self, points):
        field = self.ctx['part_field']
        if hasattr(field, 'distance_t'):
            return field.distance_t(points)
        return field.query_t(points)[0]

    def _fields(self, xc, part_R, part_t):
        """Distances of world points to the part (posed per frame) and the fixed parts; 1 m outside their grids."""
        shp = xc.shape
        q = (xc - part_t[..., None, :]) @ part_R
        qf = q.reshape(-1, 3)
        d = self._part_distance(qf)
        bx = self._part_boxes() if self.ctx.get('mask_out_of_box', True) else []
        if bx:
            inb = torch.zeros_like(d, dtype=torch.bool)
            for lo_, hi_ in bx:
                inb = inb | ((qf >= lo_) & (qf <= hi_)).all(-1)
            d = torch.where(inb, d, torch.ones_like(d))
        d = d.reshape(shp[:-1])
        fx = self.ctx.get('fixed_field')
        if fx is not None:
            o, sp_, V = fx
            if not hasattr(self, '_fx'):
                self._fx = obstacles.GridSDF(np.asarray(o, float), float(sp_), np.asarray(V, float))
                self._fx_lo = self.t(np.asarray(o, float) + 1e-06)
                self._fx_hi = self.t(np.asarray(o, float) + float(sp_) * (np.array(np.asarray(V).shape) - 1) - 1e-06)
            xf = xc.reshape(-1, 3)
            inb = ((xf >= self._fx_lo) & (xf <= self._fx_hi)).all(-1)
            dfx = self._fx.distance_t(xf)
            dfx = torch.where(inb, dfx, torch.ones_like(dfx))
            d = torch.minimum(d, dfx.reshape(shp[:-1]))
        return d

    def _part_only(self, xc, part_R, part_t):
        shp = xc.shape
        q = (xc - part_t[..., None, :]) @ part_R
        qf = q.reshape(-1, 3)
        d = self._part_distance(qf)
        bx = self._part_boxes() if self.ctx.get('mask_out_of_box', True) else []
        if bx:
            inb = torch.zeros_like(d, dtype=torch.bool)
            for lo_, hi_ in bx:
                inb = inb | ((qf >= lo_) & (qf <= hi_)).all(-1)
            d = torch.where(inb, d, torch.ones_like(d))
        return d.reshape(shp[:-1])

    def _fixed_only(self, xc):
        fx = self.ctx.get('fixed_field')
        shp = xc.shape
        if fx is None:
            return torch.ones(shp[:-1], dtype=xc.dtype, device=xc.device)
        if not hasattr(self, '_fx'):
            o, sp_, V = fx
            self._fx = obstacles.GridSDF(np.asarray(o, float), float(sp_), np.asarray(V, float))
            self._fx_lo = self.t(np.asarray(o, float) + 1e-06)
            self._fx_hi = self.t(np.asarray(o, float) + float(sp_) * (np.array(np.asarray(V).shape) - 1) - 1e-06)
        xf = xc.reshape(-1, 3)
        inb = ((xf >= self._fx_lo) & (xf <= self._fx_hi)).all(-1)
        d = self._fx.distance_t(xf)
        return torch.where(inb, d, torch.ones_like(d)).reshape(shp[:-1])

    def _rel(self, comps):
        r = torch.einsum('jdc,...jd->...jc', self.Fm, comps)
        return (rodrigues(r), r)

    def _comps_of(self, hp):
        r = np.asarray(hp, float).reshape(15, 3) * (np.ones(3) if self.is_r else np.array([1.0, -1.0, -1.0]))
        ang = np.linalg.norm(r, axis=1, keepdims=True)
        r = r * np.where(ang < 1e-09, 1.0, (np.remainder(ang + np.pi, 2 * np.pi) - np.pi) / np.maximum(ang, 1e-12))
        return np.einsum('jdc,jc->jd', np.asarray(self.ctx['Fm']), r)

    def _hp_of(self, comps):
        r = np.einsum('jdc,jd->jc', np.asarray(self.ctx['Fm']), np.asarray(comps, float))
        return r * (np.ones(3) if self.is_r else np.array([1.0, -1.0, -1.0]))

    def _root_model(self, Rc, pc):
        if self.is_r:
            return (Rc, pc - self.J[0])
        M = torch.diag(self.Mt)
        return (M @ Rc @ M, pc * self.Mt - self.J[0])

    def plan(self, iters=1200, inits=None, log_every=200, w_col_max=1000.0, budget_s=120.0):
        """The plan: the batch of start candidates optimised against the part and the fixed parts; where the fixed
        parts cannot be cleared, planned on the part alone. Returns the hands, roots, the chosen candidate and its clearances."""
        out = self._plan_once(iters=iters, inits=inits, log_every=log_every, w_col_max=w_col_max, budget_s=budget_s)
        c = self.ctx
        if c.get('fixed_field') is not None and float(out.get('fixed_viol_mm') or 0.0) > float(c.get('infeasible_mm', 2.0)):
            fx = c['fixed_field']
            c['fixed_field'] = None
            try:
                out2 = self._plan_once(iters=iters, inits=inits, log_every=log_every, w_col_max=w_col_max, budget_s=budget_s)
            finally:
                c['fixed_field'] = fx
            out2['fixed_unresolved'] = dict(
                chosen=out['chosen'], fixed_viol_mm=out['fixed_viol_mm'], viol_mm=out['viol_mm'], seconds=out['seconds']
            )
            out2['seconds'] = round(float(out['seconds']) + float(out2['seconds']), 1)
            return out2
        return out

    def _plan_once(self, iters=1200, inits=None, log_every=200, w_col_max=1000.0, budget_s=120.0):
        """One optimisation of the batch of start candidates; the cheapest feasible candidate is chosen."""
        floor = self.ctx.get('goal_floor_mm')
        self._goal_floor = None if floor is None else (float(floor), int(self.K))
        try:
            c, dev, t = (self.ctx, self.dev, self.t)
            K = self.K
            T0 = time.perf_counter()
            Rb = t(c['root_R'])
            pb = t(c['root_p'])
            comp0 = self._comps_of(c['h0'])
            comp1 = self._comps_of(c['h1'])
            comp_pre = np.stack([self._comps_of(h) for h in c['h_pre']])
            comp_body = np.stack([self._comps_of(h) for h in c['h_body']]) if c.get('h_body') is not None else None
            lo, hi = (np.asarray(c['lo'], float).copy(), np.asarray(c['hi'], float).copy())
            lo = np.minimum(lo, np.minimum(comp0, comp1))
            hi = np.maximum(hi, np.maximum(comp0, comp1))
            lo = np.minimum(lo, comp_pre.min(0))
            hi = np.maximum(hi, comp_pre.max(0))
            s = _smoothstep(np.arange(K + 1) / K)
            base = comp0[None] + s[:, None, None] * (comp1 - comp0)[None]
            free = _free_mask()
            Rg, pg = (np.asarray(c['goal_R'], float), np.asarray(c['goal_p'], float))
            inits = inits or (
                ['nat', 'straight', 'open', 'late', 'late+n', 'nat+z', 'open+n', 'straight+z']
                if comp_body is not None
                else ['straight', 'open', 'late', 'late+n', 'late+z', 'open+n', 'straight+z', 'late-z']
            )
            B = len(inits)
            kk = np.arange(1, K)
            n_out = np.asarray(c.get('n_out', [0, 0, 1.0]), float)
            n_out = n_out / max(np.linalg.norm(n_out), 1e-09)
            zup = np.array([0, 0, 1.0])
            open_c = comp1.copy()
            open_c[:, 0] = np.minimum(np.minimum(comp0[:, 0], comp1[:, 0]), 0.0)
            open_c = np.clip(open_c, lo, hi)
            C0 = np.zeros((B, K - 1, 15, 3))
            T0_ = np.zeros((B, K - 1, 3))
            R0_ = np.zeros((B, K - 1, 3))
            for b, name in enumerate(inits):
                kind = name.split('+')[0].split('-')[0]
                if kind == 'straight':
                    C0[b] = base[1:K]
                elif kind == 'nat':
                    C0[b] = comp_body[1:K] * (1 - s[1:K, None, None]) + comp1[None] * s[1:K, None, None]
                elif kind == 'open':
                    x = kk / K
                    w_open = np.sin(np.pi * x) ** 2
                    C0[b] = base[1:K] * (1 - w_open[:, None, None]) + open_c[None] * w_open[:, None, None]
                elif kind == 'late':
                    x = kk / K
                    s_late = _smoothstep((x - 0.6) / 0.4)
                    s_open = _smoothstep(x / 0.4)
                    comp_open_path = comp0[None] + s_open[:, None, None] * (open_c - comp0)[None]
                    C0[b] = comp_open_path * (1 - s_late[:, None, None]) + comp1[None] * s_late[:, None, None]
                if '+n' in name or '+z' in name or '-z' in name:
                    d = n_out if '+n' in name else zup if '+z' in name else -zup
                    amp = 30.0 if kind == 'late' else 20.0
                    x = kk / K
                    bump = np.sin(np.pi * x**0.7) ** 2
                    T0_[b] = amp * bump[:, None] * d[None]
            fm = torch.as_tensor(free, device=dev)
            Cv = t(np.degrees(C0)).requires_grad_(True)
            Tv = t(T0_).requires_grad_(True)
            Rv = t(R0_).requires_grad_(True)
            base_t = t(np.degrees(base))
            lo_t, hi_t = (t(np.degrees(lo)), t(np.degrees(hi)))
            pre_t = t(np.degrees(comp_pre))
            goal_t = t(np.degrees(comp1))
            start_t = t(np.degrees(comp0))
            XS, WS, rig, XB, JB = self._nodes(self.skin_idx, self.bone_idx)
            with torch.no_grad():
                dS_goal, dB_goal = self._eval_nodes_fixed(comp1, Rg, pg, int(K), XS, WS, rig, XB, JB)
                dS_start, dB_start = self._eval_nodes_fixed(
                    comp0, np.asarray(c['root_R'])[2], np.asarray(c['root_p'])[2], 0, XS, WS, rig, XB, JB
                )
            mS, mB = (float(c.get('margin_skin_mm', 1.0)), float(c.get('margin_bone_mm', 2.0)))
            Lend, Lsta = (int(c.get('blend_end', 8)), int(c.get('blend_start', 3)))
            thrS, thrB = ([], [])
            for k in range(1, K):
                be = float(_smoothstep((k - (K - Lend)) / Lend)) if k > K - Lend else 0.0
                bs = float(1.0 - _smoothstep(k / Lsta)) if k < Lsta else 0.0
                tS = mS * (1 - be) + torch.clamp(dS_goal, max=mS) * be
                tB = mB * (1 - be) + torch.clamp(dB_goal, max=mB) * be
                if bs > 0:
                    tS = torch.minimum(tS, mS * (1 - bs) + torch.clamp(dS_start, max=mS) * bs)
                    tB = torch.minimum(tB, mB * (1 - bs) + torch.clamp(dB_start, max=mB) * bs)
                thrS.append(tS)
                thrB.append(tB)
            thrS = torch.stack(thrS)
            thrB = torch.stack(thrB)
            if (
                c.get('lift_mm') is not None
                and int(c.get('lift_K', -1)) == K
                and (c.get('digit_of_joint') is not None)
                and (K > 1)
            ):
                gmap_ = np.full(16, 5)
                gmap_[1:] = np.asarray(c['digit_of_joint'], int)
                gS_ = torch.as_tensor(gmap_[np.asarray(c['skin_label'])[self.skin_idx]], device=dev)
                L_ = t(np.asarray(c['lift_mm'], float))[1:K][:, gS_]
                thrS = torch.where(L_ > 0, torch.clamp(thrS + L_, max=mS), thrS)
            part_R = t(np.stack([np.asarray(p[0], float) for p in c['part_poses']]))[1:K]
            part_t = t(np.stack([np.asarray(p[1], float) for p in c['part_poses']]))[1:K]
            Rb_w, pb_w = (Rb[3 : K + 2], pb[3 : K + 2])
            Lp = int(c.get('pull_end_frames', 5))
            wpull = t(
                np.array([0.02 + float(c.get('pull_end', 0.1)) * float(_smoothstep((k - (K - Lp)) / Lp)) for k in range(1, K)])
            )
            w_rot, w_pos = (float(c.get('w_rot', 0.1)), float(c.get('w_pos', 0.1)))
            w_nat, w_vcap, v_cap = (float(c.get('w_nat', 0.02)), float(c.get('w_vcap', 20.0)), float(c.get('v_cap', 8.0)))
            body_t = t(np.degrees(comp_body)) if comp_body is not None else None
            w_off = float(c.get('w_off', 4.0))
            w_end, L_end = (float(c.get('w_end', 1.0)), int(c.get('end_frames', 5)))

            def _ramp(n, off):
                return t(
                    np.array([1.0 + (w_end - 1.0) * float(_smoothstep((i + off - (K + 2 - L_end)) / L_end)) for i in range(n)])
                )

            wend_a = _ramp(K + 3, 1)
            wend_j = _ramp(K + 2, 1.5)
            wend_r = _ramp(K + 3, 1)
            wend_rj = _ramp(K + 2, 1.5)
            opt = torch.optim.Adam([Cv, Tv, Rv], lr=1.0)
            swept_ = self.ctx.get('fixed_field') is not None
            hist = []
            goal_R, goal_p = t(Rg), t(pg)

            def trajectory(Cv, Tv, Rv):
                Cint = torch.where(fm, Cv, base_t[1:K][None].expand_as(Cv))
                Cfull = torch.cat(
                    [
                        pre_t[None].expand(B, -1, -1, -1),
                        start_t[None, None].expand(B, 1, -1, -1),
                        Cint,
                        goal_t[None, None].expand(B, 3, -1, -1),
                    ],
                    1,
                )
                Roff = rodrigues(torch.deg2rad(Rv))
                Rint = Roff @ Rb_w[None]
                pint = pb_w[None] + Tv * 0.001
                Rall = torch.cat(
                    [
                        Rb[None, :3].expand(B, -1, -1, -1),
                        Rint,
                        goal_R[None, None].expand(B, 1, -1, -1),
                        Rb[None, K + 3 :].expand(B, -1, -1, -1),
                    ],
                    1,
                )
                pall = torch.cat(
                    [
                        pb[None, :3].expand(B, -1, -1),
                        pint,
                        goal_p[None, None].expand(B, 1, -1),
                        pb[None, K + 3 :].expand(B, -1, -1),
                    ],
                    1,
                )
                accC = Cfull[:, 2:] - 2 * Cfull[:, 1:-1] + Cfull[:, :-2]
                jerkC = accC[:, 1:] - accC[:, :-1]
                pm = pall * 1000.0
                accP = pm[:, 2:] - 2 * pm[:, 1:-1] + pm[:, :-2]
                jerkP = accP[:, 1:] - accP[:, :-1]
                om = torch.rad2deg(_vee_skewpart(Rall[:, 1:] @ Rall[:, :-1].transpose(-1, -2)))
                accR = om[:, 1:] - om[:, :-1]
                jerkR = accR[:, 1:] - accR[:, :-1]
                smooth = (
                    ((accC**2).sum((-1, -2)) * wend_a).sum(-1)
                    + 0.3 * ((jerkC**2).sum((-1, -2)) * wend_j).sum(-1)
                    + w_pos * (((accP**2).sum(-1) * wend_a).sum(-1) + 0.3 * ((jerkP**2).sum(-1) * wend_j).sum(-1))
                    + w_rot * (((accR**2).sum(-1) * wend_r).sum(-1) + 0.3 * ((jerkR**2).sum(-1) * wend_rj).sum(-1))
                )
                exc = torch.relu(lo_t - Cint) + torch.relu(Cint - hi_t)
                rng = (exc**2).sum((-1, -2, -3))
                tn = Tv.norm(dim=-1)
                rn = Rv.norm(dim=-1)
                palm = (wpull * (tn**2 + rn**2)).sum(-1) + 100.0 * (torch.relu(tn - 80.0) ** 2 + torch.relu(rn - 30.0) ** 2).sum(
                    -1
                )
                Crad = torch.deg2rad(Cint)
                Rrel_f, _ = self._rel(Crad)
                Rr0, rt0 = self._root_model(Rint, pint)
                Rrel = torch.cat([Rr0[..., None, :, :], Rrel_f], -3)
                Rw, Tw = self._fk(Rrel, rt0)
                xs, xb = self._points(Rw, Tw, XS, WS, rig, XB, JB)
                cw = Tw[..., 0, :]
                xsc_ = self._to_caller(xs, cw)
                dS = self._fields(xsc_, part_R[None].expand(B, -1, -1, -1), part_t[None].expand(B, -1, -1)) * 1000.0
                xbc_ = self._to_caller(xb, cw)
                dB = self._fields(xbc_, part_R[None].expand(B, -1, -1, -1), part_t[None].expand(B, -1, -1)) * 1000.0
                vS = torch.relu(thrS[None] - dS)
                vB = torch.relu(thrB[None] - dB)
                col = (vS**2).sum((-1, -2)) + 3.0 * (vB**2).sum((-1, -2))
                if swept_ and xsc_.shape[1] > 1:
                    dM = self._fixed_only(0.5 * (xsc_[:, 1:] + xsc_[:, :-1])) * 1000.0
                    col = col + (torch.relu(mS - dM) ** 2).sum((-1, -2))
                band = 0.02 * (
                    (torch.relu(thrS[None] + 3.0 - dS) ** 2).sum((-1, -2))
                    + (torch.relu(thrB[None] + 3.0 - dB) ** 2).sum((-1, -2))
                )
                z2 = torch.zeros_like(Tv[:, :2])
                Tx = torch.cat([z2, Tv, z2], 1)
                Rx = torch.cat([z2, Rv, z2], 1)
                offacc = ((Tx[:, 2:] - 2 * Tx[:, 1:-1] + Tx[:, :-2]) ** 2).sum((-1, -2)) + (
                    (Rx[:, 2:] - 2 * Rx[:, 1:-1] + Rx[:, :-2]) ** 2
                ).sum((-1, -2))
                palm = palm + w_off * offacc
                nat = torch.zeros_like(smooth)
                if body_t is not None and w_nat > 0:
                    nat = w_nat * ((Cint - body_t[1:K][None]) ** 2 * fm).sum((-1, -2, -3))
                vstep = (Cfull[:, 1:] - Cfull[:, :-1]).norm(dim=-1)
                vcap = w_vcap * (torch.relu(vstep - v_cap) ** 2).sum((-1, -2))
                if c.get('rate_v_mm') is not None:
                    st_r = (pm[:, 1:] - pm[:, :-1]).norm(dim=-1)
                    ac_r = accP.norm(dim=-1)
                    Rd_r = Rall[:, 1:] @ Rall[:, :-1].transpose(-1, -2)
                    an_r = torch.rad2deg(
                        torch.acos(
                            torch.clamp((Rd_r[..., 0, 0] + Rd_r[..., 1, 1] + Rd_r[..., 2, 2] - 1.0) * 0.5, -0.999999, 0.999999)
                        )
                    )
                    col = (
                        col
                        + (torch.relu(st_r - float(c['rate_v_mm'])) ** 2).sum(-1)
                        + (torch.relu(ac_r - float(c['rate_a_mm'])) ** 2).sum(-1)
                        + (torch.relu(an_r - float(c['rate_w_deg'])) ** 2).sum(-1)
                    )
                base_cost = smooth + 50.0 * rng + palm + nat + vcap
                return (base_cost, col + band, smooth.detach(), col.detach(), vS.detach(), vB.detach(),
                        xsc_.detach(), xbc_.detach())

            evaluate = self._trajectory_replay(trajectory, (Cv, Tv, Rv), iters)
            for it in range(iters):
                frac = it / max(iters - 1, 1)
                for g in opt.param_groups:
                    g['lr'] = 0.05 + 0.475 * (1 + math.cos(math.pi * frac))
                w_col = min(w_col_max, w_col_max ** min(1.0, frac / 0.5))
                opt.zero_grad()
                base_cost, penalty, smooth, col, vS, vB, xsc_, xbc_ = evaluate(Cv, Tv, Rv)
                cost = base_cost + w_col * penalty
                cost.sum().backward()
                opt.step()
                if it % log_every == 0 or it == iters - 1:
                    with torch.no_grad():
                        viol = torch.maximum(vS.amax((-1, -2)), vB.amax((-1, -2)))
                        hist.append(
                            dict(
                                it=it,
                                w_col=round(w_col, 1),
                                cost=[round(float(x), 1) for x in cost],
                                smooth=[round(float(x), 1) for x in smooth],
                                viol_mm=[round(float(x), 2) for x in viol],
                            )
                        )
                        if self.verbose:
                            print(
                                f'  it {it:5d} w_col {w_col:7.1f} | cost '
                                + ' '.join((f'{float(x):9.1f}' for x in cost))
                                + ' | viol '
                                + ' '.join((f'{float(x):5.2f}' for x in viol))
                                + f' | {time.perf_counter() - T0:.1f} s',
                                flush=True,
                            )
                if time.perf_counter() - T0 > budget_s and it > 50:
                    if self.verbose:
                        print(f'  budget {budget_s} s reached at it {it}', flush=True)
                    break
            with torch.no_grad():
                viol = torch.maximum(vS.amax((-1, -2)), vB.amax((-1, -2))).cpu().numpy()
                dSp = self._part_only(xsc_, part_R[None].expand(B, -1, -1, -1), part_t[None].expand(B, -1, -1)) * 1000.0
                dBp = self._part_only(xbc_, part_R[None].expand(B, -1, -1, -1), part_t[None].expand(B, -1, -1)) * 1000.0
                viol_p = (
                    torch.maximum(torch.relu(thrS[None] - dSp).amax((-1, -2)), torch.relu(thrB[None] - dBp).amax((-1, -2)))
                    .cpu()
                    .numpy()
                )
                costs = base_cost.cpu().numpy()
                sm_ = smooth.cpu().numpy()
                colv = col.cpu().numpy()
            order = sorted(range(B), key=lambda b: (round(float(viol_p[b]), 1), round(float(viol[b]), 1), float(costs[b])))
            bi = order[0]
            Cbest = torch.where(fm, Cv, base_t[1:K][None].expand_as(Cv))[bi].detach().cpu().numpy()
            Tbest, Rbest = (Tv[bi].detach().cpu().numpy(), Rv[bi].detach().cpu().numpy())
            infeasible = None
            fixed_viol_mm = round(float(viol[bi]), 2) if float(viol[bi]) > float(viol_p[bi]) + 0.05 else 0.0
            if float(viol_p[bi]) > float(c.get('infeasible_mm', 2.0)):
                infeasible = dict(best_init=inits[bi], best_viol_mm=round(float(viol[bi]), 2))
                Cbest = base[1:K].copy() * 180.0 / np.pi
                Tbest, Rbest = (np.zeros_like(Tbest), np.zeros_like(Rbest))
            comps = np.concatenate([comp0[None], np.radians(Cbest), comp1[None]], 0)
            Roff = rodrigues(t(np.radians(Rbest))).detach().cpu().numpy()
            Rw_ = np.concatenate(
                [np.asarray(c['root_R'])[2][None], np.einsum('kab,kbc->kac', Roff, np.asarray(c['root_R'])[3 : K + 2]), Rg[None]],
                0,
            )
            pw_ = np.concatenate(
                [np.asarray(c['root_p'])[2][None], np.asarray(c['root_p'])[3 : K + 2] + Tbest * 0.001, pg[None]], 0
            )
            hps = np.stack([self._hp_of(cc) for cc in comps])
            out = dict(
                hand_pose=hps,
                root_R=Rw_,
                root_p=pw_,
                comps=comps,
                inits=inits,
                chosen=inits[bi] if infeasible is None else 'body path (infeasible)',
                infeasible=infeasible,
                order=[inits[b] for b in order],
                viol_mm={inits[b]: round(float(viol[b]), 3) for b in range(B)},
                cost={inits[b]: round(float(costs[b]), 1) for b in range(B)},
                col={inits[b]: round(float(colv[b]), 3) for b in range(B)},
                smooth={inits[b]: round(float(sm_[b]), 1) for b in range(B)},
                hist=hist,
                seconds=round(time.perf_counter() - T0, 1),
                iters=it + 1,
                offsets_mm=np.linalg.norm(Tbest, axis=-1).round(1).tolist(),
                offsets_deg=np.linalg.norm(Rbest, axis=-1).round(1).tolist(),
                fixed_viol_mm=fixed_viol_mm,
                viol_part_mm={inits[b]: round(float(viol_p[b]), 3) for b in range(B)},
            )
            if c.get('want_cands'):
                with torch.no_grad():
                    cl_ = []
                    for b in order:
                        Cb = torch.where(fm, Cv, base_t[1:K][None].expand_as(Cv))[b].detach().cpu().numpy()
                        Tb, Rb_ = (Tv[b].detach().cpu().numpy(), Rv[b].detach().cpu().numpy())
                        comps_b = np.concatenate([comp0[None], np.radians(Cb), comp1[None]], 0)
                        Ro_b = rodrigues(t(np.radians(Rb_))).detach().cpu().numpy()
                        Rw_b = np.concatenate(
                            [
                                np.asarray(c['root_R'])[2][None],
                                np.einsum('kab,kbc->kac', Ro_b, np.asarray(c['root_R'])[3 : K + 2]),
                                Rg[None],
                            ],
                            0,
                        )
                        pw_b = np.concatenate(
                            [np.asarray(c['root_p'])[2][None], np.asarray(c['root_p'])[3 : K + 2] + Tb * 0.001, pg[None]], 0
                        )
                        cl_.append(
                            dict(
                                name=inits[b],
                                hand_pose=np.stack([self._hp_of(cc) for cc in comps_b]),
                                root_R=Rw_b,
                                root_p=pw_b,
                                comps=comps_b,
                                viol_p=round(float(viol_p[b]), 3),
                                offsets_mm=np.linalg.norm(Tb, axis=-1).round(1).tolist(),
                                offsets_deg=np.linalg.norm(Rb_, axis=-1).round(1).tolist(),
                            )
                        )
                out['cands'] = cl_
            return out
        finally:
            self._goal_floor = None

    def _eval_nodes_fixed(self, comps, Rc, pc, k, XS, WS, rig, XB, JB):
        t = self.t
        Rrel_f, _ = self._rel(t(comps))
        Rr0, rt0 = self._root_model(t(Rc), t(pc))
        Rrel = torch.cat([Rr0[None], Rrel_f], 0)
        Rw, Tw = self._fk(Rrel, rt0)
        xs, xb = self._points(Rw, Tw, XS, WS, rig, XB, JB)
        cw = Tw[0]
        pR, pt = self.ctx['part_poses'][k]
        dS = self._fields(self._to_caller(xs, cw), t(pR), t(pt)) * 1000.0
        dB = self._fields(self._to_caller(xb, cw), t(pR), t(pt)) * 1000.0
        gf = self._goal_floor
        if gf is not None and int(k) == gf[1]:
            dS, dB = (dS.clamp(min=gf[0]), dB.clamp(min=gf[0]))
        return (dS, dB)

    def exact_links(self, hand_pose, root_R, root_p):
        """The least clearance of every hand link (mm) per frame, over all nodes."""
        XS, WS, rig, XB, JB = self._nodes()
        lab_s = torch.as_tensor(np.asarray(self.ctx['skin_label']), device=self.dev)
        out_s, out_b = ([], [])
        with torch.no_grad():
            for k in range(len(hand_pose)):
                comps = self._comps_of(hand_pose[k])
                dS, dB = self._eval_nodes_fixed(comps, root_R[k], root_p[k], k, XS, WS, rig, XB, JB)
                out_s.append([float(dS[lab_s == j].min()) if bool((lab_s == j).any()) else 99.0 for j in range(16)])
                out_b.append([float(dB[JB == j].min()) if bool((JB == j).any()) else 99.0 for j in range(16)])
        return (np.array(out_s), np.array(out_b))
