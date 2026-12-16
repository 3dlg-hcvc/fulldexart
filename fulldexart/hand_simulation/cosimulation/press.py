"""One-sided presses: the pressing digits on a part's surface with no opposing contact.

A one-sided contact pushes along its normal, within friction, and carries no moment, so the digits are the compliant link
between the palm and the surface. PadModel poses the hand's skin; digit_on_surface keeps a digit's fingertip at its touch depth
on the surface, its nail, back and sides out of it and its pad lying as in the grasp, by the least joint motion; digit_out
brings a digit that entered the surface back out. The Press methods of the stepper keep the pads on the moving part, press them
toward the force the part needs, and stop a digit's bone at the surface.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation.arm import offset_root
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS

SOFT_MM = 0.3
NAIL_MM = 0.05
NEAR_MM = 6.0
FLAT_W = 0.3
STICK_W = 1.0


def digit_dofs(m, g):
    """A digit's joint axes in the rest frame."""
    cols = []
    js = GROUPS[g]
    for seg, j in enumerate(js):
        k = m.flexion_axis(g, seg)
        child = m.joints[js[seg + 1]] if seg < 2 else m.tips[g]
        a = child - m.joints[j]
        a = a / np.linalg.norm(a)
        dd = np.cross(a, k)
        cols.append((j, k, 'flex', seg))
        if seg == 0 or (g == 'thumb' and seg == 1):
            cols.append((j, dd, 'abd', seg))
        if g == 'thumb' and seg == 0:
            cols.append((j, a, 'twist', seg))
    return cols


class PadModel:
    """The hand's skin posed by its joints in world coordinates, and the pads' contact geometry."""

    def __init__(self, ST, is_rhand, scale=1.0):
        self.ST = ST
        self.hr = ST.hand_regions()
        self.m = self.hr.model
        self.is_r, self.sc = (bool(is_rhand), float(scale))
        self.M = np.ones(3) if self.is_r else np.array([-1.0, 1.0, 1.0])
        self.mir = np.array([1.0, 1.0, 1.0]) if self.is_r else np.array([1.0, -1.0, -1.0])
        self.dofs = {}
        self.rows_m = np.asarray(self.m.mano_rows[:778])
        skin = np.flatnonzero(self.hr.skin_kind == 1)
        lab = self.hr.skin_label
        side = np.asarray(self.hr.skin_side)
        self.tip, self.nail = ({}, {})
        for g, js in GROUPS.items():
            if g == 'palm':
                continue
            d_ = skin[lab[skin] == js[2]]
            self.tip[g] = d_[np.isin(side[d_], (0, 4))]
            self.nail[g] = np.concatenate(
                [d_[~np.isin(side[d_], (0, 4))], np.flatnonzero((self.hr.skin_kind == 3) & (lab == js[2]))]
            )
        self.palm = skin[lab[skin] == 0]
        self.digit = {g: skin[np.isin(lab[skin], js)] for g, js in GROUPS.items() if g != 'palm'}
        hard = self.m.node_kind == 2
        jb = self.m.node_weights.argmax(1)
        self.bone = {g: np.flatnonzero(hard & np.isin(jb, js)) for g, js in GROUPS.items() if g != 'palm'}

    def root_t(self, tr):
        return np.asarray(tr, float).reshape(3) * self.M

    def rel_of(self, go, hp):
        go = np.asarray(go, float).reshape(3) * self.mir
        h = np.asarray(hp, float).reshape(15, 3) * self.mir
        return np.concatenate([Rot.from_rotvec(go).as_matrix()[None], Rot.from_rotvec(h).as_matrix()])

    def hp_of(self, rel):
        return (Rot.from_matrix(rel[1:]).as_rotvec() * self.mir).reshape(-1)

    def points(self, rel, root_t, rows):
        """The skin points of the given rows, world coordinates."""
        m = self.m
        Rw, Tw = m.global_transforms(rel, root=np.eye(3), root_t=root_t)
        A = np.concatenate([Rw.reshape(16, 9), Tw - np.einsum('jab,jb->ja', Rw, m.joints)], 1)
        B = m.node_weights[rows] @ A
        x = np.einsum('pab,pb->pa', B[:, :9].reshape(-1, 3, 3), m.nodes[rows]) + B[:, 9:]
        cw = m.joints[0] + root_t
        return (cw + self.sc * (x - cw)) * self.M

    def box(self, g, rel, seat=None):
        """A digit's allowed joint changes, and each joint's range."""
        ST = self.ST
        if g not in self.dofs:
            self.dofs[g] = digit_dofs(self.m, g)
        dofs = self.dofs[g]
        lims = ST.FLEX_MIN['thumb' if g == 'thumb' else 'finger']
        hims = ST.FLEX_MAX['thumb' if g == 'thumb' else 'finger']
        lo, hi, rng = (np.zeros(len(dofs)), np.zeros(len(dofs)), np.zeros(len(dofs)))
        for i, (j, ax, kind, seg) in enumerate(dofs):
            if kind == 'flex':
                th = float(Rot.from_matrix(rel[j]).as_rotvec() @ ax)
                a_ = lims[seg] if lims[seg] is not None else th - np.pi
                lo[i], hi[i] = (min(a_ - th, 0.0), max(hims[seg] - th, 0.0))
                rng[i] = hims[seg] - (lims[seg] if lims[seg] is not None else 0.0)
            else:
                dev = (
                    0.0
                    if seat is None
                    else float(Rot.from_matrix(rel[j]).as_rotvec() @ ax) - float(Rot.from_matrix(seat[j]).as_rotvec() @ ax)
                )
                lo[i], hi[i], rng[i] = (min(-ST.ABD_DEV_MAX - dev, 0.0), max(ST.ABD_DEV_MAX - dev, 0.0), 2 * ST.ABD_DEV_MAX)
        return (lo, hi, rng)


def soft_min(d, w=SOFT_MM * 0.001):
    """A smooth minimum."""
    m_ = float(d.min())
    return m_ - w * float(np.log(np.exp(-(d - m_) / w).sum()))


def touch_point(pm, g, rel, root_t, sd):
    """A pad's point nearest to the surface."""
    x = pm.points(rel, root_t, pm.tip[g])
    d = sd(x) * 1000.0
    w = np.exp(-(d - float(d.min())) / SOFT_MM)
    return w / float(w.sum()) @ x


def digit_out(pm, g, rel, root_t, sd, iters=10, seat=None):
    """A digit inside the surface brought out by the least motion of its own joints."""
    lo, hi, rng = pm.box(g, rel, seat)
    dofs = pm.dofs[g]
    nd = len(dofs)
    rel0 = rel
    rows = pm.digit[g]
    d0 = sd(pm.points(rel, root_t, rows))
    rows = rows[d0 < NEAR_MM * 0.001]
    if len(rows) == 0:
        return (rel, dict(in_mm=0.0, left_mm=0.0, moved_deg=0.0))
    wp = 0.05 / np.maximum(rng, 0.1)

    def apply(q):
        r_ = rel0.copy()
        for (j, ax, _, _), v in zip(dofs, q):
            if v != 0.0:
                r_[j] = r_[j] @ Rot.from_rotvec(v * ax).as_matrix()
        return r_

    def res(q):
        return np.concatenate([np.maximum(-sd(pm.points(apply(q), root_t, rows)) * 1000.0, 0.0), wp * q])

    q = np.zeros(nd)
    best = None
    for it in range(iters):
        r0 = res(q)
        cost = float(r0 @ r0)
        if best is None or cost < best[0] - 1e-12:
            best = (cost, q.copy())
        J = np.stack([(res(q + 0.002 * np.eye(nd)[c]) - r0) / 0.002 for c in range(nd)], 1)
        A = J.T @ J
        A = A + (0.001 * np.trace(A) / nd + 1e-09) * np.eye(nd)
        dq = -np.linalg.solve(A, J.T @ r0)
        mx = np.abs(dq).max()
        if mx > 0.2:
            dq *= 0.2 / mx
        q = np.clip(q + dq, lo, hi)
    r1 = res(q)
    if float(r1 @ r1) > best[0]:
        q = best[1]
    d1 = sd(pm.points(apply(q), root_t, rows))
    return (
        apply(q),
        dict(
            in_mm=round(float(-d0.min()) * 1000.0, 2),
            left_mm=round(float(max(-d1.min(), 0.0)) * 1000.0, 2),
            moved_deg=round(float(np.degrees(np.abs(q).max())), 1),
        ),
    )


def digit_on_surface(
    pm,
    g,
    rel,
    root_t,
    sd,
    gap_t,
    iters=6,
    nail_mm=NAIL_MM,
    pins=None,
    pin_depth=None,
    seat=None,
    max_step=None,
    gap_seat=None,
    stick=None,
):
    """A digit kept on the surface at its touch depth: its distal skin at the surface, its nail, back and sides
    out, its pad lying as in the grasp, by the least joint motion within the joints' ranges (damped Gauss-Newton)."""
    lo, hi, rng = pm.box(g, rel, seat)
    dofs = pm.dofs[g]
    nd = len(dofs)
    rel0 = rel
    tip, nail = (pm.tip[g], pm.nail[g])
    d0 = sd(pm.points(rel, root_t, np.concatenate([tip, nail])))
    near = NEAR_MM * 0.001
    tip = tip[d0[: len(tip)] < float(d0[: len(tip)].min()) + near]
    nail = nail[d0[len(pm.tip[g]) :] < near]
    npin = 0 if pins is None else len(pins)
    rows = np.concatenate([tip, nail] + ([np.asarray(pins)] if npin else []))
    nt, nn = (len(tip), len(nail))
    wp = 0.05 / np.maximum(rng, 0.1)
    pin_shift = 0.0 if gap_seat is None else (gap_t - gap_seat) * 1000.0

    def apply(q):
        r_ = rel0.copy()
        for (j, ax, _, _), v in zip(dofs, q):
            if v != 0.0:
                r_[j] = r_[j] @ Rot.from_rotvec(v * ax).as_matrix()
        return r_

    def stick_res(X, d):
        if stick is None or nt == 0:
            return np.zeros(0)
        A_, n_, to_part = stick
        w = np.exp(-(d[:nt] - float(d[:nt].min())) / SOFT_MM)
        e = (np.asarray(to_part((w / float(w.sum()) @ X[:nt])[None]), float).reshape(3) - A_) * 1000.0
        return STICK_W * (e - float(e @ n_) * n_)

    def res(q):
        X = pm.points(apply(q), root_t, rows)
        d = sd(X) * 1000.0
        c = soft_min(d[:nt] * 0.001) * 1000.0 - gap_t * 1000.0
        rn = np.maximum(gap_t * 1000.0 + nail_mm - d[nt : nt + nn], 0.0) if nn else np.zeros(0)
        rp = FLAT_W * (d[nt + nn :] - np.asarray(pin_depth) * 1000.0 - pin_shift) if npin else np.zeros(0)
        return (
            np.concatenate([[c], rn, rp, stick_res(X, d), wp * q]),
            c,
            float(d[nt : nt + nn].min()) - gap_t * 1000.0 if nn else np.inf,
        )

    q = np.zeros(nd)
    best = None
    for it in range(iters):
        r0, c0, n0 = res(q)
        cost = float(r0 @ r0)
        if best is None or cost < best[0] - 1e-12:
            best = (cost, q.copy(), c0, n0)
        if abs(c0) < 0.05 and n0 >= nail_mm - 1e-06 and (npin == 0) and (it > 0):
            break
        J = np.stack([(res(q + 0.002 * np.eye(nd)[c])[0] - r0) / 0.002 for c in range(nd)], 1)
        A = J.T @ J
        A = A + (0.001 * np.trace(A) / nd + 1e-09) * np.eye(nd)
        dq = -np.linalg.solve(A, J.T @ r0)
        mx = np.abs(dq).max()
        if mx > 0.2:
            dq *= 0.2 / mx
        q = np.clip(q + dq, lo, hi)
    r1, c1, n1 = res(q)
    if float(r1 @ r1) > best[0]:
        q, c1, n1 = (best[1], best[2], best[3])
    if max_step is not None and float(np.abs(q).max()) > max_step:
        q = q * (max_step / float(np.abs(q).max()))
        _, c1, n1 = res(q)
    out_ = dict(miss_mm=float(c1), nail_mm=float(n1), moved_deg=float(np.degrees(np.abs(q).max())))
    if stick is not None and nt:
        X_ = pm.points(apply(q), root_t, rows)
        out_['stick_mm'] = float(np.linalg.norm(stick_res(X_, sd(X_) * 1000.0)))
    return (apply(q), out_)


class Press:
    """The one-sided presses of FollowStepper."""

    def _press_setup(self):
        """The pressing pads of a one-sided contact (no two opposing contacts), or None for a grasp."""
        self._press_pm, self._press_Y = (None, None)
        if not self.press:
            return
        digits = [g for g in self.pins if g != 'palm']
        if getattr(self, 'hold', None):
            digits = [g for g in digits if g in self.hold['drive_groups']]
        elif not digits or 'palm' in self.pins or '__push' not in str((self.call.get('seat') or {}).get('cid', '')):
            return
        if not digits:
            return
        self._press_pm = PadModel(self.ST, self.is_r, self.scale)
        self._press_field = self.ST._grid(*self.sdf) if isinstance(self.sdf, tuple) else self.sdf
        self._press_rows = {g: self._press_pm.rows_m[np.asarray(self.pins[g], int)] for g in digits}
        self._press_seat = self._press_pm.rel_of(np.zeros(3), self.hp_seat)
        self._press_rate = np.radians(10.0)

    def _press_anchor__base(self, sp, pose_p):
        """The pads' depth and centre after a frame: what the next frame's digits hold."""
        pm = getattr(self, '_press_pm', None)
        if pm is None:
            return
        R_, t_ = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
        rel = pm.rel_of(sp['global_orient'], sp['hand_pose'])
        root_t = pm.root_t(sp['transl'])
        sd = lambda x: self._press_field.query((x - t_) @ R_)[0]
        if self._press_Y is None:
            ns = []
            for g in self._press_rows:
                _, n_ = self._press_field.query((pm.points(rel, root_t, self._press_rows[g]) - t_) @ R_)
                n_ = n_.mean(0)
                ns.append(n_ / max(float(np.linalg.norm(n_)), 1e-09))
            dots = [float(a_ @ b_) for i_, a_ in enumerate(ns) for b_ in ns[i_ + 1 :]]
            self.press_one_sided = min(dots) > 0.0 if dots else True
            if not self.press_one_sided:
                self._press_pm = None
                return
            self._press_pin0 = {g: sd(pm.points(rel, root_t, r)) for g, r in self._press_rows.items()}
            self._press_gap0 = {g: soft_min(sd(pm.points(rel, root_t, pm.tip[g]))) for g in self._press_rows}
            self._press_off0 = {
                g: min(
                    (float(sd(pm.points(rel, root_t, pm.nail[g])).min()) - soft_min(sd(pm.points(rel, root_t, pm.tip[g]))))
                    * 1000.0,
                    NAIL_MM,
                )
                for g in self._press_rows
            }
        self._press_Y = {g: soft_min(sd(pm.points(rel, root_t, pm.tip[g]))) for g in self._press_rows}
        A_ = getattr(self, '_press_A', None)
        if A_ is None:
            A_ = self._press_A = {}
        F_ = getattr(self, '_press_F', None) or {}
        for g in self._press_rows:
            y_ = (touch_point(pm, g, rel, root_t, sd) - t_) @ R_
            if g not in A_:
                A_[g] = y_
                continue
            n_ = self._press_field.query(A_[g][None])[1][0]
            n_ = n_ / max(float(np.linalg.norm(n_)), 1e-09)
            e_ = y_ - A_[g]
            e_ = e_ - float(e_ @ n_) * n_
            L_ = float(np.linalg.norm(e_))
            lim_ = 0.001 * float(self.mu) * float(F_.get(g, 0.0)) / 0.65
            if L_ > lim_:
                A_[g] = A_[g] + e_ * (1.0 - lim_ / max(L_, 1e-09))
        self._press_c = np.mean([pm.points(rel, root_t, r).mean(0) for r in self._press_rows.values()], axis=0)
        self._press_P = np.asarray(self.P_last, float).copy()

    def _press_step(self, f, go_b, tr_b, delta, P):
        """The pressing digits' joints for this frame: each pad stays on the surface where the hand carries the part, the
        pad lying as in the grasp, with the least joint motion."""
        pm, joint = (self._press_pm, self.joint)
        go_f, tr_f = offset_root(go_b, tr_b, delta, self.is_r, self.J0) if self.arm is not None else (go_b, tr_b)
        dT = np.asarray(P, float) @ np.linalg.inv(self._press_P)
        c_ = self._press_c
        u_ = joint.moves(c_)
        q_ = float(self.theta_prev) + float((dT[:3, :3] @ c_ + dT[:3, 3] - c_) @ u_ / max(float(u_ @ u_), 1e-12))
        if getattr(self, 'hold', None):
            q_ = float(self.theta_presc[min(int(self.hold_f), len(self.theta_presc) - 1)])
        lo_, hi_ = self.theta_range
        R_, t_ = joint.pose(float(np.clip(q_, lo_, hi_)))
        R_, t_ = (np.asarray(R_, float), np.asarray(t_, float))
        sd = lambda x: self._press_field.query((x - t_) @ R_)[0]
        rel = pm.rel_of(go_f, self.hp_cur)
        root_t = pm.root_t(tr_f)
        info = {}
        F_pr_ = getattr(self, '_press_F', None) or {}
        Rp0_ = np.asarray(joint.pose(float(self.theta_prev))[0], float)
        tilt_ = float(
            np.linalg.norm(
                self.Rot.from_matrix(
                    (Rp0_.T @ np.asarray(self._press_P, float)[:3, :3]).T @ (R_.T @ np.asarray(P, float)[:3, :3])
                ).as_rotvec()
            )
        )
        rate_pr_ = min(float(self._press_rate), max(np.radians(2.0), 2.0 * tilt_))
        for g, gap_t in self._press_Y.items():
            if gap_t > NEAR_MM * 0.001:
                continue
            tgt_pr_ = float(self.floor)
            if self.press_need:
                ni_pr_ = getattr(self, '_press_load_info', None) or {}
                if float(ni_pr_.get('theta_deg', 180.0)) < 90.0:
                    tgt_pr_ = max(tgt_pr_, float(ni_pr_.get('n_req') or 0.0) / max(1, len(self._press_Y)))
            gap_t = min(gap_t, 0.0) - min(max(0.001 * (tgt_pr_ - float(F_pr_.get(g, 0.0))) / 0.65, 0.0), 0.001)
            A_g_ = (getattr(self, '_press_A', None) or {}).get(g)
            st_ = None
            if A_g_ is not None:
                n_g_ = self._press_field.query(A_g_[None])[1][0]
                st_ = (A_g_, n_g_ / max(float(np.linalg.norm(n_g_)), 1e-09), lambda x: (x - t_) @ R_)
            rel, inf = digit_on_surface(
                pm,
                g,
                rel,
                root_t,
                sd,
                gap_t,
                pins=self._press_rows[g],
                pin_depth=self._press_pin0[g],
                nail_mm=self._press_off0[g],
                seat=self._press_seat,
                max_step=rate_pr_,
                gap_seat=self._press_gap0[g],
                stick=st_,
            )
            info[g] = {k: round(v, 2) for k, v in inf.items()}
        hp = pm.hp_of(rel)
        self.hp_cur = hp
        if self.hp_ref is not None:
            h = np.asarray(self.hp_ref, float).reshape(15, 3).copy()
            hn = hp.reshape(15, 3)
            for g in self._press_Y:
                for j in GROUPS[g]:
                    h[j - 1] = hn[j - 1]
            self.hp_ref = h.reshape(-1)
            if getattr(self, '_hp_ratchet', None) is not None:
                h2 = np.asarray(self._hp_ratchet, float).reshape(15, 3).copy()
                for g in self._press_Y:
                    for j in GROUPS[g]:
                        h2[j - 1] = hn[j - 1]
                self._hp_ratchet = h2.reshape(-1)
        self._press_info = info

    def _press_stop(self, f, sp, theta):
        """A press cannot pass through its surface: where a pressing digit's bone reaches it, the part gives way along
        its travel, up to where the plan has it."""
        pm = getattr(self, '_press_pm', None)
        if pm is None or not self._press_Y or self.joint.kind not in ('revolute', 'prismatic'):
            return theta
        joint = self.joint
        tp = np.asarray(self.theta_presc, float)
        n_ = len(tp)
        dir_ = float(np.sign(tp[-1] - tp[min(self.m0, n_ - 1)])) or 1.0
        fi_ = int(min(max(int(f), 0), n_ - 1))
        if dir_ * (float(tp[fi_]) - float(tp[max(fi_ - 1, 0)])) >= 0.0 and dir_ * (float(theta) - float(self.theta_prev)) < 0.0:
            self._press_stop_info = dict(no_pull=round(float(theta) - float(self.theta_prev), 5))
            theta = float(self.theta_prev)
        lim = float(tp[fi_])
        loc_ = np.abs(np.diff(tp[max(fi_ - 3, 0) : min(fi_ + 4, n_)]))
        step_ = 2.0 * (float(loc_.max()) if loc_.size else 0.0)
        if dir_ * (lim - (float(theta) + dir_ * step_)) > 0.0:
            lim = float(theta) + dir_ * step_
        rel = pm.rel_of(sp['global_orient'], sp['hand_pose'])
        root_t = pm.root_t(sp['transl'])
        x = pm.points(rel, root_t, np.concatenate([pm.bone[g] for g in self._press_Y]))
        clear = float(self.ST.BONE_CLEAR)
        th, th0, d0 = (float(theta), float(theta), None)
        for _ in range(4):
            if dir_ * (th - lim) >= 0.0:
                break
            R_, t_ = joint.pose(th)
            R_, t_ = (np.asarray(R_, float), np.asarray(t_, float))
            d, g = self._press_field.query((x - t_) @ R_)
            i = int(np.argmin(d))
            dm = float(d[i])
            d0 = dm if d0 is None else d0
            if dm >= clear:
                break
            n_w = R_ @ (g[i] / max(float(np.linalg.norm(g[i])), 1e-09))
            mv_ = joint.moves(x[i])
            rate = float(n_w @ mv_)
            if (
                abs(rate) < max(float(np.linalg.norm(mv_)) / np.sqrt(1.0 + float(self.mu) ** 2), 1e-06)
                or dir_ * (-(clear - dm) / rate) <= 0.0
            ):
                break
            th_n = th - (clear - dm) / rate
            th = lim if dir_ * (th_n - lim) > 0.0 else th_n
        if th != th0:
            q = (lambda v: float(np.degrees(v))) if joint.kind == 'revolute' else lambda v: float(v) * 1000.0
            self._press_stop_info = dict(bone_mm=round(float(d0) * 1000.0, 2), moved=round(q(th - th0), 3))
        return th

    def _press_anchor(self, sp, pose_p):
        """The pads' record with the offset that loads them toward the part's need."""
        if not self.press_load:
            return self._press_anchor__base(sp, pose_p)
        first = getattr(self, '_press_Y', None) is None
        self._press_anchor__base(sp, pose_p)
        pm = getattr(self, '_press_pm', None)
        if not (
            first
            and pm is not None
            and (getattr(self, '_press_Y', None) is not None)
            and (getattr(self, '_press_normal', None) is None)
        ):
            return
        R_, t_ = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
        rel = pm.rel_of(sp['global_orient'], sp['hand_pose'])
        root_t = pm.root_t(sp['transl'])
        ns, cs = ([], [])
        for g, rows in self._press_rows.items():
            X = (pm.points(rel, root_t, rows) - t_) @ R_
            _, n_ = self._press_field.query(X)
            n_ = np.asarray(n_, float).reshape(-1, 3).mean(0)
            ns.append(n_ / max(float(np.linalg.norm(n_)), 1e-09))
            cs.append(X.mean(0))
        nb = np.mean(ns, 0)
        self._press_normal = nb / max(float(np.linalg.norm(nb)), 1e-09)
        self._press_point = np.mean(cs, 0)
        self._press_offset_mm = 0.0

    def step__press_load(self, f, *a, **k):
        """step() with the pressing pads moved in toward the force the part needs."""
        if not self.press_load:
            return self.step__base(f, *a, **k)
        self._press_load_info = None
        out = self.step__base(f, *a, **k)
        info = getattr(self, '_press_load_info', None)
        if isinstance(out, dict) and isinstance(out.get('row'), dict) and (info is not None):
            out['row']['press_load'] = info
        return out
