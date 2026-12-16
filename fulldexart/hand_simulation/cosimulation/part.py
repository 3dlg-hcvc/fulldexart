"""The moving part: its joint and its resistance along it.

Joint is the part's motion (a revolute or prismatic joint, or a recorded path); PartModel gives the force the hand must put
along the joint to move the part: inertia, friction, gravity and springs, from the part model of the bundle.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp


def rot_about(axis, point, theta):
    """The rotation by theta (rad, right-handed) about the line through point along axis, as (R, t)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    R = Rot.from_rotvec(theta * a).as_matrix()
    p = np.asarray(point, float)
    return (R, p - R @ p)


def _only_groups(ev, tk, groups):
    """An evaluation with only the contacts of the given finger groups kept."""
    nd = ev.get('node') if ev is not None else None
    if groups is None or nd is None or nd.get('x') is None:
        return ev
    keep = np.isin(np.asarray(nd['group']), [tk.group_names.index(g) for g in groups])
    n = len(keep)
    return dict(ev, node={k: np.asarray(v)[keep] if hasattr(v, '__len__') and len(v) == n else v for k, v in nd.items()})


class Joint:
    """The part's joint. revolute: q is the angle about axis_dir through axis_point (rad, right-handed); prismatic: q is the
    slide along axis_dir (m); path: q indexes the part's recorded poses. pose(q) gives (R, t) moving the part's rest points; moves(x)
    a part point's velocity per unit q; drive(tracker, evaluation) the contact's generalised force on the part along +q;
    hand_motion(d) moves the hand as the part moving by +d would relative to it."""

    def __init__(self, kind, axis_point, axis_dir, q0=0.0, table=None):
        if kind not in ('revolute', 'prismatic', 'path'):
            raise ValueError(f'joint type {kind!r}: revolute, prismatic or path')
        self.kind = kind
        self.p = np.asarray(axis_point, float)
        self.a = np.asarray(axis_dir, float) / np.linalg.norm(axis_dir)
        self.q_cur = None
        if kind == 'path':
            q_, T_ = table
            q_ = np.asarray(q_, float)
            T_ = np.asarray(T_, float)
            keep = np.r_[True, np.diff(q_) > 1e-09]
            self.tq, self.tT = (q_[keep], T_[keep])
            self._slerp = Slerp(self.tq, Rot.from_matrix(self.tT[:, :3, :3])) if len(self.tq) > 1 else None
            self.q_cur = float(self.tq[0])
        self.q0 = float(q0)

    def pose(self, q):
        """(R, t) moving the part's rest points to their place at q."""
        if self.kind == 'path':
            if getattr(self, 'free_eps', None) is not None and getattr(self, 'com_rest', None) is not None:
                return self.compose(q, self.free_eps, remember=True)
            return self._path_pose(q, remember=True)
        if self.kind == 'revolute':
            return rot_about(self.a, self.p, q - self.q0)
        return (np.eye(3), (float(q) - self.q0) * self.a)

    def compose(self, q, eps, remember=False):
        """The pose at q moved by eps: a rotation about the planned centre of mass, then a world translation."""
        Rp, tp = self._path_pose(q, remember=remember)
        c = Rp @ np.asarray(self.com_rest, float) + tp
        e = np.asarray(eps, float)
        Re = Rot.from_rotvec(e[:3]).as_matrix()
        return (Re @ Rp, Re @ (tp - c) + c + e[3:])

    def _path_pose(self, q, remember=False):
        q = float(np.clip(q, self.tq[0], self.tq[-1]))
        if remember:
            self.q_cur = q
        if self._slerp is None:
            return (self.tT[0][:3, :3].copy(), self.tT[0][:3, 3].copy())
        Rm = self._slerp([q]).as_matrix()[0]
        t = np.array([np.interp(q, self.tq, self.tT[:, i, 3]) for i in range(3)])
        return (Rm, t)

    def _path_velocity(self, x, h=0.001):
        q = self.q_cur if self.q_cur is not None else float(self.tq[0])
        Rc, tc = self._path_pose(q)
        x_rest = (np.asarray(x, float) - tc) @ Rc
        lo, hi = (max(q - h, self.tq[0]), min(q + h, self.tq[-1]))
        if hi - lo < 1e-12:
            return np.zeros_like(np.asarray(x, float))
        R1, t1 = self._path_pose(lo)
        R2, t2 = self._path_pose(hi)
        return (x_rest @ R2.T + t2 - (x_rest @ R1.T + t1)) / (hi - lo)

    def moves(self, x):
        """The velocity per unit q of the part's points now at x."""
        if self.kind == 'path':
            return self._path_velocity(x)
        if self.kind == 'revolute':
            return np.cross(self.a, np.asarray(x, float) - self.p)
        return self.a.copy()

    def lever(self, x):
        """The distance a part point moves per unit q."""
        if self.kind == 'path':
            return float(np.linalg.norm(self.moves(x))) or 1.0
        return float(np.linalg.norm(self.moves(x))) if self.kind == 'revolute' else 1.0

    def hand_motion(self, d):
        """(R, t) moving the hand as the part moving by +d would relative to it."""
        if self.kind == 'path':
            q = self.q_cur if self.q_cur is not None else float(self.tq[0])
            R1, t1 = self._path_pose(q)
            R2, t2 = self._path_pose(q + d)
            Rr = R2 @ R1.T
            tr = t2 - Rr @ t1
            return (Rr.T, -Rr.T @ tr)
        if self.kind == 'revolute':
            return rot_about(self.a, self.p, -d)
        return (np.eye(3), -float(d) * self.a)

    def drive(self, tk, ev, mu=None):
        """The contact's generalised force on the part along +q (a moment about the axis or a force along it): in total,
        its normal part, and the friction it could carry."""
        ev = _only_groups(ev, tk, getattr(self, 'drive_groups', None))
        if self.kind == 'revolute':
            return tk.moment_about(ev, self.p, self.a, mu)
        if self.kind == 'path':
            out = dict(drive_normal=0.0, drive_total=0.0, friction_capacity=0.0, groups={})
            nd = ev.get('node') if ev is not None else None
            if nd is None or nd.get('x') is None or (not len(nd['x'])):
                return out
            f = -np.asarray(nd['force'], float)
            fn = -np.asarray(nd['normal_force'], float)
            n = np.asarray(nd['normal'], float)
            mv = self._path_velocity(np.asarray(nd['x'], float))
            mvn = np.linalg.norm(mv, axis=1, keepdims=True)
            u = mv / np.maximum(mvn, 1e-12)
            pt = u - (n * u).sum(1, keepdims=True) * n
            cap = (tk.mu if mu is None else float(mu)) * np.linalg.norm(fn, axis=1) * np.linalg.norm(pt, axis=1)
            out.update(drive_total=float((f * u).sum()), drive_normal=float((fn * u).sum()), friction_capacity=float(cap.sum()))
            return out
        out = dict(drive_normal=0.0, drive_total=0.0, friction_capacity=0.0, groups={})
        nd = ev.get('node') if ev is not None else None
        if nd is None:
            return out
        f = -np.asarray(nd['force'], float)
        fn = -np.asarray(nd['normal_force'], float)
        n = np.asarray(nd['normal'], float)
        pt = self.a[None] - (n @ self.a)[:, None] * n
        cap = (tk.mu if mu is None else float(mu)) * np.linalg.norm(fn, axis=1) * np.linalg.norm(pt, axis=1)
        out.update(
            drive_total=float((f @ self.a).sum()), drive_normal=float((fn @ self.a).sum()), friction_capacity=float(cap.sum())
        )
        for i, g in enumerate(tk.group_names):
            sel = nd['group'] == i
            if sel.any():
                out['groups'][g] = dict(
                    drive_normal=float((fn[sel] @ self.a).sum()),
                    drive_total=float((f[sel] @ self.a).sum()),
                    friction_capacity=float(cap[sel].sum()),
                )
        return out


def call_joint(call):
    """The bundle's joint: its type from the part model, its axis from the bundle."""
    if call.get('joint') is None:
        b = call['b']
        kind = json.loads((Path(call['dir']) / 'part_model.json').read_text(encoding='utf-8')).get('joint', 'revolute')
        call['joint'] = Joint(
            kind, b['axis_point_world'], b['axis_dir_world'], q0=_theta_start(b), table=_path_table(b) if kind == 'path' else None
        )
        if call.get('hold'):
            call['joint'].drive_groups = tuple(call['hold']['drive_groups'])
    return call['joint']


def _path_table(b):
    return (np.asarray(b['theta'], float).reshape(-1), np.asarray(b['part_T_world'], float))


def _theta_start(b):
    try:
        return float(np.asarray(b['theta'], float).reshape(-1)[0])
    except Exception:
        return 0.0


class PartModel:
    """The part's resistance along its joint: the torque about (or force along) the axis that moves it as planned,
    tau = I a + tau_c tanh(w / w0) + visc w - tau_gravity(q) - tau_spring(q) + tau_table(q) (inertia, Coulomb and viscous
    friction, gravity, springs and an optional position-dependent resistance such as a latch), from part_model.json. Prismatic
    parts use the same terms in translation."""

    def __init__(self, spec, axis_point, axis_dir, q0=0.0):
        self.q0 = float(q0)
        self.kind = spec.get('joint', 'revolute')
        self.m = float(spec['mass_kg'])
        self.g = np.asarray(spec.get('g_world', (0.0, 0.0, -9.81)), float)
        self.p = np.asarray(axis_point, float)
        self.a = np.asarray(axis_dir, float) / np.linalg.norm(axis_dir)
        if self.kind == 'prismatic':
            self.I = self.m
            self.tau_c = float(spec['F_c_N'])
            self.visc = float(spec.get('visc_Ns_per_m', 1.0))
            self.k_s = float(spec.get('k_s_N_per_m', 0.0))
            self.omega0 = float(spec.get('v0_m_s', 0.002))
            tab = spec.get('f_table')
            self.tab = None if not tab else (np.asarray(tab['s'], float), np.asarray(tab['f'], float))
            return
        self.com0 = np.asarray(spec['com_rest_world'], float)
        self.I = float(spec['I_kgm2'])
        self.tau_c = float(spec['tau_c_Nm'])
        self.visc = float(spec.get('visc', 0.02))
        self.k_s = float(spec.get('k_s_Nm_per_rad', 0.0))
        self.omega0 = np.radians(float(spec.get('omega0_deg_s', 2.0)))
        tab = spec.get('tau_table')
        self.tab = None if not tab else (np.asarray(tab['theta'], float), np.asarray(tab['tau'], float))

    def tau_gravity(self, theta):
        """The torque of gravity about the hinge (or along the slide) at q."""
        if self.kind == 'prismatic':
            return float(self.m * self.g @ self.a)
        R, t = rot_about(self.a, self.p, theta - self.q0)
        com = R @ self.com0 + t
        return float(np.cross(com - self.p, self.m * self.g) @ self.a)

    def tau_req(self, theta, omega, alpha):
        """The torque (or force) along +q that moves the part with speed w and acceleration a at q."""
        extra = 0.0 if self.tab is None else float(np.interp(theta, self.tab[0], self.tab[1]))
        return (
            self.I * alpha
            + self.tau_c * np.tanh(omega / self.omega0)
            + self.visc * omega
            - self.tau_gravity(theta)
            + self.k_s * (theta - self.q0)
            + extra
        )
