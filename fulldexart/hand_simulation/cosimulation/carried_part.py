"""A part the hand carries freely (e.g. a lid lifted off its container): its pose, load and support.

The part rests on its support until the grip lifts it, then moves with the hand. At every frame the contact forces must be able to
carry its weight and inertia (contact_solve.grasp_hold_alpha): where they cannot, the part sags in the grip, at most 4 mm in all,
until they can, and after two frames without hold it falls.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation.arm import offset_root
from fulldexart.hand_simulation.cosimulation.bundle import FPS
from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, root_position


class CarriedPart:
    """The carried free part of FollowStepper."""

    def _lid_setup(self, pm, b):
        """A carried part's mass, centre and inertia, and its planned rotation over time."""
        J = self.joint
        V = np.asarray(self.PV, float)
        J.com_rest = np.asarray(pm.get('com_rest_world') or V.mean(0), float)
        J.free_eps = np.zeros(6)
        self.eps = np.zeros(6)
        self.lid_pose_prev = None
        self.lid_m = float(pm.get('mass_kg') or 0.1)
        D = V - J.com_rest
        C = (D[:, :, None] * D[:, None, :]).mean(0)
        self.lid_I_rest = self.lid_m * (np.trace(C) * np.eye(3) - C)
        dt = 1.0 / FPS
        Rm = np.asarray(b['part_T_world'], float)[:, :3, :3]
        n = len(Rm)
        w = np.zeros((n, 3))
        for i in range(n - 1):
            w[i] = Rot.from_matrix(Rm[i + 1] @ Rm[i].T).as_rotvec() / dt
        if n > 1:
            w[-1] = w[-2]
        self.lid_omega = w
        self.lid_alpha = np.gradient(w, dt, axis=0) if n > 2 else np.zeros_like(w)
        Tw = np.asarray(b['part_T_world'], float)
        cz = np.einsum('kij,j->ki', Tw[:, :3, :3], J.com_rest)[:, 2] + Tw[:, 2, 3]
        a0, a1 = (int(self.m0), int(min(self.m1, n) - 1))
        mid = (a0 + a1) // 2
        sup = np.zeros(n, bool)
        for k in range(n):
            sup[k] = k <= mid and cz[k] - cz[a0] < 0.003 or (k >= mid and cz[k] - cz[a1] < 0.003)
        self.lid_support = sup
        self.lid_fail, self.lid_drop_frame = (0, None)
        self.lid_phase, self.lid_mid = ('start', int(mid))
        self.lid_rest_pose = self.lid_drop_pose = None
        self.lid_rest_frame = self.lid_putdown_miss_mm = self.lid_putdown_gap_mm = None
        c_all = np.einsum('kij,j->ki', Tw[:, :3, :3], J.com_rest) + Tw[:, :3, 3]
        self.lid_sup_c = (c_all[a0].copy(), c_all[a1].copy())
        print(f'free part: resting (support) on {int(sup[a0 : a1 + 1].sum())} of {a1 - a0 + 1} manipulation frames', flush=True)
        print(
            f'free part: mass {self.lid_m:.3f} kg, inertia diag {np.round(np.diag(self.lid_I_rest), 5).tolist()} kg m2',
            flush=True,
        )

    def _lid_support_z(self, c):
        """The support height nearer to the part: where it was seated or where it is put down."""
        a, b = self.lid_sup_c
        c = np.asarray(c, float)
        return float(a[2] if np.linalg.norm(c[:2] - a[:2]) <= np.linalg.norm(c[:2] - b[:2]) else b[2])

    def _lid_set_pose(self, q, R, t):
        Rp, tp = self.joint._path_pose(q)
        c = Rp @ np.asarray(self.joint.com_rest, float) + tp
        Re = np.asarray(R, float) @ Rp.T
        d = np.asarray(t, float) - Re @ (tp - c) - c
        self.joint.free_eps = np.r_[Rot.from_matrix(Re).as_rotvec(), d]

    def _hand_T(self, go, tr):
        R = Rot.from_rotvec(np.asarray(go, float)).as_matrix()
        J0m = self.J0 if self.is_r else M_LEFT * self.J0
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = root_position(tr, self.is_r, self.J0) - R @ J0m
        return T

    def _lid_place(self, f, q, go_b, tr_b, delta):
        """A carried part's pose at frame f before the solve: on its start support, carried with the hand,
        resting at the end, or dropped."""
        com = np.asarray(self.joint.com_rest, float)
        sup = bool(self.lid_support[min(f, len(self.lid_support) - 1)])
        if self.lid_rest_pose is not None:
            self._lid_set_pose(q, *self.lid_rest_pose)
            return 'rest'
        if self.lid_drop_frame is not None:
            Rd, td = self.lid_drop_pose
            cd = Rd @ com + td
            tf = (f - self.lid_drop_frame) / FPS
            fall = min(4.905 * tf * tf, max(float(cd[2]) - self._lid_support_z(cd), 0.0))
            self._lid_set_pose(q, Rd, td + np.r_[0.0, 0.0, -fall])
            return 'dropped'
        if self.lid_phase == 'start':
            if sup or self.lid_pose_prev is None or getattr(self, 'root_last', None) is None:
                self.joint.free_eps = np.zeros(6)
                return 'start'
            self.lid_phase = 'air'
        T_hp = self._hand_T(*self.root_last)
        Rlp, tlp = self.lid_pose_prev
        T_lp = np.eye(4)
        T_lp[:3, :3] = np.asarray(Rlp, float)
        T_lp[:3, 3] = np.asarray(tlp, float)
        go_p, tr_p = offset_root(go_b, tr_b, delta, self.is_r, self.J0) if self.arm is not None else (go_b, tr_b)
        T_l = self._hand_T(go_p, tr_p) @ np.linalg.inv(T_hp) @ T_lp
        R_l, t_l = (T_l[:3, :3], T_l[:3, 3])
        if sup and f > self.lid_mid:
            Rp, tp = self.joint._path_pose(q)
            c_p = Rp @ com + tp
            c_l = R_l @ com + t_l
            if float(c_l[2]) <= float(c_p[2]) + 0.003:
                sh = np.r_[c_l[:2] - c_p[:2], 0.0]
                self.lid_rest_pose = (Rp.copy(), tp + sh)
                self.lid_putdown_miss_mm = float(np.linalg.norm(sh) * 1000.0)
                self.lid_putdown_gap_mm = 0.0
                self.lid_rest_frame = int(f)
                self._lid_set_pose(q, *self.lid_rest_pose)
                return 'rest'
        self._lid_set_pose(q, R_l, t_l)
        return 'air'

    def _lid_need(self, f, q):
        """The wrench the hand must put on the carried part at frame f (its weight and planned accelerations)."""
        t = self.tau_tab
        if t is not None and 'force_req_world' in t:
            fr = np.asarray(t['frames'], float)
            Fr = np.asarray(t['force_req_world'], float)
            F = np.array([np.interp(f, fr, Fr[:, k]) for k in range(3)])
        else:
            F = np.array([0.0, 0.0, 9.81 * self.lid_m])
        Rp, _ = self.joint._path_pose(q)
        I = Rp @ self.lid_I_rest @ Rp.T
        i = int(np.clip(f, 0, len(self.lid_omega) - 1))
        w, al = (self.lid_omega[i], self.lid_alpha[i])
        return (F, I @ al + np.cross(w, I @ w))
