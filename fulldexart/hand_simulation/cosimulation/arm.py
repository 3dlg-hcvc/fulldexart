"""The arm and wrist that hold the hand on the body's motion (the compliant wrist of the simulation).

The hand may leave the body's palm path by a small offset (a rotation about the wrist and a translation) against the arm's
spring. WristRangeArm adds the wrist's comfortable range and its range of motion (fulldexart.hand_simulation.wrist_range), and
the arm's expected load lets a steady force be carried on the path.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation.bundle import FPS
from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, root_position


class ArmModel:
    """The arm and wrist as a spring holding the hand on the body's palm path: the hand may leave the path by an
    offset delta (a rotation vector about the wrist, a translation) against a translational stiffness K_t (2000 N/m) and a rotational
    stiffness K_r (10 N m/rad), stiffening as the wrist nears its range per axis by (1 + (w / cap)^4). expect() carries the
    expected load of the frame (the part's need) so that a steady force does not move the hand off the path; damping acts on the
    offset's rate."""

    def __init__(self, k_t=2000.0, k_r=10.0, cap_deg=20.0, beta=0.5):
        self.k_t, self.k_r = (float(k_t), float(k_r))
        self.axes = np.eye(3)
        self.caps = np.radians(np.full((3, 2), float(cap_deg)))
        self.beta = float(beta)
        self.w_exp = np.zeros(6)
        self.tau_d, self.dt, self.delta_prev = (0.0, 1.0 / FPS, np.zeros(6))

    def set_damping(self, tau_d, dt=1.0 / FPS):
        """The arm's viscosity: damping time tau_d (s), frame time dt."""
        self.tau_d, self.dt = (float(tau_d), float(dt))

    def _damp(self, delta):
        v = (np.asarray(delta, float) - self.delta_prev) / self.dt
        return (-self.tau_d * self.k_t * v[3:], -self.tau_d * self.k_r * v[:3])

    def expect(self, w_contact):
        """The load the arm carries next frame without leaving its path: the expected load moves toward the given wrench
        on the hand (or a feed-forward load), so a steady force stays on the path and the spring answers the rest."""
        self.w_exp = self.w_exp + self.beta * (np.asarray(w_contact, float) - self.w_exp)

    def set_frame(self, f, palm_T=None, forearm_T=None):
        """The frame's forearm and palm (the caller's, else the bundle's)."""

    def _rot(self, w):
        wi = self.axes @ np.asarray(w, float)
        cap = np.where(wi >= 0, self.caps[:, 0], self.caps[:, 1])
        s4 = (wi / cap) ** 4
        return (self.k_r * wi * (1.0 + s4), self.k_r * (1.0 + 5.0 * s4), np.abs(wi) / cap)

    def wrench(self, delta):
        """The arm's force and torque on the hand at an offset from the path."""
        ti, _, _ = self._rot(delta[:3])
        F, T = (-self.k_t * np.asarray(delta[3:], float) - self.w_exp[:3], -(self.axes.T @ ti) - self.w_exp[3:])
        if self.tau_d > 0:
            Fd, Td = self._damp(delta)
            F, T = (F + Fd, T + Td)
        return (F, T)

    def jacobian(self, delta):
        """d(arm force, torque) / d(offset) (6 x 6, force rows first)."""
        _, ki, _ = self._rot(delta[:3])
        J = np.zeros((6, 6))
        J[:3, 3:] = -self.k_t * np.eye(3)
        J[3:, :3] = -(self.axes.T @ np.diag(ki) @ self.axes)
        if self.tau_d > 0:
            J[:3, 3:] -= self.tau_d * self.k_t / self.dt * np.eye(3)
            J[3:, :3] -= self.tau_d * self.k_r / self.dt * np.eye(3)
        return J

    def margin_used(self, delta):
        """The share of the wrist's range an offset uses."""
        return float(self._rot(delta[:3])[2].max())


class WristRangeArm(ArmModel):
    """ArmModel with the wrist's own range: the rotation of the hand relative to the forearm splits into a twist
    about the forearm and two swings, with a comfortable band and a range of motion per component
    (fulldexart.hand_simulation.wrist_range). Leaving the comfortable band is stiffer; the range of motion is not passed, whatever the
    path asks."""

    def __init__(self, wr, side, forearm_T, palm_T, k_t=2000.0, k_r=10.0, k_c=6.0, k_h=60.0, beta=0.5):
        super().__init__(k_t, k_r, beta=beta)
        self.wr, self.side, self.k_c, self.k_h = (wr, side, float(k_c), float(k_h))
        self.forearm_T, self.palm_T = (np.asarray(forearm_T, float), np.asarray(palm_T, float))
        self.f = None

    def _L(self, W):
        Rc = Rot.from_rotvec(np.asarray(W, float).reshape(-1, 3)).as_matrix() @ self.Rp
        return np.einsum('ji,njk->nik', self.Rf, Rc)

    def _margins(self, W):
        L = self._L(W)
        out = []
        for band in ('comfort', 'rom'):
            m, mt = self.wr.margins(L, self.side, band)
            out += [m.reshape(len(L), 6), mt.reshape(len(L), 1)]
        return np.concatenate(out, 1)

    def set_frame(self, f, h=np.radians(0.5), palm_T=None, forearm_T=None):
        self.f = f
        self.Rf = np.asarray(self.forearm_T[f] if forearm_T is None else forearm_T, float)[:3, :3]
        self.Rp = np.asarray(self.palm_T[f] if palm_T is None else palm_T, float)[:3, :3]
        M = self._margins(np.concatenate([np.zeros((1, 3)), np.eye(3) * h, -np.eye(3) * h]))
        self.m0 = M[0]
        self.G = np.radians((M[1:4] - M[4:7]).T / (2 * h))
        self.kv = np.r_[[self.k_c] * 7, [self.k_h] * 7]
        self.comfort = np.r_[[True] * 7, [False] * 7]
        self.gc0 = self._grad(np.zeros(3), self.comfort)

    def _short(self, w):
        return np.minimum(np.radians(self.m0) + self.G @ np.asarray(w, float), 0.0)

    def _grad(self, w, sel):
        k = np.where(sel, self.kv, 0.0)
        return self.G.T @ (k * self._short(w))

    def wrench(self, delta):
        w = np.asarray(delta[:3], float)
        g = self._grad(w, self.comfort) - self.gc0 + self._grad(w, ~self.comfort)
        F, T = (-self.k_t * np.asarray(delta[3:], float) - self.w_exp[:3], -(self.k_r * w + g) - self.w_exp[3:])
        if self.tau_d > 0:
            Fd, Td = self._damp(delta)
            F, T = (F + Fd, T + Td)
        return (F, T)

    def jacobian(self, delta):
        act = (self._short(delta[:3]) < 0).astype(float)
        H = self.G.T @ ((self.kv * act)[:, None] * self.G)
        J = np.zeros((6, 6))
        J[:3, 3:] = -self.k_t * np.eye(3)
        J[3:, :3] = -(self.k_r * np.eye(3) + H)
        if self.tau_d > 0:
            J[:3, 3:] -= self.tau_d * self.k_t / self.dt * np.eye(3)
            J[3:, :3] -= self.tau_d * self.k_r / self.dt * np.eye(3)
        return J

    def report(self, delta):
        """The wrist's rotation components and least margins at the offset and on the body's path (deg)."""
        out = {}
        for key, w in (('path', np.zeros(3)), ('hand', np.asarray(delta[:3], float))):
            L = self._L(w)
            c = self.wr.components(L, self.side)[0]
            mc, mtc = self.wr.margins(L, self.side, 'comfort')
            mr, mtr = self.wr.margins(L, self.side, 'rom')
            out[key] = dict(
                components_deg=np.round(c, 2).tolist(),
                comfort_margin_deg=float(min(mc.min(), mtc.min())),
                rom_margin_deg=float(min(mr.min(), mtr.min())),
            )
        return out

    def margin_used(self, delta):
        return -self.report(delta)['hand']['rom_margin_deg']


def offset_root(go, tr, delta, is_rhand, J0):
    """The settle's root (go, transl) moved by the offset delta: a rotation about the wrist joint, then a translation."""
    R = Rot.from_rotvec(np.asarray(delta[:3], float)).as_matrix() @ Rot.from_rotvec(np.asarray(go, float)).as_matrix()
    p = root_position(tr, is_rhand, J0) + np.asarray(delta[3:], float)
    return (Rot.from_matrix(R).as_rotvec(), p - (J0 if is_rhand else M_LEFT * J0))
