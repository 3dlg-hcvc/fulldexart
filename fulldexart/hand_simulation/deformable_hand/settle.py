"""Settling a grasp with the deformable hand: from a MANO pose and a part, each listed finger closes (and the palm
presses, when listed) until its contact force reaches a target.

    r = settle(global_orient, hand_pose, transl, part_vertices, part_faces, pins={'thumb': [744, ...], 'index': [...]},
               is_rhand=True, mode='learned')
    r['groups']['index']['force_n'], r['mano_vertices_deformed'], r['settled_pose']

mode='learned' uses the learned contact law (learned_contact.py), mode='fem' the finite element solve (fem.py); both report per
finger group the force and contact area, the skin at the 778 MANO vertices (world, deformed), each pinned vertex's gap to the
part and the settled MANO pose. Conventions: the MANO pose as stored (global_orient, hand_pose 45 axis-angle, transl);
add_mean adds MANO's mean hand pose; left hands are mirrored into the right-hand model. The part is a triangle mesh sampled into
a signed distance grid, or a given grid (origin, spacing, values) in metres. Tracker evaluates the contact at given poses with
the stick history of a moving contact (evaluate, evaluate_batch).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand import obstacles
from fulldexart.hand_simulation.deformable_hand.grasp_solve import lerp_flex, posed, run
from fulldexart.hand_simulation.deformable_hand.hand_region import HandRegions
from fulldexart.hand_simulation.deformable_hand.learned_contact import DEV, MAX_NODES, ContactHistory, LearnedContact
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS
from fulldexart.hand_simulation.deformable_hand.retarget import Mano, rel_rotations

FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
SQUEEZE = 1.12
STEP_FAR = 0.08
MOVE_NEAR = 0.0003
MOVE_TOUCH = 0.00015
PIN_FAR = 0.001
PIN_DAMP = 0.001
PIN_MAX_ROT = np.radians(2.0)
PIN_MOVES = 150
BONE_CLEAR = 0.0005
NAIL_SKIN_CLEAR = 5e-05
START_CLEAR = 0.0003
FREE_TARGET = 0.5
PALM_PRESS = 0.002
P_ON_KPA = 2.0
PIN_REACH = 0.003
FEM_CLEAR = 5e-05
RAMP_STEP = 0.00015
J_NEAR = 0.003
PROJECT_RINGS = 3
PROJECT_ITERS = 5
PROJECT_TOL = 1e-05
DEEP_PROBE = 0.0002
PROBE_AWAY = 0.0005
PROBE_AWAY_STEPS = 30
NORMAL_REC = 0.0003
NORMAL_KEEP = float(np.cos(np.radians(45.0)))
NORMAL_FORGET = 0.001
STALL_MOVES = 10
STALL_GAIN = 5e-05
WARM_MOVES = 40
KEEPOUT_TOL = 5e-05
RIGID_TOL = 0.0001
NAIL_BAND = 0.0005
NAIL_ROWS = 8
NAIL_W = 25.0
FLEX_MIN = {'finger': (-0.3, -0.05, -0.05), 'thumb': (None, -0.2, -0.05)}
FLEX_MAX = {'finger': (1.6, 1.95, 1.4), 'thumb': (0.9, 1.1, 1.4)}
ABD_DEV_MAX = 0.35
OVER_HOLD = 8
OVER_GAIN = 0.0001
_CACHE = {}


def lbs_fast(points, weights, Rw, Tw, joints):
    A = np.concatenate([Rw.reshape(16, 9), Tw - np.einsum('jab,jb->ja', Rw, joints)], 1)
    B = weights @ A
    return np.einsum('pab,pb->pa', B[:, :9].reshape(-1, 3, 3), points) + B[:, 9:]


def _posed_skin(m, pose):
    Rw, Tw = m.global_transforms(pose[0], root=np.eye(3), root_t=pose[1])
    X = m.nodes[: m.n_skin]
    x = lbs_fast(X, m.node_weights[: m.n_skin], Rw, Tw, m.joints)
    nb = m.node_bone[: m.n_skin]
    rig = nb >= 0
    if rig.any():
        bj = m.bone_joint[nb[rig]]
        x[rig] = np.einsum('pab,pb->pa', Rw[bj], X[rig] - m.joints[bj]) + Tw[bj]
    return x


def hand_regions():
    """The hand tissue model and its regions (HandRegions), made once."""
    if 'hr' not in _CACHE:
        _CACHE['hr'] = HandRegions()
    return _CACHE['hr']


def _lc(role):
    key = ('lc', role)
    if key not in _CACHE:
        _CACHE[key] = LearnedContact(role, hr=hand_regions())
    return _CACHE[key]


def skin_model():
    """The hand model's skin as arrays: rest vertices, skinning weights, joints and the MANO vertices' rows."""
    hr = hand_regions()
    m = hr.model
    out = dict(
        X=m.skin_vertices.copy(),
        W=m.node_weights[: m.n_skin].copy(),
        J=m.joints.copy(),
        parents=np.asarray(m.parents).copy(),
        mano_rows=np.asarray(m.mano_rows[:778]).copy(),
        usable=(hr.skin_kind == 1) & ~hr.wrist_cap[: m.n_skin],
    )
    return out


def _mano():
    if 'mano' not in _CACHE:
        _CACHE['mano'] = Mano()
    return _CACHE['mano']


class _Mirrored:
    """A field mirrored in x: a left hand seen in the right-hand model."""

    def __init__(self, base):
        self.base = base

    def query(self, x):
        d, g = self.base.query(np.asarray(x) * [-1.0, 1.0, 1.0])
        return (d, g * [-1.0, 1.0, 1.0])

    def query_t(self, x):
        key = (x.device, x.dtype)
        if getattr(self, '_tc', (None,))[0] != key:
            self._tc = (key, torch.as_tensor([-1.0, 1.0, 1.0], dtype=x.dtype, device=x.device))
        M = self._tc[1]
        d, g = self.base.query_t(x * M)
        return (d, g * M)


class _Scaled:
    """A field scaled about a centre: a part seen by a hand of another size."""

    def __init__(self, base, c, s):
        self.base, self.c, self.s = (base, np.asarray(c, float), float(s))

    def query(self, x):
        d, g = self.base.query(self.c + self.s * (np.asarray(x) - self.c))
        return (d / self.s, g)

    def query_t(self, x):
        key = (x.device, x.dtype)
        if getattr(self, '_tc', (None,))[0] != key:
            self._tc = (key, torch.as_tensor(self.c, dtype=x.dtype, device=x.device))
        c = self._tc[1]
        d, g = self.base.query_t(c + self.s * (x - c))
        return (d / self.s, g)


def _deep_ok(obj, x, d, g, m=DEEP_PROBE):
    ok = np.ones(len(x), bool)
    inside = np.flatnonzero(d < 0)
    if len(inside):
        n = g[inside] / np.maximum(np.linalg.norm(g[inside], axis=1, keepdims=True), 1e-12)
        d1 = obj.query(x[inside] - m * n)[0]
        d2 = obj.query(x[inside] - 2.0 * m * n)[0]
        ok[inside] = (d1 <= d[inside] - 0.5 * m) & (d2 <= d[inside] - m)
    return ok


class _Grown:
    """A field with its surface moved inward by delta."""

    def __init__(self, base, delta=0.0):
        self.base, self.delta = (base, float(delta))

    def query(self, x):
        d, g = self.base.query(x)
        return (d + self.delta, g)

    def query_t(self, x):
        d, g = self.base.query_t(x)
        return (d + self.delta, g)


def _hold_rows(group_label, base):
    if getattr(base, 'fixed', None) is None:
        return None
    return ~np.isin(group_label, [j for g in base.drive_groups for j in GROUPS[g]])


class _RowField:
    def __init__(self, part, fixed, rows):
        self.part, self.fixed, self.rows = (part, fixed, rows)

    def query(self, x):
        d, g = self.part.query(x)
        df, gf = self.fixed.query(np.asarray(x)[self.rows])
        d, g = (np.array(d), np.array(g))
        d[self.rows], g[self.rows] = (df, gf)
        return (d, g)


class _Posed:
    """A field moved rigidly by (R, t)."""

    def __init__(self, base, R, t):
        self.base, self.R, self.t = (base, np.asarray(R, float), np.asarray(t, float))
        self.fixed = getattr(base, 'fixed', None)

    def query(self, x):
        d, g = self.base.query((np.asarray(x) - self.t) @ self.R)
        g = g @ self.R.T
        if self.fixed is not None:
            df, gf = self.fixed.query(np.asarray(x))
            use = df < d
            d, g = (np.where(use, df, d), np.where(use[:, None], gf, g))
        return (d, g)

    def query_t(self, x):
        key = (x.device, x.dtype)
        if getattr(self, '_tc', (None,))[0] != key:
            self._tc = (
                key,
                torch.as_tensor(self.R, dtype=x.dtype, device=x.device),
                torch.as_tensor(self.t, dtype=x.dtype, device=x.device),
            )
        R, t = (self._tc[1], self._tc[2])
        d, g = self.base.query_t((x - t) @ R)
        g = g @ R.T
        if self.fixed is not None:
            df, gf = self.fixed.query_t(x)
            use = df < d
            d, g = (torch.where(use, df, d), torch.where(use[:, None], gf, g))
        return (d, g)


class Closure:
    """The closing of one hand: per step each finger moves its pinned vertices toward the part along its inward normal by
    damped least squares over its joints, and the wrist presses the palm; a group stops at its target force, backs off past its
    limit, and a step that fails or pushes the nail or a bone into the part is taken back."""

    W_DOF = {'flex': 1.0, 'abd': 4.0, 'twist': 8.0}

    def __init__(self, hr, obj, rel_open, rel_g, root_t, D, a_dir, start, top, targets, pins=None):
        self.R, self.m, self.obj, self.hr = (Rotation, hr.model, obj, hr)
        self.rel_open, self.root_t, self.D, self.a_dir = (rel_open, root_t, D, a_dir)
        self.d = Rotation.from_matrix(np.einsum('jba,jbc->jac', rel_open, rel_g)).as_rotvec()
        self.group = ['root'] * 16
        for g in FINGERS:
            for j in GROUPS[g]:
                self.group[j] = g
        m = self.m
        usable = hr.skin_kind == 1
        self.sel = {g: np.flatnonzero(usable & np.isin(hr.skin_label, GROUPS[g])) for g in FINGERS}
        self.sel['root'] = np.flatnonzero(usable)
        hard = m.node_kind == 2
        jb = m.node_weights.argmax(1)
        self.hard = {g: np.flatnonzero(hard & np.isin(jb, GROUPS[g])) for g in FINGERS}
        self.hard['root'] = np.flatnonzero(hard)
        nail_skin = np.flatnonzero(hr.skin_kind == 3)
        self.nail_skin = {g: nail_skin[np.isin(hr.skin_label[nail_skin], GROUPS[g])] for g in FINGERS}
        self.nail_skin['root'] = nail_skin
        self.s, self.top, self.targets = (dict(start), dict(top), dict(targets))
        self.blocked = {g: False for g in FINGERS + ('root',)}
        self.history = []
        self.pins = {g: np.asarray(v, int) for g, v in (pins or {}).items() if g in FINGERS and len(v)}
        self.rel = self._path_rel(self.s)
        self.dofs = {}
        for g in self.pins:
            cols = []
            for seg, j in enumerate(GROUPS[g]):
                fg = g
                k = m.flexion_axis(fg, seg)
                js = GROUPS[g]
                child = m.joints[js[seg + 1]] if seg < 2 else m.tips[fg]
                a = child - m.joints[j]
                a = a / np.linalg.norm(a)
                dd = np.cross(a, k)
                cols.append((j, k, 'flex'))
                if seg == 0 or (g == 'thumb' and seg == 1):
                    cols.append((j, dd, 'abd'))
                if g == 'thumb' and seg == 0:
                    cols.append((j, a, 'twist'))
            self.dofs[g] = cols
        self.ramp = None
        self.unsolved = set()
        self.one_at_a_time = False
        self._undo, self._notes = (None, {})
        self._round, self._last_single = (set(), None)
        self.rigid_skin = None
        self._rigid_by = {}
        self.pin_n0 = {g: np.full((len(v), 3), np.nan) for g, v in self.pins.items()}
        self.pin_depth = {g: [] for g in self.pins}
        self.over_d = {g: [] for g in FINGERS}
        self.root_hold = None
        self.start_inside = set()
        self.keepout, self.ko_floor = (None, {})
        self.rigid_floor = {}
        self.frozen = set()
        self.no_close = set()
        self.posture = None
        self.posture_off = set()
        self.rom, self.rom_ref = (False, None)
        self.backoff = 'dls'

    def _path_rel(self, s):
        sj = np.array([s.get(g, 1.0) for g in self.group])
        return np.einsum('jab,jbc->jac', self.rel_open, self.R.from_rotvec(sj[:, None] * self.d).as_matrix())

    def pose(self, s=None, rel=None):
        s = self.s if s is None else s
        rel = self.rel if rel is None else rel
        return (rel, self.root_t + (1.0 - s['root']) * self.D * self.a_dir)

    def nodes(self, s, idx=None, rel=None):
        m = self.m
        rel_, t = self.pose(s, rel)
        Rw, Tw = m.global_transforms(rel_, root=np.eye(3), root_t=t)
        idx = np.arange(len(m.nodes)) if idx is None else idx
        x = lbs_fast(m.nodes[idx], m.node_weights[idx], Rw, Tw, m.joints)
        nb = m.node_bone[idx]
        rig = nb >= 0
        if rig.any():
            bj = m.bone_joint[nb[rig]]
            x[rig] = np.einsum('pab,pb->pa', Rw[bj], m.nodes[idx[rig]] - m.joints[bj]) + Tw[bj]
        return x

    def clear(self, s, g, rel=None):
        ok = self.obj.query(self.nodes(s, self.hard[g], rel))[0].min() >= BONE_CLEAR
        if ok and len(self.nail_skin[g]):
            ok = self.obj.query(self.nodes(s, self.nail_skin[g], rel))[0].min() >= NAIL_SKIN_CLEAR
        if ok and self.keepout is not None:
            dk = self.keepout.query(self.nodes(s, self.sel[g], rel))[0].min()
            ok = dk >= min(0.0, self.ko_floor.get(g, 0.0)) - KEEPOUT_TOL
        if ok and self.rigid_skin is not None:
            if g not in self._rigid_by:
                r = np.asarray(self.rigid_skin)
                self._rigid_by[g] = r if g == 'root' else r[np.isin(self.hr.skin_label[r], GROUPS[g])]
            idx = self._rigid_by[g]
            if len(idx):
                ok = self.obj.query(self.nodes(s, idx, rel))[0].min() >= 0.0
        return ok

    def _rigid_ok(self, g, rel_cand, s_cand=None):
        s_cand = self.s if s_cand is None else s_cand
        if g not in self.rigid_floor:
            self.rigid_floor[g] = tuple(
                (
                    float(self.obj.query(self.nodes(self.s, idx))[0].min()) if len(idx) else np.inf
                    for idx in (self.nail_skin[g], self.hard[g])
                )
            )
        for idx, clr, fl in zip((self.nail_skin[g], self.hard[g]), (NAIL_SKIN_CLEAR, BONE_CLEAR), self.rigid_floor[g]):
            if not len(idx):
                continue
            d1 = self.obj.query(self.nodes(s_cand, idx, rel_cand))[0].min()
            if d1 < min(fl, clr) - RIGID_TOL:
                return False
        return True

    def _ds(self, g, x0g, gap, touching, frac=1.0, back=False):
        s_try = dict(self.s)
        s_try[g] = self.s[g] + 0.01
        v = np.linalg.norm(self.nodes(s_try, self.sel[g], self._path_rel(s_try)) - x0g, axis=1).max() / 0.01
        move = (2.0 * MOVE_TOUCH if back else MOVE_TOUCH * frac) if touching else max(MOVE_NEAR, 0.5 * (gap - 0.0002))
        return float(min(STEP_FAR, move / max(v, 1e-09)))

    def _synergy_open(self, g, move):
        """An overloaded finger opens: every joint extends by the same angle."""
        rows = self.pins[g]
        x0 = self.nodes(self.s, rows)
        flex = [(j, axis) for j, axis, kind in self.dofs[g] if kind == 'flex']
        if not flex:
            return None
        rel = self.rel.copy()
        for j, axis in flex:
            rel[j] = rel[j] @ self.R.from_rotvec(-0.001 * axis).as_matrix()
        trav = float(np.linalg.norm(self.nodes(self.s, rows, rel) - x0, axis=1).max()) / 0.001
        if trav < 1e-09:
            return None
        q = min(move / trav, PIN_MAX_ROT)
        rel = self.rel.copy()
        if self.rom:
            lims = FLEX_MIN['thumb' if g == 'thumb' else 'finger']
            for j, axis in flex:
                lo = lims[list(GROUPS[g]).index(j)]
                th = float(self.R.from_matrix(self.rel[j]).as_rotvec() @ axis)
                qj = q if lo is None else max(0.0, min(q, th - lo))
                rel[j] = rel[j] @ self.R.from_rotvec(-qj * axis).as_matrix()
            return rel
        for j, axis in flex:
            rel[j] = rel[j] @ self.R.from_rotvec(-q * axis).as_matrix()
        return rel

    def _extend_open(self, g, move):
        """An overloaded finger opens by extension only, as a finger relaxes, when extension relieves it."""
        rows = self.pins[g]
        x0 = self.nodes(self.s, rows)
        d, n = self.obj.query(x0)
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        flex = [(j, axis) for j, axis, kind in self.dofs[g] if kind == 'flex']
        if not flex:
            return None
        J = []
        for j, axis in flex:
            rel = self.rel.copy()
            rel[j] = rel[j] @ self.R.from_rotvec(0.001 * axis).as_matrix()
            J.append(((self.nodes(self.s, rows, rel) - x0) / 0.001).reshape(-1))
        J = np.stack(J, 1)
        lam = PIN_DAMP * np.trace(J.T @ J) / len(flex)
        A = np.vstack([J, np.sqrt(lam) * np.eye(len(flex))])
        b = np.concatenate([(n * move).reshape(-1), np.zeros(len(flex))])
        dq = lsq_linear(A, b, bounds=(-np.inf, 0.0)).x
        if not np.any(dq < -1e-12):
            return None
        u = (J @ dq).reshape(-1, 3)
        trav = float(np.linalg.norm(u, axis=1).max())
        if trav < 1e-12 or float((u * n).sum(1).mean()) < 0.5 * float(np.linalg.norm(u, axis=1).mean()):
            return None
        if trav > move:
            dq *= move / trav
        if np.abs(dq).max() > PIN_MAX_ROT:
            dq *= PIN_MAX_ROT / np.abs(dq).max()
        rel = self.rel.copy()
        if self.rom:
            lims = FLEX_MIN['thumb' if g == 'thumb' else 'finger']
        for (j, axis), q in zip(flex, dq):
            if self.rom:
                lo = lims[list(GROUPS[g]).index(j)]
                th = float(self.R.from_matrix(self.rel[j]).as_rotvec() @ axis)
                q = q if lo is None else -max(0.0, min(-q, th - lo))
            rel[j] = rel[j] @ self.R.from_rotvec(q * axis).as_matrix()
        return rel

    def _pin_step(self, g, move, sign=1.0):
        """The joint rotations of finger g that move its pinned vertices by about `move` toward (or away from) the part."""
        rows = self.pins[g]
        x0 = self.nodes(self.s, rows)
        d, n = self.obj.query(x0)
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n0 = self.pin_n0[g]
        n0[d > NORMAL_FORGET] = np.nan
        new = (d < NORMAL_REC) & np.isnan(n0[:, 0])
        n0[new] = n[new]
        if sign > 0:
            hd = self.pin_depth[g]
            hd.append(float(d.mean()))
            if len(hd) > STALL_MOVES and hd[-1 - STALL_MOVES] - hd[-1] < STALL_GAIN:
                turned = ~np.isnan(n0[:, 0]) & ((n * np.nan_to_num(n0)).sum(1) < NORMAL_KEEP)
                n[turned] = n0[turned]
        target = -sign * n
        J = []
        for j, axis, kind in self.dofs[g]:
            rel = self.rel.copy()
            rel[j] = rel[j] @ self.R.from_rotvec(0.001 * axis).as_matrix()
            J.append(((self.nodes(self.s, rows, rel) - x0) / 0.001).reshape(-1))
        J = np.stack(J, 1)
        w = np.array([self.W_DOF[k] for _, _, k in self.dofs[g]])
        A, b = (J, target.reshape(-1))
        nail = self.nail_skin.get(g, ())
        if sign > 0 and len(nail):
            xn = self.nodes(self.s, nail)
            dn, gn = self.obj.query(xn)
            near = np.flatnonzero(dn < NAIL_BAND)
            if len(near):
                near = near[np.argsort(dn[near])[:NAIL_ROWS]]
                gn = gn[near] / np.maximum(np.linalg.norm(gn[near], axis=1, keepdims=True), 1e-12)
                Jn = []
                for j, axis, kind in self.dofs[g]:
                    rel = self.rel.copy()
                    rel[j] = rel[j] @ self.R.from_rotvec(0.001 * axis).as_matrix()
                    Jn.append(((self.nodes(self.s, nail[near], rel) - xn[near]) / 0.001 * gn).sum(1))
                Jn = np.stack(Jn, 1)
                A = np.vstack([J, np.sqrt(NAIL_W) * Jn])
                b = np.concatenate([b, np.zeros(len(near))])
        lam = PIN_DAMP * np.trace(J.T @ J) / len(w)
        lims = FLEX_MIN['thumb' if g == 'thumb' else 'finger']
        flex_lo = {}
        for i, (j, axis, kind) in enumerate(self.dofs[g]):
            if kind == 'flex' and lims[list(GROUPS[g]).index(j)] is not None:
                th = float(self.R.from_matrix(self.rel[j]).as_rotvec() @ axis)
                flex_lo[i] = (th, min(th, lims[list(GROUPS[g]).index(j)]))
        flex_hi, abd_dev = ({}, {})
        if self.rom:
            lims_hi = FLEX_MAX['thumb' if g == 'thumb' else 'finger']
            for i, (j, axis, kind) in enumerate(self.dofs[g]):
                if kind == 'flex':
                    th = float(self.R.from_matrix(self.rel[j]).as_rotvec() @ axis)
                    flex_hi[i] = (th, max(th, lims_hi[list(GROUPS[g]).index(j)]))
                elif self.rom_ref is not None:
                    abd_dev[i] = float(self.R.from_matrix(self.rom_ref[j].T @ self.rel[j]).as_rotvec() @ axis)
        locked = np.zeros(len(w), bool)
        pk = 0.0 if self.posture is None or g in self.posture_off else float(self.posture[1])
        if pk > 0:
            e = np.array(
                [float(self.R.from_matrix(self.posture[0][j].T @ self.rel[j]).as_rotvec() @ axis) for j, axis, _ in self.dofs[g]]
            )
        for _ in range(3):
            Wd = lam * np.diag(np.where(locked, 1000000000000.0, w))
            if pk > 0:
                kap = pk * np.trace(J.T @ J) / len(w)
                Qp = np.eye(len(w))
                if getattr(self, '_pin_touch_now', True):
                    c_ = A.T @ b
                    nc_ = float(c_ @ c_)
                    if nc_ > 1e-18:
                        Qp = Qp - np.outer(c_, c_) / nc_
                dq = np.linalg.solve(A.T @ A + Wd + kap * Qp, A.T @ (b * move) - kap * (Qp @ e))
                dq[locked] = 0.0
                trav = np.linalg.norm((J @ dq).reshape(-1, 3), axis=1).max()
                if trav < 1e-12:
                    return None
                if trav > move:
                    dq *= move / trav
            else:
                dq = np.linalg.solve(A.T @ A + Wd, A.T @ b)
                dq[locked] = 0.0
                trav = np.linalg.norm((J @ dq).reshape(-1, 3), axis=1).max()
                if trav < 1e-12:
                    return None
                dq *= move / trav
            if np.abs(dq).max() > PIN_MAX_ROT:
                dq *= PIN_MAX_ROT / np.abs(dq).max()
            over = [i for i, (th, lo) in flex_lo.items() if not locked[i] and th + dq[i] < lo - 1e-09]
            if self.rom:
                over += [i for i, (th, hi) in flex_hi.items() if not locked[i] and th + dq[i] > hi + 1e-09]
                over += [
                    i
                    for i, ev in abd_dev.items()
                    if not locked[i] and abs(ev + dq[i]) > ABD_DEV_MAX and (abs(ev + dq[i]) > abs(ev))
                ]
            if not over:
                break
            locked[over] = True
        else:
            return None
        rel = self.rel.copy()
        for (j, axis, _), q in zip(self.dofs[g], dq):
            rel[j] = rel[j] @ self.R.from_rotvec(q * axis).as_matrix()
        return rel

    def __call__(self, k, rows):
        F = {g: 0.0 for g in FINGERS + ('palm',)}
        if rows:
            F.update({g: float(np.linalg.norm(v)) for g, v in rows[-1]['per_group'].items()})
        if self.one_at_a_time and self._last_single is not None:
            self._round.add(self._last_single)
            self._last_single = None
        root_open = self.s['root'] < self.top['root'] - 1e-06
        ramping = self.ramp is not None and self.ramp.delta > 0.0
        returning = (
            root_open
            and 'root' not in self.unsolved
            and (self.root_hold is None)
            and (not self.blocked['root'])
            and (F['palm'] < self.targets.get('palm', 2.0))
            or ramping
        )
        root_was_blocked = self.blocked['root']
        hold_was = self.root_hold
        over = [g for g in FINGERS if g not in self.unsolved and F[g] > 1.3 * self.targets.get(g, np.inf)]
        for g in FINGERS:
            if g not in over:
                self.over_d[g] = []
                continue
            dh = self.over_d[g]
            if g in self.start_inside and g not in self.frozen and (not ramping):
                dh.append(float(self.obj.query(self.nodes(self.s, self.sel[g]))[0].min()))
                if len(dh) > OVER_HOLD and dh[-1] < dh[-1 - OVER_HOLD] + OVER_GAIN:
                    self.frozen.add(g)
            else:
                dh.append(0.0)
        if root_open and self.root_hold is None and (not ramping):
            held = [g for g in over if len(self.over_d[g]) >= OVER_HOLD or g in self.frozen]
            if held:
                self.root_hold = held[0]
        moving = [
            g
            for g in FINGERS
            if g not in self.unsolved
            and g not in self.frozen
            and (self.top[g] > self.s[g] + 1e-06 or F[g] > 1.3 * self.targets.get(g, np.inf))
        ]
        if root_open and 'root' not in self.unsolved and (self.root_hold is None):
            moving.append('root')
        xg = {g: self.nodes(self.s, self.sel[g]) for g in moving}
        dg = {g: self.obj.query(xg[g])[0] for g in moving}
        new = dict(self.s)
        rel_new = self.rel.copy()
        stuck = False
        for g in FINGERS:
            if g not in moving:
                continue
            t = self.targets.get(g, np.inf)
            gap, touching = (dg[g].min(), F[g] > 0.001)
            back = F[g] > 1.3 * t
            if not back and (g in self.no_close or returning or F[g] >= t or (self.s[g] >= self.top[g] - 1e-06)):
                continue
            if g in self.pins:
                move = (
                    2.0 * MOVE_TOUCH
                    if back
                    else MOVE_TOUCH * float(np.clip(1.0 - F[g] / t, 0.25, 1.0))
                    if touching
                    else min(PIN_FAR, max(MOVE_NEAR, 0.5 * (gap - 0.0002)))
                )
                self._pin_touch_now = bool(touching)
                cand = (
                    self._synergy_open(g, move)
                    if back and self.backoff == 'synergy'
                    else self._extend_open(g, move)
                    if back and self.backoff == 'extend'
                    else self._pin_step(g, move, -1.0 if back else 1.0)
                )
                if cand is not None and back and (not self._rigid_ok(g, self._merge(rel_new, cand, g))):
                    cand = None
                    stuck = True
                if cand is None:
                    continue
                if back or self.clear(self.s, g, self._merge(rel_new, cand, g)):
                    rel_new = self._merge(rel_new, cand, g)
                    new[g] = max(0.0, self.s[g] - 0.01) if back else self.s[g] + 0.01
                    self.blocked[g] = False
                else:
                    self.blocked[g] = True
                stuck |= back and self.blocked[g]
                continue
            if back:
                stuck |= self.s[g] <= 1e-06
                s_try = dict(new)
                s_try[g] = max(0.0, self.s[g] - self._ds(g, xg[g], gap, True, back=True))
                if self._rigid_ok(g, self._merge(rel_new, self._path_rel(s_try), g), s_try):
                    new[g] = s_try[g]
                else:
                    stuck = True
            else:
                frac = float(np.clip(1.0 - F[g] / t, 0.25, 1.0)) if touching else 1.0
                cand = dict(new)
                cand[g] = min(self.s[g] + self._ds(g, xg[g], gap, touching, frac), self.top[g])
                if self.clear(cand, g, self._merge(rel_new, self._path_rel(cand), g)):
                    new[g] = cand[g]
                    self.blocked[g] = False
                    continue
                self.blocked[g] = True
                continue
            rel_new = self._merge(rel_new, self._path_rel(new), g)
        for g in FINGERS:
            if g not in self.pins and new[g] != self.s[g]:
                rel_new = self._merge(rel_new, self._path_rel(new), g)
        stuck |= any((g in self.frozen for g in over))
        if 'root' in moving and (not ramping) and (F['palm'] < self.targets.get('palm', 2.0)) and (not stuck) and (not over):
            touching = sum(F.values()) > 0.001
            cand = dict(new)
            step = self._ds_root(xg['root'], dg['root'].min(), touching, rel_new)
            cand['root'] = min(self.top['root'], self.s['root'] + step)
            if self.clear(cand, 'root', rel_new):
                new['root'] = cand['root']
                self.blocked['root'] = False
            else:
                self.blocked['root'] = True
        new, rel_new = self._one_mover(new, rel_new)
        if ramping:
            self._save_undo(new, rel_new)
            self.s, self.rel = (new, rel_new)
            self.history.append(dict(self.s))
            step = RAMP_STEP if sum(F.values()) > 0.001 else MOVE_NEAR
            return (self.pose(), np.zeros(3), max(0.0, self.ramp.delta - step))
        if all((abs(new[g] - self.s[g]) < 1e-05 for g in new)) and np.allclose(rel_new, self.rel):
            if self.blocked['root'] and (not root_was_blocked):
                return self(k, rows)
            if over and root_open and (self.root_hold is None) and (not ramping):
                self.root_hold = over[0]
            if self.root_hold != hold_was:
                return self(k, rows)
            return None
        self._save_undo(new, rel_new)
        self.s, self.rel = (new, rel_new)
        self.history.append(dict(self.s))
        return (self.pose(), np.zeros(3))

    def _moved(self, new, rel_new):
        mv = [
            g
            for g in FINGERS
            if abs(new[g] - self.s[g]) > 1e-12 or not np.allclose(rel_new[list(GROUPS[g])], self.rel[list(GROUPS[g])], atol=1e-12)
        ]
        return mv + (['root'] if abs(new['root'] - self.s['root']) > 1e-12 else [])

    def _one_mover(self, new, rel_new):
        if not self.one_at_a_time:
            return (new, rel_new)
        fing = [g for g in self._moved(new, rel_new) if g != 'root']
        pending = [g for g in fing if g not in self._round]
        if fing and (not pending):
            self.one_at_a_time, self._round = (False, set())
            return (new, rel_new)
        if len(fing) <= 1:
            self._last_single = fing[0] if fing else None
            return (new, rel_new)
        keep = pending[0]
        self._last_single = keep
        new, rel_new = (dict(new), rel_new.copy())
        for g in fing:
            if g != keep:
                new[g] = self.s[g]
                rel_new[list(GROUPS[g])] = self.rel[list(GROUPS[g])]
        return (new, rel_new)

    def _save_undo(self, new, rel_new):
        self._undo = (dict(self.s), self.rel.copy(), self._moved(new, rel_new), len(self.history))

    def failed(self, k, why=''):
        """A step that did not converge, or moved rigid skin into the part, is taken back; later steps move fewer fingers."""
        if self._undo is None:
            return False
        s0, rel0, moved, nh = self._undo
        self._undo = None
        if not moved:
            return False
        self.s, self.rel = (s0, rel0)
        del self.history[nh:]
        fing = [g for g in moved if g != 'root']
        self._last_single = None
        if len(fing) > 1 and (not self.one_at_a_time):
            self.one_at_a_time, self._round = (True, set())
            self._notes[k] = f"{'/'.join(moved)} moved: one finger per step until the culprit is found"
        else:
            self.unsolved.update(moved)
            self.one_at_a_time, self._round = (False, set())
            self._notes[k] = f"{'/'.join(moved)} held from now on"
        return True

    def failed_note(self, k):
        return self._notes.get(k, '')

    def _merge(self, rel_base, rel_src, g):
        out = rel_base.copy()
        js = list(GROUPS[g])
        out[js] = rel_src[js]
        return out

    def _ds_root(self, x0g, gap, touching, rel):
        s_try = dict(self.s)
        s_try['root'] = self.s['root'] + 0.01
        v = np.linalg.norm(self.nodes(s_try, self.sel['root'], rel) - x0g, axis=1).max() / 0.01
        move = MOVE_TOUCH if touching else max(MOVE_NEAR, 0.5 * (gap - 0.0002))
        return float(min(STEP_FAR, move / max(v, 1e-09)))


def _save_record(path, res, rows, grid_spec, grid_vals, meta):
    ar = dict(res['arrays'])
    K = len(rows)
    poses = res['poses'][1 : 1 + K]
    offs = np.array([r.get('offset_mm', 0.0) for r in rows], np.float32) * 0.001
    ar.update(
        pose_rel=np.stack([p_[0] for p_ in poses]).astype(np.float32) if K else np.zeros((0, 16, 3, 3), np.float32),
        root_t=np.stack([p_[1] for p_ in poses]).astype(np.float32) if K else np.zeros((0, 3), np.float32),
        offset=offs,
        object_grid=np.asarray(grid_vals, np.float32),
    )
    meta = dict(meta, object=grid_spec, steps=K)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp.npz'
    np.savez_compressed(tmp, meta=json.dumps(meta), steps=json.dumps(rows), **ar)
    os.replace(tmp, path)


_GRIDS = []


def _grid(origin, spacing, values, smooth=None):
    o, sp_ = (tuple(np.asarray(origin, float).ravel().tolist()), float(spacing))
    for e in _GRIDS:
        if e[0] is values and e[1] == o and (e[2] == sp_) and (e[3] == smooth):
            return e[4]
    vals = np.asarray(values, float)
    g = obstacles.GridSDF(np.asarray(origin, float), sp_, _smooth(vals, sp_, smooth) if smooth else vals)
    _GRIDS.append((values, o, sp_, smooth, g))
    del _GRIDS[:-4]
    return g


def _skin_adjacency(faces, n):
    key = ('adj', n, len(faces))
    if key not in _CACHE:
        f = np.asarray(faces)
        i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
        j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
        A = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        A.data[:] = 1.0
        _CACHE[key] = A
    return _CACHE[key]


def _project_out(x, obj, faces, rings=PROJECT_RINGS):
    """Skin the network leaves inside the part moved out onto its surface along the distance gradient."""
    d, g = obj.query(x)
    ins = d < 0
    if not ins.any():
        return (x, 0, 0.0)
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    corr = np.zeros_like(x)
    corr[ins] = -d[ins, None] * unit(g[ins])
    A = _skin_adjacency(faces, len(x))
    done = ins.copy()
    for _ in range(rings):
        nd = A @ done.astype(float)
        band = (nd > 0) & ~done
        if not band.any():
            break
        corr[band] = 0.5 * (A @ corr)[band] / nd[band, None]
        done |= band
    xn = x + corr
    for _ in range(PROJECT_ITERS):
        d2, g2 = obj.query(xn)
        again = d2 < -PROJECT_TOL
        if not again.any():
            break
        xn[again] -= d2[again, None] * unit(g2[again])
    return (xn, int(ins.sum()), float(-d[ins].min()))


def _smooth(values, spacing, sigma):
    return gaussian_filter(np.asarray(values, float), float(sigma) / float(spacing), mode='nearest')


def _to_mano(rel, add_mean, hands_mean):
    rv = Rotation.from_matrix(rel).as_rotvec()
    hp = rv[1:] - (hands_mean.reshape(15, 3) if add_mean else 0.0)
    return (rv[0], hp.reshape(-1))


def settle(
    global_orient,
    hand_pose,
    transl,
    part_vertices=None,
    part_faces=None,
    pins=None,
    targets=None,
    is_rhand=True,
    mode='learned',
    add_mean=False,
    betas=None,
    sdf=None,
    spacing=0.0005,
    open_frac=0.85,
    mu=1.0,
    max_steps=100,
    contact_network='cosimulation',
    verbose=False,
    nsamples=7,
    start_clear=None,
    scale=1.0,
    sdf_smooth=None,
    project=True,
    record=None,
    record_meta=None,
    return_skin=False,
    part_pose=None,
    warm=None,
    keepout=None,
    posture_ref=None,
    posture_k=0.0,
    backoff='dls',
    rom=False,
    rom_ref=None,
    budget_moves=None,
    hold_digits=None,
    posture_off=None,
):
    """Settles a grasp (see the module docstring). pins are the MANO vertices per finger group that must reach the part;
    targets the force per group (N); max_steps bounds the closing steps; warm continues from an earlier result; keepout is a field
    the hand must stay out of; posture_ref / posture_k pull the fingers toward a posture; backoff 'extend' lets an overloaded finger
    open by extension; rom limits joints to rom_ref; hold_digits are closed by the palm only; contact_network names the learned
    network ('cosimulation' or 'grasp'). record writes the finite element steps as training data."""
    grid_spec = grid_vals = None
    tic = time.perf_counter()
    hr = hand_regions()
    m = hr.model
    M = np.array([-1.0, 1.0, 1.0])
    go = np.asarray(global_orient, float).reshape(3)
    hp = np.asarray(hand_pose, float).reshape(15, 3)
    tr = np.asarray(transl, float).reshape(3)
    if not is_rhand:
        go, hp, tr = (go * [1, -1, -1], hp * [1, -1, -1], tr * M)
    hm = _mano().m0['hands_mean']
    rel_g = rel_rotations(go, hp.reshape(-1), add_mean=add_mean, hands_mean=hm)
    root_t = tr.copy()
    if betas is not None:
        jb = _mano().forward(np.asarray(betas, float), np.zeros(3), np.zeros(45))[1][0]
        j0 = _mano().forward(np.zeros(10), np.zeros(3), np.zeros(45))[1][0]
        root_t = root_t + (jb - j0)
    sc_ = float(scale)
    c_w = m.joints[0] + root_t
    to_model = lambda x: c_w + (np.asarray(x, float) - c_w) / sc_
    to_caller = lambda x: c_w + sc_ * (np.asarray(x, float) - c_w)
    sclear = START_CLEAR if start_clear is None else float(start_clear)
    sclear /= sc_
    fem = mode == 'fem'
    sk_fit = _posed_skin(m, (rel_g, root_t))
    if warm is not None and fem:
        raise ValueError('settle(warm=...): learned mode only')
    if part_pose is not None and record is not None:
        raise ValueError('settle(record=...) with part_pose: not supported')
    Rp_ = None if part_pose is None else np.asarray(part_pose[0], float)
    tp_ = None if part_pose is None else np.asarray(part_pose[1], float)
    pose_v = (lambda v: v) if part_pose is None else lambda v: np.asarray(v, float) @ Rp_.T + tp_
    if sdf is None:
        V = to_model(pose_v(np.asarray(part_vertices, float)) * (1.0 if is_rhand else M))
        Fc = np.asarray(part_faces, np.int64)
        Fc = Fc if is_rhand else Fc[:, ::-1]
        lo = np.maximum(V.min(0) - 0.002, sk_fit.min(0) - 0.01)
        hi = np.minimum(V.max(0) + 0.002, sk_fit.max(0) + 0.01)
        obj = obstacles.GridSDF.from_mesh(V, Fc, spacing=spacing, pad=0.0, bounds=np.array([lo, hi]), nsamples=nsamples)
        if sdf_smooth:
            obj = obstacles.GridSDF(obj.origin, obj.spacing, _smooth(obj.values, obj.spacing, sdf_smooth / sc_))
        grid_spec = dict(
            kind='grid', origin=obj.origin.tolist(), spacing=obj.spacing, mirror=False, scale=1.0, center=[0.0, 0.0, 0.0]
        )
        grid_vals = obj.values
    elif isinstance(sdf, str) and sdf == 'mesh':
        V = to_model(pose_v(np.asarray(part_vertices, float)) * (1.0 if is_rhand else M))
        Fc = np.asarray(part_faces, np.int64)
        obj = obstacles.MeshSDF(V, Fc if is_rhand else Fc[:, ::-1], nsamples=nsamples)
    elif isinstance(sdf, (tuple, list)):
        base = _grid(sdf[0], sdf[1], sdf[2], sdf_smooth)
        grid_spec = dict(
            kind='grid', origin=base.origin.tolist(), spacing=base.spacing, mirror=not is_rhand, scale=sc_, center=c_w.tolist()
        )
        grid_vals = base.values
        base = base if part_pose is None else _Posed(base, Rp_, tp_)
        obj = _Scaled(base if is_rhand else _Mirrored(base), c_w, sc_) if sc_ != 1.0 else base if is_rhand else _Mirrored(base)
    else:
        obj = sdf if part_pose is None else _Posed(sdf, Rp_, tp_)
        obj = obj if is_rhand else _Mirrored(obj)
        obj = _Scaled(obj, c_w, sc_) if sc_ != 1.0 else obj
    ko = None
    if keepout is not None:
        kb = _grid(keepout[0], keepout[1], keepout[2], None) if isinstance(keepout, (tuple, list)) else keepout
        kb = kb if part_pose is None else _Posed(kb, Rp_, tp_)
        kb = kb if is_rhand else _Mirrored(kb)
        ko = _Scaled(kb, c_w, sc_) if sc_ != 1.0 else kb
    t_part = time.perf_counter() - tic
    pins = {g: list(v) for g, v in (pins or {}).items()}
    closing = [g for g in FINGERS if g in pins]
    tg = {g: 1.5 for g in closing}
    tg['palm'] = 2.0 if 'palm' in pins else 0.5
    tg.update(targets or {})
    tg = {g: v / sc_**2 for g, v in tg.items()}
    usable_m = hr.skin_kind == 1
    ident = np.tile(np.eye(3), (16, 1, 1))
    rel_open = rel_g.copy()
    rel_open[1:] = lerp_flex((ident, root_t), (rel_g, root_t), open_frac)[0][1:]
    start = {g: 1.0 for g in FINGERS}
    start['root'] = 1.0
    top = {g: SQUEEZE if g in closing else 1.0 for g in FINGERS}
    rows_m = np.asarray(m.mano_rows[:778])
    pin_rows = {g: rows_m[np.asarray(v, int)] for g, v in pins.items() if g in closing}
    if warm is None:
        probe = Closure(hr, obj, rel_open, rel_g, root_t, 0.0, np.zeros(3), start, top, tg, pins=pin_rows)

        def fit_ok(g):
            sel_ = usable_m & np.isin(hr.skin_label, GROUPS[g])
            d_, g_ = obj.query(sk_fit[sel_])
            return d_.min() >= sclear and (
                not fem or (probe.clear(start, g, rel_g) and _deep_ok(obj, sk_fit[sel_], d_, g_).all())
            )

        free_in = [g for g in FINGERS if g not in closing and (not fit_ok(g))]
        for g in free_in:
            tg[g] = FREE_TARGET / sc_**2

        def finger_ok(g, s_, rel_):
            xg_ = probe.nodes(s_, probe.sel[g], rel_)
            dg_, gg_ = obj.query(xg_)
            return dg_.min() >= sclear and (not fem or (probe.clear(s_, g, rel_) and _deep_ok(obj, xg_, dg_, gg_).all()))

        rel_start = probe._path_rel(start).copy()
        start_inside = []
        for g in closing + free_in:
            ok_g = False
            for s_ in np.linspace(1.0, 0.0, 41):
                probe.s[g] = s_
                if finger_ok(g, probe.s, probe._path_rel(probe.s)):
                    ok_g = True
                    break
            start[g] = probe.s[g]
            rel_start = probe._merge(rel_start, probe._path_rel(probe.s), g)
            if not ok_g and fem and (g in pin_rows):
                probe.s[g] = 1.0
                probe.rel = probe._merge(rel_start, probe._path_rel(probe.s), g)
                for _ in range(PROBE_AWAY_STEPS):
                    cand = probe._pin_step(g, PROBE_AWAY, -1.0)
                    if cand is None:
                        break
                    probe.rel = probe._merge(probe.rel, cand, g)
                    if finger_ok(g, probe.s, probe.rel):
                        ok_g = True
                        break
                if ok_g:
                    start[g] = 1.0
                    rel_start = probe._merge(rel_start, probe.rel, g)
                probe.s[g] = start[g]
            if not ok_g:
                start_inside.append(g)
        usable = np.flatnonzero(hr.skin_kind == 1)
        rel_st = rel_start
        xs0 = probe.nodes(start, usable, rel_st)
        d0, g0 = obj.query(xs0)
        xh0 = probe.nodes(start, probe.hard['root'], rel_st) if fem else np.zeros((0, 3))
        xn0 = probe.nodes(start, probe.nail_skin['root'], rel_st) if fem else np.zeros((0, 3))

        def clear_at(dx):
            ds_, gs_ = obj.query(xs0 + dx)
            if ds_.min() < sclear:
                return False
            return not fem or (
                obj.query(xh0 + dx)[0].min() >= BONE_CLEAR
                and obj.query(xn0 + dx)[0].min() >= NAIL_SKIN_CLEAR
                and _deep_ok(obj, xs0 + dx, ds_, gs_).all()
            )

        D, a_dir = (0.0, np.zeros(3))
        if not clear_at(np.zeros(3)):
            inside = (d0 < sclear) | (~_deep_ok(obj, xs0, d0, g0) if fem else False)
            n_in = [g0[inside]]
            if fem:
                dh, gh = obj.query(xh0)
                dn, gn = obj.query(xn0)
                n_in += [gh[dh < BONE_CLEAR], gn[dn < NAIL_SKIN_CLEAR]]
            n_in = np.concatenate(n_in)
            Rw0, _ = m.global_transforms(rel_g, root_t=root_t)
            cands = [n_in.mean(0) if len(n_in) else np.zeros(3), Rw0[0] @ hr.segment_frame(0)[1]]
            found = None
            for a in cands:
                if np.linalg.norm(a) < 1e-06:
                    continue
                a = a / np.linalg.norm(a)
                D_ok = next((float(D_) for D_ in np.arange(0.00025, 0.03, 0.00025) if clear_at(D_ * a)), None)
                if D_ok is not None:
                    found = (D_ok, a)
                    break
            if found is None:
                ax = Rw0[0] @ np.stack(hr.segment_frame(0), 1)
                dirs = [sg * ax[:, i] for i in range(3) for sg in (1.0, -1.0)]
                dirs += [ax @ np.array([a1, a2, a3]) / np.sqrt(3.0) for a1 in (1, -1) for a2 in (1, -1) for a3 in (1, -1)]
                for a in dirs:
                    a = a / np.linalg.norm(a)
                    D_ok = next((float(D_) for D_ in np.arange(0.001, 0.0305, 0.001) if clear_at(D_ * a)), None)
                    if D_ok is None:
                        continue
                    for D_ in (D_ok - 0.00075, D_ok - 0.0005, D_ok - 0.00025):
                        if D_ > 0 and clear_at(D_ * a):
                            D_ok = float(D_)
                            break
                    if found is None or D_ok < found[0]:
                        found = (D_ok, a)
            if found is None:
                raise RuntimeError(
                    "the hand cannot be backed out of the part (30 mm along its normal, the back of the hand, or the palm frame's axes and diagonals)"
                )
            D, a_dir = found
            start['root'] = 0.0
        if 'palm' in pins:
            if D == 0.0:
                n_palm = hr.segment_frame(0)[1]
                Rw, _ = m.global_transforms(rel_g, root_t=root_t)
                a_dir = Rw[0] @ n_palm
                D = PALM_PRESS
            top['root'] = 1.0 + PALM_PRESS / D
        else:
            top['root'] = 1.0
        for g in pin_rows:
            top[g] = start[g] + 0.01 * PIN_MOVES
    else:
        free_in, start_inside = ([], [])
        D, a_dir = (0.0, np.zeros(3))
        rel_start = rel_g.copy()
        top['root'] = 1.0
        cold = warm.get('history') is None and warm.get('onset_caller') is None
        for g in pin_rows:
            top[g] = start[g] + 0.01 * (int(budget_moves) if budget_moves is not None else PIN_MOVES if cold else WARM_MOVES)
    ctl = Closure(hr, obj, rel_open, rel_g, root_t, D, a_dir, start, top, tg, pins=pin_rows)
    if hold_digits:
        ctl.no_close = set(hold_digits)
    if posture_off:
        ctl.posture_off = set(posture_off)
    posture_used_ = None
    if isinstance(posture_ref, dict) and posture_ref.get('kind') == 'ratchet' and posture_k and (posture_k > 0):
        hp_a = np.asarray(posture_ref['ref'], float).reshape(15, 3)
        hp_b = np.asarray(posture_ref['cur'], float).reshape(15, 3)
        rel_a = rel_rotations(go, (hp_a if is_rhand else hp_a * [1, -1, -1]).reshape(-1), add_mean=add_mean, hands_mean=hm)
        rel_b = rel_rotations(go, (hp_b if is_rhand else hp_b * [1, -1, -1]).reshape(-1), add_mean=add_mean, hands_mean=hm)
        rel_ref_, chosen_ = (rel_a.copy(), hp_a.copy())
        for g_, cols_ in ctl.dofs.items():

            def _flex(rel_):
                return sum((float(Rotation.from_matrix(rel_[j_]).as_rotvec() @ k_) for j_, k_, kind_ in cols_ if kind_ == 'flex'))

            if _flex(rel_b) > _flex(rel_a):
                for j_ in GROUPS[g_]:
                    rel_ref_[j_] = rel_b[j_]
                    chosen_[j_ - 1] = hp_b[j_ - 1]
        ctl.posture = (rel_ref_, float(posture_k))
        posture_used_ = chosen_.reshape(-1)
    elif posture_ref is not None and posture_k and (posture_k > 0):
        hp_ref = np.asarray(posture_ref, float).reshape(15, 3)
        hp_ref = hp_ref if is_rhand else hp_ref * [1, -1, -1]
        ctl.posture = (rel_rotations(go, hp_ref.reshape(-1), add_mean=add_mean, hands_mean=hm), float(posture_k))
    ctl.backoff = backoff
    if rom:
        ctl.rom = True
        if rom_ref is not None:
            hp_r = np.asarray(rom_ref, float).reshape(15, 3)
            hp_r = hp_r if is_rhand else hp_r * [1, -1, -1]
            ctl.rom_ref = rel_rotations(go, hp_r.reshape(-1), add_mean=add_mean, hands_mean=hm)
    ctl.rel = rel_start.copy()
    ctl.start_inside = set(start_inside)
    for g_ in FINGERS:
        ctl.rigid_floor[g_] = tuple(
            (
                float(obj.query(ctl.nodes(ctl.s, idx, ctl.rel))[0].min()) if len(idx) else np.inf
                for idx in (ctl.nail_skin[g_], ctl.hard[g_])
            )
        )
    if ko is not None:
        ctl.keepout = ko
        for g_ in FINGERS + ('root',):
            ctl.ko_floor[g_] = float(ko.query(ctl.nodes(ctl.s, ctl.sel[g_], ctl.rel))[0].min())
    if warm is not None and warm.get('pin_state'):
        ps_ = warm['pin_state']
        Rmv = np.eye(3)
        if part_pose is not None and ps_.get('part_pose') is not None:
            Rmv = Rp_ @ np.asarray(ps_['part_pose'][0], float).T
        held_ = () if getattr(sdf, 'fixed', None) is None else tuple((g for g in pin_rows if g not in sdf.drive_groups))
        for g in pin_rows:
            n0 = np.asarray(ps_['pin_n0'].get(g, []), float)
            if n0.shape == ctl.pin_n0[g].shape:
                ctl.pin_n0[g] = n0 @ (np.eye(3) if g in held_ else Rmv).T * (1.0 if is_rhand else M)
                ctl.pin_depth[g] = list(ps_['pin_depth'].get(g, []))
    t_setup = time.perf_counter() - tic
    rows, poses = ([], [])
    if mode == 'learned':
        lc = _lc(contact_network)
        hist = ContactHistory(m.n_skin)
        if warm is not None:
            wh = warm.get('history', warm)
            wh = wh if wh.get('onset_caller') is not None else {'onset_caller': np.full((m.n_skin, 3), np.nan)}
            on = np.asarray(wh['onset_caller'], float).copy()
            ok = ~np.isnan(on[:, 0])
            if part_pose is not None and wh.get('part_pose') is not None:
                Ro, to_ = (np.asarray(a_, float) for a_ in wh['part_pose'])
                hr_ = _hold_rows(hr.skin_label, sdf)
                mv_ = ok if hr_ is None else ok & ~hr_
                on[mv_] = (on[mv_] - to_) @ Ro @ Rp_.T + tp_
            hist.onset[ok] = to_model(on[ok] * (1.0 if is_rhand else M))
            if wh.get('phi_min') is not None:
                hist.phi_min = np.asarray(wh['phi_min'], float).copy()
            if wh.get('phi_prev') is not None:
                hist.phi_prev = np.asarray(wh['phi_prev'], float).copy()
            hist.state = wh.get('state')
        last = None
        t_acc = [0.0]

        def _eval(pose, k):
            Rw, Tw = m.global_transforms(pose[0], root=np.eye(3), root_t=pose[1])
            xs = lbs_fast(m.skin_rest(pose[0]), m.node_weights[: m.n_skin], Rw, Tw, m.joints)
            hk = hist.update(xs, obj)
            tn = time.perf_counter()
            r = lc.evaluate_t(pose, obj, mu=mu, **hk)
            t_acc[0] += time.perf_counter() - tn
            if lc.prev:
                if r['nodes']:
                    hist.record(r)
                else:
                    hist.state = None
            per = {}
            if r['nodes']:
                lab = hr.skin_label[r['skin']]
                for g, js in GROUPS.items():
                    sel = np.isin(lab, js)
                    if sel.any():
                        per[g] = r['per_node_force'][sel].sum(0)
            rows.append(dict(step=k, per_group=per))
            poses.append(pose)
            return (r, xs)

        if warm is not None:
            last = _eval(ctl.pose(), -1)
        for k in range(max_steps):
            nxt = ctl(k, rows)
            if nxt is None and rows:
                break
            pose = nxt[0] if nxt is not None else ctl.pose()
            last = _eval(pose, k)
            if nxt is None:
                break
        t_net = t_acc[0]
        stop = 'closing done' if len(rows) < max_steps else 'max steps'
        final_pose = poses[-1] if poses else ctl.pose()
        xs_final = _posed_skin(m, final_pose)
        x_def = xs_final[: m.n_skin].copy()
        p_node = np.zeros(m.n_skin)
        A_node = np.zeros(m.n_skin)
        if last is not None and last[0]['nodes']:
            r = last[0]
            x_def[r['skin']] += r['u']
            p_node[r['skin']] = r['p']
            A_node[r['skin']] = r['area']
        d_raw = obj.query(x_def[hr.skin_kind == 1])[0]
        extra = dict(
            net_seconds=round(t_net, 3),
            contact_network=contact_network,
            penetration_learned_mm=dict(
                min=float(d_raw.min() * 1000.0 * sc_), nodes_below_0p1mm=int((d_raw * sc_ < -0.0001).sum())
            ),
        )
        if project:
            x_def, n_push, push = _project_out(x_def, obj, m.skin_faces)
            extra.update(projected_nodes=n_push, projected_max_mm=push * 1000.0 * sc_)
        on = hist.onset
        ok = ~np.isnan(on[:, 0])
        on_c = np.full(on.shape, np.nan, np.float32)
        on_c[ok] = to_caller(on[ok]) * (1.0 if is_rhand else M)
        extra['pin_state'] = dict(
            pin_n0={g: (ctl.pin_n0[g] * (1.0 if is_rhand else M)).tolist() for g in ctl.pin_n0},
            pin_depth={g: list(ctl.pin_depth[g][-(STALL_MOVES + 1) :]) for g in ctl.pin_depth},
            part_pose=None if part_pose is None else (Rp_.tolist(), tp_.tolist()),
        )
        extra['history'] = dict(
            onset_caller=on_c,
            scale=sc_,
            is_rhand=bool(is_rhand),
            part_pose=None if part_pose is None else (Rp_.tolist(), tp_.tolist()),
            phi_min=None if hist.phi_min is None else hist.phi_min.astype(np.float32),
            phi_prev=None if hist.phi_prev is None else hist.phi_prev.astype(np.float32),
            state=hist.state,
        )
    elif mode == 'fem':
        zone = np.zeros(m.n_skin, bool)
        for f_ in np.linspace(0.0, 1.0, 9):
            sv = {g: start[g] if g in pin_rows else start[g] + f_ * (top[g] - start[g]) for g in FINGERS + ('root',)}
            zone |= obj.query(posed(m, ctl.pose(sv, ctl._path_rel(sv)))[: m.n_skin])[0] < 0.0003
        st0 = ctl.pose()
        x_st = posed(m, st0)
        d_st = obj.query(x_st[: m.n_skin])[0]
        for g in pin_rows:
            reach = max(PIN_REACH, float(d_st[pin_rows[g]].max()) + 0.002)
            zone |= np.isin(hr.skin_label, GROUPS[g]) & (hr.skin_kind == 1) & (d_st < reach)
        if not zone.any():
            raise RuntimeError('the closing never reaches the part')
        el, segs = hr.segments(hr.pose(st0), x_st[: m.n_skin][zone], reach=0.001, neighbours=1)
        nodes_r = np.unique(m.tets[el])
        grown = _Grown(obj, max(0.0, FEM_CLEAR - float(obj.query(x_st[nodes_r[nodes_r < m.n_skin]])[0].min())))
        ctl.ramp = grown
        extra_ramp = dict(start_offset_mm=grown.delta * 1000.0 * sc_)
        res = run(
            hr,
            [st0],
            grown,
            el,
            mu=mu,
            max_force=60.0,
            verbose=verbose,
            record=True,
            controller=ctl,
            max_steps=max_steps,
            rigid_tol=2e-05,
            min_j=0.1,
            offset=grown,
            j_near=J_NEAR,
        )
        rows, stop = (res['rows'], res['stop'])
        final_pose = res['poses'][-1]
        xs_final = posed(m, final_pose)
        x_def = xs_final[: m.n_skin].copy()
        p_node = np.zeros(m.n_skin)
        A_node = np.zeros(m.n_skin)
        ar = res['arrays']
        if ar is not None and 'u' in ar and len(ar['step']):
            gid = ar['global_ids']
            fr = gid[ar['free_ids']]
            sk = fr < m.n_skin
            x_def[fr[sk]] = xs_final[fr[sk]] + ar['u'][-1][sk]
            cid = gid[ar['contact_ids']]
            A_node[cid] = ar['contact_area'] * 1000000.0
            p_node[cid] = np.linalg.norm(ar['fn'][-1], axis=1) / np.maximum(ar['contact_area'], 1e-30) * 0.001
        extra = dict(
            tets=res['tets'],
            segments=segs,
            rows=rows,
            offset_left_mm=grown.delta * 1000.0 * sc_,
            failed_steps=res['failed_steps'],
            **extra_ramp,
        )
        if record is not None:
            if grid_spec is None:
                raise ValueError('record: the part must be a distance grid (sdf=None or an sdf tuple)')
            _save_record(
                record,
                res,
                rows,
                grid_spec,
                grid_vals,
                dict(record_meta or {}, stop=stop, scale=sc_, is_rhand=bool(is_rhand), segments=segs, n_tets=res['tets']),
            )
    else:
        raise ValueError(f'mode {mode!r}: learned or fem')
    t_total = time.perf_counter() - tic
    last_per = rows[-1]['per_group'] if rows else {}
    groups = {}
    usable_mask = hr.skin_kind == 1
    nail = hr.skin_kind == 3
    for g, js in GROUPS.items():
        sel = np.isin(hr.skin_label, js)
        fv = np.asarray(last_per.get(g, np.zeros(3)), float)
        on = sel & (p_node > P_ON_KPA)
        nail_d = obj.query(xs_final[: m.n_skin][sel & nail])[0].min() * 1000.0 if (sel & nail).any() else None
        f2 = sc_**2
        groups[g] = dict(
            closing=g in closing or (g == 'palm' and 'palm' in pins),
            reclosed=g in free_in,
            target_n=None if tg.get(g) is None else tg[g] * f2,
            force_n=float(np.linalg.norm(fv)) * f2,
            force_vec=(fv * f2 * (1.0 if is_rhand else M)).tolist(),
            area_mm2=float(A_node[on].sum()) * f2,
            nail_clearance_mm=None if nail_d is None else float(nail_d) * sc_,
            nail_contact=bool(nail_d is not None and nail_d < 0.05),
            blocked=bool(ctl.blocked.get(g if g != 'palm' else 'root', False)),
            unsolved=bool((g if g != 'palm' else 'root') in ctl.unsolved),
            start_inside=g in start_inside,
            held=g in ctl.frozen,
            stopped_wrist=ctl.root_hold == g,
            keepout_mm=None if ko is None else float(ko.query(x_def[sel & usable_mask])[0].min() * 1000.0 * sc_),
            s=float(ctl.s.get(g, ctl.s['root'] if g == 'palm' else 1.0)),
        )
    d_def = obj.query(x_def[usable_mask])[0]
    pin_out = {}
    for g, ids in pins.items():
        ids = np.asarray(ids, int)
        pin_out[g] = dict(
            ids=ids.tolist(),
            gap_fit_mm=(obj.query(sk_fit[rows_m[ids]])[0] * 1000.0 * sc_).round(3).tolist(),
            gap_settled_mm=(obj.query(x_def[rows_m[ids]])[0] * 1000.0 * sc_).round(3).tolist(),
        )
    go_s, hp_s = _to_mano(final_pose[0], add_mean, hm)
    tr_s = np.asarray(final_pose[1], float) - (root_t - tr)
    if not is_rhand:
        go_s, hp_s, tr_s = (go_s * [1, -1, -1], (hp_s.reshape(15, 3) * [1, -1, -1]).reshape(-1), tr_s * M)
    out_x = lambda x: to_caller(x) * (1.0 if is_rhand else M)
    out = dict(
        mode=mode,
        is_rhand=bool(is_rhand),
        scale=sc_,
        sdf_smooth=sdf_smooth,
        stop=stop,
        steps=len(rows),
        groups=groups,
        pins=pin_out,
        penetration_mm=dict(min=float(d_def.min() * 1000.0 * sc_), nodes_below_0p1mm=int((d_def * sc_ < -0.0001).sum())),
        mano_vertices_fit=out_x(sk_fit[rows_m]),
        mano_vertices_settled_rigid=out_x(xs_final[: m.n_skin][rows_m]),
        mano_vertices_deformed=out_x(x_def[rows_m]),
        settled_pose=dict(global_orient=go_s, hand_pose=hp_s, transl=tr_s),
        wrist_backoff_mm=D * 1000.0 * sc_ if start['root'] < 1.0 else 0.0,
        start_clear_mm=sclear * sc_ * 1000.0,
        seconds=round(t_total, 3),
        setup_seconds=round(t_setup, 3),
        part_seconds=round(t_part, 3),
        ms_per_step=round(1000.0 * (t_total - t_setup) / max(len(rows), 1), 1),
        **extra,
    )
    sk_rig = xs_final[: m.n_skin]
    disp = out_x(x_def) - out_x(sk_rig)
    if posture_used_ is not None:
        out['posture_ref_used'] = posture_used_
    out.update(
        mano_pressure_kpa=p_node[rows_m].astype(np.float32),
        mano_contact=p_node[rows_m] > P_ON_KPA,
        mano_displacement=disp[rows_m].astype(np.float32),
    )
    if return_skin:
        out['skin'] = dict(
            vertices=out_x(x_def).astype(np.float32),
            vertices_rigid=out_x(sk_rig).astype(np.float32),
            faces=(m.skin_faces if is_rhand else m.skin_faces[:, ::-1]).astype(np.int32),
            pressure_kpa=p_node.astype(np.float32),
            contact=p_node > P_ON_KPA,
            displacement=disp.astype(np.float32),
            mano_rows=rows_m.astype(np.int32),
        )
    return out


class Tracker:
    """The learned contact at given poses of one hand on one part, with the stick history of a moving contact: evaluate()
    (one pose; commit=True adds it to the history) and evaluate_batch() (many poses at once, on the history as it is)."""

    def __init__(
        self,
        sdf,
        is_rhand=True,
        scale=1.0,
        mu=1.0,
        contact_network='cosimulation',
        project=True,
        slip_ratio=0.95,
        history=None,
        history_part_pose=None,
    ):
        self.hr = hand_regions()
        m = self.hr.model
        self.M = np.array([-1.0, 1.0, 1.0])
        self.sc, self.is_rhand = (float(scale), bool(is_rhand))
        self.mu, self.project, self.slip_ratio = (float(mu), project, slip_ratio)
        self.hm = _mano().m0['hands_mean']
        self.usable = self.hr.skin_kind == 1
        self.rows_m = np.asarray(m.mano_rows[:778])
        self.group_names = list(GROUPS)
        self.group_of = np.full(m.n_skin, -1, np.int64)
        for i, (g, js) in enumerate(GROUPS.items()):
            self.group_of[np.isin(self.hr.skin_label, js)] = i
        if isinstance(sdf, (tuple, list)):
            base = _grid(sdf[0], sdf[1], sdf[2])
        else:
            base = sdf
        self.base = base
        self.hist_obj = _Scaled(base, np.zeros(3), self.sc)
        self.hold_rows = _hold_rows(self.hr.skin_label, base)
        if self.hold_rows is not None:
            self.hist_obj = _RowField(self.hist_obj, _Scaled(base.fixed, np.zeros(3), self.sc), self.hold_rows)
        self.contact_network = contact_network
        self.lc = _lc(contact_network)
        self.hist = ContactHistory(m.n_skin)
        if history is not None:
            R0, t0 = history_part_pose if history_part_pose is not None else (np.eye(3), np.zeros(3))
            on = np.asarray(history['onset_caller'], float)
            ok = ~np.isnan(on[:, 0])
            self.hist.onset[ok] = (on[ok] - np.asarray(t0, float)) @ np.asarray(R0, float) / self.sc
            if self.hold_rows is not None:
                k_ = ok & self.hold_rows
                self.hist.onset[k_] = on[k_] / self.sc
            if history.get('phi_min') is not None:
                self.hist.phi_min = np.asarray(history['phi_min'], float).copy()
            if history.get('phi_prev') is not None:
                self.hist.phi_prev = np.asarray(history['phi_prev'], float).copy()
            self.hist.state = history.get('state')

    def _pose(self, pose):
        m = self.hr.model
        go = np.asarray(pose['global_orient'], float).reshape(3)
        hp = np.asarray(pose['hand_pose'], float).reshape(15, 3)
        tr = np.asarray(pose['transl'], float).reshape(3)
        if not self.is_rhand:
            go, hp, tr = (go * [1, -1, -1], hp * [1, -1, -1], tr * self.M)
        rel = rel_rotations(go, hp.reshape(-1))
        root_t = tr.copy()
        Rw, Tw = m.global_transforms(rel, root=np.eye(3), root_t=root_t)
        return ((rel, root_t), m.joints[0] + root_t, lbs_fast(m.skin_rest(rel), m.node_weights[: m.n_skin], Rw, Tw, m.joints))

    def _to_c(self, x, cw):
        return (cw + self.sc * (np.asarray(x) - cw)) * (1.0 if self.is_rhand else self.M)

    def _obj(self, cw, part_pose):
        obj_c = _Posed(self.base, *part_pose) if part_pose is not None else self.base
        obj_m = obj_c if self.is_rhand else _Mirrored(obj_c)
        return _Scaled(obj_m, cw, self.sc) if self.sc != 1.0 else obj_m

    def _hist_x(self, xs, cw, part_pose):
        R_, t_ = part_pose if part_pose is not None else (np.eye(3), np.zeros(3))
        xc = self._to_c(xs, cw)
        hx = (xc - np.asarray(t_, float)) @ np.asarray(R_, float) / self.sc
        if self.hold_rows is not None:
            hx[self.hold_rows] = xc[self.hold_rows] / self.sc
        return hx

    def history(self, part_pose=None):
        """The stick history, with the part's pose it was recorded at."""
        R_, t_ = part_pose if part_pose is not None else (np.eye(3), np.zeros(3))
        on = self.hist.onset
        ok = ~np.isnan(on[:, 0])
        on_c = np.full(on.shape, np.nan, np.float32)
        on_c[ok] = on[ok] * self.sc @ np.asarray(R_, float).T + np.asarray(t_, float)
        if self.hold_rows is not None:
            k_ = ok & self.hold_rows
            on_c[k_] = on[k_] * self.sc
        return dict(
            onset_caller=on_c,
            scale=self.sc,
            is_rhand=self.is_rhand,
            part_pose=(np.asarray(R_, float).tolist(), np.asarray(t_, float).tolist()),
            phi_min=None if self.hist.phi_min is None else self.hist.phi_min.astype(np.float32),
            phi_prev=None if self.hist.phi_prev is None else self.hist.phi_prev.astype(np.float32),
            state=self.hist.state,
        )

    def evaluate(self, pose, part_pose=None, commit=False, return_skin=False):
        """The contact at a pose: per finger group the force, area and clearances, the force and torque on the hand, the
        skin at the MANO vertices (rigid, deformed, pressure, contact) and, with node, the loaded skin vertices with their forces."""
        m = self.hr.model
        tic = time.perf_counter()
        pose_k, cw, xs = self._pose(pose)
        obj = self._obj(cw, part_pose)
        R_, t_ = part_pose if part_pose is not None else (np.eye(3), np.zeros(3))
        R_, t_ = (np.asarray(R_, float), np.asarray(t_, float))
        to_c = lambda x: self._to_c(x, cw)
        hk = self.hist.update(self._hist_x(xs, cw, part_pose), self.hist_obj, commit=commit)
        sl_ = hk['slip'] @ R_.T
        if self.hold_rows is not None:
            sl_[self.hold_rows] = hk['slip'][self.hold_rows]
        hk['slip'] = sl_ * (1.0 if self.is_rhand else self.M)
        r = self.lc.evaluate_t(pose_k, obj, mu=self.mu, **hk)
        if self.lc.prev and commit:
            if r['nodes']:
                self.hist.record(r)
            else:
                self.hist.state = None
        mu, sc_ = (self.mu, self.sc)
        x_def = xs.copy()
        p_node = np.zeros(m.n_skin)
        groups, node = ({}, None)
        Fh, Th = (np.zeros(3), np.zeros(3))
        wrist_c = to_c(cw[None])[0]
        tot_n = tot_t = area_on = area_slip = 0.0
        if r['nodes']:
            sk = r['skin']
            x_def[sk] += r['u']
            p_node[sk] = r['p']
            f_c = r['per_node_force'] * sc_**2 * (1.0 if self.is_rhand else self.M)
            x_c = to_c(xs[sk] + r['u'])
            arm = x_c - wrist_c
            Fh, Th = (f_c.sum(0), np.cross(arm, f_c).sum(0))
            A = r['area'] * sc_**2
            pn = r['p'] * A * 0.001
            tn = np.linalg.norm(r['tau'], axis=1) * A * 0.001
            on = r['p'] > P_ON_KPA
            slip = on & (np.linalg.norm(r['tau'], axis=1) >= self.slip_ratio * mu * r['p'])
            gid = self.group_of[sk]
            for i, g in enumerate(self.group_names):
                sel = gid == i
                if not sel.any():
                    continue
                fv = f_c[sel].sum(0)
                nn, tt = (float(pn[sel].sum()), float(tn[sel].sum()))
                a_on = float(A[sel & on].sum())
                sf = float(A[sel & slip].sum() / a_on) if a_on > 0 else 0.0
                groups[g] = dict(
                    force_vec=fv.tolist(),
                    force_n=float(np.linalg.norm(fv)),
                    normal_n=nn,
                    tangential_n=tt,
                    friction_ratio=tt / max(mu * nn, 1e-12),
                    slip_fraction=sf,
                    sliding=bool(sf >= 0.9),
                    area_mm2=a_on,
                )
            tot_n, tot_t = (float(pn.sum()), float(tn.sum()))
            area_on, area_slip = (float(A[on].sum()), float(A[slip].sum()))
            fn_c = r['per_node_normal_force'] * sc_**2 * (1.0 if self.is_rhand else self.M)
            n_c = fn_c / np.maximum(np.linalg.norm(fn_c, axis=1, keepdims=True), 1e-30)
            node = dict(
                index=sk, x=x_c, force=f_c, normal_force=fn_c, normal=n_c, area_mm2=A, pressure_kpa=np.asarray(r['p']), group=gid
            )
        if self.project:
            x_def, _, _ = _project_out(x_def, obj, m.skin_faces)
        d_def = obj.query(x_def[self.usable])[0]
        sf_all = area_slip / area_on if area_on > 0 else 0.0
        rows_m = self.rows_m
        Rw_, Tw_ = m.global_transforms(pose_k[0], root=np.eye(3), root_t=pose_k[1])
        rc = self._rigid_clearance(Rw_, Tw_, cw, part_pose)
        for g, (nc, bc) in rc.items():
            groups.setdefault(
                g,
                dict(
                    force_vec=[0.0, 0.0, 0.0],
                    force_n=0.0,
                    normal_n=0.0,
                    tangential_n=0.0,
                    friction_ratio=0.0,
                    slip_fraction=0.0,
                    sliding=False,
                    area_mm2=0.0,
                ),
            )
            groups[g].update(nail_clearance_mm=nc, bone_clearance_mm=bc)
        out = dict(
            force=Fh,
            torque=Th,
            groups=groups,
            slip_fraction=sf_all,
            sliding=bool(sf_all >= 0.9),
            friction_ratio=tot_t / max(mu * tot_n, 1e-12),
            mano_vertices_rigid=to_c(xs[rows_m]).astype(np.float32),
            mano_vertices_deformed=to_c(x_def[rows_m]).astype(np.float32),
            mano_pressure_kpa=p_node[rows_m].astype(np.float32),
            mano_contact=p_node[rows_m] > P_ON_KPA,
            penetration_mm=float(d_def.min() * 1000.0 * sc_),
            nodes=int(r['nodes']),
            node=node,
            ms=round(1000.0 * (time.perf_counter() - tic), 1),
        )
        if return_skin:
            out['skin'] = dict(
                vertices=to_c(x_def).astype(np.float32),
                vertices_rigid=to_c(xs).astype(np.float32),
                faces=(m.skin_faces if self.is_rhand else m.skin_faces[:, ::-1]).astype(np.int32),
                pressure_kpa=p_node.astype(np.float32),
                contact=p_node > P_ON_KPA,
                displacement=(to_c(x_def) - to_c(xs)).astype(np.float32),
                mano_rows=rows_m.astype(np.int32),
            )
        return out

    def _transforms(self, pose):
        m = self.hr.model
        go = np.asarray(pose['global_orient'], float).reshape(3)
        hp = np.asarray(pose['hand_pose'], float).reshape(15, 3)
        tr = np.asarray(pose['transl'], float).reshape(3)
        if not self.is_rhand:
            go, hp, tr = (go * [1, -1, -1], hp * [1, -1, -1], tr * self.M)
        rel = rel_rotations(go, hp.reshape(-1))
        root_t = tr.copy()
        Rw, Tw = m.global_transforms(rel, root=np.eye(3), root_t=root_t)
        return ((rel, root_t), Rw, Tw, m.joints[0] + root_t)

    def freeze(self, pose, part_pose=None, halo_mm=5.0, *, halo_only=False):
        """Freeze the crop, optionally skipping edges for graph='own' batches."""
        pose_k, _, _, cw = self._transforms(pose)
        self._graph = self.lc.graph_t(pose_k, self._obj(cw, part_pose), halo_mm=halo_mm, halo_only=halo_only)
        return 0 if self._graph is None else len(self._graph['halo' if halo_only else 'keep'])

    def evaluate_batch(self, poses, part_pose=None, graph='own', node=True, max_nodes=MAX_NODES, extras=True):
        """The contact at many poses against the stick history as it stands (peeked). graph 'own': each pose's own
        skin crop and neighbour edges; otherwise the ones of the frozen pose (freeze)."""
        if getattr(self, '_graph', None) is None:
            raise ValueError('evaluate_batch: freeze(pose) first (or the frozen pose did not reach the part)')
        dev = DEV
        tf = [self._transforms(p_) for p_ in poses]
        B = len(tf)
        Rw = np.stack([t_[1] for t_ in tf])
        Tw = np.stack([t_[2] for t_ in tf])
        cw = np.stack([t_[3] for t_ in tf])
        R_, t_ = part_pose if part_pose is not None else (np.eye(3), np.zeros(3))
        f32 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float32, device=dev)
        cwT, Rt, tt = (f32(cw)[:, None], f32(R_), f32(t_))
        Mv = f32(self.M if not self.is_rhand else np.ones(3))
        sc = self.sc
        onset_all = f32(self.hist.onset)
        fx_ = getattr(self.base, 'fixed', None)
        hold_t = None if self.hold_rows is None else torch.as_tensor(self.hold_rows, device=dev)

        def prep(x, bidx, idx=None, *, packed=False):
            # Packed crops have one pose index per node, shared crops one per batch row.
            if packed:
                c_ = cwT[bidx, 0][None]
            else:
                c_ = cwT if bidx is None else cwT[bidx]
            pq = ((c_ + sc * (x - c_)) * Mv - tt) @ Rt
            d, gb = self.base.query_t(pq.reshape(-1, 3))
            d, gb = (d.reshape(x.shape[:2]), gb.reshape(x.shape))
            gc = gb @ Rt.T
            xc_ = gf = None
            dU, gU = (d, gc)
            if fx_ is not None:
                xc_ = (c_ + sc * (x - c_)) * Mv
                df, gf = fx_.query_t(xc_.reshape(-1, 3))
                df, gf = (df.reshape(x.shape[:2]), gf.reshape(x.shape))
                use_ = df < d
                dU, gU = (torch.where(use_, df, d), torch.where(use_[..., None], gf, gc))
            if idx is None:
                return (dU / sc, gU * Mv, None)
            on = onset_all[idx]
            valid = ~torch.isnan(on[:, 0])
            xh = pq / sc
            gh = gb / gb.norm(dim=-1, keepdim=True).clamp(min=1e-30)
            if fx_ is not None:
                hr_ = hold_t[idx][None, :, None]
                xh = torch.where(hr_, xc_ / sc, xh)
                gh = torch.where(hr_, gf / gf.norm(dim=-1, keepdim=True).clamp(min=1e-30), gh)
            w = torch.where(valid[None, :, None], xh - torch.nan_to_num(on)[None], torch.zeros_like(xh))
            slip = (w - (w * gh).sum(-1, keepdim=True) * gh) * 1000.0
            sl_c = slip @ Rt.T
            if fx_ is not None:
                sl_c = torch.where(hr_, slip, sl_c)
            return (dU / sc, gU * Mv, sl_c * Mv)

        gph = self._graph
        from functools import partial

        if graph == 'own':
            graphs = self.lc.graphs_t(Rw, Tw, gph['halo'], prep)
            out_b = self.lc.evaluate_batch_t(Rw, Tw, graphs, partial(prep, packed=True),
                                             mu=self.mu, max_nodes=max_nodes, packed=True)
        else:
            prepare = partial(prep, idx=gph['keep'])
            out_b = self.lc.evaluate_batch_t(Rw, Tw, gph, prepare, mu=self.mu, max_nodes=max_nodes)
        mu = self.mu
        mir = 1.0 if self.is_rhand else self.M
        dd_by_b = {}
        if extras:
            rows_ = [(b_, out_b[b_]['xs'] + out_b[b_]['u']) for b_ in range(B) if out_b[b_] is not None]
            if rows_:
                xcat_ = torch.as_tensor(np.concatenate([x_ for _, x_ in rows_], 0), dtype=torch.float32, device=dev)
                bi_ = torch.tensor([b_ for b_, x_ in rows_ for _ in range(len(x_))], device=dev)
                cb_ = cwT[bi_][:, 0]
                xq_ = (cb_ + sc * (xcat_ - cb_)) * Mv
                pq_ = (xq_ - tt) @ Rt
                dq_ = self.base.query_t(pq_)[0]
                if fx_ is not None:
                    dq_ = torch.minimum(dq_, fx_.query_t(xq_)[0])
                dcat_ = dq_.cpu().numpy()
                r0_ = 0
                for b_, x_ in rows_:
                    dd_by_b[b_] = dcat_[r0_ : r0_ + len(x_)]
                    r0_ += len(x_)
        res = []
        for b in range(B):
            r = out_b[b]
            if r is None:
                res.append(None)
                continue
            keep = r['skin']
            gid = self.group_of[keep]
            to_c = lambda x: (cw[b] + sc * (x - cw[b])) * mir
            f_c = r['per_node_force'] * sc**2 * mir
            fn_c = r['per_node_normal_force'] * sc**2 * mir
            x_c = to_c(r['xs'] + r['u'])
            wrist_c = to_c(cw[b][None])[0]
            A = r['area'] * sc**2
            p = r['p']
            tn_ = np.linalg.norm(r['tau'], axis=1)
            pn, tn = (p * A * 0.001, tn_ * A * 0.001)
            on_ = p > P_ON_KPA
            slip = on_ & (tn_ >= self.slip_ratio * mu * p)
            groups = {}
            for i, g in enumerate(self.group_names):
                sel = gid == i
                if not sel.any():
                    continue
                fv = f_c[sel].sum(0)
                nn, tt_ = (float(pn[sel].sum()), float(tn[sel].sum()))
                a_on = float(A[sel & on_].sum())
                sf = float(A[sel & slip].sum() / a_on) if a_on > 0 else 0.0
                groups[g] = dict(
                    force_vec=fv.tolist(),
                    force_n=float(np.linalg.norm(fv)),
                    normal_n=nn,
                    tangential_n=tt_,
                    friction_ratio=tt_ / max(mu * nn, 1e-12),
                    slip_fraction=sf,
                    sliding=bool(sf >= 0.9),
                    area_mm2=a_on,
                )
            a_on, a_sl = (float(A[on_].sum()), float(A[slip].sum()))
            sf_all = a_sl / a_on if a_on > 0 else 0.0
            dd = np.zeros(1)
            rc = {}
            if extras:
                dd = dd_by_b[b]
                rc = self._rigid_clearance(Rw[b], Tw[b], cw[b], part_pose)
            for g, (nc, bc) in rc.items():
                groups.setdefault(
                    g,
                    dict(
                        force_vec=[0.0, 0.0, 0.0],
                        force_n=0.0,
                        normal_n=0.0,
                        tangential_n=0.0,
                        friction_ratio=0.0,
                        slip_fraction=0.0,
                        sliding=False,
                        area_mm2=0.0,
                    ),
                )
                groups[g].update(nail_clearance_mm=nc, bone_clearance_mm=bc)
            o = dict(
                force=f_c.sum(0),
                torque=np.cross(x_c - wrist_c, f_c).sum(0),
                groups=groups,
                slip_fraction=sf_all,
                sliding=bool(sf_all >= 0.9),
                friction_ratio=float(tn.sum()) / max(mu * float(pn.sum()), 1e-12),
                nodes=len(keep),
                penetration_learned_mm=float(dd.min() * 1000.0),
            )
            if node:
                o['node'] = dict(
                    index=keep,
                    x=x_c,
                    force=f_c,
                    normal_force=fn_c,
                    normal=fn_c / np.maximum(np.linalg.norm(fn_c, axis=1, keepdims=True), 1e-30),
                    area_mm2=A,
                    pressure_kpa=p,
                    group=gid,
                )
            res.append(o)
        return res

    def _rigid_clearance(self, Rw, Tw, cw, part_pose):
        m = self.hr.model
        if not hasattr(self, '_rig'):
            nail = np.flatnonzero(self.hr.skin_kind == 3)
            bone = np.flatnonzero(m.node_kind == 2)
            idx = np.concatenate([nail, bone])
            jb = m.bone_joint[m.node_bone[idx]]
            gj = np.full(16, -1, np.int64)
            for i, (g, js) in enumerate(GROUPS.items()):
                gj[list(js)] = i
            self._rig = (idx, len(nail), jb, gj[jb])
        idx, n_nail, jb, gid = self._rig
        X = m.nodes[idx]
        x = np.einsum('pab,pb->pa', Rw[jb], X - m.joints[jb]) + Tw[jb]
        R_, t_ = part_pose if part_pose is not None else (np.eye(3), np.zeros(3))
        xc = (cw + self.sc * (x - cw)) * (1.0 if self.is_rhand else self.M)
        d = self.base.query((xc - np.asarray(t_, float)) @ np.asarray(R_, float))[0] * 1000.0
        if getattr(self.base, 'fixed', None) is not None:
            d = np.minimum(d, self.base.fixed.query(xc)[0] * 1000.0)
        out = {}
        for i, g in enumerate(self.group_names):
            sel = gid == i
            nl, bn = (sel.copy(), sel.copy())
            nl[n_nail:] = False
            bn[:n_nail] = False
            out[g] = (float(d[nl].min()) if nl.any() else None, float(d[bn].min()) if bn.any() else None)
        return out

    def moment_about(self, ev, point, axis, mu=None):
        """The contact's moment on the part about an axis from an evaluation: from the normal forces, with the
        friction, and the friction's capacity."""
        out = dict(drive_normal=0.0, drive_total=0.0, friction_capacity=0.0, groups={})
        nd = ev.get('node')
        if nd is None:
            return out
        a = np.asarray(axis, float)
        a = a / np.linalg.norm(a)
        r = nd['x'] - np.asarray(point, float)
        mt = np.cross(r, -nd['force']) @ a
        mn = np.cross(r, -nd['normal_force']) @ a
        axr = np.cross(a[None], r)
        n = nd['normal']
        pt = axr - (axr * n).sum(1, keepdims=True) * n
        cap = (self.mu if mu is None else float(mu)) * np.linalg.norm(nd['normal_force'], axis=1) * np.linalg.norm(pt, axis=1)
        out.update(drive_normal=float(mn.sum()), drive_total=float(mt.sum()), friction_capacity=float(cap.sum()))
        for i, g in enumerate(self.group_names):
            sel = nd['group'] == i
            if sel.any():
                out['groups'][g] = dict(
                    drive_normal=float(mn[sel].sum()), drive_total=float(mt[sel].sum()), friction_capacity=float(cap[sel].sum())
                )
        return out
