"""Hold wrap by circle closure: the holding hand's wrap round a bar-like part (a bottle's body), from the grasp template's
re-grip on the bar.

Placements (positions every ~4 mm over the middle 80 % of the bar, rolls every 15 deg, both senses, tilts 0 / +-15 deg) put the
hand on the bar in one of two ways:
  phalanx   the bar along the four long fingers' proximal phalanges, PHALANX_FRAC of each phalanx past its MCP joint, in a hand
            half way between the open hand and the template's posture with the knuckles at PHALANX_KNUCKLE_DEG; the fingers
            first close joint by joint, and a start counts only if three fingers close by PRECURL_MIN_DEG or more
  palm      the template's grip centre on the bar, each placement also with the bar 10 / 5 mm nearer the finger bases
A placement with the palm in the object or through a sheet of it is not closed; the rest are closed in order of wrist comfort.
Start: each digit at the clear posture nearest the template's open posture (L-BFGS on the joints against the part, the rest of
the object and the joints' ranges; at the palm placement no digit turns back round the bar), the wrist sliding with the palm on
the bar when no posture clears.
Closure (the lasso): per digit a circle centred on the digit's own chord of the bar, in the bar's cross-section at the digit's
base, started on the digit's palmar skin and shrunk to the bar's inscribed half-width less LASSO_PRESS; every palmar point outside
it is pulled in (one-sided), each segment pulled onto the bar's surface as the circle shrinks, against penetration of the part and
of the rest of the object, the thumb kept off the fingers and the joints' anatomical ranges (MANO's main axis of every joint and
the thumb base's second axis; nothing twists), the hand nudged within NUDGE_MAX_DEG / NUDGE_MAX_MM with the palm on the bar.
Validity: no point deeper than ring_wrap's tolerances in the part or in the object, no hand edge through a sheet of the object; the
written wraps are confirmed hand-first. The wraps are written as grasp optimization results (joint_grasp_trace.{npz,json}; the
last state is the closed hand), which the later steps read unchanged.

Rounds: default_round (both placements, one closure kept per pair) and push_round (the palm placement with the part's grid for
the placement's push and palm check, for a pair whose default round has no valid wrap). support_z (m, world z) adds the surface
the object stands on as an obstacle for the placement, the closure and the validity.
"""
import json
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot

from fulldexart.grasp_synthesis import validation_collision as BC
from fulldexart.grasp_synthesis import deformable_inputs as DS
from fulldexart.grasp_synthesis import ring_wrap as RW
from fulldexart.grasp_synthesis import placement_comfort as SF
from fulldexart.grasp_synthesis.validation_report import HF_OTHER_MM, HF_PART_MM
from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
from fulldexart.grasp_synthesis.other_contact import OtherContact
from fulldexart.scene import joint_grasp_optimizer as J
from fulldexart.scene.hand_joint_bounds import HandJointBounds

M_IN = 10                         # L-BFGS iterations per closure step
PART_W, REST_W, SELF_W = 3e6, 3e6, 1e6
LIM_W, REG_W = 30., 1e-3
DEV_W = 10.                       # the start's pull to the template's open posture (0.1 rad of change costs 0.1)
LIM_MAIN_W = 3e3                  # the joints' ranges on their main axes inside a step (1 deg past costs ~1); clamped after it
CONTACT_W, CONTACT_DMAX, CONTACT_HUBER = 1e2, 0.025, 2e-4   # each segment's nearest palmar point within 25 mm pulled onto the
                                  # bar with a constant pull (0.1 per mm) until 0.2 mm, so every segment's contact is worth the same
RAT_TOL = 2e-4                    # a digit's distal centroid may travel back round the bar by 0.2 mm in the start
SHIFT_PREF = 1e-3                 # per mm of the palm placement's shift, so that a placement's larger shift is tried first (energy)
START_TURN_MAX = 7.5              # the start's turn of the hand, at most half the placement grid's 15 deg step
RAT_W_START, RAT_ACCEPT = 1e9, 1e-3   # the start's penalty on a digit travelling back round the bar, and its test: a digit is
                                  # clear only if its centroid went back <= 1 mm
NUDGE_ROT_W, NUDGE_TAN_W, NUDGE_NRM_W = 1e2, 1e6, 1e4   # the hand's turn about the palm's contact (5 deg ~0.8) and shift along
                                                       # the bar (1 mm costs 1) / across it (1 mm 0.01)
# the lasso: each digit's circle (centred on its chord, in the bar's cross-section at the digit's base) starts on the digit's
# palmar skin (its median distance from the centre) and shrinks to the bar's half-chord less LASSO_PRESS; every palmar point
# outside it is pulled in, against the part, the object, the other digits and the joints' ranges. The first LASSO_HOLD0 steps
# hold the lasso at its first size while the collisions resolve; a closure that still collides is kept and marked invalid
LASSO_W, LASSO_HUB = 6e2, 0.002   # a constant-tension lasso: mean over a digit's palmar points of the excess over its radius,
                                  # quadratic within 2 mm then linear
LASSO_PRESS = 0.003               # the lasso ends this far inside the bar's half-chord (the grip's squeeze)
LASSO_STEPS, LASSO_HOLD0, LASSO_HOLD1 = 30, 3, 5   # shrinking steps; steps at the first size; steps at the last
LASSO_STEP0 = 2000                # trace step numbers of the lasso (step -1: the start)
PRECURL_DEG, PRECURL_MAX = 2.0, 70         # the joint-by-joint closing: flexion per step on each joint's main axis; steps at most
PRECURL_MM, PRECURL_REST_MM = 0.5, 0.8     # a segment this close to the bar / the rest of the object touches
PRECURL_STEP0 = 0                 # trace step numbers of the joint-by-joint closing (before the lasso)
PRECURL_WAIT = 6                  # steps a blocked joint is tried again before it stops for good
LASSO_PALM_MM, NUDGE_MAX_MM = 0.5, 5.0     # the palm held within 0.5 mm of the bar in the closure; the nudge's shift at most 5 mm
NUDGE_MAX_DEG = START_TURN_MAX    # the nudge's turn at most
DIVERSE_ROLL_DEG = 30.            # placements this close in roll (same sense) to a valid closed wrap wait
START_TRY_MAX = 120               # placements whose start is tried (per shift); past it with too few clear starts the least-bad
                                  # are closed
PALM_W, PALM_KEEP_MM = 3e6, 1.0   # the start's wrist may slide only while the palm stays on the bar (soft-min within 1 mm)
TRACE_COLS = ('cx', 'cy', 'cz', 'mx', 'my', 'mz', 'e1x', 'e1y', 'e1z', 'e2x', 'e2y', 'e2z', 'r', 'phi', 'h', 's', 'own', 'active',
              'stall', 'lag', 'reason')       # one row per digit per closure step (reason: 0 on, 1 contact, 2 blocked, 3 limit, 4 turn)
TRACE_REASON = {None: 0, 'contact': 1, 'blocked': 2, 'limit': 3, 'turn': 4}
WRIST_W = 1e5                     # the start's wrist shift (1 mm costs 0.1, as 0.1 rad of a joint)
PAD_FRACTION = 0.35               # the pad: this inner fraction of the distal segment's vertices
DIGIT_JOINTS = {'index': (0, 1, 2), 'middle': (3, 4, 5), 'little': (6, 7, 8), 'ring': (9, 10, 11), 'thumb': (12, 13, 14)}
BASE_JOINT = {'index': 1, 'middle': 4, 'little': 7, 'ring': 10, 'thumb': 13}     # MANO joints (0 = wrist)
TIP_JOINT = {'index': 3, 'middle': 6, 'little': 9, 'ring': 12, 'thumb': 15}

TOP = 4                           # wraps written per placement and pair
TILTS = (0., -15., 15.)           # the hand's tilts about the palm's normal (deg)
MAX_CLOSE = 16                    # closures per placement and pair at most
REST_MARGIN_MM = 0.6              # the rest of the object's field minus this margin in the start and the closure
CROSS_TOL_MM = 0.75               # a hand edge may cross a sheet of the rest of the object by this much (a touch is not a crossing)
PHALANX_FRAC = 0.35               # the phalanx placement: the bar this far along the proximal phalanges past the MCP joints
PHALANX_KNUCKLE_DEG = 30.         # the phalanx placement: the four long fingers' knuckle flexion (MANO's main axis)
PRECURL_MIN_DEG = 90.             # the phalanx placement: a start counts if the closing flexes three fingers by this much
# per placement: phalanx (the phalanx placement and its joint-by-joint closing), push_sdf (the part's grid for the placement's push
# and palm check where it reads deeper than 2.5 mm inside), fail_defer (an orientation's placements wait after this many starts
# without a clear start; 0 never), start_try_max (placements whose start is tried, per shift), shifts (mm, largest first)
PLACEMENTS = dict(phalanx=dict(phalanx=True, push_sdf=True, fail_defer=2, start_try_max=240, shifts=()),
                  palm=dict(phalanx=False, push_sdf=False, fail_defer=0, start_try_max=START_TRY_MAX, shifts=(10., 5., 0.)))
SEED = 0                          # the bar's surface samples (part.sample, bar_region), per pair


class SupportSurfaces(RW.Surfaces):
    """ring_wrap's distances with the surface the object stands on counted as part of the object: a point's whole-object
    distance (mm) is at most its height above support_z (m, world z)."""

    def __init__(self, pd, field, device, support_z):
        super().__init__(pd, field, device)
        self.support_z = float(support_z)

    def __call__(self, P):
        dp, dw = super().__call__(P)
        P_ = np.asarray(P, float).reshape(-1, 3)
        return dp, np.minimum(np.asarray(dw, float), (P_[:, 2] - self.support_z) * 1e3)


def rodrigues(w):
    """The rotation matrix of a rotation vector w (rad), torch, differentiable (also at 0)."""
    th = w.norm() + 1e-12
    k = w / th
    K = torch.zeros(3, 3, dtype=w.dtype, device=w.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=w.dtype, device=w.device) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def in_range(hp, bounds):
    """The posture with every joint's component on MANO's main axis (and the thumb base's on its second) inside the joint's
    anatomical range, the rest untouched. The closure holds the joints there from its first step, so the placement and the
    clear start see that hand."""
    rv = np.asarray(hp, float).reshape(15, 3).copy()
    for j, c in [(j, 0) for j in range(15)] + [(12, 1)]:
        b = bounds.basis[j, c].numpy().astype(float)
        now = float(rv[j] @ b)
        rv[j] += (min(max(now, float(bounds.lower[j, c])), float(bounds.upper[j, c])) - now) * b
    return rv.reshape(-1)


class Closure:
    """The circle closure of one placement. `sd_part` / `sd_rest`: differentiable signed distances (m) of (N, 3) points."""

    def __init__(self, placed, hp_start, bounds, sd_part, sd_rest, part_scene, centre, axis, rov, device, opt, faces):
        self.dev = device
        self.opt, self.faces = opt, faces                         # the placement's settings; the hand's faces (torch, long)
        f32 = dict(dtype=torch.float32, device=device)
        self.placed = {k: v for k, v in placed.items() if k != 'hand_pose'}
        self.start = torch.tensor(np.asarray(hp_start, float).reshape(15, 3), **f32)
        self.A = bounds.basis[:, 0].to(**f32)                     # MANO main axis per joint (caller's side)
        self.A2 = bounds.basis[12, 1].to(**f32)                   # the thumb base's second axis
        self.lo, self.hi = bounds.lower[:, 0].to(**f32), bounds.upper[:, 0].to(**f32)
        self.q0 = (self.start * self.A).sum(1)
        self.q1t = float(self.start[12] @ self.A2)                 # the thumb base on its second axis
        self.lo1t, self.hi1t = float(bounds.lower[12, 1]), float(bounds.upper[12, 1])
        self.delta = torch.zeros(15, requires_grad=True, **f32)
        self.dth = torch.zeros(1, requires_grad=True, **f32)
        self.sd_part, self.sd_rest = sd_part, sd_rest
        self.scene, self.c0 = part_scene
        self.axis = np.asarray(axis, float) / np.linalg.norm(axis)
        self.centre = np.asarray(centre, float)
        self.rov = rov
        self.ids = {g: np.flatnonzero(np.isin(rov, RW.REGIONS[g])) for g in DIGIT_JOINTS}
        self.thumb_ids = torch.as_tensor(np.flatnonzero(np.isin(rov, RW.REGIONS['thumb'][1:])), device=device)
        self.finger_ids = torch.as_tensor(np.flatnonzero(np.isin(rov, [3, 4, 5, 6, 7, 8])), device=device)   # index + middle
        self.onehot = torch.zeros(15, 1, **f32)
        self.onehot[12] = 1.
        self.nudge_on = False                                      # on in the closure
        self.dR = torch.zeros(3, requires_grad=True, **f32)       # the hand's nudge (rotation about the pivot, shift)
        self.dT = torch.zeros(3, requires_grad=True, **f32)
        self.pivot = torch.tensor(self.centre, **f32)              # set by the caller: the palm's contact on the bar (chord A)
        self.u = None                                              # set by the caller: the chord direction (palm side)
        self.local = None                                          # set by the caller: p -> (bar centre, bar axis) at p's position
        self.palm_t = torch.as_tensor(np.flatnonzero(np.isin(rov, RW.REGIONS['palm'])), device=device)

    def _rot(self):
        # dR in rad, dT in cm: a unit of each moves the hand's points by centimetres, as a unit of a joint angle moves a fingertip
        return rodrigues(self.dR)

    def nudge(self, X):
        """The hand's rigid nudge, X (N, 3) -> (X - pivot) R^T + pivot + dT."""
        if not self.nudge_on:
            return X
        return (X - self.pivot) @ self._rot().T + self.pivot + 0.01 * self.dT     # dT in cm

    def nudge_rigid(self):
        """The nudge as (R, T) for ring_wrap.apply_rigid (V -> V R^T + T)."""
        with torch.no_grad():
            Rn = self._rot().cpu().numpy().astype(float)
            pv = self.pivot.cpu().numpy().astype(float)
            return Rn, pv - pv @ Rn.T + 0.01 * self.dT.cpu().numpy().astype(float)

    def _flex_world(self, g):
        """The digit's base joint flexion axis in the world (MANO's main axis of that joint, turned by the hand's root)."""
        from scipy.spatial.transform import Rotation as _R
        go = np.asarray(self.placed['global_orient'], float).reshape(3)
        a = self.A[DIGIT_JOINTS[g][0]].detach().cpu().numpy().astype(float)
        a = _R.from_rotvec(go).as_matrix() @ a
        return a / (np.linalg.norm(a) + 1e-12)

    def pose(self):
        rv = self.start + self.delta[:, None] * self.A + self.onehot * self.dth * self.A2[None]
        return rv.reshape(-1)

    def forward(self):
        V, Jt = K.mano_forward(dict(self.placed, hand_pose=self.pose()), self.dev)
        return (self.nudge(V), self.nudge(Jt.reshape(-1, 3))) if self.nudge_on else (V, Jt)

    def surface_radius(self, c, d):
        """Distance from c along d to the part's surface (ray cast from inside the bar), else None."""
        import open3d as o3d
        r = np.concatenate([c - self.c0, d]).astype(np.float32)[None]
        t = self.scene.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()[0]
        return float(t) if np.isfinite(t) else None

    def resolve(self, iters=60, move_wrist=False, palm_ids=None):
        rat = self.rat = None
        if not self.opt['phalanx']:                  # the phalanx placement's fingers open to clear; the closure closes them
            # no digit turns back round the bar to clear: each digit's distal points keep their angle about the bar's centre line or
            # go on the way the digit turns when it flexes; their distance from the bar is free (a fingertip behind the bar may curl
            # on into the gap, or lift over the bar, but not straighten back out)
            with torch.no_grad():
                f32_ = dict(dtype=torch.float32, device=self.dev)
                V0r = self.forward()[0]
                ax = self.axis
                e1 = np.cross(ax, [0., 0., 1.]) if abs(ax[2]) < 0.9 else np.cross(ax, [1., 0., 0.])
                e1 /= np.linalg.norm(e1)
                fr = (torch.tensor(self.centre, **f32_), torch.tensor(ax, **f32_), torch.tensor(e1, **f32_), torch.tensor(np.cross(ax, e1), **f32_))

                def ang(P):
                    P = P - fr[0]
                    P = P - (P @ fr[1])[:, None] * fr[1][None]
                    return torch.atan2(P @ fr[3], P @ fr[2]), P.norm(dim=1)
                # per digit, its distal segment's centroid (per point is too strict: a digit curling on swings the near end of
                # its distal segment back a little about the joints)
                dist = [torch.as_tensor(np.flatnonzero(self.rov == RW.REGIONS[g][2]), device=self.dev) for g in DIGIT_JOINTS]
                sens = []
                for g, di in zip(DIGIT_JOINTS, dist):
                    d_ = torch.zeros(15, **f32_)
                    d_[list(DIGIT_JOINTS[g])] = 0.05
                    Vf = K.mano_forward(dict(self.placed, hand_pose=(self.start + d_[:, None] * self.A).reshape(-1)), self.dev)[0]
                    a0_, _r = ang(V0r[di].mean(0, keepdim=True)); a1_, _r = ang(Vf[di].mean(0, keepdim=True))
                    sens.append(1. if float(torch.remainder(a1_ - a0_ + np.pi, 2 * np.pi) - np.pi) >= 0 else -1.)
                cen0 = torch.stack([V0r[di].mean(0) for di in dist])
                a0r, r0r = ang(cen0)
                rat = (dist, torch.tensor(sens, **f32_), a0r, r0r, ang)
        self.rat = rat
        # the start: the clear posture nearest the template's open posture (this closure's start), every joint free on its main
        # axis (and the thumb base on its second): L-BFGS against penetration of the part and of the rest of the object and the
        # joints' ranges, plus DEV_W x the squared change. Returns the posture (45,) and each digit's (min part, min rest, travel
        # back) distance (m); the closure's state is reset
        dT = torch.zeros(3, dtype=torch.float32, device=self.dev, requires_grad=True)       # the wrist's shift
        # the moved wrist may also turn about the palm's contact on the bar (self.pivot; dRs in rad), a shift along the bar dear: a
        # digit whose base is in the bar is freed by lifting that side of the hand with the palm on the bar
        dRs = torch.zeros(3, dtype=torch.float32, device=self.dev, requires_grad=True)
        rot_on = bool(move_wrist)
        t_unit = 0.01 if rot_on else 1.       # with the turn, the shift in cm (a unit of each moves the hand centimetres)
        ax_t = torch.tensor(self.axis, dtype=torch.float32, device=self.dev)
        opt = torch.optim.LBFGS([self.delta, self.dth] + ([dT] if move_wrist else []) + ([dRs] if rot_on else []), lr=1., max_iter=iters,
                                max_eval=int(2.5 * iters), history_size=20, tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn='strong_wolfe')

        def moved(V):
            if rot_on:
                V = (V - self.pivot) @ rodrigues(dRs).T + self.pivot
            return V + t_unit * dT

        def closure():
            opt.zero_grad()
            V, _J = self.forward()
            V = moved(V)
            dp, dr = self.sd_part(V), self.sd_rest(V)
            q, q1 = self.q0 + self.delta, self.q1t + self.dth
            loss = PART_W * (torch.relu(4e-4 - dp) ** 2).sum() + REST_W * (torch.relu(8e-4 - dr) ** 2).sum() \
                + LIM_MAIN_W * ((torch.relu(self.lo - q) ** 2).sum() + (torch.relu(q - self.hi) ** 2).sum()) \
                + LIM_W * ((torch.relu(self.lo1t - q1) ** 2).sum() + (torch.relu(q1 - self.hi1t) ** 2).sum()) \
                + DEV_W * ((self.delta ** 2).sum() + (self.dth ** 2).sum())
            dTm = t_unit * dT
            if rot_on:
                dTa = (dTm @ ax_t) * ax_t
                loss = loss + WRIST_W * ((dTm - dTa) ** 2).sum() + NUDGE_TAN_W * (dTa ** 2).sum() + NUDGE_ROT_W * (dRs ** 2).sum()
            loss = loss + PART_W * (torch.relu(4e-4 - self.sd_part(V[self.faces].mean(1))) ** 2).sum()
            # the closure's thumb-finger keep-out, cleared here too: a start inside it cannot be left without a digit turning back
            D_ = torch.cdist(V[self.thumb_ids], V[self.finger_ids], compute_mode='donot_use_mm_for_euclid_dist')
            loss = loss + SELF_W * (torch.relu(0.003 - D_) ** 2).sum()
            if rat is not None:                        # travel back round the bar (m of arc at the start's radius)
                loss = loss + RAT_W_START * (torch.relu(self.back_of(V) - RAT_TOL) ** 2).sum()
            if palm_ids is not None:                   # the palm stays on the bar: soft-min of its distance within PALM_KEEP_MM
                dpp_ = dp[palm_ids]
                smin = -5e-4 * torch.logsumexp(-dpp_ / 5e-4, 0)
                loss = loss + PALM_W * torch.relu(smin - PALM_KEEP_MM * 1e-3) ** 2
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            q = torch.minimum(torch.maximum(self.q0 + self.delta, self.lo), self.hi)
            self.delta.copy_(q - self.q0)
            hp = self.pose().cpu().numpy().astype(float)
            V, _J = self.forward()
            V = moved(V)
            dp, dr = self.sd_part(V).cpu().numpy(), self.sd_rest(V).cpu().numpy()
            self.last_dT = t_unit * dT.detach().cpu().numpy().astype(float)
            Rm = rodrigues(dRs).cpu().numpy().astype(float) if rot_on else np.eye(3)
            pv = self.pivot.cpu().numpy().astype(float)
            self.last_R, self.last_T = Rm, (pv - pv @ Rm.T if rot_on else 0.) + self.last_dT     # V -> V R^T + T
            self.last_deg = float(np.degrees(float(dRs.norm()))) if rot_on else 0.
            back = self.back_of(V).cpu().numpy() if rat is not None else np.zeros(len(DIGIT_JOINTS))
            self.delta.zero_(); self.dth.zero_()
        return hp, {g: (float(dp[ids].min()), float(dr[ids].min()), float(back[i])) for i, (g, ids) in enumerate(self.ids.items())}

    def back_of(self, V):
        """Each digit's distal centroid's travel back round the bar since the placement (m of arc, > 0 = back),
        for one hand (N, 3) or a batch (B, N, 3)."""
        dist, sens, a0r, r0r, ang = self.rat
        cen = torch.stack([V[..., di, :].mean(-2) for di in dist], -2)
        a_, _r = ang(cen.reshape(-1, 3))
        a_ = a_.reshape(cen.shape[:-1])
        return -sens * (torch.remainder(a_ - a0r + np.pi, 2 * np.pi) - np.pi) * r0r

    def _precurl(self, snap, mark):
        """The four fingers close joint by joint before the lasso, the way a hand curls round a bar. Every finger joint flexes on
        its main axis by PRECURL_DEG a step unless its own step drives a segment it moves (its own and those beyond it) into the
        bar or the rest of the object, or closer to them within PRECURL_MM / PRECURL_REST_MM, or a middle / distal segment
        closer within 2 mm of the palm or 3 mm of the thumb; a joint blocked PRECURL_WAIT steps running stops, as does one at
        its range. Contact a segment already had does not stop it. The proximal segment's skin within 10 mm of its MCP joint
        (the knuckle pads, on the bar with the palm from the placement) does not count as a touch."""
        fingers = [g for g in DIGIT_JOINTS if g != 'thumb']
        with torch.no_grad():
            V, Jt = self.forward()
            segs = {}
            for g in fingers:
                mcp_ = Jt.reshape(-1, 3)[BASE_JOINT[g]]
                segs[g] = []
                for i_, r_ in enumerate(RW.REGIONS[g]):
                    ids_ = np.flatnonzero(self.rov == r_)
                    if i_ == 0:
                        ids_ = ids_[(V[ids_] - mcp_).norm(dim=1).cpu().numpy() >= 0.010]
                    segs[g].append(torch.as_tensor(ids_, device=self.dev))
            active = {g: [True, True, True] for g in fingers}
            step = float(np.radians(PRECURL_DEG))
            band = (PRECURL_MM * 1e-3, PRECURL_REST_MM * 1e-3, 0.002, 0.003)      # part, rest of the object, palm, thumb

            def seg_meas(V_, g, i_):
                """Segment i_ of finger g: its nearest distance (m) to the part, the rest, the palm and the thumb."""
                ids_ = segs[g][i_]
                if not len(ids_):
                    return None
                P_ = V_[ids_]
                m_ = [float(self.sd_part(P_).min()), float(self.sd_rest(P_).min()), 1., 1.]
                if i_ >= 1:
                    m_[2] = float(torch.cdist(P_, V_[self.palm_t], compute_mode='donot_use_mm_for_euclid_dist').min())
                    m_[3] = float(torch.cdist(P_, V_[self.thumb_ids], compute_mode='donot_use_mm_for_euclid_dist').min())
                return m_

            def driven(a_, b_):
                """The step drove the segment into the bar / the rest (below 0), or closer within its contact band."""
                return any(a_[c] < (0. if c < 2 else -1.) or (a_[c] < band[c] and a_[c] < b_[c] - 1e-5) for c in range(4))

            def meas_all(V_):
                return {g: [seg_meas(V_, g, i_) for i_ in range(3)] for g in fingers}
            before = meas_all(V)
            waits = {g: [0, 0, 0] for g in fingers}
            for k in range(PRECURL_MAX):
                if not any(any(a) for a in active.values()):
                    break
                # each joint is tested alone: it flexes unless its own step drives a segment it moves (its own and those beyond
                # it) into the geometry; a blocked joint waits and is tried again (PRECURL_WAIT steps)
                ok = {}
                for g in fingers:
                    for i_, j in enumerate(DIGIT_JOINTS[g]):
                        if not active[g][i_]:
                            continue
                        room = float(self.hi[j] - self.q0[j]) - float(self.delta[j])
                        if room <= 1e-6:
                            active[g][i_] = False
                            continue
                        d0 = self.delta[j].clone()
                        self.delta[j] = d0 + min(step, room)
                        Vj = self.forward()[0]
                        why_ = [(s_, c_, round(before[g][s_][c_] * 1e3, 2), round(m_[c_] * 1e3, 2)) for s_ in range(i_, 3)
                                if before[g][s_] is not None for m_ in [seg_meas(Vj, g, s_)] for c_ in range(4)
                                if m_[c_] < (0. if c_ < 2 else -1.) or (m_[c_] < band[c_] and m_[c_] < before[g][s_][c_] - 1e-5)]
                        bad = bool(why_)
                        self.delta[j] = d0
                        ok[j] = (g, i_, not bad)
                        waits[g][i_] = waits[g][i_] + 1 if bad else 0
                        if waits[g][i_] >= PRECURL_WAIT:
                            active[g][i_] = False
                prev = self.delta.clone()
                for j, (g, i_, fine) in ok.items():
                    if fine:
                        self.delta[j] = torch.clamp(self.delta[j] + step, max=max(float(self.hi[j] - self.q0[j]), float(self.delta[j])))
                V = self.forward()[0]
                after = meas_all(V)
                for g in fingers:                          # the joints' steps together may still drive a segment in
                    for s_ in range(3):
                        if after[g][s_] is not None and before[g][s_] is not None and driven(after[g][s_], before[g][s_]):
                            for i_ in range(s_ + 1):
                                self.delta[DIGIT_JOINTS[g][i_]] = prev[DIGIT_JOINTS[g][i_]]
                V = self.forward()[0]
                before = meas_all(V)
                snap(PRECURL_STEP0 + k, V.cpu().numpy(), mark(V))
            self.precurl_deg = {g: [round(float(np.degrees(float(self.delta[j]))), 1) for j in DIGIT_JOINTS[g]] for g in fingers}
            V = self.forward()[0]
            dp_ = self.sd_part(V)
            self.precurl_contacts = int(sum(1 for g in fingers for ids_ in segs[g] if len(ids_) and float(dp_[ids_].min()) < 0.002))

    def _lasso(self, circ, snap, f32):
        """The closure (see LASSO_W). Returns the posture (45,) and per-digit info."""
        DIG = list(DIGIT_JOINTS)
        self.nudge_on = True
        ax_t = torch.tensor(self.axis, **f32)

        def inplane(V_, g):
            C = circ[g]
            P = V_[C['S']] - C['c_t']
            P = P - (P @ C['m_t'])[:, None] * C['m_t'][None]
            return P
        with torch.no_grad():
            V0 = self.forward()[0]
        # the thumb's metacarpal (region 0) is the base of the hand, not a segment that wraps: off its lasso
        Sth = circ['thumb']['S']
        keep_m = torch.as_tensor(self.rov[Sth.cpu().numpy()] != RW.REGIONS['thumb'][0], device=self.dev)
        circ['thumb']['S'] = Sth[keep_m]
        circ['thumb']['seg_masks'] = [mk[keep_m] for mk in circ['thumb']['seg_masks']]       # per segment, on the trimmed points
        circ['thumb']['S_rat_mask'] = circ['thumb']['S_rat_mask'][keep_m]
        R0, Rend = {}, {}
        for g in DIG:
            C = circ[g]
            R0[g] = float(inplane(V0, g).norm(dim=1).median())          # the lasso on the digit's palmar skin
            rb_ = min(C['rbar'], C['rin']) if C.get('rin') else C['rbar']
            Rend[g] = max(rb_ - LASSO_PRESS, 0.5 * rb_)
            C.update(r=R0[g], own=True, active=True, stall=0, lag=0., reason=None)   # s stays the digit's closing sense (traces)

        def mark(V_):
            """Per digit: the palmar point farthest outside its lasso (drawn as the pad, its projection as the anchor)."""
            pads = []
            for g in DIG:
                C = circ[g]
                P = inplane(V_, g)
                rho = P.norm(dim=1)
                i = int(torch.argmax(rho - C['r']))
                p = P[i].cpu().numpy().astype(float)
                C['phi'] = float(np.arctan2(p @ C['e2'], p @ C['e1']))
                C['h'] = float((V_[C['S'][i]] - C['c_t']) @ C['m_t'])
                C['lag'] = max(0., float(rho[i]) - C['r'])
                pads.append(V_[C['S'][i]].cpu().numpy().astype(float))
            return np.stack(pads)
        snap(-1, V0.cpu().numpy(), mark(V0))
        if self.opt['phalanx']:
            self._precurl(snap, mark)
            with torch.no_grad():
                V0 = self.forward()[0]
            for g in DIG:                                  # the lasso starts on the curled digits' palmar skin
                R0[g] = max(float(inplane(V0, g).norm(dim=1).median()), Rend[g])
                circ[g]['r'] = R0[g]
        base = self.delta.detach().clone()
        n_steps = LASSO_HOLD0 + LASSO_STEPS + LASSO_HOLD1
        for k in range(n_steps):
            t = min(1., max(0., (k - LASSO_HOLD0 + 1) / LASSO_STEPS))
            for g in DIG:
                circ[g]['r'] = R0[g] + (Rend[g] - R0[g]) * t
            rad = {g: circ[g]['r'] for g in DIG}

            def energy():
                V, _J = self.forward()
                dp, dr = self.sd_part(V), self.sd_rest(V)
                e_col = PART_W * (torch.relu(2e-4 - dp) ** 2).sum() + REST_W * (torch.relu(5e-4 - dr) ** 2).sum()
                e_col = e_col + PART_W * (torch.relu(2e-4 - self.sd_part(V[self.faces].mean(1))) ** 2).sum()
                D = torch.cdist(V[self.thumb_ids], V[self.finger_ids], compute_mode='donot_use_mm_for_euclid_dist')
                e_self = SELF_W * (torch.relu(0.003 - D) ** 2).sum()
                q, q1 = self.q0 + self.delta, self.q1t + self.dth
                e_lim = LIM_W * ((torch.relu(self.lo1t - q1) ** 2).sum() + (torch.relu(q1 - self.hi1t) ** 2).sum()) \
                    + LIM_MAIN_W * ((torch.relu(self.lo - q) ** 2).sum() + (torch.relu(q - self.hi) ** 2).sum())
                e_las = 0.
                for g in DIG:
                    ex = torch.relu(inplane(V, g).norm(dim=1) - rad[g])
                    hub = torch.where(ex < LASSO_HUB, ex ** 2 / (2 * LASSO_HUB), ex - LASSO_HUB / 2)
                    e_las = e_las + LASSO_W * hub.mean()
                loss = e_las + e_col + e_self + e_lim + REG_W * ((self.delta - base) ** 2).sum()
                if t > 0.:
                    # each segment (and the palm strip under each finger) pulled onto the bar's surface, growing with the lasso (t: 0 -> 1
                    # as the circles shrink): the lasso pulls toward the bar's centre, the surface pull lets a touching tip slide while
                    # the segment behind it lands
                    for g in DIG:
                        C = circ[g]
                        d_ = dp[C['S']]
                        for mk in C['seg_masks']:
                            if not bool(mk.any()):
                                continue
                            ds_ = -5e-4 * torch.logsumexp(-d_[mk] / 5e-4, 0)
                            if 0. < float(ds_) < CONTACT_DMAX:
                                loss = loss + t * CONTACT_W * (ds_ ** 2 / (2 * CONTACT_HUBER) if float(ds_) < CONTACT_HUBER else ds_ - CONTACT_HUBER / 2)
                if self.nudge_on:
                    dTm = 0.01 * self.dT
                    dTa = (dTm @ ax_t) * ax_t
                    loss = loss + NUDGE_ROT_W * (self.dR ** 2).sum() + NUDGE_TAN_W * (dTa ** 2).sum() + NUDGE_NRM_W * ((dTm - dTa) ** 2).sum()
                    smin = -5e-4 * torch.logsumexp(-dp[self.palm_t] / 5e-4, 0)
                    keep = LASSO_PALM_MM
                    loss = loss + PALM_W * torch.relu(smin - keep * 1e-3) ** 2
                    # a nudge, not a re-placement: at most half the placement grid's 15 deg step and NUDGE_MAX_MM, the palm held at the
                    # placement's LASSO_PALM_MM
                    loss = loss + 1e4 * torch.relu(self.dR.norm() - np.radians(NUDGE_MAX_DEG)) ** 2 \
                        + 1e4 * torch.relu(dTm.norm() - NUDGE_MAX_MM * 1e-3) ** 2 / 1e-4
                return loss
            params = [self.delta, self.dth] + ([self.dR, self.dT] if self.nudge_on else [])
            opt = torch.optim.LBFGS(params, lr=1., max_iter=M_IN, max_eval=int(2.5 * M_IN), history_size=10, tolerance_grad=1e-9,
                                    tolerance_change=1e-12, line_search_fn='strong_wolfe')

            def closure():
                opt.zero_grad()
                loss = energy()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                q = torch.minimum(torch.maximum(self.q0 + self.delta, self.lo), self.hi)
                self.delta.copy_(q - self.q0)
                V = self.forward()[0]
                snap(LASSO_STEP0 + k, V.cpu().numpy(), mark(V))
        hp = self.pose().detach().cpu().numpy().astype(float)
        info = {g: dict(spun_deg=0., radius_mm=round(Rend[g] * 1e3, 1), r0_mm=round(R0[g] * 1e3, 1), steps=n_steps, saturated=True,
                        reason='lasso', lag_mm=round(circ[g]['lag'] * 1e3, 2), own_circle=True, detached_at=None,
                        plane_tilt_deg=circ[g].get('tilt_deg'), sense_flipped=False) for g in DIG}
        return hp, info

    def run(self):
        n = self.axis
        with torch.no_grad():
            V0, J0 = (x.detach().cpu().numpy().astype(float) for x in self.forward())
            V_flex = {}                                    # each digit flexed a little on its joints' main axes
            for g in DIGIT_JOINTS:
                d_ = torch.zeros(15, dtype=torch.float32, device=self.dev)
                d_[list(DIGIT_JOINTS[g])] = 0.05
                V_flex[g] = K.mano_forward(dict(self.placed, hand_pose=(self.start + d_[:, None] * self.A).reshape(-1)), self.dev)[0] \
                    .detach().cpu().numpy().astype(float)
        circ = {}
        for g in DIGIT_JOINTS:
            b = J0[BASE_JOINT[g]]
            # every circle lies in the bar's cross-section, centred where the digit's base projects onto the bar's centre line; the
            # hand is oriented so its fingers curl in it (placement: the knuckles' mean flexion axis along the bar)
            m = n.copy()
            nm = float(n @ self._flex_world(g)) if g != 'thumb' else 1.
            c = self.centre + ((b - self.centre) @ n) * n
            e1 = np.cross(m, [0., 0., 1.]) if abs(m[2]) < 0.9 else np.cross(m, [1., 0., 0.])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(m, e1)
            dv = V0[self.ids[g]]
            distal = np.flatnonzero(self.rov[self.ids[g]] == RW.REGIONS[g][2])
            rad = np.linalg.norm((dv[distal] - c) - np.outer((dv[distal] - c) @ m, m), axis=1)
            pad = self.ids[g][distal[np.argsort(rad)[:max(4, int(PAD_FRACTION * len(distal)))]]]
            p = V0[pad].mean(0) - c
            p_in = p - (p @ m) * m
            # the spin sense: the way the pad goes round the bar when the digit flexes (toward the palm)
            tip_dir = J0[TIP_JOINT[g]] - b
            s_tip = float(np.sign(np.cross(b - c, tip_dir) @ m)) or 1.
            v = V_flex[g][pad].mean(0) - V0[pad].mean(0)
            ahead = float(np.cross(m, p_in / (np.linalg.norm(p_in) + 1e-12)) @ v)
            s_ = float(np.sign(ahead)) if abs(ahead) > 0.2 * np.linalg.norm(v) else s_tip
            rbar = None
            if self.local is not None and self.u is not None:
                # this digit's own chord: the bar's cross-section at the digit's base, the chord through it parallel to the main
                # chord, its midpoint the centre
                c0_, m_ = self.local(b)
                m_ = np.asarray(m_, float) / np.linalg.norm(m_)
                u_ = self.u - (self.u @ m_) * m_
                if np.linalg.norm(u_) > 1e-6:
                    u_ /= np.linalg.norm(u_)
                    ra_, rb_ = self.surface_radius(c0_, u_), self.surface_radius(c0_, -u_)
                    if ra_ is not None and rb_ is not None:
                        c = c0_ + 0.5 * (ra_ - rb_) * u_
                        rbar = 0.5 * (ra_ + rb_)
                        m = m_
                        e1 = np.cross(m, [0., 0., 1.]) if abs(m[2]) < 0.9 else np.cross(m, [1., 0., 0.])
                        e1 /= np.linalg.norm(e1)
                        e2 = np.cross(m, e1)
                        p = V0[pad].mean(0) - c
                        p_in = p - (p @ m) * m
                        ahead = float(np.cross(m, p_in / (np.linalg.norm(p_in) + 1e-12)) @ v)
                        s_tip = float(np.sign(np.cross(b - c, tip_dir) @ m)) or 1.
                        s_ = float(np.sign(ahead)) if abs(ahead) > 0.2 * np.linalg.norm(v) else s_tip
            circ[g] = dict(c=c, m=m, e1=e1, e2=e2, pad=torch.as_tensor(pad, device=self.dev), r=float(np.linalg.norm(p_in)),
                           phi=float(np.arctan2(p_in @ e2, p_in @ e1)), s=s_, h=float(p @ m), active=True, reason=None, spun=0.,
                           steps=0, lag=0., stall=0, touch=False, own=(g == 'thumb'), detached_at=None, sense_flipped=bool(s_ != s_tip),
                           tilt_deg=round(float(np.degrees(np.arccos(min(1., abs(nm))))), 1), rbar=rbar)
        fingers = [g for g in DIGIT_JOINTS if g != 'thumb']
        # the lasso's points: each digit's palmar skin (vertex normals along the way the digit moves when it flexes) and, for
        # the four fingers, the palm skin facing the bar within 22 mm of the finger's base (the palm as the finger curls)
        Fh = self.faces.cpu().numpy()
        fn = np.cross(V0[Fh[:, 1]] - V0[Fh[:, 0]], V0[Fh[:, 2]] - V0[Fh[:, 0]])
        vn = np.zeros_like(V0)
        for k_ in range(3):
            np.add.at(vn, Fh[:, k_], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        palm_all = np.flatnonzero(np.isin(self.rov, RW.REGIONS['palm']))
        bases = {g: J0[BASE_JOINT[g]] for g in fingers}
        near = np.argmin(np.stack([np.linalg.norm(V0[palm_all] - bases[g], axis=1) for g in fingers]), 0)
        for gi, g in enumerate(DIGIT_JOINTS):
            C = circ[g]
            ids = self.ids[g]
            mv = V_flex[g][ids] - V0[ids]
            mv /= np.linalg.norm(mv, axis=1, keepdims=True) + 1e-12
            sel = ids[(vn[ids] * mv).sum(1) > 0.3]
            if g != 'thumb':
                pc = palm_all[(near == fingers.index(g)) & (np.linalg.norm(V0[palm_all] - bases[g], axis=1) < 0.022)]
                toc = C['c'] - V0[pc]
                toc -= np.outer(toc @ C['m'], C['m'])
                toc /= np.linalg.norm(toc, axis=1, keepdims=True) + 1e-12
                sel = np.concatenate([sel, pc[(vn[pc] * toc).sum(1) > 0.3]])
            C['S'] = torch.as_tensor(np.unique(sel), device=self.dev)
            # the ratchet acts on the distal segment's palmar points only: flexing a digit swings its proximal points slightly
            # back round the bar about the knuckle while the tip goes forward
            sel_d = np.unique(sel)
            C['S_rat_mask'] = torch.as_tensor(np.isin(self.rov[sel_d], (RW.REGIONS[g][2],)), device=self.dev)
            # per segment (a straight phalanx touches a round bar at one point: the complete wrap is every segment touching,
            # a polygon round the circle, not every point on it): the segment's palmar points, and the palm's strip
            C['seg_masks'] = [torch.as_tensor(self.rov[sel_d] == r_, device=self.dev) for r_ in RW.REGIONS[g]] + \
                ([torch.as_tensor(np.isin(self.rov[sel_d], RW.REGIONS['palm']), device=self.dev)] if g != 'thumb' else [])
            C['c_t'] = torch.tensor(C['c'], dtype=torch.float32, device=self.dev)
            C['m_t'] = torch.tensor(C['m'], dtype=torch.float32, device=self.dev)
            C['e1_t'] = torch.tensor(C['e1'], dtype=torch.float32, device=self.dev)
            C['e2_t'] = torch.tensor(C['e2'], dtype=torch.float32, device=self.dev)
            if C['rbar'] is None:
                d_ = np.cos(C['phi']) * C['e1'] + np.sin(C['phi']) * C['e2']
                rs_ = self.surface_radius(C['c'], d_)
                C['rbar'] = rs_ if rs_ is not None else 0.004
            # the bar's narrowest half-width about the circle's centre, in its plane (the lasso ends inside the bar everywhere)
            rs_all = [self.surface_radius(C['c'], np.cos(t_) * C['e1'] + np.sin(t_) * C['e2'])
                      for t_ in np.linspace(0., 2 * np.pi, 48, endpoint=False)]
            rs_all = [x for x in rs_all if x is not None]
            C['rin'] = min(rs_all) if len(rs_all) == 48 and min(rs_all) > 0.3 * C['rbar'] else None

        f32 = dict(dtype=torch.float32, device=self.dev)
        self.trace = []

        def snap(k_, V_np, pads_np):
            """The hand and every digit's circle (its plane: centre c + h m, normal m, axes e1 / e2, radius r, the anchor at angle
            phi), pad and state after step k_ (-1: the start)."""
            rows = np.stack([np.concatenate([C['c'], C['m'], C['e1'], C['e2'], [C['r'], C['phi'], C['h'], C['s'], float(C['own']),
                                                                               float(C['active']), float(C['stall']), float(C['lag']),
                                                                               float(TRACE_REASON.get(C['reason'], 9))]])
                             for C in (circ[g] for g in DIGIT_JOINTS)])
            self.trace.append(dict(step=int(k_), V=np.asarray(V_np, np.float32), pads=np.asarray(pads_np, np.float32), circles=rows.astype(np.float32)))

        return self._lasso(circ, snap, f32)


def _wrap(ep_dir, grasp, side, placement, opt, out_root, device, support_z, poses, tmp):
    """wrap()'s search on one pair; tmp: a scratch folder for the fitting source's part asset."""
    import open3d as o3d
    key = f'{ep_dir.name}::{grasp}::{side}'
    rov = np.asarray(HR.region_of_vertex())
    palm_ids = np.flatnonzero(np.isin(rov, RW.REGIONS['palm']))
    digit_ids = {g: np.flatnonzero(np.isin(rov, RW.REGIONS[g])) for g in DIGIT_JOINTS}
    t_pair = time.time()
    np.random.seed(SEED)             # the bar's surface samples (part.sample, bar_region): reproducible placements
    src = J.fitting_source(ep_dir, grasp, tmp, device, hand_side=side)
    part = trimesh.Trimesh(np.asarray(src['collision_vertices'], float), np.asarray(src['collision_faces']), process=False)
    field = src['whole_collision']
    surf = (RW.Surfaces(RW.PartDistance(part, device), field, device) if support_z is None
            else SupportSurfaces(RW.PartDistance(part, device), field, device, support_z))
    comfort = SF.comfort_scorer(ep_dir)
    bounds = HandJointBounds(SimpleNamespace(params=src['hand'], K=K), frame='mano_all')
    assert getattr(bounds, 'frame', None) == 'mano_all', 'hand_joint_bounds must run in mano_all frames'
    a0, pos, centres, bar = RW.bar_region(part)
    PS = part.sample(60000)
    sc_ = (centres - centres[0]) @ a0
    ax_cache = {}

    def local_section(p_):
        """The bar's centre line point and local axis at p_'s position along the bar (each digit's own chord)."""
        s_ = float((np.asarray(p_, float) - centres[0]) @ a0)
        k_ = int(np.argmin(np.abs(sc_ - s_)))
        if k_ not in ax_cache:
            ax_cache[k_] = RW.local_axis(PS, centres[k_], a0, max(bar['extent_mm']) * 1e-3)
        return centres[k_] + (s_ - sc_[k_]) * a0, ax_cache[k_]
    mid = 0.5 * (pos[0] + pos[-1]); half = max(0.5 * (pos[-1] - pos[0]), 1e-3)
    k_mid = int(np.argmin(np.abs(pos - mid)))
    ext_bar = max(bar['extent_mm']) * 1e-3
    ax_mid = RW.local_axis(PS, centres[k_mid], a0, ext_bar)
    near = PS[np.abs((PS - centres[k_mid]) @ ax_mid) < 0.004]
    rr = np.linalg.norm((near - centres[k_mid]) - np.outer((near - centres[k_mid]) @ ax_mid, ax_mid), axis=1)
    r_circ, r_in = float(np.percentile(rr, 98)), float(np.percentile(rr, 5))
    try:
        s_open = RW.regrip_hand(ep_dir, grasp, side, device, centres[k_mid], ax_mid, 1.15 * r_circ, {})
        s_close = RW.regrip_hand(ep_dir, grasp, side, device, centres[k_mid], ax_mid, max(0.5 * r_in, 1e-3), {})
    except Exception as exc:  # noqa: BLE001
        return dict(status='regrip_failed', error=f'{type(exc).__name__}: {str(exc)[:200]}', out_dir=str(out_root), wraps=[])
    hp_open = np.asarray(s_open['hand']['hand_pose'], float)
    hp_close = np.asarray(s_close['hand']['hand_pose'], float)
    hp_tmpl = in_range(RW.closing_mano(hp_open, hp_close, 0., bounds), bounds)     # the template's own open posture
    hp_flat = hp_half = None
    if opt['phalanx']:
        # the hand put on with every joint straight (each joint's flexion on MANO's main axis taken back to 0, never past its
        # range; spread and twist kept), then half way back to the template's open posture with the four long fingers'
        # knuckles at PHALANX_KNUCKLE_DEG on MANO's main axis; the hand's geometry (grip axis, palm side, MCP joints) is read
        # off the template's own posture
        rv_ = hp_tmpl.reshape(15, 3).copy()
        for j_ in range(15):
            b_ = bounds.basis[j_, 0].numpy().astype(float)
            now_ = float(rv_[j_] @ b_)
            if now_ > 0.:
                rv_[j_] += (min(max(0., float(bounds.lower[j_, 0])), now_) - now_) * b_
        hp_flat = in_range(rv_.reshape(-1), bounds)
        hp_half = in_range(RW.closing_mano(hp_flat, hp_open, 0.5, bounds), bounds)
        rv_ = hp_half.reshape(15, 3).copy()
        for j_ in (DIGIT_JOINTS['index'][0], DIGIT_JOINTS['middle'][0], DIGIT_JOINTS['ring'][0], DIGIT_JOINTS['little'][0]):
            b_ = bounds.basis[j_, 0].numpy().astype(float)
            rv_[j_] += (np.radians(PHALANX_KNUCKLE_DEG) - float(rv_[j_] @ b_)) * b_
        hp_half = in_range(rv_.reshape(-1), bounds)
    # each digit starts clear (collisions solved first): on the template's own path, the clear posture nearest its open
    # posture (t = 0) either way -- opened along MANO's axes (anatomical caps, up to 60 deg a joint at t = -1) or closed
    # toward its re-grip on half the bar's inscribed size (t = 1) -- opening first on a tie
    T_START = np.array(sorted(np.round(np.arange(-1., 1. + 1e-4, 0.05), 2), key=lambda t: (abs(t), t)))
    start_table = np.stack([in_range(RW.closing_mano(hp_half if hp_half is not None else hp_open, hp_close, float(t), bounds), bounds)
                            for t in T_START])
    hand0 = dict(s_open['hand'], hand_pose=hp_tmpl.astype(np.float32))
    V0 = RW.hand_verts(hand0, device)
    cg, ag, Rg = RW.grip_cylinder(V0, rov)
    mid_knuckle = V0[rov == 6].mean(0)
    pivot = cg + ((mid_knuckle - cg) @ ag) * ag
    J0 = RW.hand_joints(hand0, device)
    pivot0 = pivot.copy()                              # the template's grip centre (the tilts turn about its palm direction)
    n_push = None
    if opt['shifts']:
        # the palm placement's shifts: the bar nearer the finger bases, the palm pushed onto it along its own normal
        pc_ = V0[palm_ids].mean(0)
        n_push = pc_ - pivot; n_push -= (n_push @ ag) * ag; n_push /= np.linalg.norm(n_push) + 1e-12
        d_dist = np.cross(ag, n_push); d_dist /= np.linalg.norm(d_dist) + 1e-12
        if d_dist @ (J0[[1, 4, 7, 10]].mean(0) - pc_) < 0:
            d_dist = -d_dist
    mcp = {3: 1, 6: 4, 12: 7, 9: 10}
    knuckles = np.flatnonzero([int(r) in mcp and np.linalg.norm(V0[i] - J0[mcp[int(r)]]) < 0.010 for i, r in enumerate(rov)])
    rigid_ids = np.union1d(palm_ids, knuckles)
    push_ids = rigid_ids                                   # the points the placement's push puts on the bar
    ag_place = ag                                          # the hand's axis laid along the bar
    pal_mcp = None                                         # the phalanx placement: its palmar normal (the tilts turn about it)
    if opt['phalanx']:
        # the phalanx placement: the bar's centre line along the four long fingers' proximal phalanges, PHALANX_FRAC of each
        # phalanx's length past its MCP joint, one bar radius + 0.5 mm palmar of the phalanx's palmar skin there, in the hand
        # half way between the open hand and the template's posture; the push puts that skin on the bar. Palmar: the palm's
        # normal on the side the template's closed re-grip curls its fingers to; distal: wrist -> middle MCP
        hand0 = dict(s_open['hand'], hand_pose=hp_flat.astype(np.float32))

        def frame_(Jt):
            m_ = Jt[1] - Jt[7]; m_ /= np.linalg.norm(m_)
            d_ = Jt[4] - Jt[0]; d_ -= (d_ @ m_) * m_; d_ /= np.linalg.norm(d_)
            return d_, np.cross(m_, d_)
        Jc_ = RW.hand_joints(dict(s_open['hand'], hand_pose=hp_close.astype(np.float32)), device)
        _, nc_ = frame_(Jc_)
        sg_ = 1. if (Jc_[[3, 6, 9, 12]] - Jc_[[1, 4, 7, 10]]).mean(0) @ nc_ > 0 else -1.
        Jh_ = RW.hand_joints(hand0, device)
        jm = Jh_[[1, 4, 10, 7]]; cmj = jm.mean(0)
        m_dir = np.linalg.svd(jm - cmj)[2][0]
        pal = sg_ * frame_(Jh_)[1]
        pal = pal - (pal @ m_dir) * m_dir; pal /= np.linalg.norm(pal)
        d_hat = np.cross(pal, m_dir)
        if d_hat @ (Jh_[4] - Jh_[0]) < 0:
            d_hat = -d_hat
        PHALANX_F = (('index', (1, 2)), ('middle', (4, 5)), ('ring', (10, 11)), ('little', (7, 8)))

        def phalanx_line(hp_):
            """Per long finger of the hand in posture hp_: the bar point (its proximal phalanx's palmar skin
            PHALANX_FRAC of the way past the MCP joint, then the bar's inscribed radius + 0.5 mm along the phalanx's
            palmar normal), that normal, and the skin's vertices (within 10 mm)."""
            h_ = dict(s_open['hand'], hand_pose=hp_.astype(np.float32))
            Jh_, Vh_ = RW.hand_joints(h_, device), RW.hand_verts(h_, device)
            S_, P_, skin_ = [], [], []
            for g_, (jm_i, jp_i) in PHALANX_F:
                dg_ = Jh_[jp_i] - Jh_[jm_i]; Lg_ = float(np.linalg.norm(dg_)); dg_ = dg_ / Lg_
                Qg_ = Jh_[jm_i] + PHALANX_FRAC * Lg_ * dg_
                pg_ = pal - (pal @ dg_) * dg_; pg_ /= np.linalg.norm(pg_)        # the phalanx's palmar normal
                ids_ = np.flatnonzero(rov == RW.REGIONS[g_][0])
                q_ = Vh_[ids_] - Qg_
                al_, pa_ = q_ @ dg_, q_ @ pg_
                lat_ = np.linalg.norm(q_ - np.outer(al_, dg_) - np.outer(pa_, pg_), axis=1)
                ok_ = (np.abs(al_) < 0.005) & (lat_ < 0.008)
                sk_ = Vh_[ids_][ok_][int(np.argmax(pa_[ok_]))] if ok_.any() else Qg_ + 0.008 * pg_
                S_.append(sk_ + (r_in + 5e-4) * pg_); P_.append(pg_)
                skin_.append(ids_[np.linalg.norm(Vh_[ids_] - Qg_, axis=1) < 0.010])
            return np.stack(S_), np.stack(P_), skin_, h_
        S_, P_, skin_, hand0 = phalanx_line(hp_half)
        pivot = S_.mean(0)
        ag_place = np.linalg.svd(S_ - pivot)[2][0]
        if ag_place @ m_dir < 0:
            ag_place = -ag_place
        pn_ = P_.mean(0); pn_ -= (pn_ @ ag_place) * ag_place; pn_ /= np.linalg.norm(pn_)
        n_push = -pn_                                  # off the bar: toward the backs of the phalanges
        pal_mcp = pn_
        push_ids = np.unique(np.concatenate(skin_))
        print(f'      phalanx placement: {PHALANX_FRAC:.2f} along the proximal phalanges; bar centre '
              f'{(pivot - cmj) @ pal * 1e3:.1f} mm palmar, {(pivot - cmj) @ d_hat * 1e3:+.1f} mm distal of the MCP joints', flush=True)
    F_pair = np.asarray(K.mano_faces({'is_rhand': side != 'left'}, device), np.int64)
    faces_t = torch.as_tensor(F_pair, device=device)
    # the collision fields for the closure, once per pair: the bar's middle region and every hand around it
    # (+-0.11 m: the hand's reach from the bar; the grids clamp to their border outside, and 0.07 m cut through opened fingers)
    lo = np.minimum.reduce([centres[np.argmin(np.abs(pos - (mid - 0.45 * half)))], centres[np.argmin(np.abs(pos - (mid + 0.45 * half)))]]) - 0.11
    hi = np.maximum.reduce([centres[np.argmin(np.abs(pos - (mid - 0.45 * half)))], centres[np.argmin(np.abs(pos - (mid + 0.45 * half)))]]) + 0.11
    t0 = time.time()
    grid_p = DS.part_grid(part, lo, hi, 0.001)
    oc = OtherContact(ep_dir, part, field, device)
    g_rest = DS.rest_grid(oc.field, [np.stack([lo + 0.025, hi - 0.025])], 0.001)
    if support_z is not None:                          # the surface the object stands on: the half-space below support_z
        z_ = g_rest[0][2] + g_rest[1] * np.arange(g_rest[2].shape[2])
        g_rest = (g_rest[0], g_rest[1], np.minimum(g_rest[2], (z_ - support_z)[None, None, :]))
    sd_part, sd_rest = DS.grid_torch(grid_p), DS.grid_torch(g_rest)
    sd_rest = (lambda f_, m_: (lambda P: f_(P) - m_))(sd_rest, REST_MARGIN_MM * 1e-3)    # the rest field minus a margin: a one-sheet panel becomes a slab
    E_h = np.unique(np.sort(np.concatenate([F_pair[:, [0, 1]], F_pair[:, [1, 2]], F_pair[:, [2, 0]]]), axis=1), axis=0)
    rigid_edge = np.isin(E_h, rigid_ids).any(1)

    def cross_edges(V):
        """Which hand edges cross a triangle of the rest of the object (one ray per edge against its mesh; the field
        cannot see a one-sheet panel)."""
        a, b = V[E_h[:, 0]], V[E_h[:, 1]]
        d = b - a; L_ = np.linalg.norm(d, axis=1); d = d / np.maximum(L_, 1e-12)[:, None]
        t = oc.field.scene.cast_rays(o3d.core.Tensor(np.concatenate([a - oc.field.c, d], 1).astype(np.float32)))['t_hit'].numpy()
        hit = t <= L_
        hit &= np.minimum(t, L_ - t) > CROSS_TOL_MM * 1e-3     # a touch of a sheet is not a crossing
        return hit
    c_s = np.asarray(part.vertices, float).mean(0)
    pscene = o3d.t.geometry.RaycastingScene()
    pscene.add_triangles(o3d.core.Tensor((np.asarray(part.vertices, float) - c_s).astype(np.float32)), o3d.core.Tensor(np.asarray(part.faces).astype(np.uint32)))
    print(key, 'bar', bar, f'r circ {r_circ * 1e3:.1f} in {r_in * 1e3:.1f} mm; grids {time.time() - t0:.0f} s', flush=True)

    def part_mm(P):
        """The part's signed distance (mm) of points for the placement's push and palm check: PartDistance (exact; its sign
        holds within 3 mm of the surface), and with push_sdf the part's grid wherever it reads deeper than 2.5 mm inside (its
        winding-number sign holds everywhere)."""
        d_ = surf.pd(P)
        if opt['push_sdf']:
            with torch.no_grad():
                g_ = sd_part(torch.as_tensor(np.asarray(P), dtype=torch.float32, device=DS.DEV)).cpu().numpy().astype(float) * 1e3
            d_ = np.where(g_ < -2.5, g_, d_)
        return d_
    cands, palm_blocked = [], 0
    step_ = max(0.004, 0.8 * half / 10.)
    fracs = sorted(set(round(float(x), 4) for x in np.arange(-0.4 * half, 0.4 * half + 1e-9, step_) / half), key=abs)
    # placement: the template's grip axis on the bar, rolls / senses / tilts, the palm onto the bar
    n_palm = V0[palm_ids].mean(0) - pivot0; n_palm -= (n_palm @ ag) * ag; n_palm /= np.linalg.norm(n_palm) + 1e-12
    if pal_mcp is not None:                            # the phalanx placement: the tilts turn about its palmar normal
        n_palm = pal_mcp.copy()
    only = poses                                       # (roll, sense, tilt, frac) to try; each placement's start and closure do not depend on the others
    blocked_best = None                               # the least-bad placement whose palm is in the object
    for frac, tilt in [(f_, t_) for f_ in fracs for t_ in TILTS]:
        if only and not any(tilt == o_[2] and abs(frac - o_[3]) <= 1e-6 for o_ in only):
            continue
        k = int(np.argmin(np.abs(pos - (mid + frac * half))))
        centre = centres[k]
        ax = RW.local_axis(PS, centre, a0, ext_bar)
        R_t = Rot.from_rotvec(np.radians(tilt) * n_palm).as_matrix()
        for sign in (1., -1.):
            if only and not any(tilt == o_[2] and abs(frac - o_[3]) <= 1e-6 and sign == o_[1] for o_ in only):
                continue
            R1 = RW.rot_between(R_t @ ag_place, sign * ax) @ R_t
            for roll in RW.ROLLS:
                if only and not any(tilt == o_[2] and abs(frac - o_[3]) <= 1e-6 and sign == o_[1] and float(roll) == o_[0] for o_ in only):
                    continue
                R = Rot.from_rotvec(np.radians(roll) * ax).as_matrix() @ R1
                T = centre - pivot @ R.T

                def push(placed, normal=None):
                    normal = opt['phalanx'] if normal is None else normal
                    for _ in range(8 if opt['phalanx'] else 3):
                        Vp = RW.hand_verts(placed, device)
                        dpal = part_mm(Vp[push_ids])
                        u = (R @ n_push) if normal else (Vp[palm_ids].mean(0) - centre)
                        u = u - (u @ ax) * ax; u /= np.linalg.norm(u) + 1e-12
                        step = (0.5 - float(dpal.min())) * 1e-3
                        if abs(step) < 2e-4:
                            break
                        placed = RW.apply_rigid(placed, np.eye(3), step * u)
                    return placed, u
                # the palm placement: each placement also with the bar that many mm nearer the finger bases (the palm pushed onto it
                # along its normal), the larger shift first; the start's clear test and the closure's checks decide which survives
                for sh_ in (opt['shifts'] or (0.,)):
                    placed, u = (push(RW.apply_rigid(hand0, R, T - sh_ * 1e-3 * (R @ d_dist)), normal=True) if sh_ > 0
                                 else push(RW.apply_rigid(hand0, R, T)))
                    dpp, dwp = surf(RW.hand_verts(placed, device)[palm_ids])
                    if opt['push_sdf']:                    # the palm deep in the bar reads outside on PartDistance too
                        dpp = part_mm(RW.hand_verts(placed, device)[palm_ids])
                    pen_ = max(0., -float(dwp.min()) - RW.PEN_TOL_MM, -float(dpp.min()) - RW.PART_TOL_MM)
                    crossed = bool(pen_ == 0. and (cross_edges(RW.hand_verts(placed, device)) & rigid_edge).any())
                    if pen_ > 0. or crossed:
                        palm_blocked += 1                 # the palm in the object, or the palm / a knuckle through a sheet of it
                        if (blocked_best is None or pen_ + 10. * crossed < blocked_best[0]):
                            blocked_best = (pen_ + 10. * crossed, dict(frac=frac, s=float(pos[k] - mid), centre=centre, axis=ax, sign=sign,
                                                                       roll=float(roll), tilt=float(tilt), params=placed, u=u, comfort_pct=None,
                                                                       energy=99., palm_in_object=round(pen_, 2), palm_crossed=crossed))
                        continue
                    pct = comfort(RW.hand_joints(placed, device), side) if comfort is not None else None
                    cands.append(dict(frac=frac, s=float(pos[k] - mid), centre=centre, axis=ax, sign=sign, roll=float(roll), tilt=float(tilt),
                                      params=placed, u=u, comfort_pct=pct, energy=RW.gated_prior(pct) + RW.W_CENTRE * abs(frac)
                                      + SHIFT_PREF * ((max(opt['shifts']) - sh_) if opt['shifts'] else 0.), shift=sh_))
    cands.sort(key=lambda c: c['energy'])
    if not cands and blocked_best is not None:
        # every placement puts the palm into the object (a flush handle): close the least-bad one anyway and show it as a failure
        cands = [blocked_best[1]]
        print(f"      every placement has the palm in the object; closing the least-bad one (palm {blocked_best[1]['palm_in_object']} mm in"
              f"{', through a sheet' if blocked_best[1]['palm_crossed'] else ''}) as a failure", flush=True)
    if only:
        cands = [c for c in cands if any(c['roll'] == o_[0] and c['sign'] == o_[1] and c['tilt'] == o_[2] and abs(c['frac'] - o_[3]) < 1e-6 for o_ in only)]
        print('      placements tried:', len(cands), flush=True)
    def close_one(c, hp_start, starts, clr, dps, drs):
        """Close one placement from its start (the closure, the checks); appends it to `closed`."""
        # the chord: the palm's contact on the bar and the far side; the circles' centre line through its midpoint
        placed = dict(c['params'], hand_pose=hp_start.astype(np.float32))
        u = c['u']
        cl = Closure(placed, hp_start, bounds, sd_part, sd_rest, (pscene, c_s), c['centre'], c['axis'], rov, device, opt, faces_t)
        ra = cl.surface_radius(c['centre'], u)
        rb = cl.surface_radius(c['centre'], -u)
        chord_mid = c['centre'] + 0.5 * ((ra or r_in) - (rb or r_in)) * u
        cl.centre = chord_mid
        c['chord'] = dict(A=np.round(c['centre'] + (ra or r_in) * u, 5).tolist(), B=np.round(c['centre'] - (rb or r_in) * u, 5).tolist(),
                          mid=np.round(chord_mid, 5).tolist(), u=np.round(u, 4).tolist())
        # the pivot (the palm's contact), the chord direction and the local sections
        cl.pivot = torch.tensor(c['centre'] + (ra or r_in) * u, dtype=torch.float32, device=device)     # the palm's contact (A)
        cl.u = np.asarray(u, float)
        cl.local = local_section
        hp, info = cl.run()
        c['params_start'] = c['params']                # where the start left the hand (saved as 'opened')
        # the hand's nudge into its parameters
        c['start_shift_mm'] = c.get('wrist_shift_mm')
        Rn, Tn = cl.nudge_rigid()
        c['nudge_move'] = dict(R=np.round(Rn, 7).tolist(), T=np.round(np.asarray(Tn, float), 7).tolist())
        c['params'] = RW.apply_rigid(c['params'], Rn, Tn)
        c['wrist_shift_mm'] = round(10 * float(np.linalg.norm(cl.dT.detach().cpu().numpy())), 2)
        c['nudge_deg'] = round(float(np.degrees(np.linalg.norm(cl.dR.detach().cpu().numpy()))), 2)
        Vc = RW.hand_verts(dict(c['params'], hand_pose=hp.astype(np.float32)), device)
        dp, dw = surf(Vc)
        digits = {}
        for g, ids in digit_ids.items():
            gap = float(dp[ids].min())
            digits[g] = dict(info[g], part_gap_mm=round(gap, 2), on_bar=bool(gap <= RW.ON_BAR_MM))
        away = dp > 2.
        for g in digits:
            digits[g]['start_t'] = starts.get(g)
        c['trace'] = cl.trace
        c.update(hp=hp, start=hp_start, digits=digits, Vc=Vc, on_bar=int(sum(d['on_bar'] for d in digits.values())),
                 chord_mm=round(((ra or r_in) + (rb or r_in)) * 1e3, 1), part_deepest_mm=round(float(-dp.min()), 2),
                 object_min_mm=round(float(dw[away].min()) if away.any() else 99., 2), palm_gap_mm=round(float(dp[palm_ids].min()), 2),
                 valid=bool(dp.min() >= -RW.PART_TOL_MM and dw.min() >= -RW.PEN_TOL_MM))
        c['cross_edges'] = int(cross_edges(Vc).sum())
        c['valid'] = bool(c['valid'] and c['cross_edges'] == 0)
        if c.get('palm_in_object') is not None:
            c['valid'] = False                        # every placement had the palm in the object: shown, never passed
        closed.append(c)

    closed, start_blocked, fallback = [], 0, []
    failed_rolls = {}                                  # failed starts per (sense, roll)
    def order():
        """Placements in comfort order, but one whose roll is within DIVERSE_ROLL_DEG of a valid closed wrap (same sense) waits
        until every other placement was tried (the written wraps span the hand's orientations), and so does one whose hand
        orientation (sense, roll) already had fail_defer placements without a clear start."""
        deferred = []
        for c_ in cands:
            if any(d_['valid'] and d_['sign'] == c_['sign'] and abs((d_['roll'] - c_['roll'] + 180.) % 360. - 180.)
                   < DIVERSE_ROLL_DEG for d_ in closed):
                deferred.append(c_)
                continue
            if opt['fail_defer'] and failed_rolls.get((c_['sign'], c_['roll']), 0) >= opt['fail_defer']:
                deferred.append(c_)
                continue
            yield c_
        yield from deferred
    for i_c, c in enumerate(order()):
        if len(closed) >= MAX_CLOSE:
            break
        if i_c >= opt['start_try_max'] * max(1, len(opt['shifts'])) and len(closed) < TOP:
            print(f"      {i_c} placements tried, {len(closed)} with a clear start: closing the least-bad of the rest", flush=True)
            break
        def start_at(params, move_wrist=False, keep_palm=False):
            hp_s, st = start_table[0].copy(), {}
            cl_ = Closure(dict(params, hand_pose=hp_s.astype(np.float32)), hp_s, bounds, sd_part, sd_rest, (pscene, c_s),
                          c['centre'], c['axis'], rov, device, opt, faces_t)
            ra_ = cl_.surface_radius(c['centre'], c['u'])                # the palm's contact on the bar: the turn's pivot
            cl_.pivot = torch.tensor(c['centre'] + (ra_ if ra_ is not None else r_in) * c['u'], dtype=torch.float32, device=device)
            hp_n, clr_ = cl_.resolve(move_wrist=move_wrist, palm_ids=torch.as_tensor(palm_ids, device=device) if keep_palm else None)
            if move_wrist:
                params = RW.apply_rigid(params, cl_.last_R, cl_.last_T)
            Vs = RW.batch_verts(params, start_table, device)           # the 1-D path, where the hand now is
            with torch.no_grad():
                Vt = torch.tensor(np.asarray(Vs, np.float32).reshape(-1, 3), device=device)
                dps_ = sd_part(Vt).reshape(len(T_START), -1).cpu().numpy()
                drs_ = sd_rest(Vt).reshape(len(T_START), -1).cpu().numpy()
            bk_ = np.zeros((len(T_START), len(digit_ids)))
            if cl_.rat is not None:                                    # the palm placement: the path's travel back round the bar
                with torch.no_grad():
                    bk_ = cl_.back_of(Vt.reshape(len(T_START), -1, 3)).cpu().numpy()
            for gi, (g, ids) in enumerate(digit_ids.items()):
                if clr_[g][0] >= 2e-4 and clr_[g][1] >= 5e-4 and clr_[g][2] <= RAT_ACCEPT:    # the nearest clear posture
                    hp_s[RW.FINGER_SLICES[g]] = hp_n[RW.FINGER_SLICES[g]]
                    st[g] = 'nearest'
                    continue
                clear = [i for i in range(len(T_START)) if dps_[i, ids].min() >= 2e-4 and drs_[i, ids].min() >= 5e-4
                         and not (not opt['phalanx'] and (T_START[i] < 0 or bk_[i, gi] > RAT_ACCEPT))]   # the palm placement: never back
                if not clear:                         # kept for the fallback below (shown as a failure if nothing clears)
                    hp_s[RW.FINGER_SLICES[g]] = hp_n[RW.FINGER_SLICES[g]]
                    continue
                hp_s[RW.FINGER_SLICES[g]] = start_table[clear[0], RW.FINGER_SLICES[g]]
                st[g] = round(float(T_START[clear[0]]), 2)
            if opt['phalanx'] and len(st) == len(digit_ids):
                # the start counts only if the joint-by-joint closing from it closes at least three of the four fingers by
                # PRECURL_MIN_DEG (the three joints' added flexion summed)
                cl_t = Closure(dict(params, hand_pose=hp_s.astype(np.float32)), hp_s, bounds, sd_part, sd_rest, (pscene, c_s),
                               c['centre'], c['axis'], rov, device, opt, faces_t)
                cl_t._precurl(lambda *a_: None, lambda V_: None)
                gained_ = {g_: float(sum(v_)) for g_, v_ in cl_t.precurl_deg.items()}
                c['precurl_test'] = {g_: round(v_, 1) for g_, v_ in gained_.items()}
                c['precurl_test_mcp'] = {g_: round(float(v_[0]), 1) for g_, v_ in cl_t.precurl_deg.items()}
                c['precurl_contacts'] = cl_t.precurl_contacts
                if sum(v_ >= PRECURL_MIN_DEG for v_ in gained_.values()) < 3:
                    st = {}
            return hp_s, st, clr_, dps_, drs_, cl_, params

        hp_start, starts, clr, dps, drs, cl0, _p = start_at(c['params'])
        first = (hp_start.copy(), dict(starts), clr)
        c['params_placed'] = c['params']              # the placement, before any move of the start (saved as 'placed')
        c['wrist_shift_mm'] = 0.
        if len(starts) < len(digit_ids):
            # no joint posture clears with the wrist where the placement put it: the start may slide the wrist while the palm
            # stays on the bar (the wrap's own condition), else the placement has no clear start
            r2 = start_at(c['params'], move_wrist=True, keep_palm=True)
            dpp2, dwp2 = surf(RW.hand_verts(r2[6], device)[palm_ids])
            palm_on = float(dpp2.min()) <= 1.5 and r2[5].last_deg <= START_TURN_MAX
            if len(r2[1]) == len(digit_ids) and palm_on and not (dwp2.min() < -RW.PEN_TOL_MM or dpp2.min() < -RW.PART_TOL_MM):
                hp_start, starts, clr, dps, drs, cl0, c['params'] = r2
                c['wrist_shift_mm'] = round(float(np.linalg.norm(cl0.last_dT) * 1e3), 2)
                c['start_turn_deg'] = round(cl0.last_deg, 2)
                c['start_move'] = dict(R=np.round(cl0.last_R, 7).tolist(), T=np.round(np.asarray(cl0.last_T, float), 7).tolist())
        crossed_ = False
        if len(starts) == len(digit_ids):
            crossed_ = bool(cross_edges(RW.hand_verts(dict(c['params'], hand_pose=hp_start.astype(np.float32)), device)).any())
        if len(starts) < len(digit_ids) or crossed_:
            start_blocked += 1
            failed_rolls[(c['sign'], c['roll'])] = failed_rolls.get((c['sign'], c['roll']), 0) + 1
            # kept: when no placement of the pair has a clear start, the least-bad ones are closed anyway and shown
            hp_f, st_f, clr_f = first
            bad = sum(max(0., 2e-4 - v[0]) + max(0., 5e-4 - v[1]) + max(0., v[2] - RAT_ACCEPT) for v in clr_f.values()) * 1e3 + 10. * crossed_
            if c.get('precurl_test') and bad == 0.:
                # clear, but its fingers could not close enough: the ones that closed most first
                bad = -sum(sorted(c['precurl_test'].values())[-3:]) * 1e-3
            fallback.append((bad, c, hp_f, st_f, clr_f))
            continue
        close_one(c, hp_start, starts, clr, dps, drs)
        if sum(1 for s_ in closed if s_['valid'] and s_['on_bar'] == len(DIGIT_JOINTS)) >= TOP:
            break
    if len(closed) < TOP and fallback:
        # no (or too few) clear starts: close the least-bad placements anyway, shown as failures with their start's clearance
        fallback.sort(key=lambda x: x[0])
        for bad, c, hp_f, st_f, clr_f in fallback[:TOP - len(closed)]:
            c['start_unclear_mm'] = round(bad, 2)
            print(f"      closing a placement without a clear start (badness {bad:.2f}) to show it", flush=True)
            close_one(c, hp_f, st_f, clr_f, None, None)
    closed.sort(key=lambda c: (not c['valid'], -c['on_bar'], c['energy']))
    print(f"   {len(cands) + palm_blocked} placements: {palm_blocked} palm in the object, {start_blocked} no clear start, {len(closed)} closed, "
          f"{sum(c['valid'] for c in closed)} valid; best:",
          [(round(c['frac'], 2), int(c['roll']), int(c['sign']), round(c['comfort_pct'] or -1, 1), c['on_bar'], c['valid']) for c in closed[:6]], flush=True)
    F = np.asarray(K.mano_faces({'is_rhand': side != 'left'}, device), np.int64)
    OV, OF = np.asarray(field.vertices, float), np.asarray(field.faces, np.int64)
    tree = BC.surface_tree(part)
    ok, rest = [], []
    for c in closed[:3 * TOP]:
        m = BC.measure(c['Vc'], F, OV, OF, part=part, device=device, part_tree=tree)
        c['hf'] = dict(in_part_mm=round(float(m['in_part_mm']), 2), in_other_mm=round(float(m['in_other_mm']), 2))
        c['hf_ok'] = bool(c['valid'] and m['in_part_mm'] <= HF_PART_MM and m['in_other_mm'] <= HF_OTHER_MM)
        (ok if c['hf_ok'] else rest).append(c)
        if len(ok) >= TOP:
            break
    chosen = (ok + rest)[:TOP]
    written = []
    for rank, c in enumerate(chosen):
        cid = (f"{grasp}__circle{int(round(c['s'] * 1e3)):+d}mm_roll{int(c['roll'])}" + ('n' if c['sign'] < 0 else '')
               + (f"_tilt{int(c.get('tilt', 0.)):+d}" if c.get('tilt') else '') + (f"_sh{int(round(c['shift']))}" if c.get('shift') else '')
                   + ('__left' if side == 'left' else ''))
        out = out_root / cid
        written.append(cid)
        if (out / 'joint_grasp_trace.json').exists():
            continue
        placed = c.get('params_placed', c['params'])       # the placement; the start's hand; the final hand (after the nudge)
        start = dict(c.get('params_start', c['params']), hand_pose=c['start'].astype(np.float32))
        fin = dict(c['params'], hand_pose=c['hp'].astype(np.float32))
        check = dict(part_deepest_mm=c['part_deepest_mm'], other_min_mm=c['object_min_mm'], palm_gap_mm=c['palm_gap_mm'],
                     anatomy=bounds.report(torch.tensor(c['hp'], dtype=torch.float32))['maximum_violation_deg'],
                     valid=c['valid'], hand_first=c.get('hf'), hand_first_ok=c.get('hf_ok'), cross_edges=c.get('cross_edges'),
                     wrist_shift_mm=c.get('wrist_shift_mm'), nudge_deg=c.get('nudge_deg'), start_shift_mm=c.get('start_shift_mm'),
                     start_turn_deg=c.get('start_turn_deg'), start_move=c.get('start_move'), nudge_move=c.get('nudge_move'),
                     palm_in_object=c.get('palm_in_object'), palm_crossed=c.get('palm_crossed'), start_unclear_mm=c.get('start_unclear_mm'))
        out.mkdir(parents=True, exist_ok=True)
        states = [('placed', placed, RW.hand_verts(placed, device), f"the template's open posture, its grip axis on the bar, the palm onto it, roll {int(c['roll'])} by wrist comfort"),
                  ('opened', start, RW.hand_verts(start, device), "each digit at the clear posture nearest the template's, none turned back round the bar; the hand turned "
                                                                   "about the palm's contact where a digit's base was in the bar"),
                  ('closed', fin, c['Vc'], "each digit's lasso -- its circle, centred on its chord, started on its palmar skin -- shrunk onto the bar, pulling in every "
                                           "palmar point outside it, against contacts")]
        native = src['hand'].get('native_smplx_hand')
        np.savez_compressed(out / 'joint_grasp_trace.npz', hand_vertices=np.stack([s_[2] for s_ in states]).astype(np.float32),
                            hand_pose=np.stack([np.asarray(s_[1]['hand_pose'], np.float32) for s_ in states]),
                            hand_global_orient=np.stack([np.asarray(s_[1]['global_orient'], np.float32) for s_ in states]),
                            hand_transl=np.stack([np.asarray(s_[1]['transl'], np.float32) for s_ in states]),
                            hand_faces=F.astype(np.int32), hand_is_rhand=side != 'left', hand_side=side,
                            contact_faces=np.asarray(K.contact_faces_for_hand(src['grasp']['contact_groups'], is_rhand=side != 'left', device=device), np.int64),
                            hand_betas=np.asarray(src['hand'].get('betas', np.zeros(10)), np.float32), hand_scale=np.float32(src['hand'].get('scale', 1.)),
                            native_smplx_hand_json=json.dumps(native) if native else '',
                            **(dict(trace_vertices=np.stack([t_['V'] for t_ in c['trace']]),
                                    trace_pads=np.stack([t_['pads'] for t_ in c['trace']]),
                                    trace_circles=np.stack([t_['circles'] for t_ in c['trace']]),
                                    trace_steps=np.asarray([t_['step'] for t_ in c['trace']], np.int32),
                                    trace_cols=np.asarray(TRACE_COLS), trace_digits=np.asarray(list(DIGIT_JOINTS)))
                               if c.get('trace') else {}))
        js = dict(fitting_mode='circle_wrap', settings=dict(opt, placement=placement), states=[dict(stage=s_[0], step=i, explanation=s_[3], metrics={}) for i, s_ in enumerate(states)],
                  optimizer=dict(fitting_mode='circle_wrap', steps=len(states), steps_run=len(states), max_steps=len(states), keep_best=False),
                  ring=dict(rank=rank, along_bar_mm=round(c['s'] * 1e3, 1), frac_of_half_span=c['frac'], roll_deg=c['roll'], sense=c['sign'], tilt_deg=c.get('tilt', 0.),
                            shift_mm=c.get('shift', 0.),
                            comfort_pct=c['comfort_pct'], energy=round(c['energy'], 3), valid=c['valid'], on_bar=c['on_bar'], chord_mm=c['chord_mm'],
                            centre=np.round(c['centre'], 5).tolist(), axis=np.round(c['axis'], 4).tolist(), r_circ_mm=round(r_circ * 1e3, 1),
                            r_in_mm=round(r_in * 1e3, 1), grip_radius_mm=round(Rg * 1e3, 1), chord=c.get('chord')),
                  search=dict(placements=len(cands) + palm_blocked, palm_in_object=palm_blocked, no_clear_start=start_blocked, closed=len(closed),
                              valid=int(sum(s_['valid'] for s_ in closed))),
                  bar=bar, fingers=c['digits'], check=check)
        (out / 'joint_grasp_trace.json').write_text(json.dumps(js, indent=1), encoding='utf-8')
        print('   ', cid, f"comfort {c['comfort_pct']} on bar {c['on_bar']}", check,
              {g: (v['spun_deg'], v['reason'], v['part_gap_mm']) for g, v in c['digits'].items()}, flush=True)
    print('   pair %.0f s' % (time.time() - t_pair), flush=True)
    return dict(status='ok', out_dir=str(out_root), wraps=[str(out_root / n) for n in written], placements=len(cands) + palm_blocked,
                closed=len(closed), valid=int(sum(c['valid'] for c in closed)))


def wraps_in(folder, grasp, side):
    """The wraps of (grasp, side) in a folder, in name order."""
    root = Path(folder)
    return sorted(d for d in (root.iterdir() if root.exists() else []) if d.name.startswith(f'{grasp}__circle')
                  and d.name.endswith('__left') == (side == 'left') and (d / 'joint_grasp_trace.json').exists())


def wrap(episode_dir, grasp, side, placement, out_dir, device='cuda:0', push=None, support_z=None, poses=None):
    """One placement's wrap search for (grasp, side) on the episode: up to MAX_CLOSE closures, the TOP best (valid, digits on the
    bar, energy; hand-first confirmed) written to out_dir/<wrap>/joint_grasp_trace.{npz,json}. placement: 'phalanx' or 'palm'
    (PLACEMENTS); push: the part's grid for the push and palm check (default: the placement's); support_z: the surface the object
    stands on (m, world z), None for the object alone; poses: only these placements (roll, sense, tilt, frac), None for all.
    -> dict(status, out_dir, wraps, placements, closed, valid)."""
    opt = dict(PLACEMENTS[placement])
    if push is not None:
        opt['push_sdf'] = bool(push)
    tmp = Path(tempfile.mkdtemp(prefix='circle_wrap_'))
    try:
        return _wrap(Path(episode_dir), grasp, side, placement, opt, Path(out_dir), device, support_z, poses, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def keep_placement(dirs, grasp, side, out_dir):
    """One closure kept per pair from the placements' own searches (dirs: {placement: folder}, in order: the earlier wins a tie),
    by the search's own record of each placement's first-ranked wrap, never a later verdict: a valid closure with no hand-first
    collision first, then more digits on the bar, then the earlier placement. The kept placement's wraps are copied into out_dir,
    the choice recorded in each wrap's ring.placements. -> dict(status 'ok'|'exists'|'no_wrap', kept, records)."""
    order = list(dirs)
    out_root = Path(out_dir)
    if wraps_in(out_root, grasp, side):
        return dict(status='exists', kept=None, records=None)
    recs, found = {}, {}
    for s in order:
        fs = wraps_in(dirs[s], grasp, side)
        found[s] = fs
        recs[s] = (False, -1)
        for d in fs:
            j = json.loads((d / 'joint_grasp_trace.json').read_text(encoding='utf-8'))
            if int(j['ring'].get('rank', -1)) == 0:
                recs[s] = (bool(j['check'].get('valid')) and bool(j['check'].get('hand_first_ok', True)), int(j['ring'].get('on_bar') or 0))
    kept = max(order, key=lambda s: (recs[s], -order.index(s)))
    records = {s: list(recs[s]) for s in order}
    if not found[kept]:
        return dict(status='no_wrap', kept=None, records=records)
    out_root.mkdir(parents=True, exist_ok=True)
    for d in found[kept]:
        dst = out_root / d.name
        shutil.copytree(d, dst)
        j = json.loads((dst / 'joint_grasp_trace.json').read_text(encoding='utf-8'))
        j['ring']['placements'] = dict(kept=kept, records=records, order=order, source=str(d),
                                       rule='valid and hand-first clean, then digits on the bar, then the earlier placement')
        (dst / 'joint_grasp_trace.json').write_text(json.dumps(j, indent=1), encoding='utf-8')
    return dict(status='ok', kept=kept, records=records)


def default_round(episode_dir, grasp, side, out_dirs, device='cuda:0', support_z=None):
    """The wrap round: the phalanx and the palm placement's searches (into out_dirs['phalanx'], out_dirs['palm']), then one closure
    kept per pair (out_dirs['kept']). A placement whose search fails leaves the other's wraps to choose from.
    -> dict(status, placements {name: wrap()'s result}, kept)."""
    res = {}
    for name in ('phalanx', 'palm'):
        try:
            res[name] = wrap(episode_dir, grasp, side, name, out_dirs[name], device=device, support_z=support_z)
        except Exception as exc:  # noqa: BLE001
            res[name] = dict(status='error', error=f'{type(exc).__name__}: {str(exc)[:300]}', wraps=[])
    kept = keep_placement({name: out_dirs[name] for name in ('phalanx', 'palm')}, grasp, side, out_dirs['kept'])
    return dict(status=kept['status'], placements=res, kept=kept)


def push_round(episode_dir, grasp, side, out_dir, device='cuda:0', support_z=None):
    """The palm placement with the part's grid for the placement's push and palm check (a palm deep in the bar reads as such),
    for a pair whose default round has no valid wrap. -> wrap()'s result."""
    return wrap(episode_dir, grasp, side, 'palm', out_dir, device=device, push=True, support_z=support_z)
