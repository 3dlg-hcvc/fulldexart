"""The release: the hand leaves the part after the contact segment, inside the simulation.

The grip's contacts first separate along their normals (separation.py), then the hand follows a planned release trajectory
(release_planner.py) within the body's arm reach (reach.py) back to the body's motion; where no plan exists it leaves along a
straight wrist path (the escape). The release starts once the part is at rest; the grip may first unload (unloading.py).
"""

import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.ndimage import map_coordinates
from trimesh.ray.ray_pyembree import RayMeshIntersector

from fulldexart.hand_simulation.cosimulation import approach_planner, release_planner
from fulldexart.hand_simulation.cosimulation.arm import offset_root
from fulldexart.hand_simulation.cosimulation.bundle import joint_range
from fulldexart.hand_simulation.cosimulation.checks import check_release_plan, lift_after_check, release_check_info
from fulldexart.hand_simulation.cosimulation.contact_solve import RELAX_A_MAX, RELAX_FRAMES
from fulldexart.hand_simulation.cosimulation.fields import _FieldMin
from fulldexart.hand_simulation.cosimulation.free_part import at_rest, part_speed, rest_state
from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, root_position
from fulldexart.hand_simulation.cosimulation.reach import plan_reach_ratio, wrist_reach_offset
from fulldexart.hand_simulation.cosimulation.separation import _shifted_release, begin_separation, separation_step
from fulldexart.hand_simulation.cosimulation.unloading import unload_frame, unload_plan
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS


class Release:
    """The release phase of FollowStepper."""

    def _release_fingers(self):
        """The fingers the release starts from: the last contact frame's simulated hand."""
        if self.rows:
            hp_ = ((self.rows[-1][0] or {}).get('pose') or {}).get('hand_pose')
            if hp_ is not None and np.asarray(hp_, float).size == 45:
                return np.asarray(hp_, float).reshape(-1)
        return np.asarray(self.hp_cur, float).reshape(-1)

    def _joint_limits(self):
        """The part's joint range in the simulation's convention: the episode's, or the motion's own travel for a joint without one."""
        if self._jlim is None:
            travel = (float(self.theta_range[0]), float(self.theta_range[1]), 'solver travel')
            self._jlim = joint_range(self.call['seat']) or travel
        return self._jlim

    def _release_part_advance(self):
        """The free part over one release frame under its own dynamics: friction, gravity and springs, and
        the contact moment of the leaving hand. Returns its position."""
        th = float(self.theta_prev)
        if self.release_part != 'free' or self.pm is None or self.joint.kind == 'path':
            return th
        f_ = int(self.last_f) + 1 if self.last_f is not None else None
        if f_ is not None and getattr(self, '_rel_adv_f', None) == f_:
            return th
        self._rel_adv_f = f_
        pm = self.pm
        om = float(self.omega_prev)
        lo, hi, _src = self._joint_limits()
        k_ = abs(float(pm.k_s))
        if pm.kind != 'prismatic':
            rc_ = np.asarray(pm.com0, float) - pm.p
            k_ += float(pm.m) * float(np.linalg.norm(pm.g)) * float(np.linalg.norm(rc_ - rc_ @ pm.a * pm.a))
        n = max(1, int(np.ceil(float(self.dt) * np.sqrt(k_ / max(float(pm.I), 1e-09)) / 0.05)))
        h = float(self.dt) / n
        tau_h = float(self._rel_tau_hand)
        I_ = max(float(pm.I), 1e-09)
        for _ in range(n):
            S = tau_h - float(pm.tau_req(th, 0.0, 0.0))
            if abs(om) < 1e-09 and abs(S) <= float(pm.tau_c):
                om = 0.0
                continue

            def F_(w_):
                return I_ * (w_ - om) - h * (S - float(pm.visc) * w_ - float(pm.tau_c) * np.tanh(w_ / float(pm.omega0)))

            w_free = om + h * S / I_
            a_, b_ = (min(om, w_free) - 1.0, max(om, w_free) + 1.0)
            while F_(a_) > 0:
                a_ -= 10.0
            while F_(b_) < 0:
                b_ += 10.0
            for _it in range(60):
                m_ = 0.5 * (a_ + b_)
                if F_(m_) > 0:
                    b_ = m_
                else:
                    a_ = m_
            w_new = 0.5 * (a_ + b_)
            if om != 0.0 and np.sign(w_new) != np.sign(om) and (abs(S) <= float(pm.tau_c)):
                w_new = 0.0
            om = w_new
            th = th + h * om
            if th <= lo:
                th, om = (lo, 0.0)
            elif th >= hi:
                th, om = (hi, 0.0)
        self.theta_prev, self.omega_prev = (float(th), float(om))
        return float(th)

    def _release_part_moment(self, tk, ev):
        """The leaving hand's contact moment on the part at this frame, for the next frame's dynamics."""
        try:
            self._rel_tau_hand = (
                float(self.joint.drive(tk, ev)['drive_total'])
                if (ev.get('node') or {}).get('x') is not None and len((ev.get('node') or {}).get('x')) > 0
                else 0.0
            )
        except Exception as exc:
            print(f'release part moment: {type(exc).__name__}: {str(exc)[:120]}', flush=True)
            self._rel_tau_hand = 0.0

    def _release_step(self, f, palm_T_world=None, forearm_T_world=None, palm_ahead_T_world=None):
        """A release frame: the planned release (release_plan 'escape'), or the fingers opening about their joints while
        the palm follows the body ('joint')."""
        ST, Rot = (self.ST, self.Rot)
        if f != self.last_f + 1:
            raise ValueError(f'frames are stepped in order: {self.last_f} then {f}')
        if self.release_plan == 'escape':
            return self._release_step_escape(f, palm_T_world, palm_ahead_T_world)
        tic = time.perf_counter()
        is_r, J0, mu = (self.is_r, self.J0, self.mu)
        k = f - self.m1
        P = np.asarray(self.Wt[min(f, len(self.Wt) - 1)] if palm_T_world is None else palm_T_world, float)
        go_b, tr_b = self._root_at(f, P)
        if self.rel_hp0 is None:
            self.rel_hp0 = np.asarray(self._release_fingers(), float).reshape(15, 3).copy()
            self.rel_push = np.zeros(3)
        push_prev, delta_prev = (np.asarray(self.rel_push, float).copy(), np.asarray(self.delta, float).copy())
        self.rel_push = self.rel_push * 0.85
        delta = np.asarray(self.delta, float) * self.release_decay
        go_f, tr_f = offset_root(go_b, tr_b, delta, is_r, J0)
        tr_f = np.asarray(tr_f, float) + self.rel_push
        theta = self._release_part_advance()
        pose_p = self.joint.pose(theta)
        relax_held = False
        if self.release_cap_deg > 0:
            tk0 = ST.Tracker(sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu)
            hp0_ = np.asarray(self.hp_cur, float).reshape(-1)

            def least_(go_, tr_):
                ev_ = tk0.evaluate(dict(global_orient=go_, hand_pose=hp0_, transl=tr_), part_pose=pose_p)
                return min(
                    [
                        x
                        for v in ev_['groups'].values()
                        for x in (v.get('bone_clearance_mm'), v.get('nail_clearance_mm'))
                        if x is not None
                    ]
                    or [99.0]
                )

            go_h, tr_h = offset_root(go_b, tr_b, delta_prev, is_r, J0)
            tr_h = np.asarray(tr_h, float) + push_prev
            c_relax, c_hold = (least_(go_f, tr_f), least_(go_h, tr_h))
            if c_relax < min(0.5, c_hold) - 0.05:
                delta, go_f, tr_f, self.rel_push, relax_held = (delta_prev, go_h, tr_h, push_prev, True)
        w = min(1.0, (k + 1) / max(self.release_open_frames, 1))
        w = w * w * (3.0 - 2.0 * w)
        hp = self.rel_hp0 * (1.0 - w * (1.0 - self.release_open))
        hp_prev = np.asarray(self.hp_cur, float).reshape(15, 3)
        cap = np.radians(8.0)
        for j in range(15):
            dj = Rot.from_rotvec(hp[j]) * Rot.from_rotvec(hp_prev[j]).inv()
            if dj.magnitude() > cap:
                hp[j] = (Rot.from_rotvec(dj.as_rotvec() * (cap / dj.magnitude())) * Rot.from_rotvec(hp_prev[j])).as_rotvec()
        tk = ST.Tracker(sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu)
        passes, pushed_mm, ev = (0, 0.0, None)
        bad = []
        if self.release_cap_deg > 0:
            ahead_ = [
                (g_, np.asarray(t_, float) + (np.asarray(tr_f, float) - np.asarray(tr_b, float)))
                for g_, t_ in self._roots_ahead(f, P, self.release_ahead, given=palm_ahead_T_world)
            ]
            hp, ev, bad, fi_ = self._finger_step(
                tk, go_f, tr_f, hp_prev, hp, np.radians(self.release_cap_deg), 0.5, pose_p, ahead=ahead_, touch_n=0.2
            )
            passes = fi_['evals']
            n_push = int(np.ceil(self.release_push_cap_mm - 1e-09))
            for it in range(n_push):
                if not bad:
                    break
                grp_ = ev['groups']
                fv = np.sum([np.asarray(grp_[g].get('force_vec', [0.0, 0.0, 0.0]), float) for g in bad], axis=0)
                fs_ = sum((float(np.linalg.norm(grp_[g].get('force_vec', [0.0, 0.0, 0.0]))) for g in bad))
                if np.linalg.norm(fv) < 0.5 * max(fs_, 1e-06) or np.linalg.norm(fv) < 0.001:
                    aw_ = self._away_from_part(ev['mano_vertices_rigid'], pose_p)
                    if aw_ is not None:
                        fv = aw_
                if np.linalg.norm(fv) < 1e-06:
                    fv = root_position(tr_f, is_r, J0) - self.axis_p
                    fv = fv - fv @ self.a_u * self.a_u
                if np.linalg.norm(fv) < 1e-09:
                    break
                mm_ = min(1.0, self.release_push_cap_mm - pushed_mm)
                step_ = mm_ * 0.001 * fv / np.linalg.norm(fv)
                tr_f = tr_f + step_
                self.rel_push = self.rel_push + step_
                pushed_mm += mm_
                ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
                passes += 1
                bad = self._bad_groups(ev, 0.5, 0.2)
        for it in range(0 if self.release_cap_deg > 0 else 24):
            ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
            grp_ = ev['groups']
            bad = []
            for g, v in grp_.items():
                bc, nc = (v.get('bone_clearance_mm'), v.get('nail_clearance_mm'))
                if (v.get('force_n') or 0.0) > 0.2 or (bc is not None and bc < 0.5) or (nc is not None and nc < 0.5):
                    bad.append(g)
            if not bad:
                break
            passes += 1
            fingers = [g for g in bad if g in GROUPS and g != 'palm']
            if fingers and it < 8:
                for g in fingers:
                    for j in GROUPS[g]:
                        hp[j - 1] = hp[j - 1] * 0.8
                continue
            fv = np.sum([np.asarray(grp_[g].get('force_vec', [0.0, 0.0, 0.0]), float) for g in bad], axis=0)
            if np.linalg.norm(fv) < 1e-06:
                fv = root_position(tr_f, is_r, J0) - self.axis_p
                fv = fv - fv @ self.a_u * self.a_u
            if np.linalg.norm(fv) < 1e-09:
                break
            step_ = 0.002 * fv / np.linalg.norm(fv)
            tr_f = tr_f + step_
            self.rel_push = self.rel_push + step_
            pushed_mm += 2.0
        sp = dict(global_orient=np.asarray(go_f, float), hand_pose=hp.reshape(-1), transl=np.asarray(tr_f, float))
        if self.release_part == 'free' and ev is not None:
            self._release_part_moment(tk, ev)
        self.hp_cur = sp['hand_pose']
        self.delta = delta
        grp = {
            g: {
                kk: float(v[kk]) if isinstance(v.get(kk), (int, float, np.floating)) else v.get(kk)
                for kk in (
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
        qd = np.degrees if self.joint.kind == 'revolute' else lambda q_: 1000.0 * q_
        th_p = float(self.theta_presc[min(f, len(self.theta_presc) - 1)])
        c = root_position(tr_b, is_r, J0)
        Rd = Rot.from_rotvec(delta[:3]).as_matrix()
        Preal = np.eye(4)
        Preal[:3, :3] = Rd @ P[:3, :3]
        Preal[:3, 3] = Rd @ (P[:3, 3] - c) + c + delta[3:] + self.rel_push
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
            release_passes=passes,
            release_pushed_mm=pushed_mm,
            release_unresolved=list(bad),
            release_open_w=round(float(w), 3),
            release_relax_held=bool(relax_held),
            pose=dict(
                global_orient=sp['global_orient'].tolist(), hand_pose=sp['hand_pose'].tolist(), transl=sp['transl'].tolist()
            ),
            seconds=time.perf_counter() - tic,
            offset_rot_deg=np.degrees(delta[:3]).tolist(),
            offset_trans_mm=((delta[3:] + self.rel_push) * 1000.0).tolist(),
            offset_rot_deg_norm=float(np.degrees(np.linalg.norm(delta[:3]))),
            offset_trans_mm_norm=float(np.linalg.norm(delta[3:] + self.rel_push) * 1000.0),
        )
        out_f = dict(
            mano_vertices_settled_rigid=ev['mano_vertices_rigid'],
            mano_vertices_deformed=ev['mano_vertices_deformed'],
            mano_displacement=(ev['mano_vertices_deformed'] - ev['mano_vertices_rigid']).astype(np.float32),
            mano_pressure_kpa=ev['mano_pressure_kpa'],
            mano_contact=ev['mano_contact'],
            palm_T_world_realized=Preal.astype(np.float64),
            offset_rot=delta[:3].copy(),
            offset_trans=(delta[3:] + self.rel_push).copy(),
            contact_force=np.asarray(ev['force'], float),
            contact_torque=np.asarray(ev['torque'], float),
            wrist_point=root_position(sp['transl'], is_r, J0),
        )
        self.rows.append((row, out_f))
        self.last_f = f
        if self.verbose:
            print(
                f"f {f} (release {k}): open {w:.2f}, passes {passes}, pushed {pushed_mm:.1f} mm, unresolved {bad}, penetration {row['penetration_mm']:.2f} mm | {row['seconds']:.1f} s",
                flush=True,
            )
        flags = dict(lost=False, below_floor=False, nail_on_part=False, over_8n=False, sliding=False, release=True)
        out = dict(
            frame=f,
            theta_deg=row['theta_deg'],
            theta_presc_deg=row['theta_presc_deg'],
            lag_deg=row['lag_deg'],
            pose=row['pose'],
            palm_T_world_realized=Preal,
            offset_rot=delta[:3].copy(),
            offset_trans=(delta[3:] + self.rel_push).copy(),
            wrist_point=out_f['wrist_point'],
            contact_force=out_f['contact_force'],
            contact_torque=out_f['contact_torque'],
            groups=grp,
            side_normal_n=[0.0] * len(self.opposing),
            flags=flags,
            drive=0.0,
            need=0.0,
            residual=0.0,
            wrist=None,
            row=row,
        )
        out.update(out_f)
        return out

    def _fixed_sdf(self, X):
        """The fixed parts' signed distance (m) at world points; +1 outside their grid."""
        X = np.asarray(X, float).reshape(-1, 3)
        out = np.ones(len(X))
        if self.fixed is None or not len(X):
            return out
        o, sp_, V = self.fixed
        u = (X - o) / sp_
        inside = np.all((u >= 0) & (u <= np.array(V.shape, float) - 1), axis=1)
        if inside.any():
            out[inside] = map_coordinates(V, u[inside].T, order=1, mode='nearest')
        return out

    def _relaxed_hand(self, tk):
        """The natural relaxed hand (MANO's mean hand pose)."""
        hm = np.asarray(tk.hm, float).reshape(15, 3)
        return hm if self.is_r else hm * np.array([1.0, -1.0, -1.0])

    def _relax_pose(self, h0, hr, a):
        """Per joint, from the grip h0 toward the relaxed hand hr by the fraction a."""
        Rot = self.Rot
        out = np.zeros((15, 3))
        for j in range(15):
            Ra, Rb = (Rot.from_rotvec(h0[j]), Rot.from_rotvec(hr[j]))
            out[j] = (Rot.from_rotvec(float(a) * (Rb * Ra.inv()).as_rotvec()) * Ra).as_rotvec()
        return out

    def _part_sdf_np(self, Q):
        """The part's signed distance (m) at points in its rest frame."""
        if isinstance(self.sdf, _FieldMin):
            return np.asarray(self.sdf.query(np.asarray(Q, float))[0], float)
        org, sp_, vals = self.sdf
        return map_coordinates(
            np.asarray(vals, float), ((np.asarray(Q, float) - np.asarray(org, float)) / float(sp_)).T, order=1, mode='nearest'
        )

    def _digit_vertex_groups(self):
        """The MANO vertices of each finger group (and the palm) by their dominant skinning joint."""
        if getattr(self, '_dvg', None) is None:
            W = np.asarray(self.ST._mano().m0['weights'], float)
            jn = W.argmax(1)
            self._dvg = {g: np.flatnonzero(np.isin(jn, np.asarray(js))) for g, js in GROUPS.items()}
        return self._dvg

    def _open_pose(self, h0, hr, ho, a):
        """Level a: from the grip to the relaxed hand (a <= 1), then on toward the opened hand ho (a <= 2)."""
        if ho is None or float(a) <= 1.0:
            return self._relax_pose(h0, hr, min(float(a), 1.0))
        return self._relax_pose(hr, ho, min(float(a) - 1.0, 1.0))

    def _open_pose_digits(self, h0, hr, ho, lev):
        """_open_pose per digit, each with its own level."""
        if ho is None or all((float(v) <= 1.0 for v in lev.values())):
            return self._relax_pose_digits(h0, hr, {g: min(float(v), 1.0) for g, v in lev.items()})
        base = self._relax_pose_digits(h0, hr, {g: min(float(v), 1.0) for g, v in lev.items()})
        a = np.zeros(15)
        for g, js in GROUPS.items():
            for j in js:
                if j > 0:
                    a[j - 1] = max(float(lev.get(g, 0.0)) - 1.0, 0.0)
        Rot = self.Rot
        out = base.copy()
        hrr = np.asarray(hr, float).reshape(15, 3)
        hoo = np.asarray(ho, float).reshape(15, 3)
        for j in range(15):
            if a[j] > 0:
                Ra, Rb = (Rot.from_rotvec(hrr[j]), Rot.from_rotvec(hoo[j]))
                out[j] = (Rot.from_rotvec(min(a[j], 1.0) * (Rb * Ra.inv()).as_rotvec()) * Ra).as_rotvec()
        return out

    def _relax_pose_digits(self, h0, hr, lev):
        """_relax_pose per digit, each with its own fraction."""
        a = np.zeros(15)
        for g, js in GROUPS.items():
            for j in js:
                if j > 0:
                    a[j - 1] = float(lev.get(g, 0.0))
        Rot = self.Rot
        out = np.zeros((15, 3))
        for j in range(15):
            Ra, Rb = (Rot.from_rotvec(h0[j]), Rot.from_rotvec(hr[j]))
            out[j] = (Rot.from_rotvec(a[j] * (Rb * Ra.inv()).as_rotvec()) * Ra).as_rotvec()
        return out

    def _plan_release_escape(self, tk, pose_p):
        """The escape: a release planned at the wrist. The palm leaves along a straight direction at the body's
        own pace while each digit relaxes toward the natural hand on its natural schedule, or later where its path would enter the
        part, then the palm rejoins the body. The direction and schedule with the least excess are chosen."""
        Rot = self.Rot
        t0 = time.perf_counter()
        P0r = (
            np.asarray(self.rows[-1][1]['palm_T_world_realized'], float) if self.rows else np.asarray(self.Wt[self.m1 - 1], float)
        )
        root0 = self.root_last if self.root_last is not None else self._root_at(self.m1 - 1, P0r)
        h0 = np.asarray(self._release_fingers(), float).reshape(15, 3)
        hr = self._relaxed_hand(tk)
        ho = None
        app_r = [r_ for r_, o_ in self.rows if r_.get('approach')]
        hp_a = (app_r[0].get('pose') or {}).get('hand_pose') if app_r else None
        if hp_a is not None and np.asarray(hp_a, float).size == 45:
            ho = np.asarray(hp_a, float).reshape(15, 3)
            try:
                exc_o = float(self.natural_excess_deg(ho, widen=(self.hp_seat,)).max())
            except Exception:
                exc_o = 0.0
            if exc_o > 10.0:
                print(
                    f'release: the hand is {exc_o:.0f} deg past the natural range: it opens toward the relaxed hand', flush=True
                )
                ho = None
        fam_info = None
        hr, ho, fam_info = self._open_family(h0, hr, ho)
        f0 = self.m1 - 1
        nW = len(self.Wt)
        Pb0 = np.asarray(self.Wt[min(f0, nW - 1)], float)
        Pb6 = np.asarray(self.Wt[min(f0 + 6, nW - 1)], float)
        u_body = Pb6[:3, 3] - Pb0[:3, 3]
        u_body = u_body / np.linalg.norm(u_body) if np.linalg.norm(u_body) > 0.0001 else None
        K = max(min(int(self.release_frames), 24), 1)
        s_k = np.array(
            [float(np.linalg.norm(np.asarray(self.Wt[min(f0 + 1 + k, nW - 1)], float)[:3, 3] - Pb0[:3, 3])) for k in range(K)]
        )
        s_k = np.minimum(s_k, 0.06)

        def R_of_s(s_):
            return np.eye(3)

        u_app = None
        app = [(r_, o_) for r_, o_ in self.rows if r_.get('approach')]
        if len(app) >= 5:
            pa, pb = (
                np.asarray(app[-5][1]['palm_T_world_realized'], float),
                np.asarray(app[-1][1]['palm_T_world_realized'], float),
            )
            d_ = pb[:3, 3] - pa[:3, 3]
            if np.linalg.norm(d_) > 0.0001:
                th_m0 = float(self.theta_presc[min(self.m0, len(self.theta_presc) - 1)])
                R_m0 = np.asarray(self.joint.pose(th_m0)[0], float)
                u_app = np.asarray(pose_p[0], float) @ R_m0.T @ (-d_ / np.linalg.norm(d_))
        i_ = np.arange(96) + 0.5
        phi_ = np.arccos(1 - 2 * i_ / 96)
        th_ = np.pi * 3.23606797749979 * i_
        V = np.stack([np.cos(th_) * np.sin(phi_), np.sin(th_) * np.sin(phi_), np.cos(phi_)], 1)
        extra = [u for u in (u_body, u_app) if u is not None]
        if extra:
            V = np.concatenate([np.stack(extra), V])
        u_ref = u_body if u_body is not None else u_app
        ang = np.degrees(np.arccos(np.clip(V @ u_ref, -1.0, 1.0))) if u_ref is not None else np.zeros(len(V))
        nd = len(V)
        L = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0] + ([1.25, 1.5, 1.75, 2.0] if ho is not None else []))
        nL = len(L)
        A_MAX, K_RELAX, RATE = (RELAX_A_MAX, RELAX_FRAMES, 0.25)
        sm = lambda x_: x_ * x_ * (3.0 - 2.0 * x_)
        desired = np.array([A_MAX * sm(min(1.0, (k + 1) / K_RELAX)) for k in range(K)])
        groups = self._digit_vertex_groups()
        names = [g for g in ('palm', 'thumb', 'index', 'middle', 'ring', 'little') if g in groups and len(groups[g])]
        digits = [g for g in names if g != 'palm']
        sub = np.arange(0, 778, 2)
        gidx = {g: np.flatnonzero(np.isin(sub, groups[g])) for g in names}
        gidx = {g: ix for g, ix in gidx.items() if len(ix)}
        names = [g for g in names if g in gidx]
        digits = [g for g in digits if g in gidx]
        R_p, t_p = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
        fx_ = self.fixed is not None
        Xl = []
        for l_ in L:
            ev_l = tk.evaluate(
                dict(global_orient=root0[0], hand_pose=self._open_pose(h0, hr, ho, l_).reshape(-1), transl=root0[1]),
                part_pose=pose_p,
            )
            Xl.append(np.asarray(ev_l['mano_vertices_rigid'], float)[sub])
        Xl = np.stack(Xl)
        nv = Xl.shape[1]
        dp0 = self._part_sdf_np((Xl[0] - t_p) @ R_p)
        grip = {g: float(dp0[gidx[g]].min()) for g in names}
        if fx_:
            df0 = self._fixed_sdf(Xl[0])
            gripF = {g: float(df0[gidx[g]].min()) for g in names}
        disp = s_k[None, :, None] * V[:, None, :]
        dPg = {g: np.empty((nL, nd, K)) for g in names}
        dFg = {g: np.full((nL, nd, K), 1.0) for g in names}
        for li in range(nL):
            if li > 0 and (not digits):
                break
            pts = (Xl[li][None, None] + disp[:, :, None, :]).reshape(-1, 3)
            dp = self._part_sdf_np((pts - t_p) @ R_p).reshape(nd, K, nv)
            df = self._fixed_sdf(pts).reshape(nd, K, nv) if fx_ else None
            for g in names:
                dPg[g][li] = dp[:, :, gidx[g]].min(-1)
                if df is not None:
                    dFg[g][li] = df[:, :, gidx[g]].min(-1)
        T_ok = (L[None, :] >= L[:, None] - 1e-09) & (L[None, :] - L[:, None] <= RATE + 1e-09)
        T_pen = np.where(T_ok, 0.0, np.inf)
        dev = lambda dk: np.where(L > dk, 2.0 * (L - dk), dk - L)

        def schedule(al):
            c = np.where(T_ok[0][:, None] & al[:, :, 0], dev(desired[0])[:, None], np.inf)
            back = np.zeros((K, nL, nd), int)
            for k in range(1, K):
                cand = c[:, None, :] + T_pen[:, :, None]
                bi = cand.argmin(0)
                cm = np.take_along_axis(cand, bi[None], 0)[0]
                c = np.where(al[:, :, k], cm + dev(desired[k])[:, None], np.inf)
                back[k] = bi
            le = c.argmin(0)
            cost = c[le, np.arange(nd)]
            path = np.zeros((nd, K), int)
            path[:, -1] = le
            for k in range(K - 1, 0, -1):
                path[:, k - 1] = back[k][path[:, k], np.arange(nd)]
            return (cost, path)

        def thresholds(g, s_rel):
            return np.where(s_k < s_rel, min(grip[g], 0.0) - 0.0005, np.where(s_k < s_rel + 0.006, 0.0, 0.001))

        tried, chosen = ([], None)
        for s_rel in (0.01, 0.016, 0.025):
            ok_dir = np.ones(nd, bool)
            tot = np.zeros(nd)
            paths = {}
            thr = {}
            for g in names:
                thr[g] = thresholds(g, s_rel)
                al = dPg[g] >= thr[g][None, None, :]
                if fx_:
                    al &= dFg[g] >= min(gripF[g] - 0.0005, 0.001)
                if g == 'palm':
                    ok_dir &= al[0].all(-1)
                    continue
                cost_g, path_g = schedule(al)
                ok_dir &= np.isfinite(cost_g)
                tot += np.where(np.isfinite(cost_g), cost_g, 0.0)
                paths[g] = path_g
            score = ang / 30.0 + tot / (K * max(len(digits), 1)) / 0.1
            tried.append(dict(s_rel_mm=round(s_rel * 1000.0), clear_dirs=int(ok_dir.sum())))
            if ok_dir.any():
                i_b = int(np.argmin(np.where(ok_dir, score, np.inf)))
                chosen = dict(i=i_b, s_rel=s_rel, lev={g: L[paths[g][i_b]] for g in digits}, thr=thr, score=float(score[i_b]))
                break
        feasible = chosen is not None
        if not feasible:
            s_rel = 0.025
            li_k = np.array([int(np.argmin(np.abs(L - dk))) for dk in desired])
            slack = np.full(nd, np.inf)
            thr = {}
            for g in names:
                thr[g] = thresholds(g, s_rel)
                lk = np.zeros(K, int) if g == 'palm' else li_k
                vals = dPg[g][lk, :, np.arange(K)].T - thr[g][None, :]
                slack = np.minimum(slack, vals.min(1))
            i_b = int(np.argmax(slack - 0.0001 * ang / 30.0))
            chosen = dict(i=i_b, s_rel=s_rel, lev={g: L[li_k] for g in digits}, thr=thr, score=None, slack=float(slack[i_b]))
        i_b = chosen['i']
        v_s = V[i_b].copy()
        k_clear = None
        for k in range(K):
            okk = True
            for g in names:
                li = 0 if g == 'palm' else int(np.argmin(np.abs(L - chosen['lev'][g][k])))
                okk &= bool(dPg[g][li, i_b, k] >= 0.001)
            if okk:
                k_clear = k
                break
        s_clear = float(s_k[k_clear]) if k_clear is not None else 0.06
        S0 = float(np.clip(s_clear + 0.025, 0.04, 0.06))
        P0r_inv = np.linalg.inv(P0r)
        sm_ = lambda x_: x_ * x_ * (3.0 - 2.0 * x_)

        def rejoin_worst(S_, bl_):
            k_e, worst, worstF = (None, np.inf, np.inf)
            for k in range(K):
                Pk = np.asarray(self.Wt[min(f0 + 1 + k, nW - 1)], float)
                sb_ = float(np.linalg.norm(Pk[:3, 3] - Pb0[:3, 3]))
                if k_e is None and min(sb_, S_) >= S_ - 1e-09:
                    k_e = k
                    Pe = P0r.copy()
                    Pe[:3, 3] = P0r[:3, 3] + S_ * v_s
                    Pe[:3, :3] = R_of_s(S_) @ P0r[:3, :3]
                    dt_e = Pe[:3, 3] - Pk[:3, 3]
                    dR_e = Rot.from_matrix(Pe[:3, :3] @ Pk[:3, :3].T).as_rotvec()
                if k_e is None:
                    continue
                b_ = sm_(min(1.0, (k - k_e + 1) / max(bl_, 1)))
                Q = np.eye(4)
                Q[:3, :3] = Rot.from_rotvec((1.0 - b_) * dR_e).as_matrix() @ Pk[:3, :3]
                Q[:3, 3] = Pk[:3, 3] + (1.0 - b_) * dt_e
                Dq = Q @ P0r_inv
                for g in names:
                    li = 0 if g == 'palm' else int(np.argmin(np.abs(L - chosen['lev'][g][k])))
                    Xg = Xl[li][gidx[g]] @ Dq[:3, :3].T + Dq[:3, 3]
                    worst = min(worst, float(self._part_sdf_np((Xg - t_p) @ R_p).min()))
                    if fx_:
                        worstF = min(worstF, float(self._fixed_sdf(Xg).min()) - min(gripF[g] - 0.0005, 0.001))
            return (worst, worstF)

        S, blend_f, rejoin = (S0, 6, [])
        for S_, bl_ in ((S0, 6), (S0, 10), (0.06, 10), (0.06, 16), (0.06, 24)):
            w_, wF_ = rejoin_worst(S_, bl_)
            rejoin.append(
                dict(
                    S_mm=round(S_ * 1000.0, 1),
                    blend=bl_,
                    worst_mm=None if not np.isfinite(w_) else round(w_ * 1000.0, 1),
                    fixed_slack_mm=None if not np.isfinite(wF_) else round(wF_ * 1000.0, 1),
                )
            )
            if w_ >= 0.001 and wF_ >= 0.0:
                S, blend_f = (S_, bl_)
                break
        else:
            best_ = max(rejoin, key=lambda r_: r_['worst_mm'] if r_['worst_mm'] is not None else 1000000000.0)
            S, blend_f = (best_['S_mm'] / 1000.0, best_['blend'])
        transfer, tr_tried = (None, 0)
        Pend = np.asarray(self.Wt[min(f0 + K, nW - 1)], float)
        lev_end = {g: 0 if g == 'palm' else int(np.argmin(np.abs(L - chosen['lev'][g][K - 1]))) for g in names}
        top_ = max([lev_end[g] for g in digits] or [0])
        open_opts = [dict(lev_end)] + [
            {g: 0 if g == 'palm' else max(lev_end[g], li_) for g in names} for li_ in range(top_ + 1, nL)
        ]
        thrF_ = {g: min(gripF[g] - 0.0005, 0.001) if fx_ else 0.0 for g in names}

        def pack(lev_):
            return (
                np.concatenate([Xl[lev_[g]][gidx[g]] for g in names]),
                np.concatenate([np.full(len(gidx[g]), thrF_[g]) for g in names]),
            )

        def pose_clear(Q_, pk):
            Dq = Q_ @ P0r_inv
            Xg = pk[0] @ Dq[:3, :3].T + Dq[:3, 3]
            if float(self._part_sdf_np((Xg - t_p) @ R_p).min()) < 0.001:
                return False
            if fx_ and bool((self._fixed_sdf(Xg) < pk[1]).any()):
                return False
            return True

        def move_ok(A_, B_, pk, turn=True):
            d_ = float(np.linalg.norm(B_[:3, 3] - A_[:3, 3]))
            dR_ = Rot.from_matrix(B_[:3, :3] @ A_[:3, :3].T).as_rotvec() if turn else np.zeros(3)
            for a_ in np.linspace(0.0, 1.0, max(16, int(np.ceil(d_ / 0.01)) + 1)):
                Q_ = np.eye(4)
                Q_[:3, 3] = A_[:3, 3] + a_ * (B_[:3, 3] - A_[:3, 3])
                Q_[:3, :3] = Rot.from_rotvec(a_ * dR_).as_matrix() @ A_[:3, :3]
                if not pose_clear(Q_, pk):
                    return False
            return True

        def esc_ok(S_, pk):
            for s_ in np.arange(S0, S_ + 1e-06, 0.01):
                Qe = P0r.copy()
                Qe[:3, 3] = P0r[:3, 3] + s_ * v_s
                Qe[:3, :3] = R_of_s(s_) @ P0r[:3, :3]
                if not pose_clear(Qe, pk):
                    return False
            return True

        def Pe_at(S_):
            Pe_ = P0r.copy()
            Pe_[:3, 3] = P0r[:3, 3] + S_ * v_s
            Pe_[:3, :3] = R_of_s(S_) @ P0r[:3, :3]
            return Pe_

        open_used, way_ = (0, None)
        open_rej = []
        for io_, lev_o in enumerate(open_opts):
            pk_ = pack(lev_o)
            if io_ > 0:
                Pe0_ = P0r.copy()
                Pe0_[:3, 3] = P0r[:3, 3] + S0 * v_s
                if not all((pose_clear(Pe0_, pack(open_opts[i_])) for i_ in range(1, io_))):
                    open_rej.append(io_)
                    continue
            for S_ in np.arange(S0, 0.2501, 0.01):
                tr_tried += 1
                S_ = float(S_)
                if not esc_ok(S_, pk_):
                    break
                Pe_ = Pe_at(S_)
                if move_ok(Pe_, Pend, pk_):
                    transfer = dict(S=S_, P_end=Pend, Pe=Pe_, L1=S_, L2=float(np.linalg.norm(Pend[:3, 3] - Pe_[:3, 3])))
                    S = S_
                    open_used = io_
                    break
            if transfer is not None:
                break
        if transfer is None:
            best_ = None
            for io_ in [0, len(open_opts) - 1] if len(open_opts) > 1 else [0]:
                if io_ in open_rej:
                    continue
                pk_ = pack(open_opts[io_])
                for S_ in (S0, S0 + 0.05, S0 + 0.1):
                    S_ = float(min(S_, 0.25))
                    if not esc_ok(S_, pk_):
                        break
                    Pe_ = Pe_at(S_)
                    for d_ in (0.06, 0.12, 0.18):
                        for u_ in V:
                            W_ = Pe_.copy()
                            W_[:3, 3] = Pe_[:3, 3] + d_ * np.asarray(u_, float)
                            Lb_ = float(np.linalg.norm(Pend[:3, 3] - W_[:3, 3]))
                            tot_ = S_ + d_ + Lb_ + 0.03 * io_
                            if tot_ > 0.6 or (best_ is not None and tot_ >= best_['tot']):
                                continue
                            tr_tried += 1
                            if move_ok(Pe_, W_, pk_, turn=False) and move_ok(W_, Pend, pk_):
                                best_ = dict(tot=tot_, S=S_, Pe=Pe_, W=W_, La=d_, Lb=Lb_, io=io_, u=np.asarray(u_, float))
                if best_ is not None:
                    break
            if best_ is not None:
                transfer = dict(
                    S=best_['S'],
                    P_end=Pend,
                    Pe=best_['Pe'],
                    W=best_['W'],
                    L1=best_['S'],
                    L2=best_['La'] + best_['Lb'],
                    L2a=best_['La'],
                )
                S = best_['S']
                open_used = best_['io']
                way_ = dict(d_mm=round(best_['La'] * 1000.0), u=[round(float(x), 3) for x in best_['u']])
        morph_ = None
        if transfer is None and 'hand_pose_smplx' in self.call['b']:
            b_e = self.call['b']
            hm_e = np.asarray(self.ST._mano().m0['hands_mean'], float).reshape(15, 3)
            hm_e = hm_e if self.is_r else hm_e * [1.0, -1.0, -1.0]
            hbe_ = np.asarray(b_e['hand_pose_smplx'][min(f0 + K, len(b_e['hand_pose_smplx']) - 1)], float).reshape(15, 3) + hm_e

            def slerp_j(A_, B_, w_):
                RA_ = Rot.from_rotvec(np.asarray(A_, float).reshape(15, 3))
                RB_ = Rot.from_rotvec(np.asarray(B_, float).reshape(15, 3))
                return (Rot.from_rotvec(float(w_) * (RB_ * RA_.inv()).as_rotvec()) * RA_).as_rotvec()

            def m_at(a_):
                x_ = min(1.0, max(0.0, (a_ - 0.3) / 0.7))
                return x_ * x_ * (3.0 - 2.0 * x_)

            for io_m in range(len(open_opts)):
                if io_m in open_rej:
                    continue
                hp_o = np.asarray(
                    self._open_pose_digits(h0, hr, ho, {g: float(L[open_opts[io_m][g]]) for g in digits}), float
                ).reshape(15, 3)
                sets_ = [pack(open_opts[io_m])]
                tr_tried += 1
                if not esc_ok(S0, sets_[0]):
                    continue
                for m_ in (0.25, 0.5, 0.75, 1.0):
                    ev_m = tk.evaluate(
                        dict(global_orient=root0[0], hand_pose=slerp_j(hp_o, hbe_, m_).reshape(-1), transl=root0[1]),
                        part_pose=pose_p,
                    )
                    Xm_ = np.asarray(ev_m['mano_vertices_rigid'], float)[sub]
                    sets_.append((np.concatenate([Xm_[gidx[g]] for g in names]), sets_[0][1]))

                def move_ok_m(A_, B_, a0_, a1_, turn=True, sets_=sets_):
                    d_ = float(np.linalg.norm(B_[:3, 3] - A_[:3, 3]))
                    dR_ = Rot.from_matrix(B_[:3, :3] @ A_[:3, :3].T).as_rotvec() if turn else np.zeros(3)
                    for a_ in np.linspace(0.0, 1.0, max(16, int(np.ceil(d_ / 0.01)) + 1)):
                        Q_ = np.eye(4)
                        Q_[:3, 3] = A_[:3, 3] + a_ * (B_[:3, 3] - A_[:3, 3])
                        Q_[:3, :3] = Rot.from_rotvec(a_ * dR_).as_matrix() @ A_[:3, :3]
                        if not pose_clear(Q_, sets_[int(round(4 * m_at(a0_ + a_ * (a1_ - a0_))))]):
                            return False
                    return True

                for S_ in np.arange(S0, 0.2501, 0.01):
                    tr_tried += 1
                    S_ = float(S_)
                    if not esc_ok(S_, sets_[0]):
                        break
                    Pe_ = Pe_at(S_)
                    if move_ok_m(Pe_, Pend, 0.0, 1.0):
                        transfer = dict(S=S_, P_end=Pend, Pe=Pe_, L1=S_, L2=float(np.linalg.norm(Pend[:3, 3] - Pe_[:3, 3])))
                        S = S_
                        open_used = io_m
                        morph_ = 'straight'
                        break
                if transfer is None:
                    best_ = None
                    for S_ in (S0, S0 + 0.05, S0 + 0.1):
                        S_ = float(min(S_, 0.25))
                        if not esc_ok(S_, sets_[0]):
                            break
                        Pe_ = Pe_at(S_)
                        for d_ in (0.06, 0.12, 0.18):
                            for u_ in V:
                                W_ = Pe_.copy()
                                W_[:3, 3] = Pe_[:3, 3] + d_ * np.asarray(u_, float)
                                Lb_ = float(np.linalg.norm(Pend[:3, 3] - W_[:3, 3]))
                                tot_ = S_ + d_ + Lb_
                                if tot_ > 0.6 or (best_ is not None and tot_ >= best_['tot']):
                                    continue
                                tr_tried += 1
                                fa_ = d_ / max(d_ + Lb_, 1e-09)
                                if move_ok_m(Pe_, W_, 0.0, fa_, turn=False) and move_ok_m(W_, Pend, fa_, 1.0):
                                    best_ = dict(tot=tot_, S=S_, Pe=Pe_, W=W_, La=d_, Lb=Lb_, u=np.asarray(u_, float))
                        if best_ is not None:
                            break
                    if best_ is not None:
                        transfer = dict(
                            S=best_['S'],
                            P_end=Pend,
                            Pe=best_['Pe'],
                            W=best_['W'],
                            L1=best_['S'],
                            L2=best_['La'] + best_['Lb'],
                            L2a=best_['La'],
                        )
                        S = best_['S']
                        open_used = io_m
                        morph_ = 'waypoint'
                        way_ = dict(d_mm=round(best_['La'] * 1000.0), u=[round(float(x), 3) for x in best_['u']])
                if transfer is not None:
                    break
            if transfer is not None:
                transfer['h_be'] = hbe_
        if transfer is not None and open_used > 0:
            transfer['lev_open'] = {g: float(L[open_opts[open_used][g]]) for g in digits}
        Pb0_dep = Pb0 if getattr(self, '_cu_T_last', None) is None else np.asarray(self._cu_T_last, float) @ Pb0
        Pb0_dep = np.asarray(P0r, float).copy()
        plan = dict(
            P0r=P0r,
            P_body0=Pb0_dep,
            h0=h0,
            hr=hr,
            ho=ho,
            S0=float(S0),
            L_top=float(L[-1]),
            v=np.asarray(v_s, float),
            S=S,
            blend=blend_f,
            k_end=None,
            push=np.zeros(3),
            transfer=transfer,
            gripF=dict(gripF) if fx_ else None,
            lev=chosen['lev'],
            thr_base={g: min(grip[g], 0.0) - 0.0005 for g in names},
            s_rel=chosen['s_rel'],
            sep=False,
            grip_min={g: min(grip[g], 0.0) for g in names},
            desired=desired,
            K=K,
            s_plan=s_k,
            orient=None,
            info=dict(
                feasible=bool(feasible),
                v=[round(float(x), 3) for x in v_s],
                angle_to_body_deg=round(float(ang[i_b]), 1),
                s_rel_mm=round(chosen['s_rel'] * 1000.0),
                s_clear_mm=round(s_clear * 1000.0, 1),
                escape_mm=round(S * 1000.0, 1),
                blend=blend_f,
                rejoin=rejoin,
                transfer=None
                if transfer is None
                else dict(
                    S_mm=round(transfer['S'] * 1000.0, 1),
                    move_mm=round(transfer['L2'] * 1000.0, 1),
                    tried=tr_tried,
                    open_level=round(max(transfer['lev_open'].values()), 2) if transfer.get('lev_open') else None,
                    waypoint=way_,
                    morph=morph_,
                ),
                transfer_tried=tr_tried,
                open_rejected=open_rej or None,
                levels={g: [round(float(x), 2) for x in chosen['lev'][g]] for g in digits},
                desired=[round(float(x), 2) for x in desired],
                grip_depth_mm={g: round(grip[g] * 1000.0, 1) for g in names},
                grip_fixed_mm={g: round(gripF[g] * 1000.0, 1) for g in names} if fx_ else None,
                body_s_mm=[round(float(x) * 1000.0, 1) for x in s_k],
                u_body=None if u_body is None else [round(float(x), 3) for x in u_body],
                u_app_rev=None if u_app is None else [round(float(x), 3) for x in u_app],
                ladder=tried,
                least_violation_mm=None if feasible else round(chosen['slack'] * 1000.0, 2),
                family='open',
                family_info=fam_info,
                seconds=round(time.perf_counter() - t0, 1),
            ),
        )
        if self.verbose:
            print(f"release escape plan: {json.dumps(plan['info'])}", flush=True)
        return plan

    def _release_plan_grid(self, pose_p):
        """The field the release plan reads: the plan grid of the fixed parts (grid_fixed_plan.npz), or the
        simulation's grid; and the test for crossing the part's own mesh."""
        src = None
        if self.call.get('dir') and (Path(self.call['dir']) / 'grid_fixed_plan.npz').exists():
            src = Path(self.call['dir']) / 'grid_fixed_plan.npz'
        fld, I_f = (None, None)
        if src is None:
            print(f"release plan: no plan field ({self.call.get('dir')}): the simulation field alone", flush=True)
        else:
            z_ = np.load(src, allow_pickle=False)
            fld = (np.asarray(z_['grid_origin'], float), float(z_['grid_spacing']), np.asarray(z_['grid_values'], np.float32))
            if len(z_['mesh_F']):
                I_f = RayMeshIntersector(
                    trimesh.Trimesh(np.asarray(z_['mesh_V'], float), np.asarray(z_['mesh_F'], np.int64), process=False)
                )
        I_p = RayMeshIntersector(trimesh.Trimesh(np.asarray(self.PV, float), np.asarray(self.PF, np.int64), process=False))
        Rp_, tp_ = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))

        def past(I_, X, clear):
            B_, n_ = X.shape[:2]
            a_, b_ = (X[:, :-1][:, :, clear].reshape(-1, 3), X[:, 1:][:, :, clear].reshape(-1, 3))
            d = b_ - a_
            L = np.linalg.norm(d, axis=1)
            ok = L > 1e-07
            idx = np.flatnonzero(ok)
            cnt = np.zeros(len(a_), int)
            if len(idx):
                _, ray, loc = I_.intersects_id(a_[idx], d[idx] / L[idx, None], multiple_hits=True, return_locations=True)
                if len(ray):
                    s_ = np.linalg.norm(loc - a_[idx][ray], axis=1)
                    mk = s_ <= L[idx][ray]
                    ray, s_ = (ray[mk], s_[mk])
                    o_ = np.lexsort((s_, ray))
                    ray, s_ = (ray[o_], s_[o_])
                    nw = np.ones(len(ray), bool)
                    nw[1:] = (ray[1:] != ray[:-1]) | (s_[1:] - s_[:-1] > 0.0001)
                    np.add.at(cnt, idx[ray[nw]], 1)
            par = np.cumsum(cnt.reshape(B_, n_ - 1, -1), axis=1) % 2
            return par.sum(-1).max(-1) / max(int(clear.sum()), 1)

        def cross_fn(X, clear_f, clear_p):
            s_ = past(I_p, (X - tp_) @ Rp_, clear_p)
            return s_ if I_f is None else np.maximum(s_, past(I_f, X, clear_f))

        return (fld, cross_fn)

    def _plan_release_trajectory__base(self, tk, pose_p, E, P_now, ahead, reach=None):
        """The release planned as one trajectory (release_planner.ReleasePlanner) from the realised grip to
        the body's own motion: the geometry and fields, the join frame and the start candidates. Returns the hands, roots and palms per
        release frame, and the plan's record."""
        check_rounds = 4 if self.release_check else 0
        check_lift, last_check = (None, None)
        Rot, ST = (self.Rot, self.ST)
        t0 = time.perf_counter()
        f0 = self.m1 - 1
        Wt = np.asarray(self.Wt, float)
        nW = len(Wt)
        flong = min(self.m1 + int(self.release_frames) - 1, nW - 3)
        fmax = min(self.m1 + 24 - 1, flong)
        J0m = self.J0 if self.is_r else M_LEFT * self.J0
        Wb = {}
        for j_, Pa_ in enumerate(ahead or []):
            Wb[self.m1 + 1 + j_] = np.asarray(Pa_, float)
        fl_ = max(Wb) if Wb else f0

        def Wd(f):
            if f in Wb:
                return Wb[f]
            return Wb[fl_] @ np.linalg.inv(Wt[min(fl_, nW - 1)]) @ Wt[min(f, nW - 1)] if Wb and f > fl_ else Wt[min(f, nW - 1)]

        rr = [r_ for r_, o_ in self.rows][-3:]
        rr = [rr[0]] * (3 - len(rr)) + rr
        rootR = [Rot.from_rotvec(np.asarray(r_['pose']['global_orient'], float)).as_matrix() for r_ in rr]
        rootp = [np.asarray(r_['pose']['transl'], float) + J0m for r_ in rr]
        P0r = np.asarray(self.rows[-1][1]['palm_T_world_realized'], float)
        C_off = {'T': None}

        def body_root(f):
            W_ = Wd(f)
            if C_off['T'] is not None:
                B_ = W_ @ C_off['T']
                return (B_[:3, :3], B_[:3, 3])
            go_, tr_ = self._root_at(f, W_)
            return (Rot.from_rotvec(go_).as_matrix(), np.asarray(tr_, float) + J0m)

        b = self.call['b']
        hm_ = np.asarray(ST._mano().m0['hands_mean'], float).reshape(15, 3)
        hm_ = hm_ if self.is_r else hm_ * [1.0, -1.0, -1.0]
        h0 = np.asarray(self._release_fingers(), float).reshape(15, 3)
        h_pre = [np.asarray(r_['pose']['hand_pose'], float).reshape(15, 3) for r_ in rr[:2]]
        h_rel = np.asarray(self._relaxed_hand(tk), float).reshape(15, 3)

        def body_hand(f):
            if 'hand_pose_smplx' in b:
                return np.asarray(b['hand_pose_smplx'][min(f, len(b['hand_pose_smplx']) - 1)], float).reshape(15, 3) + hm_
            return h_rel

        grip_ = len(self.opposing) > 1
        rx_ = float(self.release_relax_deg)
        d_rel = float(
            np.degrees(
                np.sqrt(np.mean(np.sum((self.Rot.from_rotvec(h_rel) * self.Rot.from_rotvec(h0).inv()).as_rotvec() ** 2, axis=1)))
            )
        )
        h_goal = self._relax_pose(h0, h_rel, min(1.0, rx_ / max(d_rel, 1e-06))) if rx_ > 0 else h_rel

        def goal_hand(f):
            return h_goal if grip_ else body_hand(f)

        hr = ST.hand_regions()
        m = hr.model
        ns_ = m.n_skin
        sel = (hr.skin_kind == 1) & ~hr.wrist_cap[:ns_] | (hr.skin_kind == 3)
        nb2_ = m.node_bone[:ns_]
        rigj = np.where(nb2_ >= 0, m.bone_joint[np.maximum(nb2_, 0)], -1)
        bi_ = np.flatnonzero(m.node_kind == 2)
        Fm, lo, hi, _ = self._natural_frames()
        field = self.sdf_app
        if isinstance(field, tuple):
            field = ST._grid(field[0], field[1], field[2])
        q_ = (rootp[2][None] - np.asarray(pose_p[1], float)) @ np.asarray(pose_p[0], float)
        _, g_ = field.query(q_)
        n_out = np.asarray(pose_p[0], float) @ np.asarray(g_, float)[0]
        n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-09)
        names = ['thumb', 'index', 'middle', 'ring', 'little']
        dj = np.zeros(15, int)
        for i_, g in enumerate(names):
            for j_ in GROUPS[g]:
                dj[j_ - 1] = i_
        ms_, mb_ = (1.0, 2.0)
        ctx = dict(
            is_r=self.is_r,
            scale=self.scale,
            J=m.joints,
            parents=m.parents,
            Fm=Fm,
            lo=lo,
            hi=hi,
            K=2,
            skin_X=m.nodes[:ns_][sel],
            skin_W=m.node_weights[:ns_][sel],
            skin_rigid_joint=rigj[sel],
            skin_label=hr.skin_label[:ns_][sel],
            bone_X=m.nodes[bi_],
            bone_joint=m.bone_joint[m.node_bone[bi_]],
            part_field=field,
            fixed_field=self.fixed,
            n_out=n_out,
            digit_of_joint=dj,
            n_digits=5,
            band_hz=3.0,
            margin_skin_mm=ms_,
            margin_bone_mm=mb_,
            h_pre=h_pre,
            h0=h0,
            resolution_mm=float(self.fixed[1]) * 1000.0 if self.fixed is not None else 2.0,
            rate_v_mm=67.0,
            rate_a_mm=20.08888888888889,
            rate_w_deg=21.633333333333333,
        )
        ctx['fixed_field2'], ctx['cross_fn'] = self._release_plan_grid(pose_p)
        if self.release_check:
            ctx['want_cands'] = True
        pl = release_planner.ReleasePlanner(
            ctx,
            reach=reach,
            body_turn=self.release_body_turn,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            verbose=bool(self.verbose),
        )
        Vh = b['body_ik_hand_verts_world'] if 'body_ik_hand_verts_world' in b else None
        clear_mm = None
        f_valid = f0 + 1
        if Vh is not None and len(Vh) >= nW:
            Vd_ = np.stack(
                [
                    np.asarray(Vh[f], float) @ (Wd(f) @ np.linalg.inv(Wt[f]))[:3, :3].T + (Wd(f) @ np.linalg.inv(Wt[f]))[:3, 3]
                    for f in range(f0 + 1, nW)
                ]
            )
            clear_mm = pl.clearance(Vd_, pose_p)
            bad = np.flatnonzero(clear_mm < ms_)
            f_valid = f0 + 1 + int(bad.max()) + 1 if len(bad) else f0 + 1
        if Vh is not None and len(Vh) >= nW:
            f_fit = fmax
            Ra_, pa_ = body_root(f_fit)
            go_a = Rot.from_matrix(Ra_).as_rotvec()
            ev_a = tk.evaluate(
                dict(global_orient=go_a, hand_pose=body_hand(f_fit).reshape(-1), transl=pa_ - J0m), part_pose=pose_p
            )
            ix_p = self._digit_vertex_groups()['palm']
            A_ = np.asarray(ev_a['mano_vertices_rigid'], float)[ix_p]
            B_ = np.asarray(Vh[f_fit], float)[ix_p]
            ca_, cb_ = (A_.mean(0), B_.mean(0))
            U_, _, Vt_ = np.linalg.svd((A_ - ca_).T @ (B_ - cb_))
            Rk_ = Vt_.T @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(Vt_.T @ U_.T)))]) @ U_.T
            Hb_ = np.eye(4)
            Hb_[:3, :3] = Rk_ @ Ra_
            Hb_[:3, 3] = cb_ + Rk_ @ (pa_ - ca_)
            C_off['T'] = np.linalg.inv(Wt[min(f_fit, nW - 1)]) @ Hb_
            if grip_:
                rr_ = [body_root(f_) for f_ in range(f0 + 1, nW)]
                clear_mm = pl.clearance_at(np.stack([x_[0] for x_ in rr_]), np.stack([x_[1] for x_ in rr_]), h_goal, pose_p)
                bad = np.flatnonzero(clear_mm < ms_)
                f_valid = f0 + 1 + int(bad.max()) + 1 if len(bad) else f0 + 1
        f1, body_valid = (fmax, f_valid <= fmax)
        R0_, p0_ = (rootR[2], rootp[2])
        cands = sorted({int(round(x_)) for x_ in np.linspace(min(max(f_valid, f0 + 5), fmax), fmax, 4)})
        if f_valid > fmax:
            cands = sorted({min(int(f_valid), flong), min(int(f_valid) + 6, flong)})
        tries = []
        kept = None
        todo_ = list(cands)
        more_ = 4
        TRr = E.get('transfer')
        use_route = False
        way_ = (
            [np.asarray(TRr['Pe'], float)[:3, 3]] + ([np.asarray(TRr['W'], float)[:3, 3]] if TRr.get('W') is not None else [])
            if TRr is not None and TRr.get('Pe') is not None
            else None
        )
        while todo_:
            f1 = todo_.pop(0)
            K = max(f1 - f0, 5)
            f1 = f0 + K
            R1, p1 = body_root(f1)
            post = [body_root(f1 + 1), body_root(f1 + 2)]
            ctx.update(
                K=K,
                R_pre=rootR[:2],
                p_pre=rootp[:2],
                R0=R0_,
                p0=p0_,
                R1=R1,
                p1=p1,
                R_post=[x_[0] for x_ in post],
                p_post=[x_[1] for x_ in post],
                h1=goal_hand(f1),
                part_poses=[pose_p] * (K + 1),
            )
            ctx['R_body'] = [body_root(f0 + k_)[0] for k_ in range(K)] + [R1]
            pl.K = K
            Rb, Pb = pl.base_path()
            if getattr(pl, 'turn_info', None):
                print(f'release plan: {K} frames, turn {pl.turn_info}', flush=True)

            def offs(Rq, pq):
                return (
                    (np.asarray(pq, float) - Pb) * 1000.0,
                    np.degrees((Rot.from_matrix(np.asarray(Rq, float)) * Rot.from_matrix(Rb).inv()).as_rotvec()),
                )

            bodyR = np.stack([R0_] + [body_root(f0 + k)[0] for k in range(1, K)] + [R1])
            bodyP = np.stack([p0_] + [body_root(f0 + k)[1] for k in range(1, K)] + [p1])
            Tb, Rb_ = offs(bodyR, bodyP)
            x_ = np.arange(K + 1) / K
            Tn = (30.0 * np.sin(np.pi * x_**0.7) ** 2)[:, None] * n_out[None]
            Te = (float(E['S']) * 1000.0 * np.sin(np.pi * x_) ** 2)[:, None] * np.asarray(E['v'], float)[None]
            paths = [('direct', None, None), ('body', Tb, Rb_), ('normal', Tn, None), ('escape', Te, None)]
            app = [o_ for r_, o_ in self.rows if r_.get('approach')]
            if len(app) >= 4:
                pm0 = self.joint.pose(float(self.theta_presc[min(self.m0, len(self.theta_presc) - 1)]))
                T1_ = np.eye(4)
                T1_[:3, :3] = np.asarray(pose_p[0], float)
                T1_[:3, 3] = np.asarray(pose_p[1], float)
                T0_ = np.eye(4)
                T0_[:3, :3] = np.asarray(pm0[0], float)
                T0_[:3, 3] = np.asarray(pm0[1], float)
                G_ = T1_ @ np.linalg.inv(T0_)
                Pv = np.stack([(G_ @ np.asarray(o_['palm_T_world_realized'], float))[:3, 3] for o_ in reversed(app)])
                Pv = Pv - Pv[0] + P0r[:3, 3]
                u_ = np.linspace(0.0, 1.0, K + 1) * (len(Pv) - 1) * 0.6
                Pr = np.stack([np.interp(u_, np.arange(len(Pv)), Pv[:, d_]) for d_ in range(3)], 1) - P0r[:3, 3] + p0_
                w_ = (x_**3 * (10 - 15 * x_ + 6 * x_**2))[:, None]
                paths.append(('reverse', (1 - w_) * (Pr - p0_) * 1000.0 + (p0_ - Pb) * (1 - w_) * 1000.0, None))
            if use_route and way_:
                q_ = np.stack([p0_] + [p0_ + w_ - P0r[:3, 3] for w_ in way_] + [np.asarray(p1, float)])
                cum_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q_, axis=0), axis=1))]
                Pq_ = np.stack([np.interp(x_**3 * (10 - 15 * x_ + 6 * x_**2) * cum_[-1], cum_, q_[:, d_]) for d_ in range(3)], 1)
                paths.append(('route', (Pq_ - Pb) * 1000.0, None))
            ctx['inits'] = [
                (n_ + ('+late' if o_ == 'late' else ''), Ti, Ri, o_) for n_, Ti, Ri in paths for o_ in ('even', 'late')
            ]
            res = pl.plan_release(iters=800, budget_s=240.0)
            if self.release_check:
                try:
                    check_release_plan(
                        self,
                        res,
                        K,
                        f0,
                        f1,
                        bool(f1 < f_valid),
                        body_root,
                        goal_hand,
                        J0m,
                        pose_p,
                        tk,
                        lift=ctx.get('lift_mm') if int(ctx.get('lift_K', -1)) == K else None,
                    )
                except Exception as exc_check:
                    traceback.print_exc()
                    res['plan_check'] = dict(error=f'{type(exc_check).__name__}: {str(exc_check)[:200]}', ok=True, excess=0.0)
                last_check = res
            Pc_ = (
                np.concatenate([np.stack(rootp[:2]), np.asarray(res['root_p'], float), np.stack([x_[1] for x_ in post])]) * 1000.0
            )
            Rc_ = Rot.from_matrix(
                np.concatenate([np.stack(rootR[:2]), np.asarray(res['root_R'], float), np.stack([x_[0] for x_ in post])])
            )
            a_pk = float(np.linalg.norm(np.diff(Pc_, 2, axis=0), axis=1).max()) * 0.9
            o_pk = float(np.degrees((Rc_[1:] * Rc_[:-1].inv()).magnitude()).max()) * 30.0
            tl_ = [body_root(f_) for f_ in range(f1 + 1, max(fmax, f1) + 3)]
            mw_ = pl.window_motion(
                res, [x_[0] for x_ in tl_], [x_[1] for x_ in tl_], [goal_hand(f_) for f_ in range(f1 + 1, max(fmax, f1) + 3)]
            )
            over_ = bool(res['rate_ratio'] > 1.05)
            late_ = bool(f1 < f_valid)
            key_ = (
                (1000000.0 if bool(res['unclear']) or late_ else 0.0) + float((res.get('plan_check') or {}).get('excess', 0.0))
                if self.release_check
                else bool(res['unclear']) or late_,
                over_,
                float(res['rate_ratio']) if over_ else 0.0,
                int(res['units'][res['chosen']]),
                mw_,
            )
            tries.append(
                (
                    int(K),
                    key_[3],
                    round(mw_),
                    round(a_pk, 1),
                    round(o_pk),
                    res['rate_ratio'],
                    bool(res['unclear']),
                    res['cross_share'],
                )
            )
            if kept is None or key_ < kept[0]:
                kept = (key_, res, K, f1, post, a_pk, o_pk)
            if not todo_ and (kept[0][0] or kept[0][1]) and (more_ > 0):
                K_top = max((t_[0] for t_ in tries))
                if kept[0][0] and way_ and (not use_route):
                    use_route = True
                    more_ -= 1
                    todo_.append(
                        min(
                            max(
                                f0 + int(math.ceil((float(TRr['L1']) + float(TRr['L2'])) * 1000.0 / 21.688888888888886)),
                                int(f_valid),
                                f0 + 5,
                            ),
                            flong,
                        )
                    )
                elif f0 + K_top < flong:
                    more_ -= 1
                    todo_.append(
                        min(
                            max(
                                f0 + int(math.ceil(kept[2] * max(kept[1]['rate_ratio'], 1.0) * 1.1)),
                                f0 + K_top + (6 if kept[0][1] and (not kept[0][0]) else 10),
                            ),
                            flong,
                        )
                    )
            if not todo_ and kept[0][0] and kept[0][1] and (ctx.get('fixed_field2') is not None):
                ctx['fixed_field2'] = None
                todo_.append(kept[3])
            if (
                self.release_check
                and (not todo_)
                and kept[0][0]
                and (kept[0][0] < 1000000.0)
                and (check_rounds > 0)
                and (not (kept[1].get('plan_check') or {}).get('ok', True))
            ):
                _src_ = (
                    last_check
                    if last_check is not None and int((last_check.get('plan_check') or {}).get('K', -1)) == int(kept[2])
                    else kept[1]
                )
                check_lift, _n_ = lift_after_check(
                    _src_, int(kept[2]), f0, check_lift if int(ctx.get('lift_K', -1)) == int(kept[2]) else None
                )
                if _n_ > 0:
                    ctx['lift_mm'], ctx['lift_K'] = (check_lift, int(kept[2]))
                    check_rounds -= 1
                    todo_.append(kept[3])
        no_plan_ = bool(kept[0][0] or kept[0][1])
        why_ = [
            w_
            for w_, c_ in (('unclear', bool(kept[1]['unclear'])), ('body', bool(kept[3] < f_valid)), ('rate', bool(kept[0][1])))
            if c_
        ]
        _, res, K, f1, post, a_pk, o_pk = kept
        if self.release_check and (not (kept[1].get('plan_check') or {}).get('ok', True)):
            why_ = list(why_) + ['tracker']
        ctx.update(K=K, part_poses=[pose_p] * (K + 1))
        pl.K = K
        in_range = bool(a_pk <= 18.08 and o_pk <= 649.0)
        S_, B_ = pl.exact_links(res['hand_pose'], res['root_R'], res['root_p'])
        hp, root, palms = ({}, {}, {})
        E_l = np.linalg.inv(self._palm_of_root(res['root_R'][K], res['root_p'][K])) @ Wd(f1)
        rvE, tE = (Rot.from_matrix(E_l[:3, :3]).as_rotvec(), E_l[:3, 3])
        for k in range(1, K + 1):
            f = f0 + k
            Rp_, pp_ = (np.asarray(res['root_R'][k], float), np.asarray(res['root_p'][k], float))
            w_ = float(approach_planner._smoothstep(k / K))
            Ek = np.eye(4)
            Ek[:3, :3] = Rot.from_rotvec(w_ * rvE).as_matrix()
            Ek[:3, 3] = w_ * tE
            palms[f] = self._palm_of_root(Rp_, pp_) @ Ek
            hp[f] = np.asarray(res['hand_pose'][k], float).reshape(15, 3)
            root[f] = (Rot.from_matrix(Rp_).as_rotvec(), pp_ - J0m)
        for f in range(f1 + 1, self.m1 + int(self.release_frames)):
            Rj_, pj_ = body_root(f)
            palms[f] = Wd(f).copy()
            hp[f] = goal_hand(f)
            root[f] = (Rot.from_matrix(Rj_).as_rotvec(), np.asarray(pj_, float) - J0m)
        P_ = np.concatenate([np.stack(rootp[:2]), np.asarray(res['root_p'], float), np.stack([x_[1] for x_ in post])]) * 1000.0
        acc_ = np.linalg.norm(np.diff(P_, 2, axis=0), axis=1)
        Rs_ = Rot.from_matrix(
            np.concatenate([np.stack(rootR[:2]), np.asarray(res['root_R'], float), np.stack([x_[0] for x_ in post])])
        )
        om_ = np.degrees((Rs_[1:] * Rs_[:-1].inv()).magnitude())
        info = dict(
            no_plan=no_plan_,
            no_plan_why=why_,
            cross_share=res['cross_share'],
            plan_grid=ctx.get('fixed_field2') is not None,
            rate_ratio=float(res['rate_ratio']),
            tries=tries,
            peak_acc=round(a_pk, 1),
            peak_turn_dps=round(o_pk),
            human_range=in_range,
            K=int(K),
            join=int(f1 - self.m1),
            f_valid=int(f_valid - self.m1),
            body_valid=bool(body_valid),
            body_clear_at_join_mm=None if clear_mm is None else round(float(clear_mm[f1 - f0 - 1]), 1),
            chosen=res['chosen'],
            viol_mm=res['viol_mm'],
            motion=res['motion'],
            n_basis=res['n_basis'],
            iters=res['iters'],
            seconds=res['seconds'],
            total_seconds=round(time.perf_counter() - t0, 1),
            acc_max_mm=round(float(acc_.max()), 2),
            turn_max_deg=round(float(om_.max()), 1),
            min_skin_mm=[round(float(S_[k].min()), 2) for k in range(K + 1)],
            min_bone_mm=[round(float(B_[k].min()), 2) for k in range(K + 1)],
            residual_mm=round(float(res['viol_mm'][res['chosen']]), 2),
            residual_part_mm=round(float(res['viol_part_mm'][res['chosen']]), 2),
            residual_fixed_mm=round(float(res['viol_fixed_mm'][res['chosen']]), 2),
            units=int(res['units'][res['chosen']]),
            viol_part_mm=res['viol_part_mm'],
            viol_fixed_mm=res['viol_fixed_mm'],
            units_all=res['units'],
        )
        if self.release_check:
            info['plan_check'] = release_check_info(res, 4 - check_rounds)
        print(f"release plan: {json.dumps({k_: v_ for k_, v_ in info.items() if k_ not in ('motion',)})}", flush=True)
        return dict(hp=hp, root=root, palms=palms, info=info, f_end=max(int(fmax), int(f1)))

    def _planned_release_step(self, f, P, tk, pose_p, theta, E, first, tic, k):
        """A release frame on the plan: the planned hand evaluated with the contact law."""
        Rot, is_r, J0 = (self.Rot, self.is_r, self.J0)
        TP = self.rel_tp
        go_f, tr_f = TP['root'][f]
        hp = TP['hp'][f]
        Pp = np.asarray(TP['palms'][f], float)
        R_p, t_p = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
        ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
        Xr = np.asarray(ev['mano_vertices_rigid'], float)
        gv = self._digit_vertex_groups()
        d_ = self._part_sdf_np((Xr - t_p) @ R_p)
        dg = {g: float(d_[ix].min()) for g, ix in gv.items() if len(ix)}
        fx_min = float(self._fixed_sdf(Xr).min()) if self.fixed is not None else None
        bad = [g for g, x_ in dg.items() if x_ < -0.001]
        sp = dict(global_orient=np.asarray(go_f, float), hand_pose=hp.reshape(-1), transl=np.asarray(tr_f, float))
        if self.release_part == 'free':
            self._release_part_moment(tk, ev)
        E['Pp_prev'] = Pp.copy()
        E['P_body_prev'] = np.asarray(P, float).copy()
        self.hp_cur = sp['hand_pose']
        self.delta = np.zeros(6)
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
        qd = np.degrees if self.joint.kind == 'revolute' else lambda q_: 1000.0 * q_
        th_p = float(self.theta_presc[min(f, len(self.theta_presc) - 1)])
        off_t = Pp[:3, 3] - np.asarray(P, float)[:3, 3]
        off_r = Rot.from_matrix(Pp[:3, :3] @ np.asarray(P, float)[:3, :3].T).as_rotvec()
        esc = dict(
            s_mm=round(float(np.linalg.norm(Pp[:3, 3] - np.asarray(E['P0r'], float)[:3, 3])) * 1000.0, 1),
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
            tp=True,
            **{'plan': dict(E['info'], tp=TP['info'])} if first else {},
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
            release_end=bool(f >= TP['f_end']),
            pose=dict(
                global_orient=sp['global_orient'].tolist(), hand_pose=sp['hand_pose'].tolist(), transl=sp['transl'].tolist()
            ),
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
        self.rows.append((row, out_f))
        self.last_f = f
        if self.verbose:
            print(
                f"f {f} (release {k}, plan): {esc['s_mm']} mm from the grip, {esc['body_mm']} from the body, part depth min {min(dg.values()) * 1000.0:.1f} mm, fixed min {esc['fixed_min_mm']} mm, unresolved {bad} | {row['seconds']:.1f} s",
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
            side_normal_n=[0.0] * len(self.opposing),
            flags=flags,
            drive=0.0,
            need=0.0,
            residual=0.0,
            wrist=None,
            row=row,
        )
        out.update(out_f)
        return out

    def _release_step_escape__base(self, f, palm_T_world=None, palm_ahead_T_world=None):
        """A release frame on the release plan, or on the escape: the palm along the escape direction at
        the body's pace, then back to the body; each digit at its planned level. A group deeper than its allowance moves the root out."""
        ST, Rot = (self.ST, self.Rot)
        tic = time.perf_counter()
        is_r, J0, mu = (self.is_r, self.J0, self.mu)
        k = f - self.m1
        P = np.asarray(self.Wt[min(f, len(self.Wt) - 1)] if palm_T_world is None else palm_T_world, float)
        theta = self._release_part_advance()
        pose_p = self.joint.pose(theta)
        R_p, t_p = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
        tk = ST.Tracker(sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu)
        first = self.rel_esc is None
        if first:
            self.rel_esc = self._plan_release_escape(tk, pose_p)
            self.rel_tp = None
            self.rel_tp = self._plan_release_trajectory(tk, pose_p, self.rel_esc, P, palm_ahead_T_world)
        E = self.rel_esc
        if getattr(self, 'rel_tp', None) is not None and f in self.rel_tp['hp']:
            return self._planned_release_step(f, P, tk, pose_p, theta, E, first, tic, k)
        prev_ = E.get('Pp_prev')
        prev_ = E['P0r'] if prev_ is None else prev_
        if E.get('arc_f') != f:
            E['arc_body'] = float(E.get('arc_body', 0.0)) + float(np.linalg.norm(P[:3, 3] - np.asarray(prev_, float)[:3, 3]))
            E['arc_f'] = f
        sb = float(E['arc_body'])
        if E.get('s_plan') is not None:
            sb = max(sb, float(E['s_plan'][min(k, E['K'] - 1)]))
        TR = E.get('transfer')
        if TR is not None:
            x_ = min(1.0, (k + 1) / float(max(E['K'], 1)))
            arc = x_**3 * (10.0 - 15.0 * x_ + 6.0 * x_ * x_) * (TR['L1'] + TR['L2'])
            arc = max(arc, min(sb, TR['L1']))
            arc = max(arc, min(sb, TR['L1'] + TR['L2']))
            if TR.get('lev_open'):
                if E.get('k_open') is None:
                    arc = min(arc, TR['L1'])
                else:
                    n2_ = max(int(E['K']) - int(E['k_open']), 6)
                    x2_ = min(1.0, (k - int(E['k_open']) + 1) / float(n2_))
                    arc = TR['L1'] + x2_**3 * (10.0 - 15.0 * x2_ + 6.0 * x2_ * x2_) * TR['L2']
            s = min(arc, TR['L1'])
            if E['k_end'] is None and arc > TR['L1'] + 1e-09:
                E['k_end'] = k
        else:
            s = min(sb, E['S'])
        if TR is None and E['k_end'] is None and (s >= E['S'] - 1e-09):
            E['k_end'] = k
            Pe = E['P0r'].copy()
            Pe[:3, 3] = E['P0r'][:3, 3] + E['S'] * E['v']
            Pe[:3, :3] = self._esc_R(E, E['S']) @ E['P0r'][:3, :3]
            E['dt_end'] = Pe[:3, 3] - P[:3, 3]
            E['dR_end'] = Rot.from_matrix(Pe[:3, :3] @ P[:3, :3].T).as_rotvec()
        kk = min(k, E['K'] - 1)
        sp_ = E.get('s_plan')
        k_eff = kk
        if sp_ is not None and E['k_end'] is None:
            k_eff = 0
            for k2 in range(kk + 1):
                if float(sp_[k2]) <= s + 0.0005:
                    k_eff = k2
        lev = {g: float(v_[k_eff]) for g, v_ in E['lev'].items()}
        if k >= E['K']:
            lev = {g: max(x_, float(E['desired'][-1])) for g, x_ in lev.items()}
        lo_ = TR.get('lev_open') if TR is not None else None
        tgt_ = dict(lev)
        if lo_ and s >= float(E.get('S0', E['S'])) - 1e-09:
            tgt_ = {g: max(x_, float(lo_.get(g, x_))) for g, x_ in tgt_.items()}
        bst_ = float(E.get('boost', 0.0))
        if bst_ > 0:
            tgt_ = {g: min(x_ + bst_, max(x_, float(E.get('L_top', 1.0)))) for g, x_ in tgt_.items()}
        prev_ = E.get('lev_prev') or lev
        lev = {g: max(float(lev[g]), min(float(tgt_[g]), float(prev_.get(g, lev[g])) + 0.25)) for g in lev}
        if E.get('lev_floor'):
            lev = {g: max(float(x_), float(E['lev_floor'].get(g, 0.0))) for g, x_ in lev.items()}
        E['lev_prev'] = dict(lev)
        if (
            lo_
            and E.get('k_open') is None
            and (s >= float(E.get('S0', E['S'])) - 1e-09)
            and all((lev[g] >= float(lo_[g]) - 1e-06 for g in lo_ if g in lev))
        ):
            E['k_open'] = k + 1
        hp = self._open_pose_digits(E['h0'], E['hr'], E.get('ho'), lev)
        groups_v = self._digit_vertex_groups()

        def group_depths(ev_):
            Xr = np.asarray(ev_['mano_vertices_rigid'], float)
            d_ = self._part_sdf_np((Xr - t_p) @ R_p)
            return {g: float(d_[ix].min()) for g, ix in groups_v.items() if len(ix)}

        def blended(bb):
            Q = np.eye(4)
            Q[:3, :3] = Rot.from_rotvec((1.0 - bb) * E['dR_end']).as_matrix() @ P[:3, :3]
            Q[:3, 3] = P[:3, 3] + (1.0 - bb) * E['dt_end']
            return Q

        Pp = np.eye(4)
        held = False
        if E['k_end'] is None:
            Pp[:3, :3] = self._esc_R(E, s) @ E['P0r'][:3, :3]
            Pp[:3, 3] = E['P0r'][:3, 3] + s * E['v']
            b = 0.0
        else:
            b_prev = float(E.get('b_prev', 0.0))
            b = min(1.0, (k - E['k_end'] + 1) / max(int(E['blend']), 1))
            b = b * b * (3.0 - 2.0 * b)
            b = min(max(b, b_prev), b_prev + 0.3)

            def clear_at(bb):
                Q = blended(bb)
                Q[:3, 3] = Q[:3, 3] + E['push'] * 0.85
                go_q, tr_q = self._root_at(f, Q)
                ev_q = tk.evaluate(dict(global_orient=go_q, hand_pose=hp.reshape(-1), transl=tr_q), part_pose=pose_p)
                return min(group_depths(ev_q).values()) >= 0.001

            E['b_prev'] = b
            if TR is not None and TR.get('W') is not None:
                b = min(1.0, (arc - TR['L1']) / max(TR['L2'], 1e-09))
                d_ = b * TR['L2']
                La_ = float(TR['L2a'])
                Lb_ = max(float(TR['L2']) - La_, 1e-09)
                Q = np.eye(4)
                if d_ <= La_:
                    a_ = d_ / max(La_, 1e-09)
                    Q[:3, 3] = TR['Pe'][:3, 3] + a_ * (TR['W'][:3, 3] - TR['Pe'][:3, 3])
                    Q[:3, :3] = TR['Pe'][:3, :3]
                else:
                    a_ = min(1.0, (d_ - La_) / Lb_)
                    Q[:3, 3] = TR['W'][:3, 3] + a_ * (TR['P_end'][:3, 3] - TR['W'][:3, 3])
                    Q[:3, :3] = (
                        Rot.from_rotvec(a_ * Rot.from_matrix(TR['P_end'][:3, :3] @ TR['W'][:3, :3].T).as_rotvec()).as_matrix()
                        @ TR['W'][:3, :3]
                    )
            elif TR is not None:
                b = min(1.0, (arc - TR['L1']) / max(TR['L2'], 1e-09))
                Q = np.eye(4)
                Q[:3, 3] = TR['Pe'][:3, 3] + b * (TR['P_end'][:3, 3] - TR['Pe'][:3, 3])
                Q[:3, :3] = (
                    Rot.from_rotvec(b * Rot.from_matrix(TR['P_end'][:3, :3] @ TR['Pe'][:3, :3].T).as_rotvec()).as_matrix()
                    @ TR['Pe'][:3, :3]
                )
            else:
                Q = blended(b)
            if TR is not None and TR.get('h_be') is not None:
                xm_ = min(1.0, max(0.0, (b - 0.3) / 0.7))
                xm_ = xm_ * xm_ * (3.0 - 2.0 * xm_)
                if xm_ > 0:
                    RA_ = Rot.from_rotvec(np.asarray(hp, float).reshape(15, 3))
                    RB_ = Rot.from_rotvec(np.asarray(TR['h_be'], float).reshape(15, 3))
                    hp = (Rot.from_rotvec(xm_ * (RB_ * RA_.inv()).as_rotvec()) * RA_).as_rotvec().reshape(np.asarray(hp).shape)
                    E['morph_w'] = round(float(xm_), 3)
            Pprev = E.get('Pp_prev')
            Pprev = Q.copy() if Pprev is None else np.asarray(Pprev, float)
            Pbp = E.get('P_body_prev')
            step_b = 0.0 if Pbp is None else float(np.linalg.norm(P[:3, 3] - np.asarray(Pbp, float)[:3, 3]))
            step_max = step_b + 0.01 if TR is None else 1000000000.0

            def lerp_pose(A_, B_, a_):
                X_ = np.eye(4)
                X_[:3, 3] = A_[:3, 3] + a_ * (B_[:3, 3] - A_[:3, 3])
                X_[:3, :3] = Rot.from_rotvec(a_ * Rot.from_matrix(B_[:3, :3] @ A_[:3, :3].T).as_rotvec()).as_matrix() @ A_[:3, :3]
                return X_

            if TR is not None:
                k0_ = int(E['K']) - 6
                if k >= k0_:
                    wb_ = min(1.0, (k - k0_ + 1) / 6.0)
                    wb_ = wb_ * wb_ * (3.0 - 2.0 * wb_)
                    Q = lerp_pose(Q, P, wb_)
                    E['handback_w'] = round(float(wb_), 3)
            dq_ = float(np.linalg.norm(Q[:3, 3] - Pprev[:3, 3]))
            Qlim = Q if dq_ <= step_max else lerp_pose(Pprev, Q, step_max / dq_)
            gF_ = E.get('gripF')

            def clear_pose(X_):
                go_q, tr_q = self._root_at(f, X_)
                ev_q = tk.evaluate(dict(global_orient=go_q, hand_pose=hp.reshape(-1), transl=tr_q), part_pose=pose_p)
                ok_ = min(group_depths(ev_q).values()) >= 0.001
                if ok_ and gF_ is not None and (self.fixed is not None):
                    Xr_ = np.asarray(ev_q['mano_vertices_rigid'], float)
                    for g_, ix_ in groups_v.items():
                        if (
                            len(ix_)
                            and g_ in gF_
                            and (float(self._fixed_sdf(Xr_[ix_]).min()) < min(float(gF_[g_]) - 0.0005, 0.001))
                        ):
                            ok_ = False
                            break
                return (ok_, ev_q)

            ok_q, ev_lim = clear_pose(Qlim)
            if ok_q:
                Pp = Qlim
            else:
                held = True
                lo_, hi_ = (0.0, 1.0)
                for _ in range(6):
                    mid_ = 0.5 * (lo_ + hi_)
                    if clear_pose(lerp_pose(Pprev, Qlim, mid_))[0]:
                        lo_ = mid_
                    else:
                        hi_ = mid_
                X0 = lerp_pose(Pprev, Qlim, lo_)
                ok0, ev0 = clear_pose(X0)
                if not ok0:
                    X0 = Pprev.copy()
                    ev0 = None
                r_ = Qlim[:3, 3] - X0[:3, 3]
                n_ = None
                if ev0 is not None:
                    n_ = self._away_from_part(ev0['mano_vertices_rigid'], pose_p)
                if n_ is not None and np.linalg.norm(r_) > 1e-05:
                    n_ = np.asarray(n_, float) / max(float(np.linalg.norm(n_)), 1e-09)
                    r_ = r_ - min(0.0, float(r_ @ n_)) * n_
                    X1 = X0.copy()
                    X1[:3, :3] = Qlim[:3, :3]
                    X1[:3, 3] = X0[:3, 3] + r_
                    if not clear_pose(X1)[0]:
                        X1[:3, :3] = X0[:3, :3]
                        lo2_, hi2_ = (0.0, 1.0)
                        for _ in range(4):
                            mid_ = 0.5 * (lo2_ + hi2_)
                            X1[:3, 3] = X0[:3, 3] + mid_ * r_
                            if clear_pose(X1)[0]:
                                lo2_ = mid_
                            else:
                                hi2_ = mid_
                        X1[:3, 3] = X0[:3, 3] + lo2_ * r_
                    X0 = X1
                Pp = X0
            E['push'] = np.zeros(3)
            if held and TR is None and (not E.get('boost_blocked')) and (float(E.get('boost', 0.0)) < 2.0):
                lv2_ = {g: min(x_ + 0.25, max(x_, float(E.get('L_top', 1.0)))) for g, x_ in lev.items()}
                hp2_ = self._open_pose_digits(E['h0'], E['hr'], E.get('ho'), lv2_)
                go2_, tr2_ = self._root_at(f, Pp)
                ev2_ = tk.evaluate(dict(global_orient=go2_, hand_pose=hp2_.reshape(-1), transl=tr2_), part_pose=pose_p)
                ok2_ = min(group_depths(ev2_).values()) >= 0.001
                if ok2_ and self.fixed is not None:
                    ok2_ = float(np.min(self._fixed_sdf(np.asarray(ev2_['mano_vertices_rigid'], float)))) >= 0.0
                if ok2_:
                    E['boost'] = float(E.get('boost', 0.0)) + 0.25
                else:
                    E['boost_blocked'] = True
        E['push'] = E['push'] * 0.85
        Pp[:3, 3] = Pp[:3, 3] + E['push']

        def allowance(g):
            base = E['thr_base'].get(g, -0.0005)
            if E.get('sep') and s < E['s_rel']:
                base = float(E['grip_min'].get(g, 0.0)) * max(0.0, 1.0 - s / max(float(E['s_rel']), 1e-06)) - 0.0005
            return base if s < E['s_rel'] else 0.0 if s < E['s_rel'] + 0.006 else 0.001

        go_f, tr_f = self._root_at(f, Pp)
        ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
        dg = group_depths(ev)
        bad = [g for g, d_ in dg.items() if d_ < allowance(g) - 0.0005]
        passes, pushed_mm = (1, 0.0)
        n_push = int(np.ceil(self.release_push_cap_mm - 1e-09))
        for it in range(n_push):
            if not bad:
                break
            grp_ = ev['groups']
            fv = np.sum([np.asarray((grp_.get(g) or {}).get('force_vec', [0.0, 0.0, 0.0]), float) for g in bad], axis=0)
            fs_ = sum((float(np.linalg.norm((grp_.get(g) or {}).get('force_vec', [0.0, 0.0, 0.0]))) for g in bad))
            if np.linalg.norm(fv) < 0.5 * max(fs_, 1e-06) or np.linalg.norm(fv) < 0.001:
                aw_ = self._away_from_part(ev['mano_vertices_rigid'], pose_p)
                if aw_ is not None:
                    fv = aw_
            if np.linalg.norm(fv) < 1e-09:
                break
            st_ = 0.001 * fv / np.linalg.norm(fv)
            Pp[:3, 3] = Pp[:3, 3] + st_
            E['push'] = E['push'] + st_
            pushed_mm += 1.0
            go_f, tr_f = self._root_at(f, Pp)
            ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
            passes += 1
            dg = group_depths(ev)
            bad = [g for g, d_ in dg.items() if d_ < allowance(g) - 0.0005]
        yi_rel = None
        if self._over_caps(ev):
            hp_y_, yi_rel, lev_y_ = self._yield_family(tk, go_f, tr_f, E, lev, pose_p, ev)
            if lev_y_:
                fl_ = E.setdefault('lev_floor', {})
                for g_, x_ in lev_y_.items():
                    fl_[g_] = max(float(fl_.get(g_, 0.0)), float(x_))
                    lev[g_] = max(float(lev[g_]), float(x_))
                E['lev_prev'] = dict(lev)
            if yi_rel is not None and yi_rel.get('changed'):
                hp = np.asarray(hp_y_, float).reshape(np.asarray(hp).shape)
                ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
                yi_rel['after'] = {
                    g_: round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1) for g_ in yi_rel['groups']
                }
                dg = group_depths(ev)
                bad = [g for g, d_ in dg.items() if d_ < allowance(g) - 0.0005]
        elif self._over_caps(ev):
            hp_y_, yi_rel = self._yield_fingers(tk, go_f, tr_f, np.asarray(hp, float).reshape(-1), pose_p, ev)
            if yi_rel is not None and yi_rel.get('changed'):
                hp = np.asarray(hp_y_, float).reshape(np.asarray(hp).shape)
                ev = tk.evaluate(dict(global_orient=go_f, hand_pose=hp.reshape(-1), transl=tr_f), part_pose=pose_p)
                yi_rel['after'] = {
                    g_: round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1) for g_ in yi_rel['groups']
                }
                dg = group_depths(ev)
                bad = [g for g, d_ in dg.items() if d_ < allowance(g) - 0.0005]
        if self._over_caps(ev):
            v_r, ev_r, ri_r = self._yield_root(tk, go_f, tr_f, np.asarray(hp, float).reshape(-1), pose_p, ev, max_mm=5.0, iters=5)
            if v_r is not None:
                tr_f = np.asarray(tr_f, float) + v_r
                Pp[:3, 3] = Pp[:3, 3] + v_r
                E['push'] = E['push'] + v_r
                ev = ev_r
                dg = group_depths(ev)
                bad = [g for g, d_ in dg.items() if d_ < allowance(g) - 0.0005]
            yi_rel = dict(
                yi_rel or {},
                root=dict(
                    ri_r,
                    moved_mm=None if v_r is None else round(float(np.linalg.norm(v_r)) * 1000.0, 2),
                    after={
                        g_: round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1) for g_ in ri_r.get('over') or []
                    },
                ),
            )
        sp = dict(global_orient=np.asarray(go_f, float), hand_pose=hp.reshape(-1), transl=np.asarray(tr_f, float))
        if self.release_part == 'free':
            self._release_part_moment(tk, ev)
        E['Pp_prev'] = Pp.copy()
        E['P_body_prev'] = P.copy()
        self.hp_cur = sp['hand_pose']
        self.delta = np.zeros(6)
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
        qd = np.degrees if self.joint.kind == 'revolute' else lambda q_: 1000.0 * q_
        th_p = float(self.theta_presc[min(f, len(self.theta_presc) - 1)])
        off_t = Pp[:3, 3] - P[:3, 3]
        off_r = Rot.from_matrix(Pp[:3, :3] @ P[:3, :3].T).as_rotvec()
        mean_lev = float(np.mean(list(lev.values()))) if lev else 0.0
        esc = dict(
            s_mm=round(s * 1000.0, 1),
            body_mm=round(sb * 1000.0, 1),
            k_eff=int(k_eff),
            lev={g: round(x_, 2) for g, x_ in lev.items()},
            relax=round(mean_lev, 3),
            blend=round(float(b), 3),
            blend_held=bool(held),
            depth_mm={g: round(d_ * 1000.0, 1) for g, d_ in dg.items()},
            boost=round(float(E.get('boost', 0.0)), 2),
            k_open=E.get('k_open'),
            handback_w=E.get('handback_w'),
            morph_w=E.get('morph_w'),
            **{'yield': yi_rel} if yi_rel is not None else {},
            **{'plan': E['info']} if first else {},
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
            release_passes=passes,
            release_pushed_mm=pushed_mm,
            release_unresolved=list(bad),
            release_open_w=round(mean_lev, 3),
            release_relax_held=False,
            release_escape=esc,
            pose=dict(
                global_orient=sp['global_orient'].tolist(), hand_pose=sp['hand_pose'].tolist(), transl=sp['transl'].tolist()
            ),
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
        self.rows.append((row, out_f))
        self.last_f = f
        if self.verbose:
            print(
                f"f {f} (release {k}, escape): s {esc['s_mm']} / body {esc['body_mm']} mm, relax {esc['relax']}, blend {esc['blend']}, pushed {pushed_mm:.1f} mm, unresolved {bad}, penetration {row['penetration_mm']:.2f} mm | {row['seconds']:.1f} s",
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
            side_normal_n=[0.0] * len(self.opposing),
            flags=flags,
            drive=0.0,
            need=0.0,
            residual=0.0,
            wrist=None,
            row=row,
        )
        out.update(out_f)
        return out

    def _away_from_part(self, X, pose_p, near_mm=2.0):
        """The direction away from the part where the points X are nearest to it (its field's gradient)."""
        if isinstance(self.sdf, _FieldMin):
            R_, t_ = (np.eye(3), np.zeros(3)) if pose_p is None else (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
            d, g = self.sdf.query((np.asarray(X, float) - t_) @ R_)
            sel = d <= d.min() + near_mm * 0.001
            g = g[sel].mean(0)
            n_ = np.linalg.norm(g)
            return None if n_ < 1e-12 else R_ @ (g / n_)
        org, sp_, vals = self.sdf
        org, vals, sp_ = (np.asarray(org, float), np.asarray(vals, float), float(sp_))
        R_, t_ = (np.eye(3), np.zeros(3)) if pose_p is None else (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
        Q = (np.asarray(X, float) - t_) @ R_
        u = (Q - org) / sp_
        top = np.array(vals.shape) - 1
        inb = ((u >= 1) & (u <= top - 1)).all(1)
        if not inb.any():
            return None
        u, Q = (u[inb], Q[inb])
        d = map_coordinates(vals, u.T, order=1, mode='nearest')
        sel = d <= d.min() + near_mm * 0.001
        g = np.zeros(3)
        for k in range(3):
            e_ = np.zeros(3)
            e_[k] = 1.0
            g[k] = float(
                (
                    map_coordinates(vals, (u[sel] + e_).T, order=1, mode='nearest')
                    - map_coordinates(vals, (u[sel] - e_).T, order=1, mode='nearest')
                ).mean()
            )
        n_ = np.linalg.norm(g)
        return None if n_ < 1e-12 else R_ @ (g / n_)

    def _flex_axes(self):
        """Per finger joint, its bone axis and flexion axis at rest."""
        if getattr(self, '_fax_cache', None) is None:
            m_ = self.ST.hand_regions().model
            A_ = np.zeros((15, 2, 3))
            for g_, js_ in GROUPS.items():
                if g_ == 'palm':
                    continue
                for s_, j_ in enumerate(js_):
                    ch_ = m_.joints[js_[s_ + 1]] if s_ < 2 else m_.tips[g_]
                    a_ = np.asarray(ch_ - m_.joints[j_], float)
                    a_ /= np.linalg.norm(a_)
                    k_ = np.asarray(m_.flexion_axis(g_, s_), float)
                    k_ = k_ - a_ * (k_ @ a_)
                    k_ /= np.linalg.norm(k_)
                    A_[j_ - 1] = np.stack([a_, k_])
            self._fax_cache = A_
        return self._fax_cache

    def _flex_deg(self, hp):
        """Per finger joint, the flexion angle (deg; positive toward the palm)."""
        A_ = self._flex_axes()
        sg = np.ones(3) if self.is_r else np.array([1.0, -1.0, -1.0])
        q = self.Rot.from_rotvec(np.asarray(hp, float).reshape(15, 3) * sg).as_quat()
        a_, k_ = (A_[:, 0], A_[:, 1])
        pv = (q[:, :3] * a_).sum(1)
        w = q[:, 3]
        qt = np.concatenate([pv[:, None] * a_, w[:, None]], 1)
        nt = np.linalg.norm(qt, axis=1, keepdims=True)
        qt = np.where(nt > 1e-12, qt / np.maximum(nt, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
        sw = (self.Rot.from_quat(q) * self.Rot.from_quat(qt).inv()).as_rotvec()
        return np.degrees((sw * k_).sum(1))

    def _open_family(self, h0, hr, ho):
        """The release's finger path that only opens: each joint from the grip toward the relaxed hand where that is
        less flexed, then on toward the opened hand."""
        Rot = self.Rot
        h0 = np.asarray(h0, float).reshape(15, 3)
        hr = np.asarray(hr, float).reshape(15, 3)
        f0, fr_ = (self._flex_deg(h0), self._flex_deg(hr))
        hr_o = h0.copy()
        mv1 = fr_ < f0 - 1.0
        hr_o[mv1] = hr[mv1]
        fro = self._flex_deg(hr_o)
        thumb_rows = [j - 1 for j in GROUPS['thumb']]
        if ho is not None:
            ho = np.asarray(ho, float).reshape(15, 3)
            fo = self._flex_deg(ho)
            ho_o = hr_o.copy()
            mv2 = fo < fro - 1.0
            ho_o[mv2] = ho[mv2]
            src = 'pre-shape'
        else:
            ho_o = hr_o.copy()
            mv2 = np.zeros(15, bool)
            for j in range(15):
                if j in thumb_rows or fro[j] <= 1.0:
                    continue
                ho_o[j] = (
                    Rot.from_rotvec(0.5 * (Rot.from_rotvec(np.zeros(3)) * Rot.from_rotvec(hr_o[j]).inv()).as_rotvec())
                    * Rot.from_rotvec(hr_o[j])
                ).as_rotvec()
                mv2[j] = True
            src = 'half-straight'
        info = dict(
            held_at_grip=[int(j) for j in np.flatnonzero(~mv1)],
            opened_to_relaxed=[int(j) for j in np.flatnonzero(mv1)],
            beyond=src,
            opened_beyond=[int(j) for j in np.flatnonzero(mv2)],
            flex_grip=[round(float(x), 1) for x in f0],
            flex_relaxed=[round(float(x), 1) for x in fr_],
        )
        return (hr_o, ho_o, info)

    def _yield_family(self, tk, go, tr, E, lev, pose_p, ev0, iters=5):
        """The overloaded digits along their own release path to the least level under their force ceiling."""
        over = [g for g in self._over_caps(ev0) if g in GROUPS and g != 'palm' and (g in lev)]
        top = float(E.get('L_top', 1.0)) if E.get('ho') is not None else 1.0
        over = [g for g in over if float(lev[g]) < top - 1e-06]
        if not over:
            return (np.asarray(self._open_pose_digits(E['h0'], E['hr'], E.get('ho'), lev), float).reshape(15, 3), None, {})
        before = {g: round(float((ev0['groups'].get(g) or {}).get('normal_n') or 0.0), 1) for g in over}
        lo = {g: float(lev[g]) for g in over}
        hi = {g: top for g in over}
        found = {g: False for g in over}
        best = {g: (float(before[g]), float(lev[g])) for g in over}
        n_ev = 0
        for _ in range(int(iters)):
            mid = {g: 0.5 * (lo[g] + hi[g]) for g in over}
            lv_ = dict(lev)
            lv_.update(mid)
            hp_ = self._open_pose_digits(E['h0'], E['hr'], E.get('ho'), lv_)
            ev_ = tk.evaluate(dict(global_orient=go, hand_pose=np.asarray(hp_, float).reshape(-1), transl=tr), part_pose=pose_p)
            n_ev += 1
            for g in over:
                fg_ = float((ev_['groups'].get(g) or {}).get('normal_n') or 0.0)
                if fg_ < best[g][0]:
                    best[g] = (fg_, mid[g])
                if fg_ <= self._cap_of(g):
                    hi[g], found[g] = (mid[g], True)
                else:
                    lo[g] = mid[g]
        level = {g: hi[g] if found[g] else best[g][1] for g in over}
        lv_ = dict(lev)
        lv_.update(level)
        hp_ = np.asarray(self._open_pose_digits(E['h0'], E['hr'], E.get('ho'), lv_), float).reshape(15, 3)
        return (
            hp_,
            dict(
                groups=over,
                before=before,
                level={g: round(float(level[g]), 3) for g in over},
                along='family',
                under_cap={g: bool(found[g]) for g in over},
                evals=n_ev,
                changed=any((level[g] > lev[g] + 1e-09 for g in over)),
            ),
            level,
        )

    def _esc_R(self, E, s_):
        """The escape's palm rotation at escape distance s."""
        o_ = E.get('orient')
        if not o_:
            return np.eye(3)
        K_ = len(o_['R'])
        return np.asarray(o_['R'][int(min(np.searchsorted(o_['s'], float(s_) - 1e-09), K_ - 1))], float)

    def _finger_step(self, tk, go, tr, hp_prev, hp_goal, cap, clear_mm, pose_p, touch_n=0.2, ahead=()):
        """The fingers one frame from hp_prev toward hp_goal without entering the part: at most `cap` per joint, the
        largest share of the turn that keeps each finger clear, and an unclear finger opens."""
        Rot = self.Rot
        hp_prev = np.asarray(hp_prev, float).reshape(15, 3)
        hp_goal = np.asarray(hp_goal, float).reshape(15, 3)
        turn = np.zeros((15, 3))
        for j in range(15):
            dj = (Rot.from_rotvec(hp_goal[j]) * Rot.from_rotvec(hp_prev[j]).inv()).as_rotvec()
            n_ = float(np.linalg.norm(dj))
            turn[j] = dj if n_ <= cap else dj * (cap / n_)
        fingers = [g for g in GROUPS if g != 'palm']
        lv = {g: 0 for g in fingers}
        ext = {}

        def pose_of():
            hp = hp_prev.copy()
            for g in fingers:
                for j in GROUPS[g]:
                    if g in ext:
                        hp[j - 1] = ext[g][j - 1]
                    else:
                        s_ = (1.0, 0.5, 0.25, 0.0)[lv[g]]
                        if s_ > 0:
                            hp[j - 1] = (Rot.from_rotvec(s_ * turn[j - 1]) * Rot.from_rotvec(hp_prev[j - 1])).as_rotvec()
            return hp

        n_eval = 0

        def check(hp):
            ev_ = tk.evaluate(dict(global_orient=go, hand_pose=hp.reshape(-1), transl=tr), part_pose=pose_p)
            bad_ = set(self._bad_groups(ev_, clear_mm, touch_n))
            for go_k, tr_k in ahead:
                ek_ = tk.evaluate(dict(global_orient=go_k, hand_pose=hp.reshape(-1), transl=tr_k), part_pose=pose_p)
                bad_ |= set((g for g in self._bad_groups(ek_, clear_mm, touch_n) if g != 'palm'))
            return (ev_, sorted(bad_), 1 + len(ahead))

        while True:
            hp = pose_of()
            ev, bad, n_ = check(hp)
            n_eval += n_
            more = [g for g in bad if g in lv and g not in ext and (lv[g] < 3)]
            if not more:
                break
            for g in more:
                lv[g] += 1
        held_in = [g for g in bad if g in lv and lv[g] == 3]
        for frac in (0.25, 0.5, 1.0):
            if not held_in:
                break
            for g in held_in:
                e_ = hp_prev.copy()
                for j in GROUPS[g]:
                    n_ = float(np.linalg.norm(hp_prev[j - 1]))
                    e_[j - 1] = hp_prev[j - 1] * max(1.0 - frac * cap / max(n_, 1e-09), 0.0)
                ext[g] = e_
            hp = pose_of()
            ev, bad, n_ = check(hp)
            n_eval += n_
            held_in = [g for g in bad if g in ext]
        info = dict(
            evals=n_eval,
            held={g: (1.0, 0.5, 0.25, 0.0)[lv[g]] for g in fingers if lv[g] > 0 and g not in ext},
            extended=sorted(ext),
            unresolved=list(bad),
        )
        return (hp, ev, bad, info)

    def _natural_box_digit(self, g, h1):
        """A digit's opening range during the release: its natural range around the grip, opening only."""
        Fm, lo, hi, hm_ = self._natural_frames()
        rows = [j - 1 for j in GROUPS[g]]
        sg = np.ones(3) if self.is_r else np.array([1.0, -1.0, -1.0])
        c1 = np.einsum('jdc,jc->jd', Fm[rows], np.asarray(h1, float).reshape(15, 3)[rows] * sg)
        L, H = (np.minimum(lo[rows], c1), np.maximum(hi[rows], c1))
        if g != 'thumb':
            t5 = np.radians(5.0)
            H[:, 0] = c1[:, 0] + np.radians(2.0)
            L[:, 0] = np.maximum(L[:, 0], np.minimum(c1[:, 0], 0.0) - t5)
            L[:, 1:] = np.maximum(L[:, 1:], np.minimum(c1[:, 1:], hm_[rows, 1:]) - t5)
            H[:, 1:] = np.minimum(H[:, 1:], np.maximum(c1[:, 1:], hm_[rows, 1:]) + t5)
        return (Fm[rows], L, H)

    def _release_step_escape(self, f, palm_T_world=None, palm_ahead_T_world=None):
        """A release frame: the contacts separate along their normals first, then the planned release."""
        if not self.normal_first_release:
            return self._release_step_escape__base(f, palm_T_world, palm_ahead_T_world)
        nf = getattr(self, '_separation', None)
        if nf is None:
            nf = self._separation = dict(
                phase='start', m1=int(self.m1), rf=int(self.release_frames), m1_plan=None, info=None, plan=None
            )
        if nf['phase'] == 'start':
            nf['phase'] = 'off'
            if f == nf['m1'] and getattr(self, 'rel_esc', None) is None and self.rows:
                try:
                    pl, info = begin_separation(self, f)
                except Exception as exc:
                    traceback.print_exc()
                    pl, info = (None, dict(on=True, applied=False, error=f'{type(exc).__name__}: {str(exc)[:300]}'))
                nf['info'] = info
                print(f'normal-first release (frame {f}): {info}', flush=True)
                if pl is not None:
                    pl['info'] = info
                    nf['plan'], nf['phase'] = (pl, 'sep')
            else:
                nf['info'] = dict(
                    on=True, applied=False, why=f"not the release's first frame (frame {f}, release from {nf['m1']})"
                )
        if nf['phase'] == 'sep':
            pl = nf['plan']
            n_before = len(self.rows)
            try:
                out, clear = separation_step(self, pl, f, palm_T_world, palm_ahead_T_world)
            except Exception as exc:
                traceback.print_exc()
                if len(self.rows) != n_before:
                    raise
                nf['info']['error'] = f'frame {f}: {type(exc).__name__}: {str(exc)[:300]}'
                nf['phase'], nf['m1_plan'] = ('plan', int(f))
                nf['end'] = dict(frame=int(f), clear=False, why='the separation failed: the release from here')
                print(f'normal-first release: the separation failed at frame {f}: the release from here', flush=True)
            else:
                k = f - pl['f_start']
                if clear or k + 1 >= pl['N'] or f + 1 >= nf['m1'] + nf['rf'] - 6:
                    nf['phase'], nf['m1_plan'] = ('plan', int(f + 1))
                    nf['end'] = dict(
                        frame=int(f),
                        frames=int(k + 1),
                        clear=bool(clear),
                        why='clear of the band' if clear else 'band not cleared after the schedule',
                    )
                    self.root_last = (
                        np.asarray(out['pose']['global_orient'], float).copy(),
                        np.asarray(out['pose']['transl'], float).copy(),
                    )
                    print(
                        f"normal-first release: the separation ends at frame {f} ({k + 1} frames, {nf['end']['why']}); the release plan from frame {f + 1}",
                        flush=True,
                    )
                return out
        if nf['phase'] == 'plan':
            return _shifted_release(self, nf, lambda: self._release_step_escape__base(f, palm_T_world, palm_ahead_T_world))
        return self._release_step_escape__base(f, palm_T_world, palm_ahead_T_world)

    def _meta__normal_first(self, m):
        try:
            nf = getattr(self, '_separation', None)
            rec = dict(on=True, applied=False, why='no release frame stepped')
            if nf is not None:
                rec = dict(nf.get('info') or {})
                rec['end'] = nf.get('end')
                rec['m1'] = nf.get('m1')
                rec['m1_plan'] = nf.get('m1_plan')
                pl = nf.get('plan')
                if pl is not None:
                    rec['frames_log'] = pl.get('frames')
            m['normal_first_release'] = rec
        except Exception:
            pass

    def _plan_release_trajectory(self, tk, pose_p, E, P_now, ahead):
        """The release plan within the body's arm reach."""
        if not self.release_reach:
            return self._plan_release_trajectory__base(tk, pose_p, E, P_now, ahead)
        rec = dict(on=True)
        self._release_reach_info = rec
        ad = self._release_reach_data
        f0 = int(self.m1) - 1
        v = wrist_reach_offset(self, f0)
        reach_ = dict(S_all=ad['S_all'], dbody=ad['dbody'], L=ad['L'], f0=f0, v=v, frac=0.95)
        rec.update(
            arm_L_mm=round(ad['L'] * 1000.0, 1),
            frac=0.95,
            body_run_check_mm=ad['check_mm'],
            v_mm=[round(float(x) * 1000.0, 1) for x in v],
        )
        res = self._plan_release_trajectory__base(tk, pose_p, E, P_now, ahead, reach=reach_)
        info = res.get('info') or {}
        rec['plan'] = plan_reach_ratio(self, ad, res, f0, v)
        rec.update(no_plan=bool(info.get('no_plan')), no_plan_why=info.get('no_plan_why'), rate_ratio=info.get('rate_ratio'))
        fall = bool(info.get('no_plan')) and 'rate' in (info.get('no_plan_why') or [])
        rec['fallback'] = fall
        res.setdefault('info', {})['reach'] = dict(rec)
        print(f'release within arm reach: {rec}', flush=True)
        if fall:
            E.setdefault('info', {})['release_reach_fallback'] = dict(rec)
            return None
        return res

    def _meta__release_reach(self, m):
        try:
            m['release_reach'] = getattr(self, '_release_reach_info', None) or dict(on=True, why='no release plan made')
        except Exception:
            pass

    def step__unload(
        self, f, palm_T_world=None, forearm_T_world=None, palm_ref_T_world=None, palm_ahead_T_world=None, palm_path_T_world=None
    ):
        """step() with the grip unloaded before the release."""
        if not self.unload:
            return self.step__part_free(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)

        def base():
            return self.step__part_free(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)

        if not self.unload or self.release_frames <= 0 or getattr(self, 'release_plan', '') != 'escape' or (self.last_f is None):
            return base()
        U = getattr(self, '_unload_state', None)
        if U is None:
            U = self._unload_state = dict(state='wait', plan=None, frames=[], error=None)
        if (
            U['state'] not in ('wait', 'run')
            or f != self.m1
            or self.last_f != f - 1
            or (getattr(self, 'rel_esc', None) is not None)
        ):
            return base()
        if U['state'] == 'wait':
            if self.release_at_rest:
                try:
                    ra = rest_state(self)
                    if ra['decided'] is None:
                        rest, dev = at_rest(self, ra)
                        if not (rest or f >= ra['cap']):
                            return base()
                        ra['decided'] = dict(
                            frame=int(f),
                            why='at rest' if rest else 'cap: the release needs its frames',
                            capped=bool(not rest),
                            dev=round(dev, 6),
                            speed=part_speed(self, ra),
                            held_frames=len(ra['extended']),
                            by='unload (the unloading starts here)',
                        )
                        print(
                            f"release at rest: unloading starts at frame {f} (planned release {ra['m1_plan']}): {ra['decided']}",
                            flush=True,
                        )
                except Exception as exc:
                    print(
                        f'unload: the at-rest check failed ({type(exc).__name__}: {str(exc)[:160]}): the release without it',
                        flush=True,
                    )
                    U['state'], U['error'] = ('failed', f'at-rest check: {type(exc).__name__}: {str(exc)[:300]}')
                    return base()
            try:
                U['plan'], U['state_'] = unload_plan(self, f)
            except Exception as exc:
                traceback.print_exc()
                U['state'], U['error'] = ('failed', f'plan: {type(exc).__name__}: {str(exc)[:300]}')
                print(f"unload: the plan failed ({U['error']}): the release without it", flush=True)
                return base()
            print(f"unload: {U['plan']}", flush=True)
            if U['plan']['frames'] <= 0:
                U['state'] = 'done'
                return base()
            U['state'], U['k'] = ('run', 0)
        try:
            out = unload_frame(self, f, palm_T_world, U)
        except Exception as exc:
            traceback.print_exc()
            U['state'], U['error'] = ('failed', f'frame {f}: {type(exc).__name__}: {str(exc)[:300]}')
            print(f"unload: a frame failed ({U['error']}): the release from here", flush=True)
            return base()
        U['frames'].append(int(f))
        U['k'] += 1
        if U['k'] >= int(U['plan']['frames']):
            U['state'] = 'done'
        return out

    def _meta__unload(self, m):
        try:
            if self.unload:
                U = getattr(self, '_unload_state', None)
                m['unload'] = (
                    dict(on=True, why='the release was not reached')
                    if U is None
                    else dict(
                        on=True,
                        state=U['state'],
                        frames=U['frames'],
                        error=U.get('error'),
                        plan=U.get('plan'),
                        m1=int(self.m1),
                        held=list((U.get('state_') or {}).get('held') or []),
                    )
                )
        except Exception:
            pass
