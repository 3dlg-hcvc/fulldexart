"""The approach: the hand from the body's reach to the contact, inside the simulation.

One trajectory of the palm and every finger joint over the approach frames is planned on the GPU (approach_planner.py) from the
body's palms to the grasp, clear of the part and the fixed parts (approach_start.py places its start outside the part and widens
the window where the body's own path enters the part). Every approach frame then evaluates the planned hand with the contact law;
the part may move under its own dynamics (free_part.py).
"""

import time
import traceback

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation.cosimulation import approach_planner
from fulldexart.hand_simulation.cosimulation.approach_start import (
    _smoothstep,
    project_realised,
    resolve_start,
    widen_approach_window,
)
from fulldexart.hand_simulation.cosimulation.checks import _start_state, validate_approach_plan
from fulldexart.hand_simulation.cosimulation.fields import _HoldApproach
from fulldexart.hand_simulation.cosimulation.free_part import approach_part_balance, approach_part_prediction
from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, root_position


class Approach:
    """The approach phase of FollowStepper."""

    def _row_natural_exc(self, hp):
        try:
            return round(float(self.natural_excess_deg(hp, widen=(getattr(self, 'hp_seat', None),)).max()), 1)
        except Exception:
            return None

    def _approach_goal_hand(self):
        """The approach's goal: the hand the contact's first frame settles to."""
        if getattr(self, '_goal_hand_pose', None) is not None:
            return self._goal_hand_pose
        ST = self.ST
        h1 = np.asarray(self.hp_seat, float).reshape(15, 3)
        try:
            go_s, tr_s = self._root_at(self.m0, self.P0)
            pp_s = self.joint.pose(float(self.theta_presc[self.m0]))
            r_s = ST.settle(
                go_s,
                self.hp_seat,
                tr_s,
                self.PV,
                self.PF,
                pins=self.pins,
                targets=self.targets,
                is_rhand=self.is_r,
                mode='learned',
                add_mean=False,
                sdf=self.sdf,
                scale=self.scale,
                mu=self.mu,
                part_pose=pp_s,
                warm={},
                start_clear=self.kw.get('start_clear'),
                backoff='extend',
                rom=True,
                rom_ref=self.hp_ref,
            )
            h1 = np.asarray(r_s['settled_pose']['hand_pose'], float).reshape(15, 3)
        except Exception as exc:
            print(
                f"approach goal: the contact's first settle failed ({type(exc).__name__}: {str(exc)[:120]}): the seat", flush=True
            )
        self._goal_hand_pose = h1
        return h1

    def _approach_context__base(self, PB):
        """The planner's inputs: the body's root per frame (two frames either side), the body's fingers at
        the start, the goal hand, the part's poses and fields, the fixed parts and the natural range of every joint."""
        ST = self.ST
        fa, m0 = (self.fa, self.m0)
        J0m = self.J0 if self.is_r else M_LEFT * self.J0
        Wt = np.asarray(self.Wt, float)
        roots_R, roots_p = ([], [])
        for f in range(fa - 2, m0 + 3):
            if fa <= f < m0:
                P_ = PB[f - fa]
            elif f == m0:
                P_ = self.P0
            else:
                P_ = Wt[int(np.clip(f, 0, len(Wt) - 1))]
            go_, tr_ = self._root_at(f, P_)
            roots_R.append(Rot.from_rotvec(go_).as_matrix())
            roots_p.append(np.asarray(tr_, float) + J0m)
        b = self.call['b']
        hm_ = np.asarray(ST._mano().m0['hands_mean'], float).reshape(15, 3)
        hm_ = hm_ if self.is_r else hm_ * [1.0, -1.0, -1.0]
        h0 = np.asarray(self.app_hp_start, float).reshape(15, 3)
        if 'hand_pose_smplx' in b:
            h_pre = [np.asarray(b['hand_pose_smplx'][max(f, 0)], float).reshape(15, 3) + hm_ for f in (fa - 2, fa - 1)]
            nb_ = len(b['hand_pose_smplx'])
            h_body = [np.asarray(b['hand_pose_smplx'][min(f, nb_ - 1)], float).reshape(15, 3) + hm_ for f in range(fa, m0 + 1)]
        else:
            h_pre = [h0, h0]
            h_body = [h0] * (m0 - fa + 1)
        hr = ST.hand_regions()
        m = hr.model
        ns_ = m.n_skin
        sel = (hr.skin_kind == 1) & ~hr.wrist_cap[:ns_] | (hr.skin_kind == 3)
        nb_ = m.node_bone[:ns_]
        rigj = np.where(nb_ >= 0, m.bone_joint[np.maximum(nb_, 0)], -1)
        bi_ = np.flatnonzero(m.node_kind == 2)
        Fm, lo, hi, _ = self._natural_frames()
        field = self.sdf_app
        if isinstance(field, tuple):
            field = ST._grid(field[0], field[1], field[2])
        if getattr(self, 'hold', None):
            field = _HoldApproach(field)
        part_poses = [self.joint.pose(float(self.theta_presc[min(f, len(self.theta_presc) - 1)])) for f in range(fa, m0 + 1)]
        pg = np.asarray(roots_p[m0 - fa + 2], float)
        q_ = (pg[None] - np.asarray(part_poses[-1][1], float)) @ np.asarray(part_poses[-1][0], float)
        _, g_ = field.query(q_)
        n_out = np.asarray(part_poses[-1][0], float) @ np.asarray(g_, float)[0]
        return dict(
            is_r=self.is_r,
            scale=self.scale,
            J=m.joints,
            parents=m.parents,
            Fm=Fm,
            lo=lo,
            hi=hi,
            K=m0 - fa,
            skin_X=m.nodes[:ns_][sel],
            skin_W=m.node_weights[:ns_][sel],
            skin_rigid_joint=rigj[sel],
            skin_label=hr.skin_label[:ns_][sel],
            bone_X=m.nodes[bi_],
            bone_joint=m.bone_joint[m.node_bone[bi_]],
            root_R=np.stack(roots_R),
            root_p=np.stack(roots_p),
            h_pre=h_pre,
            h0=h0,
            h_body=h_body,
            h1=self._approach_goal_hand(),
            goal_R=roots_R[m0 - fa + 2],
            goal_p=pg,
            part_poses=part_poses,
            part_field=field,
            fixed_field=None if getattr(self, 'hold', None) else self.fixed,
            n_out=n_out,
            margin_skin_mm=1.0,
            margin_bone_mm=2.0,
        )

    def _plan_approach__trajectory(self, palms_body, palm_ref, budget_s=240.0, verbose=None):
        """The trajectory plan (approach_planner.ApproachPlanner) and its hands per frame."""
        t0 = time.perf_counter()
        verbose = self.verbose if verbose is None else verbose
        PB = [np.asarray(P, float) for P in palms_body]
        A = self.m0 - self.fa
        if len(PB) != A:
            raise ValueError(f'{len(PB)} palms for {A} approach frames')
        if self.P0 is None:
            self.P0 = np.asarray(palm_ref, float).copy()
            self.P0inv = np.linalg.inv(self.P0)
        ctx = self._approach_context(PB)
        pl = approach_planner.ApproachPlanner(ctx, device='cuda' if torch.cuda.is_available() else 'cpu', verbose=bool(verbose))
        res = pl.plan(iters=1000, budget_s=max(30.0, 0.8 * float(budget_s)))
        if self.approach_check:
            res = validate_approach_plan(self, pl, ctx, res, PB, budget_s)
        S_, B_ = pl.exact_links(res['hand_pose'], res['root_R'], res['root_p'])
        J0m = self.J0 if self.is_r else M_LEFT * self.J0
        palms, hp, root = ({}, {}, {})
        for k in range(A + 1):
            f = self.fa + k
            Rb_, pb_ = (ctx['root_R'][k + 2], ctx['root_p'][k + 2])
            Rp_, pp_ = (np.asarray(res['root_R'][k], float), np.asarray(res['root_p'][k], float))
            Dr = Rp_ @ Rb_.T
            T = np.eye(4)
            T[:3, :3] = Dr
            T[:3, 3] = pp_ - Dr @ pb_
            palms[f] = T @ (PB[k] if k < A else self.P0)
            hp[f] = np.asarray(res['hand_pose'][k], float).reshape(15, 3)
            root[f] = (Rot.from_matrix(Rp_).as_rotvec(), pp_ - J0m)
        self._approach_plan = dict(hp=hp, palms=palms, root=root)
        pre = [int(np.argmin(S_[k])) for k in range(A)]
        self._approach_plan_info = dict(
            chosen=res['chosen'],
            infeasible=res.get('infeasible'),
            order=res['order'],
            viol_mm=res['viol_mm'],
            cost=res['cost'],
            smooth=res.get('smooth'),
            fixed_viol_mm=res.get('fixed_viol_mm'),
            fixed_unresolved=res.get('fixed_unresolved'),
            iters=res.get('iters'),
            seconds=res['seconds'],
            offsets_mm=res['offsets_mm'],
            offsets_deg=res['offsets_deg'],
            min_skin_mm=[round(float(S_[k].min()), 2) for k in range(A + 1)],
            min_bone_mm=[round(float(B_[k].min()), 2) for k in range(A + 1)],
            min_skin_link=[approach_planner.LINK_NAMES[j] for j in pre],
            goal_skin_link_mm=[round(float(x), 2) for x in S_[A]],
            goal_bone_link_mm=[round(float(x), 2) for x in B_[A]],
            field=getattr(self, 'sdf_app_src', None),
            total_seconds=round(time.perf_counter() - t0, 1),
        )
        if verbose:
            print(
                f"approach plan: {res['chosen']} (order {res['order']}), viol {res['viol_mm']}, before m0 min skin {min(self._approach_plan_info['min_skin_mm'][:A]):.2f} mm, min bone {min(self._approach_plan_info['min_bone_mm'][:A]):.2f} mm, palm offset max {max(res['offsets_mm'] or [0]):.1f} mm / {max(res['offsets_deg'] or [0]):.1f} deg ({self._approach_plan_info['total_seconds']} s)",
                flush=True,
            )
        return dict(
            palms_T_world=[palms[self.fa + k] for k in range(A)],
            chosen=dict(init=res['chosen'], infeasible=res.get('infeasible'), viol_mm=min(res['viol_mm'].values())),
            seconds=self._approach_plan_info['total_seconds'],
        )

    def _planned_approach_frame(self, f, P, go_b, tr_b, tk, pose_p):
        """The planned hand on an approach frame: its fingers on the root the body's palm gives; the
        distance to the planned palm is reported."""
        hp = np.asarray(self._approach_plan['hp'][f], float).reshape(15, 3)
        ev = tk.evaluate(dict(global_orient=go_b, hand_pose=hp.reshape(-1), transl=tr_b), part_pose=pose_p)
        Pp_ = np.asarray(self._approach_plan['palms'][f], float)
        ik_mm = float(np.linalg.norm(np.asarray(P, float)[:3, 3] - Pp_[:3, 3]) * 1000.0)
        ik_deg = float(np.degrees(Rot.from_matrix(np.asarray(P, float)[:3, :3] @ Pp_[:3, :3].T).magnitude()))
        bad = self._bad_groups(ev, self.approach_clear_mm, self.approach_touch_n)
        bmin_ = [g_.get('bone_clearance_mm') for g_ in ev['groups'].values() if g_.get('bone_clearance_mm') is not None]
        fi_ = dict(
            evals=1,
            held={},
            extended=[],
            unresolved=list(bad),
            plan_residual=dict(
                ik_mm=round(ik_mm, 2), ik_deg=round(ik_deg, 3), bone_min_mm=round(float(min(bmin_)), 2) if bmin_ else None
            ),
        )
        return (hp, ev, fi_)

    def _approach_step__base(
        self, f, palm_T_world=None, forearm_T_world=None, palm_ref_T_world=None, palm_ahead_T_world=None, palm_path_T_world=None
    ):
        """An approach frame: the planned hand at the body's palm, evaluated with the contact law; the part may
        move under its own dynamics."""
        ST, Rot = (self.ST, self.Rot)
        tic = time.perf_counter()
        is_r, J0, mu = (self.is_r, self.J0, self.mu)
        if self.P0 is None:
            ref = self.Wt[self.m0] if palm_ref_T_world is None else palm_ref_T_world
            self.P0 = np.asarray(ref, float)
            self.P0inv = np.linalg.inv(self.P0)
        P = np.asarray(self.Wt[f] if palm_T_world is None else palm_T_world, float)
        go_b, tr_b = self._root_at(f, P)
        A, k = (self.m0 - self.fa, f - self.fa)
        if palm_ahead_T_world is None and palm_T_world is None:
            palm_ahead_T_world = [self.Wt[f + j] for j in range(1, self.approach_ahead + 1) if f + j < len(self.Wt)]
        self._roots_ahead(f, P, self.approach_ahead, stop=self.m0, given=palm_ahead_T_world)
        w = min(1.0, (k + 1) / max(A, 1))
        w = w * w * (3.0 - 2.0 * w)
        h0, h1 = (self.app_hp_start.reshape(15, 3), self.hp_seat.reshape(15, 3))
        goal = np.stack(
            [
                (
                    Rot.from_rotvec(w * (Rot.from_rotvec(h1[j]) * Rot.from_rotvec(h0[j]).inv()).as_rotvec())
                    * Rot.from_rotvec(h0[j])
                ).as_rotvec()
                for j in range(15)
            ]
        )
        theta = float(self.theta_presc[min(f, len(self.theta_presc) - 1)])
        theta_presc_f_, pf_row_ = (theta, None)
        if getattr(self, '_free_part', None) is not None:
            theta = approach_part_prediction(self, f)
        pose_p = self.joint.pose(theta)
        tk = ST.Tracker(sdf=self.sdf_app, is_rhand=is_r, scale=self.scale, mu=mu)
        if getattr(self, '_approach_plan', None) is None and f == self.fa:
            path_ = (
                palm_path_T_world
                if palm_path_T_world is not None and len(palm_path_T_world) >= self.m0 - f
                else [self.Wt[f_] for f_ in range(f, self.m0)]
            )
            self.plan_approach(list(path_)[: self.m0 - f], self.P0)
        plan_ = getattr(self, '_approach_plan', None)
        if plan_ is None or f not in plan_['hp']:
            raise RuntimeError(f'approach frame {f}: the approach plan does not cover it')
        hp, ev, fi_ = self._planned_approach_frame(f, P, go_b, tr_b, tk, pose_p)
        if getattr(self, '_free_part', None) is not None:
            theta, ev, pf_row_ = approach_part_balance(self, f, tk, go_b, tr_b, hp, ev, theta)
        self.hp_cur = hp.reshape(-1)
        if f == self.m0 - 1:
            self.hp_cur = self.hp_seat.reshape(-1).copy()
        sp = dict(global_orient=np.asarray(go_b, float), hand_pose=hp.reshape(-1), transl=np.asarray(tr_b, float))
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
        gap = float(np.linalg.norm(np.asarray(Rot.from_rotvec(hp.reshape(15, 3)).as_rotvec() - goal), axis=1).max())
        row = dict(
            frame=f,
            approach=True,
            theta_presc_deg=float(qd(theta)),
            theta_deg=float(qd(theta)),
            theta_settle_deg=float(qd(theta)),
            lag_deg=0.0,
            tau_need=0.0,
            tau_need_model=0.0,
            drive_total=0.0,
            residual=0.0,
            penetration_mm=float(ev.get('penetration_mm', 0.0)),
            groups=grp,
            approach_w=round(float(w), 3),
            approach_evals=fi_['evals'],
            approach_held=fi_['held'],
            approach_extended=fi_['extended'],
            approach_unresolved=fi_['unresolved'],
            approach_yield=fi_.get('yield_'),
            approach_root_yield_mm=fi_.get('root_mm'),
            approach_root_need_mm=fi_.get('root_need_mm'),
            approach_plan_residual=fi_.get('plan_residual'),
            approach_goal_gap_deg=round(float(np.degrees(gap)), 2),
            approach_natural_exc_deg=self._row_natural_exc(hp),
            pose=dict(
                global_orient=sp['global_orient'].tolist(), hand_pose=sp['hand_pose'].tolist(), transl=sp['transl'].tolist()
            ),
            seconds=time.perf_counter() - tic,
            offset_rot_deg=[0.0, 0.0, 0.0],
            offset_trans_mm=[0.0, 0.0, 0.0] if fi_.get('root_mm') is None else list(fi_['root_mm']),
            offset_rot_deg_norm=0.0,
            offset_trans_mm_norm=0.0 if fi_.get('root_mm') is None else float(np.linalg.norm(fi_['root_mm'])),
        )
        out_f = dict(
            mano_vertices_settled_rigid=ev['mano_vertices_rigid'],
            mano_vertices_deformed=ev['mano_vertices_deformed'],
            mano_displacement=(ev['mano_vertices_deformed'] - ev['mano_vertices_rigid']).astype(np.float32),
            mano_pressure_kpa=ev['mano_pressure_kpa'],
            mano_contact=ev['mano_contact'],
            palm_T_world_realized=P.astype(np.float64),
            offset_rot=np.zeros(3),
            offset_trans=np.zeros(3) if fi_.get('root_mm') is None else np.asarray(fi_['root_mm'], float) * 0.001,
            contact_force=np.asarray(ev['force'], float),
            contact_torque=np.asarray(ev['torque'], float),
            wrist_point=root_position(sp['transl'], is_r, J0),
        )
        if pf_row_ is not None:
            row.update(theta_presc_deg=float(qd(theta_presc_f_)), lag_deg=float(qd(theta_presc_f_ - theta)), part_free=pf_row_)
        self.rows.append((row, out_f))
        self.last_f = f
        if self.verbose:
            print(
                f"f {f} (approach {k}/{A}): closure {w:.2f}, goal gap {row['approach_goal_gap_deg']:.1f} deg, held {fi_['held']}, extended {fi_['extended']}, unresolved {fi_['unresolved']} | {row['seconds']:.2f} s",
                flush=True,
            )
        flags = dict(lost=False, below_floor=False, nail_on_part=False, over_8n=False, sliding=False, approach=True)
        out = dict(
            frame=f,
            theta_deg=row['theta_deg'],
            theta_presc_deg=row['theta_presc_deg'],
            lag_deg=row['lag_deg'],
            pose=row['pose'],
            palm_T_world_realized=P,
            offset_rot=np.zeros(3),
            offset_trans=np.zeros(3),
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

    def _approach_context__start_depen(self, PB):
        """The planner's inputs with the start moved out of the part."""
        if not self.start_depenetration:
            return self._approach_context__base(PB)
        ctx = self._approach_context__base(PB)
        t_ = getattr(self, '_start_shift', None)
        if t_ is not None:
            rp = np.asarray(ctx['root_p'], float).copy()
            rp[:2] = rp[:2] + np.asarray(t_, float)[None]
            ctx['root_p'] = rp
        return ctx

    def _plan_approach__start_depen(self, palms_body, palm_ref, budget_s=240.0, verbose=None):
        """The plan with its start moved out of the part."""
        if not self.start_depenetration:
            return self._plan_approach__trajectory(palms_body, palm_ref, budget_s, verbose)
        PB = [np.asarray(P, float).copy() for P in palms_body]
        if self.P0 is None:
            self.P0 = np.asarray(palm_ref, float).copy()
            self.P0inv = np.linalg.inv(self.P0)
        self._start_shift = None
        try:
            t_, info = resolve_start(self, PB)
        except Exception as exc:
            traceback.print_exc()
            t_, info = (None, dict(on=True, applied=False, error=f'{type(exc).__name__}: {str(exc)[:300]}'))
        if t_ is not None:
            A = len(PB)
            for k in range(A):
                PB[k][:3, 3] = PB[k][:3, 3] + (1.0 - _smoothstep(k / max(A, 1))) * t_
            self._start_shift = np.asarray(t_, float)
        self._start_depen_info = info
        print(f'start depenetration (planned start, frame {self.fa}): {info}', flush=True)
        out = self._plan_approach__trajectory(PB, palm_ref, budget_s=budget_s, verbose=verbose)
        if isinstance(getattr(self, '_approach_plan_info', None), dict):
            self._approach_plan_info['start_depen'] = info
        return out

    def _meta__start_depen(self, m):
        try:
            sd = dict(getattr(self, '_start_depen_info', None) or dict(on=True, applied=False, why='no approach plan request'))
            sd['realised'] = getattr(self, '_start_depen_realised', None)
            m['start_depenetration'] = sd
        except Exception:
            pass

    def _approach_step(
        self, f, palm_T_world=None, forearm_T_world=None, palm_ref_T_world=None, palm_ahead_T_world=None, palm_path_T_world=None
    ):
        """An approach frame: the start moved out of the part for the palm the body brings."""
        if not self.start_depenetration:
            return self._approach_step__base(
                f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world
            )
        info2 = None
        if f == self.fa:
            P = np.asarray(self.Wt[f] if palm_T_world is None else palm_T_world, float)
            try:
                t2, info2 = project_realised(self, f, P, palm_ref_T_world)
            except Exception as exc:
                traceback.print_exc()
                t2, info2 = (None, dict(on=True, applied=False, error=f'{type(exc).__name__}: {str(exc)[:300]}'))
            print(f'start depenetration (realised start, frame {f}): {info2}', flush=True)
            if t2 is not None:
                P = P.copy()
                P[:3, 3] = P[:3, 3] + t2
                palm_T_world = P
        out = self._approach_step__base(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)
        if info2 is not None:
            self._start_depen_realised = info2
            try:
                self.rows[-1][0]['start_depen_realised'] = info2
            except Exception:
                pass
        return out

    def _init__approach_clear(self):
        try:
            self._clearance_window = widen_approach_window(self)
        except Exception as exc:
            traceback.print_exc()
            self._clearance_window = dict(on=True, changed=False, error=f'{type(exc).__name__}: {str(exc)[:300]}')
        print(f"approach clearance window: { {k: v for k, v in self._clearance_window.items() if k != 'scan_mm'} }", flush=True)

    def _approach_context__clearance(self, PB):
        """The planner's inputs with the grasped part an obstacle until the contact."""
        if not self.approach_clearance:
            return self._approach_context__start_depen(PB)
        ctx = self._approach_context__start_depen(PB)
        ctx['goal_floor_mm'] = 0.0
        ctx['infeasible_mm'] = float('inf')
        return ctx

    def _meta__approach_clear(self, m):
        try:
            m['approach_clearance'] = dict(
                on=True, floor_mm=0.0, least_violation=True, window=getattr(self, '_clearance_window', None)
            )
        except Exception:
            pass

    def _approach_context(self, PB):
        """The planner's inputs with the given start and the limits of the checks."""
        if not (
            (
                self.release_check
                or bool(self.approach_start)
                or self.approach_check
                or self.approach_rate_limit
                or self.release_joint_check
            )
            and (self.approach_start or self.approach_check or self.approach_rate_limit)
        ):
            return self._approach_context__clearance(PB)
        ctx = self._approach_context__clearance(PB)
        st_ = getattr(self, '_given_start', None)
        S = _start_state(self)
        if st_ and st_.get('applied') and (S is not None):
            J0m = self.J0 if self.is_r else M_LEFT * self.J0
            pre = list(S.get('pre') or [])[-2:]
            for i_, q_ in zip(range(2 - len(pre), 2), pre):
                ctx['root_R'][i_] = self.Rot.from_rotvec(np.asarray(q_['global_orient'], float)).as_matrix()
                ctx['root_p'][i_] = np.asarray(q_['transl'], float) + J0m
                ctx['h_pre'][i_] = np.asarray(q_['hand_pose'], float).reshape(15, 3)
            st_['pre_frames'] = len(pre)
        if self.approach_check:
            ctx['want_cands'] = True
        if self.approach_rate_limit:
            ctx.update(rate_v_mm=67.0, rate_a_mm=20.08888888888889, rate_w_deg=21.633333333333333)
        return ctx

    def plan_approach(self, palms_body, palm_ref, budget_s=240.0, verbose=None):
        """Plans the approach as one trajectory from the body's palms on the approach frames (palms_body) to the
        palm on the contact's first frame (palm_ref), within budget_s seconds; the frames then follow the plan. Returns the planned palms
        (palms_T_world), the chosen start candidate and the planning time."""
        if not (
            (
                self.release_check
                or bool(self.approach_start)
                or self.approach_check
                or self.approach_rate_limit
                or self.release_joint_check
            )
            and (self.approach_start or self.approach_check or self.approach_rate_limit)
        ):
            return self._plan_approach__start_depen(palms_body, palm_ref, budget_s, verbose)
        st_ = getattr(self, '_given_start', None)
        S = _start_state(self)
        if st_ and st_.get('applied') and (S is not None) and len(palms_body):
            if self.P0 is None:
                self.P0 = np.asarray(palm_ref, float).copy()
                self.P0inv = np.linalg.inv(self.P0)
            J0m = self.J0 if self.is_r else M_LEFT * self.J0
            Rr = self.Rot.from_rotvec(np.asarray(S['global_orient'], float)).as_matrix()
            pr = np.asarray(S['transl'], float) + J0m
            P_ = self._palm_of_root(Rr, pr)
            palms_body = list(palms_body)
            st_['start_palm_moved_mm'] = round(
                float(np.linalg.norm(np.asarray(palms_body[0], float)[:3, 3] - P_[:3, 3])) * 1000.0, 2
            )
            palms_body[0] = P_
        return self._plan_approach__start_depen(palms_body, palm_ref, budget_s, verbose)
