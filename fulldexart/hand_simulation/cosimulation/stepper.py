"""The deformable hand along an interaction, one frame at a time (the hand-part co-simulation).

FollowStepper holds one simulated hand on one moving part. The caller (the body motion generation) gives the body's palm for a
frame; the stepper returns the hand, the contact and the part at that frame. A frame belongs to one of three phases, each in its
own module:
  approach      before the contact (approach.py): the hand follows a planned trajectory from the body's reach to the grasp;
  manipulation  the contact segment (this module and contact_solve.py): the part's angle and the compliant wrist are solved so
                that the contact forces balance the part's resistance and the arm;
  release       after the contact (release.py): the contacts open and the hand leaves within the body's reach.
Presses, carried parts, the part's own dynamics, the arm and the plan checks are in press.py, carried_part.py, free_part.py,
arm.py and checks.py. save() writes the record (report.json, follow.npz).
"""

import json
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from fulldexart.hand_simulation import wrist_range
from fulldexart.hand_simulation.cosimulation.approach import Approach
from fulldexart.hand_simulation.cosimulation.arm import ArmModel, WristRangeArm, offset_root
from fulldexart.hand_simulation.cosimulation.bundle import FPS, check_inputs, load_call, resolve, root_track
from fulldexart.hand_simulation.cosimulation.carried_part import CarriedPart
from fulldexart.hand_simulation.cosimulation.checks import _runtime_check, _start_state
from fulldexart.hand_simulation.cosimulation.contact_solve import (
    GRIP_CAP_USER,
    _hold_alpha,
    balance,
    grasp_hold_alpha,
    grip_targets,
)
from fulldexart.hand_simulation.cosimulation.fields import _field_of
from fulldexart.hand_simulation.cosimulation.free_part import (
    _q,
    at_rest,
    part_speed,
    rest_state,
    seat_part_angle,
    setup_free_part,
)
from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, convert, root_position
from fulldexart.hand_simulation.cosimulation.part import Joint, PartModel, _only_groups, _path_table, call_joint, rot_about
from fulldexart.hand_simulation.cosimulation.press import PadModel, Press, digit_out
from fulldexart.hand_simulation.cosimulation.reach import reach_data
from fulldexart.hand_simulation.cosimulation.release import Release
from fulldexart.hand_simulation.deformable_hand import settle as ST
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS, mano_file, read_mano

BOOST_GAIN = 0.7


class FollowStepper(CarriedPart, Approach, Release, Press):
    """The deformable hand along an interaction, one frame at a time.

        st = FollowStepper(bundle_dir, mode='coupled', compliant=True, approach_frames=16, release_frames=56, ...)
        plan = st.plan_approach(palms_body, palm_ref)           # the approach, planned on the body's palms
        out = st.step(f, palm_T_world=P, forearm_T_world=F)     # the next frame, with the body's palm and forearm
        st.save(out_dir)                                        # report.json and follow.npz of the frames stepped so far

    Frames are stepped in order. In coupled mode the hand's contact drives the part; in kinematic mode the part follows its plan.
    With compliant the wrist holds the hand on the body's path against the arm's spring (arm.py). The options press_load,
    start_depenetration, normal_first_release, approach_clearance, release_reach, part_free, release_at_rest, angle_from_previous,
    press_need, release_body_turn and unload switch the behaviours of configs/pipeline/hand_simulation.yaml; posture_reference, the
    checks, arm_wrist_range (the wrist's range in the arm model) and the approach start are per call."""

    def __init__(
        self,
        call,
        mode='kinematic',
        compliant=False,
        release_frames=0,
        approach_frames=0,
        release_plan='joint',
        m0_place='body',
        press_load=True,
        start_depenetration=True,
        normal_first_release=True,
        approach_clearance=True,
        release_reach=True,
        part_free=True,
        release_at_rest=True,
        angle_from_previous=True,
        press_need=True,
        release_body_turn=True,
        unload=False,
        unload_margin_mm=1.0,
        unload_rate_deg=2.5,
        unload_min_frames=3,
        unload_max_frames=8,
        unload_knuckle_paths=True,
        posture_reference='grasp',
        release_check=False,
        approach_check=False,
        approach_rate_limit=False,
        release_joint_check=False,
        approach_start=None,
        approach_max_frames=None,
        press=True,
        release_relax_deg=20.5,
        arm_wrist_range=True,
    ):
        self.press_load = press_load
        self.start_depenetration = start_depenetration
        self.normal_first_release = normal_first_release
        self.approach_clearance = approach_clearance
        self.release_reach = release_reach
        self.part_free = part_free
        self.release_at_rest = release_at_rest
        self.angle_from_previous = angle_from_previous
        self.press_need = press_need
        self.release_body_turn = release_body_turn
        self.unload = unload
        self.unload_margin_mm = unload_margin_mm
        self.unload_rate_deg = unload_rate_deg
        self.unload_min_frames = unload_min_frames
        self.unload_max_frames = unload_max_frames
        self.unload_knuckle_paths = unload_knuckle_paths
        self.posture_reference = posture_reference
        self.release_check = release_check
        self.approach_check = approach_check
        self.approach_rate_limit = approach_rate_limit
        self.release_joint_check = release_joint_check
        self.approach_start = approach_start
        self.approach_max_frames = approach_max_frames
        self.press = press
        self.release_relax_deg = release_relax_deg
        k_h = 60.0
        if not isinstance(call, dict):
            call = load_call(call)
        self.ST, self.Rot, self.call = (ST, Rot, call)
        check_inputs(call, mode == 'coupled', compliant and arm_wrist_range, part_free, release_reach, approach_start)
        part_model = json.loads((Path(call['dir']) / 'part_model.json').read_text(encoding='utf-8'))
        b, seat, grid, fem = (call['b'], call['seat'], call['grid'], call['fem'])
        self.mode, self.mu, self.margin, self.floor = (mode, 1.0, 0.3, 1.25)
        self.verbose = True
        self.is_r, self.pins = (call['is_rhand'], call['pins'])
        self.m0, self.m1 = seat['segments']['manipulation']
        self.kw = dict(seat.get('settle_kwargs') or json.loads(str(fem.get('settle_kwargs', '{}'))))
        self.scale = float(self.kw.get('scale', fem.get('scale', 1.0)))
        self.sdf = _field_of(grid, call.get('grid_far'), call.get('hold'))
        self.hold = call.get('hold')
        self.sdf_app, self.sdf_app_src = (self.sdf, 'grid_far' if call.get('grid_far') is not None else 'fine grid only')
        self.PV, self.PF = (grid['part_vertices'], grid['part_faces'])
        self.axis_p, self.axis_a = (np.asarray(b['axis_point_world'], float), np.asarray(b['axis_dir_world'], float))
        self.a_u = self.axis_a / np.linalg.norm(self.axis_a)
        self.theta_presc = np.asarray(b['theta'], float)
        self.Wt, self.root_name = root_track(b, 'auto')
        self.opposing = [list(side) for side in call['opposing']] or [[g] for g in sorted(self.pins)]
        self.groups_opp = sorted({g for side in self.opposing for g in side})
        is_path = part_model.get('joint') == 'path'
        self.free = False
        if is_path and mode == 'coupled':
            self.free = True
            print(
                f"path joint (planned carry): {('FREE part, held by the grip' if self.free else 'kinematic')} stepping",
                flush=True,
            )
            mode = 'kinematic'
            self.mode = mode
        self.pm = PartModel(part_model, self.axis_p, self.axis_a, q0=float(self.theta_presc[0])) if not is_path else None
        if call.get('joint') is None:
            call['joint'] = Joint(
                part_model.get('joint', 'revolute'),
                self.axis_p,
                self.axis_a,
                q0=float(self.theta_presc[0]),
                table=_path_table(b) if is_path else None,
            )
        self.joint = call_joint(call)
        if call.get('hold'):
            self.joint.drive_groups = tuple(call['hold']['drive_groups'])
        tw = Path(call['dir']) / 'tau_req_world.npz'
        self.tau_tab = dict(np.load(tw)) if tw.exists() else None
        if self.free:
            self._lid_setup(part_model, b)
        self.part_rest_info = None
        if self.pm is not None:
            th0_ = float(self.theta_presc[self.m0])
            dir0_ = float(np.sign(float(self.theta_presc[-1]) - th0_)) or 1.0
            hold_ = float(self.pm.tau_req(th0_, 0.0, 0.0))
            along_ = -dir0_ * hold_
            tc0_ = float(self.pm.tau_c)
            if along_ > tc0_:
                self.pm.tau_c = along_
            self.part_rest_info = dict(
                mode='start',
                theta_start=th0_,
                dir=dir0_,
                static_load_along_plan=along_,
                tau_c_model=tc0_,
                tau_c=float(self.pm.tau_c),
                changed=bool(along_ > tc0_),
                unit='N' if self.pm.kind == 'prismatic' else 'N m',
            )
            print(
                f"part rest at the start: static load along the plan {along_:+.4f}, Coulomb {tc0_:.4f} -> {self.pm.tau_c:.4f} {self.part_rest_info['unit']}",
                flush=True,
            )
        self.J0 = np.asarray(ST.hand_regions().model.joints[0], float)
        self.J0m = self.J0 if self.is_r else M_LEFT * self.J0
        f0 = self.m0
        self.f0 = f0
        t0 = time.perf_counter()
        self.m0_place = str(m0_place)
        V_m0 = b['body_hand_verts_world'][f0]
        if self.m0_place == 'path':
            pm0_ = np.asarray(b['path_m0_verts_world']) if 'path_m0_verts_world' in getattr(b, 'files', b) else np.zeros((0, 3))
            if len(pm0_) == 778:
                V_m0 = pm0_
            else:
                self.m0_place = 'body (no path_m0 in bundle)'
        go_i_, tr_i_, pre_ = (fem['global_orient'], fem['transl'], None)
        if self.m0_place == 'path' and 'conv_vertices' in fem:
            try:
                A_pa = np.asarray(fem['conv_vertices'], float)
                B_pa = np.asarray(V_m0, float)
                ca_pa, cb_pa = (A_pa.mean(0), B_pa.mean(0))
                U_pa, _, Vt_pa = np.linalg.svd((A_pa - ca_pa).T @ (B_pa - cb_pa))
                d_pa = float(np.sign(np.linalg.det(Vt_pa.T @ U_pa.T)))
                R_pa = Vt_pa.T @ np.diag([1.0, 1.0, d_pa]) @ U_pa.T
                t_pa = cb_pa - R_pa @ ca_pa
                r0_pa = float(np.sqrt(((A_pa - B_pa) ** 2).sum(1).mean()))
                r1_pa = float(np.sqrt(((A_pa @ R_pa.T + t_pa - B_pa) ** 2).sum(1).mean()))
                pre_ = dict(rms_before_mm=round(r0_pa * 1000.0, 2), rms_after_mm=round(r1_pa * 1000.0, 2), applied=False)
                if r1_pa < r0_pa - 0.0001:
                    p_pa = root_position(fem['transl'], self.is_r, self.J0)
                    d6_pa = np.r_[Rot.from_matrix(R_pa).as_rotvec(), R_pa @ p_pa + t_pa - p_pa]
                    go_i_, tr_i_ = offset_root(fem['global_orient'], fem['transl'], d6_pa, self.is_r, self.J0)
                    pre_.update(
                        applied=True,
                        moved_mm=round(float(np.linalg.norm(d6_pa[3:])) * 1000.0, 1),
                        turned_deg=round(float(np.degrees(np.linalg.norm(d6_pa[:3]))), 2),
                    )
            except Exception as exc_pa:
                pre_ = dict(error=f'{type(exc_pa).__name__}: {str(exc_pa)[:120]}')
        go0, hp0, tr0, self.conv = convert(
            V_m0,
            go_i_,
            fem['hand_pose'],
            tr_i_,
            sorted((i for v in self.pins.values() for i in v)),
            self.is_r,
            self.scale,
            **dict(steps=(0, 0)) if self.m0_place == 'seat' else {},
        )
        if pre_ is not None:
            self.conv['prealign'] = pre_
        self.conv['m0_place'] = self.m0_place
        self.seat_roll = None
        if self.m0_place == 'seat':
            self.seat_roll = dict(applied=False)
            hpb_ = seat.get('hand_path_used_for_body')
            src_ = str(resolve(hpb_, call['dir'])) if hpb_ else None
            zr_ = np.load(src_, allow_pickle=True) if hpb_ else None
            try:
                if zr_ is None:
                    self.seat_roll['why'] = 'no hand path in seat.json'
                elif 'roll_deg' not in zr_.files:
                    self.seat_roll.update(why='the path is not rolled', deg=0.0)
                else:
                    phi0_ = float(np.asarray(zr_['roll_deg'], float).reshape(-1)[0])
                    self.seat_roll['deg'] = round(phi0_, 2)
                    if abs(phi0_) > 0.25:
                        u_ = np.asarray(zr_['roll_axis_dir'], float).reshape(3)
                        u_ = u_ / max(float(np.linalg.norm(u_)), 1e-12)
                        c_ = np.asarray(zr_['roll_axis_point'], float).reshape(3)
                        M0_ = np.asarray(zr_['part_motion'], float)[0] if 'part_motion' in zr_.files else np.eye(4)
                        uw_ = M0_[:3, :3] @ u_
                        cw_ = M0_[:3, :3] @ c_ + M0_[:3, 3]
                        Rq_ = Rot.from_rotvec(np.radians(phi0_) * uw_).as_matrix()
                        go_un_, tr_un_ = (np.asarray(go0, float).copy(), np.asarray(tr0, float).copy())
                        J0m_ = self.J0 if self.is_r else M_LEFT * self.J0
                        p_ = J0m_ + np.asarray(tr0, float)
                        p2_ = Rq_ @ (p_ - cw_) + cw_
                        go0 = Rot.from_matrix(Rq_ @ Rot.from_rotvec(np.asarray(go0, float)).as_matrix()).as_rotvec()
                        tr0 = p2_ - J0m_
                        self.seat_roll.update(
                            applied=True,
                            axis_dir=[round(float(x), 4) for x in uw_],
                            axis_point=[round(float(x), 4) for x in cw_],
                            root_moved_mm=round(float(np.linalg.norm(p2_ - p_)) * 1000.0, 1),
                            path=str(src_),
                        )
                        tkg_ = ST.Tracker(sdf=self.sdf, is_rhand=self.is_r, scale=self.scale, mu=1.0)
                        ppg_ = self.joint.pose(float(self.theta_presc[f0]))

                        def bmin_(go_, tr_):
                            ev_ = tkg_.evaluate(
                                dict(global_orient=go_, hand_pose=np.asarray(hp0, float).reshape(-1), transl=tr_), part_pose=ppg_
                            )
                            v_ = [
                                g_['bone_clearance_mm']
                                for g_ in ev_['groups'].values()
                                if g_.get('bone_clearance_mm') is not None
                            ]
                            return float(min(v_)) if v_ else 99.0

                        b_roll_, b_un_ = (bmin_(go0, tr0), bmin_(go_un_, tr_un_))
                        b_fc_ = b_roll_
                        if b_roll_ < 0.5:
                            tr_t_ = np.asarray(tr0, float).copy()
                            best_ = b_roll_
                            for it_ in range(9):
                                ev_ = tkg_.evaluate(
                                    dict(global_orient=go0, hand_pose=np.asarray(hp0, float).reshape(-1), transl=tr_t_),
                                    part_pose=ppg_,
                                )
                                bc_ = {
                                    g_: v_['bone_clearance_mm']
                                    for g_, v_ in ev_['groups'].items()
                                    if v_.get('bone_clearance_mm') is not None
                                }
                                c_ = float(min(bc_.values())) if bc_ else 99.0
                                if it_ > 0 and c_ < best_ + 0.05:
                                    break
                                best_ = max(best_, c_)
                                bad_ = [g_ for g_, cc_ in bc_.items() if cc_ < 0.5]
                                if not bad_:
                                    break
                                fv_ = np.sum(
                                    [np.asarray(ev_['groups'][g_].get('force_vec', [0.0, 0.0, 0.0]), float) for g_ in bad_],
                                    axis=0,
                                )
                                if np.linalg.norm(fv_) < 1e-06:
                                    break
                                tr_t_ = tr_t_ + fv_ / np.linalg.norm(fv_) * max(0.5 - min((bc_[g_] for g_ in bad_)), 0.1) * 0.001
                            b_fc_ = best_
                        self.seat_roll.update(
                            bone_min_rolled_mm=round(b_roll_, 2),
                            bone_min_rolled_cleared_mm=round(b_fc_, 2),
                            bone_min_unrolled_mm=round(b_un_, 2),
                        )
                        if b_fc_ < -1.0 and b_fc_ < b_un_ - 1.0:
                            go0, tr0 = (go_un_, tr_un_)
                            self.seat_roll.update(
                                applied=False,
                                guard=f'rolled seat bone {b_fc_:.1f} mm after first-clear vs unrolled {b_un_:.1f} mm: not rolled',
                            )
            except Exception as exc:
                self.seat_roll['error'] = f'{type(exc).__name__}: {str(exc)[:160]}'
            print(f"seat roll (the body's grasp path at its first frame): {self.seat_roll}", flush=True)
        if self.m0_place == 'path':
            self.conv['path_vs_body_rmse_mm'] = float(
                np.sqrt(((np.asarray(V_m0, float) - np.asarray(b['body_hand_verts_world'][f0], float)) ** 2).sum(1).mean())
                * 1000.0
            )
        print(
            f"conversion at frame {f0}: rmse {self.conv['rmse_mm']:.2f} mm, pins {self.conv['pin_rmse_mm']:.2f} mm ({time.perf_counter() - t0:.1f} s); root {self.root_name}",
            flush=True,
        )
        self.first_clear = None
        tk0 = ST.Tracker(sdf=self.sdf, is_rhand=self.is_r, scale=self.scale, mu=1.0)
        pp0 = self.joint.pose(float(self.theta_presc[f0]))
        tr_in = np.asarray(tr0, float).copy()
        tr0 = tr_in.copy()
        hist_ = []
        best_tr, best_c, reverted = (tr0.copy(), None, False)
        for it_ in range(9):
            ev0 = tk0.evaluate(dict(global_orient=go0, hand_pose=hp0, transl=tr0), part_pose=pp0)
            bc_ = {g: v['bone_clearance_mm'] for g, v in ev0['groups'].items() if v.get('bone_clearance_mm') is not None}
            c_now = float(min(bc_.values())) if bc_ else None
            hist_.append(round(c_now, 3) if c_now is not None else None)
            if c_now is not None and best_c is not None and (c_now < best_c + 0.05):
                tr0, reverted = (best_tr.copy(), True)
                break
            if c_now is not None:
                best_tr, best_c = (tr0.copy(), c_now)
            bad = [g for g, c_ in bc_.items() if c_ < 0.5]
            if not bad or it_ == 8:
                break
            fv = np.sum([np.asarray(ev0['groups'][g].get('force_vec', [0.0, 0.0, 0.0]), float) for g in bad], axis=0)
            if np.linalg.norm(fv) < 1e-06:
                break
            short = max(0.5 - min((bc_[g] for g in bad)), 0.1)
            tr0 = tr0 + fv / np.linalg.norm(fv) * short * 0.001
        self.first_clear = dict(
            moved_mm=round(float(np.linalg.norm(tr0 - tr_in) * 1000.0), 2), bone_clearance_mm=hist_, reverted=reverted
        )
        print(f"first clear: root moved {self.first_clear['moved_mm']} mm, least bone clearance {hist_}", flush=True)
        self.R0, self.p0 = (Rot.from_rotvec(go0).as_matrix(), root_position(tr0, self.is_r, self.J0))
        self.hp_ref, self.finger_posture, self.grip_rise = (None, 1.0, 5.0)
        self.release_part = 'hold'
        self._ylev = {}
        self._drive_tab = []  # hold frame: the driving fingers' joints per part position on the way in
        self._rel_tau_hand, self._jlim = (0.0, None)
        self.P0 = None
        self.targets = {g: float(self.kw.get('targets', {}).get(g, 4.0)) for g in self.groups_opp}
        for g_h_ in (self.hold or {}).get('drive_groups', ()):
            self.targets[g_h_] = float(self.kw.get('targets', {}).get(g_h_, 4.0))
        self.theta_range = (
            float(self.theta_presc.min()),
            float(self.theta_presc.max()) + (np.radians(10.0) if self.joint.kind == 'revolute' else 0.05),
        )
        self.rows, self.prev, self.theta_prev, self.omega_prev, self.lever = ([], None, float(self.theta_presc[f0]), 0.0, 0.1)
        self.arm, self.limits = (None, False)
        self.forearm_T = None
        if compliant:
            if arm_wrist_range and 'palm_T_world' in b:
                self.forearm_T = np.asarray(np.load(Path(call['dir']) / 'wrist_extra.npz')['forearm_T_world'], float)
                k_h = float(k_h)
                self.arm = WristRangeArm(
                    wrist_range,
                    'right' if self.is_r else 'left',
                    self.forearm_T,
                    b['palm_T_world'],
                    k_t=2000.0,
                    k_r=10.0,
                    k_c=6.0,
                    k_h=k_h,
                    beta=0.5,
                )
                self.limits = True
            else:
                self.arm = ArmModel(2000.0, 10.0, 20.0, beta=0.5)
        if self.arm is not None:
            self.arm.set_damping(0.15, 1.0 / FPS)
        self.arm_meta = (
            None
            if self.arm is None
            else dict(
                k_t=2000.0,
                k_r=10.0,
                k_c=6.0,
                k_h=k_h,
                cap_deg=20.0,
                beta=0.5,
                limits='wrist range (bundle)' if self.limits else 'flat cap',
                damping_s=0.15,
            )
        )
        self.compliant = bool(compliant)
        self.delta = np.zeros(6)
        self.side_normals = [None] * len(self.opposing)
        self.side_pos = [None] * len(self.opposing)
        self.boost = 0.0
        self.hp_cur = hp0
        self.dt = 1.0 / FPS
        self.last_f = None
        self.release_frames, self.release_open = (int(release_frames), 0.6)
        self.release_open_frames, self.release_decay = (6, 0.7)
        self.rel_hp0, self.rel_push = (None, np.zeros(3))
        self.release_cap_deg, self.release_push_cap_mm = (6.0, 2.0)
        self.approach_frames = int(approach_frames)
        self.approach_clear_mm = 1.0
        self.approach_touch_n = 1.0
        self.approach_ahead, self.release_ahead = (2, 4)
        self.release_plan = str(release_plan)
        self.root_last = None
        self.rel_esc = None
        self.fixed = None
        gfx_ = Path(call['dir']) / 'grid_fixed.npz'
        if gfx_.exists():
            z_ = np.load(gfx_, allow_pickle=False)
            self.fixed = (
                np.asarray(z_['grid_origin'], float),
                float(z_['grid_spacing']),
                np.asarray(z_['grid_values'], np.float32),
            )
        self._release_reach_data = reach_data(self) if self.release_reach else None
        self._nat_cache = None
        self.fa, self.app_hp_start, self.app_conv = (self.m0, None, None)
        self.hp_seat = np.asarray(hp0, float).copy()
        self._press_setup()
        if self.approach_frames > 0:
            lo = 0
            seg_r = (seat.get('segments') or {}).get('reach')
            if seg_r:
                lo = int(seg_r[0]) + 1
            self.fa = max(self.m0 - self.approach_frames, lo, 0)
            self.app_window = None
            A_ = int(self.approach_frames)
            Amax_ = int(float(self.approach_max_frames if self.approach_max_frames is not None else 2 * A_))
            Wm0_ = np.asarray(self.Wt[min(self.m0, len(self.Wt) - 1)], float)[:3, :3]

            def turn_(a_):
                f_ = int(np.clip(self.m0 - a_, 0, len(self.Wt) - 1))
                return float(np.degrees(Rot.from_matrix(Wm0_ @ np.asarray(self.Wt[f_], float)[:3, :3].T).magnitude()))

            while A_ < Amax_ and self.m0 - A_ > 0 and (turn_(A_) / (A_ / FPS) > 150.0):
                A_ += 1
            self.app_window_clear = None
            if 'hand_pose_smplx' in b:
                tkw_ = ST.Tracker(sdf=self.sdf, is_rhand=self.is_r, scale=self.scale, mu=1.0)
                P0w_ = np.asarray(self.Wt[min(self.m0, len(self.Wt) - 1)], float)
                P0wi_ = np.linalg.inv(P0w_)
                hmw_ = np.asarray(ST._mano().m0['hands_mean'], float).reshape(15, 3)
                hmw_ = hmw_ if self.is_r else hmw_ * [1.0, -1.0, -1.0]
                J0mw_ = self.J0 if self.is_r else M_LEFT * self.J0
                fld_ = (
                    self.sdf_app
                    if not isinstance(self.sdf_app, tuple)
                    else ST._grid(self.sdf_app[0], self.sdf_app[1], self.sdf_app[2])
                )
                PVw_, PFw_ = (np.asarray(self.PV, float), np.asarray(self.PF))
                kdw_ = cKDTree(np.concatenate([PVw_, PVw_[PFw_].mean(1)]) if len(PFw_) else PVw_)
                gsw_ = [fld_.fine, fld_.far] if hasattr(fld_, 'fine') and hasattr(fld_, 'far') else [fld_]
                boxw_ = [
                    (
                        np.asarray(g_.origin, float) + 0.5 * float(g_.spacing),
                        np.asarray(g_.origin, float) + float(g_.spacing) * (np.array(np.asarray(g_.values).shape, float) - 1.5),
                    )
                    for g_ in gsw_
                ]

                def clear_at_(f_):
                    f_ = int(np.clip(f_, 0, len(self.Wt) - 1))
                    D_ = np.asarray(self.Wt[f_], float) @ P0wi_
                    Rr_ = D_[:3, :3] @ self.R0
                    pr_ = D_[:3, :3] @ self.p0 + D_[:3, 3]
                    hpw_ = np.asarray(b['hand_pose_smplx'][f_], float).reshape(15, 3) + hmw_
                    _, cw_, xs_ = tkw_._pose(
                        dict(global_orient=Rot.from_matrix(Rr_).as_rotvec(), hand_pose=hpw_.reshape(-1), transl=pr_ - J0mw_)
                    )
                    xc_ = tkw_._to_c(xs_[tkw_.usable], cw_)
                    ppw_ = self.joint.pose(float(self.theta_presc[min(f_, len(self.theta_presc) - 1)]))
                    q_ = (xc_ - np.asarray(ppw_[1], float)) @ np.asarray(ppw_[0], float)
                    d_ = np.asarray(fld_.query(q_)[0], float).copy()
                    inb_ = np.zeros(len(q_), bool)
                    for lo_, hi_ in boxw_:
                        inb_ |= np.all((q_ >= lo_) & (q_ <= hi_), axis=1)
                    if (~inb_).any():
                        d_[~inb_] = kdw_.query(q_[~inb_])[0]
                    return float(np.min(d_)) * 1000.0

                c_ = clear_at_(self.m0 - A_)
                c0_ = c_
                while A_ < Amax_ and self.m0 - A_ > 0 and (c_ < 20.0):
                    A_ += 1
                    c_ = clear_at_(self.m0 - A_)
                self.app_window_clear = dict(start_clear_mm=round(c_, 1), at_turn_window_mm=round(c0_, 1), want_mm=20.0)
            fa_ = max(self.m0 - A_, 0)
            self.app_window = dict(
                frames=int(self.m0 - fa_),
                reach_label_frames=int(self.m0 - self.fa),
                turn_deg=round(turn_(self.m0 - fa_), 1),
                turn_dps_max=150.0,
                max_frames=Amax_,
                clear=self.app_window_clear,
            )
            self.fa = fa_
            if self.fa < self.m0:
                t1 = time.perf_counter()
                if 'hand_pose_smplx' in b:
                    hm_ = np.asarray(ST._mano().m0['hands_mean'], float).reshape(15, 3)
                    hm_ = hm_ if self.is_r else hm_ * [1.0, -1.0, -1.0]
                    hpa = np.asarray(b['hand_pose_smplx'][self.fa], float).reshape(15, 3) + hm_
                    self.app_conv = dict(source='hand_pose_smplx')
                else:
                    _, hpa, _, self.app_conv = convert(
                        b['body_hand_verts_world'][self.fa],
                        fem['global_orient'],
                        fem['hand_pose'],
                        fem['transl'],
                        sorted((i for v in self.pins.values() for i in v)),
                        self.is_r,
                        self.scale,
                    )
                    self.app_conv['source'] = 'converted'
                self.app_hp_start = np.asarray(hpa, float).reshape(-1)
                self.hp_cur = self.app_hp_start.copy()
                print(
                    f"approach from frame {self.fa}: the body's fingers ({self.app_conv}) ({time.perf_counter() - t1:.1f} s)",
                    flush=True,
                )
        if self.approach_clearance:
            self._init__approach_clear()
        if self.part_free or self.angle_from_previous or self.release_at_rest:
            self._init__part_free()
        if (
            self.release_check
            or bool(self.approach_start)
            or self.approach_check
            or self.approach_rate_limit
            or self.release_joint_check
        ):
            self._init__checks()

    def _root_at(self, f, P):
        """The settle's root (go, transl) of the simulated hand on the body's palm P at frame f."""
        if self.P0 is None:
            self.P0inv = np.linalg.inv(P)
            self.P0 = P
        D = P @ self.P0inv
        R = D[:3, :3] @ self.R0
        p = D[:3, :3] @ self.p0 + D[:3, 3]
        return (self.Rot.from_matrix(R).as_rotvec(), p - self.J0m)

    def _catchup_palm__base(self, f, P):
        """The palm a lagging part asks for: the body's palm carried along the joint by a lead that
        integrates the part's lag while the grip holds. Returns the led palm."""
        self._cu_info = None
        if self.joint.kind not in ('revolute', 'prismatic') or getattr(self, 'hold', None):
            return P
        if not hasattr(self, '_cu_lead'):
            self._cu_lead, self._cu_held = (0.0, True)
        rev = self.joint.kind == 'revolute'
        tp = self.theta_presc
        dir_ = float(np.sign(float(tp[-1]) - float(tp[self.m0]))) or 1.0
        lag = None
        cu_prev_ = float(self._cu_lead)
        if f > self.m0 and self.last_f == f - 1 and (self.theta_prev is not None):
            rate = np.radians(2.0) if rev else 0.002
            tol = np.radians(1.0) if rev else 0.001
            lag = (float(tp[f - 1]) - float(self.theta_prev)) * dir_
            e_ = 0.0
            dlag_ = 0.0 if getattr(self, '_cu_lag_prev', None) is None else lag - float(self._cu_lag_prev)
            self._cu_lag_prev = lag
            self._cu_dlag = dlag_
            self._cu_vp = abs(float(self.theta_prev) - float(getattr(self, '_cu_th1', self.theta_prev)))
            self._cu_th1 = float(self.theta_prev)
            if self._cu_held:
                e_ = lag - tol if lag > tol else lag + tol if lag < -tol else 0.0
                e_ = e_ + 1.7142857142857144 * dlag_
            d_ = float(np.clip(0.35 * e_, -rate, rate))
            if rev:
                pc = np.asarray(P[:3, 3], float) - self.axis_p
                r_ = float(np.linalg.norm(pc - pc @ self.a_u * self.a_u))
                cap = min(np.radians(35.0), 0.08 / max(r_, 0.001))
            else:
                cap = 0.08
            self._cu_lead = float(np.clip(self._cu_lead + d_, 0.0, cap))
        net_ = float(self._cu_lead)
        self._lb_info = None
        if f > self.m0 and self.theta_prev is not None:
            r_c = max(float(getattr(self, 'lever', 0.0) or 0.0), 0.005) if rev else 1.0
            ahead_ = (float(tp[f]) - float(self.theta_prev)) * dir_
            lead_m = (ahead_ + float(self._cu_lead)) * r_c
            R_n = float(getattr(self, '_lb_R', 0.0) or 0.0)
            k_n = max(int(getattr(self, '_lb_k', 0) or 0), 1)
            pre_n = float(getattr(self, '_lb_pre', 0.0) or 0.0)
            B_m = 0.001 * max(2.0, 1.3 * R_n / (0.65 * k_n) + pre_n)
            B_formula_ = B_m
            B_m = 0.04
            hold_ = bool(getattr(self, '_lb_hold', False))
            if hold_:
                B_m = min(B_m, max(0.004, float(getattr(self, '_lb_lead_prev', 0.0) or 0.0)))
            lp_ = getattr(self, '_lb_lead_prev', None)
            if lp_ is not None:
                B_m = min(B_m, max(float(lp_) + 0.001, 0.002))
            if float(getattr(self, '_cu_dlag', 0.0)) < 0.0:
                step_p_ = abs(float(tp[f]) - float(tp[max(f - 1, 0)])) * r_c
                e_t_ = max(ahead_ * r_c - step_p_, 0.0)
                over_ = float(getattr(self, '_cu_vp', 0.0)) * r_c - (
                    step_p_ + float(self._cu_lead) * r_c + float(np.sqrt(0.002 * e_t_))
                )
                if over_ > 0.0 and lp_ is not None:
                    B_m = min(B_m, max(float(lp_) - over_, 0.002))
            stall_ = bool(getattr(self, '_lb_stall', False))
            if stall_:
                B_m = min(B_m, max(0.002, float(lp_) if lp_ is not None else 0.0))
            waited_ = lead_m > B_m
            if waited_:
                self._cu_lead = cu_prev_
                net_ = B_m / r_c - ahead_
                lead_m = B_m
            self._lb_lead_prev = lead_m
            self._lb_info = dict(
                lead_mm=round(1000.0 * lead_m, 2),
                budget_mm=round(1000.0 * B_m, 2),
                need_n=round(R_n, 2),
                k=k_n,
                budget_formula_mm=round(1000.0 * B_formula_, 2),
                preload_n=round(pre_n, 2),
                waited=bool(waited_),
                hold=hold_,
                stall=bool(stall_),
                net=round(float(np.degrees(net_) if rev else 1000.0 * net_), 3),
            )
        self._cu_info = dict(
            lead=round(float(np.degrees(self._cu_lead) if rev else 1000.0 * self._cu_lead), 3),
            lag_prev=None if lag is None else round(float(np.degrees(lag) if rev else 1000.0 * lag), 3),
            held=bool(self._cu_held),
        )
        if net_ == 0.0:
            self._cu_T_last = None
            return P
        T = self._part_carry(net_, dir_)
        Ts_ = self._palm_at_state(f, net_, dir_)
        if Ts_ is not None:
            T = Ts_
        self._cu_T_last = T
        return T @ np.asarray(P, float)

    def _part_carry(self, q, dir_):
        """The part's own motion over q along the travel."""
        T = np.eye(4)
        if self.joint.kind == 'revolute':
            R_, t_ = rot_about(self.a_u, self.axis_p, dir_ * q)
            T[:3, :3], T[:3, 3] = (R_, t_)
        else:
            T[:3, 3] = dir_ * q * self.a_u
        return T

    def _palm_at_state(self, f, net, dir_):
        """The body's palm at the part's position: where the hand would be if the part had followed its
        plan up to where it is."""
        pth = getattr(self, '_cu_path', None)
        if pth is None:
            return None
        m0 = self.m0
        tp = np.asarray(self.theta_presc, float)[m0 : m0 + len(pth)]
        n = len(tp)
        i = f - m0
        if n < 2 or not 0 <= i < n:
            return None
        v = np.maximum.accumulate(dir_ * tp)
        x = v[i] + float(net)
        rem = 0.0
        if x >= v[i]:
            k = i + int(np.searchsorted(v[i:], x, side='left'))
            if k >= n:
                k, rem = (max(i, int(np.searchsorted(v, v[-1], side='left'))), x - float(v[-1]))
                Pn = pth[k].copy()
            elif k == i:
                return None if rem == 0.0 and float(net) == 0.0 else np.eye(4)
            else:
                Pn = None
        else:
            k = int(np.searchsorted(v[: i + 1], x, side='left'))
            if k == 0:
                k = min(i, int(np.searchsorted(v, v[0], side='right')) - 1)
                rem = x - float(v[0])
                Pn = pth[k].copy()
            else:
                Pn = None
        if Pn is None:
            w = float(np.clip((x - v[k - 1]) / max(float(v[k] - v[k - 1]), 1e-12), 0.0, 1.0))
            A, B = (pth[k - 1], pth[k])
            Pn = np.eye(4)
            Pn[:3, :3] = (
                A[:3, :3] @ self.Rot.from_rotvec(w * self.Rot.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()).as_matrix()
            )
            Pn[:3, 3] = (1.0 - w) * A[:3, 3] + w * B[:3, 3]
        if rem != 0.0:
            Pn = self._part_carry(rem, dir_) @ Pn
        return Pn @ np.linalg.inv(pth[i])

    def step__base(
        self, f, palm_T_world=None, forearm_T_world=None, palm_ref_T_world=None, palm_ahead_T_world=None, palm_path_T_world=None
    ):
        """A manipulation frame: the part's position, the compliant wrist and the fingers where the contact forces
        balance, then the finger force targets of the next frame. The fingers settle on the part under the learned contact law toward
        the grasp's targets; a digit over its force ceiling gives way; a carried part moves with the hand."""
        ST, Rot, call = (self.ST, self.Rot, self.call)
        f_first = self.fa if self.approach_frames > 0 and self.fa < self.m0 else self.f0
        if self.last_f is None and f != f_first:
            raise ValueError(
                f"the first step is frame {f_first} (the approach's first frame, or the frame the seat was converted at), not {f}"
            )
        if self.last_f is not None and f != self.last_f + 1:
            raise ValueError(f'frames are stepped in order: {self.last_f} then {f}')
        if self.approach_frames > 0 and self.fa <= f < self.m0:
            return self._approach_step(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)
        if self.release_frames > 0 and self.m1 <= f < self.m1 + self.release_frames and (self.last_f is not None):
            return self._release_step(f, palm_T_world, forearm_T_world, palm_ahead_T_world)
        if not self.m0 <= f < self.m1:
            raise ValueError(f'frame {f} is outside the contact segment [{self.m0}, {self.m1})')
        tic = time.perf_counter()
        is_r, J0, mu, mode, arm, limits = (self.is_r, self.J0, self.mu, self.mode, self.arm, self.limits)
        axis_a, axis_p, a_u, theta_presc = (self.axis_a, self.axis_p, self.a_u, self.theta_presc)
        self.hold_f = f
        P = np.asarray(self.Wt[f] if palm_T_world is None else palm_T_world, float)
        if palm_path_T_world is not None:
            self._cu_path = np.asarray(palm_path_T_world, float)
        P = self._catchup_palm(f, P)
        self.P_last = P.copy()
        go_b, tr_b = self._root_at(f, P)
        delta = self.delta
        delta_frame = delta.copy()
        lid_state = None
        if self.free:
            lid_state = self._lid_place(f, float(theta_presc[f]), go_b, tr_b, delta)
        if arm is not None:
            arm.delta_prev = delta_frame.copy()
        theta_f, solve, solve2, comp, comp2 = (float(theta_presc[f]), None, None, None, None)
        if getattr(self, '_free_part', None) is not None and self.prev is None:
            theta_f = seat_part_angle(self, f)
        theta_c = self.theta_prev + float(theta_presc[f] - theta_presc[max(f - 1, 0)])
        prev = self.prev
        coupled = mode == 'coupled' and prev is not None
        self._press_info = None
        if prev is not None and getattr(self, '_press_Y', None):
            self._press_step(f, go_b, tr_b, delta, P)
        if limits:
            arm.set_frame(f, palm_T=P, forearm_T=forearm_T_world)
        _tq = {'t0': time.perf_counter()}
        if prev is not None and (coupled or arm is not None):
            theta_f, delta, solve, comp = balance(
                ST,
                call,
                prev,
                go_b,
                tr_b,
                self.hp_cur,
                delta,
                theta_f,
                self.theta_prev,
                self.theta_prev,
                self.omega_prev,
                theta_c,
                self.pm,
                mu,
                self.scale,
                self.dt,
                self.lever,
                self.theta_range,
                coupled,
                arm,
                delta_frame=delta_frame,
                from_prev=self.angle_from_previous,
            )
        _tq['balance1'] = time.perf_counter() - _tq['t0']
        _tq['t1'] = time.perf_counter()
        self._stick_Pref_prev = getattr(self, '_stick_Pref_cur', None)
        self._stick_Pref_cur = np.asarray(P, float).copy()
        stick_ = None
        if (
            self._stick_enabled()
            and coupled
            and (prev is not None)
            and (not self.free)
            and (f >= self.m0)
            and (self.pm is not None)
            and (getattr(self, '_stick_prev', None) is not None)
            and (self.joint.kind in ('revolute', 'prismatic'))
        ):
            try:
                self._stick_f = int(f)
                stick_ = self._stick_test2(prev, P, tr_b, delta, theta_f, mu, J0, is_r)
            except Exception as exc_st:
                stick_ = dict(mode='error', theta=None, held=False, error=f'{type(exc_st).__name__}: {str(exc_st)[:160]}')
            if stick_.get('theta') is not None:
                theta_f = float(stick_['theta'])
        if coupled and getattr(self, 'hold', None) and (self.pm is not None):
            lead_ = 0.003 / max(float(self.lever), 0.005) if self.joint.kind == 'revolute' else 0.003
            theta_f = float(self.theta_prev) + float(np.clip(float(theta_presc[f]) - float(self.theta_prev), -lead_, lead_))
        go_f, tr_f = offset_root(go_b, tr_b, delta, is_r, J0) if arm is not None else (go_b, tr_b)
        joint = self.joint
        pose_a = joint.pose(theta_f)
        hp_given = self.hp_cur
        if coupled and getattr(self, 'hold', None) and (self.pm is not None):
            hp_given = self._hold_retrace(f, theta_presc, hp_given, theta_f)
        r = ST.settle(
            go_f,
            hp_given,
            tr_f,
            self.PV,
            self.PF,
            pins=self.pins,
            targets=self.targets,
            is_rhand=is_r,
            mode='learned',
            add_mean=False,
            sdf=self.sdf,
            scale=self.scale,
            mu=mu,
            part_pose=pose_a,
            warm={} if prev is None else prev,
            start_clear=self.kw.get('start_clear'),
            backoff='extend',
            rom=True,
            rom_ref=self.hp_ref,
            **dict(
                posture_ref=dict(
                    kind='ratchet',
                    cur=hp_given,
                    ref=self.hp_ref if getattr(self, '_hp_ratchet', None) is None else self._hp_ratchet,
                )
                if self.posture_reference == 'ratchet'
                else self.hp_ref,
                posture_k=self.finger_posture,
            )
            if self.finger_posture > 0 and self.hp_ref is not None
            else {},
            **dict(hold_digits=list(self._press_Y)) if prev is not None and getattr(self, '_press_Y', None) else {},
            **dict(posture_off=list(self.hold['drive_groups']))
            if coupled and getattr(self, 'hold', None) and (self.pm is not None)
            else {},
        )
        _tq['settle'] = time.perf_counter() - _tq['t1']
        _tq['t2'] = time.perf_counter()
        if r.get('posture_ref_used') is not None:
            self._hp_ratchet = np.asarray(r['posture_ref_used'], float).copy()
        sp = {k: np.asarray(v, float) for k, v in r['settled_pose'].items()}
        ld_info_ = None
        theta_fin = theta_f
        if prev is not None and (coupled or arm is not None):
            delta_h0_ = np.asarray(delta, float).copy()
            theta_fin, delta, solve2, comp2 = balance(
                ST,
                call,
                r,
                go_b,
                tr_b,
                sp['hand_pose'],
                delta,
                theta_f,
                theta_f,
                self.theta_prev,
                self.omega_prev,
                theta_f,
                self.pm,
                mu,
                self.scale,
                self.dt,
                self.lever,
                self.theta_range,
                bool(coupled and (not (stick_ or {}).get('held'))),
                arm,
                delta_frame=delta_frame,
                from_prev=self.angle_from_previous,
            )
            if arm is not None:
                sp['global_orient'], sp['transl'] = offset_root(go_b, tr_b, delta, is_r, J0)
            if coupled and isinstance(stick_, dict) and stick_.get('held') and (self.pm is not None):
                try:
                    tk_hc = ST.Tracker(
                        sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                    )
                    ev_hc = tk_hc.evaluate(sp, part_pose=self.joint.pose(theta_fin), commit=False)
                    mo_hc = self.joint.drive(tk_hc, ev_hc)
                    om_hc = (float(theta_fin) - float(self.theta_prev)) / self.dt
                    al_hc = (om_hc - float(self.omega_prev)) / self.dt
                    lim_hc = self._alpha_lim()
                    al_hc = float(np.clip(al_hc, -lim_hc, lim_hc))
                    need_hc = float(self.pm.tau_req(float(theta_fin), om_hc, al_hc))
                    ex_hc = abs(need_hc - float(mo_hc['drive_normal'])) - float(mo_hc['friction_capacity'])
                    info_hc = dict(
                        drive=round(float(mo_hc['drive_total']), 3),
                        drive_normal=round(float(mo_hc['drive_normal']), 3),
                        need=round(need_hc, 4),
                        capacity=round(float(mo_hc['friction_capacity']), 3),
                        excess=round(ex_hc, 3),
                    )
                    if ex_hc > 0:
                        theta_fin, delta, solve2, comp2 = balance(
                            ST,
                            call,
                            r,
                            go_b,
                            tr_b,
                            sp['hand_pose'],
                            delta_h0_,
                            theta_f,
                            theta_f,
                            self.theta_prev,
                            self.omega_prev,
                            theta_f,
                            self.pm,
                            mu,
                            self.scale,
                            self.dt,
                            self.lever,
                            self.theta_range,
                            True,
                            arm,
                            delta_frame=delta_frame,
                            from_prev=self.angle_from_previous,
                        )
                        if arm is not None:
                            sp['global_orient'], sp['transl'] = offset_root(go_b, tr_b, delta, is_r, J0)
                        info_hc['broken'] = True
                        info_hc['theta_after'] = round(
                            float(np.degrees(theta_fin)) if self.joint.kind == 'revolute' else float(theta_fin) * 1000.0, 3
                        )
                        stick_['held'] = False
                        stick_['mode'] = str(stick_.get('mode')) + '-broken'
                    stick_['hold_check'] = info_hc
                except Exception as exc_hc:
                    stick_['hold_check'] = dict(error=f'{type(exc_hc).__name__}: {str(exc_hc)[:120]}')
            if (
                coupled
                and isinstance(stick_, dict)
                and (stick_.get('theta_stick') is not None)
                and (not stick_.get('held'))
                and (self.pm is not None)
                and (self.joint.kind in ('revolute', 'prismatic'))
            ):
                try:
                    tp_o = np.asarray(self.theta_presc, float)
                    n_o = len(tp_o)
                    dir_o = float(np.sign(tp_o[-1] - tp_o[min(self.m0, n_o - 1)])) or 1.0
                    ts_o = float(stick_['theta_stick'])
                    th_hand_o = float(np.radians(ts_o)) if self.joint.kind == 'revolute' else ts_o * 0.001
                    tmm_o = 0.002
                    tol_o = (
                        0.002 / max(float(getattr(self, 'lever', 0.0) or 0.0), 0.005) if self.joint.kind == 'revolute' else 0.002
                    )
                    sl_o = 0.01 if self.joint.kind == 'revolute' else 0.001
                    fr_o = 0.05
                    trav_o = abs(float(tp_o[-1]) - float(tp_o[min(self.m0, n_o - 1)]))
                    sl_o = min(sl_o, 0.05 * trav_o)
                    tol_o = min(tol_o, max(sl_o, 0.05 * trav_o))
                    lim_o = th_hand_o + dir_o * tol_o
                    cap_o = float(tp_o[int(min(max(int(f), 0), n_o - 1))]) + dir_o * sl_o
                    if dir_o * (lim_o - cap_o) > 0.0:
                        lim_o = cap_o if dir_o * (th_hand_o - cap_o) <= 0.0 else th_hand_o
                    if dir_o * (float(theta_fin) - lim_o) > 1e-09:
                        tau_s_o = float(self.pm.tau_req(float(theta_fin), 0.0, 0.0))
                        tc_o = abs(float(getattr(self.pm, 'tau_c', 0.0) or 0.0))
                        drives_o = dir_o * tau_s_o < -tc_o
                        q_o = (lambda v: float(np.degrees(v))) if self.joint.kind == 'revolute' else lambda v: float(v) * 1000.0
                        info_o = dict(
                            before=round(q_o(theta_fin), 3),
                            hand=round(ts_o, 3),
                            limit=round(q_o(lim_o), 3),
                            static_load=round(tau_s_o, 4),
                            coulomb=round(tc_o, 4),
                            drives=bool(drives_o),
                        )
                        if not drives_o:
                            lo_o, hi_o = self.theta_range
                            th_new_o = float(np.clip(lim_o, lo_o, hi_o))
                            theta_fin, delta, solve2, comp2 = balance(
                                ST,
                                call,
                                r,
                                go_b,
                                tr_b,
                                sp['hand_pose'],
                                delta_h0_,
                                th_new_o,
                                th_new_o,
                                self.theta_prev,
                                self.omega_prev,
                                th_new_o,
                                self.pm,
                                mu,
                                self.scale,
                                self.dt,
                                self.lever,
                                self.theta_range,
                                False,
                                arm,
                                delta_frame=delta_frame,
                                from_prev=self.angle_from_previous,
                            )
                            if arm is not None:
                                sp['global_orient'], sp['transl'] = offset_root(go_b, tr_b, delta, is_r, J0)
                            info_o['after'] = round(q_o(theta_fin), 3)
                        stick_['overrun'] = info_o
                except Exception as exc_o:
                    stick_['overrun'] = dict(error=f'{type(exc_o).__name__}: {str(exc_o)[:120]}')
        self.delta = delta
        self._press_stop_info = None
        theta_fin = self._press_stop(f, sp, theta_fin)
        pose_p = joint.pose(theta_fin)
        _tq['balance2'] = time.perf_counter() - _tq['t2']
        _tq['t3'] = time.perf_counter()
        tk = ST.Tracker(sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a)
        ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
        yinfo_ = None
        hp_cmd_ = None
        moving_ = abs(float(theta_presc[f]) - float(theta_presc[self.m0])) > (
            np.radians(1.0) if joint.kind == 'revolute' else 0.001
        )
        self._cap_phase = 'manip' if moving_ else None
        _manip_free_ = bool(moving_) and (not getattr(self, 'hold', None))
        self._manip_free_now = _manip_free_
        yr_ = 0.25
        if self._over_caps(ev) or self._ylev:
            prev_lv = dict(self._ylev or {})
            tgt_lv, ybis_ = ({}, None)
            _grip_ = set(getattr(self, 'groups_opp', []) or [])
            _bin_ = set(self._bone_in(ev)) - {'palm'} if _manip_free_ else set()
            _ov_y_ = [g_ for g_ in self._over_caps(ev) if not _manip_free_ or (g_ not in _grip_ and g_ != 'palm') or g_ in _bin_]
            _bcrit_ = _bin_ & _grip_
            if _ov_y_:
                tk2_ = ST.Tracker(
                    sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                )
                _hp_b, ybis_ = self._yield_fingers(
                    tk2_, sp['global_orient'], sp['transl'], sp['hand_pose'], pose_p, ev, bone_groups=_bcrit_
                )
                if ybis_ is not None:
                    tgt_lv = {
                        g_: float(v_)
                        for g_, v_ in (ybis_.get('level') or {}).items()
                        if not _manip_free_ or (g_ not in _grip_ and g_ != 'palm') or g_ in _bin_
                    }
            app_lv = {}
            for g_ in sorted(set(prev_lv) | set(tgt_lv)):
                t_ = float(tgt_lv.get(g_, 1.0))
                p_ = float(prev_lv.get(g_, 1.0))
                a_ = min(max(t_, p_ - 0.25), p_ + 0.25)
                if a_ < 0.999999:
                    app_lv[g_] = a_
            self._ylev = app_lv
            _rose_ = [g_ for g_ in prev_lv if g_ not in app_lv and float(prev_lv.get(g_, 1.0)) < 0.999999]
            if app_lv or _rose_:
                hp_cmd_ = np.asarray(sp['hand_pose'], float).reshape(-1).copy()
                h3_ = hp_cmd_.reshape(15, 3).copy()
                for g_, a_ in app_lv.items():
                    for j_ in GROUPS[g_]:
                        h3_[j_ - 1] = h3_[j_ - 1] * a_
                sp['hand_pose'] = h3_.reshape(-1)
                tk = ST.Tracker(
                    sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                )
                ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                _rc_ = [
                    g_
                    for g_ in self._bone_in(ev)
                    if g_ in app_lv and app_lv[g_] > float(prev_lv.get(g_, 1.0)) + 1e-06 or g_ in _rose_
                ]
                if _rc_:
                    for g_ in _rc_:
                        app_lv[g_] = float(prev_lv.get(g_, app_lv.get(g_, 1.0)))
                    self._ylev = app_lv
                    h3_ = hp_cmd_.reshape(15, 3).copy()
                    for g_, a_ in app_lv.items():
                        for j_ in GROUPS[g_]:
                            h3_[j_ - 1] = h3_[j_ - 1] * a_
                    sp['hand_pose'] = h3_.reshape(-1)
                    tk = ST.Tracker(
                        sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                    )
                    ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                    yinfo_reclose_ = sorted(_rc_)
                else:
                    yinfo_reclose_ = None
            guard_c_ = None
            if app_lv:
                over_g_ = [
                    g_
                    for g_ in self._over_caps(ev)
                    if g_ in app_lv
                    and abs(float(tgt_lv.get(g_, 1.0)) - app_lv[g_]) > 1e-06
                    and (not _manip_free_ or (g_ not in _grip_ and g_ != 'palm') or g_ in _bin_)
                ]
                if over_g_:
                    guard_c_ = {
                        g_: dict(
                            rate_level=round(app_lv[g_], 3),
                            level=round(float(tgt_lv.get(g_, 1.0)), 3),
                            n_rate=round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1),
                        )
                        for g_ in over_g_
                    }
                    held_ = []
                    for g_ in over_g_:
                        t_ = float(tgt_lv.get(g_, 1.0))
                        p_ = float(prev_lv.get(g_, 1.0))
                        if _manip_free_ and app_lv[g_] > p_ + 1e-06 and (p_ < 0.999999):
                            app_lv[g_] = p_
                            held_.append(g_)
                            guard_c_[g_]['held'] = round(p_, 3)
                        elif t_ < 0.999999:
                            app_lv[g_] = t_
                        else:
                            app_lv.pop(g_, None)

                    def _apply_eval_():
                        h3_ = hp_cmd_.reshape(15, 3).copy()
                        for g_, a_ in app_lv.items():
                            for j_ in GROUPS[g_]:
                                h3_[j_ - 1] = h3_[j_ - 1] * a_
                        sp['hand_pose'] = h3_.reshape(-1)
                        tk_ = ST.Tracker(
                            sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                        )
                        return (tk_, tk_.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False))

                    tk, ev = _apply_eval_()
                    still_ = [
                        g_
                        for g_ in held_
                        if g_ in self._over_caps(ev) and (not (g_ in _bcrit_ and float(tgt_lv.get(g_, 1.0)) >= 0.999999))
                    ]
                    if still_:
                        for g_ in still_:
                            t_ = float(tgt_lv.get(g_, 1.0))
                            if t_ < 0.999999:
                                app_lv[g_] = t_
                            else:
                                app_lv.pop(g_, None)
                            guard_c_[g_]['held_over'] = True
                        tk, ev = _apply_eval_()
                    self._ylev = app_lv
                    for g_ in over_g_:
                        guard_c_[g_]['n'] = round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1)
            yinfo_ = dict(
                ybis_ or {},
                rate=0.25,
                guard=guard_c_,
                target={g_: round(v_, 3) for g_, v_ in tgt_lv.items()},
                bone_in=sorted(_bin_),
                reclose_held=locals().get('yinfo_reclose_') if app_lv else None,
                prev={g_: round(v_, 3) for g_, v_ in prev_lv.items()},
                applied={g_: round(v_, 3) for g_, v_ in app_lv.items()},
                changed=bool(app_lv),
                phase='manip' if moving_ else 'grasp',
                after={g_: round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1) for g_ in app_lv},
            )
        elif self._over_caps(ev) and (not _manip_free_):
            tk2_ = ST.Tracker(
                sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
            )
            hp_y_, yinfo_ = self._yield_fingers(tk2_, sp['global_orient'], sp['transl'], sp['hand_pose'], pose_p, ev)
            if yinfo_ is not None and yinfo_.get('changed'):
                hp_cmd_ = np.asarray(sp['hand_pose'], float).reshape(-1).copy()
                sp['hand_pose'] = np.asarray(hp_y_, float).reshape(-1)
                tk = tk2_
                ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                yinfo_['after'] = {
                    g_: round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1) for g_ in yinfo_['groups']
                }
            if yinfo_ is not None:
                yinfo_['phase'] = 'manip' if moving_ else 'grasp'
        if f == self.m0 and self._over_caps(ev):
            pm_ = getattr(self, '_out_pm', None)
            if pm_ is None:
                pm_ = self._out_pm = PadModel(ST, is_r, self.scale)
            fld_ = ST._grid(*self.sdf) if isinstance(self.sdf, tuple) else self.sdf
            Ro_, to_ = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
            sdo_ = lambda x: fld_.query((x - to_) @ Ro_)[0]
            relo_ = pm_.rel_of(sp['global_orient'], sp['hand_pose'])
            rooto_ = pm_.root_t(sp['transl'])
            seato_ = pm_.rel_of(np.zeros(3), self.hp_seat)
            over0_ = self._over_caps(ev)
            exc0_ = sum((float(ev['groups'][g_].get('normal_n') or 0.0) - self._cap_of(g_) for g_ in over0_))
            io_ = {}
            for g_ in over0_:
                if g_ != 'palm':
                    relo_, io_[g_] = digit_out(pm_, g_, relo_, rooto_, sdo_, seat=seato_)
            if io_:
                tk4_ = ST.Tracker(
                    sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                )
                spo_ = dict(sp, hand_pose=pm_.hp_of(relo_))
                ev4_ = tk4_.evaluate(spo_, part_pose=pose_p, commit=False)
                exc1_ = sum((float(ev4_['groups'][g_].get('normal_n') or 0.0) - self._cap_of(g_) for g_ in self._over_caps(ev4_)))
                if exc1_ < exc0_:
                    sp['hand_pose'] = spo_['hand_pose']
                    tk = tk4_
                    ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                yinfo_ = dict(
                    yinfo_ or {}, m0_digit_out=dict(io_, excess_n=[round(exc0_, 1), round(exc1_, 1)], used=bool(exc1_ < exc0_))
                )
        if f == self.m0 and self._over_caps(ev):
            P_start_ = np.asarray(self.Wt[self.fa], float)
            seg_ = P_start_[:3, 3] - np.asarray(self.Wt[f], float)[:3, 3]
            if float(np.linalg.norm(seg_)) >= 0.005:
                tk3_ = ST.Tracker(
                    sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                )
                v_m0, ev_m0, ri_m0 = self._yield_root(
                    tk3_,
                    sp['global_orient'],
                    sp['transl'],
                    sp['hand_pose'],
                    pose_p,
                    ev,
                    u_dir=seg_ / np.linalg.norm(seg_),
                    max_mm=min(float(np.linalg.norm(seg_)) * 1000.0, 10.0),
                    iters=6,
                )
                if v_m0 is not None:
                    sp['transl'] = np.asarray(sp['transl'], float) + v_m0
                    self.delta = np.asarray(self.delta, float).copy()
                    self.delta[3:] = self.delta[3:] + v_m0
                    tk = tk3_
                    ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                yinfo_ = dict(
                    yinfo_ or {},
                    m0_root=dict(ri_m0, moved_mm=None if v_m0 is None else round(float(np.linalg.norm(v_m0)) * 1000.0, 2)),
                )
        if f > self.m0 and self._over_caps(ev) and (not _manip_free_):
            tk4_ = ST.Tracker(
                sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
            )
            v_c, ev_c, ri_c = self._yield_root(
                tk4_, sp['global_orient'], sp['transl'], sp['hand_pose'], pose_p, ev, max_mm=5.0, iters=5
            )
            if v_c is not None:
                sp['transl'] = np.asarray(sp['transl'], float) + v_c
                self.delta = np.asarray(self.delta, float).copy()
                self.delta[3:] = self.delta[3:] + v_c
                tk = tk4_
                ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
            yinfo_ = dict(
                yinfo_ or {},
                contact_root=dict(
                    ri_c,
                    moved_mm=None if v_c is None else round(float(np.linalg.norm(v_c)) * 1000.0, 2),
                    after={
                        g_: round(float((ev['groups'].get(g_) or {}).get('normal_n') or 0.0), 1) for g_ in ri_c.get('over') or []
                    },
                ),
            )
        if f > self.m0 and _manip_free_ and self._bone_in(ev):
            tk5_ = ST.Tracker(
                sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
            )
            v_b, ev_b, ri_b = self._yield_root(
                tk5_, sp['global_orient'], sp['transl'], sp['hand_pose'], pose_p, ev, max_mm=5.0, iters=5, crit=self._bone_in
            )
            if v_b is not None:
                sp['transl'] = np.asarray(sp['transl'], float) + v_b
                self.delta = np.asarray(self.delta, float).copy()
                self.delta[3:] = self.delta[3:] + v_b
                tk = tk5_
                ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
            yinfo_ = dict(
                yinfo_ or {},
                bone_root=dict(ri_b, moved_mm=None if v_b is None else round(float(np.linalg.norm(v_b)) * 1000.0, 2)),
            )
        if f > self.m0 and _manip_free_ and self._over_allow(ev):
            tk6_ = ST.Tracker(
                sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
            )
            v_j, ev_j, ri_j = self._yield_root_jam(
                tk6_, sp['global_orient'], sp['transl'], sp['hand_pose'], pose_p, ev, max_mm=5.0
            )
            if v_j is not None:
                sp['transl'] = np.asarray(sp['transl'], float) + v_j
                self.delta = np.asarray(self.delta, float).copy()
                self.delta[3:] = self.delta[3:] + v_j
                tk = tk6_
                ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
            yinfo_ = dict(
                yinfo_ or {},
                jam_root=dict(ri_j or {}, moved_mm=None if v_j is None else round(float(np.linalg.norm(v_j)) * 1000.0, 2)),
            )
        self._cap_phase = None
        self._rate_info = None
        _rate_ = 10.0
        _hp_last = getattr(self, 'hp_final_last', None)
        if _hp_last is not None and f > self.m0:
            _Ra = Rot.from_rotvec(np.asarray(_hp_last, float).reshape(15, 3))
            _Rb = Rot.from_rotvec(np.asarray(sp['hand_pose'], float).reshape(15, 3))
            _d = _Ra.inv() * _Rb
            _ang = np.degrees(_d.magnitude())
            if np.any(_ang > 10.000001):
                _hp_pre = np.asarray(sp['hand_pose'], float).copy()
                _sc = np.minimum(1.0, 10.0 / np.maximum(_ang, 1e-09))
                sp['hand_pose'] = (_Ra * Rot.from_rotvec(_d.as_rotvec() * _sc[:, None])).as_rotvec().reshape(-1)
                tk = ST.Tracker(
                    sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                )
                ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                self._rate_info = dict(
                    joints=[int(j_) for j_ in np.nonzero(_ang > 10.000001)[0]],
                    max_deg=round(float(_ang.max()), 1),
                    limit_deg=10.0,
                )
                _bl = sorted(set(self._bone_in(ev)) - {'palm'})
                if _bl:

                    def _depth_(ev__, gs_):
                        return float(
                            sum(
                                (
                                    max(
                                        0.0,
                                        -float(
                                            (ev__['groups'].get(g__) or {}).get('bone_clearance_mm')
                                            if (ev__['groups'].get(g__) or {}).get('bone_clearance_mm') is not None
                                            else 99.0
                                        ),
                                    )
                                    for g__ in gs_
                                )
                            )
                        )

                    _h3 = np.asarray(sp['hand_pose'], float).reshape(15, 3).copy()
                    _hp3 = _hp_pre.reshape(15, 3)
                    for g__ in _bl:
                        for j__ in GROUPS.get(g__, []):
                            _h3[j__ - 1] = _hp3[j__ - 1]
                    _sp_t = dict(sp, hand_pose=_h3.reshape(-1))
                    _tk_t = ST.Tracker(
                        sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                    )
                    _ev_t = _tk_t.evaluate(_sp_t, part_pose=pose_p, commit=False, return_skin=False)
                    d0_, d1_ = (_depth_(ev, _bl), _depth_(_ev_t, _bl))
                    if d1_ < d0_ - 0.1:
                        sp['hand_pose'] = _sp_t['hand_pose']
                        tk = ST.Tracker(
                            sdf=self.sdf, is_rhand=is_r, scale=self.scale, mu=mu, history=r['history'], history_part_pose=pose_a
                        )
                        ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                    self._rate_info['bone_exempt'] = dict(
                        digits=_bl, depth_mm=round(d0_, 2), exempt_depth_mm=round(d1_, 2), used=bool(d1_ < d0_ - 0.1)
                    )
        self.hp_final_last = np.asarray(sp['hand_pose'], float).copy()
        if mode == 'coupled' and getattr(self, 'hold', None) and (self.pm is not None):
            self._hold_record(f, theta_presc, float(theta_fin), sp['hand_pose'])
        self._press_anchor(sp, pose_p)
        if getattr(self, '_press_pm', None) is not None:
            self._press_F = {g_: float((v_ or {}).get('normal_n') or 0.0) for g_, v_ in ev['groups'].items()}
        nxt = dict(r)
        nxt['history'] = tk.history(part_pose=pose_p)
        self.hp_cur = sp['hand_pose'] if hp_cmd_ is None else hp_cmd_
        self.root_last = (np.asarray(sp['global_orient'], float).copy(), np.asarray(sp['transl'], float).copy())
        if self.hp_ref is None:
            self.hp_ref = np.asarray(sp['hand_pose'], float).copy()
        mo = joint.drive(tk, ev)
        if self._stick_enabled():
            try:
                nd_st = (ev or {}).get('node') or {}
                if nd_st.get('x') is not None and len(nd_st['x']):
                    fn_st = np.asarray(nd_st['normal_force'], float)
                    self._stick_prev = dict(
                        index=np.asarray(nd_st['index']).copy(),
                        x=np.asarray(nd_st['x'], float).copy(),
                        w=np.linalg.norm(fn_st, axis=1),
                        fn=fn_st.copy(),
                        n=np.asarray(nd_st['normal'], float).copy(),
                        group=np.asarray(nd_st['group']).copy(),
                        names=list(getattr(tk, 'group_names', []) or []),
                        blocked={g_: bool((v_ or {}).get('blocked')) for g_, v_ in (r.get('groups') or {}).items()},
                    )
                else:
                    self._stick_prev = None
            except Exception:
                self._stick_prev = None
        _tq['evaluate'] = time.perf_counter() - _tq['t3']
        nd = ev.get('node') or {}
        has = nd.get('x') is not None and len(nd['x']) > 0
        f_on_part = -np.asarray(nd['force']).sum(0) if has else np.zeros(3)
        xc = np.asarray(nd['x']).mean(0) if has else axis_p
        if has and getattr(self, 'hold', None):
            sel_dl_ = np.isin(nd['group'], [i_ for i_, g_ in enumerate(tk.group_names) if g_ in self.hold['drive_groups']])
            if sel_dl_.any():
                xc = np.asarray(nd['x'])[sel_dl_].mean(0)
        tang = joint.moves(xc)
        tang = tang / max(np.linalg.norm(tang), 1e-12)
        omega = (theta_fin - self.theta_prev) / self.dt
        alpha = (omega - self.omega_prev) / self.dt
        need_model = self.pm.tau_req(theta_fin, omega, alpha) if self.pm is not None else float('nan')
        if mode == 'coupled' or self.tau_tab is None:
            need = need_model
        else:
            need = float(np.interp(f, self.tau_tab['frames'], self.tau_tab['tau_req']))
        grp = {
            g: {
                k: float(v[k]) if isinstance(v.get(k), (int, float, np.floating)) else v.get(k)
                for k in (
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
        side_n = [sum((grp.get(g, {}).get('normal_n', 0.0) or 0.0 for g in side)) for side in self.opposing]
        self._cu_held = bool(min(side_n) >= 0.25) if side_n else True
        qd = np.degrees if joint.kind == 'revolute' else lambda q_: 1000.0 * q_
        row = dict(
            frame=f,
            theta_presc_deg=float(qd(theta_presc[f])),
            theta_deg=float(qd(theta_fin)),
            theta_settle_deg=float(qd(theta_f)),
            lag_deg=float(qd(theta_presc[f] - theta_fin)),
            tau_need=need,
            tau_need_model=need_model,
            drive_total=mo['drive_total'],
            residual=float(mo['drive_total'] - need),
            drive_normal=mo['drive_normal'],
            friction_capacity=mo['friction_capacity'],
            drive_groups=mo['groups'],
            slip_fraction=float(ev.get('slip_fraction', 0.0)),
            sliding=bool(ev.get('sliding', False)),
            penetration_mm=float(ev.get('penetration_mm', 0.0)),
            f_on_part=f_on_part.tolist(),
            f_open=float(f_on_part @ tang),
            lever_m=joint.lever(xc),
            side_normal_n=side_n,
            targets=dict(self.targets),
            groups=grp,
            stop=r['stop'],
            steps=r['steps'],
            settle_groups={g: dict(force_n=v['force_n'], blocked=v['blocked']) for g, v in r['groups'].items()},
            pose=dict(
                global_orient=sp['global_orient'].tolist(), hand_pose=sp['hand_pose'].tolist(), transl=sp['transl'].tolist()
            ),
            seconds=time.perf_counter() - tic,
            solve=solve,
            solve2=solve2,
            t_split={k_: round(v_, 2) for k_, v_ in _tq.items() if not k_.startswith('t')},
            offset_rot_deg=np.degrees(delta[:3]).tolist(),
            offset_trans_mm=(delta[3:] * 1000.0).tolist(),
            offset_rot_deg_norm=float(np.degrees(np.linalg.norm(delta[:3]))),
            offset_trans_mm_norm=float(np.linalg.norm(delta[3:]) * 1000.0),
            wrist_margin_used=None if arm is None else arm.margin_used(delta),
            offset_solve=comp2 or comp,
            wrist=arm.report(delta) if limits else None,
        )
        if getattr(self, '_rate_info', None):
            row['finger_rate'] = self._rate_info
        if getattr(self, '_press_info', None):
            row['press'] = self._press_info
        if getattr(self, '_press_stop_info', None):
            row['press_stop'] = self._press_stop_info
        if yinfo_ is not None:
            row['finger_yield'] = yinfo_
        if getattr(self, '_cu_info', None) is not None:
            row['catchup'] = self._cu_info
        alpha_ = None
        if self.free:
            Rl_, tl_ = pose_p
            sup_ = lid_state in ('start', 'rest')
            F_n, T_n = self._lid_need(f, theta_f)
            c_ = Rl_ @ np.asarray(self.joint.com_rest, float) + tl_
            nn_, alpha_lo_ = (0, None)
            if self.lid_drop_frame is None and lid_state != 'rest':
                try:
                    alpha_, nn_ = grasp_hold_alpha(nd if has else None, F_n, T_n, c_, mu=self.mu)
                    alpha_lo_, _ = grasp_hold_alpha(nd if has else None, F_n, T_n, c_, mu=0.5 * self.mu)
                except Exception as exc_:
                    alpha_, nn_ = (None, -1)
                    row['lid_hold_error'] = f'{type(exc_).__name__}: {str(exc_)[:120]}'
                _sg_max = 4.0
                if (
                    not sup_
                    and lid_state == 'air'
                    and (alpha_ is not None)
                    and (alpha_ < 1.0)
                    and (float(np.linalg.norm(F_n)) > 1e-06)
                ):
                    try:
                        used_sg = float(getattr(self, 'lid_sag_mm', 0.0) or 0.0)
                        u_sg = -np.asarray(F_n, float) / float(np.linalg.norm(F_n))
                        tried_sg, hit_sg = ([], None)
                        for s_sg in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
                            if used_sg + s_sg > 4.000000001:
                                break
                            tk_sg = ST.Tracker(
                                sdf=self.sdf,
                                is_rhand=is_r,
                                scale=self.scale,
                                mu=mu,
                                history=r['history'],
                                history_part_pose=pose_a,
                            )
                            pp_sg = (np.asarray(Rl_, float), np.asarray(tl_, float) + 0.001 * s_sg * u_sg)
                            ev_sg = tk_sg.evaluate(sp, part_pose=pp_sg, commit=False)
                            nd_sg = ev_sg.get('node') or {}
                            h_sg = nd_sg.get('x') is not None and len(nd_sg['x']) > 0
                            a_sg, n_sg = grasp_hold_alpha(nd_sg if h_sg else None, F_n, T_n, c_ + 0.001 * s_sg * u_sg, mu=self.mu)
                            tried_sg.append([s_sg, round(float(a_sg), 3)])
                            if a_sg >= 1.0:
                                hit_sg = (s_sg, pp_sg, a_sg, n_sg)
                                break
                        info_sg = dict(alpha_before=round(float(alpha_), 3), tried=tried_sg, total_mm=round(used_sg, 2), mm=0.0)
                        if hit_sg is not None:
                            s_sg, pp_sg, a_sg, n_sg = hit_sg
                            self._lid_set_pose(float(theta_fin), pp_sg[0], pp_sg[1])
                            pose_p = joint.pose(theta_fin)
                            Rl_, tl_ = pose_p
                            c_ = Rl_ @ np.asarray(self.joint.com_rest, float) + tl_
                            tk = ST.Tracker(
                                sdf=self.sdf,
                                is_rhand=is_r,
                                scale=self.scale,
                                mu=mu,
                                history=r['history'],
                                history_part_pose=pose_a,
                            )
                            ev = tk.evaluate(sp, part_pose=pose_p, commit=True, return_skin=False)
                            nd = ev.get('node') or {}
                            has = nd.get('x') is not None and len(nd['x']) > 0
                            nxt['history'] = tk.history(part_pose=pose_p)
                            alpha_, nn_ = grasp_hold_alpha(nd if has else None, F_n, T_n, c_, mu=self.mu)
                            alpha_lo_, _ = grasp_hold_alpha(nd if has else None, F_n, T_n, c_, mu=0.5 * self.mu)
                            grp = {
                                g: {
                                    k: float(v[k]) if isinstance(v.get(k), (int, float, np.floating)) else v.get(k)
                                    for k in (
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
                            row['groups'] = grp
                            row['side_normal_n'] = [
                                sum((grp.get(g, {}).get('normal_n', 0.0) or 0.0 for g in side)) for side in self.opposing
                            ]
                            row['f_on_part'] = (-np.asarray(nd['force']).sum(0) if has else np.zeros(3)).tolist()
                            row['penetration_mm'] = float(ev.get('penetration_mm', 0.0))
                            self.lid_sag_mm = used_sg + s_sg
                            info_sg.update(mm=s_sg, total_mm=round(self.lid_sag_mm, 2), alpha=round(float(alpha_), 3))
                        row['lid_sag'] = info_sg
                    except Exception as exc_sg:
                        row['lid_sag'] = dict(error=f'{type(exc_sg).__name__}: {str(exc_sg)[:160]}')
                held_ = sup_ or (alpha_ is not None and alpha_ >= 1.0)
                self.lid_fail = 0 if held_ else self.lid_fail + 1
                if self.lid_fail >= 2:
                    self.lid_drop_frame = int(f)
                    self.lid_drop_pose = (np.asarray(Rl_, float).copy(), np.asarray(tl_, float).copy())
            if lid_state == 'air' and self.lid_drop_frame is None and (self.lid_rest_pose is None) and (f >= self.m1 - 1):
                cz_ = float(c_[2])
                zs_ = self._lid_support_z(c_)
                self.lid_putdown_gap_mm = max(cz_ - zs_, 0.0) * 1000.0
                Rp_, tp_ = self.joint._path_pose(float(theta_f))
                cp_ = Rp_ @ np.asarray(self.joint.com_rest, float) + tp_
                sh_ = np.r_[c_[:2] - cp_[:2], 0.0]
                self.lid_rest_pose = (Rp_.copy(), tp_ + sh_)
                self.lid_putdown_miss_mm = float(np.linalg.norm(sh_) * 1000.0)
                self.lid_rest_frame = int(f) + 1
            Rpl_, tpl_ = self.joint._path_pose(float(theta_f))
            cpl_ = Rpl_ @ np.asarray(self.joint.com_rest, float) + tpl_
            e_ = np.asarray(self.joint.free_eps, float)
            row.update(
                lid_state=lid_state,
                lid_alpha=alpha_,
                lid_alpha_mu_half=alpha_lo_,
                lid_nodes=nn_,
                lid_supported=sup_,
                lid_dropped=self.lid_drop_frame is not None,
                lid_drop_frame=self.lid_drop_frame,
                lid_rest_frame=self.lid_rest_frame,
                lid_putdown_miss_mm=self.lid_putdown_miss_mm,
                lid_putdown_gap_mm=self.lid_putdown_gap_mm,
                lid_eps=e_.tolist(),
                lid_off_plan_mm=float(np.linalg.norm(c_ - cpl_) * 1000.0),
                lid_com_mm=float(np.linalg.norm(c_ - cpl_) * 1000.0),
                lid_rot_deg=float(np.degrees(np.linalg.norm(e_[:3]))),
                lid_T_world=np.r_[np.c_[Rl_, tl_], [[0.0, 0.0, 0.0, 1.0]]].tolist(),
                lid_need_force_n=np.asarray(F_n, float).tolist(),
                lid_mass_kg=float(self.lid_m),
            )
        out_f = dict(
            mano_vertices_settled_rigid=ev['mano_vertices_rigid'],
            mano_vertices_deformed=ev['mano_vertices_deformed'],
            mano_displacement=(ev['mano_vertices_deformed'] - ev['mano_vertices_rigid']).astype(np.float32),
            mano_pressure_kpa=ev['mano_pressure_kpa'],
            mano_contact=ev['mano_contact'],
        )
        opposing, side_normals, side_pos = (self.opposing, self.side_normals, self.side_pos)
        gi = {g: i for i, g in enumerate(tk.group_names)}
        if has:
            for k_, side in enumerate(opposing):
                sel = np.isin(nd['group'], [gi[g] for g in side if g in gi])
                nv = -np.asarray(nd['normal_force'])[sel].sum(0)
                if np.linalg.norm(nv) > 0.05:
                    side_normals[k_] = nv / np.linalg.norm(nv)
        row['side_normals'] = [None if n is None else np.asarray(n).tolist() for n in side_normals]
        need_next = need
        need_arm = None
        if mode != 'coupled' and self.tau_tab is not None:
            need_next = float(np.interp(f + 1, self.tau_tab['frames'], self.tau_tab['tau_req']))
        elif self.pm is not None:
            ga_arm_ = True
            th_p_ = np.asarray(self.theta_presc, float)
            n_p_ = len(th_p_)
            taus_ = []
            for ff_ in range(f + 1, min(f + 6, n_p_ - 1) + 1):
                om_ = (th_p_[ff_] - th_p_[ff_ - 1]) / self.dt
                om0_ = (th_p_[ff_ - 1] - th_p_[ff_ - 2]) / self.dt if ff_ >= 2 else om_
                taus_.append(float(self.pm.tau_req(float(th_p_[ff_]), om_, (om_ - om0_) / self.dt)))
            if taus_:
                t_ahead_ = max(taus_, key=abs)
                if abs(t_ahead_) > abs(need_next):
                    need_next = t_ahead_
            row['need_ahead'] = float(need_next)
        f_task = need_next / max(row['lever_m'] if has else self.lever, 0.005) * tang
        f_sides = [None] * len(opposing)
        if has:
            w_n = np.linalg.norm(np.asarray(nd['normal_force']), axis=1)
            for k_, side in enumerate(opposing):
                sel = np.isin(nd['group'], [gi[g] for g in side if g in gi])
                if sel.any() and w_n[sel].sum() > 0.05:
                    side_pos[k_] = (np.asarray(nd['x'])[sel] * w_n[sel, None]).sum(0) / w_n[sel].sum()
        for k_ in range(len(opposing)):
            if side_pos[k_] is not None:
                arm_ = joint.moves(side_pos[k_])
                r_ = max(joint.lever(side_pos[k_]), 0.005)
                f_sides[k_] = need_next / (len(opposing) * r_) * arm_ / max(np.linalg.norm(arm_), 1e-12)
        f_sides_arm = f_sides
        if arm is not None:
            wp = root_position(sp['transl'], is_r, J0)
            Fh, Th = (np.zeros(3), np.zeros(3))
            for p_, fs_ in zip(side_pos, f_sides_arm):
                if p_ is not None and fs_ is not None:
                    Fh -= fs_
                    Th -= np.cross(np.asarray(p_) - wp, fs_)
            arm.expect(np.r_[Fh, Th])
        if max(side_n) >= 0.25:
            self.boost = min(max(self.boost + BOOST_GAIN * (self.floor - min(side_n)), 0.0), 8.0)
        law_g, f_task_g, f_sides_g = ('task', f_task, f_sides)
        hold_ = getattr(self, 'hold', None)
        if hold_:
            nd_h_ = (_only_groups(ev, tk, hold_['drive_groups']) or {}).get('node') or {}
            F_d_ = -np.asarray(nd_h_['force'], float).sum(0) if nd_h_.get('x') is not None and len(nd_h_['x']) else np.zeros(3)
            gv_ = np.asarray(hold_['g'], float)
            gv_ = gv_[min(f, len(gv_) - 1)] if gv_.ndim == 2 else gv_
            F_w_ = float(hold_['mass_kg']) * gv_
            law_g, f_task_g, f_sides_g = ('task', -(F_d_ + F_w_), None)
            nd_a_ = (ev or {}).get('node') or {}
            row['hold'] = dict(
                drive_force_n=F_d_.round(3).tolist(),
                weight_n=F_w_.round(3).tolist(),
                load_n=round(float(np.linalg.norm(F_d_ + F_w_)), 3),
                alpha=_hold_alpha(nd_a_, tk, hold_, F_d_, F_w_, nd_h_, mu),
            )
        lid_carry_ = bool(self.free and lid_state in ('start', 'air') and (self.lid_drop_frame is None))
        if lid_carry_:
            law_g, f_task_g, f_sides_g = ('both', np.asarray(F_n, float), None)
        _cap_g = GRIP_CAP_USER if getattr(self, 'hold', None) else 8.0
        _pre_ = False
        if not getattr(self, '_manip_free_now', False):
            th_pl_ = np.asarray(theta_presc, float)
            thr_pl_ = np.radians(1.0) if joint.kind == 'revolute' else 0.001
            for k_pl_ in range(1, 7):
                if abs(float(th_pl_[min(f + k_pl_, len(th_pl_) - 1)]) - float(th_pl_[self.m0])) > thr_pl_:
                    _pre_ = True
                    break
        _gmax_ = None
        if (getattr(self, '_manip_free_now', False) or _pre_) and (not lid_carry_):
            _cap_g = 1000.0
            if _pre_:
                row['grip_preload'] = True
        _tg_prev_ = dict(self.targets)
        self.targets, row['grip'] = grip_targets(
            grp,
            opposing,
            self.targets,
            mu,
            self.margin,
            self.floor,
            group_floor=2.5,
            f_task=f_task_g,
            cap=_cap_g,
            f_net=f_on_part,
            side_normals=side_normals,
            law=law_g,
            boost=self.boost,
            f_task_sides=f_sides_g,
            rise=self.grip_rise,
            loaded=self._grip_loaded(),
        )
        if hold_:
            F_nd_ = float(np.linalg.norm(f_task)) / max(len(hold_['drive_groups']), 1)
            fall_ = 0.25
            if mode == 'coupled' and self.pm is not None:
                Fd_ = sum((float((grp.get(g_) or {}).get('force_n') or 0.0) for g_ in hold_['drive_groups']))
                th_n_ = float(np.asarray(theta_presc, float)[min(int(f) + 1, len(theta_presc) - 1)])
                arm_ = abs(float(mo['drive_total'])) / Fd_ if Fd_ > 0.5 else 0.0
                if arm_ > (0.005 if joint.kind == 'revolute' else 0.05):
                    F_nd_ = abs(float(self.pm.tau_req(th_n_, 0.0, 0.0))) / arm_ / max(len(hold_['drive_groups']), 1)
                th_all_ = np.asarray(theta_presc, float)
                near_ = th_all_[min(int(f) + 1, len(th_all_) - 1) : min(int(f) + 2 + 6, len(th_all_))]
                rest_ = bool(
                    np.abs(near_ - float(th_all_[self.m0])).max() < (np.radians(1.0) if joint.kind == 'revolute' else 0.001)
                )
                if rest_:
                    F_nd_ = 0.0
                fall_ = float(self.grip_rise)
                row['hold_drive'] = dict(force_n=round(Fd_, 2), arm=round(arm_, 4), target_n=round(F_nd_, 2), rest=rest_)
            for g_h_ in hold_['drive_groups']:
                old_ = float(_tg_prev_.get(g_h_, F_nd_))
                self.targets[g_h_] = min(max(max(F_nd_, self.floor), old_ - fall_), old_ + float(self.grip_rise))
        if (
            getattr(self, '_manip_free_now', False)
            and (not lid_carry_)
            and isinstance(stick_, dict)
            and (stick_.get('achievable') is not None)
            and stick_.get('grip_n')
        ):
            mg_sg_ = 1.3
            gmax_sg_ = 60.0
            need_sg_ = max(abs(float(stick_.get('need') or 0.0)), abs(float(row.get('need_ahead') or 0.0)))
            ach_sg_ = float(stick_['achievable'])
            sg_ = dict(need_ref=round(need_sg_, 4), achievable=round(ach_sg_, 4))
            if ach_sg_ <= 1e-06:
                sg_['no_squeeze_helps'] = True
            elif need_sg_ > 1e-06:
                k_sg_ = 1.3 * need_sg_ / ach_sg_
                sg_['k'] = round(k_sg_, 3)
                if k_sg_ > 1.0:
                    app_sg_, cap_sg_ = ({}, False)
                    blk_sg_ = (getattr(self, '_stick_prev', None) or {}).get('blocked') or {}
                    for g_sg_, used_sg_ in (stick_.get('grip_n') or {}).items():
                        if g_sg_ not in self.targets or blk_sg_.get(g_sg_):
                            continue
                        want_sg_ = k_sg_ * float(used_sg_)
                        if want_sg_ > 60.0:
                            want_sg_, cap_sg_ = (60.0, True)
                        lim_sg_ = float(_tg_prev_.get(g_sg_, self.targets[g_sg_])) + float(self.grip_rise)
                        new_sg_ = max(float(self.targets[g_sg_]), min(want_sg_, lim_sg_))
                        if new_sg_ > float(self.targets[g_sg_]) + 1e-09:
                            app_sg_[g_sg_] = round(new_sg_, 2)
                            self.targets[g_sg_] = new_sg_
                    sg_.update(applied=app_sg_, capped=cap_sg_)
            row['stick_grip'] = sg_
        if getattr(self, '_manip_free_now', False) and (not lid_carry_) and isinstance(mo, dict):
            try:
                mg_dg_ = 1.3
                gmax_dg_ = 60.0
                n_dg_ = float(row.get('need_ahead', need) if row.get('need_ahead') is not None else need)
                if abs(n_dg_) > 0.0001:
                    sg_n_ = 1.0 if n_dg_ > 0 else -1.0
                    d_dg_ = sg_n_ * float(mo.get('drive_normal') or 0.0)
                    c_dg_ = float(mo.get('friction_capacity') or 0.0)
                    den_dg_ = c_dg_ / 1.3 + d_dg_
                    dg_ = dict(need=round(n_dg_, 4), drive_normal=round(sg_n_ * d_dg_, 4), capacity=round(c_dg_, 4))
                    if c_dg_ <= 1e-06:
                        dg_['no_contact'] = True
                    elif den_dg_ <= 1e-06:
                        dg_['squeeze_cannot_hold'] = True
                    else:
                        s_dg_ = abs(n_dg_) / den_dg_
                        dg_['s'] = round(s_dg_, 3)
                        if s_dg_ > 1.0:
                            app_dg_ = {}
                            for side_ in opposing:
                                for g_dg_ in side_:
                                    nd_g_ = float((grp.get(g_dg_) or {}).get('normal_n') or 0.0)
                                    if g_dg_ not in self.targets or nd_g_ < 0.25:
                                        continue
                                    want_dg_ = min(s_dg_ * nd_g_, 60.0)
                                    lim_dg_ = float(_tg_prev_.get(g_dg_, self.targets[g_dg_])) + float(self.grip_rise)
                                    new_dg_ = max(float(self.targets[g_dg_]), min(want_dg_, lim_dg_))
                                    if new_dg_ > float(self.targets[g_dg_]) + 1e-09:
                                        app_dg_[g_dg_] = round(new_dg_, 2)
                                        self.targets[g_dg_] = new_dg_
                            dg_['applied'] = app_dg_
                    row['delivered_grip'] = dg_
            except Exception as exc_dg_:
                row['delivered_grip'] = dict(error=f'{type(exc_dg_).__name__}: {str(exc_dg_)[:120]}')
        k_ = None
        if lid_carry_ and alpha_ is not None:
            r_ = (1.0 + self.margin) / max(float(alpha_), 0.001)
            k_prev_ = float(getattr(self, 'lid_k', 1.0))
            if alpha_ < 1.0 + self.margin:
                k_ = min(max(r_, k_prev_ * min(r_, 1.15)), 4.0)
            elif alpha_ < 1.5 + self.margin:
                k_ = k_prev_
            else:
                k_ = max(1.0, k_prev_ * 0.97)
            self.lid_k = k_
            if k_ <= 1.000000001:
                k_ = None
        if k_ is not None:
            cap_f_ = 12.0
            cap_t_ = 25.0
            for g_ in list(self.targets):
                cap_ = 25.0 if g_ == 'thumb' else 12.0
                self.targets[g_] = float(min(self.targets[g_] * k_, max(cap_, self.targets[g_])))
            row['grip']['lid_margin_boost'] = round(k_, 3)
        row['grip']['side_lever_m'] = [None if p_ is None else joint.lever(p_) for p_ in side_pos]
        try:
            lev_b = (
                max(float(row.get('lever_m') or getattr(self, 'lever', 0.0) or 0.0), 0.005) if joint.kind == 'revolute' else 1.0
            )
            nd_ = row.get('need_ahead', need)
            nd_ = float(nd_) if nd_ is not None else 0.0
            self._lb_R = abs(nd_) / lev_b if np.isfinite(nd_) else 0.0
            dr_ = [float((v_ or {}).get('drive_total') or 0.0) for v_ in (mo.get('groups') or {}).values()]
            pos_ = [d_ for d_ in dr_ if d_ > 0.0]
            self._lb_k = int(sum((d_ >= 0.25 * max(pos_) for d_ in pos_))) if pos_ else 1
            if f == self.m0 or not hasattr(self, '_lb_pre'):
                self._lb_pre = max(0.0, -float(row.get('f_open') or 0.0))
                self._lb_grip = {g_ for g_, v_ in grp.items() if float((v_ or {}).get('normal_n') or 0.0) >= 0.5}
            names_ = ('index', 'middle', 'little', 'ring', 'thumb')
            held_ = {
                names_[int(j_) // 3] for j_ in (getattr(self, '_rate_info', None) or {}).get('joints') or [] if 0 <= int(j_) < 15
            }
            self._lb_hold = any(
                (
                    float((grp.get(g_) or {}).get('normal_n') or 0.0) < float(self.targets.get(g_, 0.0) or 0.0) - 0.25
                    for g_ in held_ & set(getattr(self, '_lb_grip', set()) or set())
                )
            )
            pat_s_ = 20
            if f == self.m0 or not hasattr(self, '_lb_stall_run'):
                self._lb_stall_run, self._lb_broke, self._lb_theta0 = (0, False, float(theta_fin))
            brk_s_ = abs(float(theta_fin) - float(self._lb_theta0)) > (np.radians(1.0) if joint.kind == 'revolute' else 0.001)
            if brk_s_:
                self._lb_broke = True
            mode_s_ = stick_.get('mode') if isinstance(stick_, dict) else None
            slip_s_ = mode_s_ in ('slip', 'stick-broken')
            if slip_s_ and (not self._lb_broke):
                self._lb_stall_run += 1
            self._lb_stall = bool(slip_s_ and (not self._lb_broke) and (self._lb_stall_run <= 20))
            push_skip_ = False
            if self._lb_stall and len([sd_ for sd_ in opposing or [] if sd_]) <= 1:
                self._lb_stall, push_skip_ = (False, True)
            if self._lb_stall or push_skip_:
                row['lead_stall'] = dict(run=int(self._lb_stall_run), mode=mode_s_, **{'push_skip': True} if push_skip_ else {})
            win_u_ = 8
            kmax_u_ = 6
            side_n_u_ = [float(sum((float((grp.get(g_) or {}).get('normal_n') or 0.0) for g_ in side_))) for side_ in opposing]
            hist_u_ = getattr(self, '_lb_side_hist', None)
            if f == self.m0 or hist_u_ is None or (hist_u_ and len(hist_u_[-1]) != len(side_n_u_)):
                self._lb_side_hist = []
                self._lb_side_m0 = [n_ >= 0.5 for n_ in side_n_u_]
                self._lb_sep_run = 0
            past_u_ = self._lb_side_hist[-8:]
            dir_u_ = float(np.sign(float(theta_presc[-1]) - float(theta_presc[self.m0]))) or 1.0
            lag_u_ = (float(theta_presc[f]) - float(theta_fin)) * dir_u_
            lagging_u_ = lag_u_ > (np.radians(1.0) if joint.kind == 'revolute' else 0.001)
            sep_sides_u_ = []
            if lagging_u_ and past_u_:
                for k_, n_ in enumerate(side_n_u_):
                    if k_ < len(self._lb_side_m0) and self._lb_side_m0[k_]:
                        mx_ = max((float(h_[k_]) for h_ in past_u_))
                        if mx_ >= 0.5 and n_ < 0.5 * mx_:
                            sep_sides_u_.append(k_)
            self._lb_sep_run = int(getattr(self, '_lb_sep_run', 0)) + 1 if sep_sides_u_ else 0
            held_now_u_ = bool((stick_ or {}).get('held')) if isinstance(stick_, dict) else False
            self._lb_side_hist.append(side_n_u_)
            if sep_sides_u_:
                row['lead_sep'] = dict(
                    sides=sep_sides_u_,
                    side_n=[round(x_, 2) for x_ in side_n_u_],
                    run=int(self._lb_sep_run),
                    held=held_now_u_,
                    shrink=False,
                )
            if getattr(self, '_lb_info', None):
                row['lead_budget'] = dict(self._lb_info, hold_next=bool(self._lb_hold))
        except Exception as e_:
            row['lead_budget_error'] = repr(e_)
        self.rows.append((row, out_f))
        row['stick'] = stick_
        self.prev, self.theta_prev, self.omega_prev = (nxt, theta_fin, omega)
        if self.free:
            self.eps = np.asarray(self.joint.free_eps, float).copy()
            self.lid_pose_prev = pose_p
        if has:
            self.lever = max(row['lever_m'], 0.005)
        self.last_f = f
        if self.verbose:
            gs = ' '.join(
                (
                    f"{g} {grp.get(g, {}).get('normal_n', 0):.1f}/{grp.get(g, {}).get('tangential_n', 0):.1f}N fr {grp.get(g, {}).get('friction_ratio', 0):.2f}"
                    for g in self.groups_opp
                )
            )
            sv = solve2 or solve
            print(
                f"f {f}: theta {row['theta_deg']:.2f} (presc {row['theta_presc_deg']:.2f}, settle {row['theta_settle_deg']:.2f}) need {need:+.3f} drive {mo['drive_total']:+.3f} cap {mo['friction_capacity']:.3f} N m | f_open {row['f_open']:+.2f} N | {gs} | squeeze want {row['grip']['squeeze_wanted_n']:.2f} | slip {row['slip_fraction']:.2f} | {row['seconds']:.1f} s"
                + (
                    ''
                    if sv is None
                    else f" | solve {('stop' if sv['at_stop'] else 'ok' if sv['bracketed'] else 'NO BRACKET')}{(' wide' if sv['widened'] else '')}"
                )
                + (
                    ''
                    if arm is None
                    else f" | offset {row['offset_rot_deg_norm']:.1f} deg {row['offset_trans_mm_norm']:.1f} mm (residual {(comp2 or comp or {}).get('residual_force_n', 0):.2f} N)"
                )
                + (
                    ''
                    if not row.get('wrist')
                    else f" | wrist comfort {row['wrist']['hand']['comfort_margin_deg']:+.0f} rom {row['wrist']['hand']['rom_margin_deg']:+.0f} deg (path {row['wrist']['path']['rom_margin_deg']:+.0f})"
                ),
                flush=True,
            )
        c = root_position(tr_b, is_r, J0)
        Rd = Rot.from_rotvec(delta[:3]).as_matrix()
        Preal = np.eye(4)
        Preal[:3, :3] = Rd @ P[:3, :3]
        Preal[:3, 3] = Rd @ (P[:3, 3] - c) + c + delta[3:]
        flags = dict(
            lost=bool(min(side_n) < 0.25),
            below_floor=bool(min(side_n) < self.floor),
            nail_on_part=any(
                (
                    grp.get(g, {}).get('nail_clearance_mm') is not None and grp[g]['nail_clearance_mm'] <= 0.0
                    for g in self.groups_opp
                )
            ),
            over_8n=bool(row['grip'].get('capped') or any(((grp.get(g, {}).get('force_n') or 0) > 8.0 for g in self.groups_opp))),
            sliding=any((bool(grp.get(g, {}).get('sliding')) for g in self.groups_opp)),
        )
        out_f.update(
            palm_T_world_realized=Preal.astype(np.float64),
            offset_rot=delta[:3].copy(),
            offset_trans=delta[3:].copy(),
            contact_force=np.asarray(ev['force'], float),
            contact_torque=np.asarray(ev['torque'], float),
            wrist_point=root_position(sp['transl'], is_r, J0),
        )
        out = dict(
            frame=f,
            theta_deg=row['theta_deg'],
            theta_presc_deg=row['theta_presc_deg'],
            lag_deg=row['lag_deg'],
            pose=row['pose'],
            palm_T_world_realized=Preal,
            offset_rot=delta[:3].copy(),
            offset_trans=delta[3:].copy(),
            wrist_point=root_position(sp['transl'], is_r, J0),
            contact_force=np.asarray(ev['force'], float),
            contact_torque=np.asarray(ev['torque'], float),
            groups=grp,
            side_normal_n=side_n,
            flags=flags,
            drive=row['drive_total'],
            need=need,
            residual=row['residual'],
            wrist=row['wrist'],
            row=row,
        )
        out.update(out_f)
        return out

    def _palm_of_root(self, Rr, pr):
        """The palm whose root is (rotation, root joint position)."""
        Dr = np.asarray(Rr, float) @ np.asarray(self.R0, float).T
        D = np.eye(4)
        D[:3, :3] = Dr
        D[:3, 3] = np.asarray(pr, float) - Dr @ np.asarray(self.p0, float)
        return D @ self.P0

    def _roots_ahead(self, f, P, n, stop=None, given=None):
        """Roots where the body's palm goes over the next n frames (given, or at constant velocity)."""
        out = []
        Pp = getattr(self, 'P_last', None)
        self.P_last = np.asarray(P, float).copy()
        if n <= 0:
            return out
        V = None if Pp is None else P @ np.linalg.inv(Pp)
        Pk = np.asarray(P, float)
        if given is not None:
            for j, Pg in enumerate(list(given)[: int(n)], start=1):
                if stop is not None and f + j >= stop:
                    break
                out.append(self._root_at(f + j, np.asarray(Pg, float)))
            return out
        for j in range(1, int(n) + 1):
            if stop is not None and f + j >= stop:
                break
            if V is None:
                break
            Pk = V @ Pk
            out.append(self._root_at(f + j, Pk))
        return out

    @staticmethod
    def _bad_groups(ev, clear_mm, touch_n=0.2):
        """The finger groups the part loads beyond touch_n, or whose bone or nail is within clear_mm of it."""
        out = []
        for g, v in ev['groups'].items():
            bc, nc = (v.get('bone_clearance_mm'), v.get('nail_clearance_mm'))
            if (v.get('force_n') or 0.0) > touch_n or (bc is not None and bc < clear_mm) or (nc is not None and nc < clear_mm):
                out.append(g)
        return out

    @staticmethod
    def _caps():
        return dict(thumb=25.0, finger=12.0, finger_manip=15.0, palm=40.0)

    def _cap_of(self, g):
        c = self._caps()
        if g == 'thumb':
            return c['thumb']
        if g == 'palm':
            return c['palm']
        return c['finger_manip'] if getattr(self, '_cap_phase', None) == 'manip' else c['finger']

    def _over_caps(self, ev):
        """The finger groups over their force ceiling."""
        free_ = (getattr(self, 'hold', None) or {}).get('drive_groups', ())
        return [
            g for g, v in ev['groups'].items() if g not in free_ and float((v or {}).get('normal_n') or 0.0) > self._cap_of(g)
        ]

    def _yield_fingers(self, tk, go, tr, hp, pose_p, ev0, iters=5, bone_groups=None):
        """Force-limited fingers: each digit over its ceiling opens toward the flat hand to the most closed level at
        or under its ceiling (bisection, all digits per evaluation)."""
        Rot = self.Rot
        hp = np.asarray(hp, float).reshape(15, 3)
        op = np.zeros((15, 3))
        over = [g for g in self._over_caps(ev0) if g in GROUPS and g != 'palm']
        if not over:
            return (hp, None)
        dl = {}
        for g in over:
            for j in GROUPS[g]:
                dl[j - 1] = (Rot.from_rotvec(hp[j - 1]) * Rot.from_rotvec(op[j - 1]).inv()).as_rotvec()

        def at(levels):
            h = hp.copy()
            for g, s_ in levels.items():
                for j in GROUPS[g]:
                    h[j - 1] = (Rot.from_rotvec(s_ * dl[j - 1]) * Rot.from_rotvec(op[j - 1])).as_rotvec()
            return h

        before = {g: round(float((ev0['groups'].get(g) or {}).get('normal_n') or 0.0), 1) for g in over}
        levels_ = [round(1.0 - 0.05 * k_, 4) for k_ in range(1, 17)]
        done_ = {g: None for g in over}
        best_s = {g: (float(before[g]), 1.0) for g in over}
        n_s = 0
        bone_g_ = set(bone_groups or ()) & set(over)

        def _bdepth_(ev__, g__):
            b__ = (ev__['groups'].get(g__) or {}).get('bone_clearance_mm')
            return 0.0 if b__ is None else max(0.0, -float(b__))

        dmax_ = {g: max(0.5, _bdepth_(ev0, g)) + 0.1 for g in over}
        unsafe_n_ = 0
        deep_g_ = {g for g in bone_g_ if float(before[g]) > 2.0 * self._allow_of(g)}
        for lv_ in levels_:
            todo_ = [g for g in over if done_[g] is None and (lv_ >= 0.499999999 or g in deep_g_)]
            if not todo_:
                break
            ev_ = tk.evaluate(
                dict(global_orient=go, hand_pose=at({g: lv_ for g in todo_}).reshape(-1), transl=tr), part_pose=pose_p
            )
            n_s += 1
            for g in todo_:
                if g in bone_g_:
                    b_ = (ev_['groups'].get(g) or {}).get('bone_clearance_mm')
                    if b_ is None or float(b_) >= -0.5:
                        done_[g] = lv_
                    continue
                if _bdepth_(ev_, g) > dmax_[g]:
                    unsafe_n_ += 1
                    continue
                fg_ = float((ev_['groups'].get(g) or {}).get('normal_n') or 0.0)
                if fg_ < best_s[g][0]:
                    best_s[g] = (fg_, lv_)
                if fg_ <= self._cap_of(g):
                    done_[g] = lv_
        level = {g: done_[g] if done_[g] is not None else 1.0 if g in bone_g_ else best_s[g][1] for g in over}
        return (
            at(level),
            dict(
                groups=over,
                before=before,
                level={g: round(float(level[g]), 3) for g in over},
                under_cap={g: done_[g] is not None for g in over},
                evals=n_s,
                scan=True,
                bone_crit=sorted(bone_g_),
                changed=any((level[g] < 1.0 for g in over)),
                mfa=dict(bone_safe=True, unsafe_levels=unsafe_n_, floor=0.2, deep=sorted(deep_g_)),
            ),
        )

    def _allow_of(self, g):
        """A group's force allowance during the manipulation."""
        c = self._caps()
        base = c['thumb'] if g == 'thumb' else c['palm'] if g == 'palm' else c['finger_manip']
        t = float((getattr(self, 'targets', None) or {}).get(g, 0.0) or 0.0)
        return max(2.0 * base, 2.0 * t + 10.0)

    def _over_allow(self, ev):
        return [
            g for g, v in ((ev or {}).get('groups') or {}).items() if float((v or {}).get('normal_n') or 0.0) > self._allow_of(g)
        ]

    def _excess_allow(self, ev):
        return float(
            sum(
                (
                    max(0.0, float((v or {}).get('normal_n') or 0.0) - self._allow_of(g))
                    for g, v in ((ev or {}).get('groups') or {}).items()
                )
            )
        )

    def _yield_root_jam(self, tk, go, tr, hp, pose_p, ev0, max_mm=5.0):
        """The wrist moved out along the push on the groups over their allowance, by the least distance
        that clears them, when it lowers the excess by at least a tenth and presses no other group harder."""
        over = self._over_allow(ev0)
        if not over:
            return (None, ev0, None)
        fv = np.sum([np.asarray((ev0['groups'].get(g) or {}).get('force_vec', [0.0, 0.0, 0.0]), float) for g in over], axis=0)
        if np.linalg.norm(fv) < 1e-06:
            return (None, ev0, dict(over=over, note='no push direction'))
        u = fv / np.linalg.norm(fv)
        tr = np.asarray(tr, float)
        ex0 = self._excess_allow(ev0)

        def _force_ok(ev_d):
            for g_, v_ in ((ev_d or {}).get('groups') or {}).items():
                n1_ = float((v_ or {}).get('normal_n') or 0.0)
                n0_ = float((((ev0 or {}).get('groups') or {}).get(g_) or {}).get('normal_n') or 0.0)
                t_ = float((getattr(self, 'targets', None) or {}).get(g_, 0.0) or 0.0)
                if n1_ > max(1.5 * n0_, 1.3 * t_) + 5.0:
                    return False
            return True

        cands, n_ev = ([], 0)
        for frac_ in (0.1, 0.2, 0.4, 0.6, 1.0):
            d_ = frac_ * float(max_mm)
            ev_d = tk.evaluate(
                dict(global_orient=go, hand_pose=np.asarray(hp, float).reshape(-1), transl=tr + d_ * 0.001 * u), part_pose=pose_p
            )
            n_ev += 1
            ex_ = self._excess_allow(ev_d)
            if _force_ok(ev_d):
                cands.append((ex_, d_, ev_d))
                if ex_ <= 0.0:
                    break
        if not cands:
            return (None, ev0, dict(over=over, note='presses another group harder', excess_n=round(ex0, 1), evals=n_ev))
        best_ = min(cands, key=lambda c_: (c_[0], c_[1]))
        if best_[0] > ex0 - max(1.0, 0.1 * ex0):
            return (
                None,
                ev0,
                dict(
                    over=over,
                    note='no clear gain',
                    excess_n=round(ex0, 1),
                    excess_best_n=round(best_[0], 1),
                    best_mm=round(best_[1], 2),
                    evals=n_ev,
                ),
            )
        return (
            best_[1] * 0.001 * u,
            best_[2],
            dict(over=over, mm=round(best_[1], 2), excess_n=round(ex0, 1), excess_after_n=round(best_[0], 1), evals=n_ev),
        )

    def _yield_root(self, tk, go, tr, hp, pose_p, ev0, max_mm=20.0, iters=6, u_dir=None, crit=None):
        """The wrist moved out along the push on the overloaded groups by the least distance that brings every
        group to its ceiling."""
        crit_ = crit or self._over_caps
        over = crit_(ev0)
        _gate = crit is not None

        def _bone_total(ev__):
            return float(
                sum(
                    (
                        max(
                            0.0,
                            -float(
                                (v_ or {}).get('bone_clearance_mm') if (v_ or {}).get('bone_clearance_mm') is not None else 99.0
                            ),
                        )
                        for g_, v_ in ev__['groups'].items()
                        if _gate or g_ != 'palm'
                    )
                )
            )

        def _force_ok(ev_d):
            for g_, v_ in ((ev_d or {}).get('groups') or {}).items():
                n1_ = float((v_ or {}).get('normal_n') or 0.0)
                n0_ = float((((ev0 or {}).get('groups') or {}).get(g_) or {}).get('normal_n') or 0.0)
                t_ = float((getattr(self, 'targets', None) or {}).get(g_, 0.0) or 0.0)
                if n1_ > max(1.5 * n0_, 1.3 * t_) + 5.0:
                    return False
            return True

        def _gain_ok(ev_d, d_mm):
            return not _gate or (_bone_total(ev0) - _bone_total(ev_d) >= max(0.2, 0.25 * float(d_mm)) and _force_ok(ev_d))

        if u_dir is not None:
            u = np.asarray(u_dir, float)
        else:
            fv = np.sum([np.asarray((ev0['groups'].get(g) or {}).get('force_vec', [0.0, 0.0, 0.0]), float) for g in over], axis=0)
            if np.linalg.norm(fv) < 1e-06:
                return (None, ev0, dict(over=over, note='no push direction'))
            u = fv / np.linalg.norm(fv)
        tr = np.asarray(tr, float)
        lo, hi, ev_hi, n_ev = (0.0, float(max_mm), None, 0)
        ev_ = tk.evaluate(
            dict(global_orient=go, hand_pose=np.asarray(hp, float).reshape(-1), transl=tr + hi * 0.001 * u), part_pose=pose_p
        )
        n_ev += 1
        if crit_(ev_):

            def excess_(ev__):
                if crit is not None:
                    return _bone_total(ev__)
                return float(
                    sum(
                        (
                            max(0.0, float((v_ or {}).get('normal_n') or 0.0) - self._cap_of(g_))
                            for g_, v_ in ev__['groups'].items()
                        )
                    )
                )

            cands = [(excess_(ev0), 0.0, ev0), (excess_(ev_), hi, ev_)]
            for frac_ in (0.25, 0.5, 0.75):
                d_ = frac_ * hi
                ev_d = tk.evaluate(
                    dict(global_orient=go, hand_pose=np.asarray(hp, float).reshape(-1), transl=tr + d_ * 0.001 * u),
                    part_pose=pose_p,
                )
                n_ev += 1
                cands.append((excess_(ev_d), d_, ev_d))
            best_ = min(cands, key=lambda c_: (c_[0], c_[1]))
            if best_[1] > 0 and (not _gain_ok(best_[2], best_[1])):
                return (
                    None,
                    ev0,
                    dict(
                        over=over,
                        mm=0.0,
                        reached=False,
                        evals=n_ev,
                        note='no clear gain',
                        excess_stay_n=round(cands[0][0], 2),
                        excess_best_n=round(best_[0], 2),
                        best_mm=round(best_[1], 2),
                    ),
                )
            return (
                best_[1] * 0.001 * u if best_[1] > 0 else None,
                best_[2],
                dict(
                    over=over,
                    mm=round(best_[1], 2),
                    reached=False,
                    evals=n_ev,
                    excess_n=round(best_[0], 1),
                    excess_stay_n=round(cands[0][0], 1),
                    excess_full_n=round(cands[1][0], 1),
                ),
            )
        ev_hi = ev_
        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            ev_ = tk.evaluate(
                dict(global_orient=go, hand_pose=np.asarray(hp, float).reshape(-1), transl=tr + mid * 0.001 * u), part_pose=pose_p
            )
            n_ev += 1
            if crit_(ev_):
                lo = mid
            else:
                hi, ev_hi = (mid, ev_)
        if not _gain_ok(ev_hi, hi):
            return (
                None,
                ev0,
                dict(
                    over=over,
                    mm=0.0,
                    reached=True,
                    evals=n_ev,
                    note='clears the fingers but not the hand',
                    total_stay_mm=round(_bone_total(ev0), 2),
                    total_at_mm=round(_bone_total(ev_hi), 2),
                    at_mm=round(hi, 2),
                ),
            )
        return (hi * 0.001 * u, ev_hi, dict(over=over, mm=round(hi, 2), reached=True, evals=n_ev))

    def _natural_frames(self):
        """Per finger joint: MANO's principal rotation axes, the natural range of each component (from the
        joint's anatomical limits and MANO's pose statistics) and the relaxed hand's components."""
        if self._nat_cache is None:
            d_ = read_mano(mano_file('right'))
            C_ = np.asarray(d_['hands_components'], float)
            mean_ = np.asarray(d_['hands_mean'], float)
            m_ = self.ST.hand_regions().model
            Fm, lo, hi = (np.zeros((15, 3, 3)), np.zeros((15, 3)), np.zeros((15, 3)))
            for g_, js_ in GROUPS.items():
                if g_ == 'palm':
                    continue
                kind_ = 'thumb' if g_ == 'thumb' else 'finger'
                for seg_, j_ in enumerate(js_):
                    r_ = j_ - 1
                    _, sv_, vt_ = np.linalg.svd(C_[:, 3 * r_ : 3 * r_ + 3], full_matrices=False)
                    a1, a2 = (vt_[0], vt_[1])
                    if float(a1 @ m_.flexion_axis(g_, seg_)) < 0:
                        a1 = -a1
                    F_ = np.stack([a1, a2, np.cross(a1, a2)])
                    mu_ = F_ @ mean_[3 * r_ : 3 * r_ + 3]
                    Fm[r_] = F_
                    lo[r_] = mu_ - 2.5 * sv_
                    hi[r_] = mu_ + 2.5 * sv_
                    if kind_ == 'finger':
                        fmin_, fmax_ = (self.ST.FLEX_MIN['finger'][seg_], self.ST.FLEX_MAX['finger'][seg_])
                        lo[r_, 0], hi[r_, 0] = (fmin_, fmax_)
            hm_ = np.einsum('jdc,jc->jd', Fm, mean_.reshape(15, 3))
            self._nat_cache = (Fm, lo, hi, hm_)
        return self._nat_cache

    def natural_excess_deg(self, hp, widen=()):
        """Per finger joint, the rotation outside its natural range (deg)."""
        Fm, lo, hi, _ = self._natural_frames()
        sg = np.ones(3) if self.is_r else np.array([1.0, -1.0, -1.0])

        def comp(h_):
            r = np.asarray(h_, float).reshape(15, 3) * sg
            ang = np.linalg.norm(r, axis=1, keepdims=True)
            r = r * np.where(ang < 1e-09, 1.0, (np.remainder(ang + np.pi, 2 * np.pi) - np.pi) / np.maximum(ang, 1e-12))
            return np.einsum('jdc,jc->jd', Fm, r)

        c = comp(hp)
        for w_ in widen:
            if w_ is not None and np.asarray(w_, float).size == 45:
                cw = comp(w_)
                lo, hi = (np.minimum(lo, cw), np.maximum(hi, cw))
        return np.degrees(np.maximum(np.maximum(lo - c, c - hi), 0.0).max(1))

    def meta(self):
        """The report's settings and records of the run."""
        fr = [r['frame'] for r, _ in self.rows]
        fr = [r['frame'] for r, _ in self.rows]
        m__ = dict(
            mode=self.mode,
            mu=self.mu,
            margin=self.margin,
            floor=self.floor,
            joint=self.joint.kind,
            q_unit='deg' if self.joint.kind == 'revolute' else 'mm (theta_* fields)',
            root=self.root_name,
            compliant=self.compliant,
            arm=self.arm_meta,
            theta_range_deg=np.degrees(self.theta_range).tolist(),
            opposing=self.opposing,
            contact_network='cosimulation',
            first_clear=getattr(self, 'first_clear', None),
            part_rest=getattr(self, 'part_rest_info', None),
            first_grip='seat',
            release=dict(frames=self.release_frames, plan=self.release_plan, fixed_grid=self.fixed is not None),
            approach=dict(
                frames=self.approach_frames,
                first=self.fa,
                plan=getattr(self, '_approach_plan_info', None),
                conversion=self.app_conv,
                window=getattr(self, 'app_window', None),
                seat_roll=getattr(self, 'seat_roll', None),
            ),
            conversion=self.conv,
            body_run=self.call['seat'].get('body_run'),
            frames=[fr[0], fr[-1] + 1] if fr else None,
            joint_frame=self._joint_frame_meta(),
        )
        if self.start_depenetration:
            self._meta__start_depen(m__)
        if self.normal_first_release:
            self._meta__normal_first(m__)
        if self.approach_clearance:
            self._meta__approach_clear(m__)
        if self.release_reach:
            self._meta__release_reach(m__)
        if self.part_free or self.angle_from_previous or self.release_at_rest:
            self._meta__part_free(m__)
        if self.unload:
            self._meta__unload(m__)
        if (
            self.release_check
            or bool(self.approach_start)
            or self.approach_check
            or self.approach_rate_limit
            or self.release_joint_check
        ):
            self._meta__checks(m__)
        return m__

    def _hold_dir(self, theta_presc):
        th = np.asarray(theta_presc, float)
        rest = float(th[self.m0])
        d = float(np.sign(th[int(np.argmax(np.abs(th - rest)))] - rest)) or 1.0
        rows = [j - 1 for g in self.hold['drive_groups'] for j in GROUPS[g] if j > 0]
        return (th, rest, d, rows)

    def _hold_record(self, f, theta_presc, theta_fin, hand_pose):
        th, rest, d, rows = self._hold_dir(theta_presc)
        tab = self._drive_tab
        unit = np.radians(1.0) if self.joint.kind == 'revolute' else 0.001
        h = np.asarray(hand_pose, float).reshape(15, 3)[rows].copy()
        x = (float(theta_fin) - rest) * d
        if abs(float(th[int(f)]) - rest) < 0.05 * unit and len(tab) <= 1:
            tab[:] = [(0.0, h)]
        elif tab and x > tab[-1][0] + 0.2 * unit:
            tab.append((x, h))

    def _hold_retrace(self, f, theta_presc, hp, theta_s):
        th, rest, d, rows = self._hold_dir(theta_presc)
        tab = self._drive_tab
        if len(tab) < 2 or (float(th[int(f)]) - float(th[max(int(f) - 1, 0)])) * d >= -1e-09:
            return hp
        q = np.array([t[0] for t in tab])
        x = (float(theta_s) - rest) * d
        i = int(np.clip(np.searchsorted(q, x) - 1, 0, len(q) - 2))
        w = float(np.clip((x - q[i]) / max(q[i + 1] - q[i], 1e-09), 0.0, 1.0))
        h = np.asarray(hp, float).reshape(15, 3).copy()
        h[rows] = (1.0 - w) * tab[i][1] + w * tab[i + 1][1]
        return h.reshape(-1)

    def _stick_enabled(self):
        return not getattr(self, 'hold', None)

    def _stick_test2(self, prev, P, tr_b, delta, theta_bal, mu, J0, is_r):
        """Whether the contacts hold the part (Coulomb stick) with the commanded grip and the hand's motion."""
        joint, Rot = (self.joint, self.Rot)
        sp_ = self._stick_prev
        if sp_ is None or 'fn' not in sp_ or (not len(sp_['x'])):
            return dict(mode='no contact', theta=None, held=False)
        if not self.rows:
            return dict(mode='no previous palm', theta=None, held=False)
        Pref_prev_ = getattr(self, '_stick_Pref_prev', None)
        if Pref_prev_ is not None:
            dT = np.asarray(P, float) @ np.linalg.inv(np.asarray(Pref_prev_, float))
        else:
            Pp = np.asarray(self.rows[-1][1]['palm_T_world_realized'], float)
            dl = np.zeros(6) if delta is None else np.asarray(delta, float)
            c = root_position(tr_b, is_r, J0)
            Rd = Rot.from_rotvec(dl[:3]).as_matrix()
            Pn = np.eye(4)
            Pn[:3, :3] = Rd @ np.asarray(P, float)[:3, :3]
            Pn[:3, 3] = Rd @ (np.asarray(P, float)[:3, 3] - c) + c + dl[3:]
            dT = Pn @ np.linalg.inv(Pp)
        x0 = sp_['x']
        x1 = x0 @ dT[:3, :3].T + dT[:3, 3]
        w = sp_['w']
        u = np.cross(joint.a[None], x0 - joint.p[None]) if joint.kind == 'revolute' else np.tile(joint.a, (len(x0), 1))
        den = float((w * (u * u).sum(1)).sum())
        if den < 1e-12:
            return dict(mode='degenerate', theta=None, held=False)
        dq = float((w * (u * (x1 - x0)).sum(1)).sum()) / den
        lo, hi = self.theta_range
        th_s = float(np.clip(self.theta_prev + dq, lo, hi))
        q = (lambda v: float(np.degrees(v))) if joint.kind == 'revolute' else lambda v: float(v) * 1000.0
        bounded_ = None
        if getattr(self, '_stick_f', None) is not None:
            tp_ = np.asarray(self.theta_presc, float)
            n_ = len(tp_)
            fi_ = int(min(max(self._stick_f, 0), n_ - 1))
            dirp_ = float(np.sign(tp_[-1] - tp_[min(self.m0, n_ - 1)])) or 1.0
            tol_ = 0.01 if joint.kind == 'revolute' else 0.001
            loc_ = np.abs(np.diff(tp_[max(fi_ - 3, 0) : min(fi_ + 4, n_)]))
            step_ = max(2.0 * (float(loc_.max()) if loc_.size else 0.0), tol_)
            th0_ = th_s
            th_s = float(self.theta_prev + np.clip(th_s - self.theta_prev, -step_, step_))
            if dirp_ * (th_s - (tp_[fi_] + dirp_ * tol_)) > 0.0:
                th_s = float(tp_[fi_] + dirp_ * tol_)
            th_s = float(np.clip(th_s, lo, hi))
            if abs(th_s - th0_) > 1e-09:
                bounded_ = round(q(th0_ - th_s), 3)
        ahead_ = (th_s - theta_bal) * (1.0 if dq >= 0.0 else -1.0) <= 0.0
        grp = np.asarray(sp_['group'])
        names = sp_.get('names') or []
        m = np.zeros(len(w))
        used = {}
        for gi in np.unique(grp):
            sel = grp == gi
            ws = float(w[sel].sum())
            if ws <= 1e-09:
                continue
            g = names[int(gi)] if int(gi) < len(names) else str(gi)
            tgt = (self.targets or {}).get(g)
            Tg = ws if tgt is None or (sp_.get('blocked') or {}).get(g) else max(float(tgt), ws)
            m[sel] = Tg * w[sel] / ws
            used[g] = round(Tg, 2)
        d = -sp_['fn'] / np.maximum(w[:, None], 1e-12)
        n = sp_['n']
        push = float((m * (d * u).sum(1)).sum())
        pt = u - (u * n).sum(1, keepdims=True) * n
        cap = float(mu * (m * np.linalg.norm(pt, axis=1)).sum())
        om = (th_s - self.theta_prev) / self.dt
        al_ = (om - self.omega_prev) / self.dt
        al_ = float(np.clip(al_, -self._alpha_lim(), self._alpha_lim()))
        need_s = float(self.pm.tau_req(th_s, om, al_))
        sgn = 1.0 if need_s >= 0.0 else -1.0
        ach = sgn * push + cap
        rho = ach / max(abs(need_s), 1e-06)
        if ahead_:
            if rho >= 1.3:
                th, mode = (th_s, 'hold')
            else:
                th, mode = (None, 'ahead')
        elif rho >= 1.3:
            th, mode = (th_s, 'stick')
        elif rho >= 1.0:
            th, mode = (float(theta_bal + (rho - 1.0) / 0.30000000000000004 * (th_s - theta_bal)), 'partial')
        else:
            th, mode = (None, 'slip')
        return dict(
            mode=mode,
            theta=th,
            held=mode in ('stick', 'partial', 'hold'),
            rho=round(float(rho), 3),
            need=round(need_s, 4),
            bounded=bounded_,
            achievable=round(float(ach), 4),
            push=round(push, 4),
            capacity=round(cap, 4),
            grip_n=used,
            theta_stick=round(q(th_s), 3),
            theta_balance=round(q(theta_bal), 3),
            carried=round(q(dq), 3),
        )

    def _alpha_lim(self):
        """The acceleration scale of the stick test's inertia: twice the plan's largest."""
        al = getattr(self, '_alpha_lim_c', None)
        if al is None:
            tp = np.asarray(self.theta_presc, float)[min(self.m0, len(self.theta_presc) - 1) :]
            if len(tp) >= 3:
                om = np.diff(tp) / self.dt
                acc = np.diff(om) / self.dt
                al = 2.0 * max(float(np.abs(acc).max()), float(np.abs(om).max()) / (10.0 * self.dt), 1e-06)
            else:
                al = 1000.0
            self._alpha_lim_c = al
        return al

    def _bone_in(self, ev):
        """The digits whose finger bone is more than 0.5 mm inside the part."""
        out = []
        for g_, v_ in ((ev or {}).get('groups') or {}).items():
            b_ = (v_ or {}).get('bone_clearance_mm')
            if g_ != 'palm' and b_ is not None and (float(b_) < -0.5):
                out.append(g_)
        return out

    def _grip_loaded(self):
        """The digits that carry a side's grip target."""
        return set(self.pins or {})

    def _joint_frame_meta(self):
        """The joint the part moved on: its axis, its reference position q0 and sign, so that the caller can
        convert the simulated position to the part's motion."""
        try:
            J = self.joint
            return dict(
                kind=str(J.kind),
                q0=float(J.q0),
                q_unit='rad' if J.kind == 'revolute' else 'm',
                axis_point=[float(x) for x in np.asarray(J.p, float).reshape(3)],
                axis_dir=[float(x) for x in np.asarray(J.a, float).reshape(3)],
            )
        except Exception as exc_:
            return dict(error=f'{type(exc_).__name__}: {str(exc_)[:120]}')

    def save(self, out_dir):
        """Writes report.json (meta and one row per frame) and follow.npz (the arrays of every frame) to out_dir."""
        save(out_dir, self.call, self.rows, self.meta())

    def _catchup_palm(self, f, P):
        if not self.press_load:
            return self._catchup_palm__base(f, P)
        Pc = self._catchup_palm__base(f, P)
        self._press_load_info = None
        n_p = getattr(self, '_press_normal', None)
        if (
            n_p is None
            or getattr(self, '_press_pm', None) is None
            or (not getattr(self, 'press_one_sided', False))
            or (self.theta_prev is None)
            or (self.joint.kind not in ('revolute', 'prismatic'))
        ):
            return Pc
        R_, t_ = self.joint.pose(float(self.theta_prev))
        R_, t_ = (np.asarray(R_, float), np.asarray(t_, float))
        n_in = -(R_ @ n_p)
        c_w = R_ @ self._press_point + t_
        tp = self.theta_presc
        dir_ = float(np.sign(float(tp[-1]) - float(tp[self.m0]))) or 1.0
        u = dir_ * np.asarray(self.joint.moves(c_w), float)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        cth = float(np.clip(n_in @ u, -1.0, 1.0))
        sth = float(np.sqrt(max(0.0, 1.0 - cth * cth)))
        mu_e = float(self.mu) / (1.0 + float(self.margin))
        eff = max(cth + mu_e * sth, 0.25)
        R_n = float(getattr(self, '_lb_R', 0.0) or 0.0)
        F_ = getattr(self, '_press_F', None) or {}
        N_now = float(sum((max(0.0, float(v)) for g, v in F_.items() if g in self._press_rows)))
        n_dig = max(1, len(self._press_rows))
        k_load = max(1, sum((1 for g, v in F_.items() if g in self._press_rows and float(v) >= 0.5)))
        N_req = min(R_n / eff, 15.0 * n_dig)
        d_ = float(np.clip((N_req - N_now) / (0.65 * k_load), -1.0, 1.0))
        self._press_offset_mm = float(np.clip(float(getattr(self, '_press_offset_mm', 0.0)) + d_, 0.0, 10.0))
        self._press_load_info = dict(
            theta_deg=round(float(np.degrees(np.arccos(cth))), 1),
            eff=round(eff, 3),
            need_n=round(R_n, 2),
            n_req=round(N_req, 2),
            n_now=round(N_now, 2),
            offset_mm=round(self._press_offset_mm, 2),
        )
        if self._press_offset_mm <= 0.0:
            return Pc
        T = np.eye(4)
        T[:3, 3] = 0.001 * self._press_offset_mm * n_in
        return T @ np.asarray(Pc, float)

    def _init__part_free(self):
        if self.part_free:
            try:
                self._free_part_info = setup_free_part(self)
            except Exception as exc:
                traceback.print_exc()
                self._free_part, self._free_part_info = (
                    None,
                    dict(on=True, applied=False, error=f'{type(exc).__name__}: {str(exc)[:300]}'),
                )
            print(f'free part: {self._free_part_info}', flush=True)

    def _meta__part_free(self, m):
        try:
            if self.part_free:
                rec = dict(getattr(self, '_free_part_info', None) or dict(on=True, applied=False, why='not set up'))
                pf = getattr(self, '_free_part', None)
                if pf:
                    ap = pf.get('approach') or []
                    tp = np.asarray(self.theta_presc, float)
                    dev = [abs(r['theta'] - _q(self, float(tp[min(r['frame'], len(tp) - 1)]))) for r in ap]
                    rec['approach'] = dict(
                        frames=len(ap),
                        contact_frames=[r['frame'] for r in ap if r.get('contact')],
                        max_dev_from_presc=round(max(dev), 4) if dev else None,
                        at_stop_frames=[r['frame'] for r in ap if r.get('at_stop')],
                    )
                    rec['approach_log'] = ap
                    rec['seat'] = pf.get('seat')
                m['part_free'] = rec
            if self.release_at_rest:
                ra = getattr(self, '_rest_state', None)
                m['release_at_rest'] = (
                    dict(why='no frame stepped')
                    if ra is None
                    else dict(
                        m1_plan=ra['m1_plan'],
                        m1=int(self.m1),
                        eps=ra['eps'],
                        travel=ra['travel'],
                        cap=ra['cap'],
                        frames_needed=ra['frames_needed'],
                        decided=ra['decided'],
                        held=ra['extended'],
                        capped=bool((ra['decided'] or {}).get('capped')),
                        unit='deg' if self.joint.kind == 'revolute' else 'mm',
                    )
                )
            if self.angle_from_previous:
                m['angle_from_previous'] = True
        except Exception:
            pass

    def step__part_free(
        self, f, palm_T_world=None, forearm_T_world=None, palm_ref_T_world=None, palm_ahead_T_world=None, palm_path_T_world=None
    ):
        """step() with the part under its own dynamics and the release held until it is at rest."""
        if not (self.part_free or self.angle_from_previous or self.release_at_rest):
            return self.step__press_load(
                f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world
            )
        if not self.release_at_rest or self.release_frames <= 0:
            return self.step__press_load(
                f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world
            )
        ra = rest_state(self)
        if f == self.m1 and ra['decided'] is None and (self.last_f == f - 1):
            rest, dev = at_rest(self, ra)
            if rest or f >= ra['cap']:
                ra['decided'] = dict(
                    frame=int(f),
                    why='at rest' if rest else 'cap: the release needs its frames',
                    capped=bool(not rest),
                    dev=round(dev, 6),
                    speed=part_speed(self, ra),
                    held_frames=len(ra['extended']),
                )
                print(f"release at rest: the release starts at frame {f} (planned {ra['m1_plan']}): {ra['decided']}", flush=True)
            else:
                self.m1, self.release_frames = (int(f + 1), int(self.release_frames - 1))
                P = ra['palm'] if ra['palm'] is not None else np.asarray(self.Wt[ra['m1_plan'] - 1], float)
                out = self.step__press_load(f, P, ra['forearm'], palm_ref_T_world, [P] * self.approach_ahead, None)
                ra['hist'].append((int(f), float(self.theta_prev)))
                ra['extended'].append(dict(frame=int(f), dev=round(dev, 6), speed=part_speed(self, ra)))
                try:
                    (out.get('row') if isinstance(out, dict) else None)['release_at_rest'] = dict(
                        held=True, dev=round(dev, 6), eps=ra['eps']
                    )
                except Exception:
                    pass
                return out
        out = self.step__press_load(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)
        if f < ra['m1_plan']:
            ra['palm'] = np.asarray(self.Wt[f] if palm_T_world is None else palm_T_world, float).copy()
            ra['forearm'] = None if forearm_T_world is None else np.asarray(forearm_T_world, float).copy()
        ra['hist'].append((int(f), float(self.theta_prev)))
        return out

    def _init__checks(self):
        S = _start_state(self)
        self._given_start = None
        if S is not None:
            rec = dict(want_frame=int(S['frame']), fa=int(self.fa), applied=False)
            if int(S['frame']) == int(self.fa) and self.fa < self.m0 and (getattr(self, 'app_hp_start', None) is not None):
                h = np.asarray(S['hand_pose'], float).reshape(-1)
                self.app_hp_start, self.hp_cur = (h.copy(), h.copy())
                rec['applied'] = True
            else:
                rec['why'] = 'the approach window does not start on the given frame'
            self._given_start = rec
            print(f'given approach start: {rec}', flush=True)

    def step(
        self, f, palm_T_world=None, forearm_T_world=None, palm_ref_T_world=None, palm_ahead_T_world=None, palm_path_T_world=None
    ):
        """The next frame. palm_T_world / forearm_T_world: the body's palm and forearm (4 x 4, world; default the
        bundle's); palm_ref_T_world: the palm on the contact's first frame; palm_ahead_T_world: the palms of the next frames (release);
        palm_path_T_world: the palms of every approach frame. Returns the frame's answer: the part's position, the palm the hand reached,
        the skin at the MANO vertices with its contact pressure, the forces, flags and the report row."""
        if not (
            self.release_check
            or bool(self.approach_start)
            or self.approach_check
            or self.approach_rate_limit
            or self.release_joint_check
        ):
            return self.step__unload(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)

        def base():
            return self.step__unload(f, palm_T_world, forearm_T_world, palm_ref_T_world, palm_ahead_T_world, palm_path_T_world)

        chk_on = self.release_joint_check or self.release_check
        out = base()
        if chk_on:
            _runtime_check(self, f)
        return out

    def _meta__checks(self, m):
        try:
            m['checks'] = dict(
                release_check=self.release_check,
                approach_check=self.approach_check,
                approach_rate_limit=self.approach_rate_limit,
                release_joint_check=self.release_joint_check,
            )
            m['approach_start'] = getattr(self, '_given_start', None)
        except Exception:
            pass


def save(out_dir, call, rows, meta):
    """report.json (meta and one row per frame) and follow.npz: per frame the part's position (deg or mm), the settled MANO
    pose, the skin at the 778 MANO vertices (settled rigid and deformed, world), its displacement, contact pressure (kPa) and contact,
    the palm the hand reached, the wrist offset and the contact force and torque."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = [r for r, _ in rows]
    (out / 'report.json').write_text(json.dumps(dict(meta=meta, frames=recs), indent=1, default=float), encoding='utf-8')
    arr = dict(
        frames=np.array([r['frame'] for r in recs]),
        theta_deg=np.array([r['theta_deg'] for r in recs]),
        theta_presc_deg=np.array([r['theta_presc_deg'] for r in recs]),
        global_orient=np.array([r['pose']['global_orient'] for r in recs]),
        hand_pose=np.array([r['pose']['hand_pose'] for r in recs]),
        transl=np.array([r['pose']['transl'] for r in recs]),
        is_rhand=np.array(bool(call['is_rhand'])),
        is_release=np.array([bool(r.get('release', False)) for r in recs]),
        is_approach=np.array([bool(r.get('approach', False)) for r in recs]),
    )
    for key in (
        'mano_vertices_settled_rigid',
        'mano_vertices_deformed',
        'mano_displacement',
        'mano_pressure_kpa',
        'mano_contact',
        'palm_T_world_realized',
        'offset_rot',
        'offset_trans',
        'contact_force',
        'contact_torque',
        'wrist_point',
    ):
        if key in rows[0][1]:
            arr[key] = np.array([np.asarray(o[key]) for _, o in rows])
    if 'skin' in rows[0][1]:
        arr['skin_faces'] = np.asarray(rows[0][1]['skin']['faces'], np.int32)
        arr['skin_mano_rows'] = np.asarray(rows[0][1]['skin']['mano_rows'], np.int32)
        arr['skin_vertices'] = np.array([o['skin']['vertices'] for _, o in rows], np.float32)
        arr['skin_pressure_kpa'] = np.array([o['skin']['pressure_kpa'] for _, o in rows], np.float16)
    np.savez_compressed(out / 'follow.npz', **arr)
