"""Inputs of the hand-part co-simulation for one grasp candidate and one body motion (the bundle).

The bundle is a new folder (an existing one is left untouched) with
  bundle.npz       the body motion as the simulation reads it; world z-up, metres:
                     frames (F,) the body motion's frame ids (30 fps); side; wrist_joint (the active SMPL-X wrist: 20 left, 21 right)
                     W4 (4, 4) world -> the body motion's y-up solver frame (x_solver = W4 x_world)
                     wrist_T_world, wrist_T_solver (F, 4, 4) the wrist joint's global rotation and position
                     palm_T_world, palm_T_solver (F, 4, 4) the hand's root: the palm's rigid motion since the first manipulation frame
                       (the hand vertices skinned more than 0.9 to the wrist, Kabsch) applied to the wrist transform at that frame
                     hand_pose_smplx (F, 45) the active SMPL-X hand pose (axis-angle)
                     body_hand_verts_world (F, 778, 3) the body motion's hand surface in MANO vertex order
                     body_ik_hand_verts_world (F, 778, 3) the same hand posed by the body's own kinematic chain
                     theta (F,) the planned joint value (rad; m for a slide); part_T_world (F, 4, 4) carries the part from the part
                       motion's reference frame to every frame
                     axis_point_world, axis_dir_world (3,) the joint axis, oriented so that a motion of theta - theta[ref] about
                       (along) it reproduces part_T_world
                     path_m0_verts_world (778, 3) the hand path's hand at the first manipulation frame (empty when the path has none)
  wrist_extra.npz  the forearm (SMPL-X elbow joint: forearm_T_world, forearm_T_solver) and the wrist in the convention of
                     fulldexart.hand_simulation.wrist_range: the axes c0 / c1 / c2 per frame (wrist_axes_world, F x 3 x 3) and at rest
                     (wrist_axes_rest), the components (wrist_components_deg, F x 3; wrist_total_deg, F), the room per component toward
                     [negative, positive] before the comfortable range and the range of real wrists (wrist_margin_comfort_deg,
                     wrist_margin_rom_deg, F x 3 x 2; negative: past it), the bands (3 x 2) and their whole-angle limits
  seat.json        the grasp placement: episode (name), cid (grasp candidate id), body_run (as given), segments (frame ranges
                     walk / reach / manipulation / release), side, is_rhand, fem_inputs and grid (the placement's FEM inputs of the
                     deformable hand and its signed distance grid), hand_path_used_for_body (the hand path the body follows), pins
                     (per finger group, the hand vertices on the part), opposing (the finger groups that press against each other),
                     settle_kwargs (the force targets, the scale and the start clearance), checks (consistency of the frames)
  copies of the FEM inputs, the grid and the hand path; seat.json names every file by its name in the bundle folder.

run() is the bundle step: build() (above), the part model (part_model.json + tau_req_world.npz: the part's load along the planned
motion), the sign check of the placement grid (placement_grid_check), the field of the whole moving part (full_grid) and the field of the
fixed parts (fixed_grid, at most FIXED_FIELD_TIMEOUT_S; its release plan field over plan_frames frames after the release), then
.complete once bundle.npz, part_model.json, wrist_extra.npz and the grid are there. It returns a dict:
  status       'ok', or 'failed' (stage: bundle_inputs / part_model / placement_grid_check / full_grid / complete; error: the exception)
  bundle_dir   the bundle folder
  skipped      True when the bundle was already complete (nothing ran)
  far_field    'written', 'validation failed' or 'no walls' (full_grid: no far field; the simulation uses the placement grid alone)
  fixed_field  'written', 'failed' or 'timeout' (no fixed field: the simulation runs without the fixed parts)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from fulldexart import paths
from fulldexart.body_motion import wrist_comfort as WC
from fulldexart.hand_simulation import placement_grid_check, full_grid
from fulldexart.hand_simulation.cosimulation import part_model
from fulldexart.hand_simulation.fixed_grid import PLAN_FRAMES
from fulldexart.hand_simulation.opposition import opposing_for
from fulldexart.priors.models.fk import FK as HFK
from fulldexart.priors.models.decoder import wrist_axes
from fulldexart.scene import episode_frame as EF
from fulldexart.scene import episode_object as EO
from fulldexart.scene.body_model import full_shape_smplx, mano_smplx_vertex_ids
from fulldexart.scene.pose_refinement import body_geometry

FIXED_FIELD_TIMEOUT_S = 900

PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]       # SMPL-X body joint parents


def joint_axis_sign(theta, Tp, axis_p, axis_d, kind, ref=0):
    """The sign s of axis_dir_world = s * axis_d with which the simulation's joint reproduces the planned part motion: the
    simulation poses the part by a rotation of theta - theta[ref] about (axis_p, axis_dir_world) (revolute) or a slide along it
    (prismatic), while Tp (F, 4, 4) carries the reference-frame part to every frame. The hand path orients its axis along the
    motion, while theta is the absolute joint value (it decreases when a part closes). s is the sign with the smaller largest
    displacement error over all frames at two points 0.3 m off the axis; 1 when the part does not move or follows a planned rigid
    path. -> (s, err_plus_m, err_minus_m)"""
    if kind not in ('revolute', 'prismatic'):
        return 1, 0.0, 0.0
    th = np.asarray(theta, float).reshape(-1); Tp = np.asarray(Tp, float)
    if np.abs(th - th[ref]).max() < 1e-9:
        return 1, 0.0, 0.0
    a0 = np.asarray(axis_d, float).reshape(3); a0 = a0 / np.linalg.norm(a0); p = np.asarray(axis_p, float).reshape(3)
    u = np.cross(a0, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(a0, [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u); xs = np.stack([p + 0.3 * u, p + 0.3 * np.cross(a0, u)])
    Ti = np.linalg.inv(Tp[ref])

    def err(a):
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        e = 0.0
        for f in range(len(th)):
            T = Tp[f] @ Ti; d = th[f] - th[ref]
            if kind == 'revolute':
                Rm = np.eye(3) + np.sin(d) * K + (1 - np.cos(d)) * K @ K; xm = (xs - p) @ Rm.T + p
            else:
                xm = xs + d * a
            e = max(e, float(np.linalg.norm(xs @ T[:3, :3].T + T[:3, 3] - xm, axis=1).max()))
        return e
    ep, em = err(a0), err(-a0)
    return (-1 if em < ep else 1), ep, em


def global_rots(go, bp):
    """(F, 22, 3, 3) global rotations of the SMPL-X body joints from global_orient (F, 3) and body_pose (F, 63)."""
    F = len(go); bp = bp.reshape(F, 21, 3)
    out = np.zeros((F, 22, 3, 3))
    for f in range(F):
        G = [None] * 22
        loc = [R.from_rotvec(go[f])] + [R.from_rotvec(bp[f, i]) for i in range(21)]
        for j in range(22):
            G[j] = loc[j] if PAR[j] < 0 else G[PAR[j]] * loc[j]
            out[f, j] = G[j].as_matrix()
    return out


def build(episode, body_run, hand_path, fem_inputs, cid, out):
    """Write the bundle of grasp candidate `cid` into the new folder `out`: `episode` the interaction episode's folder, `body_run`
    the body motion's folder (manipulation_motion_full.npz, prior_motion_report.json, articulation_state.timeline.json),
    `hand_path` the hand path the body follows (npz), `fem_inputs` the placement's FEM inputs of the deformable hand (npz; its
    grid lies next to it). Returns `out`, or None when it exists. The body model and the wrist axes are evaluated at torch's
    float32 default dtype whatever the caller's (restored after)."""
    dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        return _build(episode, body_run, hand_path, fem_inputs, cid, out)
    finally:
        torch.set_default_dtype(dt)


def _build(episode, body_run, hand_path, fem_inputs, cid, out):
    E, d, hp, fem, out = Path(episode), Path(body_run), Path(hand_path), Path(fem_inputs), Path(out)
    if out.exists():
        print('exists, skipped:', out)
        return None
    ep = E.name
    z = np.load(d / 'manipulation_motion_full.npz'); rep = json.loads((d / 'prior_motion_report.json').read_text(encoding='utf-8'))
    side = rep['side']; wj = 21 if side == 'right' else 20
    J = np.asarray(z['smplx_joints'], float); F = len(J)
    G = global_rots(np.asarray(z['global_orient'], float), np.asarray(z['body_pose'], float))
    # check: the elbow -> wrist bone, seen from the elbow's frame, is constant when the chain is right
    ej = wj - 2
    bone = np.einsum('fji,fj->fi', G[:, ej], J[:, wj] - J[:, ej])
    chk = float(np.linalg.norm(bone - bone.mean(0), axis=1).max() * 1000)
    W4 = np.asarray(EF.world_to_solver(E), float); Wi = np.linalg.inv(W4)
    Ts = np.tile(np.eye(4), (F, 1, 1)); Ts[:, :3, :3] = G[:, wj]; Ts[:, :3, 3] = J[:, wj]
    Tw = np.einsum('ij,fjk->fik', Wi, Ts)
    rid = np.asarray(mano_smplx_vertex_ids(side))
    Vh = np.asarray(z['smplx_vertices'], float)[:, rid]
    Vh_w = Vh @ Wi[:3, :3].T + Wi[:3, 3]
    hpose = np.asarray(z[f'{side}_hand_pose'], float)
    # the palm's rigid motion on the body's own hand: forward kinematics of the motion's parameters (the stored vertices carry the
    # grasp hand pasted onto the wrist), Kabsch on the hand vertices skinned more than 0.9 to the wrist, from the first
    # manipulation frame on, applied to the wrist transform at that frame
    gender = json.loads(str(z['native_smplx_hand_json'])).get('gender', 'male')
    mdl = full_shape_smplx('cpu', gender)
    bet = torch.tensor(np.asarray(z['production_betas'], np.float32)).reshape(1, -1)[:, :mdl.num_betas]
    T_ = lambda x: torch.tensor(np.asarray(x, np.float32))  # noqa: E731
    prep = dict(model=mdl, betas=bet, left_hand_pose=T_(z['left_hand_pose']), right_hand_pose=T_(z['right_hand_pose']))
    with torch.no_grad():
        Vfk = body_geometry(T_(z['body_pose']), T_(z['global_orient']), T_(z['transl']), prep, return_verts=True).vertices.numpy().astype(np.float64)
    nonhand = np.setdiff1d(np.arange(Vfk.shape[1]), rid)
    fk_chk = float(np.abs(Vfk[:, nonhand] - np.asarray(z['smplx_vertices'], np.float64)[:, nonhand]).max() * 1000)
    palm = np.nonzero(mdl.lbs_weights.detach().numpy()[rid][:, wj] > 0.9)[0]
    m0_ = int(rep['segments']['manipulation'][0])
    P0 = Vfk[m0_, rid][palm]
    Tpalm_s = np.tile(np.eye(4), (F, 1, 1))
    for f in range(F):
        Pf = Vfk[f, rid][palm]
        a_, b_ = P0 - P0.mean(0), Pf - Pf.mean(0)
        U, _, Vt = np.linalg.svd(b_.T @ a_)
        Rr = U @ np.diag([1., 1., float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt
        M_ = np.eye(4); M_[:3, :3] = Rr; M_[:3, 3] = Pf.mean(0) - Rr @ P0.mean(0)
        Tpalm_s[f] = M_ @ Ts[m0_]
    Tpalm_w = np.einsum('ij,fjk->fik', Wi, Tpalm_s)
    Vh_ik_w = Vfk[:, rid] @ Wi[:3, :3].T + Wi[:3, 3]
    dR = [np.degrees(np.linalg.norm(R.from_matrix(Tpalm_s[f][:3, :3] @ Ts[f][:3, :3].T).as_rotvec())) for f in range(F)]
    # the forearm and the wrist's range: the local wrist rotation (hand relative to forearm) as the twist about c0 and the swing's
    # components about c1 / c2 (the motion prior's wrist axes); per frame the three axes in the world (the elbow's global rotation
    # applied to the rest-frame axes), the components and the margins to the comfortable range and the range of real wrists
    axs = wrist_axes(HFK('cpu'), torch.device('cpu'))
    ax_np = axs[side].numpy().astype(np.float64)
    rv_w = torch.tensor(np.asarray(z['body_pose'], np.float64).reshape(F, 21, 3)[:, wj - 1], dtype=torch.float32)
    tw_, dv_, fx_, tot_ = WC.components(rv_w, side, axs)
    comp = np.degrees(np.stack([tw_.numpy(), dv_.numpy(), fx_.numpy()], -1).astype(np.float64))
    G_el = G[:, ej]
    Tf_s = np.tile(np.eye(4), (F, 1, 1)); Tf_s[:, :3, :3] = G_el; Tf_s[:, :3, 3] = J[:, ej]
    Tf_w = np.einsum('ij,fjk->fik', Wi, Tf_s)
    axes_w = np.einsum('ij,fjk,lk->fli', Wi[:3, :3], G_el, ax_np)                 # (F, 3 axes, xyz)
    band = lambda B: np.array(B, np.float64)  # noqa: E731
    mc = np.stack([comp - band(WC.COMFORT[side])[:, 0], band(WC.COMFORT[side])[:, 1] - comp], -1)
    mr = np.stack([comp - band(WC.ROM[side])[:, 0], band(WC.ROM[side])[:, 1] - comp], -1)
    wrist_extra = dict(forearm_T_world=Tf_w, forearm_T_solver=Tf_s, wrist_axes_world=axes_w, wrist_components_deg=comp,
                       wrist_total_deg=np.degrees(tot_.numpy().astype(np.float64)), wrist_margin_comfort_deg=mc, wrist_margin_rom_deg=mr,
                       wrist_comfort_band_deg=band(WC.COMFORT[side]), wrist_rom_band_deg=band(WC.ROM[side]),
                       wrist_comfort_total_max_deg=float(WC.COMFORT_TOTAL[side]), wrist_rom_total_max_deg=float(WC.ROM_TOTAL[side]),
                       wrist_axes_rest=ax_np)
    # check: turning the wrist by 2 deg about axis k in the world moves component k by about 2 deg (the margins' convention)
    f_chk = int(rep['segments']['manipulation'][0])
    chk_ax = []
    for k_ in range(3):
        Lw = R.from_matrix(G_el[f_chk]).inv() * R.from_rotvec(np.radians(2.) * (Wi[:3, :3].T @ axes_w[f_chk, k_])) * R.from_matrix(G_el[f_chk]) * R.from_rotvec(rv_w[f_chk].numpy().astype(np.float64))
        c2_ = WC.components(torch.tensor(Lw.as_rotvec()[None], dtype=torch.float32), side, axs)
        chk_ax.append(round(float(np.degrees(c2_[k_][0].item())) - float(comp[f_chk, k_]), 2))
    tl = json.loads((d / 'articulation_state.timeline.json').read_text(encoding='utf-8'))
    theta = np.array([float(f_['value']) for f_ in tl['frames']])
    Tp, _ = EO.part_frames(E, art_json=d / 'articulation_state.timeline.json')
    # the part's motion relative to the timeline's reference frame (frame 0 unless the timeline names another)
    Tp_rel_w = np.einsum('ij,fjk,kl->fil', Wi, np.einsum('fij,jk->fik', Tp, np.linalg.inv(EO.reference_transform(E, tl, Tp))), W4)
    pz = np.load(hp, allow_pickle=True)
    axis_p, axis_d = np.asarray(pz['axis_point'], float).reshape(3), np.asarray(pz['axis_dir'], float).reshape(3)
    _jt = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8')).get('joint_type', 'revolute')
    _jt = 'path' if tl.get('joint_type') == 'path' else ('prismatic' if str(_jt) == 'prismatic' else 'revolute')
    # the reference frame index: the timeline's reference_frame, or, when it gives the reference as a pose, the frame whose relative
    # transform is the identity
    _ref = int(tl.get('reference_frame', 0) or 0) if tl.get('reference_local_yup') is None else \
        int(np.argmin(np.abs(Tp_rel_w - np.eye(4)).reshape(len(Tp_rel_w), -1).max(1)))
    _s, _ep, _em = joint_axis_sign(theta, Tp_rel_w, axis_p, axis_d, _jt, _ref)
    if _s < 0:
        print(f'{cid}: axis_dir flipped - the joint model misses the planned part motion by {_ep * 1e3:.1f} mm as given, '
              f'{_em * 1e3:.1f} mm flipped', flush=True)
        axis_d = -axis_d
    fz = np.load(fem, allow_pickle=False)
    grid = fem.parent / str(fz['grid_file'])
    gz = np.load(grid, allow_pickle=False)
    pins = json.loads(str(gz['pins_json']))
    out.mkdir(parents=True)
    np.savez_compressed(out / 'wrist_extra.npz', **wrist_extra)
    np.savez_compressed(out / 'bundle.npz', frames=np.arange(F), side=side, wrist_joint=wj, W4=W4,
                        wrist_T_solver=Ts, wrist_T_world=Tw, palm_T_world=Tpalm_w, palm_T_solver=Tpalm_s, hand_pose_smplx=hpose,
                        body_hand_verts_world=Vh_w.astype(np.float32), body_ik_hand_verts_world=Vh_ik_w.astype(np.float32),
                        theta=theta, part_T_world=Tp_rel_w, axis_point_world=axis_p, axis_dir_world=axis_d,
                        path_m0_verts_world=(np.asarray(pz['deformed'][0], np.float32) if 'deformed' in pz.files else np.zeros((0, 3), np.float32)))
    for src in (fem, grid, hp):
        shutil.copy2(src, out / src.name)
    kw = json.loads(str(fz['settle_kwargs']))
    seat = dict(episode=ep, cid=cid, body_run=str(d), hand_path_used_for_body=hp.name, segments=rep['segments'], side=side,
                fem_inputs=fem.name, grid=grid.name,
                pins={k: [int(i) for i in v] for k, v in pins.items()}, opposing=opposing_for(cid, list(kw.get('targets') or {})),
                settle_kwargs={k: kw[k] for k in ('targets', 'scale', 'start_clear') if k in kw}, is_rhand=bool(fz['is_rhand']),
                checks=dict(elbow_wrist_bone_const_mm=round(chk, 3), fk_nonhand_max_mm=round(fk_chk, 3),
                            palm_vs_wrist_joint_deg=dict(max=round(float(np.max(dR)), 2), at_m1=round(float(dR[int(rep['segments']['manipulation'][1])]), 2)),
                            wrist_axis_check_2deg=chk_ax))
    (out / 'seat.json').write_text(json.dumps(seat, indent=1), encoding='utf-8')
    print(f'wrote {out} (F={F}, side {side}, chain check {chk:.3f} mm, pins {sorted(pins)}, opposing {seat["opposing"]})')
    return out


def run(episode, cid, body_run, hand_path, fem_inputs, out, spring_from=None, plan_frames=PLAN_FRAMES, counterbalance_min_kg=0.0):
    """The bundle step of grasp candidate `cid` (arguments as build(); `spring_from`: for the bundle of a replanned motion, the
    first motion's bundle, whose counterbalance the part model keeps; `plan_frames`: frames of the release plan's field, 0 for
    none; `counterbalance_min_kg`: horizontal hinges heavier than this get the gravity counterbalance). Returns the result dict of
    the module docstring; failures are statuses, never exits."""
    out = Path(out)
    res = dict(status='ok', bundle_dir=str(out), skipped=False)
    if (out / '.complete').exists():
        res['skipped'] = True
        return res

    def failed(stage):
        print(traceback.format_exc(), flush=True)
        e = sys.exc_info()[1]
        return dict(res, status='failed', stage=stage, error=f'{type(e).__name__}: {e}')
    try:
        build(episode, body_run, hand_path, fem_inputs, cid, out)
    except Exception:  # noqa: BLE001
        return failed('follow_bundle')
    try:
        part_model.build(out, episode, spring_from=spring_from, counterbalance_min_kg=counterbalance_min_kg)
    except Exception:  # noqa: BLE001
        return failed('part_model')
    try:
        placement_grid_check.fix(out)
    except Exception:  # noqa: BLE001
        return failed('fine_sign_fix')
    try:
        res['far_field'] = full_grid.build(out, episode)
    except Exception:  # noqa: BLE001
        return failed('full_grid')
    # the fixed field in its own process (this repository first on its path): past FIXED_FIELD_TIMEOUT_S, or on any failure, the
    # bundle has no fixed field
    cmd = [sys.executable, '-m', 'fulldexart.hand_simulation.fixed_grid', str(out), '--episode', str(episode), '--plan-frames', str(int(plan_frames))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (paths.REPO, os.environ.get('PYTHONPATH', '')) if p))
    try:
        rc = subprocess.run(cmd, env=env, timeout=FIXED_FIELD_TIMEOUT_S).returncode
        res['fixed_field'] = 'written' if rc == 0 else 'failed'
    except subprocess.TimeoutExpired:
        res['fixed_field'] = 'timeout'
    if not (all((out / f).exists() for f in ('bundle.npz', 'part_model.json', 'wrist_extra.npz')) and any(out.glob('*.grid.npz'))):
        return dict(res, status='failed', stage='complete', error='bundle.npz, part_model.json, wrist_extra.npz or the grid missing')
    (out / '.complete').touch()
    return res


def main():
    ap = argparse.ArgumentParser(description='The hand-part co-simulation inputs of one grasp candidate and one body motion (the bundle step).')
    ap.add_argument('--episode', required=True, help='interaction episode folder')
    ap.add_argument('--candidate', required=True, help='grasp candidate id')
    ap.add_argument('--body-run', required=True, help='folder of the body motion')
    ap.add_argument('--hand-path', required=True, help='hand path the body motion follows (npz)')
    ap.add_argument('--fem-inputs', required=True, help="the grasp placement's FEM inputs of the deformable hand (npz)")
    ap.add_argument('--out', required=True, help='bundle folder')
    ap.add_argument('--spring-from', default=None, help="replanned motion: the first motion's bundle (its counterbalance)")
    ap.add_argument('--plan-frames', type=int, default=PLAN_FRAMES, help="frames after the release covered by the release plan's field (0: none)")
    ap.add_argument('--counterbalance-min-kg', type=float, default=0.0, help='horizontal hinges heavier than this get the gravity counterbalance')
    a = ap.parse_args()
    res = run(a.episode, a.candidate, a.body_run, a.hand_path, a.fem_inputs, a.out, a.spring_from, a.plan_frames, a.counterbalance_min_kg)
    print(json.dumps(res))
    sys.exit(0 if res['status'] == 'ok' else 1)


if __name__ == '__main__':
    main()
