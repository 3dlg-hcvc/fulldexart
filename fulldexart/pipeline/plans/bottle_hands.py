"""Inputs of the deformable hand simulation for both hands of the bimanual bottle opening.

grasp_path: the hand path of a grasp, the verified grasp (the grasp optimization's hand, every grasp group in contact) carried rigidly
by the part's own motion; the kinematic start only, the body is generated toward it and the simulated hand decides what the hand does.

bundles: one simulation input per hand phase, each in a frame where its object moves only by its joint:
  hold/      the holding hand on the bottle, in the bottle's frame (the bottle is static there): the approach APP_HOLD frames before
             the grasp, contact from the grasp to the end (no release)
  stroke{k}/ the closing hand on the cap over twist k, in the bottle's frame with the cap's absolute angle (every twist grips the cap
             at the same place relative to the bottle): the cap turns on its thread along the plan's own path (a path joint, the
             bundle's angle / part pose table); the approach before it (the first: the reach, later: the re-grasp), a short release
             after it; the last twist keeps the cap through its way aside (the frame then follows the cap)
The world of every bundle is the episode's z-up world at rest (the pick and closure episodes share it).

fixed_grid: the object's fixed parts around a release (signed distance, for the simulated release); support_grid: the surface the bottle
stands on as the hold bundle's fixed-part field (the approach planner's keep-out).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy import ndimage
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as R

from fulldexart.body_motion import hand_path as CGP, wrist_comfort as WC
from fulldexart.grasp_synthesis import grasp_fits as GF
from fulldexart.hand_simulation import opposition
from fulldexart.priors.models.fk import FK as HFK
from fulldexart.priors.models.decoder import wrist_axes
from fulldexart.scene import episode_frame as EF, episode_object as EO
from fulldexart.scene.body_model import full_shape_smplx, mano_smplx_vertex_ids
from fulldexart.scene.pose_refinement import body_geometry

PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# the opposing sides of the simulated grasps: the shared rule's fixed sides, and the hold's wraps with the thumb and the palm
# against the four fingers
OPPOSING = dict(power_tripod=opposition.OPPOSING['power_tripod'], small_diameter=opposition.OPPOSING['small_diameter'],
                large_diameter=[['thumb', 'palm'], ['index', 'middle', 'ring', 'little']],
                medium_wrap=[['thumb', 'palm'], ['index', 'middle', 'ring', 'little']])
APP_HOLD, APP_FIRST, REL = 16, 16, 5     # approach frames of the hold and the first twist; release frames after a twist
CAP_TAU_C, CAP_VISC = 0.25, 0.002        # N m (a screw cap turning), N m s / rad


def grasp_path(episode_dir, cid, stance_json, out_dir):
    """The hand path of a grasp candidate: the verified grasp (the fit's hand vertices and native hand parameters) carried rigidly by
    the part's motion (the articulation's frames, world z up, rest = frame 0); the stance from the candidate's stance plan
    (stance_json: the stance step's comfort map, its chosen start). Writes out_dir/grasp_path.npz and report.json (a new folder).
    -> dict(status, path)."""
    E, out = Path(episode_dir), Path(out_dir)
    ep = E.name
    if out.exists():
        return dict(status='exists', path=str(out / 'grasp_path.npz'))
    M, art = CGP.part_motion(E)
    T = len(M)
    axis_p, axis_d = CGP.screw_axis(M[-1])
    fit = GF.fit_dir(E, cid)
    tr = np.load(fit / 'joint_grasp_trace.npz', allow_pickle=True)
    Hv = np.asarray(tr['hand_vertices'][-1], np.float64)                     # world z up, hand model order
    go0 = np.asarray(tr['hand_global_orient'][-1], np.float64).reshape(3)
    tl0 = np.asarray(tr['hand_transl'][-1], np.float64).reshape(3)           # the wrist joint's position
    hp0 = np.asarray(tr['hand_pose'][-1], np.float64).reshape(-1)
    D = np.einsum('tij,vj->tvi', M[:, :3, :3], Hv) + M[:, None, :3, 3]
    go = np.stack([(R.from_matrix(M[t][:3, :3]) * R.from_rotvec(go0)).as_rotvec() for t in range(T)])
    tl = np.einsum('tij,j->ti', M[:, :3, :3], tl0) + M[:, :3, 3]
    sj = json.loads(Path(stance_json).read_text(encoding='utf-8'))
    st = (sj.get('chosen_plan') or {}).get('start') or sj['best_whole_opening']
    xy, hd = np.asarray(st['pelvis_xy'], float), float(np.radians(st['heading_deg']))
    pins_groups = None
    try:
        reg, entry = GF.registry_entry(ep, cid)
        inputs = Path(entry['fem_inputs_dir'])
        fz = np.load(inputs / f'{ep}__{cid}.npz', allow_pickle=False)
        pins_groups = sorted(json.loads(str(np.load(inputs / str(fz['grid_file']), allow_pickle=False)['pins_json'])))
    except Exception as exc:  # noqa: BLE001
        print('  (no pins:', type(exc).__name__, str(exc)[:80], ')')
    groups = np.array(pins_groups or ['thumb', 'index'])
    out.mkdir(parents=True)
    np.savez_compressed(out / 'grasp_path.npz', G=M.copy(), part_motion=M, axis_point=axis_p, axis_dir=axis_d,
                        global_orient=go, hand_pose=np.repeat(hp0[None], T, 0), transl=tl, deformed=D.astype(np.float32),
                        pressure=np.zeros((T, len(Hv)), np.float32), comfort_nats=np.full(T, np.nan), comfort_pct=np.full(T, np.nan),
                        is_rhand=np.array(bool(tr['hand_is_rhand'])), scale=np.array(1.0), engaged=np.ones((T, len(groups)), bool),
                        group_names=groups, stance_xy=np.repeat(xy[None], T, 0), stance_heading=np.full(T, hd),
                        mano_convention=np.array('native_smplx_hand (transl = wrist joint position)'))
    rot = float(np.degrees(np.linalg.norm(R.from_matrix(M[-1][:3, :3]).as_rotvec())))
    (out / 'report.json').write_text(json.dumps(dict(
        version=out.name, method='the verified grasp carried rigidly by the part motion; the hand simulation decides slip, roll and release',
        episode=ep, cid=cid, fit=str(fit), stance=dict(pelvis_xy=xy.tolist(), heading_deg=float(st['heading_deg'])),
        summary=dict(frames=T, part_rotation_deg_end=round(rot, 1), part_translation_m_end=round(float(np.linalg.norm(M[-1][:3, 3])), 3),
                     rotation_on_part_deg_end=0.0, engaged_end=groups.tolist())), indent=1), encoding='utf-8')
    print(f'wrote {out}: {T} frames, part rot {rot:.1f} deg')
    return dict(status='ok', path=str(out / 'grasp_path.npz'))


def global_rots(go, bp):
    F = len(go); bp = bp.reshape(F, 21, 3); out = np.zeros((F, 22, 3, 3))
    for f in range(F):
        G = [None] * 22
        loc = [R.from_rotvec(go[f])] + [R.from_rotvec(bp[f, i]) for i in range(21)]
        for j in range(22):
            G[j] = loc[j] if PAR[j] < 0 else G[PAR[j]] * loc[j]
            out[f, j] = G[j].as_matrix()
    return out


def body_tracks(md, side, m0):
    """The body run's tracks for one hand, world z up: wrist_T, palm_T (the IK palm's rigid motion since m0 applied to the wrist at
    m0), forearm_T, the hand surface (hand model order), the hand pose and the wrist's range record."""
    rep = json.loads((md / 'prior_motion_report.json').read_text(encoding='utf-8')); E = Path(rep['stance_dir']).parents[6]
    z = np.load(md / 'manipulation_motion_full.npz', allow_pickle=True)
    wj = 21 if side == 'right' else 20; ej = wj - 2
    J = np.asarray(z['smplx_joints'], float); F = len(J)
    G = global_rots(np.asarray(z['global_orient'], float), np.asarray(z['body_pose'], float))
    W4 = np.asarray(EF.world_to_solver(E), float); Wi = np.linalg.inv(W4)
    Ts = np.tile(np.eye(4), (F, 1, 1)); Ts[:, :3, :3] = G[:, wj]; Ts[:, :3, 3] = J[:, wj]
    rid = np.asarray(mano_smplx_vertex_ids(side))
    gender = json.loads(str(z['native_smplx_hand_json'])).get('gender', 'male')
    mdl = full_shape_smplx('cpu', gender)
    bet = torch.tensor(np.asarray(z['production_betas'], np.float32)).reshape(1, -1)[:, :mdl.num_betas]
    T_ = lambda x: torch.tensor(np.asarray(x, np.float32))  # noqa: E731
    prep = dict(model=mdl, betas=bet, left_hand_pose=T_(z['left_hand_pose']), right_hand_pose=T_(z['right_hand_pose']))
    with torch.no_grad():
        Vfk = body_geometry(T_(z['body_pose']), T_(z['global_orient']), T_(z['transl']), prep, return_verts=True).vertices.numpy().astype(np.float64)
    palm = np.nonzero(mdl.lbs_weights.detach().numpy()[rid][:, wj] > 0.9)[0]
    P0 = Vfk[m0, rid][palm]; Tp = np.tile(np.eye(4), (F, 1, 1))
    for f in range(F):
        Pf = Vfk[f, rid][palm]; a_, b_ = P0 - P0.mean(0), Pf - Pf.mean(0)
        U, _, Vt = np.linalg.svd(b_.T @ a_); Rr = U @ np.diag([1., 1., float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt
        M_ = np.eye(4); M_[:3, :3] = Rr; M_[:3, 3] = Pf.mean(0) - Rr @ P0.mean(0); Tp[f] = M_ @ Ts[m0]
    Tf = np.tile(np.eye(4), (F, 1, 1)); Tf[:, :3, :3] = G[:, ej]; Tf[:, :3, 3] = J[:, ej]
    w = lambda T: np.einsum('ij,fjk->fik', Wi, T)  # noqa: E731
    Vh = np.asarray(z['smplx_vertices'], float)[:, rid] @ Wi[:3, :3].T + Wi[:3, 3]
    Vik = Vfk[:, rid] @ Wi[:3, :3].T + Wi[:3, 3]
    # the wrist's range record, world axes
    axs = wrist_axes(HFK('cpu'), torch.device('cpu')); ax_np = axs[side].numpy().astype(np.float64)
    rv_w = torch.tensor(np.asarray(z['body_pose'], np.float64).reshape(F, 21, 3)[:, wj - 1], dtype=torch.float32)
    tw_, dv_, fx_, tot_ = WC.components(rv_w, side, axs)
    comp = np.degrees(np.stack([tw_.numpy(), dv_.numpy(), fx_.numpy()], -1).astype(np.float64))
    axes_w = np.einsum('ij,fjk,lk->fli', Wi[:3, :3], G[:, ej], ax_np)
    band = lambda b_: np.array(b_, np.float64)  # noqa: E731
    mc = np.stack([comp - band(WC.COMFORT[side])[:, 0], band(WC.COMFORT[side])[:, 1] - comp], -1)
    mr = np.stack([comp - band(WC.ROM[side])[:, 0], band(WC.ROM[side])[:, 1] - comp], -1)
    extra = dict(wrist_axes_world=axes_w, wrist_components_deg=comp, wrist_total_deg=np.degrees(tot_.numpy().astype(np.float64)),
                 wrist_margin_comfort_deg=mc, wrist_margin_rom_deg=mr, wrist_comfort_band_deg=band(WC.COMFORT[side]),
                 wrist_rom_band_deg=band(WC.ROM[side]), wrist_comfort_total_max_deg=float(WC.COMFORT_TOTAL[side]),
                 wrist_rom_total_max_deg=float(WC.ROM_TOTAL[side]), wrist_axes_rest=ax_np)
    return dict(E=E, rep=rep, F=F, W4=W4, wrist_T=w(Ts), palm_T=w(Tp), forearm_T=w(Tf), hand_v=Vh, hand_ik_v=Vik,
                hand_pose=np.asarray(z[f'{side}_hand_pose'], float), extra=extra, wj=wj)


def placement_of(episodes, ep, cid):
    """The grasp's simulation inputs: its FEM inputs and grid, the pins, the opposing groups, the settle settings and its fit trace."""
    reg, entry = GF.registry_entry(ep, cid)
    inputs = Path(entry['fem_inputs_dir'])
    fz = np.load(inputs / f'{ep}__{cid}.npz', allow_pickle=False)
    grid = inputs / str(fz['grid_file']); gz = np.load(grid, allow_pickle=False)
    return dict(fem_inputs=str(inputs / f'{ep}__{cid}.npz'), grid=str(grid), pins={k: [int(i) for i in v] for k, v in json.loads(str(gz['pins_json'])).items()},
                opposing=OPPOSING.get(cid.split('__')[0]), settle_kwargs=json.loads(str(fz['settle_kwargs'])), is_rhand=bool(fz['is_rhand']),
                trace=str(GF.fit_dir(episodes / ep, cid) / 'joint_grasp_trace.npz'))


def screw_T(a, p, pitch, q):
    Rm = R.from_rotvec(q * a).as_matrix(); T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = p - Rm @ p + pitch * q * a
    return T


def write_bundle(out, tr, base, theta, seg, placement, part_model, ep, cid, md, side, axis_p, axis_d, joint_T, m0_verts=None):
    out.mkdir(parents=True, exist_ok=True)
    Bi = np.linalg.inv(base)                                             # (F, 4, 4): world -> the bundle's base frame
    to_b = lambda T: np.einsum('fij,fjk->fik', Bi, T)  # noqa: E731
    pts_b = lambda V: np.einsum('fij,fnj->fni', Bi[:, :3, :3], V) + Bi[:, None, :3, 3]  # noqa: E731
    F = tr['F']
    ex = dict(tr['extra']); ex['wrist_axes_world'] = np.einsum('fij,flj->fli', Bi[:, :3, :3], tr['extra']['wrist_axes_world'])
    ex['forearm_T_world'] = to_b(tr['forearm_T'])
    np.savez_compressed(out / 'wrist_extra.npz', **ex)
    np.savez_compressed(out / 'bundle.npz', frames=np.arange(F), side=side, wrist_joint=tr['wj'], W4=tr['W4'],
                        wrist_T_world=to_b(tr['wrist_T']), palm_T_world=to_b(tr['palm_T']), hand_pose_smplx=tr['hand_pose'],
                        body_hand_verts_world=pts_b(tr['hand_v']).astype(np.float32), body_ik_hand_verts_world=pts_b(tr['hand_ik_v']).astype(np.float32),
                        theta=np.asarray(theta, float), part_T_world=joint_T, axis_point_world=axis_p, axis_dir_world=axis_d,
                        base_T_world=base, qs_frames=np.zeros(0, int), qs_theta_deg=np.zeros(0), qs_tau_req=np.zeros(0),
                        path_m0_verts_world=(np.zeros((0, 3), np.float32) if m0_verts is None else np.asarray(m0_verts, np.float32)))
    s = dict(episode=ep, cid=cid, body_run=str(md), segments=seg, side=side, **placement,
             note='bimanual bottle: every pose in the object frame (bundle base_T_world = that frame\'s world motion)')
    for k_ in ('fem_inputs', 'grid'):
        if s.get(k_) and Path(s[k_]).exists():
            shutil.copy2(s[k_], out / Path(s[k_]).name)
    (out / 'seat.json').write_text(json.dumps(s, indent=1), encoding='utf-8')
    (out / 'part_model.json').write_text(json.dumps(part_model, indent=1), encoding='utf-8')
    tau = np.zeros(F)
    if part_model.get('joint') == 'screw' or part_model.get('screw_pitch_m_per_rad') is not None:
        om = np.gradient(np.asarray(theta, float)) * 30.
        tau = part_model['tau_c_Nm'] * np.tanh(om / np.radians(2.)) + part_model['visc'] * om
    np.savez(out / 'tau_req_world.npz', frames=np.arange(F), theta=np.asarray(theta, float), tau_req=tau)


def bundles(body_run, out_root, close_hand_path=None):
    """The simulation inputs of both hands of a body run of the bottle opening (module docstring); close_hand_path: the closing
    grip's hand path (default: the spec's). Writes out_root/hold, out_root/stroke{k} and out_root/bundles.json.
    -> dict(status, bundles: {name: dir}, info)."""
    md, out_root = Path(body_run), Path(out_root)
    bm = np.load(md / 'bottle_motion.npz', allow_pickle=True); spec = json.loads(str(bm['spec'])); segb = json.loads(str(bm['segments']))
    rep = json.loads((md / 'prior_motion_report.json').read_text(encoding='utf-8')); f_c = int(rep['segments']['manipulation'][0])
    episodes = Path(rep['stance_dir']).parents[7]
    T_rest = np.asarray(spec['body_rest_world'], float); Ti = np.linalg.inv(T_rest)
    bottle_T, cap_T = np.asarray(bm['bottle_T'], float), np.asarray(bm['cap_T'], float); F = len(bottle_T)
    Bw = np.einsum('fij,jk->fik', bottle_T, Ti)                         # the bottle's world motion from rest
    Crel = np.einsum('ij,fjk,fkl,lm->fim', T_rest, np.linalg.inv(bottle_T), cap_T, Ti)   # the cap relative to the bottle, world-rest coords
    a_d = T_rest[:3, :3] @ np.asarray(spec['axis_body'], float); a_d /= np.linalg.norm(a_d)
    a_p = (T_rest @ np.r_[np.asarray(spec['axis_point_body'], float), 1.])[:3]
    ang, lift = float(spec['angle']), float(spec['lift'])
    thr = (spec.get('motion') or {}).get('thread_pitch_m')
    pitch = (float(thr) / (2. * np.pi) if thr is not None else lift / ang) if ang else 0.
    # the cap relative to the bottle as planned (rest-world coordinates): the path the render and the timeline carry
    Crel_tab = np.array([T_rest @ c_ @ Ti for c_ in np.asarray(bm['cap_rel'], float)])
    cl = np.asarray(bm['closure'], float) * (ang if ang else lift)        # the cap's angle (rad) per frame; a pull: its travel (m)
    pick_ep = spec['pick_ep']; pick_cid = Path(rep['stance_dir']).parent.name
    close_ep = spec['close_ep']; close_cid = Path(spec['close_stance_dir']).parent.name
    info = {}
    # the holding hand: the bottle static in its own frame
    hs = spec['hold_side']; trh = body_tracks(md, hs, f_c)
    seg_h = dict(walk=[0, max(f_c - APP_HOLD - 1, 0)], reach=[max(f_c - APP_HOLD - 1, 0), f_c], manipulation=[f_c, F - 1], release=[F - 1, F - 1])
    pm_h = dict(joint='revolute', mass_kg=float((spec.get('masses') or {}).get('1', 0.05)), com_rest_world=a_p.tolist(), r_g_m=0.03,
                I_kgm2=float((spec.get('masses') or {}).get('1', 0.05)) * 0.03 ** 2, tau_c_Nm=1e3, visc=0.0, k_s_Nm_per_rad=0.0,
                theta_mid_rad=0.0, g_world=[0., 0., -9.81], horizontal=False, axis_point_world=a_p.tolist(), axis_dir_world=a_d.tolist(),
                note='the bottle in its own frame: static (run the hold bundle in kinematic mode)')
    hp_pick = rep.get('hand_path') or {}
    hp_pick = hp_pick.get('path') if isinstance(hp_pick, dict) else hp_pick
    hold_m0 = np.asarray(np.load(hp_pick, allow_pickle=True)['deformed'][0], float) if hp_pick and Path(hp_pick).exists() else None
    write_bundle(out_root / 'hold', trh, Bw, np.zeros(F), seg_h, placement_of(episodes, pick_ep, pick_cid), pm_h, pick_ep, pick_cid, md, hs, a_p, a_d,
                 np.tile(np.eye(4), (F, 1, 1)), m0_verts=hold_m0)
    info['hold'] = dict(frames=[f_c - APP_HOLD, F - 1], mode='kinematic')
    # the closing hand: one bundle per twist
    cs = spec['close_side']; strokes = [list(map(int, x)) for x in segb['strokes']]
    placement_c = placement_of(episodes, close_ep, close_cid)
    cap_v0 = np.asarray(np.load(close_hand_path or spec['close_hand_path'], allow_pickle=True)['deformed'][0], float)
    g_ang = json.loads(str(bm['grip_angles'])) if 'grip_angles' in bm.files else None
    # the release after twist k and the approach before twist k + 1 tile that re-grasp exactly
    gaps = [strokes[k][0] - strokes[k - 1][1] for k in range(1, len(strokes))]
    rel_k = [min(REL, max(g - 3, 1)) for g in gaps] + [REL]
    app_k = [APP_FIRST] + [g - r for g, r in zip(gaps, rel_k[:-1])]
    out = dict(hold=str(out_root / 'hold'))
    for k, (s0, s1) in enumerate(strokes):
        last = k == len(strokes) - 1
        trc = body_tracks(md, cs, s0)
        # the bottle's frame for every twist, the cap's angle absolute: every twist grips the cap at the same place relative to
        # the bottle
        base = Bw.copy()
        th = np.clip(cl, cl[s0], cl[s1])
        if last:                                                         # the way aside: the frame follows the cap
            S_end_i = np.linalg.inv(Crel_tab[s1])
            for f in range(s1 + 1, F):
                base[f] = (Bw[f] @ Crel[f]) @ S_end_i                        # the cap's world motion, less its screw at s1
            th[s1:] = cl[s1]
        app = app_k[k]
        end = F - 1 if last else s1
        seg_c = dict(walk=[0, s0 - app - 1], reach=[s0 - app - 1, s0], manipulation=[s0, end], release=[end, min(end + rel_k[k], F - 1)])
        pm_c = dict(joint='path', screw_pitch_m_per_rad=pitch, mass_kg=float((spec.get('masses') or {}).get(str(spec['close_pid']), 0.004)),
                    com_rest_world=a_p.tolist(), r_g_m=0.015, I_kgm2=float((spec.get('masses') or {}).get(str(spec['close_pid']), 0.004)) * 0.015 ** 2,
                    tau_c_Nm=CAP_TAU_C, visc=CAP_VISC, k_s_Nm_per_rad=0.0, theta_mid_rad=float(0.5 * (cl[s1] + cl[s0])), g_world=[0., 0., -9.81],
                    horizontal=False, axis_point_world=a_p.tolist(), axis_dir_world=a_d.tolist(),
                    note=f'the cap on its screw (absolute angle) in the bottle frame, as a path joint (the bundle theta / part_T_world table, kinematic); stroke {k}: f{s0}-{s1}')
        # the joint table: the plan's cap path over the twist, held before and after it
        fi = np.clip(np.arange(F), s0, s1)
        JT = Crel_tab[fi]
        m0v = None
        if g_ang is not None:
            # the verified hand, turned about the cap's axis with the grip of twist k, on the cap as it stands at the twist's start
            T0 = Crel_tab[s0] @ screw_T(a_d, a_p, 0., float(g_ang[k]))
            m0v = cap_v0 @ T0[:3, :3].T + T0[:3, 3]
        write_bundle(out_root / f'stroke{k}', trc, base, th, seg_c, placement_c, pm_c, close_ep, close_cid, md, cs, a_p, a_d, JT, m0_verts=m0v)
        info[f'stroke{k}'] = dict(frames=[s0 - app, seg_c['release'][1]], contact=[s0, end], mode='kinematic (path joint)',
                                  close_episode=str(episodes / close_ep), turn_deg=[round(float(np.degrees(cl[s0])), 1), round(float(np.degrees(cl[s1])), 1)])
        out[f'stroke{k}'] = str(out_root / f'stroke{k}')
    (out_root / 'bundles.json').write_text(json.dumps(dict(run=str(md), pitch_m_per_rad=pitch, **info), indent=1), encoding='utf-8')
    print(json.dumps(info))
    return dict(status='ok', bundles=out, info=info)


def fixed_grid(bundle_dir, episode_dir, spacing=0.002, margin=0.05, frames=16):
    """The object's fixed parts around a bundle's release: the signed distance (m, the bundle's world frame) to every part of the object
    except the moving ones, over the box of the body's hand from the last contact frame through the release's first `frames` frames,
    plus `margin`, at `spacing`. The sign by a flood fill from the box faces through the cells farther than 0.6 spacing from the
    surface (what it does not reach is inside). Writes bundle_dir/grid_fixed.npz and seat.json's grid_fixed_stats.
    -> dict(status, path, stats)."""
    bd, E = Path(bundle_dir), Path(episode_dir)
    meta = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))
    b = np.load(bd / 'bundle.npz', allow_pickle=True)
    r0 = int(meta['segments']['release'][0])
    fr = np.asarray(b['frames']).astype(int)
    sel = (fr >= r0 - 1) & (fr <= r0 + int(frames))
    H = np.asarray(b['body_hand_verts_world'], float)[sel].reshape(-1, 3)
    lo, hi = H.min(0) - margin, H.max(0) + margin
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    aff = {int(p) for p in (art.get('affected_pids') or [art.get('actuated_pid')]) if p is not None}
    pw = EO.load_object(E / 'stage3')['part_world']
    V, F, n0, used = [], [], 0, []
    for pid, (v, f) in sorted(pw.items()):
        if int(pid) >= 10000 or int(pid) in aff:
            continue
        v = np.asarray(v, float); f = np.asarray(f, np.int64)
        near = np.all((v >= lo - 0.05) & (v <= hi + 0.05), axis=1)
        if not near.any():
            continue
        keep = near[f].any(1)                 # the triangles with a vertex near the box
        V.append(v); F.append(f[keep] + n0); n0 += len(v); used.append(int(pid))
    sp = spacing
    n = np.ceil((hi - lo) / sp).astype(int) + 1
    stats = dict(bundle=str(bd), release_from=r0, frames=int(frames), box_cm=[round(float(x), 1) for x in (hi - lo) * 100], spacing=sp,
                 shape=[int(x) for x in n], fixed_pids=used, moving_pids=sorted(aff))
    if not used:
        n = np.array([2, 2, 2]); sp = float(np.max(hi - lo))
        vals = np.full(n, 1.0, np.float32)    # nothing fixed near the release: all clear (a 2 x 2 x 2 grid over the box)
        stats.update(empty=True, shape=[2, 2, 2])
    else:
        V, F = np.concatenate(V), np.concatenate(F)
        c = 0.5 * (lo + hi)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        ax = [lo[i] + sp * np.arange(n[i]) for i in range(3)]
        udf = np.empty(n, np.float32)
        for i in range(n[0]):
            P = np.stack(np.meshgrid([ax[0][i]], ax[1], ax[2], indexing='ij'), -1).reshape(-1, 3)
            udf[i] = scene.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().reshape(n[1], n[2])
        band = udf < 0.6 * sp
        lab, nl = ndimage.label(~band)
        edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
        outside = np.isin(lab, edge[edge > 0])
        inside = (~band) & (~outside)
        _, idx = ndimage.distance_transform_edt(band, return_indices=True)
        side_in = inside[idx[0], idx[1], idx[2]]
        vals = np.where(side_in, -udf, udf).astype(np.float32)
        # the body's own hand at the last contact frame against it
        h_last = np.asarray(b['body_hand_verts_world'], float)[fr == r0 - 1].reshape(-1, 3)
        dh = map_coordinates(vals.astype(float), ((h_last - lo) / sp).T, order=1, mode='nearest')
        stats.update(enclosed_regions=int(nl - len(edge[edge > 0])), inside_share=round(float((vals < 0).mean()), 4),
                     body_hand_last_contact_min_mm=round(float(dh.min()) * 1e3, 1), body_hand_inside_share=round(float((dh < 0).mean()), 4),
                     triangles=int(len(F)))
    stats['mb'] = round(vals.nbytes / 2e6, 1)
    print(json.dumps(stats))
    np.savez(bd / 'grid_fixed.npz', grid_origin=lo, grid_spacing=np.float64(sp), grid_values=vals.astype(np.float16))   # 0.1 mm at 0.3 m
    meta['grid_fixed_stats'] = stats
    (bd / 'seat.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return dict(status='ok', path=str(bd / 'grid_fixed.npz'), stats=stats)


def support_grid(hold_bundle_dir, body_run, spacing=0.002, margin=0.06):
    """The surface the bottle stands on as the hold bundle's fixed-part field (the approach planner's keep-out), in the bottle's frame
    at rest where that surface is the plane z = support_top_z: the signed distance to the plane (m, negative below) over the box of
    the body's hand on the approach and the first contact frames plus `margin`. Writes hold_bundle_dir/grid_fixed.npz (a new file)
    and seat.json's grid_fixed_stats. -> dict(status, path, stats)."""
    bd, rd = Path(hold_bundle_dir), Path(body_run)
    out = bd / 'grid_fixed.npz'
    if out.exists():
        return dict(status='exists', path=str(out))
    spec = json.loads(str(np.load(rd / 'bottle_motion.npz', allow_pickle=True)['spec'])); zt = float(spec['support_top_z'])
    meta = json.loads((bd / 'seat.json').read_text(encoding='utf-8')); b = np.load(bd / 'bundle.npz', allow_pickle=True)
    r0 = int(meta['segments']['reach'][0]); m0 = int(meta['segments']['manipulation'][0])
    fr = np.asarray(b['frames']).astype(int); sel = (fr >= r0) & (fr <= m0 + 8)
    H = np.asarray(b['body_hand_verts_world'], float)[sel].reshape(-1, 3)
    M0 = np.asarray(b['path_m0_verts_world'], float)
    P = np.concatenate([H, M0]) if len(M0) else H
    lo = P.min(0) - margin; hi = P.max(0) + margin
    lo[2] = min(lo[2], zt - 0.03)                                   # the support's top and 3 cm of it inside the box
    n = np.ceil((hi - lo) / spacing).astype(int) + 1
    z = lo[2] + spacing * np.arange(n[2])
    vals = np.broadcast_to((z - zt)[None, None, :], tuple(n)).astype(np.float32).copy()
    np.savez_compressed(out, grid_origin=lo, grid_spacing=np.float64(spacing), grid_values=vals)
    st = dict(kind='support plane', support_top_z=zt, box_lo=lo.round(4).tolist(), box_hi=hi.round(4).tolist(), shape=n.tolist(),
              verified_hand_clear_mm=round(1e3 * (float(M0[:, 2].min()) - zt), 2) if len(M0) else None, body_hand_min_mm=round(1e3 * (float(H[:, 2].min()) - zt), 2))
    meta['grid_fixed_stats'] = st
    tmp = bd / 'seat.json.tmp_support'; tmp.write_text(json.dumps(meta, indent=1), encoding='utf-8'); tmp.replace(bd / 'seat.json')
    print('support grid ->', out, json.dumps(st))
    return dict(status='ok', path=str(out), stats=st)
