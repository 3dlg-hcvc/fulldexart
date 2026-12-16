"""Motion of a held tool: the deformable-hand inputs of the held grasp, the grasp path of a held object, the carry (the whole object lifted,
brought to a use pose, used, put back), the hand-simulation bundle in the held body's frame and the composition of the simulated object.

Carry rules, each with its source:
  use pose   the wrist where people hold an object they aim and thumb (GRAB flashlight_on, 16 sequences, medians): 0.779 of stature
             (p25 0.742, p75 0.839), 0.262 m forward of the pelvis (0.208-0.333), 0.168 m to the hand's side (0.134-0.25), in the
             body's own frame; inside that band the hand comfort field chooses
  aim        pitch +5.4 deg above the horizontal (p25 +0.6, p75 +11.4), yaw +0.7 deg toward the hand's side (-11.1, +16.1); at rest the
             object's outlet where the asset has one (a carried sprayer stands with its rear to the person), else where the forearm points
  head       the whole object at least 0.235 m from the head joint
  sway       over the use plateau a band-limited sway about the wrist, RMS from the quietest quarter of 2-s holds (11-26 mm, 2.6-5.7
             deg), correlation time 10 frames; the aim changes by up to 5 deg between strokes
  aim point  the first room surface along the aim from the outlet, else 1.2 m ahead: where the person looks during the use
  lift       straight up until the object clears its support by 5-8 cm, then one rounded path to the use pose
  speed      minimum-jerk over the arc length at 0.4 m/s, at least 0.9 s
  strokes    from stage3/hold_spec.json; put down: the lift played back
"""
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from fulldexart.pipeline.plans.task import sprays_sideways

FPS, LIN_MPS, MIN_MOVE_S = 30., 0.4, 0.9
CARRY_TRIES = 40
TURN_W = 0.02                                                 # nats per degree off the median aim (a tie-break)
USE_H, USE_FWD, USE_SIDE = 0.779, 0.262, 0.168
USE_H_BAND, USE_FWD_BAND, USE_SIDE_BAND = (0.742, 0.839), (0.208, 0.333), (0.134, 0.25)
AIM_PITCH, AIM_YAW = (0.6, 5.4, 11.4), (-11.1, 0.7, 16.1)     # p25, median, p75 (deg)
SWAY_MM, SWAY_DEG, SWAY_CORR = (11., 26.), (2.6, 5.7), 10.     # position / rotation RMS p25-p50, correlation time (frames)
AIM_STEP_DEG = 5.0                                            # the aim's change between strokes
HEAD_H, HEAD_LEAD, HEAD_GAP = 0.899, 0.08, 0.235              # head joint height / stature, its lead over the pelvis (m), the object's distance to it (m)


class HoldFailed(Exception):
    """The held grasp cannot be made: no lever of the asset with face under the drive pad, a placement on a moving part, the
    episode's parts not the asset's; or it has no hold (a drive finger group without contact, the hand outside the part's or the
    base's field) or no carry (no use pose reachable clear of the room). The plan ends with a failed record."""


def export_hold(export_dir, episode_dir, cid, fit_dir, device='cuda:0'):
    """The deformable-hand inputs of a held grasp (the format of the grasp synthesis's settle export): the actuated part is the moving part
    of the held-frame simulation, the base a fixed body. Pins per digit group: the 5 skin vertices of its contact regions nearest the
    surface it works on (drive groups on the part, the others on the base; groups farther than the spec's pin distance get none).
    cid is the grasp candidate id (<grasp>__<placement>). Writes export_dir/<EP>__<CID>.npz (the hand simulation's inputs),
    <EP>__<GRASP>__<SIDE>.grid.npz / .base.npz / .object.npz and <EP>__<CID>.hold.json. A drive group with no contact: ValueError.
    Returns dict(status, fem_inputs, grid, base_grid, object, hold_json, dir)."""
    import trimesh
    from fulldexart.grasp_synthesis import deformable_inputs as DS
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene import object_collision as OC
    from fulldexart.scene.part_mesh_repair import repair_part
    EXPORT, EPD, FD = Path(export_dir), Path(episode_dir), Path(fit_dir)
    EP = EPD.name; ST3 = EPD / 'stage3'
    z = np.load(FD / 'joint_grasp_trace.npz', allow_pickle=True)
    V_fit = np.asarray(z['hand_vertices'][-1], float)
    is_r = bool(z['hand_is_rhand']); SIDE = 'right' if is_r else 'left'; GRASP = cid.split('__')[0]
    spec = json.loads((ST3 / 'hold_spec.json').read_text(encoding='utf-8'))
    data = EO.load_object(ST3)
    pw = data['part_world']
    moving = [int(p) for p in spec['moving_pids']]
    cache = ST3 / 'collision_cache'
    cache.mkdir(parents=True, exist_ok=True)
    contact = V_fit.mean(0)
    whole = OC.SceneCollision.for_episode(ST3, device=device).build_grid(pitch=0.004, pad=0.06, cache_path=cache / 'whole_object_signed_4mm.npz')
    ck = '_'.join(f'{x:+.3f}' for x in contact)
    whole.refine(contact, radius=0.18, pitch=0.0015, cache_path=cache / f'interaction_{ck}_signed_1p5mm.npz')
    whole = whole.to(device)

    def merged(pids):
        Vs, Fs, o = [], [], 0
        for p in pids:
            v, f = pw[p]
            Vs.append(np.asarray(v, float)); Fs.append(np.asarray(f, np.int64) + o); o += len(v)
        return np.concatenate(Vs), np.concatenate(Fs)

    def repaired(pids):
        v, f, _ = repair_part(*merged(pids), whole, device)
        return trimesh.Trimesh(np.asarray(v, float), np.asarray(f, np.int64), process=False)
    part = repaired(moving)
    base = repaired(sorted(int(p) for p in pw if int(p) < 10000 and int(p) not in moving))
    rov = np.asarray(HR.region_of_vertex())
    sd_p = np.asarray(DS.exact_sd(part, V_fit), float); sd_b = np.asarray(DS.exact_sd(base, V_fit), float)
    drive = list(spec['drive_groups'])
    pins = {}
    for grp, rids in DS.CONTACT_REGIONS.items():
        ids = np.flatnonzero(np.isin(rov, sorted(rids)))
        sd = np.abs(sd_p if grp in drive else sd_b)
        if float(sd[ids].min()) > float(spec.get('pin_mm', 3.0)):        # this group does not touch: no pin, no target
            continue
        pins[grp] = [int(i) for i in ids[np.argsort(sd[ids])[:5]]]
    missing = [d for d in drive if d not in pins]
    if missing:
        raise HoldFailed(f'{cid}: drive group {missing} has no contact; nearest mm '
                         + str({d: round(float(np.abs(sd_p[np.isin(rov, sorted(DS.CONTACT_REGIONS[d]))]).min()), 2) for d in drive}))
    targets = {grp: 4. for grp in pins}
    spacing = 0.4e-3
    grid = DS.pair_grid(part, [V_fit], spacing)
    if grid is None:
        raise HoldFailed(f'{cid}: no part grid (the hand box is outside the part box)')
    gb = DS.pair_grid(base, [V_fit], spacing)
    if gb is None:
        raise HoldFailed(f'{cid}: no base grid')
    prep = DS.prepare(FD, pins, pin_weight=10., fit_scale=False, use_body_scale=False, sdf=DS.grid_torch(gb), keep_out=(1.5, 0.))
    EXPORT.mkdir(parents=True, exist_ok=True)
    gf = EXPORT / f'{EP}__{GRASP}__{SIDE}.grid.npz'
    DS.export_pair(part, grid, pins, gf)
    np.savez_compressed(EXPORT / f'{EP}__{GRASP}__{SIDE}.base.npz', grid_origin=np.asarray(gb[0], float), grid_spacing=np.float64(gb[1]), grid_values=np.asarray(gb[2], np.float32))
    np.savez_compressed(EXPORT / f'{EP}__{GRASP}__{SIDE}.object.npz', vertices=np.asarray(whole.vertices, float), faces=np.asarray(whole.faces, np.int64))
    DS.export_fit(prep, gf, EXPORT / f'{EP}__{cid}.npz', start_clear=None, targets=targets)
    info = dict(cid=cid, grasp=GRASP, side=SIDE, moving=moving, drive_groups=drive, pins={k: len(v) for k, v in pins.items()},
                pin_clear_mm={k: round(float((sd_p if k in drive else sd_b)[v].min()), 2) for k, v in pins.items()}, targets=targets, conversion=prep.get('conv'),
                source='held grasp export (settle prepare / export_fit)')
    (EXPORT / f'{EP}__{cid}.hold.json').write_text(json.dumps(info, indent=1, default=float), encoding='utf-8')
    return dict(status='ok', fem_inputs=EXPORT / f'{EP}__{cid}.npz', grid=gf, base_grid=EXPORT / f'{EP}__{GRASP}__{SIDE}.base.npz',
                object=EXPORT / f'{EP}__{GRASP}__{SIDE}.object.npz', hold_json=EXPORT / f'{EP}__{cid}.hold.json', dir=EXPORT)


def hold_base_path(episode_dir, cid, fem_npz, stance_json, out_dir):
    """The grasp path of a held object: the held hand stays on the base while a digit drives the part, so the path is the exported hand,
    still, over the stage-3 articulation's frames (G the identity, part_motion the joint's own motion, deformed the exported hand). Writes
    out_dir/grasp_path.npz and report.json. Returns dict(status, grasp_path, report)."""
    from fulldexart.body_motion import carried_part as LC
    E, out = Path(episode_dir), Path(out_dir)
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    Tw, Mo, L0 = LC.world_motion_frames(E, art)
    T = len(Tw)
    fz = np.load(fem_npz, allow_pickle=False)
    go = np.asarray(fz['global_orient'], float).reshape(3); hp = np.asarray(fz['hand_pose'], float).reshape(45); tr = np.asarray(fz['transl'], float).reshape(3)
    V = np.asarray(fz['conv_vertices'], np.float32)
    s0 = json.loads(Path(stance_json).read_text(encoding='utf-8'))['chosen_plan']['start']
    spec = json.loads((E / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    j = spec['joint']
    ax = Mo[:3, :3] @ np.asarray(j['axis'], float); ax = ax / np.linalg.norm(ax)
    p0 = Mo[:3, :3] @ np.asarray(j['origin'], float) + Mo[:3, 3]
    rep = lambda a: np.repeat(np.asarray(a)[None], T, 0)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'grasp_path.npz', G=np.tile(np.eye(4), (T, 1, 1)), part_motion=np.asarray(Tw, float), axis_point=p0, axis_dir=ax, global_orient=rep(go), hand_pose=rep(hp), transl=rep(tr), deformed=rep(V),
                        pressure=np.zeros((T, len(V)), np.float32), comfort_nats=np.full(T, np.nan), comfort_pct=np.full(T, np.nan), is_rhand=np.array(bool(fz['is_rhand'])), scale=np.array(float(fz['scale'])),
                        stance_xy=rep(np.asarray(s0['pelvis_xy'], float)), stance_heading=np.full(T, np.radians(float(s0['heading_deg']))))
    (out / 'report.json').write_text(json.dumps(dict(episode=E.name, cid=cid, frames=T, stance=s0)), encoding='utf-8')
    return dict(status='ok', grasp_path=out / 'grasp_path.npz', report=out / 'report.json')


def _pose_on(path, s, L):
    """The object at arc length s of a carry path (L its length): the rotation eased in after the lift, its centre on the path."""
    u = float(np.clip((s - .5 * path['lift']) / max(L - .5 * path['lift'], 1e-6), 0., 1.))
    Rm = path['rot'](u * u * (3. - 2. * u)).as_matrix()
    c_ = np.array([np.interp(s, path['Ls'], path['arc'][:, i]) for i in range(3)])
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = c_ - Rm @ path['c0']
    return M


def minjerk(x):
    x = np.clip(x, 0., 1.)
    return x ** 3 * (10. - 15. * x + 6. * x * x)


def carry(episode_dir, cid, base_path, out_dir, seed, room_pitch):
    """The timeline of a held object in use, one grasp throughout: the object lifted off its support, brought to a use pose, used (the
    hold spec's strokes, with sway and aim changes), and put back. room_pitch (m) is the room grid the path is kept clear on. Writes
    out_dir/articulation_state.carry.json (joint type 'path': value = the arc length of the object's centre per frame),
    out_dir/<cid>/carry/grasp_path.npz (the hand carried rigidly by the object), out_dir/hold_table.npz (path value, joint value, carried,
    pose, plateau, strokes, aim points, tool point) and carry_report.json. seed: the caller's integer seed of the draw. No draw clear of
    the room: HoldFailed. Returns dict(status, dir, articulation_state, grasp_path, hold_table, report)."""
    import torch
    from scipy.ndimage import gaussian_filter1d
    from fulldexart.body_motion import carried_part as LC
    from fulldexart.grasp_synthesis import grasp_fits as GF
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene import hand_comfort_gate as HC
    from fulldexart.scene import native_smplx_hand as NH
    E = Path(episode_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    spec = json.loads((E / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    ob = EO.load_object(E / 'stage3')
    pw = ob['part_world']
    coarse = {int(p): (np.asarray(v, float), np.asarray(f)) for p, (v, f) in pw.items() if int(p) < 10000 and len(f)}
    Mo, _ = EO.object_world_matrix(E); Mo = np.asarray(Mo, float); Moi = np.linalg.inv(Mo)
    L0 = np.asarray(art['frames'][0]['transform_local_yup'], float)
    z = dict(np.load(base_path, allow_pickle=True))
    side = 'right' if bool(z['is_rhand']) else 'left'
    stance_xy, heading = np.asarray(z['stance_xy'][0], float), float(z['stance_heading'][0])
    # the hand's joints from the grasp optimization (the base path's parameters are the deformable hand's, whose translation is not the wrist)
    tz = np.load(GF.fit_dir(E, cid) / 'joint_grasp_trace.npz', allow_pickle=True)
    params = dict(native_smplx_hand=json.loads(str(tz['native_smplx_hand_json'])), is_rhand=bool(tz['hand_is_rhand']), scale=float(np.asarray(tz['hand_scale']).reshape(())), hand_pose=np.asarray(tz['hand_pose'][-1], np.float32),
                  global_orient=np.asarray(tz['hand_global_orient'][-1], np.float32), transl=np.asarray(tz['hand_transl'][-1], np.float32))
    with torch.no_grad():
        _v, J0 = NH.forward(params, 'cpu')
    J0 = J0.numpy().astype(np.float64)
    W0 = J0[0]
    hc = HC.HandComfort(E)
    floor_z = float(HC.episode_floor_z(E))
    s2 = np.load(E / 'stage2/manipulation_seed_motion.npz', allow_pickle=True)
    stature = float(np.ptp(np.asarray(s2['smplx_vertices'])[0][:, 1]))
    V_all = np.concatenate([v for v, f in coarse.values()])
    c0 = 0.5 * (V_all.min(0) + V_all.max(0))
    fa = heading - np.pi / 2                                  # the body's facing
    fwd = np.array([np.cos(fa), np.sin(fa)])
    right = np.array([fwd[1], -fwd[0]])
    sgn = 1. if side == 'right' else -1.
    sc = LC.Scene(E, c0, half=1.0, z_lo=floor_z - .05, z_hi=c0[2] + 1.0, pitch=room_pitch)
    rs = np.random.default_rng(0)
    samp = np.concatenate([v[rs.integers(0, len(v), min(400, len(v)))] for v, f in coarse.values()])

    def score(T):
        return hc.score(J0 @ T[:3, :3].T + T[:3, 3], side, stance_xy, heading)
    cf0 = score(np.eye(4))
    fr_ = EO.object_front(E)
    aim0 = -np.asarray(fr_['front_zup'], float)[:2] if sprays_sideways(E) else (c0[:2] - W0[:2])
    aim0 = aim0 / max(np.linalg.norm(aim0), 1e-9)
    yaw0 = float(np.arctan2(fwd[1], fwd[0]) - np.arctan2(aim0[1], aim0[0]))     # turns the aim onto the body's forward
    up3 = np.array([0., 0., 1.])
    head3 = np.r_[stance_xy + HEAD_LEAD * fwd, floor_z + HEAD_H * stature]
    best = None
    for tr in range(CARRY_TRIES):
        h_ = rng.uniform(*sorted((USE_H, rng.choice(USE_H_BAND)))) if tr else USE_H
        f_ = rng.uniform(*sorted((USE_FWD, rng.choice(USE_FWD_BAND)))) if tr else USE_FWD
        s_ = rng.uniform(*sorted((USE_SIDE, rng.choice(USE_SIDE_BAND)))) if tr else USE_SIDE
        Wt = np.r_[stance_xy + f_ * fwd + sgn * s_ * right, floor_z + h_ * stature]
        cand = []
        for dy in np.linspace(AIM_YAW[0], AIM_YAW[2], 4):         # inside the aim band, toward the hand's side +
            for pd in np.linspace(AIM_PITCH[0], AIM_PITCH[2], 3):
                yaw, pitch = yaw0 - sgn * np.radians(dy), np.radians(pd)
                a1 = R.from_euler('z', yaw).apply(np.r_[aim0, 0.])
                ax_ = np.cross(a1, up3); ax_ = ax_ / np.linalg.norm(ax_)   # raises the aim
                Rm = (R.from_rotvec(pitch * ax_) * R.from_euler('z', yaw)).as_matrix()
                T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = Wt - Rm @ W0
                if float(np.linalg.norm(samp @ T[:3, :3].T + T[:3, 3] - head3, axis=1).min()) < HEAD_GAP:
                    continue
                c = score(T)
                cand.append((c['nats'] + TURN_W * (abs(dy - AIM_YAW[1]) + abs(pd - AIM_PITCH[1])), c, dy, pd, T))
        if not cand:
            continue
        cand.sort(key=lambda r: r[0])
        k = int(min(rng.integers(0, 3), len(cand) - 1)) if tr else 0
        cost, c, dy, pd, T = cand[k]
        lift = float(rng.uniform(.05, .08))
        # the path of the object's centre
        P0 = c0.copy(); P1 = c0 + np.array([0, 0, lift]); P2 = T[:3, :3] @ c0 + T[:3, 3]
        arc = LC.rounded_polyline(np.array([P0, P1, P2]), [0.8], n=400)
        Ls = np.r_[0., np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))]
        L = float(Ls[-1])
        path = dict(rot=Slerp([0., 1.], R.from_matrix(np.stack([np.eye(3), T[:3, :3]]))), lift=lift, Ls=Ls, arc=arc, c0=c0)
        worst = 0.
        for s in np.linspace(0, L, 24)[1:]:
            M = _pose_on(path, float(s), L)
            worst = max(worst, float(sc.depth(samp @ M[:3, :3].T + M[:3, 3], 'room').max()))
        ok = worst < .01
        if ok and (best is None or c['nats'] < best['c']['nats'] - .5):
            best = dict(T=T, c=c, yaw=dy, pitch=pd, lift=lift, L=L, h=h_, f=f_, s=s_, path=path)
        if best is not None and tr >= 5:
            break
    if best is None:
        raise HoldFailed('no carry: no use pose reachable clear of the room')
    # the object follows the chosen draw's path
    fps = FPS; L = best['L']
    pose_at = lambda s: _pose_on(best['path'], s, L)
    n_move = int(round(fps * max(MIN_MOVE_S, L / LIN_MPS)))
    q_lo, q_hi = float(spec['joint']['lo']), float(spec['joint']['hi'])
    st = spec['stroke']
    n_press, n_dwell, n_ret, n_gap, n_str = int(round(fps * st['press_s'])), int(round(fps * st['dwell_s'])), int(round(fps * st['return_s'])), int(round(fps * st['gap_s'])), int(st['n'])
    n_settle = int(round(fps * .3))
    s_list, q_list, carried = [], [], []
    for i in range(n_move):                              # up and to the use pose
        s_list.append(L * minjerk((i + 1) / n_move)); q_list.append(q_lo); carried.append(True)

    def hold(n, qs=None):
        for i in range(n):
            s_list.append(L); q_list.append(q_lo if qs is None else float(qs[i])); carried.append(True)
    hold(n_settle)
    strokes = []
    for k in range(n_str):
        s0_ = len(s_list) + 1                            # (+1: frame 0 is put in front below)
        hold(n_press, q_lo + (q_hi - q_lo) * minjerk((np.arange(n_press) + 1) / n_press))
        hold(n_dwell, np.full(n_dwell, q_hi))
        hold(n_ret, q_hi + (q_lo - q_hi) * minjerk((np.arange(n_ret) + 1) / n_ret))
        strokes.append((s0_, len(s_list)))
        if k < n_str - 1:
            hold(n_gap)
    hold(n_settle)
    for i in range(n_move):                              # back down
        s_list.append(L * (1. - minjerk((i + 1) / n_move))); q_list.append(q_lo); carried.append(True)
    s_list = [0.] + s_list; q_list = [q_lo] + q_list; carried = [False] + carried
    N = len(s_list)
    Tw = np.stack([pose_at(float(s)) for s in s_list])
    carried = np.array(carried); carried[-1] = False
    # the plateau: sway about the wrist, the aim changing between strokes
    k0p, k1p = n_move + 1, N - n_move - 1
    Wu = Tw[k0p][:3, :3] @ W0 + Tw[k0p][:3, 3]
    rs2 = np.random.default_rng(seed + 7)
    sig_s = SWAY_CORR / 2.

    def band(n_):
        x = gaussian_filter1d(rs2.standard_normal((n_ + 80, 3)), sig_s, axis=0)[40:40 + n_]
        return x / max(float(np.sqrt((x ** 2).sum(1).mean())), 1e-9)
    n_p = k1p - k0p + 1
    r_mm, r_deg = float(rs2.uniform(*SWAY_MM)), float(rs2.uniform(*SWAY_DEG))
    fade = np.minimum(np.clip(np.arange(n_p) / (.5 * fps), 0., 1.), np.clip((n_p - 1 - np.arange(n_p)) / (.5 * fps), 0., 1.))
    fade = fade * fade * (3. - 2. * fade)
    sw_p = band(n_p) * (r_mm / 1e3) * fade[:, None]
    sw_r = band(n_p) * np.radians(r_deg) * fade[:, None]
    # per stroke the aim's offset (yaw about up, pitch about the aim's lateral axis), the first stroke on the chosen aim
    a3b = Tw[k0p][:3, :3] @ np.r_[aim0, 0.]; a3b = a3b / np.linalg.norm(a3b)
    lat_a = np.cross(a3b, up3); lat_a = lat_a / np.linalg.norm(lat_a)
    offs = [(0., 0.)] + [tuple(rs2.uniform(-AIM_STEP_DEG, AIM_STEP_DEG, 2)) for _ in strokes[1:]]
    oy, op = np.zeros(N), np.zeros(N)
    oy[:] = offs[0][0]; op[:] = offs[0][1]
    for j in range(1, len(strokes)):
        b0_, b1_ = strokes[j - 1][1], strokes[j][0]
        s_ = minjerk((np.arange(N) - b0_) / max(b1_ - b0_, 1))
        oy = oy + s_ * (offs[j][0] - offs[j - 1][0]); op = op + s_ * (offs[j][1] - offs[j - 1][1])
    fade_all = np.zeros(N); fade_all[k0p:k1p + 1] = fade

    def aimed(k):
        return R.from_rotvec(np.radians(oy[k]) * fade_all[k] * up3) * R.from_rotvec(np.radians(op[k]) * fade_all[k] * lat_a)
    for k in range(k0p, k1p + 1):
        Rr = R.from_rotvec(sw_r[k - k0p]) * aimed(k)
        D = np.eye(4); D[:3, :3] = Rr.as_matrix(); D[:3, 3] = Wu - Rr.as_matrix() @ Wu + sw_p[k - k0p]
        Tw[k] = D @ Tw[k]
    # the outlet, the tool's look point and where the aim lands
    top = V_all[V_all[:, 2] >= np.percentile(V_all[:, 2], 70)]
    a3 = np.r_[aim0, 0.]
    p_out = top[int(np.argmax((top - c0) @ a3))]
    tool_pt = top.mean(0)
    sc2 = None
    aim_pts = []
    Tb = pose_at(float(L))
    for j, (s0_, s1_) in enumerate(strokes):
        km = (s0_ + s1_) // 2
        Tj = np.eye(4); Rj = aimed(km).as_matrix(); Tj[:3, :3] = Rj; Tj[:3, 3] = Wu - Rj @ Wu
        Tj = Tj @ Tb
        o_ = Tj[:3, :3] @ p_out + Tj[:3, 3]; d_ = Tj[:3, :3] @ a3
        if sc2 is None:
            sc2 = LC.Scene(E, o_, half=3.0, z_lo=floor_z - .05, z_hi=floor_z + 2.5)
        ts = np.arange(.15, 3.0, .02)
        dep = sc2.depth(o_[None] + ts[:, None] * d_[None], 'room')
        hit = np.flatnonzero(dep > 0)
        dist = float(ts[hit[0]]) if len(hit) else 1.2
        aim_pts.append(o_ + dist * d_)
    q_k = np.array(q_list)
    # the path value: the centre's travelled length, strictly increasing (a still object takes a small step, so value -> frame is one to one)
    d = np.abs(np.diff(np.array(s_list))); v_k = np.r_[0., np.cumsum(d + 1e-4)]
    art2 = dict(art)
    art2['joint_type'] = 'path'
    art2['affected_pids'] = sorted(coarse)
    art2['frames'] = [dict(frame=k, value=float(v_k[k]), transform_local_yup=(Moi @ Tw[k] @ Mo @ L0).tolist()) for k in range(N)]
    art2['reference_local_yup'] = np.asarray(L0, float).tolist()
    art2.pop('reference_frame', None)
    art2['carry'] = dict(mode='hold', seed=seed, use_wrist=dict(height_frac=round(best['h'], 3), fwd_m=round(best['f'], 3), side_m=round(best['s'], 3)), aim_yaw_deg=round(float(best['yaw']), 1),
                         aim_pitch_deg=round(float(best['pitch']), 1), aim_rest=[float(x) for x in aim0], facing=[float(x) for x in fwd], lift_m=round(best['lift'], 3), path_m=round(L, 3), frames=N,
                         comfort_use=best['c'], comfort_seated=cf0, written_by='held carry')
    (out / 'articulation_state.carry.json').write_text(json.dumps(art2), encoding='utf-8')
    D0 = np.asarray(z['deformed'][0], np.float64); go0 = R.from_rotvec(np.asarray(z['global_orient'][0], float)); t0 = np.asarray(z['transl'][0], float)
    gp = {k_: v_ for k_, v_ in z.items() if not (hasattr(v_, 'shape') and v_.ndim > 0 and len(v_) == len(z['G']))}
    ax = np.array([0., 0., 1.])
    gp.update(G=Tw.copy(), part_motion=Tw.copy(), global_orient=np.stack([(R.from_matrix(Tw[k, :3, :3]) * go0).as_rotvec() for k in range(N)]),
              hand_pose=np.repeat(np.asarray(z['hand_pose'][0], float)[None], N, 0), transl=np.einsum('kij,j->ki', Tw[:, :3, :3], t0) + Tw[:, :3, 3],
              deformed=(np.einsum('kij,vj->kvi', Tw[:, :3, :3], D0) + Tw[:, None, :3, 3]).astype(np.float32), pressure=np.repeat(np.asarray(z['pressure'][0], np.float32)[None], N, 0),
              comfort_nats=np.full(N, np.nan), comfort_pct=np.full(N, np.nan), stance_xy=np.repeat(stance_xy[None], N, 0), stance_heading=np.full(N, heading), part_value=v_k.astype(np.float64), axis_point=c0, axis_dir=ax)
    gp.pop('roll_deg', None)
    gpp = out / cid / 'carry' / 'grasp_path.npz'
    gpp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(gpp, **gp)
    np.savez(out / 'hold_table.npz', value=v_k, q=q_k, carry=carried, T=Tw, plateau=np.array([k0p, k1p]), strokes=np.array(strokes), aim_pts=np.array(aim_pts), tool_pt=tool_pt)
    rep = dict(episode=str(E), cid=cid, base_path=str(base_path), grasp_path=str(gpp), seed=seed, frames=N, n_move=n_move, n_settle=n_settle, stroke=st, carry=art2['carry'], q=[q_lo, q_hi], stature=stature)
    (out / 'carry_report.json').write_text(json.dumps(rep, indent=1, default=float), encoding='utf-8')
    return dict(status='ok', dir=out, articulation_state=out / 'articulation_state.carry.json', grasp_path=gpp, hold_table=out / 'hold_table.npz',
                report=out / 'carry_report.json')


def hold_bundle(world_bundle, episode_dir, carry_dir, export_dir, out_bundle):
    """A body run's world bundle (the object on its 'path' joint) as the hand-simulation bundle in the held body's frame: X_hold(f) =
    T(f)^-1 X_world(f), T the object's world pose against its start, so the base is a fixed body and the actuated part the one moving part.
    Writes out_bundle (bundle.npz, seat.json with 'hold', part_model.json of the joint with stage3/joint_load.json's resistance,
    grid_base.npz, grid_fixed.npz) and out_bundle/hold_path.npz (T, theta, carry, path_value). Returns dict(status, bundle_dir, hold_path)."""
    from fulldexart.scene import episode_object as EO
    src, ep, cd, ex, out = (Path(x) for x in (world_bundle, episode_dir, carry_dir, export_dir, out_bundle))
    out.mkdir(parents=True, exist_ok=True)
    b = dict(np.load(src / 'bundle.npz', allow_pickle=True))
    tab = np.load(cd / 'hold_table.npz', allow_pickle=True)
    spec = json.loads((ep / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    load = json.loads((ep / 'stage3/joint_load.json').read_text(encoding='utf-8'))
    seat = json.loads((src / 'seat.json').read_text(encoding='utf-8'))
    Mo = np.asarray(EO.object_world_matrix(ep)[0], float)
    T = np.asarray(b['part_T_world'], float)
    F = len(T)
    val = np.asarray(b['theta'], float)                             # the path value per frame
    tv, tq, tc = np.asarray(tab['value'], float), np.asarray(tab['q'], float), np.asarray(tab['carry'], bool)
    q = np.interp(val, tv, tq)
    k = np.clip(np.searchsorted(tv, val), 0, len(tv) - 1)
    carried = tc[k].copy()
    m0, m1 = [int(x) for x in seat['segments']['manipulation']]
    carried[:m0 + 1] = False; carried[m1:] = False
    Ti = np.linalg.inv(T)
    for key in ('wrist_T_world', 'palm_T_world'):
        b[key] = Ti @ np.asarray(b[key], float)
    R_, t_ = Ti[:, :3, :3], Ti[:, :3, 3]
    for key in ('body_hand_verts_world', 'body_ik_hand_verts_world'):
        b[key] = (np.einsum('fij,fnj->fni', R_, np.asarray(b[key], float)) + t_[:, None]).astype(np.float32)
    Sc = float(np.cbrt(abs(np.linalg.det(Mo[:3, :3]))))
    Rw = Mo[:3, :3] / Sc
    j = spec['joint']
    a = Rw @ np.asarray(j['axis'], float); a = a / np.linalg.norm(a)
    p0 = Mo[:3, :3] @ np.asarray(j['origin'], float) + Mo[:3, 3]
    b['theta'] = q
    b['axis_point_world'] = p0; b['axis_dir_world'] = a
    Tp = np.tile(np.eye(4), (F, 1, 1))
    for f in range(F):
        if j['kind'] == 'revolute':
            Rm = R.from_rotvec((q[f] - q[0]) * a).as_matrix()
            Tp[f, :3, :3], Tp[f, :3, 3] = Rm, p0 - Rm @ p0
        else:
            Tp[f, :3, 3] = (q[f] - q[0]) * a
    b['part_T_world'] = Tp
    np.savez_compressed(out / 'bundle.npz', **b)
    np.savez(out / 'hold_path.npz', T=T, theta=q, carry=carried, path_value=val)
    for f_ in src.iterdir():
        # tau_req_world is the path joint's load: the hold's need comes from the joint's own model
        if f_.is_file() and f_.name not in ('bundle.npz', 'seat.json', 'part_model.json', 'tau_req_world.npz', '.complete', 'wrist_extra.npz') and not f_.name.startswith('.'):
            shutil.copy2(f_, out / f_.name)
    if (src / 'wrist_extra.npz').exists():
        w = dict(np.load(src / 'wrist_extra.npz', allow_pickle=True))
        for key, v in list(w.items()):
            if key.endswith('_T_world') and np.ndim(v) == 3 and len(v) == F:
                w[key] = Ti @ np.asarray(v, float)
        np.savez_compressed(out / 'wrist_extra.npz', **w)
    grasp, side = seat['cid'].split('__')[0], seat['side']
    gb = ex / f"{seat['episode']}__{grasp}__{side}.base.npz"
    shutil.copy2(gb, out / 'grid_base.npz'); shutil.copy2(gb, out / 'grid_fixed.npz')
    seat['pins'] = {k_: [int(i) for i in v] for k_, v in seat['pins'].items()}
    drive = list(spec['drive_groups'])
    hold_g = [g_ for g_ in seat['pins'] if g_ not in drive]
    a_side = [g_ for g_ in hold_g if g_ in ('thumb', 'palm')]
    seat['opposing'] = [a_side, [g_ for g_ in hold_g if g_ not in a_side]]
    gw = np.array([0., 0., -9.81])
    com_w = Mo[:3, :3] @ np.asarray(spec['com_local'], float) + Mo[:3, 3]
    seat['hold'] = dict(grid='grid_base.npz', drive_groups=drive, mass_kg=float(spec['mass_kg']), com=com_w.tolist(), g=np.einsum('fji,j->fi', T[:, :3, :3], gw).round(6).tolist())
    (out / 'seat.json').write_text(json.dumps(seat, indent=1), encoding='utf-8')
    pm = dict(joint=j['kind'], mass_kg=float(spec.get('part_mass_kg', .02)), g_world=gw.tolist(), axis_point_world=p0.tolist(), axis_dir_world=a.tolist(), theta_start=float(q[0]))
    ctr = spec.get('part_center_local')
    if j['kind'] == 'revolute':
        pm.update(com_rest_world=(Mo[:3, :3] @ np.asarray(ctr, float) + Mo[:3, 3]).tolist(), I_kgm2=2e-5, tau_c_Nm=.02, visc=.002, tau_table=dict(theta=load['theta'], tau=load['tau']))
    else:
        pm.update(F_c_N=.5, visc_Ns_per_m=2., f_table=dict(s=load['s'], f=load['f']))
    pm['joint_load_source'] = load.get('source')
    (out / 'part_model.json').write_text(json.dumps(pm, indent=1), encoding='utf-8')
    (out / '.complete').touch()
    return dict(status='ok', bundle_dir=out, hold_path=out / 'hold_path.npz')


def compose_hold(run_dir, hold_bundle_dir, episode_dir):
    """The delivered object of a held run: the run's articulation_state.timeline.json with each part's own per-frame pose
    (part_transforms_local_yup): the held body where the hand simulation carried it (follow.npz hold_T_world), the actuated part on it at
    the joint value the simulation reached; after the last simulated frame the object stays where it was put down. The plan's timeline is
    kept as articulation_state.timeline.plan.json; run_dir/hold_world.npz holds the poses in the solver frame. Returns dict(status,
    timeline, plan_timeline, hold_world)."""
    from fulldexart.scene import episode_frame as EF
    from fulldexart.scene import episode_object as EO
    run, hb, E = Path(run_dir), Path(hold_bundle_dir), Path(episode_dir)
    fz = np.load(run / 'hand_sim' / 'follow.npz', allow_pickle=True)
    hp = np.load(hb / 'hold_path.npz', allow_pickle=True)
    spec = json.loads((E / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    Mo = np.asarray(EO.object_world_matrix(E)[0], float); Moi = np.linalg.inv(Mo)
    T = np.array(hp['T'], float); q = np.array(hp['theta'], float)
    F = len(T)
    fr = np.asarray(fz['frames'], int)
    ok = (fr >= 0) & (fr < F)
    T[fr[ok]] = np.asarray(fz['hold_T_world'], float)[ok]
    j = spec['joint']
    unit = np.pi / 180. if j['kind'] == 'revolute' else 1e-3
    qk = 'theta_q_deg' if 'theta_q_deg' in fz.files else 'theta_deg'
    q[fr[ok]] = np.asarray(fz[qk], float)[ok] * unit
    last = int(fr[ok].max())
    T[last + 1:] = T[last]; q[last + 1:] = q[last]
    ax = np.asarray(j['axis'], float); ax = ax / np.linalg.norm(ax); org = np.asarray(j['origin'], float)
    tl = json.loads((run / 'articulation_state.timeline.json').read_text(encoding='utf-8'))
    if not (run / 'articulation_state.timeline.plan.json').exists():
        shutil.copy2(run / 'articulation_state.timeline.json', run / 'articulation_state.timeline.plan.json')
    moving = [int(p) for p in spec['moving_pids']]; base = [int(p) for p in spec['base_pids']]
    n = len(tl['frames'])
    W = np.asarray(EF.world_to_solver(E), float); Wi = np.linalg.inv(W)
    Tp_s = np.tile(np.eye(4), (F, 1, 1))
    for k in range(min(n, F)):
        Lb = Moi @ T[k] @ Mo
        J = np.eye(4)
        dq = q[k] - float(j['lo'])
        if j['kind'] == 'revolute':
            Rm = R.from_rotvec(dq * ax).as_matrix(); J[:3, :3] = Rm; J[:3, 3] = org - Rm @ org
        else:
            J[:3, 3] = dq * ax
        Lm = Lb @ J
        tl['frames'][k]['part_transforms_local_yup'] = {**{str(p): Lb.tolist() for p in base}, **{str(p): Lm.tolist() for p in moving}}
        tl['frames'][k]['transform_local_yup'] = Lb.tolist()
        Tp_s[k] = W @ Mo @ J @ Moi @ Wi
    tl['affected_pids'] = sorted(base + moving)
    (run / 'articulation_state.timeline.json').write_text(json.dumps(tl), encoding='utf-8')
    np.savez(run / 'hold_world.npz', T=np.einsum('ij,fjk,kl->fil', W, T, Wi), Tp=Tp_s, moving=np.array(moving), q=q, world_T=T)
    return dict(status='ok', timeline=run / 'articulation_state.timeline.json', plan_timeline=run / 'articulation_state.timeline.plan.json',
                hold_world=run / 'hold_world.npz')
