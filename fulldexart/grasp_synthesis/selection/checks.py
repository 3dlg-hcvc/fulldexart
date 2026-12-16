"""Candidate checks of the grasp selection: is a validated grasp still valid once the part moves?

Each check follows the part's own motion with the candidate's hand carried rigidly by the moving part.
  export  the deformable hand simulation can build its inputs for the candidate's template and hand;
  grip    (prehensile) the contacts can move the part along its motion under the part's quasi-static load;
  push    (non-prehensile) some finger presses the part along its motion inside its friction cone;
  sweep   the hand stays out of the object's other parts, the floor and the still scene solids over the motion;
  wrist   an arm reaching from the body-aware stance keeps the wrist inside its range over the motion.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

SWEEP_MAX_MM = 0.75           # deepest hand point inside another part / the floor / a scene solid (the validation's start bound)
MU = 1.0                      # friction coefficient of the hand simulation
LIGHT_DRIVE_MIN = -0.1        # friction phases: some finger must not push against the motion
STICK = 1.0 / np.sqrt(1.0 + MU ** 2)   # a finger moves the part inside its friction cone
CONTACT_NEAR_M = 0.003        # hand vertices this close to the moving part are contacts
ARM_EXTENSION_MAX = 0.85      # the body's arm-extension cap: the shoulder lowers toward the wrist beyond it
ELBOW_SAMPLES, ROLL_SAMPLES = 72, 72
ARM_RADIUS_M = 0.035          # upper arm and forearm clearance from the object and the floor
WRIST_MAX_DEG = 10.0          # least summed wrist excess past the range, worst frame
_EXPORT = {}


def hand_of(ep, cand_dir):
    """The candidate's hand side, wrist position / rotation (world z-up) and its vertices at the end of the optimization."""
    import torch
    from fulldexart.scene import native_smplx_hand as NH
    z = np.load(Path(cand_dir) / 'joint_grasp_trace.npz', allow_pickle=True)
    side = str(np.asarray(z['hand_side']).reshape(())) if 'hand_side' in z.files else ('right' if bool(z['hand_is_rhand']) else 'left')
    params = dict(native_smplx_hand=json.loads(str(z['native_smplx_hand_json'])), is_rhand=bool(z['hand_is_rhand']),
                  scale=float(np.asarray(z['hand_scale']).reshape(())), hand_pose=np.asarray(z['hand_pose'][-1], np.float32),
                  global_orient=np.asarray(z['hand_global_orient'][-1], np.float32), transl=np.asarray(z['hand_transl'][-1], np.float32))
    with torch.no_grad():
        _V, J = NH.forward(params, 'cpu')
    p0, R0 = ep.hc.wrist(J.cpu().numpy().astype(np.float64), side)
    return side, p0, R0, np.asarray(z['hand_vertices'][-1], np.float64)


def check_sweep(ep, V, step=2):
    """Deepest hand point (mm) that enters a non-moving part of the object or goes below the floor over the motion, relative to
    the start (a point counts where it is inside a part now and was outside it at the start: the winding-number sign calls an
    open cavity, e.g. a chest frame around its drawer slot, solid); and the deepest hand point inside a still scene solid at any
    frame, the start included."""
    deep, at = 0.0, 0
    ins0 = None
    sdeep, sat, snode = 0.0, 0, None
    frames = list(range(0, len(ep.M), step)) + ([len(ep.M) - 1] if (len(ep.M) - 1) % step else [])
    for t in frames:
        P = V @ ep.M[t][:3, :3].T + ep.M[t][:3, 3]
        insk = []
        for b in ep.fix:
            io = np.zeros(len(P), bool)
            b.sdist(P, 0.05, io)
            insk.append(io)
        ins = np.stack(insk, 1) if insk else np.zeros((len(P), 0), bool)
        below = np.maximum(ep.floor_z - P[:, 2], 0.0)
        if ins0 is None:
            ins0, below0 = ins, below > 0
            start_inside = int(ins0.any(1).sum())
        new = (ins & ~ins0).any(1)
        pen = np.zeros(len(P))
        if new.any():
            depth = np.full(len(P), 0.0)
            for k in range(ins.shape[1]):
                m = ins[:, k] & ~ins0[:, k]
                if m.any():
                    depth[m] = np.maximum(depth[m], np.abs(ep.fix[k].sdist(P[m], 0.05)))
            pen = depth
        pen = np.maximum(pen, np.where(below0, 0.0, below))
        p = float(pen.max()) * 1e3
        if p > deep:
            deep, at = p, t
        for b in ep.scene:
            io = np.zeros(len(P), bool)
            sd = b.sdist(P, 0.05, io)
            if io.any():
                d = float(np.abs(sd[io]).max()) * 1e3
                if d > sdeep:
                    sdeep, sat, snode = d, t, b.name
    out = dict(sweep_mm=round(deep, 2), sweep_frame=int(at), sweep_start_inside=start_inside, sweep_ok=bool(deep <= SWEEP_MAX_MM))
    if ep.scene_check:
        out.update(sweep_scene_mm=round(sdeep, 2), sweep_scene_frame=int(sat), sweep_scene_node=snode, sweep_scene_nodes=len(ep.scene),
                   sweep_object_ok=out['sweep_ok'])
        out['sweep_ok'] = bool(out['sweep_ok'] and sdeep <= SWEEP_MAX_MM)
    return out


def part_load(ep, cpos):
    """The quasi-static force the hand must apply along the part's motion at the contacts (N; + pushes the part along its
    motion), per frame, split into the Coulomb floor F_c and the weight + counterbalance spring F_w(theta)."""
    pm = ep.part_model
    g = np.asarray(pm.get('g_world', (0, 0, -9.81)), float)
    if pm.get('joint', 'revolute') == 'prismatic':
        a = np.asarray(pm['axis_dir_world'], float)
        a = a / np.linalg.norm(a)
        fw = np.full(len(ep.M), -float(pm['mass_kg']) * float(g @ a))
        return dict(F_c=float(pm['F_c_N']), F_w=fw, lever_m=None)
    from scipy.spatial.transform import Rotation as Rot
    a = np.asarray(pm['axis_dir_world'], float)
    a = a / np.linalg.norm(a)
    p = np.asarray(pm['axis_point_world'], float)
    com0 = np.asarray(pm['com_rest_world'], float)
    m = float(pm['mass_kg'])
    th = np.array([float(Rot.from_matrix(Mt[:3, :3]).as_rotvec() @ a) for Mt in ep.M])
    sgn = float(np.sign(th[-1] - th[0]) or 1.0)
    r = max(float(np.linalg.norm(np.cross(cpos - p, a))), 0.02)
    tw = []
    for t_ in th:
        com = Rot.from_rotvec(a * t_).as_matrix() @ (com0 - p) + p
        tw.append(-float(np.cross(com - p, m * g) @ a) + float(pm.get('k_s_Nm_per_rad', 0.0)) * t_)
    return dict(F_c=float(pm['tau_c_Nm']) / r, F_w=np.asarray(tw) * sgn / r, lever_m=round(r, 3))


def grip_contacts(E, cand_dir, finger, near=CONTACT_NEAR_M):
    """The candidate's hand vertices within `near` of the moving part at its start state: closest points on the part, unit
    push directions into the part (-n, the face normal oriented toward the finger), the part's unit start velocity there,
    whether the point moves, finger names, weights 1 / (distance + 0.5 mm) and drive = push . velocity (world z-up); None
    without contacts."""
    import trimesh
    from fulldexart.pipeline import finger_drive as GD
    mesh, M = GD.episode_part(Path(E))
    z = np.load(Path(cand_dir) / 'joint_grasp_trace.npz', allow_pickle=True)
    Vh = np.asarray(z['hand_vertices'][-1], float)
    hm = trimesh.Trimesh(Vh, np.asarray(z['hand_faces'], int), process=False)
    nh = np.asarray(hm.vertex_normals, float)
    if np.mean(np.sum(nh * (Vh - Vh.mean(0)), 1)) < 0:
        nh = -nh
    cp, dist, tri = trimesh.proximity.closest_point(mesh, Vh)
    sel = np.nonzero(dist <= near)[0]
    if not len(sel):
        return None
    n = np.asarray(mesh.face_normals, float)[tri[sel]]
    n[np.sum(n * nh[sel], 1) > 0] *= -1
    v, moving = GD.velocity(M, cp[sel])
    push = -n
    return dict(points=cp[sel], push=push, velocity=v, moving=moving, finger=np.asarray(GD.NAMES)[finger[sel]],
                weight=1. / (dist[sel] + 5e-4), drive=np.sum(push * v, 1), hand_vertex=sel)


def check_grip(ep, cand_dir, finger):
    """Can the contacts move the part along its motion (drive = p . v per finger)?
      friction phases (weight + spring within the Coulomb floor): some finger must not push against the motion (drive >= -0.1);
      lift phases (the weight must be raised along the motion: a lid, a lamp arm going up): the squeeze must not push the part
        back down (the opposing banks' summed drive >= 0), or one finger lifts it inside its friction cone (drive >= 0.71);
      hold-back phases (a drop-down door) need nothing more: the part falls into the hand's opposing contacts."""
    from fulldexart.hand_simulation.opposition import opposing_for
    gc = grip_contacts(ep.E, cand_dir, finger)
    if gc is None:
        return dict(grip_ok=False, grip_why='no hand vertex within 3 mm of the moving part')
    fn, w, pv, moving = gc['finger'], gc['weight'], gc['drive'], gc['moving']
    per, cnt = {}, {}
    for f in np.unique(fn):
        m = (fn == f) & moving
        if m.any():
            per[str(f)] = round(float(np.average(pv[m], weights=w[m])), 3)
            cnt[str(f)] = int(m.sum())
    if not per:
        return dict(grip_ok=False, grip_why='contacts do not move with the part')
    opp = opposing_for(Path(cand_dir).name, list(per)) or [list(per)]
    banks = [[g for g in side if g in per] for side in opp]
    squeeze = round(float(sum(np.average([per[g] for g in b], weights=[cnt[g] for g in b]) for b in banks if b)), 3)
    load = part_load(ep, np.average(gc['points'], axis=0, weights=w))
    out = dict(grip_drive=per, grip_squeeze=squeeze, grip_best=max(per.values()))
    ok = max(per.values()) >= LIGHT_DRIVE_MIN
    why = [] if ok else ['every finger pushes against the motion']
    wt = np.abs(load['F_w']) > load['F_c']
    out['grip_load'] = dict(F_c_N=round(load['F_c'], 2), F_w_N=[round(float(load['F_w'].min()), 2), round(float(load['F_w'].max()), 2)],
                            weight_frames=int(wt.sum()), lever_m=load['lever_m'])
    ph = wt & (load['F_c'] + load['F_w'] > 0)
    out['grip_lift'] = bool(ph.any())
    if ph.any() and not (squeeze >= 0 or max(per.values()) >= STICK):
        ok = False
        why.append(f"lift phase ({int(ph.sum())} frames): squeeze {squeeze:+.2f} < 0 and no finger >= {STICK:.2f}")
    out.update(grip_ok=bool(ok), grip_why='; '.join(why) or None)
    return out


def check_export(E, grasp, side, device):
    """Can the deformable hand simulation build its inputs for this template and hand (the grasp source of the hand model's
    placement export)? Cached per (episode, template, side)."""
    key = (str(E), grasp, side)
    if key not in _EXPORT:
        from fulldexart.scene import joint_grasp_optimizer as J
        try:
            with tempfile.TemporaryDirectory() as tmp:
                J.fitting_source(Path(E), grasp, Path(tmp), device, hand_side=side)
            _EXPORT[key] = (True, None)
        except Exception as e:                        # noqa: BLE001 - any failure means the hand simulation cannot run it
            _EXPORT[key] = (False, f'{type(e).__name__}: {str(e)[:200]}')
            print(f'{Path(E).name}: the deformable hand simulation cannot take {grasp} ({side} hand): {_EXPORT[key][1]}', flush=True)
    return _EXPORT[key]


def check_push(ep, cand_dir, finger):
    """A non-prehensile candidate moves the part only by pressing (unilateral contacts): valid when some finger presses the part
    along its motion inside its friction cone (drive >= 1 / sqrt(1 + mu^2) = 0.71)."""
    gc = grip_contacts(ep.E, cand_dir, finger)
    if gc is None:
        return dict(grip_ok=False, grip_why='no hand vertex within 3 mm of the moving part', push=True)
    fn, w, pv, moving = gc['finger'], gc['weight'], gc['drive'], gc['moving']
    per = {}
    for f in np.unique(fn):
        m = (fn == f) & moving
        if m.any():
            per[str(f)] = round(float(np.average(pv[m], weights=w[m])), 3)
    if not per:
        return dict(grip_ok=False, grip_why='contacts do not move with the part', push=True)
    best = max(per.values())
    ok = best >= STICK
    return dict(grip_ok=bool(ok), grip_drive=per, grip_best=best, push=True,
                grip_why=None if ok else f'push: no finger presses along the motion inside its friction cone (best {best:.2f} < {STICK:.2f})')


def is_push_candidate(cand_dir):
    """Non-prehensile candidates live in the optimization's push variant folders."""
    return Path(cand_dir).parent.name.endswith('_push')


def check_mixed(ep, cand_dir, finger):
    """One pool of prehensile and non-prehensile candidates: each takes its own contact check."""
    return check_push(ep, cand_dir, finger) if is_push_candidate(cand_dir) else check_grip(ep, cand_dir, finger)


def _rot_between(a, b):
    from scipy.spatial.transform import Rotation as Rot
    a = a / np.linalg.norm(a)
    v = np.cross(a, b)
    s = np.linalg.norm(v, axis=-1)
    c = b @ a
    fb = np.cross(a, [1., 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1., 0])
    ax = np.where(s[:, None] > 1e-9, v / np.maximum(s, 1e-12)[:, None], fb)
    ax = ax / np.linalg.norm(ax, axis=-1, keepdims=True)
    return Rot.from_rotvec(ax * np.arctan2(s, c)[:, None]).as_matrix()


def check_wrist(ep, side, p0, R0, stance, total_deg):
    """Least wrist excess (deg) per frame for an arm reaching the hand from the stance: the subject's standing shoulder, lowered
    toward the wrist only as far as the arm-extension cap needs; the elbow anywhere on its swivel circle, the forearm roll free;
    upper arm and forearm clear of the object and the floor. The excess sums the per-axis excess past the wrist range and the
    whole wrist angle past total_deg (None: per axis only)."""
    from scipy.spatial.transform import Rotation as Rot
    from fulldexart.hand_simulation import wrist_range as WR
    if stance is None:
        return dict(wrist_ok=None, wrist_why='no clear facing stance')
    b = ep.body[side]
    hd = np.radians(float(stance['facing_deg']) + 90.)
    left = np.array([np.cos(hd), np.sin(hd)])
    xy = np.asarray(stance['pelvis_xy'], float) + (1. if side == 'left' else -1.) * b['lat'] * left
    s0 = np.array([xy[0], xy[1], ep.floor_z + b['h']])
    c0 = WR.AXES_REST[side][0]
    Rc = Rot.from_rotvec(np.outer(np.radians(np.arange(0, 360, 360 / ROLL_SAMPLES)), c0)).as_matrix()
    B = np.asarray(WR.ROM[side])
    sw = np.radians(np.arange(0, 360, 360 / ELBOW_SAMPLES))
    reach = ARM_EXTENSION_MAX * (b['lu'] + b['lf'])
    along, along_axes, crouch = [], [], 0.0
    for t in ep.frames:
        Rt = ep.M[t][:3, :3] @ R0
        pt = ep.M[t][:3, :3] @ p0 + ep.M[t][:3, 3]
        v = s0 - pt
        dist = np.linalg.norm(v)
        s = s0 if dist <= reach else pt + v / dist * reach
        crouch = max(crouch, float(s0[2] - s[2]))
        av = s - pt
        da = np.linalg.norm(av)
        ah = av / da
        x = (b['lf'] ** 2 - b['lu'] ** 2 + da ** 2) / (2 * da)
        r = np.sqrt(max(b['lf'] ** 2 - x ** 2, 0.))
        t1 = np.cross(ah, [0, 0, 1.])
        t1 = t1 / np.linalg.norm(t1) if np.linalg.norm(t1) > 1e-6 else np.array([1., 0, 0])
        t2 = np.cross(ah, t1)
        El = pt + x * ah + r * (np.cos(sw)[:, None] * t1 + np.sin(sw)[:, None] * t2)
        d = (pt - El) / b['lf']
        Gf = np.einsum('nij,pjk->npik', _rot_between(c0, d), Rc)
        L = np.einsum('npji,jk->npik', Gf, Rt)
        c = WR.components(L.reshape(-1, 3, 3), side)
        exa_s = (np.maximum(B[:, 0] - c[:, :3], 0) + np.maximum(c[:, :3] - B[:, 1], 0)).sum(-1)
        exa = exa_s.reshape(ELBOW_SAMPLES, ROLL_SAMPLES).min(1)
        exc = exa if total_deg is None else (exa_s + np.maximum(c[:, 3] - float(total_deg), 0)).reshape(ELBOW_SAMPLES, ROLL_SAMPLES).min(1)
        segs = [pt + (El - pt) * k for k in np.linspace(0.15, 1.0, 5)] + [El + (s - El) * k for k in np.linspace(0.25, 1.0, 4)]
        P = np.stack(segs, 1).reshape(-1, 3)
        ok = (ep.sdf(P, ep.M[t]).reshape(ELBOW_SAMPLES, -1) >= ARM_RADIUS_M).all(1)
        along.append(float(exc[ok].min()) if ok.any() else float(exc.min()) + 0.0)
        along_axes.append(float(exa[ok].min()) if ok.any() else float(exa.min()) + 0.0)
    mx, mxa = max(along), max(along_axes)
    return dict(wrist_ok=bool(mx <= WRIST_MAX_DEG), wrist_excess_deg=round(mx, 1), wrist_along=[round(a, 1) for a in along],
                wrist_crouch_m=round(crouch, 2), wrist_excess_axes_deg=round(mxa, 1))
