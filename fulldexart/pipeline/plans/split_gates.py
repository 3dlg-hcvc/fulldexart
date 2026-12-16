"""Checks of the part-split grasp steps. Each check reads a step's output and returns its record: verdict 'pass' or 'fail', the reason,
and the values it read. A check never stops the plan: the plan simulates the best candidate it has and keeps the record; a missing
input raises.

  place    the stage-3 template placement accepted a candidate
  review   the reviewed template over the joint's full travel: the drive pad stays on the moved drive patch (within 3 mm) and the hand
           out of the base and the moved part (2 mm)
  drive    the drive step's own ok (every drive pad within 3 mm of its patch, and on a lever the face, finger and sweep checks) and the
           drive digit's depth in the actuated part and in the base (0.75 mm)
  push     the push evaluation's best optimized grasp passes the evaluation's own rule (pads within 1.5 mm and facing within 60 deg, rest
           penetration 0.75 mm)
  recv     a receiving-hand candidate is clear of the body over the manipulation (no skin inside it, 8 mm skin to skin)
  seat     the drive contact lies on the drive digit's distal pad (not a crease), within 3 mm of an actuating face
"""
import json
from pathlib import Path

import numpy as np

from fulldexart.pipeline.plans import split_episode as S

REACH_MM, PEN_MM = 3.0, 2.0          # full travel: a pad more than 3 mm off the patch cannot drive the joint; penetration 2 mm
DEPTH_MM = 0.75                      # rest penetration of a drive digit
HANDS_MM = 8.0                       # skin to skin between the receiving hand and the body


def _record(ok, rec, why):
    return dict(rec, verdict='pass' if ok else 'fail', reason=why)


def place(episode_dir):
    """The placement record stage3/grasp_retargeting.json accepted a candidate."""
    ep = Path(episode_dir)
    d = json.loads((ep / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8'))
    rows = [dict(id=c.get('id'), status=c.get('status'), reason=str(c.get('reason') or '')[:200]) for c in d.get('candidates') or []]
    acc = [c for c in d.get('candidates') or [] if c.get('accepted')]
    ok = bool(d.get('accepted')) and bool(acc)
    return _record(ok, dict(check='place', episode=ep.name, selected=d.get('selected'), candidates=rows),
                   f"placement accepted ({acc[0].get('id')}, feature pid {acc[0].get('feature_pid')})" if ok else
                   'no geometry-grounded demonstrated grasp: ' + '; '.join(f"{r['id']}: {r['reason']}" for r in rows))


def review(review_json):
    """The review's full-travel rows: at every stroke fraction the pad within 3 mm of the moved patch and the hand within 2 mm of the
    object."""
    d = json.loads(Path(review_json).read_text(encoding='utf-8'))
    rows = d.get('stroke') or []
    if not rows:
        raise ValueError(f'{review_json}: no stroke rows')
    bad = [r for r in rows if float(r.get('reach_mm', 0.)) > REACH_MM or float(r.get('pen_mm', 0.)) > PEN_MM]
    rec = dict(check='review_full_travel', json=str(review_json), stroke=rows, travel=d.get('travel'), travel_unit=d.get('travel_unit'),
               excursion_deg=d.get('stroke_excursion_deg'), drive_cos=d.get('drive_cos'), drive_offset_mm=d.get('drive_offset_mm'),
               object_in_hand_mm=d.get('object_in_hand_mm'), capacity_alpha=(d.get('capacity_weight_and_drive') or {}).get('alpha'),
               lever_mm=d.get('lever_mm'), drive_force_N=d.get('drive_force_N'), limits=dict(reach_mm=REACH_MM, pen_mm=PEN_MM))
    return _record(not bad, rec, 'full travel: pad on the moved patch and hand out of the object at every fraction '
                   f"(reach max {max(float(r['reach_mm']) for r in rows):.2f} mm, pen max {max(float(r['pen_mm']) for r in rows):.2f} mm)" if not bad else
                   'full travel fails at ' + ', '.join(f"frac {r['frac']}: reach {r['reach_mm']} mm, pen {r['pen_mm']} mm" for r in bad))


def drive(fit_dir):
    """The drive step's record (joint_grasp_trace.json 'drive_step'): its own ok and the drive digit's depths."""
    ds = json.loads((Path(fit_dir) / 'joint_grasp_trace.json').read_text(encoding='utf-8')).get('drive_step')
    if not ds:
        raise ValueError(f'{fit_dir}: no drive step record')
    gap = max((ds.get('pad_gap_mm') or {}).values() or [99.])
    reasons = []
    if not ds.get('ok'):
        failed = [k for k, v in (ds.get('ok_parts') or {}).items() if not v and k != 'centred_within_tol']
        reasons.append(f"drive step not ok: {', '.join(failed)} (pad {gap:.2f} mm off the patch)" if failed else f'pad {gap:.2f} mm off the drive patch (> 3 mm)')
    for k in ('in_part_mm', 'in_base_mm'):
        if float(ds.get(k) or 0.) > DEPTH_MM:
            reasons.append(f'drive digit {ds[k]} mm {"in the actuated part" if k == "in_part_mm" else "in the base"} (> {DEPTH_MM} mm)')
    return _record(not reasons, dict(check='drive_step', fit=str(fit_dir), drive_step=ds, limits=dict(pad_gap_mm=3.0, depth_mm=DEPTH_MM)),
                   f"pad {gap:.2f} mm off the patch, depth part {ds.get('in_part_mm')} / base {ds.get('in_base_mm')} mm"
                   + (f", lever {ds.get('pad_lever_mm')} mm (target {ds.get('lever_target_mm')})" if ds.get('lever_target_mm') else '') if not reasons else '; '.join(reasons))


def push(eval_json, episode, grasp, side):
    """The push evaluation's best optimized grasp (passing first, then the worst pad gap, then penetration). The record's 'cid' (the grasp
    candidate id) names it."""
    d = json.loads(Path(eval_json).read_text(encoding='utf-8'))
    r = d.get(f'{episode}::{grasp}::{side}::push')
    if not r:
        raise ValueError(f'{eval_json}: no push evaluation for {episode}::{grasp}::{side}')
    allf = r.get('all') or []
    if not allf:
        return _record(False, dict(check='push', eval=str(eval_json), fits=0, cid=None), 'the push optimization made no grasp')
    order = lambda f: (not f['passes'], f['worst_pad_mm'], f['penetration_mm'])
    best = min(allf, key=order)
    keep = ('fit', 'passes', 'worst_pad_mm', 'mean_pad_mm', 'penetration_mm', 'pad_near_mm', 'pad_facing_deg', 'comfort_pct', 'part_in_hand_mm')
    rec = dict(check='push', eval=str(eval_json), fits=len(allf), passing=sum(bool(f['passes']) for f in allf), best={k: best.get(k) for k in keep},
               ranked=[{k: f.get(k) for k in ('fit', 'passes', 'worst_pad_mm', 'penetration_mm')} for f in sorted(allf, key=order)], cid=best['fit'])
    return _record(bool(best['passes']), rec, f"best {best['fit']}: passes, worst pad {best['worst_pad_mm']} mm, pen {best['penetration_mm']} mm" if best['passes'] else
                   f"no optimized grasp passes the evaluation rule ({len(allf)} grasps; best {best['fit']}: worst pad {best['worst_pad_mm']} mm, pen {best['penetration_mm']} mm)")


def recv(episode_dir, run_dir, hand_file):
    """The receiving-hand candidates (hand_file, X_world) against the run's body over the manipulation segment, every second frame: no
    skin inside the body (but the receiving arm, which the body motion re-poses) and at least 8 mm skin to skin. Passes when one is clear."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    from fulldexart.scene import episode_frame as EF
    from fulldexart.scene.body_model import full_shape_smplx
    E, run = Path(episode_dir), Path(run_dir)
    X = np.asarray(np.load(hand_file, allow_pickle=True)['X_world'], float)
    zr = np.load(run / 'manipulation_motion_full.npz', allow_pickle=True)
    m0, m1 = [int(x) for x in json.loads((run / 'prior_motion_report.json').read_text(encoding='utf-8'))['segments']['manipulation']]
    Vb = np.asarray(zr['smplx_vertices'], float)
    mdl = full_shape_smplx('cpu', json.loads(str(zr['native_smplx_hand_json'])).get('gender', 'male'))
    Fb = np.asarray(mdl.faces, np.int64)
    W = np.asarray(mdl.lbs_weights.detach().cpu(), float)
    LEFT_ARM = [16, 18, 20] + list(range(25, 40))                  # left shoulder, elbow, wrist, left hand (SMPL-X joint order)
    arm = np.isin(W.argmax(1), LEFT_ARM)
    Wm = np.asarray(EF.world_to_solver(E), float); Wi = np.linalg.inv(Wm)
    frames = list(range(max(m0, 0), min(m1, len(Vb) - 1) + 1, 2))
    C = len(X)
    dmin, inside_n, worst_f = np.full(C, np.inf), np.zeros(C, int), [None] * C
    for f in frames:
        B = Vb[f] @ Wi[:3, :3].T + Wi[:3, 3]
        tree_rest, tree_all = cKDTree(B[~arm]), cKDTree(B)
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(B.astype(np.float32)), o3d.core.Tensor(Fb.astype(np.uint32)))
        occ = sc.compute_occupancy(o3d.core.Tensor(X.reshape(-1, 3).astype(np.float32)), nsamples=3).numpy().reshape(C, -1) > .5
        for ci in range(C):
            d = float(tree_rest.query(X[ci])[0].min())
            if occ[ci].any():                     # inside the body: counted unless the nearest body skin is the receiving arm's
                _, ia = tree_all.query(X[ci][occ[ci]])
                inside_n[ci] = max(inside_n[ci], int((~arm[ia]).sum()))
            if d < dmin[ci]:
                dmin[ci], worst_f[ci] = d, f
    rows = [dict(candidate=ci, body_gap_mm=round(float(dmin[ci]) * 1e3, 1), inside_body_vertices=int(inside_n[ci]), worst_frame=worst_f[ci],
                 clear=bool(inside_n[ci] == 0 and dmin[ci] * 1e3 >= HANDS_MM)) for ci in range(C)]
    ok = any(r['clear'] for r in rows)
    return _record(ok, dict(check='receive_body', episode=E.name, run=str(run), frames=[frames[0], frames[-1]] if frames else None, candidates=rows, limit_mm=HANDS_MM),
                   f"{sum(r['clear'] for r in rows)} of {len(rows)} receive candidates clear of the body (>= {HANDS_MM} mm, none inside)"
                   if ok else f"no receive candidate clear of the body: {[(r['candidate'], r['body_gap_mm'], r['inside_body_vertices']) for r in rows]}")


# ---- the drive contact on the distal pad

# MANO joints per digit (wrist 0; index 1-3, middle 4-6, little 7-9, ring 10-12, thumb 13-15): (MCP, PIP, DIP); thumb (CMC, MCP, IP)
DIGIT_JOINTS = dict(index=(1, 2, 3), middle=(4, 5, 6), little=(7, 8, 9), ring=(10, 11, 12), thumb=(13, 14, 15))
ZONE_NAMES = dict(finger=('distal pad', 'DIP crease', 'middle phalanx', 'PIP crease', 'proximal phalanx', 'MCP / palm'),
                  thumb=('distal pad', 'IP crease', 'proximal phalanx', 'MCP crease', 'metacarpal', 'CMC / palm'))
RIGID_W = .95          # distal-bone skinning weight between the crease rows (<= 0.90) and the pad rows (>= 0.96) of the palmar distal skin
DRIVE_COS = .5         # a face drives the joint when its outward normal opposes the motion by more than 60 deg
MAX_GAP_MM = 3.        # a pad more than 3 mm off the patch cannot drive the joint
PALMAR_COS = .25       # the pad: skin whose flat-hand normal . palmar > 0.25
BARY_N = 6             # 28 samples per skin triangle


def _bary(n):
    return np.array([(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)])


def polyline_s(P, X):
    """Arc length along the polyline P of each point's nearest point on it (and the distance to it)."""
    cum = np.r_[0., np.cumsum([np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)])]
    best = np.full(len(X), np.inf); s = np.zeros(len(X))
    for i in range(len(P) - 1):
        a, ab = P[i], P[i + 1] - P[i]
        L2 = float(ab @ ab)
        t = np.clip(((X - a) @ ab) / L2, 0., 1.)
        d = np.linalg.norm(X - (a + t[:, None] * ab), axis=1)
        m = d < best
        best[m] = d[m]; s[m] = cum[i] + t[m] * np.sqrt(L2)
    return s, best, cum


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def ang(a, b):
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    return round(float(np.degrees(np.arccos(np.clip(a @ b, -1., 1.)))), 1)


def load_hand(F):
    """The optimized grasp's hand (last row) plus its joints and its rest (flat) hand of the same shape."""
    import torch
    z = dict(np.load(F / 'joint_grasp_trace.npz', allow_pickle=True))
    V = np.asarray(z['hand_vertices'][-1], float)
    Fh = np.asarray(z['hand_faces'], np.int64)
    nat = json.loads(str(z['native_smplx_hand_json'])) if 'native_smplx_hand_json' in z else None
    prm = dict(betas=np.asarray(z.get('hand_betas', np.zeros(10)), np.float32), global_orient=np.asarray(z['hand_global_orient'][-1], np.float32),
               hand_pose=np.asarray(z['hand_pose'][-1], np.float32), transl=np.asarray(z['hand_transl'][-1], np.float32),
               scale=float(z.get('hand_scale', 1.)), is_rhand=bool(z.get('hand_is_rhand', True)))
    if nat:
        prm['native_smplx_hand'] = nat
    with torch.no_grad():
        Vf, J = S.K.mano_forward(prm, 'cpu')
        rest = dict(prm, global_orient=np.zeros(3, np.float32), hand_pose=np.zeros(45, np.float32), transl=np.zeros(3, np.float32))
        V0, J0 = S.K.mano_forward(rest, 'cpu')
    Vf, J = Vf.numpy().reshape(-1, 3).astype(float), J.numpy().reshape(-1, 3).astype(float)
    V0, J0 = V0.numpy().reshape(-1, 3).astype(float), J0.numpy().reshape(-1, 3).astype(float)
    err = float(np.abs(Vf - V).max())
    if err > 1e-3:      # stored vertices moved after the optimization by a rigid motion: the joints follow them
        ca, cb = Vf.mean(0), V.mean(0)
        U, _, Wt = np.linalg.svd((Vf - ca).T @ (V - cb))
        Rm = (U @ np.diag([1., 1., np.sign(np.linalg.det(U @ Wt))]) @ Wt).T
        J = (J - ca) @ Rm.T + cb
    return dict(V=V, F=Fh, J=J, V0=V0, J0=J0, fk_err_mm=round(err * 1e3, 3), native=bool(nat), is_r=prm['is_rhand'], hand_pose=prm['hand_pose'])


def digit_model(H, g):
    """Per-vertex s (mm from the distal joint, rest hand) and the landmarks of digit g from the hand model."""
    rp, rm_, rd = S.FINGER_REGIONS[g]
    jm, jp, jd = DIGIT_JOINTS[g]
    tip = S.TIP[g]
    V0, J0 = H['V0'], H['J0']
    s0, _, cum = polyline_s([J0[jm], J0[jp], J0[jd], V0[tip]], V0)
    s0 = (s0 - cum[2]) * 1e3
    Lp, Lm, Ld = (np.diff(cum) * 1e3).tolist()
    W = S.K.get_model('cpu', True).lbs_weights.detach().cpu().numpy()        # MANO skinning: column j = the bone joint j turns
    pal = np.asarray(S.pad_vertices()[rd])
    rig = pal[W[pal, jd] >= RIGID_W]
    crease_rows = pal[W[pal, jd] < RIGID_W]
    edge = float(s0[rig].min())
    core = np.asarray(S.pad_core(rd))
    pad_c = float(s0[core].mean())
    names = ZONE_NAMES['thumb' if g == 'thumb' else 'finger']
    marks = [(names[1], 0.), (names[2], -Lm / 2), (names[3], -Lm), (names[4], -Lm - Lp / 2), (names[5], -Lm - Lp)]
    dor = np.setdiff1d(np.flatnonzero(S.region_of_vertex() == rd), pal)
    gap_w = (round(float(W[crease_rows, jd].max()), 3) if len(crease_rows) else None, round(float(W[rig, jd].min()), 3))
    _, Nr, palr, _ = S.rest_normals()
    return dict(g=g, regions=(rp, rm_, rd), joints=(jm, jp, jd), tip=tip, s0=s0, W=W, jd=jd, jp=jp, pal=pal, dor=dor, core=core, cpal=Nr @ palr,
                pad_edge_mm=edge, crease_row_mm=float(s0[crease_rows].max()) if len(crease_rows) else None, pad_centre_mm=pad_c,
                tip_mm=float(s0[tip]), seg_mm=(Lp, Lm, Ld), marks=marks, names=names, weight_gap=gap_w)


def zone_of(s, D):
    if s >= D['pad_edge_mm']:
        return D['names'][0]
    return min(D['marks'], key=lambda m: abs(s - m[1]))[0]


def zones_of(s, D):
    """zone_of for an array of s."""
    s = np.asarray(s, float)
    mk = np.array([m[1] for m in D['marks']])
    lab = np.array([m[0] for m in D['marks']], dtype=object)[np.argmin(np.abs(s[:, None] - mk[None]), 1)]
    lab[s >= D['pad_edge_mm']] = D['names'][0]
    return lab


def actuator(E, spec):
    """The actuated part in the world and its joint."""
    from fulldexart.scene import episode_object as EO
    ob = EO.load_object(E / 'stage3')
    M = np.asarray(ob['object_world_matrix'], float)
    Vs, Fs, n = [], [], 0
    for p in spec['moving_pids']:
        v, f = ob['part_world'][int(p)]
        Vs.append(np.asarray(v, float)); Fs.append(np.asarray(f, np.int64) + n); n += len(v)
    j = spec['joint']
    ax = unit(M[:3, :3] @ np.asarray(j['axis'], float))
    org = (M @ np.r_[np.asarray(j.get('origin') or [0, 0, 0], float), 1.])[:3]
    return dict(V=np.concatenate(Vs), F=np.concatenate(Fs), kind=j['kind'], axis=ax, origin=org, lo=j.get('lo'), hi=j.get('hi'))


def skin_samples(H):
    """Barycentric samples of every skin triangle: posed point, outward face normal, area share, owning vertex (the nearest corner)."""
    import trimesh
    V, Fh = H['V'], H['F']
    m = trimesh.Trimesh(V, Fh, process=False)
    # outward whatever the winding: area x (centre - centroid) . normal sums to 3 x the volume about the centroid, positive for outward normals
    out_ = float((m.area_faces * ((m.triangles_center - V.mean(0)) * m.face_normals).sum(1)).sum())
    fn = m.face_normals * (1. if out_ > 0 else -1.)
    B = _bary(BARY_N)
    X = np.einsum('bk,fkd->fbd', B, V[Fh]).reshape(-1, 3)
    own = Fh[:, np.argmax(B, 1)].reshape(-1)
    return dict(X=X, B=B, fi=np.repeat(np.arange(len(Fh)), len(B)), n=np.repeat(fn, len(B), 0), A=np.repeat(m.area_faces / len(B), len(B)), own=own)


def closest(Act, X):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Act['V'].astype(np.float32)), o3d.core.Tensor(Act['F'].astype(np.uint32)))
    r = sc.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    cp = r['points'].numpy().astype(float); tid = r['primitive_ids'].numpy().astype(np.int64)
    T = Act['V'][Act['F'][tid]]
    fn = unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
    return cp, fn


def seat(episode_dir, fit_dir, delta_mm=2.):
    """The drive contact of an optimized held grasp: per drive digit the skin within delta_mm of its closest approach to an actuating face of the
    actuated part, its pressure-weighted centroid along the digit (rest hand), the zone it lies in, the push direction and lever. Passes when
    every drive digit is within 3 mm of an actuating face and its contact centroid lies on the distal pad, on the palmar side."""
    E, F = Path(episode_dir), Path(fit_dir)
    spec = json.loads((E / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    H = load_hand(F)
    Act = actuator(E, spec)
    Sm = skin_samples(H)
    cp, fn = closest(Act, Sm['X'])
    # unsigned: the surface is the contact plane; skin in the part (under 1 mm) counts by its depth as skin above it by its gap
    ds = np.linalg.norm(Sm['X'] - cp, axis=1)
    npart = fn * np.where((fn * Sm['n']).sum(1) > 0, -1., 1.)[:, None]      # the part's normal on the side facing the skin
    if Act['kind'] == 'prismatic':
        vel = np.tile(Act['axis'], (len(cp), 1))
    else:
        vel = unit(np.cross(Act['axis'], cp - Act['origin']))
    drives = (npart * vel).sum(1) < -DRIVE_COS
    reg_of = S.region_of_vertex()[Sm['own']]
    out = dict(episode=E.name, fit=str(F), cid=F.name, joint=Act['kind'], moving_pids=spec['moving_pids'], drive_groups=spec['drive_groups'],
               hand=dict(native=H['native'], right=H['is_r'], fk_err_mm=H['fk_err_mm']), delta_mm=delta_mm, digits={})
    # other hand regions on the actuated part (any face), within delta: a holding digit on the actuator blocks it
    regname = {r: f'{g} {k}' for g, rs in S.FINGER_REGIONS.items() for k, r in zip(('proximal', 'middle', 'distal') if g != 'palm' else ('upper', 'heel'), rs)}
    drive_regs = [r for g in spec['drive_groups'] for r in S.FINGER_REGIONS[g]]
    others = {}
    for r in np.unique(reg_of[ds < delta_mm * 1e-3]):
        if int(r) in drive_regs:
            continue
        k = (reg_of == r) & (ds < delta_mm * 1e-3)
        others[regname[int(r)]] = dict(gap_mm=round(float(ds[k].min()) * 1e3, 2), area_mm2=round(float(Sm['A'][k].sum()) * 1e6, 1))
    out['other_regions_on_actuator'] = others
    verdicts = []
    for g in spec['drive_groups']:
        D = digit_model(H, g)
        mine = np.isin(reg_of, D['regions'])
        # per-sample rest coordinate and distal-bone weight, barycentric from the corners
        Fh = H['F'][Sm['fi']]
        bw = np.tile(Sm['B'], (len(H['F']), 1))
        s_rest = (bw * D['s0'][Fh]).sum(1)
        w_dist = (bw * D['W'][Fh][:, :, D['jd']]).sum(1)
        c_pal = (bw * D['cpal'][Fh]).sum(1)
        lab_all = zones_of(s_rest, D)
        jm, jp, jd = D['joints']
        s_pos, _, cumP = polyline_s([H['J'][jm], H['J'][jp], H['J'][jd], H['V'][D['tip']]], Sm['X'])
        s_pos = (s_pos - cumP[2]) * 1e3
        pad_c_pos = float(((polyline_s([H['J'][jm], H['J'][jp], H['J'][jd], H['V'][D['tip']]], H['V'][D['core']])[0] - cumP[2]) * 1e3).mean())
        cand = mine & drives
        res = dict(model=dict(pad_edge_mm=round(D['pad_edge_mm'], 1), crease_row_mm=None if D['crease_row_mm'] is None else round(D['crease_row_mm'], 1),
                              pad_centre_mm=round(D['pad_centre_mm'], 1), tip_mm=round(D['tip_mm'], 1), segments_mm=[round(x, 1) for x in D['seg_mm']],
                              distal_weight_gap=D['weight_gap'], pad_centre_posed_mm=round(pad_c_pos, 1)))
        if not cand.any():
            res.update(verdict='fail', reason='no drive-digit skin faces an actuating surface of the part', contact=None)
            out['digits'][g] = res; verdicts.append(res); continue
        d0 = float(ds[cand].min())

        def contact(dl):
            band = cand & (ds <= d0 + dl * 1e-3)
            w = Sm['A'] * np.clip(d0 + dl * 1e-3 - ds, 0., None) * band
            W_ = w.sum()
            sc = float((w * s_rest).sum() / W_)
            o = np.argsort(s_rest[band]); cw = np.cumsum(w[band][o])
            q = lambda f: float(np.interp(f * W_, cw, s_rest[band][o]))
            zones = {zn: round(float(w[band & (lab_all == zn)].sum() / W_), 3) for zn in D['names']}
            zones = {k: v for k, v in zones.items() if v > 0}
            return dict(band=band, w=w, s=sc, s_pos=float((w * s_pos).sum() / W_), p10=q(.1), p90=q(.9), w_dist=float((w * w_dist).sum() / W_),
                        area=float(Sm['A'][band].sum()), zones=zones, palmar=float((w * c_pal).sum() / W_))
        c = contact(delta_mm)
        palmar = c['palmar'] > PALMAR_COS
        on_pad = c['s'] >= D['pad_edge_mm'] and palmar
        near = d0 <= MAX_GAP_MM * 1e-3
        ok = bool(on_pad and near)
        w = c['w']
        nbar = unit((w[:, None] * npart).sum(0)); f_push = -nbar
        vbar = unit((w[:, None] * vel).sum(0))
        pn = unit(H['V'][D['pal']].mean(0) - H['V'][D['dor']].mean(0))
        cpt = (w[:, None] * cp).sum(0) / w.sum()
        res['contact'] = dict(gap_mm=round(d0 * 1e3, 2), area_mm2=round(c['area'] * 1e6, 1), centroid_s_mm=round(c['s'], 1), centroid_s_posed_mm=round(c['s_pos'], 1),
                              extent_p10_p90_mm=[round(c['p10'], 1), round(c['p90'], 1)], zone=zone_of(c['s'], D),
                              to_pad_centre_mm=round(c['s'] - D['pad_centre_mm'], 1), to_pad_centre_posed_mm=round(c['s_pos'] - pad_c_pos, 1),
                              to_distal_crease_mm=round(c['s'], 1), to_pad_edge_mm=round(c['s'] - D['pad_edge_mm'], 1),
                              distal_bone_share=round(c['w_dist'], 3), palmar_cos=round(c['palmar'], 2), zone_shares=c['zones'],
                              point_world=[round(float(x), 5) for x in cpt])
        res['force'] = dict(pad_normal_vs_push_deg=ang(pn, f_push), push_vs_motion_deg=ang(f_push, vbar), pad_normal_vs_motion_deg=ang(pn, vbar),
                            note='push = frictionless contact force on the part, along the pressure-weighted contact normal')
        if Act['kind'] == 'revolute':
            r_ = cpt - Act['origin']
            res['lever'] = dict(contact_lever_mm=round(float(np.linalg.norm(r_ - (r_ @ Act['axis']) * Act['axis'])) * 1e3, 1),
                                push_moment_arm_mm=round(abs(float(Act['axis'] @ np.cross(r_, f_push))) * 1e3, 1))
        side = mine & ~drives & (ds <= d0 + delta_mm * 1e-3)
        if side.any():
            ws = Sm['A'] * np.clip(d0 + delta_mm * 1e-3 - ds, 0., None) * side
            res['non_actuating_contact'] = dict(area_mm2=round(float(Sm['A'][side].sum()) * 1e6, 1), centroid_s_mm=round(float((ws * s_rest).sum() / ws.sum()), 1),
                                                zone=zone_of(float((ws * s_rest).sum() / ws.sum()), D), gap_mm=round(float(ds[side].min()) * 1e3, 2))
        sens = {}
        for dl in (1., 2., 3.):
            cc = contact(dl)
            sens[f'{dl:g}'] = dict(centroid_s_mm=round(cc['s'], 1), zone=zone_of(cc['s'], D),
                                   verdict='pass' if (cc['s'] >= D['pad_edge_mm'] and cc['palmar'] > PALMAR_COS and near) else 'fail')
        res['delta_sweep'] = sens
        reasons = []
        if not near:
            reasons.append(f'drive digit {d0 * 1e3:.1f} mm off the actuating surface (> {MAX_GAP_MM:g} mm)')
        if c['s'] < D['pad_edge_mm']:
            reasons.append(f"contact centroid at {c['s']:.1f} mm from the {D['names'][1]} ({res['contact']['zone']}), "
                           f"{D['pad_edge_mm'] - c['s']:.1f} mm short of the pad's edge ({D['pad_edge_mm']:.1f} mm)")
        if not palmar:
            reasons.append(f"contact on the side / back of the digit (palmar cos {c['palmar']:.2f} <= {PALMAR_COS})")
        res['verdict'] = 'pass' if ok else 'fail'
        res['reason'] = '; '.join(reasons) if reasons else f"contact centroid on the distal pad ({c['s']:.1f} mm >= edge {D['pad_edge_mm']:.1f} mm)"
        out['digits'][g] = res
        verdicts.append(res)
    out['verdict'] = 'pass' if verdicts and all(v['verdict'] == 'pass' for v in verdicts) else 'fail'
    out['rule'] = ('pass iff every drive digit is within 3 mm of an actuating face and its contact centroid lies on the distal pad: '
                   's (mm along the digit from the DIP, rest hand) >= the pad edge, the first palmar distal skin row the distal bone carries alone, '
                   'and the contact on the palmar side (pressure-weighted flat-hand palmar cosine > 0.25)')
    return out
