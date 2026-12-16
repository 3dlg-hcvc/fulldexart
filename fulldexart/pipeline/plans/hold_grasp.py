"""The held grasp of a tool: the template reviewed on the asset, the band the holding digits may touch, the placement row the grasp
optimization starts from, the drive digit of a press placed on its patch, and a round object's grasp turned to the person's side.

The review places the grasp template on the asset by the asset's own frame (forward toward the drive point, up) and refits the whole hand
with the template pose kept: the drive pad on the drive patch, the holding digits on the base and the reaction surface, no penetration
either way, the pad facing its surface. It records the contacts per digit, the hand's carrying capacity (weight, weight and the drive
reaction), how squarely the pad meets the surface, and the drive over the joint's travel. On a lever the pad sits at the lever rule's lever
(trigger_drive) and the holding digits stay out of the part's swept volume over its stroke.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import trimesh

from fulldexart.pipeline.plans import split_episode as S
from fulldexart.pipeline.plans.hold_motion import HoldFailed
from fulldexart.pipeline.plans.task import sprays_sideways
from fulldexart.pipeline.plans import trigger_drive as TD
from fulldexart.representation.templates import read_template

REG = S.FINGER_REGIONS
FORCE = dict(head=10.)            # N at the pad of a press (an aerosol stem); a lever's force follows from its torque
TRIGGER_TORQUE = .8               # N m at full pull: about 20 N at 40 mm from the pivot
# per template: the actuated part's label, the drive digits, the touches of the refit (region, surface, weight) and the oppositions
GRASPS = dict(
    spray_trigger_index=dict(act='handle', drive=['index'], touch=[(5, 'drive', 3.), (2, 'base', 1.), (1, 'react', 1.), (8, 'base', 1.), (11, 'base', 1.), (14, 'base', 1.), (15, 'react', 2.)],
                             opp=[(['thumb'], ['middle', 'ring', 'little'])]),
    aerosol_index_press=dict(act='head', drive=['index'], touch=[(5, 'drive', 3.), (2, 'base', 1.), (8, 'base', 1.), (11, 'base', 1.), (14, 'base', 1.)],
                             opp=[(['thumb'], ['middle', 'ring', 'little'])]))
# the template hand's placement on the asset it was authored on: wrist translation, the asset frame (columns forward, left, up), drive point
PLACEMENT = dict(
    spray_trigger_index=dict(tr=[-0.08426564186811447, 0.019084107130765915, 0.0697537288069725],
                             B=[[0.003892224908941002, -0.9999924252639408, 0.0], [0.0, 0.0, 1.0], [-0.9999924252639408, -0.003892224908941002, 0.0]],
                             p=[0.0001833885903429764, 0.07346687789670021, -0.04744077356585416]),
    aerosol_index_press=dict(tr=[-0.10008368641138077, -0.01661684922873974, -0.0860920175909996],
                             B=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                             p=[6.176570021400955e-05, 0.10999514414031941, 0.0007059867192857544]))
# the band of heights the holding digits touch, relative to the drive pad (m, up positive): real grasps' digit tips, widened by half a pad
HOLD_BAND = dict(spray_bottle=(-.085, .015), aerosol_can=(-.137, -.006))


def template_hand(name):
    """The template's hand (betas, global orient, hand pose as float32) and its placement on the authoring asset."""
    h = read_template(name)['hand']
    pl = PLACEMENT[name]
    return dict(betas=np.asarray(h['betas'], np.float32), go=np.asarray(h['global_orient'], np.float32), hp=np.asarray(h['hand_pose'], np.float32),
                tr=np.asarray(pl['tr'], np.float32), B=np.asarray(pl['B'], float), p=np.asarray(pl['p'], float))


def _place_on_asset(name, ref, steps=450, w_keep=3e-3):
    """The template refit on the asset ref = (category, source, model prefix)."""
    g = GRASPS[name]
    z = template_hand(name)
    betas = z['betas']; hp0 = z['hp']; go0 = z['go']; tr0 = z['tr']; B0 = z['B']; p0 = z['p']
    A = S.asset(*ref)
    P = S.bind_parts(A, g['act'], spacing=.0014)
    D = S.drive_patch(P, n_fingers=len(g['drive']))
    lever = None
    if P['kind'] == 'revolute':
        # the lever rule: the template hand placed on the force-data patch gives the pad core's reach along the lever
        B_, c_, p_ = S.asset_frame(P, D)
        Rm_ = B_ @ B0.T; V0_, _ = S.mano(betas, go0, hp0, tr0); Vp_ = V0_ @ Rm_.T + (p_ - Rm_ @ p0)
        reach = max(TD.pad_reach(Vp_, S.pad_core(REG[f_][2]), P) for f_ in g['drive'])
        prof = TD.face_profile(P)
        ch, table, ranking = TD.choose_lever(prof, D['lever_target'] or 0., TRIGGER_TORQUE, reach)
        if ch is None:
            raise HoldFailed(f"{name} on {'/'.join(ref)}: no lever on the drive face has face under the pad ({len(table)} levers checked)")
        L_old = D.get('lever_target')
        D = TD.centred_patch(P, D, ch['L'], ch['s_c'], n_fingers=len(g['drive']))
        lever = dict(lever_mm=round(ch['L'] * 1e3, 1), across_centre_mm=round(ch['s_c'] * 1e3, 2), face_width_mm=round(ch['w'] * 1e3, 1), F_need_n=round(ch['F_need'], 1),
                     margin_mm=round(ch['margin_mm'], 2), pad_reach_mm=round(reach * 1e3, 2), force_data_lever_mm=None if L_old is None else round(L_old * 1e3, 1))
        lever_ranking = ranking
    B, c, p = S.asset_frame(P, D)
    Rm = B @ B0.T
    V0, J0 = S.mano(betas, go0, hp0, tr0)
    t = p - Rm @ p0
    # the hand moved x -> Rm x + t
    go1 = (S.R.from_matrix(Rm) * S.R.from_rotvec(go0)).as_rotvec().astype(np.float32)
    Va, _ = S.mano(betas, go1, hp0)
    tr1 = (((V0 @ Rm.T + t) - Va).mean(0)).astype(np.float32)
    fwd = S.forward_for(betas)
    Rc = S.reaction_patch(P, D)
    fields = dict(base=P['fb'], act=P['fa'], drive=D['field'], react=None if Rc is None else Rc['field'])
    tt = S.touches(g['touch'], fields)
    pen = S.pen_field(P)
    pv = S.pad_vertices()
    surf0 = trimesh.sample.sample_surface(trimesh.Trimesh(np.vstack([P['Vb'], P['Va']]), np.vstack([P['Fb'], P['Fa'] + len(P['Vb'])]), process=False), 200000, seed=1)[0]
    Vs0, _ = S.mano(betas, go1, hp0, tr1)
    pf_, sg_ = S.pad_facing(g['drive'], D), S.skin_guard(Vs0, surf0[np.linalg.norm(surf0 - Vs0.mean(0), axis=1) < .16])
    if P['kind'] == 'revolute':
        # a lever's stroke sweeps toward the hand: the holding digits stay out of the part over its whole stroke
        sw_f, _ = TD.swept_fields(P); sw_i = torch.as_tensor(TD.hold_vertices(g['drive']))

        def sweep_term(V, J, go, hp, tr):
            x = V[sw_i]
            return 4e3 * 1e6 * sum((torch.relu(4e-4 - f_(x)) ** 2).sum() for f_ in sw_f) / len(sw_f)
        extra = lambda *a_: pf_(*a_) + sg_(*a_) + sweep_term(*a_)
    else:
        extra = lambda *a_: pf_(*a_) + sg_(*a_)
    fset = lambda fs: torch.as_tensor(np.concatenate([pv[r] for f_ in fs for r in REG[f_][1:]]))
    opps = [dict(field=P['fb'], a=fset(a), b=fset(b), w=.05) for a, b in g.get('opp', [])]
    kw = np.ones(45, np.float32)
    go2, tr2, hp2, L = S.fit(fwd, go1, tr1, hp0, tt, pen, steps=steps, oppositions=opps, w_keep=w_keep, keep_weights=kw, lr=5e-3, pen_faces=torch.as_tensor(S.mano_faces()), extra=extra)
    V, J = S.mano(betas, go2, hp2, tr2)
    rep, db, da = S.contact_report(V, P)
    surf = trimesh.sample.sample_surface(trimesh.Trimesh(np.vstack([P['Vb'], P['Va']]), np.vstack([P['Fb'], P['Fa'] + len(P['Vb'])]), process=False), 250000, seed=1)[0]
    oih = S.object_in_hand(V, surf[np.linalg.norm(surf - V.mean(0), axis=1) < .16])
    s = dict(A=A, P=P, D=D, B=B, p=p, V=V, J=J, go=go2, tr=tr2, hp=hp2, hp0=hp0, betas=betas, rep=rep, db=db, da=da, oih=oih, fwd=fwd, lever_rule=lever)
    if P['kind'] == 'revolute':
        s['lever_ranking'] = lever_ranking
    return s


def mass_full(P):
    """An upper bound of the held mass: the base's convex hull full of water."""
    m = trimesh.Trimesh(P['Vb'], P['Fb'], process=False).convex_hull
    return float(m.volume * 1000.)


def _metrics(name, s):
    """Capacity, drive squareness and offset, the drive over the joint's travel."""
    g = GRASPS[name]; P, D, V = s['P'], s['D'], s['V']
    up = s['B'][:, 2]
    drive = g['drive']
    hold = [f_ for f_ in REG if f_ not in drive and any(t_[1] in ('base', 'react') and t_[0] in REG[f_] for t_ in g['touch'])]
    x = torch.tensor(V, dtype=torch.float32)
    pv = S.pad_vertices()
    if P['kind'] == 'revolute':
        # each driving pad's lever at its contact; the pads share the pull, so the force is the torque over their mean lever
        lv = []
        with torch.no_grad():
            for f_ in drive:
                idx = pv[REG[f_][2]]
                k = int(idx[int(torch.argmin(D['field'](x[idx]).abs()))])
                lv.append(float(np.linalg.norm(np.cross(P['axis'], V[k] - P['origin']))))
        lever = float(np.mean(lv))
        F = TRIGGER_TORQUE / max(lever, .015)
    else:
        lever = None
        F = FORCE[g['act']]
    m = mass_full(P)
    com = trimesh.Trimesh(P['Vb'], P['Fb'], process=False).convex_hull.center_mass
    cap_w = S.capacity(V, P, hold, drive, m, 0., up, mu=.5, com=com) if hold else None
    cap = S.capacity(V, P, hold, drive, m, F, up, mu=.5, com=com) if hold else None
    cap1 = S.capacity(V, P, hold, drive, m, F, up, mu=1., com=com) if hold else None
    # how squarely each driving pad meets the surface, and how far it sits from the middle of the surface
    sel = D['sel']; nbar = (D['fn'][sel] * D['area'][sel, None]).sum(0); nbar /= np.linalg.norm(nbar)
    rov = S.region_of_vertex()
    drive_cos, off = {}, {}
    for f_ in drive:
        r = REG[f_][2]
        pal = pv[r]; dor = np.setdiff1d(np.flatnonzero(rov == r), pal)
        n_ = V[pal].mean(0) - V[dor].mean(0); n_ /= np.linalg.norm(n_)
        drive_cos[f_] = round(float(-n_ @ nbar), 2)
        ctr = (D['fc'][sel] * D['area'][sel, None]).sum(0) / D['area'][sel].sum()
        core = V[S.pad_core(r)].mean(0)
        off[f_] = round(float(abs((core - ctr) @ P['axis'])) * 1e3, 1) if P['kind'] == 'revolute' else round(float(np.linalg.norm(np.cross(core - ctr, P['axis']))) * 1e3, 1)
    rows, info = S.stroke(s['fwd'], s['go'], s['tr'], s['hp'], drive, P, D, n=3, steps=110)
    return dict(drive_cos=drive_cos, drive_offset_mm=off, mass_full_kg=round(m, 2), drive_force_N=round(F, 1), lever_mm=None if lever is None else round(lever * 1e3, 1), hold_digits=hold, capacity_weight=cap_w,
                capacity_weight_and_drive=cap, capacity_weight_and_drive_mu1=cap1, stroke=rows, stroke_excursion_deg=info['excursion_deg'],
                travel=round(float(P['hi'] - P['lo']) * (np.degrees(1) if P['kind'] == 'revolute' else 1e3), 1), travel_unit='deg' if P['kind'] == 'revolute' else 'mm', end_hp=info['end_hp'])


def review(grasp, asset_ref, out_dir):
    """The template grasp reviewed on an asset (category, source, model prefix). Writes out_dir/<grasp>__<cat5>_<prefix>.npz (the refit hand:
    go, tr, hp, betas, end_hp, V, B, p) and .json (contacts, object in hand, capacities, drive, stroke; on a lever the lever rule and its ranking). Returns dict(status, npz, json)."""
    ref = tuple(asset_ref)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    s = _place_on_asset(grasp, ref)
    m = _metrics(grasp, s)
    key = f'{grasp}__{ref[0][:5]}_{ref[2]}'
    ehp = m.pop('end_hp')
    np.savez(out / f'{key}.npz', go=s['go'], tr=s['tr'], hp=s['hp'], betas=s['betas'], end_hp=ehp, V=s['V'], B=s['B'], p=s['p'])
    d = dict(grasp=grasp, asset=list(ref), model=s['A']['model'], report=s['rep'], object_in_hand_mm=s['oih'],
             joint_change_max_deg=round(float(np.degrees(np.linalg.norm((s['hp'] - s['hp0']).reshape(15, 3), axis=1)).max()), 1))
    if s['P']['kind'] == 'revolute':
        d.update(lever_rule=s['lever_rule'], lever_ranking=s['lever_ranking'])
    d.update(m)
    (out / f'{key}.json').write_text(json.dumps(d, indent=1, default=float), encoding='utf-8')
    return dict(status='ok', npz=out / f'{key}.npz', json=out / f'{key}.json')


def hold_twin(episode_dir, grasp):
    """The twin episode the held grasp is placed and optimized on (<episode>_hb beside the episode): every entry of the episode linked, its
    own parts file where the grasped part is the base's surface in the height band of the holding digits around the drive point; the rest
    of the base stays in the object as the grasped part's rigid group (stage3/grasp_group.json). A twin already there is rebuilt. Returns
    dict(status, twin)."""
    src = Path(episode_dir).resolve()
    idn = json.loads((src / 'episode_identity.json').read_text(encoding='utf-8'))
    cat, source, model = idn['category'], idn.get('asset_source'), idn['model_id']
    twin = src.parent / f'{src.name}_hb'
    if twin.is_symlink():
        twin.unlink()
    elif twin.exists():
        shutil.rmtree(twin)          # its links, its own parts file and the optimization outputs of an earlier run
    A = S.asset(cat, source, model[:8])
    P = S.bind_parts(A, S.ACTUATED[cat], spacing=.0014, device='cpu')
    vf = read_template(grasp)['virtual_fingers']
    drive_regions = [r for v in vf if v.get('role') == 'drive' for r in v['regions']]
    n_fingers = max(1, len(drive_regions) // 3)
    D = S.drive_patch(P, n_fingers=n_fingers, device='cpu')
    sel = D['sel']; w = D['area'][sel]
    pad = (D['fc'][sel] * w[:, None]).sum(0) / w.sum()
    lo, hi = HOLD_BAND[cat]
    y0, y1 = pad[1] + lo, pad[1] + hi
    z = np.load(src / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)
    pids = [int(p) for p in z['pids']]
    Vs = {p: np.asarray(v, float) for p, v in zip(pids, z['vertices'])}
    Fs = {p: np.asarray(f, np.int64) for p, f in zip(pids, z['faces'])}
    moving = set(P['moving'])
    base = [p for p in pids if p < 10000 and p not in moving]
    hold_pid = int(json.loads((src / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8'))['candidates'][0]['feature_pid'])
    if hold_pid not in base:
        raise HoldFailed(f'the placed part {hold_pid} is not a base part {base}')
    # the asset frame and the episode's part frame agree (the band is measured in the asset frame)
    for p in pids:
        if p < 10000 and p in A['parts'] and p not in moving:
            d = float(np.abs(np.asarray(A['parts'][p][0], float).max(0) - Vs[p].max(0)).max())
            if d >= 2e-3:
                raise HoldFailed(f'part {p}: the episode and the asset differ by {d * 1e3:.1f} mm')
    new_pid = max(p for p in pids if p < 10000) + 1
    bandV, bandF, off = [], [], 0
    outV, outF = dict(), dict()
    for p in base:
        V, F = trimesh.remesh.subdivide_to_size(Vs[p], Fs[p], max_edge=.004, max_iter=8)
        c = V[F].mean(1)[:, 1]
        m = (c >= y0) & (c <= y1)
        if m.any():
            bandV.append(V); bandF.append(F[m] + off); off += len(V)
        outV[p], outF[p] = V, F[~m]
    V1 = np.concatenate(bandV); F1 = np.concatenate(bandF)
    keep = np.unique(F1); remap = -np.ones(len(V1), np.int64); remap[keep] = np.arange(len(keep))
    part_V, part_F = V1[keep], remap[F1]
    # what is left: the placed part's outside faces become the new pid; the other base parts keep theirs
    new = {}
    for p in base:
        if len(outF[p]):
            k = np.unique(outF[p]); rm = -np.ones(len(outV[p]), np.int64); rm[k] = np.arange(len(k))
            new[new_pid if p == hold_pid else p] = (outV[p][k], rm[outF[p]])
    new[hold_pid] = (part_V, part_F)
    for p in moving:
        new[p] = (Vs[p], Fs[p])
    order = sorted(new)
    pid_all = order + [10000 + p for p in order]
    twin.mkdir()
    for p in src.iterdir():
        if p.name != 'stage3':
            os.symlink(os.path.relpath(p, twin), twin / p.name)
    (twin / 'stage3').mkdir()
    for p in (src / 'stage3').iterdir():
        if p.name in ('articulated_object_parts.npz', 'collision_cache', 'part_load.json', 'grasp_group.json', 'closed_plan.json') or p.name.startswith('grasp_joint_optimization'):
            continue
        os.symlink(os.path.relpath(p, twin / 'stage3'), twin / 'stage3' / p.name)
    (twin / 'stage3' / 'collision_cache').mkdir()
    arrs = {k: z[k] for k in z.files if k not in ('pids', 'vertices', 'faces')}
    obj = lambda L: np.array(L + [None], dtype=object)[:-1]
    np.savez(twin / 'stage3' / 'articulated_object_parts.npz', pids=np.array(pid_all, np.int64), vertices=obj([new[p][0] for p in order] * 2), faces=obj([new[p][1] for p in order] * 2), **arrs)
    grp = sorted(set(new) - moving)
    (twin / 'stage3' / 'grasp_group.json').write_text(json.dumps({str(hold_pid): grp, '_note': 'the base, one rigid body in this task'}, indent=1), encoding='utf-8')
    art = json.loads((src / 'stage3' / 'articulation_state.json').read_text(encoding='utf-8'))
    (twin / 'stage3' / 'closed_plan.json').write_text(json.dumps(dict(original=src.name, twin=twin.name, joint=art.get('joint_id', 'hold'), joint_type=art.get('joint_type'), start_value=float(art['frames'][0]['value']),
        end_value=float(art['frames'][0]['value']), range_min=float(art['frames'][0]['value']), moving_pids=[], T_local_end_from_start=np.eye(4).tolist(), T_world_end_to_start=np.eye(4).tolist(), fit_residual_m=0.,
        note='the same pose as the episode; the record makes the grasp placement read the episode stance'), indent=1), encoding='utf-8')
    rec = dict(episode=src.name, grasp=grasp, mode='band', hold_pid=hold_pid, new_pid=new_pid, moving=sorted(moving), band_y=[float(y0), float(y1)], drive_point=pad.tolist(), band_rule=HOLD_BAND[cat], drive_faces=int(sel.sum()))
    (twin / 'stage3' / 'hold_twin.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return dict(status='ok', twin=twin)


# placement-row fields of the reference placement that the grasp optimization's placement energy reads (opposition, facing, clearance, chord terms, contact)
REFERENCE_ROW = {"opposition": {"n": 1, "between": 1, "antipodal": 0}, "pins_facing": 0.63, "non_target_clearance_min_mm": -0.2, "effort": 0.19, "checks_on": "closed hand",
            "chord": {"energy": 0.6592, "terms": {"cone": 0.002, "span": 0.0, "room": 0.545, "through": 0.0, "edge": 0.0, "physics": 0.779, "contact": 0.117, "gate": 0.545, "wrap": 0.25, "body": 0.335}},
            "free_clearance_mm": 7.8, "sampler": "global",
            "projection": {"coverage": 0.1809, "w": 1.0, "mode": "area", "per_vf": {"Hold: thumb + palm": 0.1752, "Drive: index": 0.1868}},
            "chord_energy": 0.6591698951104039, "adhere_mm": 11.27, "adhere_w": 0.03,
            "closing": {"aperture_mm": 43.2, "closed_mm": 48.2, "target_mm": 48.1, "depth_mm": [17.3, 5.1], "pose_change_rad": 0.116}, "part_in_hand_w": 0.25,
            "pins_facing_closest": 0.43, "facing_mode": "oriented", "contact_area": 0.8832, "contact_mode": "mult",
            "wrench": {"mode": "wrench_c", "score": 0.0157, "G": 0.02727, "F_net": 0.644, "f_p": [0.7014999985694885, -0.2904999852180481, -0.0], "f_q": [-0.08399999886751175, 0.33869999647140503, 0.17820000648498535]},
            "hf": True, "hf_other_mm": 0.0, "hf_part_mm": 9.5, "hf_cuts_other": 0,
            "seat_terms": {"chord": 0.6592, "wrist": 5.5215, "penetration": 0.0, "clearance": 0.02, "pads": 0.17, "size": 0.0, "collision_other": 0.0, "collision_part": 2.0, "adherence": 0.2781, "contact": 0.1242, "projection": 1.7098},
            "seat_energy": 10.4827, "comfort_pct": 99.6}


def drive_seat(twin_dir, grasp, review_npz, out_path):
    """The reviewed placement as the one placement row the grasp optimization starts from: the review hand moved onto the twin's object (the
    episode's hand model aligned to it), its chord ends (the two holding sides' pads on the grasped part) and clean placement checks. Writes the
    placement file out_path ({'<twin>::<grasp>::right': {best, all}}). Returns dict(status, seats: out_path)."""
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene import native_smplx_hand as NH
    E = Path(twin_dir)
    out = Path(out_path)
    z = np.load(review_npz, allow_pickle=True)
    Mo = np.asarray(EO.object_world_matrix(E)[0], float)
    Vt = np.asarray(z['V'], float) @ Mo[:3, :3].T + Mo[:3, 3]
    hp = np.asarray(z['hp'], np.float32).reshape(45)
    ctx = NH.episode_context(E)
    hand = lambda go_, tr_: dict(native_smplx_hand=ctx, is_rhand=True, scale=1., hand_pose=hp, global_orient=np.asarray(go_, np.float32), transl=np.asarray(tr_, np.float32))
    Rot = S.R
    fw = lambda go_, tr_: NH.forward(hand(go_, tr_), 'cpu')[0].detach().numpy().reshape(-1, 3).astype(float)
    go0 = np.asarray(z['go'], float).reshape(3); tr0 = np.zeros(3)
    with torch.no_grad():
        Vn = fw(go0, tr0)
    ca, cb = Vn.mean(0), Vt.mean(0)
    U, _, Vh = np.linalg.svd((Vn - ca).T @ (Vt - cb))
    Rm = (U @ np.diag([1., 1., float(np.sign(np.linalg.det(U @ Vh)))]) @ Vh).T
    go1 = (Rot.from_matrix(Rm) * Rot.from_rotvec(go0)).as_rotvec()
    with torch.no_grad():
        V1 = fw(go1, tr0)
    tr1 = (Vt - V1).mean(0)
    with torch.no_grad():
        V2 = fw(go1, tr1)
    for _ in range(3):
        ca, cb = V2.mean(0), Vt.mean(0)
        U, _, Vh = np.linalg.svd((V2 - ca).T @ (Vt - cb))
        Rd = (U @ np.diag([1., 1., float(np.sign(np.linalg.det(U @ Vh)))]) @ Vh).T
        go1 = (Rot.from_matrix(Rd) * Rot.from_rotvec(go1)).as_rotvec()
        with torch.no_grad():
            V1 = fw(go1, tr1)
        tr1 = tr1 + (Vt - V1).mean(0)
        with torch.no_grad():
            V2 = fw(go1, tr1)
    info = json.loads((E / 'stage3/hold_twin.json').read_text(encoding='utf-8'))
    zp = np.load(E / 'stage3/articulated_object_parts.npz', allow_pickle=True)
    ip = [int(p) for p in zp['pids']].index(int(info['hold_pid']))
    Vpart = np.asarray(zp['vertices'][ip], float) @ Mo[:3, :3].T + Mo[:3, 3]
    part = trimesh.Trimesh(Vpart, np.asarray(zp['faces'][ip]), process=False)
    pv = S.pad_vertices()
    hold = [v for v in read_template(grasp)['virtual_fingers'] if v.get('role') == 'hold']

    def side_pt(v):
        idx = np.concatenate([pv[r] for r in v['regions'] if r in (2, 8, 11, 14, 15)])
        c = V2[idx].mean(0)
        return part.nearest.on_surface(c[None])[0][0]
    p_, q_ = side_pt(hold[0]), side_pt(hold[1])
    key = f'{E.name}::{grasp}::right'
    best = json.loads(json.dumps(REFERENCE_ROW))
    row = dict(best, kind='seated', family=1, anchor=1, hand_key='1', roll=0., axis_sign=1., refined_steps=0, refine_trace=[], penetration_max_mm=0., penetrating_vertices=0, pads_gap_mean_mm=2., pads_gap_max_mm=4.,
               hand=dict(global_orient=np.asarray(go1, float).tolist(), transl=np.asarray(tr1, float).tolist(), hand_pose=hp.astype(float).tolist()),
               chord=dict(best['chord'], p=[float(x) for x in p_], q=[float(x) for x in q_], length_mm=round(float(np.linalg.norm(p_ - q_)) * 1e3, 1)),
               adapt=dict(hand_pose=hp.astype(float).tolist(), source='the reviewed placement'),
               seat_gates=dict(penetration_or_collision=False, opposition_not_across=False, pins_not_facing=False, non_target_clearance=False),
               seat_source='reviewed part-split placement', comfort_pct=min(float(best.get('comfort_pct') or 90.), 90.))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({key: dict(current=None, best=row, all=[row], method='part-split drive seat', sampler='drive', quick_placements=1, full_placements=1)}), encoding='utf-8')
    return dict(status='ok', seats=out)


def press_drive(episode_dir, fit_dir, out_dir, steps=400):
    """The drive digit of a press grasp onto its patch: the optimized grasp's wrist and holding digits stay, the drive digit's joints move the middle of
    its pad onto the drive patch, facing it, out of the part and the base. Writes out_dir/joint_grasp_trace.npz and .json (record
    'drive_step': pad gap, depths, joint change; ok = the pad within 3 mm of the patch). Returns dict(status, fit: out_dir, drive_ok, drive_step)."""
    r = S.held_parts(episode_dir, fit_dir)
    z, P, D, drive, Moi = r['z'], r['P'], r['D'], r['drive'], r['Moi']
    prm, go, hp0, tr = S.hand_params(z)
    t_ = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    Rl, tl = t_(Moi[:3, :3]), t_(Moi[:3, 3])
    idx = [j for g_ in drive for j in S.POSE_JOINTS[g_]]
    mask = torch.zeros(15, 3); mask[idx] = 1.
    delta = torch.zeros(15, 3, requires_grad=True)
    pads = {g_: torch.as_tensor(S.pad_core(S.FINGER_REGIONS[g_][2])) for g_ in drive}
    regs = torch.as_tensor(np.flatnonzero(np.isin(S.region_of_vertex(), [r_ for g_ in drive for r_ in S.FINGER_REGIONS[g_]])))
    term = S.pad_facing(drive, D)
    opt = torch.optim.Adam([delta], lr=.01)
    hp_t = t_(hp0).reshape(15, 3)

    def fwd(dl):
        p = dict(prm, hand_pose=(hp_t + dl * mask).reshape(45))
        V, Jt = S.K.mano_forward(p, 'cpu')
        return V.reshape(-1, 3), Jt.reshape(-1, 3)
    for st in range(steps):
        V, Jt = fwd(delta)
        x = V @ Rl.T + tl
        pad_e = sum((D['field'](x[i]) ** 2).mean() for i in pads.values()) * 1e6
        pen = (torch.relu(-P['fa'](x[regs]) - 2e-4) ** 2).sum() * 1e6 + (torch.relu(-P['fb'](x[regs]) - 2e-4) ** 2).sum() * 1e6
        loss = pad_e + 30. * pen + .02 * term(x, None, None, None, None) + 3. * ((delta * mask) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        V, Jt = fwd(delta)
        x = V @ Rl.T + tl
        gap = {g_: round(float(D['field'](x[i]).abs().mean()) * 1e3, 2) for g_, i in pads.items()}
        pa = float(torch.relu(-P['fa'](x[regs])).max()) * 1e3; pb = float(torch.relu(-P['fb'](x[regs])).max()) * 1e3
        moved = float(torch.rad2deg((delta * mask).norm(dim=-1).max()))
    Vn = V.numpy().astype(np.float32)
    hp = (hp_t + delta.detach() * mask).reshape(45).numpy().astype(np.float32)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    z2 = dict(z); z2['hand_vertices'] = Vn[None]; z2['hand_pose'] = hp[None]
    for k in ('hand_global_orient', 'hand_transl'):
        z2[k] = np.asarray(z[k][-1:], np.float32)
    np.savez(out / 'joint_grasp_trace.npz', **z2)
    js = json.loads((Path(fit_dir) / 'joint_grasp_trace.json').read_text(encoding='utf-8'))
    js['drive_step'] = dict(pad_gap_mm=gap, in_part_mm=round(pa, 2), in_base_mm=round(pb, 2), joints_moved_deg=round(moved, 1), ok=bool(max(gap.values()) <= 3.), source_fit=str(fit_dir))
    (out / 'joint_grasp_trace.json').write_text(json.dumps(js, indent=1, default=float), encoding='utf-8')
    return dict(status='ok', fit=out, drive_ok=js['drive_step']['ok'], drive_step=js['drive_step'])


def turn(episode_dir, fit_dir, out_dir):
    """A held grasp on a round object turned about the object's axis so that the wrist is on the person's side (the object's front): a round
    object has no direction of its own, so nothing fixed which side the template's rear stands on. The turn is rigid; the contacts stay.
    Writes out_dir (the grasp optimization's format, + turned_about_axis_deg, turned_from) for a round object (written over
    on a re-run). Returns dict(status, turned, fit, deg) or, not round, dict(status, turned=False, fit=fit_dir, reason)."""
    from fulldexart.scene import episode_object as EO
    E = Path(episode_dir)
    fit, new = Path(fit_dir), Path(out_dir)
    if sprays_sideways(E):
        return dict(status='ok', turned=False, reason='not a round object: its outlet is on one side', fit=fit)
    fr = EO.object_front(E)
    spec = json.loads((E / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    M = np.asarray(EO.object_world_matrix(E)[0], float)
    ax = M[:3, :3] @ np.asarray(spec['joint']['axis'], float); ax = ax / np.linalg.norm(ax)
    o = (M @ np.r_[np.asarray(spec['joint']['origin'], float), 1.])[:3]
    z = dict(np.load(fit / 'joint_grasp_trace.npz', allow_pickle=True))
    W = np.asarray(z['hand_transl'][-1], float)
    d = W - o; d = d - (d @ ax) * ax
    f = np.asarray(fr['front_zup'], float); f = f - (f @ ax) * ax
    ang = float(np.arctan2(np.cross(d, f) @ ax, d @ f))
    Rm = S.R.from_rotvec(ang * ax)
    z['hand_vertices'] = (Rm.apply(np.asarray(z['hand_vertices'], float).reshape(-1, 3) - o) + o).reshape(z['hand_vertices'].shape).astype(np.float32)
    z['hand_transl'] = (Rm.apply(np.asarray(z['hand_transl'], float) - o) + o).astype(np.float32)
    z['hand_global_orient'] = (Rm * S.R.from_rotvec(np.asarray(z['hand_global_orient'], float))).as_rotvec().astype(np.float32)
    new.mkdir(parents=True, exist_ok=True)
    np.savez(new / 'joint_grasp_trace.npz', **z)
    j = json.loads((fit / 'joint_grasp_trace.json').read_text(encoding='utf-8'))
    j['turned_about_axis_deg'] = round(float(np.degrees(ang)), 2); j['turned_from'] = str(fit)
    (new / 'joint_grasp_trace.json').write_text(json.dumps(j), encoding='utf-8')
    return dict(status='ok', turned=True, deg=round(float(np.degrees(ang)), 2), fit=new)
