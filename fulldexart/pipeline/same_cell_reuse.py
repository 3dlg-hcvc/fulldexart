"""Same-cell reuse of grasp synthesis results.

An interaction cell is the set of clips that move the same part of the same object in the same task and direction (a knob turned
either way makes two cells). Grasp synthesis runs on one clip of each cell, its reference (`reference`); `carry` gives every
other clip of the cell the reference's results, carried rigidly with the moving part to the clip's own start, and judges them
again on that clip.

The carry, per round of the reference (one round per hand):
  * Tw = P_dst inv(P_ref), with P(clip) the moving part's world pose at the clip's start: the clip's world matrix
    (accepted_iteration.json), the asset's y-up frame turned to z-up and the actuated joint at its initial value (scenario.json).
    Only each clip's own files are read: a closed twin, whose files link to its original episode's, is refused;
  * every optimized grasp of the round (the fit folders of its variants): the hand vertices carried, the MANO global orientation
    rotated and the translation solved about the hand's own zero-pose root joint (one carrier per grasp from its own hand: a left
    and a right hand have different root joints), checked by MANO itself (the carried parameters reproduce the carried vertices
    within MANO_TOL); the push block of a push grasp (contact and line-origin points, force and normal directions);
  * the round's placement and trace records, grasp chords, push-and-pull chords and push placements of the reference, carried and
    renamed to the clip.
The check, before anything is written: per optimized grasp, d(v) = the distance of each final hand vertex to the moving body (the
actuated part's rigid group in the asset with its fine sub-parts; the clip's own articulated parts placed in the world). Contact
vertices: d_ref <= CONTACT_MM, else the NEAREST nearest. The grasp passes when max |d_dst - d_ref| over them and
|min d_dst - min d_ref| are both within TOL_MM. One failing grasp in any round and nothing is carried.
The judging on the clip: its part load and grasp group when missing; the placement scoring of its prehensile pairs (the carried
variants and the clip's own optimized grasps); the hand-first collision measures, where a record whose grasp the clip's scene
cannot source is listed and dropped (grasp synthesis on the clip has no optimized grasp of it); the push records' evaluations and
measures are the reference's, renamed (they are relative to the part); then the validation rules of grasp synthesis (the
round's validated set). The carry record (carried_<clip>.json in the round folder) is written last: its presence marks the
clip as carried in that round.
"""
import functools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

RX = np.array([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   # the asset's y-up frame in the z-up world
CONTACT_MM, NEAREST, TOL_MM = 5.0, 16, 1.0     # the check: contact vertices within 5 mm (else the 16 nearest), 1 mm tolerance
MANO_TOL = 2e-4                                # m: MANO's carried hand against the carried vertices
START_FRAME = 15                               # a reference clip's part starts moving at or after this frame (a standard window)
POOL = 'pool'                                  # the variant of a clip's own optimized grasps in the placement scoring


def locations(round_dir, reference_dir, episode_dir):
    """The files of one round that the carry reads (the reference clip's) and writes (the clip's). The round folder
    <runs>/<round> holds per episode the evaluations (eval_<episode>.json), the hand-first measures (collide_<episode>.json),
    the carry record and the failure record, the placement and trace records (seats_* / trace_*), the grasp chords and
    the push placements, and the round's rules and placement ranking; the round's validated
    set (grasp synthesis' validated_dir) holds the evaluations with the validation rules' verdicts; an episode's optimized
    grasps lie in <episode>/stage3/<the variant's fit folder>/<fit>/, its own optimized grasps in <episode>/stage3/<pool>/.
    -> dict: the round folder, (reference file, clip file) pairs, the clip's records, the round's files, the validated set,
    fits(episode, variant), pool."""
    from fulldexart.grasp_synthesis.validation_rules import validated_dir
    R, ref, dst = Path(round_dir), Path(reference_dir).name, Path(episode_dir).name

    def pairs(pattern):
        return [(p, p.with_name(p.name.replace(ref, dst))) for p in sorted(R.glob(pattern))]

    return dict(
        round=R, evaluation=(R / f'eval_{ref}.json', R / f'eval_{dst}.json'),
        measures=(R / f'collide_{ref}.json', R / f'collide_{dst}.json'),
        record=R / f'carried_{dst}.json', failure=R / f'carry_failed_{dst}.json', validated=validated_dir(R),
        rules=R / 'round_rules.json', ranking=R / 'seat_ranking.json',
        placements=pairs(f'seats_*_{ref}.json'), traces=pairs(f'trace_*_{ref}.json'), chords=pairs(f'trace_*_{ref}.{ref}.chords.npz'),
        push=((R / f'push_{ref}.json', R / f'push_{dst}.json'), (R / f'push_{ref}.npz', R / f'push_{dst}.npz')),
        fits=lambda episode, variant: Path(episode) / 'stage3' / f'grasp_joint_optimization_round_{R.name}_{variant}',
        pool='grasp_joint_optimization')


def reference(episodes):
    """The reference clip of each clip's interaction cell -> {episode: its cell's reference episode; None for a reference}.
    The cell: the object (class, source, model), the actuated part, the task and the direction of the motion. The reference: a
    clip whose part starts moving at or after START_FRAME first; among openings the start closest to closed (the smallest
    |joint value|: the joints are closed at 0); then the clip's name."""
    cells = {}
    for e in map(Path, episodes):
        sc = json.loads((e / 'scenario.json').read_text(encoding='utf-8'))
        clip = json.loads((e / 'stage3' / 'parahome_clip.json').read_text(encoding='utf-8'))
        s, g = float(sc['articulation_start_value']), float(sc['articulation_end_value'])
        key = (sc['object_class'], sc['asset_source'], sc['model_id'], int(sc['actuated_pid']), sc['interaction_episode_id'],
               (g > s) - (g < s))
        rank = (int(clip['part_moves'][0][0]) < START_FRAME, abs(s) if g > s else 0., e.name)
        cells.setdefault(key, []).append((rank, e))
    out = {}
    for members in cells.values():
        ref = min(members, key=lambda m: m[0])[1]
        out.update({e: (None if e == ref else ref) for _, e in members})
    return out


def _own_json(episode_dir, rel):
    p = Path(episode_dir) / rel
    if p.is_symlink():
        raise ValueError(f'{p}: a linked file (a closed twin\'s?): only a clip\'s own files are carried from')
    return json.loads(p.read_text(encoding='utf-8'))


def part_pose(episode_dir):
    """The moving part's world pose at the clip's start, from the clip's own scenario.json and accepted_iteration.json."""
    from fulldexart.scene.asset import ArtiverseAsset
    from fulldexart.scene.config import asset_collection
    from fulldexart.scene.grasp import part_articulation_transform
    sc, acc = _own_json(episode_dir, 'scenario.json'), _own_json(episode_dir, 'accepted_iteration.json')
    M = np.asarray(acc['world_matrix'], float) @ RX
    pid = int(sc['actuated_pid'])
    key = next(k for k in sc['initial_joint_values'] if int(k.split(':')[0]) == pid)
    asset = ArtiverseAsset(sc['object_class'], sc['asset_source'], sc['model_id'], assets=asset_collection(episode_dir))
    art = next(x for x in asset.articulations if x.pid == pid)
    v = float(sc['initial_joint_values'][key])
    return (M @ part_articulation_transform(art.joint_type, art.axis, art.origin, v),
            dict(pid=pid, value=v, joint=key, model=sc['model_id']))


@functools.lru_cache(maxsize=None)
def rigid_group(object_class, asset_source, model_id, pid, assets):
    """The actuated part's rigid group in the asset (the grasped part of the placement scoring with the rigid grasp group) and the
    fine sub-parts (10000 + k) whose coarse owner is in it. The asset gives every clip of a cell the same group."""
    from fulldexart.grasp_synthesis.affordance_field import rigid_group as coarse_group
    from fulldexart.grasp_synthesis.grasp_group import fine_owners
    from fulldexart.scene.asset import ArtiverseAsset
    from fulldexart.scene.part_obstruction import Asset
    coarse = {int(x) for x in coarse_group(Asset(object_class, asset_source, model_id, assets=assets), int(pid))}
    owners = fine_owners(ArtiverseAsset(object_class, asset_source, model_id, assets=assets))
    return frozenset(coarse | {f for f, o in owners.items() if o in coarse})


class MovingBody:
    """The moving body of a clip at its start in the world: the actuated part's rigid group from the clip's own
    stage3/articulated_object_parts.npz (object frame), placed by the episode's object world matrix; `distance` is the exact
    unsigned point-to-triangle distance (open3d, float32)."""

    def __init__(self, episode_dir):
        import open3d as o3d
        from fulldexart.scene.config import asset_collection
        from fulldexart.scene.episode_object import object_world_matrix
        sc = _own_json(episode_dir, 'scenario.json')
        moved = rigid_group(sc['object_class'], sc['asset_source'], sc['model_id'], int(sc['actuated_pid']),
                            assets=asset_collection(episode_dir))
        parts = np.load(Path(episode_dir) / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)
        Mo = np.asarray(object_world_matrix(Path(episode_dir))[0], float)
        V, F, n = [], [], 0
        for p, v, f in zip([int(x) for x in parts['pids']], parts['vertices'], parts['faces']):
            if p in moved:
                v = np.asarray(v, float)
                V.append(v @ Mo[:3, :3].T + Mo[:3, 3])
                F.append(np.asarray(f, np.int64) + n)
                n += len(v)
        if not V:
            raise ValueError(f'{Path(episode_dir).name}: no part of the moving body in the articulated parts')
        self.pids = sorted(moved)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.concatenate(V).astype(np.float32)),
                                 o3d.core.Tensor(np.concatenate(F).astype(np.uint32)))

    def distance(self, X):
        import open3d as o3d
        return self.scene.compute_distance(o3d.core.Tensor(np.asarray(X, float).astype(np.float32))).numpy().astype(float)


def hand_of_trace(z):
    """The final hand of an optimization trace (joint_grasp_trace.npz) as MANO parameters."""
    hp = dict(betas=np.asarray(z['hand_betas'], float), global_orient=np.asarray(z['hand_global_orient'][-1], float),
              transl=np.asarray(z['hand_transl'][-1], float), hand_pose=np.asarray(z['hand_pose'][-1], float),
              is_rhand=bool(z['hand_is_rhand']), scale=float(z['hand_scale']))
    if 'native_smplx_hand_json' in z.files and str(z['native_smplx_hand_json']) not in ('', 'null'):
        hp['native_smplx_hand'] = json.loads(str(z['native_smplx_hand_json']))
    return hp


def carrier(Tw, hand):
    """The rigid carry Tw with this hand's root joint, and MANO's check of it: (carrier, max deviation in mm)."""
    import torch
    from fulldexart.grasp_synthesis.closed_plan_carry import Carry, root_joint
    J0, base, K, T = root_joint(hand)
    C = Carry(Tw, J0)
    with torch.no_grad():
        V0 = K.mano_forward(base, 'cpu')[0].detach().cpu().numpy().reshape(-1, 3)
        go2, tr2 = C.hand(np.asarray(hand['global_orient'], float), np.asarray(hand['transl'], float))
        V1 = K.mano_forward(dict(base, global_orient=T(go2), transl=T(tr2)), 'cpu')[0].detach().cpu().numpy().reshape(-1, 3)
    err = float(np.abs(V1 - C.pt(V0)).max())
    if err >= MANO_TOL:
        raise RuntimeError(f'the carried MANO hand is off by {err * 1000:.3f} mm')
    return C, err * 1000


def _rename(obj, src, dst):
    if isinstance(obj, dict):
        return {(k.replace(src, dst) if isinstance(k, str) else k): _rename(v, src, dst) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename(v, src, dst) for v in obj]
    if isinstance(obj, str):
        return obj.replace(src, dst)
    return obj


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding='utf-8')
    os.replace(tmp, path)


def _check_round(ref, dst, L, Tw, bodies, starts):
    """The check of one round, in memory -> (the round's record so far, the grasps to carry [(variant, fit folder, carrier)])."""
    ev = json.loads(L['evaluation'][0].read_text(encoding='utf-8'))
    variants = sorted({r.get('variant') for r in ev.values() if isinstance(r, dict) and r.get('variant') and r.get('variant') != POOL})
    fit_dirs = []
    for v in variants:
        fs = L['fits'](ref, v)
        if fs.is_dir():
            fit_dirs += [(v, c) for c in sorted(fs.iterdir()) if c.is_dir() and (c / 'joint_grasp_trace.npz').exists()]
    checks, plans = [], []
    for v, c in fit_dirs:
        z = np.load(c / 'joint_grasp_trace.npz', allow_pickle=True)
        C, mano_mm = carrier(Tw, hand_of_trace(z))
        Vr = np.asarray(z['hand_vertices'][-1], float).reshape(-1, 3)
        Vd = C.pt(Vr)
        dr, dd = bodies[0].distance(Vr), bodies[1].distance(Vd)
        sel = np.where(dr <= CONTACT_MM / 1000)[0]
        if len(sel) == 0:
            sel = np.argsort(dr)[:NEAREST]
        dmax = float(np.abs(dd[sel] - dr[sel]).max() * 1000)
        dmin = float(abs(dd.min() - dr.min()) * 1000)
        checks.append(dict(variant=v, fit=c.name, ok=dmax <= TOL_MM and dmin <= TOL_MM, contact_vertices=int(len(sel)),
                           max_diff_mm=round(dmax, 4), min_diff_mm=round(dmin, 4), ref_min_mm=round(float(dr.min() * 1000), 3),
                           dst_min_mm=round(float(dd.min() * 1000), 3), mano_check_mm=round(mano_mm, 5)))
        plans.append((v, c, C))
    rec = dict(ref=ref.name, dst=dst.name, round=L['round'].name, Tw=np.asarray(Tw).round(9).tolist(),
               rotation_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(Tw[:3, :3]) - 1) / 2, -1, 1)))), 4),
               translation_mm=round(float(np.linalg.norm(Tw[:3, 3])) * 1e3, 3), ref_start=starts[0], dst_start=starts[1],
               moved_pids_ref=bodies[0].pids, moved_pids_dst=bodies[1].pids, fits=len(checks),
               check_failed=sum(not x['ok'] for x in checks),
               check_rule=f'per fit: max |d_dst - d_ref| over the contact vertices (d_ref <= {CONTACT_MM} mm, else the {NEAREST} nearest) '
                          f'and |min d_dst - min d_ref| both <= {TOL_MM} mm (hand-to-moving-body distance at each clip\'s own start)',
               mano_check_mm_max=max([x['mano_check_mm'] for x in checks], default=None),
               contact_diff_mm_max=max([x['max_diff_mm'] for x in checks], default=None), checks=checks)
    return rec, plans, ev, variants


def _carry_fits(ref, dst, L, Tw, plans):
    """The optimized grasps written into the clip's fit folders (the hand and the push block carried, the rest copied)."""
    for v, c, C in plans:
        fd = L['fits'](dst, v) / c.name
        fd.mkdir(parents=True, exist_ok=True)
        for g in c.iterdir():
            if not g.is_file() or g.name.startswith('non_target_sdf'):
                continue
            if g.name == 'joint_grasp_trace.npz':
                z = dict(np.load(g, allow_pickle=True))
                z['hand_vertices'] = C.pt(z['hand_vertices'].reshape(-1, 3)).reshape(z['hand_vertices'].shape).astype(np.float32)
                go2, tr2 = C.hand(z['hand_global_orient'], z['hand_transl'])
                z['hand_global_orient'], z['hand_transl'] = go2.astype(np.float32), tr2.astype(np.float32)
                np.savez(fd / g.name, **z)
            elif g.name == 'joint_grasp_trace.json':
                j = json.loads(g.read_text(encoding='utf-8'))
                pr = j.get('push')
                if isinstance(pr, dict) and pr.get('contact') is not None:
                    pr = dict(pr)
                    for k in ('contact', 'line_origin'):
                        if pr.get(k) is not None:
                            pr[k] = C.pt(np.asarray(pr[k], float).reshape(1, 3)).reshape(3).round(7).tolist()
                    for k in ('force_dir', 'normal'):
                        if pr.get(k) is not None:
                            pr[k] = C.vec(np.asarray(pr[k], float).reshape(1, 3)).reshape(3).round(7).tolist()
                    pr['carried'] = dict(src=ref.name, Tw=np.asarray(Tw).round(9).tolist())
                    j['push'] = pr
                (fd / g.name).write_text(json.dumps(j, indent=1, default=float), encoding='utf-8')
            else:
                shutil.copyfile(g, fd / g.name)
        for g in c.parent.iterdir():                      # the variant folder's own files, once
            if g.is_file() and not (fd.parent / g.name).exists():
                shutil.copyfile(g, fd.parent / g.name)


def _carry_round_files(ref, dst, L, Tw, plans):
    """The reference's placement and trace records, grasp chords, push-and-pull chords and push placements of the round, carried
    and renamed to the clip (one carrier for the records' hands) -> the files written."""
    hands = (h for src, _ in L['traces'] for r in json.loads(src.read_text(encoding='utf-8')).values() if isinstance(r, dict)
             for h in (r.get('hands') or {}).values())
    hand = next(hands, None)
    Cs = carrier(Tw, hand)[0] if hand is not None else plans[0][2]
    written = []
    for src, out in L['placements'] + L['traces']:
        _write_json(out, _rename(Cs.json(json.loads(src.read_text(encoding='utf-8'))), f'{ref.name}::', f'{dst.name}::'))
        written.append(out.name)
    for src, out in L['chords']:
        z = dict(np.load(src, allow_pickle=True))
        for k in ('Vf', 'P', 'Q'):
            if k in z:
                z[k] = Cs.pt(z[k])
        if 'Nf' in z:
            z['Nf'] = Cs.vec(z['Nf'])
        np.savez(out, **z)
        written.append(out.name)
    R_, t_ = Tw[:3, :3], Tw[:3, 3]

    def pwalk(x, key=None):
        if isinstance(x, dict):
            return {k: pwalk(u, k) for k, u in x.items()}
        if isinstance(x, list):
            if key in ('contact', 'line_origin') and len(x) == 3 and all(isinstance(u, (int, float)) for u in x):
                return (np.asarray(x, float) @ R_.T + t_).round(7).tolist()
            if key in ('force_dir', 'normal') and len(x) == 3 and all(isinstance(u, (int, float)) for u in x):
                return (np.asarray(x, float) @ R_.T).round(7).tolist()
            return [pwalk(u, key) for u in x]
        return x
    (pj_src, pj_out), (pn_src, pn_out) = L['push']
    if pj_src.exists():
        _write_json(pj_out, _rename(pwalk(json.loads(pj_src.read_text(encoding='utf-8'))), ref.name, dst.name))
        written.append(pj_out.name)
    if pn_src.exists():
        z = dict(np.load(pn_src, allow_pickle=True))
        for k in ('V', 'Vf'):
            if k in z:
                z[k] = (np.asarray(z[k], float) @ R_.T + t_).astype(np.asarray(z[k]).dtype)
        np.savez(pn_out, **z)
        written.append(pn_out.name)
    return written


def _judge(ref, dst, L, ev_ref, variants, device):
    """The clip's own judging of its carried grasps -> (push record keys, prehensile pairs, unsourced records)."""
    from fulldexart.grasp_synthesis import placement_scoring, validation_round_collision, grasp_group, part_load
    R = L['round']
    if not (dst / 'stage3' / 'part_load.json').exists():
        part_load.write(dst)
    if not (dst / 'stage3' / 'grasp_group.json').exists():
        grasp_group.write(dst)
    ev_all = _rename(ev_ref, ref.name, dst.name)
    push_keys = [k for k, r in ev_all.items() if isinstance(r, dict) and r.get('variant') == 'push']
    pairs = sorted({k.rsplit('::', 1)[0] for k, r in ev_all.items() if isinstance(r, dict) and r.get('variant') != 'push'})
    ev_dst, co_dst = L['evaluation'][1], L['measures'][1]
    for f in (ev_dst, co_dst):
        if f.exists():
            f.unlink()                                    # an interrupted carry: judged again from scratch
    unsourced = {}
    if pairs:
        folders = [(v, L['fits'](dst, v).name) for v in variants if v != 'push'] + [(POOL, L['pool'])]
        placement_scoring.evaluate(ev_dst, folders, pairs, dst.parent, device)
        validation_round_collision.recollide(dst.name, [R.name], dst.parent, R.parent, device, unsourced=unsourced)
        if unsourced:
            e_ = json.loads(ev_dst.read_text(encoding='utf-8'))
            _write_json(ev_dst, {k: r for k, r in e_.items() if k not in unsourced})
    else:
        _write_json(ev_dst, {})
    if push_keys or not co_dst.exists():
        e_ = json.loads(ev_dst.read_text(encoding='utf-8')) if ev_dst.exists() else {}
        co = json.loads(co_dst.read_text(encoding='utf-8')) if co_dst.exists() else {}
        try:
            co_ref = _rename(json.loads(L['measures'][0].read_text(encoding='utf-8')), ref.name, dst.name)
        except (OSError, ValueError):
            co_ref = {}
        for k in push_keys:
            e_[k] = ev_all[k]
            if k in co_ref:
                co[k] = co_ref[k]
        _write_json(ev_dst, e_)
        _write_json(co_dst, co)
    return push_keys, pairs, unsourced


def carry(reference_episode, episode, *, result_dirs, device):
    """The reference clip's grasp synthesis results carried onto `episode`, a clip of the same cell, and judged on it.
    result_dirs: the reference's grasp synthesis result folders (one round per hand; the closed twins' rounds are not carried).
    -> {status: 'carried' | 'failed', result_dirs: the validated sets holding the clip's results, rounds: {round: record}}.
    'failed': a grasp of some round fails the check (nothing is written but the failure records) or no round holds an optimized
    grasp. A round whose carry record exists is carried already."""
    from fulldexart.pipeline.closed_state import SUFFIX
    ref, dst = Path(reference_episode), Path(episode)
    if ref.name == dst.name or ref.name.endswith(SUFFIX) or dst.name.endswith(SUFFIX):
        raise ValueError(f'{ref.name} -> {dst.name}: two different clips are needed, never a closed twin')
    rounds = [Path(r) for r in result_dirs if not Path(r).name.endswith(SUFFIX)]
    t0 = time.time()
    records, pending = {}, {}
    for R in rounds:
        L = locations(R, ref, dst)
        if L['record'].exists():
            records[R] = json.loads(L['record'].read_text(encoding='utf-8'))
        elif not L['evaluation'][0].exists():
            raise FileNotFoundError(f'{L["evaluation"][0]}: the reference round has not finished')
        else:
            pending[R] = L
    if pending:
        (P_ref, i_ref), (P_dst, i_dst) = part_pose(ref), part_pose(dst)
        if i_ref['model'] != i_dst['model'] or i_ref['pid'] != i_dst['pid']:
            raise ValueError(f'{ref.name} and {dst.name} are not the same object part ({i_ref} vs {i_dst})')
        Tw = P_dst @ np.linalg.inv(P_ref)
        bodies = (MovingBody(ref), MovingBody(dst))
        checked = {R: _check_round(ref, dst, L, Tw, bodies, (i_ref, i_dst)) for R, L in pending.items()}
        failed = {R for R, c in checked.items() if c[0]['check_failed']}
        empty = {R for R, c in checked.items() if not c[0]['checks']}
        failures = {}
        for R in failed | empty:
            failures[R] = dict(checked[R][0], at=time.strftime('%F %T'))
            if R in empty:
                failures[R]['error'] = 'the reference round has no fit folder'
            _write_json(pending[R]['failure'], failures[R])
        if failed or not (records or set(checked) - empty):
            return dict(status='failed', result_dirs=[], rounds={R.name: failures.get(R, checked[R][0]) for R in checked})
        for R in sorted(set(checked) - empty):
            L, (rec, plans, ev, variants) = pending[R], checked[R]
            for f in ('rules', 'ranking'):
                if not L[f].exists():
                    raise FileNotFoundError(f'{L[f]}: the round has no {L[f].name}')
            _carry_fits(ref, dst, L, Tw, plans)
            written = _carry_round_files(ref, dst, L, Tw, plans)
            push_keys, pairs, unsourced = _judge(ref, dst, L, ev, variants, device)
            e_fin = json.loads(L['evaluation'][1].read_text(encoding='utf-8'))
            npass = sum(1 for r in e_fin.values() if isinstance(r, dict) for f in (r.get('all') or [])
                        if f.get('passes') or f.get('passes_hf'))
            rec.update(written=written, push_records=len(push_keys), prehensile_pairs=pairs, unsourced=unsourced or None,
                       eval_records=len(e_fin), passing_fit_records=npass, s=round(time.time() - t0, 1), at=time.strftime('%F %T'))
            if L['failure'].exists():
                rec['earlier_failure'] = json.loads(L['failure'].read_text(encoding='utf-8')).get('at')
            # the validation rules of grasp synthesis on the clip's evaluated grasps (a clip's own synthesis ends with them)
            from fulldexart.grasp_synthesis.validation_rules import validate_episode
            validate_episode(dst, R, device=device)                  # into the round's validated set
            _write_json(L['record'], rec)
            records[R] = rec
            print(f"carried {ref.name} -> {dst.name} in {R.name}: {rec['fits']} fits (check max {rec['contact_diff_mm_max']} mm, "
                  f"MANO {rec['mano_check_mm_max']} mm); {len(e_fin)} evaluation records, {npass} passing fits; "
                  f"{len(unsourced)} unsourced; {rec['s']} s", flush=True)
    return dict(status='carried', result_dirs=[str(locations(R, ref, dst)['validated']) for R in rounds if R in records],
                rounds={R.name: records[R] for R in rounds if R in records})
