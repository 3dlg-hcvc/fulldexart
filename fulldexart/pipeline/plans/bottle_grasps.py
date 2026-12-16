"""Grasp selection of the bimanual bottle opening, the same rule for every bottle, and the checks of its grasp synthesis.

The holding hand (the pick episode): among the valid wraps of the wrap round (circle_wrap) whose verified hand (the wrap's own
closed hand at rest) has no vertex below the bottle's support and no finger more than FINGER_MM inside another finger, the lowest
ring rank, then the lowest ring energy. The wrap round with the pushed signed distance is taken when the default round has no such
wrap; when no wrap is within the finger bound, the support bound alone decides; when none is clear of the support, the
best-scoring valid wrap is kept.
The closing hand (the closure episode): the grasp optimization round's fits of every variant together, ranked by placement
scoring and filtering's key (passes first, then the worst pad distance, then the penetration). The plan tries them in this order.

Every check returns a record and never raises.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import trimesh

from fulldexart import paths

FINGER_MM = 3.0               # a finger more than this inside another finger of the verified hand (mm)
RANKED_CAPS = 6               # closure grips kept in the ranked list
FINGERS = dict(index=(1, 2, 3), middle=(4, 5, 6), little=(7, 8, 9), ring=(10, 11, 12), thumb=(13, 14, 15))
# the stage outputs an episode needs before its grasp synthesis
EPISODE_FILES = ['scenario.json', 'interaction_episode.json', 'bound_program.json', 'input_state.json', 'episode_identity.json',
                 'accepted_iteration.json', 'stage1/room_preview.glb', 'stage1/compiled_initial_state.glb',
                 'stage1/hssd_scene_spec.json', 'stage1/scene_metadata.json', 'stage1/placement_result.json',
                 'stage1/filtered_scene/filter_report.json', 'stage1/filtered_scene/room_preview.glb',
                 'stage2/manipulation_frame.json', 'stage2/manipulation_seed.json', 'stage2/manipulation_seed_motion.npz',
                 'stage3/articulated_object_parts.npz', 'stage3/articulation_state.json', 'stage3/articulation_motion.npz',
                 'stage3/stage3_summary.json', 'stage3/grasp_pose.npz', 'stage3/grasp_retargeting.json', 'stage3/grasp_placement.json',
                 'stage3/grounded_grasp/mano_world.npz', 'stage3/manipulation_matching_camera.npz',
                 'stage3/manipulation_target_seed.npz', 'stage3/on_demand/stance_ranking.json',
                 'stage3/on_demand/stance_atlas_seeds.npz']
_HAND = {}


def _hand_topology():
    """The right hand model's faces and each vertex's dominant joint (its largest skinning weight)."""
    if not _HAND:
        with open(Path(paths.get('mano_models')) / 'MANO_RIGHT.pkl', 'rb') as f:
            m = pickle.load(f, encoding='latin1')
        _HAND.update(faces=np.asarray(m['f'], np.int64), dom=np.asarray(m['weights']).argmax(1))
    return _HAND['faces'], _HAND['dom']


def finger_depth_mm(V, side):
    """The deepest finger-into-finger penetration of a hand (mm): for each ordered pair of fingers (A, B), A's vertices on its middle
    and distal phalanges against B's faces, signed along B's face normal at the closest point; inside = more than 1 mm within
    15 mm. A left hand is mirrored onto the right hand's faces."""
    F, dom = _hand_topology()
    V = np.asarray(V, np.float64) * (np.array([-1., 1., 1.]) if side == 'left' else 1.)
    deepest = 0.
    for a, ja in FINGERS.items():
        selA = np.isin(dom, ja[1:])
        for b, jb in FINGERS.items():
            if a == b:
                continue
            fb = F[np.isin(dom[F], jb).all(1)]
            m = trimesh.Trimesh(V, fb, process=False)
            q, dist, tri = trimesh.proximity.closest_point(m, V[selA])
            n = m.face_normals[tri]
            sd = ((V[selA] - q) * n).sum(1)
            ins = (sd < -0.001) & (dist < 0.015)
            if ins.any():
                deepest = max(deepest, round(float(-sd[ins].min()) * 1e3, 1))
    return deepest


def wrap_fits(round_dirs):
    """The fits of a wrap round's folders (in the given order) with their records: [(folder, fit dir, trace json)]."""
    out = []
    for d in (Path(p) for p in round_dirs):
        if not d.is_dir():
            continue
        for f in sorted(p for p in d.iterdir() if (p / 'joint_grasp_trace.json').exists()):
            out.append((d, f, json.loads((f / 'joint_grasp_trace.json').read_text(encoding='utf-8'))))
    return out


def hold_selection(rounds, support_top_z, side):
    """The holding hand's wrap. rounds: [(kind, round, variant, fits folder)], kind 'default' (the wrap round: its kept closures,
    then the palm placement's, then the phalanx placement's folder) or 'push' (the round with the pushed signed distance), kinds tried in
    that order, equal scores taken in the order of `rounds`; support_top_z: the bottle's support (world z of its lowest point at
    rest); side: the holding hand. -> dict(rule, choice, others, support_top_z, candidates, support_clear, passes): support_clear,
    the choice's verified hand is above the support; passes, and within the finger bound; choice None only without a valid wrap."""
    meta = {str(Path(d)): (kind, rnd, var) for kind, rnd, var, d in rounds}
    rows = []
    for d, f, j in wrap_fits(meta):
        kind, rnd, var = meta[str(d)]
        r = j.get('ring') or {}
        if not r.get('valid'):
            continue
        row = dict(kind=kind, cid=f.name, round=rnd, variant=var, fit=str(f), rank=r.get('rank'), energy=r.get('energy'),
                   comfort_pct=r.get('comfort_pct'), key=(r.get('rank', 99), r.get('energy', 99.)))
        try:
            hv = np.load(f / 'joint_grasp_trace.npz', allow_pickle=True)['hand_vertices'][-1]
            row.update(support_clear_mm=round(1e3 * (float(hv[:, 2].min()) - support_top_z), 2), finger_mm=finger_depth_mm(hv, side))
        except Exception as exc:  # noqa: BLE001
            row.update(support_clear_mm=None, finger_mm=None, error=f'{type(exc).__name__}: {str(exc)[:200]}')
        rows.append(row)
    cand = [dict(cid=x['cid'], round=x['round'], variant=x['variant'], fit=x['fit'], kind=x['kind'], support_clear_mm=x['support_clear_mm'],
                 finger_mm=x['finger_mm'], key=x['key']) for x in rows]
    kinds = list(dict.fromkeys(k for k, _, _, _ in rounds))
    for fing in (True, False):
        for kind in kinds:
            c = sorted([x for x in rows if x['kind'] == kind and x['support_clear_mm'] is not None and x['support_clear_mm'] >= 0
                        and (not fing or (x['finger_mm'] is not None and x['finger_mm'] <= FINGER_MM))], key=lambda x: x['key'])
            if c:
                return dict(rule=f'{kind} wrap round, valid, verified hand above the support ({support_top_z:.4f} m)'
                                 + (f', finger-in-finger <= {FINGER_MM} mm' if fing else ' (no support-clear wrap within the finger bound)')
                                 + ', lowest ring rank then energy', choice=c[0], others=[x['cid'] for x in c[1:4]], support_top_z=support_top_z,
                            candidates=cand, support_clear=True, passes=fing)
    best = max([x['support_clear_mm'] for x in rows if x['support_clear_mm'] is not None] or [None]) if rows else None
    for kind in kinds:                                     # none clear of the support: the best-scoring valid wrap
        c = sorted([x for x in rows if x['kind'] == kind], key=lambda x: x['key'])
        if c:
            return dict(rule=f'{kind} wrap round, valid, lowest ring rank then energy (no wrap clear of the support {support_top_z:.4f} m; '
                             f'best clearance {best} mm)', choice=c[0], others=[x['cid'] for x in c[1:4]], support_top_z=support_top_z,
                        candidates=cand, support_clear=False, passes=False)
    return dict(rule='no valid wrap', choice=None, others=[], support_top_z=support_top_z, candidates=cand, support_clear=False,
                passes=False)


def cap_selection(rounds):
    """The closing hand's grips, ranked. rounds: [(round, variant, round folder, evaluation json)] of the closure episode's grasp
    optimization (the evaluation of placement scoring and filtering, one file per round). -> dict(rule, choice, others, ranked)."""
    fits = []
    for rnd, var, _d, ev in sorted(rounds, key=lambda r: Path(r[2]).name):
        if not Path(ev).exists():
            continue
        for k, v in json.loads(Path(ev).read_text(encoding='utf-8')).items():
            if not isinstance(v, dict) or 'all' not in v or k.split('::')[-1] != var:
                continue
            for m in v['all']:
                fits.append(dict(cid=m['fit'], round=rnd, variant=var, passes=bool(m.get('passes')), worst_pad_mm=m.get('worst_pad_mm'),
                                 penetration_mm=m.get('penetration_mm')))
    if not fits:
        return dict(rule='no closure fits', choice=None, others=[], ranked=[])
    fits.sort(key=lambda f: (not f['passes'], f['worst_pad_mm'], f['penetration_mm']))
    return dict(rule='placement scoring key over all variants: passes, worst pad distance, penetration', choice=fits[0], others=fits[1:4],
                ranked=fits[:RANKED_CAPS])


def wrap_valid(round_dirs):
    """The number of valid wraps (ring.valid) of a wrap round's folders. -> dict(valid, fits)."""
    fits = wrap_fits(round_dirs)
    return dict(valid=sum(bool((j.get('ring') or {}).get('valid')) for _, _, j in fits), fits=len(fits))


def cap_passing(rounds):
    """The number of passing closure fits of the grasp optimization rounds (cap_selection's input). -> dict(passing)."""
    n = 0
    for _rnd, var, _d, ev in rounds:
        if not Path(ev).exists():
            continue
        per = {k.split('::')[-1]: v for k, v in json.loads(Path(ev).read_text(encoding='utf-8')).items() if isinstance(v, dict) and 'all' in v}
        if var in per:
            n += sum(bool(m.get('passes')) for m in per[var]['all'])
    return dict(passing=n)


def episode_ready(episode_dir, atlas_json):
    """Are an episode's stage outputs complete: every file of EPISODE_FILES, the stance seed atlas (atlas_json) and at least one
    clear stance in the stance ranking? -> dict(ok, missing, atlas, clear_stances)."""
    E = Path(episode_dir)
    miss = [f for f in EPISODE_FILES if not (E / f).exists()]
    atlas = str(atlas_json) if atlas_json is not None and Path(atlas_json).exists() else None
    rp = E / 'stage3/on_demand/stance_ranking.json'
    clear = sum(bool(r.get('clear')) for r in (json.loads(rp.read_text(encoding='utf-8')).get('stances') or [])) if rp.exists() else 0
    return dict(ok=not miss and bool(atlas) and clear > 0, missing=miss, atlas=atlas, clear_stances=clear)


def ready(episodes, wrap, caps, fields):
    """The grasp synthesis of a bottle is ready for its pipeline run: both episodes ready (episode_ready), a valid wrap
    (wrap_valid), a passing closure fit (cap_passing) and the asset fields. -> dict(ready, episodes, wrap_valid, cap_passing,
    asset_fields)."""
    ok = bool(all(v['ok'] for v in episodes.values()) and wrap['valid'] and caps['passing'] and fields is not None)
    return dict(ready=ok, episodes={k: v['missing'] for k, v in episodes.items()}, wrap_valid=wrap['valid'], cap_passing=caps['passing'],
                asset_fields=fields is not None)
