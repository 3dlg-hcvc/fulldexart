"""The scene steps of the bottle-opening episodes (the pick episode and the closure episode), up to the ranked stances.

Grasp placement places every template of the episode's grasp pool (stage 3); the body seed is the neutral standing body with the
stage-3 targets of the placed grasp (stage 2); the circular seed atlas holds the stances around the object, and every accepted
stance is ranked (stage3/on_demand/stance_ranking.json; no stance search). Three properties of a bottle enter these steps:
- the closure turns on a thread: its motion carries the thread's rise with the turn (the rise linear in the rotation over the
  joint's travel, relative to the initial state), and the articulation state names the screw joint;
- the pick episode lifts the whole bottle by a joint the episode adds to the asset: the asset's articulations include that joint,
  and a motion that moves every part of the object is recorded as the whole object's motion (joint type 'rigid');
- a placement's hand-in-object depth is zero where the object around the grasped part has no surface (a bottle body's
  surroundings are its closure alone, and all of it lies inside the neck's exclusion).
The stance atlas takes the part's motion at its own travel (a full turn of the closure is the motion's own travel).
"""
import json
from pathlib import Path

import numpy as np

SCREW_KINDS = ('screw', 'cylindrical')      # joints whose rotation carries a translation


def _screw_kind(j):
    """'screw' / 'cylindrical' for a joint that carries a coupled translation (its type, or its asset type where the episode binds
    the joint by its rotation), else None."""
    kind = j.get('asset_type') or j['type']
    return kind if kind in SCREW_KINDS and j.get('trans_range_max') is not None else None


def place(episode_dir, device='cuda:0', at_once='auto'):
    """Stage-3 grasp placement of every template of the episode's pool (stage3/grounded_grasp, stage3/grasp_retargeting.json),
    `at_once` of them at the same time (runtime.at_once); the hand-in-object depth is zero where the object around the grasped part
    has no surface. -> dict(status, placement)."""
    from fulldexart.scene.grasp_placement import place_grasps
    ep = Path(episode_dir).resolve()
    place_grasps(ep, device=device, at_once=at_once)
    return dict(status='ok', placement=ep / 'stage3' / 'grasp_retargeting.json')


def asset_joint_type(episode_dir):
    """stage3/articulation_state.json names the asset's joint where the episode binds a screw joint by its rotation: joint_type
    'screw' (or 'cylindrical'), bound_joint_type the bound one, and the screw's axis, origin, ranges and coupling. The frames
    already carry the rise. -> dict(changed, joint_type)."""
    ep = Path(episode_dir)
    path = ep / 'stage3' / 'articulation_state.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    inp = json.loads((ep / 'input_state.json').read_text(encoding='utf-8'))
    joint = next((j for o in inp['scene']['objects'].values() for k, j in o['joints'].items() if k == state.get('bound_joint_id')), None)
    kind = None if joint is None else _screw_kind(joint)
    if not kind or state.get('joint_type') == kind:
        return dict(changed=False, joint_type=state.get('joint_type'))
    state.update(joint_type=kind, bound_joint_type=state.get('joint_type'),
                 screw=dict(axis_local_yup=joint['axis'], origin_local_yup=joint['origin'],
                            rotation_range=[joint['range_min'], joint['range_max']],
                            translation_range=[joint.get('trans_range_min'), joint['trans_range_max']],
                            coupling='translation linear in the rotation, relative to the initial state'))
    path.write_text(json.dumps(state, indent=2), encoding='utf-8')
    return dict(changed=True, joint_type=kind)


def whole_object_motion(episode_dir):
    """A motion that moves every coarse part of the object (the pick: the body and the closure riding on it) is the whole object's
    motion: joint_type 'rigid', motion_kind 'lift', the identity reference transform and the placed object as the rigid context. The
    frames and the bound joint stay as they are. -> dict(changed, joint_type)."""
    ep = Path(episode_dir)
    path = ep / 'stage3' / 'articulation_state.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    parts = np.load(ep / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)
    coarse = sorted(int(p) for p in parts['pids'] if int(p) < 10000)
    if state.get('joint_type') == 'rigid' or sorted(int(p) for p in state.get('affected_pids') or []) != coarse:
        return dict(changed=False, joint_type=state.get('joint_type'))
    placement = json.loads((ep / 'accepted_iteration.json').read_text(encoding='utf-8'))
    state.update(joint_type='rigid', motion_kind='lift', bound_joint_type=state.get('joint_type'),
                 reference_transform_local_yup=np.eye(4).tolist(), rigid_context_object=placement.get('object_name'),
                 whole_object_motion=dict(rule='every coarse part is affected: the whole object moves; the frames are the bound joint\'s'))
    path.write_text(json.dumps(state, indent=2), encoding='utf-8')
    return dict(changed=True, joint_type='rigid')


def body_seed(episode_dir, device='cuda:0'):
    """The stage-2 body seed (the neutral standing body and the stage-3 targets of the placed grasp), with the closure's thread rise
    in the part's motion and the episode's added joints among the asset's articulations; then the articulation state's joint type
    (asset_joint_type, whole_object_motion). -> dict(status, seed_motion, seed_record, joint_type)."""
    from fulldexart.scene import body_seed as PMS
    ep = Path(episode_dir).resolve()
    PMS.prepare(ep, device=device)
    a = asset_joint_type(ep)
    w = whole_object_motion(ep)
    return dict(status='ok', seed_motion=ep / 'stage2/manipulation_seed_motion.npz', seed_record=ep / 'stage2/manipulation_seed.json',
                joint_type=w['joint_type'] if w['changed'] else a['joint_type'])


def stance_ranking(episode_dir, device='cuda:0'):
    """Stance planning of a bottle episode: the circular seed atlas (at the scene's stance_atlas_path, the part's motion at its own
    travel), then every accepted stance ranked (stage3/on_demand/stance_ranking.json), no stance search run.
    -> dict(status, ranking, atlas, clear_stances)."""
    from fulldexart.scene.stance_places import build
    from fulldexart.scene.config import stance_atlas_path
    from fulldexart.scene.stance_search import rank
    ep = Path(episode_dir).resolve()
    build(ep, device=device)
    stances = rank(ep, device=device, widen=False)['stances']
    return dict(status='ok', ranking=ep / 'stage3/on_demand/stance_ranking.json', atlas=stance_atlas_path(ep),
                clear_stances=sum(bool(r['clear']) for r in stances))


def prepare(episode_dir, device='cuda:0', at_once='auto'):
    """Every scene step of a bottle episode in order: grasp placement, the body seed, the stance atlas and ranking.
    -> dict(status, placement, body_seed, stances)."""
    p = place(episode_dir, device, at_once)
    b = body_seed(episode_dir, device)
    s = stance_ranking(episode_dir, device)
    return dict(status='ok', placement=p, body_seed=b, stances=s)
