"""The ParaHome input conversion: an evaluated ParaHome clip -> an episode folder the pipeline runs on.

The episode has the layout of the scene stage's episodes (an Artiverse object placed in an HSSD room); here the object, the
binding and the world come from the ParaHome clip:
  - the object: the clip object's asset (build_assets.py, under paths.yaml `parahome_assets`) and its catalog row;
  - the binding: the part's interaction schema for the clip's direction (the evaluation's data/parahome/interactions.json;
    compile_episode: the schema's own program, gates, pool, grasp selection and hand rule), with the program's start and goal
    quantities set to the part's opening amounts at the clip's first and last frames (the evaluation starts the part at its
    first-frame value and compares the end with the recorded end value). The goal stays the program's quantity, clamped into
    the asset's joint range (the part's stops); the bound joint's value in input_state.json / scenario.json is the exact
    first-frame value, since stage 3's timeline runs from it relative to the compiled geometry. No timeline is written: stage 3
    writes its own and the human timing law sets the manipulation's duration;
  - the compiled initial state: the asset's parts at their first-frame values (the moving part on the fitted joint, the object's
    other parts from their tracked poses, through the exact joint model) -> stage3/articulated_object_parts.npz,
    stage1/compiled_initial_state.glb;
  - stage 1: the clip's world (ParaHome world = episode world, Z up, floor z = 0): room_preview.glb = the object's parts + every
    still scene object of the clip in its first frame (glTF Y-up of the world, as the HSSD crops), scene_metadata /
    hssd_scene_spec / placement_result in the HSSD crop layout (a 7 m square around the object, no walls: ParaHome has no room
    mesh);
  - accepted_iteration.json: world_matrix = base_T @ L^-1 @ Rx^-1 (the pipeline's object matrix M = world_matrix @ Rx);
  - stage3/part_mass.json: the asset's part masses;
  - stage3/parahome_clip.json: the clip, its recorded motion window and the per-frame opening amounts.
Episode names: <category>__<interaction short>__<model8>p<pid>__ph_c<k>, k = the clip's index in the clip order (build_assets.py).

    python -m fulldexart.pipeline.parahome_inputs EPISODES_DIR [clip id ...]   (default: the evaluated clips)
"""
import copy
import functools
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fulldexart import paths
from fulldexart.evaluation.parahome import articulation, clips, config, dataset, kinematic
from fulldexart.pipeline import build_assets as BA

ASSETS = 'parahome_assets'        # the paths.yaml key of the object collection (build_assets.py), recorded as the episode's asset_root
RX = np.array([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def part_value(art, base_T, part_T):
    """Asset joint value of a part at world pose part_T: q from inv(base_T) part_T = J(q) (exact model), then sign*(q - q_closed)."""
    rel = np.linalg.inv(base_T) @ part_T
    ph = art['parahome']
    if art['type'] == 'revolute':
        a = np.asarray(ph['axis_base'], float)
        rv = Rotation.from_matrix(rel[:3, :3]).as_rotvec()
        q = float(rv @ a)
    else:
        q = float(rel[:3, 3] @ np.asarray(ph['axis_base'], float))
    return ph['sign'] * (q - ph['q_closed']), q


def window(part_moves, T):
    """(f_c, f_o): the recorded motion window, kept as a record only (the last still frame before the part first moves, >= 0;
    the last moving frame, <= T-1). The program runs from the first to the last frame."""
    m0, m1 = int(part_moves[0][0]), int(part_moves[-1][1])
    return max(0, m0 - 1), min(T - 1, m1)


def in_unit(v, unit, art):
    """the program quantity of an asset joint value, clamped into the asset range (the program binding rejects values outside it:
    ParaHome records the closed parts a few degrees past their closed pose and knob 2 past its 0)"""
    v = float(np.clip(v, float(art['rangeMin']), float(art['rangeMax'])))
    if unit == 'percent':
        return float(np.clip(100. * v / float(art['rangeMax']), 0., 100.))
    if unit == 'deg':
        return float(np.degrees(v))
    raise ValueError(unit)


def set_program_values(record, start_v, end_v, art):
    """the schema's own program, its start state and its articulation target set to the clip's recorded values."""
    e = copy.deepcopy(record)
    done = set()
    for n in e['program']['nodes']:
        if n.get('kind') == 'state' and n.get('id') == 'start':
            n['quantity'] = dict(kind='exact', value=in_unit(start_v, n['unit'], art))
            done.add('start')
        if n.get('kind') == 'action' and n.get('action') == 'articulate':
            n['quantity'] = dict(kind='exact', value=in_unit(end_v, n['unit'], art))
            done.add('motion')
    assert done == {'start', 'motion'}, done
    return e


def glb_world(path, meshes):
    """meshes: [(node name, V world Z-up, F)] -> a GLB in glTF Y-up of the world (x, z, -y), as the HSSD room previews."""
    import trimesh
    sc = trimesh.Scene()
    for name, V, F in meshes:
        V = np.asarray(V, float)
        m = trimesh.Trimesh(np.c_[V[:, 0], V[:, 2], -V[:, 1]], F, process=False)
        m.visual.face_colors = [170, 175, 185, 255]
        sc.add_geometry(m, node_name=name, geom_name=name)
    sc.export(path)


@functools.lru_cache(maxsize=1)
def hand_bone_reference():
    """The bone-length sum of the neutral MANO hand (the reference the grasp stages scale the hand by)."""
    from fulldexart.grasp_synthesis import grasp_episode
    neutral = dict(betas=np.zeros(10, np.float32), hand_pose=np.zeros(45, np.float32), global_orient=np.zeros(3, np.float32),
                   transl=np.zeros(3, np.float32), scale=1., is_rhand=True)
    return grasp_episode.mano_bone_length_sum(neutral, 'cpu')


def write_binding(ep, e, p, state, a, selection, grasp, hand, row, pid, all_joints, transforms, subject):
    """The compiled binding of the episode: scenario.json, interaction_episode.json, bound_program.json, input_state.json,
    stage3/grasp_placement.json (grasp: the selected grasp template's name)."""
    from fulldexart.scene.interaction_hands import placement_side
    from fulldexart.scene.interaction_program import joint_value
    j = state['scene']['objects']['target']['joints'][a['joint']]
    part_label = row.get('semantic_status') or row.get('part_label')
    scenario = dict(
        object_class=row['category'], model_id=row['model'], asset_source='fpModel', asset_id=row['id'], action=e['action'],
        description=e['description'], interaction_episode_id=e['id'], interaction_episode_snapshot=e, interaction_action_id=a['id'],
        interaction_semantic_part=part_label, grasp_selection=state['grasp_selection'], seed=state['seed'],
        state_sampling=state['state_sampling'], state_values=state.get('resolved_values'), hand_resolution=hand,
        hand_dominant=placement_side(hand), hand_bone_reference_m=hand_bone_reference(), manipulation_mode='monomanual',
        grasp_parts=[dict(pid=pid, hand=placement_side(hand), role='actuate')],
        interaction_parts=[dict(pid=pid, interaction_type=e['action'], interaction_description=e['name'])],
        actuated_pid=pid, articulation_index=j['index'], articulation_start_value=j['value'],
        articulation_end_value=joint_value(j, a['value'], a['unit']), stage_scope='initial_placement_only',
        geometry_state='compiled_episode_initial_state', initial_joint_values={k: v['value'] for k, v in all_joints.items()},
        initial_part_transforms=transforms, opened_before=[],
        body_betas=[float(b) for b in subject['betas']], body_gender=subject['gender'],   # the ParaHome subject's body
        grasp_execution='prehensile')
    write = lambda n, v: (ep / n).write_text(json.dumps(v, indent=2), encoding='utf-8')   # noqa: E731
    write('scenario.json', scenario)
    write('interaction_episode.json', e)
    write('bound_program.json', p)
    write('input_state.json', state)
    write('stage3/grasp_placement.json', dict(stage_scope='initial_placement_only', placement_complete=False,
        candidates=[dict(id=grasp, grasp_template=grasp, interaction_episode_id=e['id'],
                         observation=selection.get('observation'), status='queued', accepted=False, artifacts={})]))
    return part_label


def clip_index(clip_id, root):
    """The clip's index in the clip order (build_assets.py)."""
    return json.loads((Path(root) / BA.CLIP_ORDER).read_text(encoding='utf-8'))['clips'].index(clip_id)


def convert(clip, episodes_dir):
    """The episode of one evaluated ParaHome clip (a clip record: fulldexart.evaluation.parahome.evaluate.load_clips) under
    episodes_dir, on the object assets of paths.yaml `parahome_assets` (build_assets.build_overlay). Returns the episode folder.
    A complete episode (episode_identity.json, written last) is returned as it is, never rebuilt in place; an incomplete one
    raises FileExistsError."""
    import trimesh
    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene import compile_episode as P
    from fulldexart.scene import segmented_glb
    from fulldexart.scene.asset import ArtiverseAsset
    from fulldexart.scene.interaction_hands import placement_side
    from fulldexart.scene.interaction_program import joint_value
    from fulldexart.scene.part_states import restore_compiled_part_metadata, transformed_parts
    root = Path(paths.get(ASSETS))
    seq, name = clip['seq'], clip['part']
    obj, part = name.rsplit('_', 1)
    cat, labels = BA.objects()[obj]
    mid = BA.model_id(obj)
    pid = BA.PID[part]
    cid = f'c{clip_index(clip["id"], root):03d}'
    direction = clips.interaction(clip)
    eid = BA.interactions()[name][direction]
    ep_name = f'{cat}__{P.interaction_short(cat, eid)}__{P.model_short(mid)}p{pid}__ph_{cid}'
    ep = Path(episodes_dir) / ep_name
    if (ep / 'episode_identity.json').exists():      # written last: the episode is complete
        return ep
    if ep.exists():
        raise FileExistsError(f'{ep} is incomplete (no episode_identity.json): remove it to convert the clip again')
    adir = BA.asset_dir(root, obj)
    fr = json.loads((adir / 'frame.json').read_text(encoding='utf-8'))
    arts = {x['pid']: x for x in json.loads((adir / f'{mid}.verified.articulations.json').read_text(encoding='utf-8'))['articulations']}
    row = next(r for r in H.catalog(ASSETS) if r['category'] == cat and r['model'] == mid and int(r['pid']) == pid)
    # the clip: its frames, the part's track and its poses on the fitted joint, the still scene, the subject
    frames = np.arange(clip['frames'][0], clip['frames'][1] + 1)
    T = len(frames)
    q = dataset.part_track(seq, name, frames)
    pp = config.settings()['parts'][name]
    part_moves = [[int(m0 - frames[0]), int(m1 - frames[0])] for m0, m1 in clip['pieces']]
    f_c, f_o = window(part_moves, T)
    base_T = np.asarray(clip['base']['T'], float)
    joint = articulation.fit_joint(seq, name)
    still = kinematic.scene(clip, frames, dataset.object_poses(seq))
    first = {f'{o}_{p_}': np.asarray(Ts[0], float) for o, p_, Ts in still}
    prm, _pose = dataset.smplx_fit(seq)
    subject = dict(gender=str(prm['gender']), betas=np.asarray(prm['beta'], float).reshape(-1).round(6).tolist())
    # the moving part's values from its poses (exact joint model; agrees with the opening amounts sign * (q - closed) * scale)
    vals = np.array([part_value(arts[pid], base_T, Tp)[0] for Tp in articulation.part_poses(joint, base_T, q)])
    open_t = pp['sign'] * (q - pp['closed']) * joint['scale']
    assert np.abs(vals - open_t).max() < 1e-4, ('opening amount mismatch', np.abs(vals - open_t).max())
    # START = the first frame's value (where the evaluation starts the part), GOAL = the last frame's (the recorded end it compares)
    start_v, end_v = float(vals[0]), float(vals[T - 1])
    art_ = arts[pid]
    lo_, hi_ = float(art_['rangeMin']), float(art_['rangeMax'])
    record = set_program_values(P.episode_records(cat)[eid], start_v, end_v, art_)
    binding, = P.compile_episode(record, row, cat, 0, assets=ASSETS, episode_name=ep_name).values()
    e, p, state, a, selection, hand = (binding[k] for k in ('episode', 'program', 'state', 'action', 'selection', 'hand'))
    grasp = selection['grasp']['grasp_template']                  # read before anything is written
    (ep / 'stage3').mkdir(parents=True)
    (ep / 'stage1').mkdir()
    (ep / 'stage2').mkdir()
    # every part of the object at its first-frame value
    joints = state['scene']['objects']['target']['joints']        # the row's joints (the moving part), bound by the program
    # the bound joint's value = the compiled state's exact first-frame value: stage 3's timeline (compiled_interaction_targets)
    # runs from this value to the goal RELATIVE to the compiled geometry, so the two must agree (the program's start quantity
    # is clamped into the range)
    for j_ in joints.values():
        j_['value'] = start_v
    goal_bound = joint_value(joints[a['joint']], a['value'], a['unit'])
    others = {}
    for opid, oa in arts.items():
        if opid == pid:
            continue
        oname = f'{obj}_' + {2: 'part1', 3: 'part2'}[opid]
        if oname in first:
            others[opid] = part_value(oa, base_T, first[oname])[0]
    all_joints = {f'{opid}:{i}': dict(id=f'{opid}:{i}', index=i, pid=opid, type=oa['type'], axis=oa['axis'], origin=oa['origin'],
                                      range_min=oa['rangeMin'], range_max=oa['rangeMax'], value=float(others.get(opid, 0.)))
                  for i, (opid, oa) in enumerate(sorted(arts.items())) if opid != pid}
    for k, j in joints.items():
        all_joints[k] = dict(j, value=start_v)
    asset = ArtiverseAsset(cat, 'fpModel', mid, assets=ASSETS)
    g = segmented_glb.load(asset.segmented_glb)
    parts, transforms = transformed_parts(np.asarray(g.vertices, float), np.asarray(g.faces, int), np.asarray(g.segmentation_map, int),
                                          np.asarray(g.fine_segmentation_map, int), all_joints, orient=True,
                                          parents=P.part_parents(asset))
    winding = transforms.pop('_winding', {})
    np.savez_compressed(ep / 'stage3/articulated_object_parts.npz', pids=np.array([x[0] for x in parts]),
                        vertices=np.array([x[1] for x in parts], dtype=object), faces=np.array([x[2] for x in parts], dtype=object))
    # object-only GLB in the asset frame (the compiled initial state) + metadata
    sc = trimesh.Scene()
    for ppid, v, f in parts:
        if ppid >= 10000:
            continue
        m = trimesh.Trimesh(v, f, process=False)
        m.visual.face_colors = [170, 175, 185, 255]
        sc.add_geometry(m, node_name=f'artiverse_{cat}_{mid}_{ppid}')
    sc.export(ep / 'stage1/compiled_initial_state.glb')
    restore_compiled_part_metadata(ep / 'stage1/compiled_initial_state.glb', asset.segmented_glb)
    # the object in the world: M = world_matrix @ Rx; world_matrix = base_T @ L^-1 @ Rx^-1
    L = np.asarray(fr['L'], float)
    Wm = base_T @ np.linalg.inv(L) @ np.linalg.inv(RX)
    M = Wm @ RX
    obj_world = [(f'artiverse_{cat}_{mid}_{ppid}', (np.c_[v, np.ones(len(v))] @ M.T)[:, :3], f) for ppid, v, f in parts if ppid < 10000]
    Vall = np.concatenate([x[1] for x in obj_world])
    lo, hi = Vall.min(0), Vall.max(0)
    # the clip's still scene in its first frame (the object's own parts are in the asset; everything else from the tracked poses)
    own = {f'{obj}_base', f'{obj}_part1', f'{obj}_part2'}
    scene_meshes, scene_objects = [], []
    for o, p_, _Ts in still:
        sname = f'{o}_{p_}'
        if sname in own:
            continue
        m = trimesh.load(root / BA.DECIMATED / o / f'{p_}.obj', process=False, force='mesh')   # the decimated digital twin
        Tm = first[sname]
        Vw = (np.c_[m.vertices, np.ones(len(m.vertices))] @ Tm.T)[:, :3]
        scene_meshes.append((f'parahome_{sname}', Vw, np.asarray(m.faces)))
        scene_objects.append(dict(name=f'parahome_{sname}', factory_type='ParaHomeObject', semantic_tags=[sname],
                                  world_location=Vw.mean(0).tolist(), world_bbox_min=Vw.min(0).tolist(), world_bbox_max=Vw.max(0).tolist()))
    glb_world(ep / 'stage1/room_preview.glb', obj_world + scene_meshes)
    cx, cy = float(Wm[0, 3]), float(Wm[1, 3])
    yaw = float(np.arctan2(Wm[1, 0], Wm[0, 0]))
    crop = dict(min_x=cx - 3.5, max_x=cx + 3.5, min_y=cy - 3.5, max_y=cy + 3.5)
    placement = dict(category=cat, model_id=mid, object_name=f'artiverse_{cat}', cx=cx, cy=cy, floor_z=float(lo[2]),
                     rotation_z=yaw, total_rotation_z=yaw, world_bbox_min=lo.tolist(), world_bbox_max=hi.tolist(),
                     obj_h=float(hi[2] - lo[2]), world_matrix=Wm.tolist(), preplaced=True, source='parahome',
                     parahome_clip=cid, crop_bounds_zup=crop, renders=[], highlight_renders=[], background_renders=[])
    write = lambda n, v: (ep / n).write_text(json.dumps(v, indent=2), encoding='utf-8')   # noqa: E731
    write('stage1/placement_result.json', placement)
    write('accepted_iteration.json', placement)
    rect = [[crop['min_x'], crop['min_y']], [crop['max_x'], crop['min_y']], [crop['max_x'], crop['max_y']], [crop['min_x'], crop['max_y']]]
    meta = dict(source='parahome', scene_id=f'parahome_{cid}', room_type='parahome_home', seed=0,
                infinigen_room_name=f'parahome_{cid}', room_bounds=dict(crop, floor_z=0.0),
                room_layout=dict(triangles_xy=[[rect[0], rect[1], rect[2]], [rect[0], rect[2], rect[3]]], centroid_xy=[cx, cy]),
                objects=scene_objects, walls=[], available_placements=dict(against_wall=[], on_counter=[], on_table=[], on_shelf=[]),
                previews=[], support_visibility_cameras=[], hssd_multi_room=False,
                floor_reference=dict(method='parahome_floor_plane_z0', height_m=0.0, target_xz=[cx, -cy]),
                hssd_interaction_crop=crop)
    spec = dict(scene_id=meta['scene_id'], category=cat, model_id=mid, arch_glb=None, crop_radius_m=3.5,
                crop_bounds_yup_xz=[crop['min_x'], crop['max_x'], -crop['max_y'], -crop['min_y']], crop_bounds_zup=crop,
                context=[dict(instance_id=x['name'], model_id=x['name'], glb=None) for x in scene_objects], loader_exclusions=[],
                scene_graph=dict(source=f'ParaHome clip {clip["id"]}', counts={}),
                target=dict(instance_id=f'parahome_{obj}', model_id=mid, glb=str(ep / 'stage1/compiled_initial_state.glb')))
    write('stage1/scene_metadata.json', meta)
    write('stage1/hssd_scene_spec.json', spec)
    (ep / 'stage1/filtered_scene').mkdir()
    write('stage1/filtered_scene/scene_metadata.json', meta)
    write('stage1/filtered_scene/hssd_scene_spec.json', spec)
    shutil.copy2(ep / 'stage1/room_preview.glb', ep / 'stage1/filtered_scene/room_preview.glb')
    write('stage2/manipulation_frame.json', dict(schema=1, solver_frame='right_handed_yup_v1', room_centroid_bl=[cx, cy], floor_z_bl=0.0,
                                                  source='parahome_world_object_centre'))
    part_label = write_binding(ep, e, p, state, a, selection, grasp, hand, row, pid, all_joints, transforms, subject)
    masses = json.loads((adir / 'mass.json').read_text(encoding='utf-8'))
    (ep / 'stage3/part_mass.json').write_text(json.dumps(dict(
        parts={str(BA.PID[k]): dict(mass_kg=masses[str(BA.PID[k])], range_kg=None, confidence=None, label=v) for k, v in labels.items()},
        source=f'parahome_assets: {cat}/fpModel/{mid}/mass.json (data/parahome/part_masses.json)')), encoding='utf-8')
    write('stage3/parahome_clip.json', dict(cid=cid, clip_key=clip['id'], object=obj, part=part, pid=pid, direction=direction,
        n_frames=T, part_moves=part_moves, recorded_f_c=f_c, recorded_f_o=f_o, opening=vals.tolist(), start_value=start_v,
        end_value=end_v, goal_value=end_v, other_part_values={str(k): v for k, v in others.items()}, world_matrix=Wm.tolist(),
        subject=subject))
    identity = dict(category=cat, model_id=mid, room_id=f'parahome_{cid}', seed=0, asset_source='fpModel', asset_root=ASSETS,
                    run_name=ep_name, asset_id=row['id'], part_pid=pid, part_label=part_label, interaction_episode_id=e['id'],
                    action=e['action'], interaction_short=P.interaction_short(cat, e['id']), model_short=P.model_short(mid),
                    placement=dict(kind='parahome_benchmark', clip=cid, clip_key=clip['id'], scene_id=meta['scene_id']),
                    prepared_at=datetime.now(timezone.utc).isoformat(), winding_repair=winding,
                    object_front=dict(axis_local='+Z', vector_local=[0., 0., 1.], off_axis_deg=0.,
                                      source='build_assets.py: asset +Z = where people stand (mean over the object\'s ParaHome clips)'),
                    parahome=dict(cid=cid, clip_key=clip['id'], object=obj, part=part))
    write('episode_identity.json', identity)
    print(clip['id'], '->', ep_name, f'T {T} (recorded window f{f_c}-f{f_o})', 'start', round(start_v, 4), 'goal', round(end_v, 4),
          'program goal', round(goal_bound, 4), 'range', [round(lo_, 4), round(hi_, 4)], 'grasp', grasp,
          'hand', placement_side(hand), 'others', {k: round(v, 3) for k, v in others.items()}, flush=True)
    return ep


if __name__ == '__main__':
    from fulldexart.evaluation.parahome import evaluate
    ids = sys.argv[2:] or sorted(i for v in clips.evaluation_clip_ids().values() for i in v)
    recs = evaluate.load_clips(evaluate.default_work(), ids)
    for i in ids:
        convert(recs[i], sys.argv[1])
