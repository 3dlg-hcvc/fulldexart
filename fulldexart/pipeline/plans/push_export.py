"""Inputs of the deformable hand simulation for a press: the settle inputs of a push placement (one rigid one-sided press, no
finger closing) in the layout of the grasp settle inputs, and a joint's own resistance (a pump's or trigger's spring, which no
mesh shows) merged into the hand simulation's part model.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from fulldexart.grasp_synthesis import deformable_inputs
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions
from fulldexart.scene import episode_object, object_collision, part_mesh_repair

TARGET_N = 4.               # N: force target of each pressing finger group in the settle (as for grasps)
GRID_SPACING_MM = .4        # the pressed part's signed-distance grid around the hand
PINS_PER_GROUP = 5          # skin vertices pinned per pressing finger group: the nearest of its contact regions to the part
PIN_WEIGHT = 10.            # weight of the pins in the transfer of the placement's hand to the deformable hand
FINGERS = {0: 'thumb', 1: 'index', 2: 'middle', 3: 'ring', 4: 'little'}


def export_push(episode_dir, cid, placement_dir, export_dir, device):
    """The settle inputs of one push placement (placement_dir: its joint_grasp_trace.npz / .json; cid: its grasp candidate id)
    for the hand simulation, in export_dir:

      <episode>__<candidate>.npz          the hand's MANO transfer, settle arguments (force targets), pins, grid file name
      <episode>__<grasp>__<side>.grid.npz the pressed part and its signed-distance grid around the hand, the pins
      <episode>__<grasp>__<side>.object.npz the whole object (its collision mesh)
      <episode>__<candidate>.push.json    the press: pressed part, contact point, push direction, surface normal, pins

    The pressed part is the part nearest the push contact (ties go to the actuated part), repaired against the whole-object
    field like a grasp's part; the pins are the pressing pad: per finger group touched by the placement's contact faces, the
    skin vertices of those regions nearest the part. -> {status, fem_inputs (export_dir), fit_inputs, grid, object, push, pid};
    status 'failed' with the reason when the placement has no pressing finger group or the hand lies outside the part's box."""
    export_dir, episode_dir, placement_dir = Path(export_dir), Path(episode_dir), Path(placement_dir)
    ep = episode_dir.name
    st3 = episode_dir / 'stage3'
    z = np.load(placement_dir / 'joint_grasp_trace.npz', allow_pickle=True)
    mf = placement_dir / 'joint_grasp_trace.json'
    meta = json.loads(mf.read_text(encoding='utf-8')) if mf.exists() else {}
    push = meta.get('push') or {}
    V_fit = np.asarray(z['hand_vertices'][-1], float)
    F_hand = np.asarray(z['hand_faces'], np.int64)
    side = 'right' if bool(z['hand_is_rhand']) else 'left'
    grasp = cid.split('__')[0]
    cf = np.asarray(z['contact_faces'], int).reshape(-1)
    cverts = np.unique(F_hand[cf].reshape(-1)) if len(cf) else np.zeros(0, int)
    contact = np.asarray(push['contact'], float) if push.get('contact') else V_fit[cverts].mean(0)

    part_world = episode_object.load_object(st3)['part_world']
    dist = {}
    for pid, (v, f) in part_world.items():
        m = trimesh.Trimesh(np.asarray(v, float), np.asarray(f, np.int64), process=False)
        dist[int(pid)] = float(np.linalg.norm(m.nearest.on_surface(contact[None])[0][0] - contact))
    act = int(json.loads((episode_dir / 'scenario.json').read_text(encoding='utf-8')).get('actuated_pid', -1))
    pid = min(dist, key=lambda p: (round(dist[p], 4), p != act))

    cache = st3 / 'collision_cache'
    cache.mkdir(parents=True, exist_ok=True)
    whole = object_collision.SceneCollision.for_episode(st3, device=device).build_grid(
        pitch=0.004, pad=0.06, cache_path=cache / 'whole_object_signed_4mm.npz')
    ck = '_'.join(f'{x:+.3f}' for x in contact)
    whole.refine(contact, radius=0.18, pitch=0.0015, cache_path=cache / f'interaction_{ck}_signed_1p5mm.npz')
    whole = whole.to(device)
    pv, pf = part_world[pid]
    pv, pf, _ = part_mesh_repair.repair_part(np.asarray(pv, float), np.asarray(pf, np.int64), whole, device)
    part = trimesh.Trimesh(np.asarray(pv, float), np.asarray(pf, np.int64), process=False)

    rov = np.asarray(hand_regions.region_of_vertex())
    names = {int(m['id']): str(m.get('name') or '') for m in hand_regions.regions()}
    sd = np.asarray(deformable_inputs.exact_sd(part, V_fit), float)          # mm, + outside
    regions = {}
    for v in cverts:
        nm = names.get(int(rov[v]), '')
        grp = next((gg for key, gg in deformable_inputs.GROUP_OF if nm.startswith(key)), None)
        if grp is not None:
            regions.setdefault(grp, set()).add(int(rov[v]))
    if not regions:                                                         # no named contact region: the placement's
        for p in ((push.get('seat_pads') or {}).get('pads') or []):        # pressing fingers
            grp = FINGERS.get(int(p.get('finger', -1)))
            if grp:
                regions.setdefault(grp, set()).update(deformable_inputs.CONTACT_REGIONS[grp])
    if not regions:
        return dict(status='failed', reason=f'{cid}: no pressing finger group (contact faces {cf.tolist()})', fem_inputs=None)
    pins = {}
    for grp, rids in regions.items():
        ids = np.flatnonzero(np.isin(rov, sorted(rids)))
        pins[grp] = [int(i) for i in ids[np.argsort(sd[ids])[:PINS_PER_GROUP]]]
    targets = {grp: TARGET_N for grp in pins if grp != 'palm'}

    grid = deformable_inputs.pair_grid(part, [V_fit], GRID_SPACING_MM * 1e-3)
    if grid is None:
        return dict(status='failed', reason=f'{cid}: no grid (the hand box is outside the part box)', fem_inputs=None)
    prep = deformable_inputs.prepare(placement_dir, pins, pin_weight=PIN_WEIGHT, fit_scale=False, use_body_scale=False,
                                 sdf=deformable_inputs.grid_torch(grid), keep_out=(1.5, 0.))
    export_dir.mkdir(parents=True, exist_ok=True)
    gf = export_dir / f'{ep}__{grasp}__{side}.grid.npz'
    deformable_inputs.export_pair(part, grid, pins, gf)
    of = export_dir / f'{ep}__{grasp}__{side}.object.npz'
    np.savez_compressed(of, vertices=np.asarray(whole.vertices, float), faces=np.asarray(whole.faces, np.int64))
    fit = export_dir / f'{ep}__{cid}.npz'
    deformable_inputs.export_fit(prep, gf, fit, start_clear=None, targets=targets)
    info = dict(cid=cid, grasp=grasp, side=side, pid=pid, pid_dist_mm=round(1e3 * dist[pid], 2), actuated_pid=act,
                contact=contact.tolist(), force_dir=push.get('force_dir'), normal=push.get('normal'),
                pins={k: len(v) for k, v in pins.items()}, pin_clear_mm={k: round(float(sd[v].min()), 2) for k, v in pins.items()},
                targets=targets, conversion=prep.get('conv'), source='push placement; settle inputs as for grasps')
    pj = export_dir / f'{ep}__{cid}.push.json'
    pj.write_text(json.dumps(info, indent=1, default=float), encoding='utf-8')
    print('push export', ep, cid, json.dumps({k: info[k] for k in ('pid', 'pid_dist_mm', 'pins', 'pin_clear_mm', 'targets')}),
          flush=True)
    return dict(status='ok', fem_inputs=str(export_dir), fit_inputs=str(fit), grid=str(gf), object=str(of), push=str(pj), pid=pid)


def joint_load_merge(bundle_dir, joint_load):
    """A joint's own resistance into the hand simulation bundle's part_model.json (in place). The asset has masses, not
    springs: a pump, a trigger or an aerosol valve pushes back with a spring no mesh shows. joint_load (JSON file):
    {"table": "f_table" | "tau_table", "s" | "theta": [...], "f" | "tau": [...], "source": "..."}, the force (N) or moment
    (N m) the hand must put along the joint's +axis at each joint value. -> {status, part_model, table}."""
    jl = json.loads(Path(joint_load).read_text(encoding='utf-8'))
    p = Path(bundle_dir) / 'part_model.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    joint = m.get('joint', 'revolute')
    if jl['table'] == 'f_table':
        if joint != 'prismatic':
            return dict(status='failed', reason=f'a force table needs a prismatic joint, not {joint}', part_model=str(p))
        m['f_table'] = dict(s=[float(x) for x in jl['s']], f=[float(x) for x in jl['f']])
    else:
        if joint != 'revolute':
            return dict(status='failed', reason=f'a moment table needs a revolute joint, not {joint}', part_model=str(p))
        m['tau_table'] = dict(theta=[float(x) for x in jl['theta']], tau=[float(x) for x in jl['tau']])
    m['joint_load_source'] = jl.get('source')
    p.write_text(json.dumps(m, indent=1), encoding='utf-8')
    print('joint load merged:', jl['table'], {k: v for k, v in jl.items() if k in ('s', 'f', 'theta', 'tau')}, 'source:',
          jl.get('source'), flush=True)
    return dict(status='ok', part_model=str(p), table=jl['table'])
