"""The evaluated ParaHome objects as assets in the Artiverse layout, for the ParaHome input conversion.

Each ParaHome object becomes one asset under <root>/meshes_processed/<category>/fpModel/<model id>/ (root: paths.yaml
`parahome_assets`):
  <id>.segmented.glb / <id>.glb       annotated glTF (root node -> one node per part, extras id/pid/label/name, the scene's
                                      partsConnectivity, top-level extras articulations + flattened_graph), local Y-up, metres
  <id>.verified.articulations.json    the joints (one per moving part, base pid 1), connectivity, graphParentByPid
  part_names.json                     the semantic part table
  mass.json                           {pid: kg} of the moving parts (data/parahome/part_masses.json)
  frame.json                          how the asset frame is made (U, centre, the per-object up / front evidence)
The root also holds decimated_twins/ (decimate_meshes.py), clip_order.json (the clip order, below) and split.json (the eight
assets, as the only split the scene stage may draw from).

The evaluated parts, their categories and part labels come from the evaluation's table (data/parahome/interactions.json).

Frames: a ParaHome part mesh is in its object's base scan frame (inv(base_T) part_T(t) = J(q(t)) exactly) and the base frames are
tilted 31-151 deg, so every object gets one fixed map L (base scan frame -> asset local Y-up): local +Y = world up seen from the
base frame (mean of base_T^-1 e_z over the object's clips), local +Z = where people stand (mean horizontal direction from the base
centre to the clips' first-frame pelvis), origin = the base's bounding-box centre in that frame. The clips: every clip of the
evaluation's held-out performers and of the validation performer under the evaluation's clip rules, in the clip order (the clips
sorted by recording, first frame and part, then shuffled with a fixed seed), which also fixes the floating-point sums; an episode's
name carries its clip's index in this order. The joint value is ParaHome's opening amount sign * (q - q_closed)
(configs/evaluation.yaml parts), so 0 = closed and the rest meshes are the CLOSED pose (only the laptop part moves: its scan is
open).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from fulldexart import paths
from fulldexart.evaluation.parahome import clips, config, dataset
from fulldexart.pipeline import decimate_meshes

MODEL_IDS = {   # the assets' model ids
    'refrigerator': '539cb8e53e56fe14790cd719db6150f9af05a101',
    'microwave': '0e4842bd49c740824b89b7e9f156efa5bc36d8bf',
    'washingmachine': '525cd2070e2fd7a92a096a85bb3f274894c7f8d9',
    'laptop': '026a97833aa39f306dcc9cd5099746d2ec9b030e',
    'trashbin': '00289dc2f9ae95b14cb5c0fe91ba1209089ddaae',
    'sink': '0fc6c3c4c4fb9915b24a902472462e6f7fe6590a',
    'drawer': '9872c4d4031647442c4f7f4b0e8fe58956535a24',
    'gasstove': '101af952df9d02c585d79b126b9896a9a59c9339',
}
PID = {'base': 1, 'part1': 2, 'part2': 3}
FRAME_PERFORMERS = ('p5', 'p9', 'p25', 'p30', 'p35')   # the evaluation's held-out performers and the validation performer
DECIMATED = 'decimated_twins'
CLIP_ORDER = 'clip_order.json'


def interactions():
    """The evaluated parts (the evaluation's data/parahome/interactions.json): part -> category, label, opening / closing schema."""
    return config.data_file(config.settings()['parahome']['interactions'])['parts']


def objects():
    """ParaHome object -> (category, {part: label}), from interactions()."""
    out = {}
    for name, v in interactions().items():
        obj, part = name.rsplit('_', 1)
        out.setdefault(obj, (v['category'], {}))[1][part] = v['label']
    return out


def model_id(obj):
    return MODEL_IDS[obj]


def asset_dir(root, obj):
    return Path(root) / 'meshes_processed' / objects()[obj][0] / 'fpModel' / model_id(obj)


def joint_matrix(kind, axis, pivot, q):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    M = np.eye(4)
    if kind == 'revolute':
        Rm = Rotation.from_rotvec(a * q).as_matrix()
        p = np.asarray(pivot, float)
        M[:3, :3] = Rm
        M[:3, 3] = p - Rm @ p
    else:
        M[:3, 3] = a * q
    return M


def frame_clips():
    """The clip records of FRAME_PERFORMERS in the clip order."""
    geo = clips.Geometry()
    recs = [c for s in dataset.sequences() if dataset.performers().get(s) in FRAME_PERFORMERS for c in clips.sequence_clips(s, geo)]
    recs.sort(key=lambda c: (int(c['seq'][1:]), c['frames'][0], c['part']))
    return [recs[i] for i in np.random.default_rng(0).permutation(len(recs))]


def frame_evidence(obj, clip_list, meshes):
    """(up in the base frame, front in the base frame, n clips, spread): from every clip of the object."""
    import smplx
    import torch
    ups, fronts, n = [], [], 0
    models = {}
    Vb = np.asarray(trimesh.load(Path(meshes) / obj / 'base.obj', process=False, force='mesh').vertices, float)
    cb = 0.5 * (Vb.min(0) + Vb.max(0))
    for c in clip_list:
        if c['part'].rsplit('_', 1)[0] != obj:
            continue
        Tb = np.asarray(c['base']['T'], float)
        Rb = Tb[:3, :3]
        ups.append(Rb.T @ np.array([0., 0., 1.]))
        prm, pose = dataset.smplx_fit(c['seq'])
        g = str(prm['gender'])
        if g not in models:
            models[g] = smplx.create(config.smplx_file(g), model_type='smplx', gender=g, num_betas=20, use_pca=False,
                                     flat_hand_mean=True)
        f0 = int(c['frames'][0])
        t = lambda k, n_: torch.as_tensor(np.asarray(np.asarray(pose[k], float)[f0], np.float32).reshape(1, n_))   # noqa: E731
        betas = np.asarray(prm['beta'], float).reshape(-1).round(6)
        with torch.no_grad():
            out = models[g](betas=torch.as_tensor(np.asarray(betas, np.float32)).reshape(1, -1),
                            global_orient=t('global_orient', 3), body_pose=t('body_pose', 63), transl=t('transl', 3))
        pelvis = out.joints[0, 0].numpy().astype(float)
        cb_world = (Tb @ np.r_[cb, 1.])[:3]
        f = pelvis - cb_world
        f[2] = 0.
        fronts.append(Rb.T @ (f / max(np.linalg.norm(f), 1e-9)))
        n += 1
    up = np.mean(ups, 0)
    up /= np.linalg.norm(up)
    fr = np.mean(fronts, 0)
    fr = fr - (fr @ up) * up
    fr /= np.linalg.norm(fr)
    spread_up = float(np.degrees(np.max([np.arccos(np.clip(u @ up, -1, 1)) for u in ups])))
    fr_dev = [float(np.degrees(np.arccos(np.clip((f_ - (f_ @ up) * up) @ fr / max(np.linalg.norm(f_ - (f_ @ up) * up), 1e-9), -1, 1))))
              for f_ in fronts]
    return up, fr, n, dict(up_spread_deg=round(spread_up, 2), front_dev_deg_median=round(float(np.median(fr_dev)), 1),
                           front_dev_deg_max=round(float(np.max(fr_dev)), 1))


def write_glb(path, parts, articulations, model, connectivity):
    """parts: list of (pid, label, V (n,3) local Y-up, F (m,3)). The annotated layout of an Artiverse segmented GLB."""
    import pygltflib as G
    blob = bytearray()
    views, accessors, meshes, nodes = [], [], [], []

    def add(arr, target, comp, kind):
        arr = np.ascontiguousarray(arr)
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(arr.tobytes())
        views.append(G.BufferView(buffer=0, byteOffset=off, byteLength=arr.nbytes, target=target))
        acc = G.Accessor(bufferView=len(views) - 1, componentType=comp, count=len(arr) if kind != 'SCALAR' else arr.size, type=kind)
        if kind == 'VEC3':
            acc.min = arr.min(0).astype(float).tolist()
            acc.max = arr.max(0).astype(float).tolist()
        accessors.append(acc)
        return len(accessors) - 1
    children = []
    for i, (pid, label, V, F) in enumerate(parts):
        m = trimesh.Trimesh(V, F, process=False)
        pos = add(np.asarray(V, np.float32), G.ARRAY_BUFFER, G.FLOAT, 'VEC3')
        nor = add(np.asarray(m.vertex_normals, np.float32), G.ARRAY_BUFFER, G.FLOAT, 'VEC3')
        idx = add(np.asarray(F, np.uint32).reshape(-1), G.ELEMENT_ARRAY_BUFFER, G.UNSIGNED_INT, 'SCALAR')
        meshes.append(G.Mesh(name=label, primitives=[G.Primitive(attributes=G.Attributes(POSITION=pos, NORMAL=nor), indices=idx)]))
        nodes.append(G.Node(name=label, mesh=len(meshes) - 1,
                            extras=dict(id=int(pid), index=i, pid=int(pid), name=label, label=label, type='Part',
                                        obbSource='fitted', isAffordance=False)))
        children.append(len(nodes) - 1)
    nodes.append(G.Node(name=f'artiverse.fpModel-{model}', children=children, extras=dict(id=0)))
    root = len(nodes) - 1
    plist = [None] * (max(p[0] for p in parts) + 1)
    for pid, label, V, F in parts:
        lo, hi = np.asarray(V).min(0), np.asarray(V).max(0)
        plist[pid] = dict(pid=int(pid), label=label, name=label,
                          obb=dict(centroid=(0.5 * (lo + hi)).tolist(), axesLengths=(hi - lo).tolist(), normalizedAxes=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                                   metadata=dict(constrainVertical=True, source='fitted'), min=lo.tolist(), max=hi.tolist()))
    flat = {'1': dict(children=[p[0] for p in parts if p[0] != 1], parent=-1)}
    for p in parts:
        if p[0] != 1:
            flat[str(p[0])] = dict(parent=1)
    g = G.GLTF2(asset=G.Asset(version='2.0', generator='fulldexart build_assets.py'),
                scene=0, scenes=[G.Scene(nodes=[root], extras=dict(id=f'artiverse.fpModel-{model}',
                                 partsConnectivity=dict(version='part-connectivity@0.0.1', parts=plist, connectivityGraph=connectivity),
                                 flattened_graph={}))],
                nodes=nodes, meshes=meshes, accessors=accessors, bufferViews=views, buffers=[G.Buffer(byteLength=len(blob))],
                extras=dict(articulations=articulations, flattened_graph=flat))
    g.set_binary_blob(bytes(blob))
    g.save_binary(str(path))


def write_part_names(d, parts, model):
    """part_names.json (the semantic-part table the scene stage reads): every part at the coarse and fine level."""
    by = {str(pid): {k: dict(label=label, name=label) for k in ('fin_segmentation', 'fine_segmentation', 'segmentation')}
          for pid, label, _V, _F in parts}
    lst = [dict(label=label, name=label, pid=int(pid)) for pid, label, _V, _F in parts]
    (Path(d) / 'part_names.json').write_text(json.dumps(dict(by_pid=by, fin_segmentation_parts=lst, fine_segmentation_parts=lst,
        segmentation_parts=lst, generated_at_utc=datetime.now(timezone.utc).isoformat(), segmented_glb=f'{model}.segmented.glb'), indent=1), encoding='utf-8')


def build(obj, root, clip_list):
    """The asset of ParaHome object `obj` under root (the decimated twins in root/decimated_twins); returns its folder."""
    category, labels = objects()[obj]
    mid = model_id(obj)
    meshes = Path(root) / DECIMATED
    J = dataset.joint_info()[obj]
    settings = config.settings()['parts']
    part_masses = config.data_file(config.settings()['parahome']['part_masses'])['parts']   # shared with the evaluation
    up, front, n, ev = frame_evidence(obj, clip_list, meshes)
    Y = up
    Z = front
    X = np.cross(Y, Z)
    X /= np.linalg.norm(X)
    Z = np.cross(X, Y)
    U = np.stack([X, Y, Z])                                    # base scan frame -> asset local (rows = local axes in base coords)
    base = trimesh.load(meshes / obj / 'base.obj', process=False, force='mesh')
    Vb = np.asarray(base.vertices, float) @ U.T
    c = 0.5 * (Vb.min(0) + Vb.max(0))
    L = np.eye(4)
    L[:3, :3] = U
    L[:3, 3] = -c
    to_local = lambda P: (np.asarray(P, float) @ U.T) - c   # noqa: E731
    parts = [(1, 'base', to_local(base.vertices), np.asarray(base.faces, np.int64))]
    arts, masses, joints_out = [], {}, {}
    for part, label in labels.items():
        pid = PID[part]
        m = trimesh.load(meshes / obj / f'{part}.obj', process=False, force='mesh')
        name = f'{obj}_{part}'
        q_closed, sign = settings[name]['closed'], settings[name]['sign']
        lo, hi = settings[name]['joint_range']
        kind = dataset.kind(name)
        ax_b = np.asarray(J[part]['axis'], float)
        ax_b /= np.linalg.norm(ax_b)
        piv_b = np.asarray(J[part]['pivot'], float) if kind == 'revolute' else np.zeros(3)
        Mc = joint_matrix(kind, ax_b, piv_b, q_closed)          # scanned (q = 0) -> closed pose, base frame
        Vc = (np.c_[np.asarray(m.vertices, float), np.ones(len(m.vertices))] @ Mc.T)[:, :3]
        parts.append((pid, label, to_local(Vc), np.asarray(m.faces, np.int64)))
        far = hi if sign > 0 else lo
        open_max = float(sign * (far - q_closed))
        axis_l = U @ (sign * ax_b)
        a = dict(pid=pid, type=kind, base=[1], axis=axis_l.tolist(), rangeMin=0.0, rangeMax=open_max,
                 motionStates=dict(closed=dict(percent=0, value=0.0)),
                 parahome=dict(part=name, q_closed=q_closed, sign=sign, q_range=[lo, hi], axis_base=ax_b.tolist(),
                               pivot_base=piv_b.tolist() if kind == 'revolute' else None))
        if kind == 'revolute':
            a.update(origin=to_local(piv_b[None])[0].tolist(), ref=[0, 0, 1], rotRangeMin=0.0, rotRangeMax=open_max)
        else:
            a.update(origin=[0.0, 0.0, 0.0], transRangeMin=0.0, transRangeMax=open_max)
        arts.append(a)
        masses[pid] = part_masses[name]['mass_kg']
        joints_out[name] = dict(pid=pid, kind=kind, q_closed=q_closed, sign=sign, open_max=open_max)
    pids = [p[0] for p in parts]
    conn = [[] for _ in range(max(pids) + 1)]
    conn[1] = [p for p in pids if p != 1]
    for p in pids:
        if p != 1:
            conn[p] = [1]
    d = asset_dir(root, obj)
    if d.exists():
        raise FileExistsError(f'{d} exists')
    d.mkdir(parents=True)
    write_glb(d / f'{mid}.segmented.glb', parts, arts, mid, conn)
    write_glb(d / f'{mid}.glb', parts, arts, mid, conn)
    art_json = dict(modelId=f'artiverse.fpModel-{mid}', workerId='fulldexart build_assets.py', parts=[], articulations=arts,
                    connectivity=conn, graphParentByPid={str(p): 1 for p in pids if p != 1})
    (d / f'{mid}.verified.articulations.json').write_text(json.dumps(art_json, indent=1), encoding='utf-8')
    write_part_names(d, parts, mid)
    (d / 'mass.json').write_text(json.dumps({str(k): v for k, v in masses.items()}, indent=1), encoding='utf-8')
    (d / 'frame.json').write_text(json.dumps(dict(
        object=obj, category=category, model_id=mid, U_base_to_local=U.tolist(), centre_local=c.tolist(), L=L.tolist(),
        up_base=up.tolist(), front_base=front.tolist(), clips=n, evidence=ev, joints=joints_out,
        meshes=f'parahome_assets/{DECIMATED}/{obj}', meshes_source=f'parahome_digital_twins/{obj}'), indent=1), encoding='utf-8')
    print(obj, category, mid[:8], 'clips', n, ev, masses, joints_out, flush=True)
    return d


def build_overlay(root=None):
    """The decimated twins, the clip order, every evaluated ParaHome object's asset and split.json under root (default: paths.yaml
    `parahome_assets`); the pieces that exist are kept. Returns root."""
    root = Path(root or paths.get('parahome_assets'))
    if not (root / DECIMATED / 'report.json').exists():
        decimate_meshes.build(root / DECIMATED)
    objs = objects()
    missing = [obj for obj in objs if not (asset_dir(root, obj) / 'frame.json').exists()]
    if missing or not (root / CLIP_ORDER).exists():
        order = frame_clips()
        (root / CLIP_ORDER).write_text(json.dumps(dict(
            about='the clip order of the ParaHome input conversion: the clips of the frame performers sorted by recording, first '
                  'frame and part, then shuffled with a fixed seed; an episode name ends in __ph_c<index in this order>',
            performers=list(FRAME_PERFORMERS), clips=[c['id'] for c in order]), indent=1), encoding='utf-8')
        for obj in missing:
            build(obj, root, order)
    split = json.dumps(dict(train=[], val=[], test=sorted(f'{objs[obj][0]}/fpModel-{model_id(obj)}' for obj in objs)), indent=1)
    if not (root / 'split.json').exists() or (root / 'split.json').read_text(encoding='utf-8') != split:
        (root / 'split.json').write_text(split, encoding='utf-8')
    return root


if __name__ == '__main__':
    print(build_overlay())
