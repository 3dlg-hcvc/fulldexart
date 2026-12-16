"""Superquadric decomposition of an object's parts: the primitive library that seeds the bottle plan's holding grasp.

Each part is decomposed with SuperFlex (deformable superquadrics with tapering and bending; external, see README.md). The network
predicts the primitives from 4096 points of the part's surface (farthest point sampling of 100,000 surface samples); a per-shape
optimisation then refines them for 1000 iterations against the part's occupancy at 100,000 points of its bounding box (padded by
10 %) and the 4096 surface points, and keeps the iteration with the lowest loss. Everything runs in the network's normalised frame
(points centred on their mean and divided by twice their largest coordinate); the parameters are saved with that normalisation.
The occupancy's inside test is the generalised winding number of the part (|w| > 0.5). A mesh whose triangles repeat in opposite
orientation cancels its own winding number, so when no occupancy point is inside, its single-sided copy (vertices merged, one
triangle per vertex set) decides what is inside.

Library layout (paths key `primitive_library`):
  inputs/<model>/manifest.json, inputs/<model>/parts/part_<pid>.obj   the parts in the object's frame (export_inputs)
  runs/<model>/superflex/parts/part_<pid>/                            fit.json, predictions.npz, superquadric_parameters.npz

Run in an environment with SuperFlex and its compiled extension (paths keys `superflex`, `superflex_checkpoint`), one model per
process:
  python -m fulldexart.pipeline.plans.superquadric_decomposition --category bottle --source <source> --model <model>
"""
import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh

from fulldexart import paths

from .superquadric_mesh import PARAMETERS, primitive_meshes

SURFACE_SAMPLES = 100_000     # surface samples the network's points are drawn from
NETWORK_POINTS = 4096         # points the network sees (farthest point sampling)
OCCUPANCY_POINTS = 100_000    # occupancy samples in the part's bounding box
ITERATIONS = 1000             # optimisation iterations
RESOLUTION = 40               # grid of the primitive meshes the fit records are measured on
THREADS = 4                   # CPU threads of one decomposition process
MIN_FACES = 4                 # parts with fewer triangles are not exported


# ---- inputs

def _part_labels(model_dir):
    """pid -> segmentation label (part_names.json); 'part' where none is given."""
    path = model_dir / 'part_names.json'
    if not path.exists():
        return {}
    by_pid = json.loads(path.read_text(encoding='utf-8')).get('by_pid', {}) or {}
    out = {}
    for pid, rec in by_pid.items():
        seg = (rec or {}).get('segmentation') or {}
        out[str(pid)] = seg.get('label') or seg.get('name') or 'part'
    return out


def export_inputs(category, source, model, inputs_root):
    """Write inputs/<model>: one mesh per part (the segmented glTF's per-face part map, vertices merged) in the object's own frame,
    and manifest.json (model_id, category, source, parts: pid, label, file, faces, aabb_min, aabb_max). Returns the manifest."""
    from fulldexart.scene import segmented_glb
    model_dir = Path(paths.get('artiverse')) / 'meshes_processed' / category / source / model
    gltf = segmented_glb.load(model_dir / f'{model}.segmented.glb')
    verts = np.asarray(gltf.vertices, dtype=np.float64)
    faces = np.asarray(gltf.faces, dtype=np.int64)
    seg = np.asarray(gltf.segmentation_map).astype(int)
    labels = _part_labels(model_dir)
    dest = Path(inputs_root) / model
    (dest / 'parts').mkdir(parents=True, exist_ok=True)
    full = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    full.merge_vertices()                         # vertices only; degenerate triangles stay
    parts = []
    for pid in sorted(np.unique(seg)):
        idx = np.nonzero(seg == pid)[0]
        if len(idx) < MIN_FACES:
            continue
        sub = full.submesh([idx], append=True, repair=False, only_watertight=False)
        name = f'part_{int(pid):03d}'
        sub.export(dest / 'parts' / f'{name}.obj')
        lo, hi = sub.bounds
        parts.append({'pid': int(pid), 'label': labels.get(str(int(pid)), 'part'), 'file': f'parts/{name}.obj',
                      'faces': int(len(sub.faces)), 'aabb_min': [float(x) for x in lo], 'aabb_max': [float(x) for x in hi]})
    manifest = {'model_id': model, 'category': category, 'source': source, 'parts': parts}
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


# ---- one part

def single_sided(mesh):
    """The part with merged vertices and one triangle per vertex set (the first in the part's order): the copies of a repeated
    triangle, in either orientation, collapse to one."""
    m = trimesh.Trimesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64), process=True)
    _, first = np.unique(np.sort(m.faces, axis=1), axis=0, return_index=True)
    return trimesh.Trimesh(m.vertices, m.faces[np.sort(first)], process=False)


def normalise(mesh):
    """(surface points, occupancy points, occupancies, translation, scale): the network's points and the occupancy samples in
    the normalised frame (object frame = normalised * scale + translation)."""
    import torch
    from torch_geometric.nn import fps
    rng = np.random.default_rng(0)
    surface, _ = trimesh.sample.sample_surface(mesh, SURFACE_SAMPLES)
    idx = fps(torch.from_numpy(surface).float(), ratio=NETWORK_POINTS / surface.shape[0]).numpy()
    points = surface[idx][:NETWORK_POINTS]
    if points.shape[0] < NETWORK_POINTS:          # farthest point sampling can return one point short
        pad = rng.choice(surface.shape[0], NETWORK_POINTS - points.shape[0])
        points = np.concatenate([points, surface[pad]], axis=0)
    translation = points.mean(0)
    scale = max(float(2 * np.abs(points - translation).max()), 1e-4)
    norm_mesh = mesh.copy()
    norm_mesh.apply_translation(-translation)
    norm_mesh.apply_scale(1.0 / scale)
    lo, hi = norm_mesh.bounds
    centre = 0.5 * (lo + hi)
    half = float((hi - lo).max()) * 1.1 / 2
    points_vol = rng.uniform(centre - half, centre + half, (OCCUPANCY_POINTS, 3))
    occupancies = inside(norm_mesh, points_vol)
    return (points - translation) / scale, points_vol.astype(np.float32), occupancies, translation, scale


def inside(mesh, points):
    """Occupancy of the points: |generalised winding number| > 0.5. A mesh whose triangles repeat in opposite orientation
    cancels its own winding number, so when no point is inside, the winding number of single_sided(mesh) decides."""
    import igl

    def winding_inside(m):
        w = igl.fast_winding_number(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64), points)
        return np.abs(w) > 0.5
    occupancies = winding_inside(mesh)
    return occupancies if occupancies.any() else winding_inside(single_sided(mesh))


def _extent(slot, mesh):
    return {'index': int(slot), 'centroid': [float(x) for x in mesh.bounds.mean(axis=0)],
            'aabb_min': [float(x) for x in mesh.bounds[0]], 'aabb_max': [float(x) for x in mesh.bounds[1]],
            'volume': float(abs(mesh.volume))}


def fit_part(network, part_path, save_dir, device):
    """Decompose one part mesh into save_dir (fit.json, predictions.npz, superquadric_parameters.npz); returns the fit record.
    Raises RuntimeError when the optimisation diverges."""
    import torch
    from omegaconf import OmegaConf
    from superflex.optimization import SuperQOptimization
    from superflex.utils.predictions_handler import PredictionHandler
    part_path, save_dir = Path(part_path), Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(str(part_path), force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.bounds is None:
        raise ValueError(f'not a usable mesh: {part_path}')

    t0 = time.time()
    points, points_vol, occ, translation, scale = normalise(mesh)
    t_sample = time.time() - t0

    t0 = time.time()
    with torch.no_grad():
        tensor = torch.from_numpy(points).unsqueeze(0).to(device).float()
        outdict = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in network(tensor).items()}
    handler = PredictionHandler.from_outdict(outdict, tensor.cpu(), [part_path.stem])
    t_predict = time.time() - t0
    predicted = [{'index': int(slot)} for slot, _ in
                 primitive_meshes({key: getattr(handler, key)[0] for key in PARAMETERS}, translation, scale, RESOLUTION)]

    t0 = time.time()
    superq = SuperQOptimization(
        pred_handler=handler, indices=[0], ply_paths=None, cfg=OmegaConf.create({'tapering': True, 'bending': True}),
        device=device, external_data={'points_iou': [torch.tensor(points_vol, dtype=torch.float32, device=device)],
                                      'occupancies': [torch.tensor(occ, dtype=torch.bool, device=device)],
                                      'points': [torch.tensor(points, dtype=torch.float32, device=device)]})
    optimizer = torch.optim.Adam(superq.get_param_groups())
    best_loss, best, best_iou, best_iter = float('inf'), None, None, -1
    keys = ('raw_scale', 'raw_exponents', 'raw_rotation', 'raw_tapering', 'raw_bending', 'translation')
    for iteration in range(ITERATIONS):
        optimizer.zero_grad()
        loss, losses = superq.compute_losses(superq.forward())
        loss = loss[0]
        if torch.isnan(loss):
            raise RuntimeError(f'optimisation diverged (nan) at iteration {iteration}')
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            if loss.item() < best_loss:
                best_loss = loss.item()
                best = {k: getattr(superq, k).detach().clone() for k in keys}
                best_iou = float(losses['iou'][0].item())
                best_iter = iteration
    if best is not None:
        with torch.no_grad():
            for k, v in best.items():
                getattr(superq, k).copy_(v)
    handler = superq.update_handler(denormalize=True, compute_meshes=False)
    t_optimise = time.time() - t0

    params = {key: np.asarray(getattr(handler, key))[0] for key in PARAMETERS}
    np.savez_compressed(save_dir / 'superquadric_parameters.npz', **params, normalization_translation=translation,
                        normalization_scale=scale)
    primitives = [_extent(slot, m) for slot, m in primitive_meshes(params, translation, scale, RESOLUTION)]
    handler.save_npz(str(save_dir / 'predictions.npz'))
    record = {
        'method': 'superflex',
        'input': str(part_path),
        'primitive_type': 'deformable superquadric (tapering + bending)',
        'n_primitives': len(primitives),
        'n_primitives_predicted': len(predicted),
        'n_slots': int(handler.scale.shape[1]),
        'normalisation': {'translation': [float(x) for x in translation], 'scale': float(scale),
                          'note': 'object_frame = normalised*scale + translation; the superquadric parameters are in the '
                                  'normalised frame, so apply this to any mesh built from them'},
        'mesh_resolution': RESOLUTION,
        'best_iou': best_iou,
        'best_iteration': best_iter,
        'best_loss': best_loss,
        'iterations': ITERATIONS,
        'seconds': {'sample': t_sample, 'predict': t_predict, 'optimise': t_optimise},
        'primitives': primitives,
        'primitives_predicted': predicted,
    }
    (save_dir / 'fit.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


# ---- one model

def import_superflex():
    """Import SuperFlex from the repository configured as paths key `superflex`, with the modules the decomposition uses."""
    repo = paths.get('superflex')
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import igl  # noqa: F401
    import torch_geometric.nn  # noqa: F401
    import superflex.optimization  # noqa: F401
    import superflex.superflex  # noqa: F401
    import superflex.utils.predictions_handler  # noqa: F401


def load_network(device):
    """SuperFlex's network with the checkpoint's weights (paths key `superflex_checkpoint`: the folder with config.yaml and
    ckpt.pt)."""
    import torch
    from omegaconf import OmegaConf
    from superflex.superflex import SuperFlex
    checkpoint = Path(paths.get('superflex_checkpoint'))
    configs = OmegaConf.load(checkpoint / 'config.yaml')
    network = SuperFlex(configs.superflex).to(device)
    network.load_state_dict(torch.load(checkpoint / 'ckpt.pt', map_location=device, weights_only=False)['model_state_dict'])
    network.eval()
    return network


def decompose(model, library=None, parts=None, device='cuda', seed=0):
    """Decompose a model's parts (every part of inputs/<model>/manifest.json, or `parts`, e.g. ['part_001'], in that order) into
    runs/<model>/superflex/parts/. The seed is set once, after the imports and before the network is built, and the parts run in
    order in this process, so a part's samples depend on the parts decomposed before it. The farthest-point starts come from the C
    library's generator, which the seed does not reach and which starts from its default state in every process: decompose one
    model per process. Parts that already have their parameters
    (superquadric_parameters.npz) are kept; a part that fails writes error.json and is tried once more after the others. Returns
    {part: fit record}."""
    import torch
    import_superflex()
    library = Path(library or paths.get('primitive_library'))
    manifest = json.loads((library / 'inputs' / model / 'manifest.json').read_text(encoding='utf-8'))
    names = [Path(p['file']).stem for p in manifest['parts']] if parts is None else list(parts)
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    network = load_network(device)
    jobs = [(library / 'inputs' / model / 'parts' / f'{name}.obj', library / 'runs' / model / 'superflex' / 'parts' / name)
            for name in names]
    fits = {}
    for _ in range(2):
        for part_path, save_dir in jobs:
            if (save_dir / 'superquadric_parameters.npz').exists():
                continue
            t0 = time.time()
            try:
                fits[save_dir.name] = rec = fit_part(network, part_path, save_dir, device)
                print(f"{model} {save_dir.name}: {rec['n_primitives']} primitives, IoU {rec['best_iou']:.3f} "
                      f"in {time.time() - t0:.1f} s", flush=True)
            except Exception as exc:
                save_dir.mkdir(parents=True, exist_ok=True)
                (save_dir / 'error.json').write_text(json.dumps({'input': str(part_path), 'error': str(exc),
                                                                 'traceback': traceback.format_exc()}, indent=2), encoding='utf-8')
                print(f'{model} {save_dir.name}: failed: {exc}', flush=True)
                torch.cuda.empty_cache()
    return fits


def _inputs_exported(library, model):
    """inputs/<model> holds its manifest and every part mesh the manifest lists."""
    manifest = library / 'inputs' / model / 'manifest.json'
    if not manifest.exists():
        return False
    return all((library / 'inputs' / model / p['file']).exists() for p in json.loads(manifest.read_text(encoding='utf-8'))['parts'])


def main():
    ap = argparse.ArgumentParser(description='Superquadric decomposition of object parts into the primitive library.')
    ap.add_argument('--category', required=True, help='object category')
    ap.add_argument('--source', required=True, help="the models' source collection in the Artiverse layout")
    ap.add_argument('--model', required=True, help='model id (one model per process; see decompose)')
    ap.add_argument('--library', default=None, help="library folder (default: paths key 'primitive_library')")
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    library = Path(args.library or paths.get('primitive_library'))
    if not _inputs_exported(library, args.model):
        export_inputs(args.category, args.source, args.model, library / 'inputs')
    decompose(args.model, library, device=args.device, seed=args.seed)


if __name__ == '__main__':
    main()
