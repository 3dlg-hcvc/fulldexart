"""The ParaHome digital twins at Artiverse-like face counts, for the pipeline.

The pipeline's grids, seeds and grasp stages work on parts of 1-50k faces; the digital twins (paths.yaml
`parahome_digital_twins`) carry up to 432k faces, mostly flat over-tessellation. Quadric decimation (open3d) to 40000 faces for
an object's base and 20000 for its moving parts; a result is accepted only when it is watertight (when its input is) and the
two-sided surface deviation (20000 samples each way, exact point-to-mesh distance) stays within 0.5 mm at its maximum, else the
target grows x1.5. Meshes below the target are copied unchanged. Writes <out>/<object>/<part>.obj + <out>/report.json (faces,
deviations). The evaluation keeps the full twins; the measured deviation is the geometry difference the pipeline's motions see.
"""
import json
import os
from pathlib import Path

import numpy as np
import trimesh

from fulldexart import paths

PART_FACES, BASE_FACES, TOL_MM = 20000, 40000, 0.5


def deviation(a, b, n=20000, seed=0):
    """(99th percentile, maximum) of the two-sided surface distance between meshes a and b, mm."""
    s0 = trimesh.sample.sample_surface(a, n, seed=seed)[0]
    s1 = trimesh.sample.sample_surface(b, n, seed=seed + 1)[0]
    d01 = np.abs(trimesh.proximity.ProximityQuery(b).signed_distance(s0))
    d10 = np.abs(trimesh.proximity.ProximityQuery(a).signed_distance(s1))
    d = np.r_[d01, d10]
    return float(np.percentile(d, 99) * 1e3), float(d.max() * 1e3)


def decimate(m, target, tol_mm):
    import open3d as o3d
    if len(m.faces) <= target:
        return m, dict(faces_in=len(m.faces), faces_out=len(m.faces), p99_mm=0., max_mm=0., decimated=False)
    t = target
    while True:
        om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(m.vertices, float)),
                                       o3d.utility.Vector3iVector(np.asarray(m.faces)))
        d = om.simplify_quadric_decimation(target_number_of_triangles=int(t))
        dm = trimesh.Trimesh(np.asarray(d.vertices), np.asarray(d.triangles), process=False)
        p99, mx = deviation(m, dm)
        if (dm.is_watertight or not m.is_watertight) and mx <= tol_mm:
            return dm, dict(faces_in=len(m.faces), faces_out=len(dm.faces), p99_mm=round(p99, 3), max_mm=round(mx, 3), decimated=True,
                            watertight=bool(dm.is_watertight))
        if t >= len(m.faces) / 1.5:
            return m, dict(faces_in=len(m.faces), faces_out=len(m.faces), p99_mm=0., max_mm=0., decimated=False,
                           note='no target met the tolerance')
        t *= 1.5


def build(out_dir):
    """Every digital twin (<parahome_digital_twins>/<object>/<part>.obj) decimated into out_dir; returns out_dir."""
    src, out = Path(paths.get('parahome_digital_twins')), Path(out_dir)
    rep = {}
    for obj_dir in sorted(src.iterdir()):
        if not obj_dir.is_dir():
            continue
        for f in sorted(obj_dir.glob('*.obj')):
            m = trimesh.load(f, process=False, force='mesh')
            dm, info = decimate(m, BASE_FACES if f.stem == 'base' else PART_FACES, TOL_MM)
            (out / obj_dir.name).mkdir(parents=True, exist_ok=True)
            dm.export(out / obj_dir.name / f.name)
            rep[f'{obj_dir.name}/{f.stem}'] = info
            print(obj_dir.name, f.stem, info, flush=True)
    (out / 'report.json').write_text(json.dumps(dict(source='parahome_digital_twins', parts_target=PART_FACES,
                                                     bases_target=BASE_FACES, tol_mm=TOL_MM, meshes=rep), indent=1), encoding='utf-8')
    return out


if __name__ == '__main__':
    build(os.path.join(paths.get('parahome_assets'), 'decimated_twins'))
