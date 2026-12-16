"""Sign check of the grasp placement's signed distance grid in a bundle (run before full_grid).

The placement's grid is signed by a vote over mesh components, which can call pockets of air next to open or multi-piece meshes
inside. A cell the grid calls inside by more than 1 mm is checked by visibility: DIRS rays (Fibonacci directions) are cast
against the grid's own part mesh (part_vertices / part_faces); an interior cell is enclosed (nearly every ray hits the part), a
cell from which fewer than HIT_MIN of the rays hit the part is visible from outside and its sign is flipped to outside (the
magnitude, the distance to the surface, is kept). Only inside -> outside is corrected: the gap behind a bar handle has a high
hit fraction and must stay free. Cells within 1 mm of the surface keep their sign.
When any cell flips, writes <grid name>.signfix.npz into the bundle and points seat.json's grid at it (grid_orig: the grid
before, grid_signfix_stats); prints the statistics either way.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

DIRS = 64
HIT_MIN = 0.5
DEPTH_MM = 1.0


def fix(bundle):
    """Check and fix the sign of the bundle's placement grid; returns the statistics."""
    bd = Path(bundle); seat = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))
    gp = bd / seat['grid']
    if gp.name.endswith('.signfix.npz'):
        print(json.dumps(dict(skipped='grid already sign-fixed')))
        return None
    G = dict(np.load(gp, allow_pickle=False))
    go, gs, gv = np.asarray(G['grid_origin'], float), float(G['grid_spacing']), np.asarray(G['grid_values'], np.float32)
    if 'part_vertices' not in G or 'part_faces' not in G:
        print(json.dumps(dict(skipped='grid has no part mesh')))
        return None
    PV = np.asarray(G['part_vertices'], np.float32).reshape(-1, 3); PF = np.asarray(G['part_faces'], np.uint32).reshape(-1, 3)
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(PV), o3d.core.Tensor(PF))
    k = np.arange(DIRS) + 0.5; phi = np.arccos(1 - 2 * k / DIRS); th = np.pi * (1 + 5 ** 0.5) * k
    D = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1).astype(np.float32)
    cand = np.argwhere(gv < -DEPTH_MM * 1e-3)
    hits = np.zeros(len(cand), np.int32)
    B = max(1, 2_000_000 // DIRS)
    for i in range(0, len(cand), B):
        P = (go + gs * cand[i:i + B]).astype(np.float32)
        R_ = np.concatenate([np.repeat(P, DIRS, 0), np.tile(D, (len(P), 1))], 1)
        t = sc.cast_rays(o3d.core.Tensor(R_))['t_hit'].numpy().reshape(len(P), DIRS)
        hits[i:i + B] = np.isfinite(t).sum(1)
    frac = hits / float(DIRS)
    flip = frac < HIT_MIN
    deep = -gv[tuple(cand.T)]
    stats = dict(grid=gp.name, cells=int(gv.size), inside_cells=int((gv < 0).sum()), checked=int(len(cand)),
                 flipped=int(flip.sum()), flipped_share_of_inside=round(float(flip.sum()) / max(int((gv < 0).sum()), 1), 4),
                 flipped_depth_mm_max=round(float(deep[flip].max()) * 1e3, 2) if flip.any() else 0.0,
                 kept_hit_frac_median=round(float(np.median(frac[~flip])), 3) if (~flip).any() else None,
                 flipped_hit_frac_median=round(float(np.median(frac[flip])), 3) if flip.any() else None, dirs=DIRS, hit_min=HIT_MIN,
                 depth_mm=DEPTH_MM)
    print(json.dumps(stats))
    if flip.any():
        gv2 = gv.copy(); c = cand[flip]; gv2[tuple(c.T)] = -gv2[tuple(c.T)]
        G['grid_values'] = gv2
        out = bd / (gp.name[:-4] + '.signfix.npz'); np.savez(out, **G)
        seat['grid_orig'] = seat['grid']; seat['grid'] = out.name; seat['grid_signfix_stats'] = stats
        (bd / 'seat.json').write_text(json.dumps(seat, indent=1), encoding='utf-8')
        print('wrote', out)
    return stats


def main():
    ap = argparse.ArgumentParser(description="Check the sign of a bundle's grasp placement grid by visibility.")
    ap.add_argument('bundle', help='bundle folder')
    fix(ap.parse_args().bundle)


if __name__ == '__main__':
    main()
