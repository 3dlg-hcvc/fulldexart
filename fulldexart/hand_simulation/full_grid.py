"""Signed distance field of the whole moving part for the hand-part co-simulation (grid_far.npz in a bundle).

The grasp placement's grid covers the grasped region only (a handle without the door panel it is mounted on); the simulation
combines it with this coarser field over the whole moving part (+ 2 cm), in the placement grid's frame. The part meshes are
triangle soups with doubled or open faces, so the sign comes without ray parity: the unsigned distance; cells within 0.6
spacing of the surface block a 6-connected flood fill from the box faces; what the fill reaches is outside, enclosed space
(a door slab, a bar) inside, thin open panels are walls. The field is written only if it agrees with the placement grid inside
the handle (>= 98 % of its inside cells). A part made of open zero-thickness sheets (no enclosed region at all) gets the
unsigned distance minus OPEN_SHELL as thin walls, kept off the cells where the placement grid sees the nearest surface itself;
when that adds no wall, nothing is written. Adds seat.json's grid_far (and grid_far_stats).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.ndimage import map_coordinates

from fulldexart.scene.episode_object import load_object

SPACING = 0.0015           # m; coarsened by 1.25 until the grid has at most 4e7 cells
OPEN_SHELL = 0.002         # m, half-thickness given to open sheets
SHELL_TOL = 0.001          # m: inside the placement grid's box the walls apply only where |placement grid| > unsigned distance + this


def build(bundle, episode):
    """Write grid_far.npz for the bundle of interaction episode `episode` (folder). Returns 'written', or the reason no field is
    written: 'validation failed' (the field disagrees with the placement grid inside the handle) or 'no walls' (an open-sheet
    part whose surfaces the placement grid already sees)."""
    bd, E = Path(bundle), Path(episode)
    seat = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))
    gp = bd / seat['grid']
    G = np.load(gp, allow_pickle=False); go, gs, gv = np.asarray(G['grid_origin'], float), float(G['grid_spacing']), np.asarray(G['grid_values'], float)
    ghi = go + gs * (np.array(gv.shape) - 1)
    parts = load_object(E / 'stage3')['part_world']         # in the placement grid's frame
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    aff = [int(p) for p in art.get('affected_pids', [art.get('actuated_pid')])]
    V, F, n0 = [], [], 0
    for p in aff:
        v, f = np.asarray(parts[p][0], float), np.asarray(parts[p][1], np.int64)
        V.append(v); F.append(f + n0); n0 += len(v)
    V, F = np.concatenate(V), np.concatenate(F)
    c = 0.5 * (go + ghi)
    lo = np.minimum(V.min(0), go) - 0.02; hi = np.maximum(V.max(0), ghi) + 0.02
    sp = SPACING
    while np.prod(np.ceil((hi - lo) / sp) + 1) > 4e7:      # memory cap: coarsen big parts
        sp *= 1.25
    n = np.ceil((hi - lo) / sp).astype(int) + 1
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    ax = [lo[i] + sp * np.arange(n[i]) for i in range(3)]
    udf = np.empty(n, np.float32)
    for i in range(n[0]):                     # slab by slab (memory)
        P = np.stack(np.meshgrid([ax[0][i]], ax[1], ax[2], indexing='ij'), -1).reshape(-1, 3)
        udf[i] = scene.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().reshape(n[1], n[2])
    band = udf < 0.6 * sp
    lab, nl = ndimage.label(~band)            # 6-connected free space
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    outside = np.isin(lab, edge[edge > 0])
    inside = (~band) & (~outside)
    # band cells take the side of their nearest free cell
    _, idx = ndimage.distance_transform_edt(band, return_indices=True)
    side_in = inside[idx[0], idx[1], idx[2]]
    vals = np.where(side_in, -udf, udf).astype(np.float32)
    # validation on the placement grid's box: the field at the placement grid's own cells (subsampled)
    st = max(1, int(round(sp / gs)))
    I = np.stack(np.meshgrid(*[np.arange(0, gv.shape[k], st) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
    Pf = go + gs * I; df = gv[I[:, 0], I[:, 1], I[:, 2]]
    dfar = map_coordinates(vals.astype(float), ((Pf - lo) / sp).T, order=1, mode='nearest')
    ins = df < -0.002; agree = float((dfar[ins] < 0.0005).mean()) if ins.any() else 1.0
    new_in = int(((df > 0.002) & (dfar < -0.002)).sum())
    out_far_neg = float((vals < 0).mean())
    stats = dict(shape=[int(x) for x in n], spacing=round(sp, 5), enclosed_regions=int(nl - len(edge[edge > 0])), box_cm=[round(float(x), 1) for x in (hi - lo) * 100],
                 fine_inside_agree=round(agree, 4), fine_outside_but_far_inside_cells=new_in, far_inside_share=round(out_far_neg, 4),
                 mb=round(vals.nbytes / 1e6, 1))
    print(json.dumps(stats))
    if agree < 0.98 and stats['enclosed_regions'] == 0 and new_in == 0:
        # open sheets: no inside anywhere, so the field is unsigned; give the sheets a half-thickness and keep the placement grid's handle
        vals = (udf - OPEN_SHELL).astype(np.float32)
        i0 = np.maximum(np.ceil((go - lo) / sp).astype(int), 0); i1 = np.minimum(np.floor((ghi - lo) / sp).astype(int), n - 1)
        if np.all(i1 >= i0):                  # the field's cells inside the placement grid's box
            sub = [ax[k][i0[k]:i1[k] + 1] for k in range(3)]
            P = np.stack(np.meshgrid(*sub, indexing='ij'), -1).reshape(-1, 3)
            dfi = map_coordinates(gv, ((P - go) / gs).T, order=1, mode='nearest').reshape([len(x) for x in sub])
            blk = vals[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1]
            ublk = udf[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1]
            mk = np.abs(dfi) <= ublk + SHELL_TOL          # the placement grid sees the nearest surface here: it rules
            blk[mk] = np.maximum(blk[mk], 0.05)
            stats['shell_masked_cells'] = int(mk.sum()); stats['shell_box_cells'] = int(mk.size)
        stats.update(mode='open_shell', shell_m=OPEN_SHELL, shell_tol_m=SHELL_TOL, far_inside_share=round(float((vals < 0).mean()), 4))
        print(json.dumps(stats))
        if not (vals < 0).any():
            print('open shell adds no walls (the placement grid sees the whole part): no far field written')
            return 'no walls'
    elif agree < 0.98:
        print('validation failed: the far field disagrees with the placement grid inside the handle: not written')
        return 'validation failed'
    np.savez(bd / 'grid_far.npz', grid_origin=lo, grid_spacing=np.float64(sp), grid_values=vals)
    seat['grid_far'] = 'grid_far.npz'; seat['grid_far_stats'] = stats
    (bd / 'seat.json').write_text(json.dumps(seat, indent=1), encoding='utf-8')
    print('wrote', bd / 'grid_far.npz')
    return 'written'


def main():
    ap = argparse.ArgumentParser(description='Write the signed distance field of the whole moving part into a bundle.')
    ap.add_argument('bundle', help='bundle folder')
    ap.add_argument('--episode', required=True, help='interaction episode folder')
    a = ap.parse_args()
    build(a.bundle, a.episode)


if __name__ == '__main__':
    main()
