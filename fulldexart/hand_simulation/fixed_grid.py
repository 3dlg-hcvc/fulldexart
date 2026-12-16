"""Signed distance field of the object's fixed parts around the hand for the hand-part co-simulation (grid_fixed.npz in a bundle).

The simulation's other fields hold the grasped part only, while the hand often moves millimetres from the object's other parts
(a knob's panel, a faucet's body, an oven's front). This field is the signed distance (m, world z-up, the bundle's frame) to
every part of the object except the moving ones (the articulation's affected parts; part ids from 10000 on are the loader's
duplicates), over the box of the body's hand from the reach (at most APPROACH_FRAMES before the first manipulation frame)
through the first FRAMES frames after the release, plus MARGIN. A triangle counts when its extent reaches the box. Sign as in
full_grid (the unsigned distance, then a 6-connected flood fill from the box faces through the cells farther than 0.6 spacing
from the surface; what the fill does not reach is inside); surface cells with no solid behind them are sheets THIN_MM thick.
Adds seat.json's grid_fixed_stats. With plan_frames > 0 it also writes grid_fixed_plan.npz, the field the release plan reads over
that many frames after the release (fulldexart.body_motion.plan_grid).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.ndimage import map_coordinates

from fulldexart.body_motion import plan_grid as PG
from fulldexart.scene import episode_object as EO

SPACING = 0.002            # m; coarsened by 1.15 until the grid has at most MAX_CELLS cells
MARGIN = 0.05              # m around the hand's box
FRAMES = 16                # frames after the release
APPROACH_FRAMES = 30       # frames of the reach before the first manipulation frame, at most
THIN_MM = 4.0              # thickness of the sheets with no solid behind them
MAX_CELLS = 8e6
PLAN_FRAMES = 56           # frames of the release plan's field (0: no plan field)
PLAN_MARGIN = 0.15         # m
PLAN_BALL = 0.025          # m, radius of the hand-sized ball of the plan field's reachability test


def build(bundle, episode, plan_frames=PLAN_FRAMES):
    """Write grid_fixed.npz (and, with plan_frames > 0, grid_fixed_plan.npz) for the bundle of interaction episode `episode`
    (folder); returns the statistics."""
    bd, E = Path(bundle), Path(episode)
    seat = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))
    b = np.load(bd / 'bundle.npz', allow_pickle=True)
    r0 = int(seat['segments']['release'][0])
    fr = np.asarray(b['frames']).astype(int)
    m0_ = int(seat['segments']['manipulation'][0]); rs_ = int(seat['segments'].get('reach', [m0_ - APPROACH_FRAMES])[0])
    sel = (fr >= max(rs_, m0_ - int(APPROACH_FRAMES))) & (fr <= r0 + int(FRAMES))
    H = np.asarray(b['body_hand_verts_world'], float)[sel].reshape(-1, 3)
    lo, hi = H.min(0) - MARGIN, H.max(0) + MARGIN
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    aff = {int(p) for p in (art.get('affected_pids') or [art.get('actuated_pid')]) if p is not None}
    pw = EO.load_object(E / 'stage3')['part_world']
    V, F, n0, used = [], [], 0, []
    for pid, (v, f) in sorted(pw.items()):
        if int(pid) >= 10000 or int(pid) in aff:
            continue
        v = np.asarray(v, float); f = np.asarray(f, np.int64)
        tv_ = v[f]
        keep = np.all((tv_.max(1) >= lo - 0.05) & (tv_.min(1) <= hi + 0.05), axis=1)   # coarse panels: every vertex may lie outside
        if not keep.any():
            continue
        V.append(v); F.append(f[keep] + n0); n0 += len(v); used.append(int(pid))
    sp = SPACING
    while np.prod(np.ceil((hi - lo) / sp) + 1) > float(MAX_CELLS):
        sp *= 1.15
    n = np.ceil((hi - lo) / sp).astype(int) + 1
    stats = dict(span='path', tri_box=True, thin_mm=float(THIN_MM), release_from=r0, frames=int(FRAMES), box_cm=[round(float(x), 1) for x in (hi - lo) * 100], spacing=sp,
                 shape=[int(x) for x in n], fixed_pids=used, moving_pids=sorted(aff))
    if not used:
        n = np.array([2, 2, 2]); sp = float(np.max(hi - lo))
        vals = np.full(n, 1.0, np.float32)    # nothing fixed near the hand: all clear (a 2 x 2 x 2 grid over the box)
        stats.update(empty=True, shape=[2, 2, 2])
    else:
        V, F = np.concatenate(V), np.concatenate(F)
        c = 0.5 * (lo + hi)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        ax = [lo[i] + sp * np.arange(n[i]) for i in range(3)]
        udf = np.empty(n, np.float32)
        for i in range(n[0]):
            P = np.stack(np.meshgrid([ax[0][i]], ax[1], ax[2], indexing='ij'), -1).reshape(-1, 3)
            udf[i] = scene.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().reshape(n[1], n[2])
        band = udf < 0.6 * sp
        lab, nl = ndimage.label(~band)
        edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
        outside = np.isin(lab, edge[edge > 0])
        inside = (~band) & (~outside)
        _, idx = ndimage.distance_transform_edt(band, return_indices=True)
        side_in = inside[idx[0], idx[1], idx[2]]
        vals = np.where(side_in, -udf, udf).astype(np.float32)
        # surface cells with no solid behind them (no inside cell within THIN_MM + 1 cell): sheets THIN_MM thick
        k_ = int(np.ceil(THIN_MM * 1e-3 / sp)) + 1
        near_in = ndimage.binary_dilation(inside, iterations=k_) if inside.any() else np.zeros_like(inside)
        thin_cell = band & ~near_in
        if thin_cell.any():
            ib = ndimage.distance_transform_edt(~band, return_distances=False, return_indices=True)
            tn = thin_cell[ib[0], ib[1], ib[2]] & (vals >= 0)
            vals = np.where(tn, udf - THIN_MM * 1e-3, vals).astype(np.float32)
            stats.update(thin_cells=int(thin_cell.sum()))
        # the body's own hand at the last manipulation frame against the field (statistics)
        h_last = np.asarray(b['body_hand_verts_world'], float)[fr == r0 - 1].reshape(-1, 3)
        dh = map_coordinates(vals.astype(float), ((h_last - lo) / sp).T, order=1, mode='nearest')
        stats.update(enclosed_regions=int(nl - len(edge[edge > 0])), inside_share=round(float((vals < 0).mean()), 4),
                     body_hand_last_contact_min_mm=round(float(dh.min()) * 1e3, 1), body_hand_inside_share=round(float((dh < 0).mean()), 4),
                     triangles=int(len(F)))
    stats['mb'] = round(vals.nbytes / 2e6, 1)
    print(json.dumps(stats))
    np.savez(bd / 'grid_fixed.npz', grid_origin=lo, grid_spacing=np.float64(sp), grid_values=vals.astype(np.float16))   # 0.1 mm at 0.3 m
    seat['grid_fixed_stats'] = stats
    (bd / 'seat.json').write_text(json.dumps(seat, indent=1), encoding='utf-8')
    print('wrote', bd / 'grid_fixed.npz')
    if plan_frames > 0:
        try:
            st_ = PG.build(bd / 'grid_fixed_plan.npz', E, seat, b, pw, aff, frames=plan_frames, margin=PLAN_MARGIN, ball_m=PLAN_BALL, thin_mm=THIN_MM)
            seat['grid_fixed_plan_stats'] = st_
            (bd / 'seat.json').write_text(json.dumps(seat, indent=1), encoding='utf-8')
            print('wrote', bd / 'grid_fixed_plan.npz', json.dumps(st_))
        except Exception as exc:  # noqa: BLE001
            print(f'plan field not written ({type(exc).__name__}: {str(exc)[:200]}): the release plan reads the simulation field alone', flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description="Write the signed distance field of the object's fixed parts around the hand into a bundle.")
    ap.add_argument('bundle', help='bundle folder')
    ap.add_argument('--episode', required=True, help='interaction episode folder')
    ap.add_argument('--plan-frames', type=int, default=PLAN_FRAMES, help="frames after the release covered by the release plan's field (0: none)")
    a = ap.parse_args()
    build(a.bundle, a.episode, a.plan_frames)


if __name__ == '__main__':
    main()
