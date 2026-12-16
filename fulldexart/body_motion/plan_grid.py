"""Distance field of the object's fixed parts for the release: signed depth wherever the hand can go."""

import numpy as np
from scipy import ndimage


def _dirs():
    i = np.arange(13) + 0.5
    z = 1 - 2 * i / 13
    r = np.sqrt(1 - z * z)
    ph = np.pi * (1 + 5**0.5) * i
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


def wrapped(P, parts):
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    D = _dirs()
    out = np.zeros(len(P))
    O = np.repeat(np.asarray(P, float), 13, 0)
    Dv = np.tile(D, (len(P), 1))
    for V, F in parts:
        m = trimesh.Trimesh(V, F, process=False)
        (lo, hi) = (m.bounds[0] - 0.001, m.bounds[1] + 0.001)
        ins = np.all((P >= lo) & (P <= hi), axis=1)
        if not ins.any():
            continue
        sel = np.repeat(ins, 13)
        (tri, ray, loc) = RayMeshIntersector(m).intersects_id(
            O[sel], Dv[sel], multiple_hits=True, return_locations=True
        )
        cnt = np.zeros(int(sel.sum()), int)
        if len(ray):
            s = np.linalg.norm(loc - O[sel][ray], axis=1)
            o = np.lexsort((s, ray))
            (r_, s_) = (ray[o], s[o])
            new = np.ones(len(r_), bool)
            new[1:] = (r_[1:] != r_[:-1]) | (s_[1:] - s_[:-1] > 0.0001)
            np.add.at(cnt, r_[new], 1)
        sh = (cnt % 2 == 1).reshape(-1, 13).mean(1)
        out[ins] = np.maximum(out[ins], sh)
    return out


def walk_from(points, lo, sp, n, free, steps):
    ijk = np.floor((np.asarray(points) - lo) / sp + 0.5).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(n)), axis=1)
    ijk = ijk[ok]
    out = np.zeros(n, bool)
    if not len(ijk):
        return out
    a = np.maximum(ijk.min(0) - steps - 1, 0)
    b = np.minimum(ijk.max(0) + steps + 2, n)
    sl = tuple((slice(int(x), int(y)) for (x, y) in zip(a, b)))
    s = np.zeros(tuple(b - a), bool)
    s[tuple((ijk - a).T)] = True
    fr = free[sl]
    s &= fr
    st = ndimage.generate_binary_structure(3, 1)
    s = ndimage.binary_dilation(s, structure=st, iterations=int(steps), mask=fr)
    out[sl] = s
    return out


def field(udf, lo, sp, parts, hand_pts, thin_mm=4.0, ball_m=0.025, info=None):
    n = np.array(udf.shape)
    info = {} if info is None else info
    band = udf < 0.6 * sp
    free_r = udf >= ball_m
    (lab, nl) = ndimage.label(free_r)
    edge = np.unique(
        np.concatenate(
            [
                lab[0].ravel(),
                lab[-1].ravel(),
                lab[:, 0].ravel(),
                lab[:, -1].ravel(),
                lab[:, :, 0].ravel(),
                lab[:, :, -1].ravel(),
            ]
        )
    )
    near = walk_from(hand_pts, lo, sp, n, ~band, int(np.ceil(2.0 * ball_m / sp)))
    seeds = np.unique(lab[near & free_r])
    keep = np.unique(np.concatenate([edge[edge > 0], seeds[seeds > 0]]))
    centres = np.isin(lab, keep)
    info.update(ball_regions=int(nl), ball_regions_kept=int(len(keep)), hand_seeds=int((seeds > 0).sum()))
    d_c = ndimage.distance_transform_edt(~centres) * sp if centres.any() else np.full(udf.shape, 9.0, np.float32)
    reach = d_c <= ball_m
    unre = ~reach & ~band
    info.update(unreachable_share=round(float(unre.mean()), 4))
    inside = np.zeros(udf.shape, bool)
    if unre.any():
        stride = max(int(np.ceil((unre.sum() / 6000) ** (1 / 3))), 1)
        sub = np.zeros(udf.shape, bool)
        sub[::stride, ::stride, ::stride] = True
        q = unre & sub
        if not q.any():
            q = unre
        ii = np.argwhere(q)
        P = lo + ii * sp
        sh = wrapped(P, parts)
        info.update(
            lattice_points=int(len(P)),
            stride=int(stride),
            wrapped_share=round(float((sh > 0.6).mean()), 4),
            share_hist=[int(x) for x in np.histogram(sh, bins=[0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.01])[0]],
        )
        mark = np.zeros(udf.shape, np.int8)
        mark[tuple(ii.T)] = np.where(sh > 0.6, 1, -1)
        (_, idx) = ndimage.distance_transform_edt(mark == 0, return_indices=True)
        inside = unre & (mark[idx[0], idx[1], idx[2]] > 0)
    (_, idx) = ndimage.distance_transform_edt(band, return_indices=True)
    side_in = inside[idx[0], idx[1], idx[2]]
    vals = np.where(side_in, -udf, udf).astype(np.float32)
    if thin_mm > 0:
        k_ = int(np.ceil(thin_mm * 0.001 / sp)) + 1
        near_in = ndimage.binary_dilation(inside, iterations=k_) if inside.any() else np.zeros_like(inside)
        thin_cell = band & ~near_in
        if thin_cell.any():
            ib = ndimage.distance_transform_edt(~band, return_distances=False, return_indices=True)
            tn = thin_cell[ib[0], ib[1], ib[2]] & (vals >= 0)
            vals = np.where(tn, udf - thin_mm * 0.001, vals).astype(np.float32)
    info.update(inside_share=round(float(inside.mean()), 4), deepest_mm=round(float(-vals.min()) * 1000.0, 1))
    return (vals, info)


def build(
    out, E, seat, b, pw, aff, frames=56, margin=0.15, ball_m=0.025, thin_mm=4.0, spacing=0.002, max_cells=8000000.0
):
    import time
    import open3d as o3d

    t0 = time.perf_counter()
    fr = np.asarray(b["frames"]).astype(int)
    r0 = int(seat["segments"]["release"][0])
    m0 = int(seat["segments"]["manipulation"][0])
    Hall = np.asarray(b["body_hand_verts_world"], float)
    H = Hall[(fr >= r0 - 1) & (fr <= r0 + int(frames))].reshape(-1, 3)
    (lo, hi) = (H.min(0) - margin, H.max(0) + margin)
    fixed = [
        (int(p), np.asarray(v, float), np.asarray(f, np.int64))
        for (p, (v, f)) in sorted(pw.items())
        if int(p) < 10000 and int(p) not in aff
    ]
    stats = dict(frames=int(frames), margin=float(margin), ball_m=float(ball_m))

    def empty():
        np.savez(
            out,
            grid_origin=lo,
            grid_spacing=np.float64(1.0),
            grid_values=np.ones((2, 2, 2), np.float16),
            mesh_V=np.zeros((0, 3), np.float32),
            mesh_F=np.zeros((0, 3), np.int32),
        )
        stats.update(empty=True, seconds=round(time.perf_counter() - t0, 1))
        return stats

    if not fixed:
        return empty()
    allv = np.concatenate([v for (_, v, _) in fixed])
    (lo, hi) = (np.maximum(lo, allv.min(0) - 2.5 * ball_m), np.minimum(hi, allv.max(0) + 2.5 * ball_m))
    if np.any(hi <= lo):
        return empty()
    (VV, FF, n0, parts, used) = ([], [], 0, [], [])
    for p, v, f in fixed:
        tv = v[f]
        keep = np.all((tv.max(1) >= lo - 0.05) & (tv.min(1) <= hi + 0.05), axis=1)
        if keep.any():
            VV.append(v)
            FF.append(f[keep] + n0)
            n0 += len(v)
            parts.append((v, f))
            used.append(p)
    if not parts:
        return empty()
    sp = float(spacing)
    while np.prod(np.ceil((hi - lo) / sp) + 1) > float(max_cells):
        sp *= 1.15
    n = np.ceil((hi - lo) / sp).astype(int) + 1
    (V, F) = (np.concatenate(VV), np.concatenate(FF))
    c = 0.5 * (lo + hi)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    ax = [lo[i] + sp * np.arange(n[i]) for i in range(3)]
    udf = np.empty(n, np.float32)
    for i in range(n[0]):
        P = np.stack(np.meshgrid([ax[0][i]], ax[1], ax[2], indexing="ij"), -1).reshape(-1, 3)
        udf[i] = scene.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().reshape(n[1], n[2])
    grip = Hall[(fr >= m0) & (fr <= r0 - 1)]
    stats.update(
        box_cm=[round(float(x), 1) for x in (hi - lo) * 100],
        spacing=sp,
        shape=[int(x) for x in n],
        fixed_pids=used,
        triangles=int(len(F)),
    )
    (vals, stats) = field(
        udf, lo, sp, parts, grip[:: max(len(grip) // 6, 1)].reshape(-1, 3), thin_mm=thin_mm, ball_m=ball_m, info=stats
    )
    (uv, inv) = np.unique(F, return_inverse=True)
    np.savez(
        out,
        grid_origin=lo,
        grid_spacing=np.float64(sp),
        grid_values=vals.astype(np.float16),
        mesh_V=V[uv].astype(np.float32),
        mesh_F=inv.reshape(F.shape).astype(np.int32),
    )
    stats.update(seconds=round(time.perf_counter() - t0, 1), mb=round(vals.nbytes / 2000000.0, 1))
    return stats
