"""Kinematic metrics of a posed body against an articulated part and a still scene (paper Sec. 5.1, "Metrics").

Per clip, in a z-up world in metres:
  body   vertices (T, V, 3), faces, the hand vertex ids (both hands)
  part   the moving part: signed-distance grid in its own frame (sdf.Grid), world pose per frame (T, 4, 4), its triangles (part frame)
         and the frames in which it moves (T,) bool
  scene  every other solid that stays still during the clip: [(name, Grid, poses (T, 4, 4))]
  floor  the floor height (z)

Penetration: per frame, the depth of the deepest point of the posed mesh inside a solid. The mesh is queried at its vertices and on
a barycentric grid of 15 points per triangle (vertices and edges included), so thin parts cannot pass between vertices; a triangle
with a vertex farther from the surface than the triangle's diameter lies entirely outside (the signed distance is 1-Lipschitz) and
is skipped. Per clip: the mean over frames (0 where nothing is inside).
  hand_part_penetration_mm    the hands into the moving part
  body_part_penetration_mm    the whole body into the moving part
  hand_scene_penetration_mm   the hands into the still scene (deepest over its solids)
  body_scene_penetration_mm   the whole body into the still scene
  floor_penetration_mm        the lowest vertex below the floor
  hand_on_part                share of the part's moving frames with a hand within 1.5 cm of the part's surface (0 inside)
"""
import numpy as np


def barycentric(level=4):
    return np.array([(i, j, level - i - j) for i in range(level + 1) for j in range(level + 1 - i)], float) / level


W4 = barycentric(4)


def deepest(g, T, V, faces):
    """the deepest point (m, >= 0) of the mesh (V, faces) inside grid g placed by T."""
    used = np.unique(faces)
    d = np.full(len(V), np.inf)
    d[used] = g.sdf(T, V[used])
    best = max(0.0, -float(d.min())) if np.isfinite(d).any() else 0.0
    diam = np.linalg.norm(V[faces] - V[faces[:, [1, 2, 0]]], axis=2).max(1)
    near = (d[faces] <= diam[:, None]).all(1)
    if near.any():
        dd = g.sdf(T, np.einsum("kc,fcd->fkd", W4, V[faces[near]]).reshape(-1, 3))
        if np.isfinite(dd).any():
            best = max(best, -float(dd.min()))
    return best


def surface_scene(v, f):
    """a ray-casting scene of a triangle mesh (distances to its surface)."""
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)), o3d.core.Tensor(np.asarray(f, np.uint32)))
    return s


def compute(body, part, scene, floor, near=0.015):
    """the metrics above for one clip (dict); near: the hand-on-part distance (m)."""
    import open3d as o3d
    V, faces = body["vertices"], np.asarray(body["faces"], np.int64)
    n = len(V)
    hset = np.zeros(V.shape[1], bool)
    hset[body["hand_ids"]] = True
    hfaces = faces[hset[faces].all(1)]
    hp, bp, hs, bs, follow = [], [], [], [], []
    surf = surface_scene(part["surface_v"], part["surface_f"])
    for t in range(n):
        g, T = part["grid"], part["poses"][t]
        hp.append(deepest(g, T, V[t], hfaces))
        bp.append(deepest(g, T, V[t], faces))
        if part["moving"][t]:
            if hp[-1] > 0:
                dist = 0.0
            else:
                Ti = np.linalg.inv(T)
                local = (V[t, hset] @ Ti[:3, :3].T + Ti[:3, 3]).astype(np.float32)
                dist = float(surf.compute_distance(o3d.core.Tensor(local)).numpy().min())
            follow.append(dist)
        hs.append(max([deepest(g, Ts[t], V[t], hfaces) for _, g, Ts in scene] or [0.0]))
        bs.append(max([deepest(g, Ts[t], V[t], faces) for _, g, Ts in scene] or [0.0]))
    mm = lambda x: 1000 * float(np.mean(x)) if len(x) else None     # noqa: E731
    return dict(frames=n, hand_part_penetration_mm=mm(hp), body_part_penetration_mm=mm(bp), hand_scene_penetration_mm=mm(hs),
                body_scene_penetration_mm=mm(bs), floor_penetration_mm=1000 * float(np.mean(np.maximum(0.0, floor - V[..., 2].min(1)))),
                hand_on_part=float((np.asarray(follow) < near).mean()) if len(follow) else None)
