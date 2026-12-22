"""Filled volume of the manipulated part for the gravity estimate."""

from functools import lru_cache

import numpy as np


def _surface(mesh, pitch):
    """Mark the same rounded vertices as trimesh's midpoint subdivision.

    A parent vertex survives every subdivision, so mark it once. Shared
    edges can write the same voxel without rebuilding mesh connectivity.
    """
    import trimesh

    triangles = np.asarray(mesh.triangles)
    corners = triangles.reshape(-1, 3)
    lo, hi = np.rint(np.array([corners.min(0), corners.max(0)]) / pitch).astype(np.int64)
    shape = hi - lo + 1
    if np.prod(shape.astype(float)) > 64_000_000:
        return mesh.voxelized(pitch)
    grid = np.zeros(tuple(shape), bool)

    def mark(x):
        indices = np.rint(x.reshape(-1, 3) / pitch).astype(np.int64) - lo
        grid[tuple(indices.T)] = True

    mark(corners)
    # Child edges are half as long. Near the cutoff, explicitly check
    # children to preserve decisions affected by rounding the midpoints.
    slack = 64 * np.finfo(float).eps * max(1., pitch, np.abs(corners).max())

    def refine(batch, depth):
        edges = np.diff(batch[:, [0, 1, 2, 0]], axis=1)
        longest = ((edges ** 2).sum(axis=2) ** 0.5).max(axis=1)
        long = longest > pitch / 2
        if not long.any():
            return
        if depth == 10:
            raise ValueError("max_iter exceeded!")
        a, b, c = np.moveaxis(batch[long], 1, 0)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        for mid in (ab, bc, ca):
            mark(mid)
        more = longest[long] >= pitch - slack
        if not more.any():
            return
        a, b, c, ab, bc, ca = (x[more] for x in (a, b, c, ab, bc, ca))
        children = np.stack((a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca), axis=1).reshape(-1, 3, 3)
        for i in range(0, len(children), 32768):
            refine(children[i:i + 32768], depth + 1)

    for i in range(0, len(triangles), 32768):
        refine(triangles[i:i + 32768], 0)
    transform = trimesh.transformations.scale_and_translate(scale=pitch, translate=lo * pitch)
    return trimesh.voxel.VoxelGrid(grid, transform=transform)


@lru_cache(maxsize=2)
def _filled_volume(vertices, faces, pitch):
    import trimesh

    mesh = trimesh.Trimesh(np.frombuffer(vertices, np.float64).reshape(-1, 3),
                           np.frombuffer(faces, np.int64).reshape(-1, 3), process=False)
    return float(_surface(mesh, pitch).fill().volume)


def filled_volume(mesh, pitch):
    """Reuse only identical solver-frame geometry across body passes."""
    return _filled_volume(np.asarray(mesh.vertices, np.float64).tobytes(),
                          np.asarray(mesh.faces, np.int64).tobytes(), pitch)
