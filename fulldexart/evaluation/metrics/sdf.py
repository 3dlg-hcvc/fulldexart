"""Signed-distance grids of closed meshes: the colliders of the simulation and the solids of the penetration metrics.

A grid is baked once per mesh, in the mesh's own frame, at a fixed voxel size: values over [x, y, z] (z fastest) at lo + index x
step, negative inside (open3d's signed distance, 3-ray parity), padded 1.5 cm beyond the mesh, with the mesh's bounds and a
decimated copy of the mesh (the layout of SuperDex's GridSdfData).
"""
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator

PAD = 0.015                 # m of grid beyond the mesh
MESH_FACES = 20000          # faces of the mesh copy carried with the grid


def grid_path(cache, name, voxel):
    return os.path.join(cache, f"{name}_{voxel * 1000:g}mm.npz")


def bake(v, f, voxel, out):
    """the grid of the closed mesh (v, f) at `voxel` m, written to `out` once (kept if it exists); returns out."""
    import open3d as o3d
    if os.path.exists(out):
        return out
    v, f = np.asarray(v, float), np.asarray(f)
    lo, hi = v.min(0) - PAD, v.max(0) + PAD
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    axes = [np.linspace(lo[i], hi[i], dims[i]) for i in range(3)]
    mesh = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.int32)))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    values = np.empty(tuple(dims), np.float32)
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
    for i, x in enumerate(axes[0]):                    # one x-slab at a time keeps memory flat
        pts = np.c_[np.full(len(yz), x), yz].astype(np.float32)
        values[i] = scene.compute_signed_distance(o3d.core.Tensor(pts), nsamples=3).numpy().reshape(dims[1], dims[2])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    if len(f) > MESH_FACES:
        m = m.simplify_quadric_decimation(MESH_FACES)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + f".tmp{os.getpid()}.npz"
    np.savez(tmp, values=values, lo=lo, hi=hi, neg_lo=v.min(0), neg_hi=v.max(0), voxel=voxel,
             mesh_v=np.asarray(m.vertices), mesh_f=np.asarray(m.triangles), inside_frac=float((values < 0).mean()))
    os.replace(tmp, out)
    return out


class Grid:
    """a baked grid in its mesh's frame; trilinear lookup, +inf outside the grid's box."""

    def __init__(self, path):
        z = np.load(path)
        v = z["values"]
        self.lo, self.hi = z["lo"], z["hi"]
        self.f = RegularGridInterpolator([np.linspace(z["lo"][i], z["hi"][i], v.shape[i]) for i in range(3)], v, bounds_error=False, fill_value=np.inf)

    def sdf(self, T, x):
        """signed distance (m) of world points x to the mesh placed by T."""
        Ti = np.linalg.inv(T)
        local = x @ Ti[:3, :3].T + Ti[:3, 3]
        out = np.full(len(x), np.inf)
        inb = np.all((local >= self.lo) & (local <= self.hi), axis=1)
        if inb.any():
            out[inb] = self.f(local[inb])
        return out

    def min_depth(self, T, x):
        """(depth of the deepest point of x inside the mesh placed by T (m, 0 if none), minimum signed distance)."""
        d = self.sdf(T, x)
        m = float(d.min()) if len(d) else np.inf
        return max(0.0, -m), m
