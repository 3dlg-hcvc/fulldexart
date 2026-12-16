"""Signed-distance grids of an articulated object for the replay, in the layout of metrics/sdf.py.

The object's meshes are open, often double-sided sheets, which a parity vote cannot tell inside from outside. Inside is what the
surface encloses: the grid nodes farther than half a voxel diagonal from the surface form connected free regions; a region that
reaches the grid's border is outside, every other region is inside, and a node near the surface takes the side of its nearest free
node. A surface with no inside within SHEET voxels is a sheet, one voxel thick on each side. Distances are exact; the engine's mesh
is the grid's zero level set, decimated.

  whole_grid   the part, or the rest of the object
  hand_grid    the rest of the object where the hands come near it, at 1 mm: the whole grid closes gaps narrower than two voxels, such
               as the gap behind a handle or under a knob. A free region that leaves the box takes the side of the whole grid there.
"""
import os

import numpy as np

from ..metrics.kinematic import surface_scene
from ..metrics.sdf import MESH_FACES, PAD

SHEET = 2                   # voxels
LARGE = 2e7                 # voxels of a grid whose level set is extracted at every second node
HAND_VOXEL = 0.001          # m
HAND_MARGIN = 0.03          # m around the hands' box
HAND_VOXELS = 4.0e7         # largest hand grid; a larger box takes a coarser voxel
MIN_FACE_AREA = 1e-12       # m^2, smallest face of the engine's mesh


def load_mesh(path):
    """(vertices, faces) with coincident vertices merged."""
    import trimesh
    m = trimesh.load(path, force="mesh", process=True)
    m.merge_vertices()
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def surface_distance(scene, points):
    import open3d as o3d
    return scene.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32))).numpy()


def _distances(v, f, lo, voxel, dims):
    """distance to the mesh at every grid node, one x-slab at a time."""
    scene = surface_scene(v, f)
    axes = [lo[i] + voxel * np.arange(dims[i]) for i in range(3)]
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
    d = np.empty(tuple(dims), np.float32)
    for i, x in enumerate(axes[0]):
        d[i] = surface_distance(scene, np.c_[np.full(len(yz), x), yz]).reshape(dims[1], dims[2])
    return d


def _free_regions(d, voxel):
    """(nodes near the surface, the connected regions of the others: labels and their count)."""
    from scipy import ndimage
    near = d < 0.5 * np.sqrt(3) * voxel
    return (near, *ndimage.label(~near))


def _signed(d, near, inside, voxel):
    """signed distances from the free nodes' side `inside` (near the surface: the nearest free node's side) and the sheet rule."""
    from scipy import ndimage
    i = ndimage.distance_transform_edt(near, return_distances=False, return_indices=True)
    values = np.where(inside[i[0], i[1], i[2]], -d, d).astype(np.float32)
    del i
    sheet = (d < SHEET * voxel) & ~ndimage.binary_dilation(inside, iterations=SHEET)
    values[sheet] = np.minimum(values[sheet], d[sheet] - voxel)
    return values


def _face_areas(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _keep_faces(v, f, keep):
    if keep.all():
        return v, f
    used = np.unique(f[keep])
    new = np.full(len(v), -1, np.int64)
    new[used] = np.arange(len(used))
    return v[used], new[f[keep]]


def _save(values, lo, voxel, out, origin=None):
    """the grid with its engine mesh. origin: the link origin of a moving part, whose mesh the engine integrates in single precision
    relative to it: faces without area there are left out."""
    import open3d as o3d
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(values, 0.0, spacing=(voxel,) * 3, step_size=2 if values.size > LARGE else 1)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector((v + lo).astype(np.float64)), o3d.utility.Vector3iVector(f.astype(np.int32)))
    if len(f) > MESH_FACES:
        m = m.simplify_quadric_decimation(target_number_of_triangles=MESH_FACES)
    m.remove_degenerate_triangles()
    m.remove_duplicated_triangles()
    m.remove_unreferenced_vertices()
    v, f = np.asarray(m.vertices), np.asarray(m.triangles)
    v, f = _keep_faces(v, f, _face_areas(v, f) > MIN_FACE_AREA)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:              # faces wound outward
        f = f[:, ::-1].copy()
    if origin is not None:
        v, f = _keep_faces(v, f, _face_areas((v - origin).astype(np.float32), f) > 0)
    neg_lo, neg_hi = v.min(0), v.max(0)
    if (neg_hi.astype(np.float32) <= neg_lo.astype(np.float32)).any():      # a flat surface bounds no volume: the negative nodes do
        inside = np.argwhere(values < 0)
        neg_lo, neg_hi = np.minimum(neg_lo, lo + inside.min(0) * voxel), np.maximum(neg_hi, lo + inside.max(0) * voxel)
    tmp = f"{out}.tmp.npz"
    np.savez(tmp, values=values, lo=lo, hi=lo + (np.array(values.shape) - 1) * voxel, neg_lo=neg_lo, neg_hi=neg_hi, voxel=voxel, mesh_v=v, mesh_f=f)
    os.replace(tmp, out)
    return str(out)


def whole_grid(mesh_file, voxel, out, origin=None):
    """the grid of a whole mesh at `voxel` m, written to `out`; returns out."""
    v, f = load_mesh(mesh_file)
    lo = v.min(0) - PAD
    dims = np.ceil((v.max(0) + PAD - lo) / voxel).astype(int) + 1
    d = _distances(v, f, lo, voxel, dims)
    near, label, _ = _free_regions(d, voxel)
    border = np.unique(np.concatenate([label[[0, -1]].ravel(), label[:, [0, -1]].ravel(), label[:, :, [0, -1]].ravel()]))
    inside = (label > 0) & ~np.isin(label, border[border > 0])
    del label
    return _save(_signed(d, near, inside, voxel), lo, voxel, out, origin)


def _inside_of(grid_file, points):
    """whether points lie inside a saved grid (outside its box: no)."""
    from scipy.ndimage import map_coordinates
    z = np.load(grid_file)
    v, lo, hi = z["values"], z["lo"], z["hi"]
    last = np.array(v.shape) - 1
    i = (points - lo) / (hi - lo) * last
    return (map_coordinates(v, i.T, order=1, mode="nearest") < 0) & ~np.any((i < 0) | (i > last), 1)


def hand_grid(mesh_file, whole, box, out):
    """the grid of the mesh in the box (lo, hi) of the hands, written to `out`; returns out, or None when the box holds no surface.
    whole: the mesh's whole grid."""
    v, f = load_mesh(mesh_file)
    lo, hi = box[0] - HAND_MARGIN, box[1] + HAND_MARGIN
    voxel = max(HAND_VOXEL, float((np.prod(hi - lo) / HAND_VOXELS) ** (1 / 3)))
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    d = _distances(v, f, lo, voxel, dims)
    near, label, n = _free_regions(d, voxel)
    border = np.zeros(label.shape, bool)
    border[[0, -1]] = border[:, [0, -1]] = border[:, :, [0, -1]] = True
    nodes = np.argwhere(border)
    region = label[border]
    nodes, region = nodes[region > 0], region[region > 0]
    count = np.bincount(region, minlength=n + 1)
    votes = np.bincount(region, weights=_inside_of(whole, lo + nodes * voxel).astype(float), minlength=n + 1)
    side = np.where(count > 0, votes > 0.5 * count, True)               # enclosed in the box, or the whole grid's side at its border
    side[0] = False
    inside = side[label]
    del label, border
    values = _signed(d, near, inside, voxel)
    if values.min() > 0 or values.max() < 0:
        return None
    return _save(values, lo, voxel, out)
