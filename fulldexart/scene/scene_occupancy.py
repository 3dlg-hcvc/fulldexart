"""The space that the room and the object take, as solids and as a signed distance field.

Furniture meshes are open shells with double-sided faces, so no inside can be read from their surfaces. Here a solid is made of vertical
columns on a horizontal grid: each is filled from the lowest to the highest point of the surface above its cell. The meshes of one piece
of furniture make one solid, filled from its lowest point, with the closed holes of its outline (the cut-out of a sink); walls and the
parts of the object are solids of their own. The floor is not part of it.

Solids live in the solver frame (y up, episode_frame). The grid of a distance field is z up with the floor at 0: (x, -z, y - floor).
Solids and fields are kept for the life of the process, and equal requests return the same objects."""

import json
import math
from pathlib import Path

import numpy as np

PITCH_M = 0.02
GRIDS_KEPT = 32
EMPTY_M = 10.0  # the distance of a field without any solid

_KEPT: dict = {}
_GRIDS: dict = {}


def _keep(key, make):
    if key not in _KEPT:
        _KEPT[key] = make()
    return _KEPT[key]


def _bytes(x):
    return None if x is None else np.ascontiguousarray(np.asarray(x, np.float64)).tobytes()


class Columns:
    """The solid of a surface (vertices and faces, y up): its columns stand on a grid of `pitch` from the corner `lo`; `occ` marks the
    filled ones, `ymin` and `ymax` are their ends and `edt` is the distance of each to the edge of the outline. `base_fill`: one piece of
    furniture, filled from its lowest point and without holes."""

    def __init__(self, V, F, name, pitch=PITCH_M, base_fill=False):
        from scipy import ndimage
        from fulldexart.scene.object_collision import _triangle_surface_samples

        (self.name, self.pitch) = (name, float(pitch))
        triangles = np.asarray(V, np.float64)[np.asarray(F, np.int64)]
        # The sampler already includes the vertices of every triangle.
        points = _triangle_surface_samples(triangles, pitch * 0.5)
        self.lo = points.min(0) - pitch
        i = np.floor((points[:, 0] - self.lo[0]) / pitch).astype(int)
        k = np.floor((points[:, 2] - self.lo[2]) / pitch).astype(int)
        shape = (i.max() + 2, k.max() + 2)
        cells = i * shape[1] + k
        (ymin, ymax) = (np.full(shape, np.inf), np.full(shape, -np.inf))
        if not base_fill:
            np.minimum.at(ymin.ravel(), cells, points[:, 1])
        np.maximum.at(ymax.ravel(), cells, points[:, 1])
        self.occ = np.isfinite(ymax)
        if base_fill:
            holes = ndimage.binary_fill_holes(self.occ) & ~self.occ
            if holes.any():  # as high as the nearest column of the surface
                (_, (i, k)) = ndimage.distance_transform_edt(~self.occ, return_indices=True)
                ymax[holes] = ymax[i[holes], k[holes]]
                self.occ = self.occ | holes
            ymin = np.full(shape, points[:, 1].min())
        (self.ymin, self.ymax) = (np.where(self.occ, ymin, 0.0), np.where(self.occ, ymax, 0.0))
        self.edt = ndimage.distance_transform_edt(self.occ) * pitch

    def _columns_under(self, X):
        """The rows of the points (N, 3) that lie above the grid, and their column."""
        cells = np.floor((X - self.lo) / self.pitch).astype(int)
        rows = np.nonzero(
            (cells[:, 0] >= 0) & (cells[:, 0] < self.occ.shape[0]) & (cells[:, 2] >= 0) & (cells[:, 2] < self.occ.shape[1])
        )[0]
        return (rows, cells[rows, 0], cells[rows, 2])

    def inside(self, X):
        """Whether points (N, 3) lie in the solid."""
        out = np.zeros(len(X), bool)
        (rows, i, k) = self._columns_under(X)
        y = X[rows, 1]
        out[rows] = self.occ[i, k] & (y >= self.ymin[i, k]) & (y <= self.ymax[i, k])
        return out

    def depth(self, X):
        """How deep points (N, 3) lie in the solid, in metres (0 outside): the distance to the nearest end of their column or, sideways, to
        the edge of the outline."""
        out = np.zeros(len(X))
        (rows, i, k) = self._columns_under(X)
        y = X[rows, 1]
        (bottom, top) = (self.ymin[i, k], self.ymax[i, k])
        inside = self.occ[i, k] & (y >= bottom) & (y <= top)
        out[rows] = np.where(inside, np.maximum(np.minimum.reduce([self.edt[i, k], y - bottom, top - y]), 1e-4), 0.0)
        return out

    def inside_grid(self, xs, zs, ys):
        """inside() at every (xs[i], ys[k], zs[j]), as an array (i, j, k)."""
        out = np.zeros((len(xs), len(zs), len(ys)), bool)
        self.add_to_grid(out, xs, zs, ys)
        return out

    def add_to_grid(self, out, xs, zs, ys):
        """Union the covered columns directly into an existing occupancy grid."""
        i = np.floor((xs - self.lo[0]) / self.pitch).astype(int)
        k = np.floor((zs - self.lo[2]) / self.pitch).astype(int)
        (on_x, on_z) = ((i >= 0) & (i < self.occ.shape[0]), (k >= 0) & (k < self.occ.shape[1]))
        if on_x.any() and on_z.any():
            column = np.ix_(i[on_x], k[on_z])
            (occ, bottom, top) = (a[column][:, :, None] for a in (self.occ, self.ymin, self.ymax))
            y = np.asarray(ys)[None, None, :]
            if occ.any():
                rows = np.ix_(on_x, on_z)
                out[rows] |= occ & (y >= bottom) & (y <= top)


def _room(E) -> list:
    """The meshes of the room without the floor: dicts of node, mesh, low, high, vertices, faces and owner (the placed model a piece of
    furniture belongs to; None for a wall)."""
    from fulldexart.scene.scene_environment_collision import FLOOR_EXCLUDE_HEIGHT_M, room_meshes

    out = []
    for above, mesh, vertices, faces in room_meshes(E):
        faces = faces[vertices[faces][:, :, 1].max(1) > FLOOR_EXCLUDE_HEIGHT_M]
        if len(faces):
            node = above[0]
            owner = None if ".wall." in node else next((a for a in above if a.startswith("hssd_context_")), node)
            out.append(
                dict(node=node, mesh=mesh, low=vertices.min(0), high=vertices.max(0), vertices=vertices, faces=faces, owner=owner)
            )
    return out


def room_solids(E, lo, hi, pitch=PITCH_M) -> list:
    """[(Columns, 'wall' or 'furniture')] of the room's objects that reach into the box lo..hi."""
    (E, lo, hi) = (Path(E), np.asarray(lo), np.asarray(hi))
    return list(_keep(("room", str(E), _bytes(lo), _bytes(hi), float(pitch)), lambda: _room_solids(E, lo, hi, pitch)))


def _room_solids(E, lo, hi, pitch):
    (walls, furniture) = ([], {})
    for k, m in enumerate(_keep(("meshes", str(E)), lambda: _room(E))):
        if np.any(m["high"] < lo) or np.any(m["low"] > hi):
            continue
        if m["owner"] is None:
            name = f"wall:{m['node'].split(' ')[0][:12]}:{m['mesh'][:10]}"
            solid = _keep(("wall", str(E), k, float(pitch)), lambda: Columns(m["vertices"], m["faces"], name, pitch))
            walls.append((solid, "wall"))
        else:
            furniture.setdefault(m["owner"], []).append(k)
    for owner, members in furniture.items():
        key = ("furniture", str(E), owner, tuple(members), float(pitch))
        walls.append((_keep(key, lambda: _furniture(E, owner, members, pitch)), "furniture"))
    return walls


def _furniture(E, owner, members, pitch):
    meshes = _KEPT[("meshes", str(E))]
    corners = np.concatenate([meshes[k]["vertices"][meshes[k]["faces"]] for k in members]).reshape(-1, 3)
    return Columns(corners, np.arange(len(corners)).reshape(-1, 3), f"furniture:{owner[:28]}", pitch, base_fill=True)


def episode_solids(E, lo, hi, pitch=PITCH_M, part_T=None, parts_only=False, part_Ts=None, *, leg_fill=None) -> list:
    """The solids of the room in the box lo..hi (not with `parts_only`) and of every part of the object.

    `part_T` (4x4, solver frame) moves the parts that the episode's motion moves; `part_Ts` gives several such states, and each moving part
    is then one solid over all of them, the space it sweeps. The names are object:<part>, with @moved for a moved part. `leg_fill` =
    (margin_m, floor_y): object columns that end less than margin_m above the floor reach down to it, since no leg fits under a part
    lower than the knee."""
    states = [
        np.asarray(T, float)
        for T in (part_Ts if part_Ts is not None and len(part_Ts) else [part_T] if part_T is not None else [])
    ]
    key = ("episode", str(E), _bytes(lo), _bytes(hi), float(pitch), tuple(_bytes(T) for T in states), bool(parts_only), leg_fill)
    return list(_keep(key, lambda: _episode_solids(Path(E), lo, hi, pitch, states, parts_only, leg_fill)))


def _episode_solids(E, lo, hi, pitch, states, parts_only, leg_fill):
    from fulldexart.scene.episode_frame import points_to_solver
    from fulldexart.scene.episode_object import load_object

    out = [] if parts_only else [c for (c, _) in room_solids(E, lo, hi, pitch)]
    motion = json.loads((E / "stage3/articulation_state.json").read_text(encoding="utf-8")) if states else dict(affected_pids=[])
    moving = {int(pid) for pid in motion["affected_pids"]}
    for pid, (v, f) in _keep(("parts", str(E)), lambda: load_object(E / "stage3")["part_world"]).items():
        if int(pid) >= 10000:
            continue
        # Object columns are independent of the room query box. Only parts
        # affected by the articulation depend on the requested transforms.
        transforms = states if int(pid) in moving else ()
        key = ("object_columns", str(E), pid, float(pitch), leg_fill, tuple(map(_bytes, transforms)))
        out.append(_keep(key, lambda: _part_columns(points_to_solver(E, v), np.asarray(f), pid,
                                                   pitch, transforms, leg_fill)))
    return out


def _part_columns(v, f, pid, pitch, states, leg_fill):
    name = f"object:{pid}"
    if states:
        f = np.concatenate([f + k * len(v) for k in range(len(states))])
        v = np.concatenate([v @ T[:3, :3].T + T[:3, 3] for T in states])
        name += "@moved"
    solid = Columns(v, f, name, pitch)
    if leg_fill is not None:
        (margin, floor) = (float(x) for x in leg_fill)
        hangs = solid.occ & (solid.ymin - floor < margin) & (solid.ymin > floor + 1e-3)
        solid.ymin = np.where(hangs, floor, solid.ymin)
    return solid


def _signed_distances(occ, pitch, device):
    """Distance to the opposite occupancy class, measured from the half-cell boundary."""
    from scipy import ndimage

    if not occ.any():
        return np.full(occ.shape, EMPTY_M, np.float32)
    if str(device).startswith("cuda") and occ.size >= 1_000_000 and not occ.all():
        from fulldexart.scene.grid_distance import distance_to

        outside = distance_to(occ, pitch, device, half_cell=True)
        if outside is not None:
            inside = distance_to(~occ, pitch, device, half_cell=True)
            if inside is not None:
                return np.where(occ, -inside, outside)
    out_d = ndimage.distance_transform_edt(~occ) * pitch
    in_d = ndimage.distance_transform_edt(occ) * pitch
    return np.where(occ, -in_d + 0.5 * pitch, out_d - 0.5 * pitch).astype(np.float32)


def _build_grid(solids, lo_z, shape, pitch, floor, device):
    (x, y, z) = (lo_z[k] + pitch * (np.arange(shape[k]) + 0.5) for k in range(3))
    occ = np.zeros(shape, bool)
    for solid in solids:
        solid.add_to_grid(occ, x, -y, z + floor)
    return _signed_distances(occ, pitch, device), int(occ.sum())


def _grid(solids, lo_z, shape, pitch, floor, device="cpu") -> tuple:
    """The signed distance (m, negative inside) to the union of solids on a z-up grid of `shape` voxels from the corner lo_z, and the number
    of voxels inside. The last GRIDS_KEPT grids are kept."""
    shape = tuple(int(n) for n in shape)
    key = (tuple(id(c) for c in solids), _bytes(lo_z), shape, float(pitch), float(floor))
    if key in _GRIDS:
        return _GRIDS[key][1:]
    sdf, count = _build_grid(solids, lo_z, shape, pitch, floor, device)
    if len(_GRIDS) >= GRIDS_KEPT:
        _GRIDS.pop(next(iter(_GRIDS)))
    _GRIDS[key] = (
        list(solids),
        sdf,
        count,
    )  # the solids are kept with their grid, so that no other object takes their id
    return _GRIDS[key][1:]


class SceneSDF:
    """The signed distance (m, negative inside) to the union of solids in the box lo_y..hi_y (solver frame), from a grid of `pitch` with
    linear interpolation; differentiable. `occupied`: the number of voxels inside."""

    def __init__(self, solids, floor, lo_y, hi_y, pitch=PITCH_M, device="cpu", *, build_device=None):
        import torch

        corners = np.array(
            [[x, -z, y - floor] for x in (lo_y[0], hi_y[0]) for y in (lo_y[1], hi_y[1]) for z in (lo_y[2], hi_y[2])]
        )
        self.lo = corners.min(0)
        self.shape = tuple(int(math.ceil(v)) for v in (corners.max(0) - self.lo) / pitch)
        # The distance transform may run on CUDA even for CPU query points.
        sdf, self.occupied = _grid(solids, self.lo, self.shape, pitch, floor, build_device or device)
        self.grid = torch.tensor(np.ascontiguousarray(sdf.transpose(2, 1, 0))[None, None], device=device)
        (self.pitch, self.floor) = (pitch, float(floor))
        self.lo_t = torch.tensor(self.lo, dtype=torch.float32, device=device)
        self.ext = torch.tensor([pitch * s for s in self.shape], dtype=torch.float32, device=device)

    def __call__(self, P):
        """The distance at points (N, 3) of the solver frame."""
        import torch

        x, y, z = P.unbind(-1)
        z_up = torch.stack([x, -z, y - self.floor], -1)
        at = 2 * (z_up - self.lo_t) / self.ext - 1
        return torch.nn.functional.grid_sample(
            self.grid, at.view(1, 1, 1, -1, 3).float(), mode="bilinear", padding_mode="border", align_corners=False
        ).view(-1)

    def depth(self, X):
        """How deep points (N, 3) of the solver frame lie inside, in metres (0 outside)."""
        import torch

        with torch.no_grad():
            signed = self(torch.tensor(np.asarray(X, np.float32), device=self.grid.device)).cpu().numpy()
        return np.maximum(-signed.astype(np.float64), 0.0)
