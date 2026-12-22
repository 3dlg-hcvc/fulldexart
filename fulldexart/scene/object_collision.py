"""The object as a collision field: a signed distance grid of everything the hand and arm must stay out of.

scene_geometry gathers the triangles of the object's parts (all of them, or without the grasped part, whose contact is the aim);
SceneCollision answers signed distances and penetration depths against them, through a precomputed grid with an optional finer box
around the grasp. The vertices are in the world frame of episode_object.load_object. An object's part table lists a part twice
when it has no finer parts (pid p and pid 10000 + p with the same vertices); the copy is left out.
"""

from __future__ import annotations
import os
from pathlib import Path
import numpy as np

DUPLICATE_PID_OFFSET = 10000


def _dedupe_pids(part_world):
    """The part table without the fine parts (10000 + pid) that repeat a coarse part."""
    kept = {}
    for pid, payload in part_world.items():
        mirror = int(pid) - DUPLICATE_PID_OFFSET
        if mirror >= 0 and mirror in part_world:
            original = np.asarray(part_world[mirror][0])
            current = np.asarray(payload[0])
            if original.shape == current.shape and np.allclose(original, current, atol=1e-09):
                continue
        kept[int(pid)] = payload
    return kept


def faces_without_excluded_geometry(vertices, faces, excluded_vertices, tolerance=1e-06):
    """(the faces without those whose vertices all lie on the excluded vertices, the number removed).

    A part table may hold a moving part and fine copies of its surfaces under other ids, so the exclusion goes by position, not id.
    """
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    excluded = np.asarray(excluded_vertices, np.float64).reshape(-1, 3)
    if not len(faces) or not len(excluded):
        return (faces, 0)
    matched = cKDTree(excluded).query(vertices, k=1)[0] <= float(tolerance)
    drop = matched[faces].all(axis=1)
    return (faces[~drop], int(drop.sum()))


def scene_geometry(stage3_dir, exclude_part_vertices=None, exclude_pids=None, *, allow_empty=False):
    """(vertices, faces, info) in the world frame of the object's parts, without the parts `exclude_pids` and the surfaces of
    `exclude_part_vertices` (the grasped part).
    """
    from fulldexart.scene import episode_object as EO

    loaded = EO.load_object(Path(stage3_dir))
    parts = _dedupe_pids(loaded["part_world"])
    dropped = set((int(pid) for pid in exclude_pids or []))
    excluded_chunks = [np.asarray(parts[pid][0], np.float64) for pid in dropped if pid in parts]
    if exclude_part_vertices is not None:
        excluded_chunks.append(np.asarray(exclude_part_vertices, np.float64))
    excluded_geometry = np.concatenate(excluded_chunks, axis=0) if excluded_chunks else np.zeros((0, 3), np.float64)
    (chunks_v, chunks_f, offset) = ([], [], 0)
    geometry_removed_faces = 0
    geometry_emptied_pids = []
    for pid in sorted(parts):
        if pid in dropped:
            continue
        (vertices, faces) = parts[pid]
        vertices = np.asarray(vertices, np.float64)
        (faces, removed) = faces_without_excluded_geometry(vertices, faces, excluded_geometry)
        geometry_removed_faces += int(removed)
        if not len(faces):
            geometry_emptied_pids.append(int(pid))
            continue
        chunks_v.append(vertices)
        chunks_f.append(np.asarray(faces, np.int64) + offset)
        offset += len(vertices)
    if not chunks_v and (not allow_empty):
        raise ValueError("every object part was excluded from the collision scene")
    vertices = np.concatenate(chunks_v, 0) if chunks_v else np.empty((0, 3), np.float64)
    faces = np.concatenate(chunks_f, 0) if chunks_f else np.empty((0, 3), np.int64)
    info = {
        "parts_total": len(loaded["part_world"]),
        "parts_after_dedupe": len(parts),
        "parts_excluded_as_grasped": sorted(dropped),
        "parts_emptied_by_geometric_exclusion": geometry_emptied_pids,
        "faces_removed_by_geometric_exclusion": geometry_removed_faces,
        "collision_vertices": int(len(vertices)),
        "collision_faces": int(len(faces)),
    }
    return (vertices, faces, info)


_GRID_VERSION = 3


def _triangle_surface_sample_chunks(triangles, pitch, row_gap=0.25, spacing=0.25, max_points=1 << 22, *, bounds=None):
    """Samples of triangle surfaces, proportional to their area, in chunks of at most ``max_points``.

    Each triangle is swept by rows parallel to its longest edge, ``row_gap`` voxels apart, and each row is sampled every ``spacing``
    voxels; the vertices are added. This gives about area / (row_gap * spacing * pitch^2) points, however thin the triangle is. With
    the longest edge as the base both base angles are acute, so every point lies within pitch * sqrt(row_gap^2 + spacing^2 / 4) of a
    sample (0.28 voxel at the defaults).
    """
    triangles = np.asarray(triangles, np.float64).reshape(-1, 3, 3)
    if not len(triangles):
        return
    yield triangles.reshape(-1, 3)
    edges = np.linalg.norm(triangles - np.roll(triangles, -1, axis=1), axis=2)
    base = edges.argmax(axis=1)
    ordered = np.take_along_axis(triangles, ((base[:, None] + np.arange(3)) % 3)[:, :, None], axis=1)
    (a, b, c) = (ordered[:, 0], ordered[:, 1], ordered[:, 2])
    length = edges[np.arange(len(base)), base]
    height = np.divide(np.linalg.norm(np.cross(b - a, c - a), axis=1), length, out=np.zeros_like(length), where=length > 0)
    rows = np.maximum(1, np.ceil(height / (0.25 * pitch))).astype(np.int64)
    row_tri = np.repeat(np.arange(len(rows)), rows + 1)
    first = np.cumsum(rows + 1) - (rows + 1)
    fraction = (np.arange(len(row_tri)) - first[row_tri]) / rows[row_tri]
    steps = np.maximum(1, np.ceil(length[row_tri] * (1.0 - fraction) / (0.25 * pitch))).astype(np.int64)
    ends = np.cumsum(steps + 1)
    start = 0
    while start < len(steps):
        stop = max(start + 1, int(np.searchsorted(ends, ends[start] - (steps[start] + 1) + max_points, side="right")))
        (tri, f) = (row_tri[start:stop], fraction[start:stop, None])
        left = a[tri] + f * (c[tri] - a[tri])
        right = b[tri] + f * (c[tri] - b[tri])
        n = steps[start:stop]
        first_step = 0
        count = n + 1
        if bounds is not None:
            # Clip each sample row to the grid before expanding it into
            # points. Keep a voxel of slack for rounding and parallel rows.
            low, high = bounds
            delta = right - left
            fixed = delta == 0
            scale = np.where(fixed, 1., delta)
            u = (low - pitch - left) / scale
            v = (high + pitch - left) / scale
            enter = np.where(fixed, 0., np.minimum(u, v)).max(axis=1)
            leave = np.where(fixed, 1., np.maximum(u, v)).min(axis=1)
            outside = (fixed & ((left < low - pitch) | (left > high + pitch))).any(axis=1)
            first_step = np.floor(np.clip(enter, 0., 1.) * n).astype(np.int64)
            last_step = np.ceil(np.clip(leave, 0., 1.) * n).astype(np.int64)
            count = np.where(outside | (enter > leave) | (enter > 1.) | (leave < 0.), 0, last_step - first_step + 1)
        row = np.repeat(np.arange(stop - start), count)
        # Preserve the original sample index and denominator, including at box edges.
        along = (np.arange(len(row)) - (np.cumsum(count) - count - first_step)[row]) / n[row]
        # Compute the direction once per row, before expanding the samples.
        points = np.take(right - left, row, axis=0)
        points *= along[:, None]
        points += np.take(left, row, axis=0)
        yield points
        start = stop


def _triangle_surface_samples(triangles, pitch):
    chunks = list(_triangle_surface_sample_chunks(triangles, pitch))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), np.float64)


def _distance_to(surface, pitch):
    """The distance of every voxel to the nearest one of `surface` (m, float32). It is computed one layer of the grid after another: the
    grids have up to 10^8 voxels, and several processes build theirs at the same time."""
    from scipy import ndimage

    nearest = ndimage.distance_transform_edt(~surface, sampling=pitch, return_distances=False, return_indices=True)
    distance = np.empty(surface.shape, np.float32)
    index = np.indices((1, *surface.shape[1:]), dtype=np.int32)[:, 0]
    for layer in range(len(surface)):
        step = (nearest[:, layer] - index).astype(np.float64)
        step[0] -= layer
        step *= pitch
        distance[layer] = np.sqrt(np.add.reduce(step * step, axis=0))
    return distance


def _interior(surface, low, pitch, sign_from):
    """Classify connected free voxels, collapsing runs of completely empty slices.

    Each such run is connected and every voxel in it can reach both end planes.
    Retaining one plane therefore preserves six-neighbour connectivity. Distances
    and the coarse-grid sign probes still use the original voxel coordinates.
    """
    from scipy import ndimage

    compact = surface
    maps = []
    for axis, n in enumerate(surface.shape):
        occupied = compact.any(axis=tuple(i for i in range(3) if i != axis))
        keep = occupied.copy()
        keep[0] = True
        keep[1:] |= occupied[:-1]
        if keep.sum() < .9 * n:
            compact = np.take(compact, np.flatnonzero(keep), axis=axis)
            maps.append(keep.cumsum() - 1)
        else:
            maps.append(np.arange(n))

    labels, count = ndimage.label(~compact)
    enclosed = np.ones(count + 1, dtype=bool)
    enclosed[0] = False
    if sign_from is None or sign_from._grid is None:
        enclosed[labels[0, 0, 0]] = False
    else:
        # Enumerate only the six faces. Every original boundary voxel can
        # influence the sign, even when its plane was collapsed above.
        for axis, n in enumerate(surface.shape):
            for face in (0, n - 1):
                coords = list(np.nonzero(~np.moveaxis(surface, axis, 0)[face]))
                if not len(coords[0]):
                    continue
                coords.insert(axis, np.full_like(coords[0], face))
                ids = labels[tuple(m[c] for m, c in zip(maps, coords))]
                test = enclosed[ids]
                if test.any():
                    index = np.column_stack(coords)[test]
                    free = sign_from._sign_is_outside(low + index * pitch)
                    enclosed[ids[test][free]] = False
    interior = enclosed[labels]
    for axis, indices in enumerate(maps):
        if len(indices) != interior.shape[axis]:
            interior = np.take(interior, indices, axis=axis)
    return interior


class SceneCollision:
    """A static triangle mesh that points can be tested against.

    Queries use the signed distance grid when one was built (build_grid, refine), else the closest triangle. A grid serves several
    frames: transformed() keeps it and maps the queries back into the frame it was built in.
    """

    _LOCAL_FACE_FLOOR = 2000

    def __init__(self, vertices, faces, device="cpu", info=None):
        self.vertices = np.asarray(vertices, np.float64)
        self.faces = np.asarray(faces, np.int64)
        self.device = device
        self.info = dict(info or {})
        self._tris = None
        self._normals = None
        self._aabb = None
        self._local_cache = None
        self._grid = None
        self._grid_low = None
        self._grid_pitch = None
        self._grid_tensor = None
        self._grid_cache = {}
        self._grid_unsigned = False
        self._grid_to_query = None
        self._grid_scale = 1.0
        self._fine = None
        self.canonical_margin = 0.0

    def __len__(self):
        return len(self.faces)

    @classmethod
    def for_episode(cls, stage3_dir, exclude_part_vertices=None, exclude_pids=None, device="cpu"):
        (vertices, faces, info) = scene_geometry(stage3_dir, exclude_part_vertices, exclude_pids)
        return cls(vertices, faces, device=device, info=info)

    def cropped(self, center, radius):
        """The faces with a vertex within `radius` of `center` (the grid is kept)."""
        center = np.asarray(center, float).reshape(3)
        near = np.linalg.norm(self.vertices - center, axis=1) <= float(radius)
        keep = near[self.faces].any(axis=1)
        if not keep.any():
            empty = SceneCollision(
                np.zeros((0, 3)),
                np.zeros((0, 3), np.int64),
                self.device,
                {**self.info, "cropped_faces": 0, "crop_radius_m": float(radius)},
            )
            if self._grid is not None:
                empty._adopt_grid(self, lambda points: points)
            return empty
        faces = self.faces[keep]
        used = np.unique(faces)
        remap = np.full(len(self.vertices), -1, np.int64)
        remap[used] = np.arange(len(used))
        cropped = SceneCollision(
            self.vertices[used],
            remap[faces],
            self.device,
            {**self.info, "cropped_faces": int(keep.sum()), "crop_radius_m": float(radius)},
        )
        if self._grid is not None:
            cropped._adopt_grid(self, lambda points: points)
        return cropped

    def transformed(self, transform, inverse=None, scale=1.0):
        """The same mesh in another frame. `inverse` maps points of that frame back to this one, so that a grid built here stays
        usable there; `scale` is the length scale of the mapping.
        """
        moved = SceneCollision(np.asarray(transform(self.vertices), np.float64), self.faces, self.device, self.info)
        if self._grid is not None and inverse is not None:
            moved._adopt_grid(self, inverse, scale)
        return moved

    def _adopt_grid(self, source, inverse, scale=1.0):
        self._grid = source._grid
        self._grid_low = source._grid_low
        self._grid_pitch = source._grid_pitch
        self._grid_unsigned = source._grid_unsigned
        # All rigid copies query the same read-only volume. Rebuilding the
        # source replaces its cache, leaving previous transforms intact.
        self._grid_tensor = None
        self._grid_cache = source._grid_cache
        self._fine = source._fine
        previous = source._grid_to_query
        self._grid_to_query = inverse if previous is None else lambda points: previous(inverse(points))
        self._grid_scale = source._grid_scale * float(scale)

    def to(self, device):
        moved = SceneCollision(self.vertices, self.faces, device, self.info)
        if self._grid is not None:
            moved._adopt_grid(self, lambda points: points)
        return moved

    def refine(self, center, radius, pitch=0.0012, cache_path=None):
        """Add a finer grid over a box of half-size `radius` around `center`; the coarse grid stays in use outside it.

        A part of 20 mm spans only a few voxels of a 4 mm grid, while the hand stays within a few decimetres of the grasp. The box may
        open into the inside of the object, so the coarse grid says which of its boundary voxels are free space.
        """
        center = np.asarray(center, float).reshape(3)
        bounds = (center - float(radius), center + float(radius))
        fine = SceneCollision(self.vertices, self.faces, self.device, self.info)
        fine.build_grid(pitch=pitch, pad=0.0, cache_path=cache_path, bounds=bounds, sign_from=self)
        if fine._grid is None:
            return self
        self._fine = fine
        self.info = dict(
            self.info,
            refined_pitch_m=float(pitch),
            refined_radius_m=float(radius),
            refined_megabytes=float(fine._grid.nbytes / 1000000.0),
        )
        return self

    def _sign_is_outside(self, points):
        """Whether the coarse grid calls each point free space."""
        import torch

        with torch.no_grad():
            value = self._grid_lookup(torch.as_tensor(np.asarray(points, np.float32)))
        return value.cpu().numpy() > 0.5 * (self._grid_pitch or 0.004)

    def build_grid(self, pitch=0.004, pad=0.06, cache_path=None, bounds=None, sign_from=None, solid_groups=None):
        """Precompute the signed distance on a grid, so that a query is one trilinear lookup, differentiable in the point.

        The triangles are rasterized by area-proportional samples, free space is the component of empty voxels connected to the grid
        boundary, and both distances are exact on the resulting occupancy. `solid_groups` [(vertices, faces)] fills each closed group on
        its own (the rest counts as surface). `bounds` limits the grid to a box; `cache_path` stores the result.
        """
        from scipy import ndimage

        if not len(self.faces):
            return self
        if cache_path is not None:
            cache_path = Path(cache_path)
            if cache_path.exists():
                with np.load(cache_path) as saved:
                    if (
                        float(saved["pitch"]) == float(pitch)
                        and int(saved["faces"]) == len(self.faces)
                        and (int(saved.get("version", 0)) == _GRID_VERSION)
                    ):
                        self._grid = saved["field"]
                        self._grid_low = saved["low"]
                        self._grid_pitch = float(saved["pitch"])
                        self._grid_unsigned = False
                        self._grid_tensor = None
                        self._grid_cache = {}
                        self.info = dict(
                            self.info,
                            grid_shape=list(self._grid.shape),
                            grid_pitch_m=float(pitch),
                            grid_cached=True,
                            grid_megabytes=float(self._grid.nbytes / 1000000.0),
                        )
                        return self
        if bounds is None:
            low = self.vertices.min(axis=0) - pad
            high = self.vertices.max(axis=0) + pad
        else:
            low = np.asarray(bounds[0], float).reshape(3) - pad
            high = np.asarray(bounds[1], float).reshape(3) + pad
        shape = np.ceil((high - low) / pitch).astype(int) + 1
        triangles = self.vertices[self.faces]
        if bounds is not None:
            # every triangle that reaches the grid: its last layer may lie up to one voxel beyond the box, and a surface missing there
            # would connect the inside of the object with free space
            last = np.maximum(high, low + pitch * (shape - 1))
            near = np.all((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= last), axis=1)
            triangles = triangles[near]
            if not len(triangles):
                return self
        surface = np.zeros(shape, bool)
        clip = (low, low + pitch * (shape - 1)) if bounds is not None else None
        for samples in _triangle_surface_sample_chunks(triangles, pitch, bounds=clip):
            voxel = ((samples - low) / pitch).round().astype(int)
            voxel = voxel[np.all((voxel >= 0) & (voxel < shape), axis=1)]
            surface[voxel[:, 0], voxel[:, 1], voxel[:, 2]] = True
        if solid_groups is None:
            interior = _interior(surface, low, pitch, sign_from)
        else:
            interior = np.zeros(shape, bool)
            classified = 0
            for group_vertices, group_faces in solid_groups:
                group_vertices = np.asarray(group_vertices, np.float64)
                group_faces = np.asarray(group_faces, np.int64)
                if not len(group_faces):
                    continue
                group_triangles = group_vertices[group_faces]
                near = np.all(
                    (group_triangles.max(axis=1) >= low) & (group_triangles.min(axis=1) <= low + pitch * (shape - 1)), axis=1
                )
                group_triangles = group_triangles[near]
                if not len(group_triangles):
                    continue
                group_samples = _triangle_surface_samples(group_triangles, pitch)
                group_voxel = np.rint((group_samples - low) / pitch).astype(np.int64)
                inside = np.all((group_voxel >= 0) & (group_voxel < shape), axis=1)
                group_voxel = group_voxel[inside]
                if not len(group_voxel):
                    continue
                lo = np.maximum(group_voxel.min(axis=0) - 1, 0)
                hi = np.minimum(group_voxel.max(axis=0) + 2, shape)
                local_shape = hi - lo
                local_surface = np.zeros(local_shape, bool)
                local_voxel = group_voxel - lo
                local_surface[tuple(local_voxel.T)] = True
                (labels, _count) = ndimage.label(~local_surface)
                boundary = np.zeros(local_shape, bool)
                boundary[[0, -1], :, :] = True
                boundary[:, [0, -1], :] = True
                boundary[:, :, [0, -1]] = True
                outside_labels = set(np.unique(labels[boundary]).tolist()) - {0}
                local_interior = ~local_surface & ~np.isin(labels, list(outside_labels))
                if local_interior.any():
                    slices = tuple((slice(int(a), int(b)) for (a, b) in zip(lo, hi)))
                    interior[slices] |= local_interior
                classified += 1
            interior &= ~surface
            self.info["solid_sign_groups"] = int(classified)
            self.info["solid_sign_policy"] = "per_scene_node_union"
        field = None
        if str(self.device).startswith("cuda"):
            from fulldexart.scene.grid_distance import distance_to

            field = distance_to(surface, pitch, self.device)
        if field is None:
            field = _distance_to(surface, pitch)
        np.negative(field, out=field, where=interior)
        self._grid = field
        self._grid_unsigned = False
        self._grid_low = low.astype(np.float64)
        self._grid_pitch = float(pitch)
        self._grid_tensor = None
        self._grid_cache = {}
        self.info = dict(
            self.info,
            grid_shape=list(map(int, shape)),
            grid_cached=False,
            grid_pitch_m=float(pitch),
            grid_megabytes=float(field.nbytes / 1000000.0),
            grid_max_overestimate_mm=500.0 * float(pitch) * 1.7320508075688772,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            written = cache_path.with_name(f".{cache_path.stem}.{os.getpid()}.npz")
            np.savez_compressed(
                written,
                field=self._grid,
                low=self._grid_low,
                pitch=np.float64(pitch),
                faces=np.int64(len(self.faces)),
                version=np.int64(_GRID_VERSION),
            )
            os.replace(written, cache_path)
        return self

    def _grid_lookup(self, points):
        """Trilinear sample of the grid (the finer box where it covers the point)."""
        import torch

        fine = getattr(self, "_fine", None)
        if fine is not None:
            coarse = self._sample_grid(points)
            query = points if self._grid_to_query is None else self._grid_to_query(points)
            low, shape = fine._grid_bounds(query)
            high = low + fine._grid_pitch * (shape - 1.0)
            inset = 1.5 * fine._grid_pitch
            covered = ((query > low + inset) & (query < high - inset)).all(dim=-1)
            return torch.where(covered, fine._sample_grid(query) * self._grid_scale, coarse)
        return self._sample_grid(points)

    def _grid_bounds(self, points):
        """Keep the grid origin and shape on-device for repeated collision queries."""
        import torch

        key = (points.device, points.dtype, tuple(self._grid_low), self._grid.shape)
        if getattr(self, "_bounds_key", None) != key:
            self._bounds_values = tuple(torch.as_tensor(x, dtype=points.dtype, device=points.device)
                                        for x in (self._grid_low, self._grid.shape))
            self._bounds_key = key
        return self._bounds_values

    def _sample_grid(self, points):
        import torch

        if self._grid is None and (not len(self.faces)):
            return torch.full((points.reshape(-1, 3).shape[0],), 1000.0, dtype=points.dtype, device=points.device)
        if self._grid_to_query is not None:
            points = self._grid_to_query(points)
        if points.device not in self._grid_cache:
            self._grid_cache[points.device] = torch.as_tensor(
                self._grid, dtype=torch.float32, device=points.device
            )[None, None]
        self._grid_tensor = self._grid_cache[points.device]
        if points.dtype != torch.float32:
            points = points.float()
        low, shape = self._grid_bounds(points)
        voxel = (points - low) / self._grid_pitch
        normalised = 2.0 * voxel / (shape - 1.0) - 1.0
        sample = torch.nn.functional.grid_sample(
            self._grid_tensor,
            normalised.flip(-1).reshape(1, 1, 1, -1, 3),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sample.reshape(-1).to(points.dtype) * self._grid_scale

    def _prepared(self):
        from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as psdf

        if self._tris is None:
            (self._tris, self._normals) = psdf.mesh_tris(self.vertices.astype(np.float32), self.faces, self.device)
        return (self._tris, self._normals)

    def signed_distance(self, points):
        """Signed distance of each point to the mesh, negative inside the object."""
        import torch

        if not len(self.faces):
            return torch.full((len(points),), 1000.0, device=points.device)
        if self._grid is not None:
            return self._grid_lookup(points)
        from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as psdf

        (tris, normals) = self._prepared()
        (_closest, _normal, signed) = psdf.nearest_surface_mesh_closed(points, tris, normals)
        return signed

    def _bounds(self, device, dtype):
        import torch

        if self._aabb is None or self._aabb[0].device != device:
            low = torch.as_tensor(self.vertices.min(axis=0), dtype=dtype, device=device)
            high = torch.as_tensor(self.vertices.max(axis=0), dtype=dtype, device=device)
            self._aabb = (low, high)
        return self._aabb

    def penetration(self, points, margin=0.0):
        """How far each point is inside the mesh enlarged by `margin`, zero when clear.

        Without a grid, only the points within `margin` of the mesh's bounding box are tested against the triangles.
        """
        import torch

        depth = torch.zeros(len(points), device=points.device, dtype=points.dtype)
        if not len(self.faces) or not len(points):
            return depth
        if self._grid is not None:
            return torch.clamp(float(margin) - self._grid_lookup(points), min=0.0)
        (low, high) = self._bounds(points.device, points.dtype)
        outside = (low - points).clamp(min=0) + (points - high).clamp(min=0)
        candidate = torch.where(outside.norm(dim=-1) <= float(margin))[0]
        if not len(candidate):
            return depth
        query = points[candidate]
        if self._grid is not None:
            field = self._grid_lookup(query)
        else:
            field = self._local(query, margin).signed_distance(query)
        near = torch.clamp(float(margin) - field, min=0.0)
        return depth.index_copy(0, candidate, near.to(depth.dtype))

    def _local(self, points, margin):
        """The mesh restricted to the faces whose bounding box reaches the points' bounding box (enlarged by `margin`)."""
        import torch

        if len(self.faces) <= self._LOCAL_FACE_FLOOR:
            return self
        with torch.no_grad():
            low = points.min(dim=0).values - float(margin)
            high = points.max(dim=0).values + float(margin)
        key = (tuple(np.round(low.detach().cpu().numpy(), 3)), tuple(np.round(high.detach().cpu().numpy(), 3)))
        if self._local_cache is not None and self._local_cache[0] == key:
            return self._local_cache[1]
        corners = self.vertices[self.faces]
        face_low = corners.min(axis=1)
        face_high = corners.max(axis=1)
        low_np = low.detach().cpu().numpy()
        high_np = high.detach().cpu().numpy()
        keep = np.all((face_high >= low_np) & (face_low <= high_np), axis=1)
        if not keep.any():
            local = SceneCollision(np.zeros((0, 3)), np.zeros((0, 3), np.int64), self.device, self.info)
        else:
            faces = self.faces[keep]
            used = np.unique(faces)
            remap = np.full(len(self.vertices), -1, np.int64)
            remap[used] = np.arange(len(used))
            local = SceneCollision(self.vertices[used], remap[faces], self.device, self.info)
        self._local_cache = (key, local)
        return local

    def loss(self, points, weight, margin=0.0):
        return float(weight) * self.penetration(points, margin).pow(2).sum()

    def report(self, points, margin=0.0):
        """The penetration of the points in millimetres: how many collide, the largest and the mean depth."""
        import torch

        with torch.no_grad():
            depth = self.penetration(points, margin)
            violating = int((depth > 0).sum())
            return {
                "colliding_vertices": violating,
                "max_penetration_mm": 1000.0 * float(depth.max()) if len(depth) else 0.0,
                "mean_penetration_mm": 1000.0 * float(depth[depth > 0].mean()) if violating else 0.0,
                "collision_faces": int(len(self.faces)),
                "margin_mm": 1000.0 * float(margin),
            }


def interaction_field(stage3_dir, center, device="cpu") -> SceneCollision:
    """The distance field of an episode's whole object for a grasp near `center`: 4 mm voxels, 1.5 mm within 18 cm of it. Both grids are kept
    in stage3/collision_cache."""
    cache = Path(stage3_dir) / "collision_cache"
    key = "_".join(f"{value:+.3f}" for value in center)
    field = SceneCollision.for_episode(stage3_dir, device=device).build_grid(
        pitch=0.004, pad=0.06, cache_path=cache / "whole_object_signed_4mm.npz"
    )
    field.refine(center, radius=0.18, pitch=0.0015, cache_path=cache / f"interaction_{key}_signed_1p5mm.npz")
    return field.to(device)
