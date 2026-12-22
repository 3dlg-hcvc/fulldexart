"""Rigid objects as signed distance fields for the contact solver: query(x) gives the distance (positive outside)
and its gradient at points x. Exact shapes (Plane, Sphere, Capsule, RoundedBox), a sampled grid (GridSDF) and a triangle mesh
(MeshSDF, Open3D). The gradient belongs to the returned distance, so the solver's energy and forces agree.
"""

import numpy as np
import torch
import trimesh


def _unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-300)


def _t(a, like):
    return torch.as_tensor(np.asarray(a, float), dtype=like.dtype, device=like.device)


class Plane:
    """A half space."""

    def __init__(self, point, normal):
        self.point = np.asarray(point, float)
        self.normal = _unit(np.asarray(normal, float))

    def query(self, x):
        d = (np.asarray(x) - self.point) @ self.normal
        return (d, np.broadcast_to(self.normal, (len(d), 3)).copy())

    def query_t(self, x):
        n = _t(self.normal, x)
        return ((x - _t(self.point, x)) @ n, n.expand(len(x), 3))

    def mesh(self, half=0.02, center=None):
        c = self.point if center is None else center - (center - self.point) @ self.normal * self.normal
        t1 = _unit(np.cross(self.normal, [1.0, 0, 0] if abs(self.normal[0]) < 0.9 else [0, 1.0, 0]))
        t2 = np.cross(self.normal, t1)
        v = np.array([c + half * (a * t1 + b * t2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        return (v, np.array([[0, 1, 2], [0, 2, 3]]))


class Sphere:
    """A sphere."""

    def __init__(self, center, radius):
        self.center = np.asarray(center, float)
        self.radius = float(radius)

    def query(self, x):
        r = np.asarray(x) - self.center
        nr = np.linalg.norm(r, axis=1)
        return (nr - self.radius, r / np.maximum(nr, 1e-300)[:, None])

    def query_t(self, x):
        r = x - _t(self.center, x)
        nr = torch.linalg.norm(r, dim=1)
        return (nr - self.radius, r / torch.clamp(nr, min=1e-300)[:, None])

    def mesh(self, subdivisions=4):
        m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=self.radius)
        return (m.vertices + self.center, m.faces)


class Capsule:
    """A capsule: the segment a-b swept by a sphere."""

    def __init__(self, a, b, radius):
        self.a, self.b = (np.asarray(a, float), np.asarray(b, float))
        self.radius = float(radius)

    def query(self, x):
        x = np.asarray(x)
        ab = self.b - self.a
        s = np.clip((x - self.a) @ ab / (ab @ ab), 0.0, 1.0)
        r = x - (self.a + s[:, None] * ab)
        nr = np.linalg.norm(r, axis=1)
        return (nr - self.radius, r / np.maximum(nr, 1e-300)[:, None])

    def query_t(self, x):
        a, ab = (_t(self.a, x), _t(self.b - self.a, x))
        s = torch.clamp((x - a) @ ab / float(ab @ ab), 0.0, 1.0)
        r = x - (a + s[:, None] * ab)
        nr = torch.linalg.norm(r, dim=1)
        return (nr - self.radius, r / torch.clamp(nr, min=1e-300)[:, None])

    def mesh(self, sections=48):
        h = float(np.linalg.norm(self.b - self.a))
        m = trimesh.creation.capsule(height=h, radius=self.radius, count=[sections, sections])
        z = _unit(self.b - self.a)
        T = trimesh.geometry.align_vectors([0, 0, 1], z)
        v = m.vertices @ T[:3, :3].T + 0.5 * (self.a + self.b)
        return (v, m.faces)


class RoundedBox:
    """A box with rounded edges."""

    def __init__(self, center, half, R=None, round_r=0.0):
        self.center = np.asarray(center, float)
        self.half = np.asarray(half, float)
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.round_r = float(round_r)

    def query(self, x):
        p = (np.asarray(x) - self.center) @ self.R
        inner = self.half - self.round_r
        q = np.abs(p) - inner
        outside = np.maximum(q, 0.0)
        no = np.linalg.norm(outside, axis=1)
        inside = np.minimum(q.max(1), 0.0)
        d = no + inside - self.round_r
        g = np.where(no[:, None] > 0, outside / np.maximum(no, 1e-300)[:, None], 0.0)
        k = q.argmax(1)
        face = np.zeros_like(p)
        face[np.arange(len(p)), k] = 1.0
        g = np.where((no > 0)[:, None], g, face) * np.sign(np.where(p == 0, 1.0, p))
        return (d, _unit(g @ self.R.T))

    def query_t(self, x):
        R = _t(self.R, x)
        p = (x - _t(self.center, x)) @ R
        q = torch.abs(p) - _t(self.half - self.round_r, x)
        outside = torch.clamp(q, min=0.0)
        no = torch.linalg.norm(outside, dim=1)
        d = no + torch.clamp(q.max(1).values, max=0.0) - self.round_r
        g = torch.where(no[:, None] > 0, outside / torch.clamp(no, min=1e-300)[:, None], 0.0)
        face = torch.nn.functional.one_hot(q.argmax(1), 3).to(x.dtype)
        g = torch.where((no > 0)[:, None], g, face) * torch.sign(torch.where(p == 0, torch.ones_like(p), p))
        g = g @ R.T
        return (d, g / torch.clamp(torch.linalg.norm(g, dim=1, keepdim=True), min=1e-300))

    def mesh(self):
        m = trimesh.creation.box(extents=2 * self.half)
        return (m.vertices @ self.R.T + self.center, m.faces)


class GridSDF:
    """A signed distance sampled on a regular grid: trilinear interpolation, with its exact gradient."""

    def __init__(self, origin, spacing, values, mesh=None):
        self.origin = np.asarray(origin, float)
        self.spacing = float(spacing)
        self.values = np.asarray(values, float)
        self._mesh = mesh

    @classmethod
    def from_mesh(cls, vertices, faces, spacing=0.0001, pad=0.003, bounds=None, nsamples=1):
        """A triangle mesh's signed distance on a grid over its bounds, grown by pad (Open3D when available)."""
        vertices = np.asarray(vertices, float)
        faces = np.asarray(faces)
        lo, hi = (vertices.min(0), vertices.max(0)) if bounds is None else np.asarray(bounds, float)
        lo, hi = (lo - pad, hi + pad)
        n = np.ceil((hi - lo) / spacing).astype(int) + 1
        g = np.stack(np.meshgrid(*[lo[i] + spacing * np.arange(n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
        try:
            import open3d as o3d

            c = 0.5 * (lo + hi)
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.core.Tensor((vertices - c).astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
            sd = (
                scene.compute_signed_distance(o3d.core.Tensor((g - c).astype(np.float32)), nsamples=nsamples)
                .numpy()
                .astype(float)
            )
        except ImportError:
            m = trimesh.Trimesh(vertices, faces, process=False)
            _, dist, _ = trimesh.proximity.closest_point(m, g)
            sd = np.where(m.contains(g), -dist, dist)
        return cls(lo, spacing, sd.reshape(n), mesh=(vertices, faces))

    def query(self, x):
        x = np.asarray(x)
        u = (x - self.origin) / self.spacing
        shape = np.array(self.values.shape)
        i0 = np.clip(np.floor(u).astype(int), 0, shape - 2)
        t = np.clip(u - i0, 0.0, 1.0)
        V = self.values
        c = np.empty((len(x), 2, 2, 2))
        for a in (0, 1):
            for b in (0, 1):
                for cc in (0, 1):
                    c[:, a, b, cc] = V[i0[:, 0] + a, i0[:, 1] + b, i0[:, 2] + cc]
        tx, ty, tz = (t[:, 0], t[:, 1], t[:, 2])
        c00 = c[:, 0, 0, 0] * (1 - tx) + c[:, 1, 0, 0] * tx
        c01 = c[:, 0, 0, 1] * (1 - tx) + c[:, 1, 0, 1] * tx
        c10 = c[:, 0, 1, 0] * (1 - tx) + c[:, 1, 1, 0] * tx
        c11 = c[:, 0, 1, 1] * (1 - tx) + c[:, 1, 1, 1] * tx
        c0 = c00 * (1 - ty) + c10 * ty
        c1 = c01 * (1 - ty) + c11 * ty
        d = c0 * (1 - tz) + c1 * tz
        gx = (
            (c[:, 1, 0, 0] - c[:, 0, 0, 0]) * (1 - ty) * (1 - tz)
            + (c[:, 1, 1, 0] - c[:, 0, 1, 0]) * ty * (1 - tz)
            + (c[:, 1, 0, 1] - c[:, 0, 0, 1]) * (1 - ty) * tz
            + (c[:, 1, 1, 1] - c[:, 0, 1, 1]) * ty * tz
        )
        gy = (c10 - c00) * (1 - tz) + (c11 - c01) * tz
        gz = c1 - c0
        g = np.stack([gx, gy, gz], 1) / self.spacing
        return (d, g)

    def distance_t(self, x):
        """Distance with respect to position, without constructing explicit normals."""
        return self.query_t(x, distance_only=True)[0]

    def query_t(self, x, *, distance_only=False):
        key = (x.device, x.dtype)
        if getattr(self, '_tv', (None,))[0] != key:
            self._tv = (
                key,
                torch.as_tensor(self.values, dtype=x.dtype, device=x.device),
                torch.as_tensor(np.asarray(self.origin, float), dtype=x.dtype, device=x.device),
                torch.as_tensor(self.values.shape, device=x.device),
            )
        V, origin_t, shape = (self._tv[1], self._tv[2], self._tv[3])
        u = (x - origin_t) / self.spacing
        if distance_only and x.is_cuda:
            from .grid_interpolation import distance
            result = distance(u, V)
            if result is not None:
                return result, None
        i0 = torch.minimum(torch.clamp(torch.floor(u).long(), min=0), shape - 2)
        t = torch.clamp(u - i0, 0.0, 1.0)
        i, j, k = (i0[:, 0], i0[:, 1], i0[:, 2])
        c = [[[V[i + a, j + b, k + cc] for cc in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        tx, ty, tz = (t[:, 0], t[:, 1], t[:, 2])
        c00 = c[0][0][0] * (1 - tx) + c[1][0][0] * tx
        c01 = c[0][0][1] * (1 - tx) + c[1][0][1] * tx
        c10 = c[0][1][0] * (1 - tx) + c[1][1][0] * tx
        c11 = c[0][1][1] * (1 - tx) + c[1][1][1] * tx
        c0 = c00 * (1 - ty) + c10 * ty
        c1 = c01 * (1 - ty) + c11 * ty
        d = c0 * (1 - tz) + c1 * tz
        if distance_only:
            return d, None
        gx = (
            (c[1][0][0] - c[0][0][0]) * (1 - ty) * (1 - tz)
            + (c[1][1][0] - c[0][1][0]) * ty * (1 - tz)
            + (c[1][0][1] - c[0][0][1]) * (1 - ty) * tz
            + (c[1][1][1] - c[0][1][1]) * ty * tz
        )
        gy = (c10 - c00) * (1 - tz) + (c11 - c01) * tz
        gz = c1 - c0
        return (d, torch.stack([gx, gy, gz], 1) / self.spacing)

    def mesh(self):
        return self._mesh


class MeshSDF:
    """A triangle mesh's signed distance, exact closest points and the sign by rays (Open3D)."""

    def __init__(self, vertices, faces, nsamples=7):
        import open3d as o3d

        self.vertices = np.asarray(vertices, float)
        self.faces = np.asarray(faces)
        self.c = 0.5 * (self.vertices.min(0) + self.vertices.max(0))
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor((self.vertices - self.c).astype(np.float32)), o3d.core.Tensor(self.faces.astype(np.uint32))
        )
        self.nsamples = nsamples
        self._o3d = o3d

    def query(self, x):
        o3d = self._o3d
        q = o3d.core.Tensor((np.asarray(x, float) - self.c).astype(np.float32))
        d = self.scene.compute_signed_distance(q, nsamples=self.nsamples).numpy().astype(float)
        cp = self.scene.compute_closest_points(q)
        c = cp['points'].numpy().astype(float) + self.c
        nf = cp['primitive_normals'].numpy().astype(float)
        r = np.asarray(x, float) - c
        g = np.where(
            np.abs(d)[:, None] > 1e-06,
            r / np.where(np.abs(d) > 1e-06, d, 1.0)[:, None],
            nf * np.sign(np.sum(nf * r, 1, keepdims=True) * d[:, None] + 1e-30),
        )
        return (d, _unit(g))

    def query_t(self, x):
        d, g = self.query(x.detach().cpu().numpy())
        return (torch.as_tensor(d, dtype=x.dtype, device=x.device), torch.as_tensor(g, dtype=x.dtype, device=x.device))

    def mesh(self):
        return (self.vertices, self.faces)
