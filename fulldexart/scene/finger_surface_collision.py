"""Penetration between the fingers of a hand.

Each finger's surface is closed with caps where it is cut from the palm, for the inside test only: a point counts when it is
inside another finger and goes through its skin. The test samples the surfaces.
"""

import numpy as np
import torch
from fulldexart.grasp_synthesis.grasp_taxonomy.primitive_sdf import nearest_surface_mesh, mesh_winding_inside


def boundary_loops(faces):
    """The closed vertex loops along the open edges of a surface."""
    edges = {}
    for face in np.asarray(faces, int):
        for a, b in zip(face, np.roll(face, -1)):
            edges.setdefault(tuple(sorted((int(a), int(b)))), []).append((int(a), int(b)))
    if any((len(v) > 2 for v in edges.values())):
        raise ValueError("an edge of the finger surface has more than two faces")
    boundary = [v[0] for v in edges.values() if len(v) == 1]
    following = {a: b for (a, b) in boundary}
    if len(following) != len(boundary) or len(set(following.values())) != len(boundary):
        raise ValueError("the boundary of the finger surface branches")
    loops = []
    while following:
        start = next(iter(following))
        loop = [start]
        at = following.pop(start)
        while at != start:
            loop.append(at)
            if at not in following:
                raise ValueError("the boundary of the finger surface is open")
            at = following.pop(at)
        loops.append(loop)
    return loops


class FingerSurfaceCollision:
    """The fingers of a hand mesh: `labels` names the finger of each vertex (Thumb, Index, Mid, Ring, Pinky)."""

    def __init__(self, faces, labels, device="cpu"):
        faces = np.asarray(faces, int)
        labels = np.asarray(labels)
        self.parts = {}
        for name in ("Thumb", "Index", "Mid", "Ring", "Pinky"):
            selected = faces[np.all(labels[faces] == name, axis=1)]
            if not len(selected):
                continue
            self.parts[name] = (
                torch.as_tensor(selected, device=device),
                [torch.as_tensor(loop, device=device) for loop in boundary_loops(selected)],
            )
        self.bary = torch.tensor(
            [
                [0.6666666666666666, 0.16666666666666666, 0.16666666666666666],
                [0.16666666666666666, 0.6666666666666666, 0.16666666666666666],
                [0.16666666666666666, 0.16666666666666666, 0.6666666666666666],
            ],
            device=device,
        )

    def surfaces(self, vertices):
        """Per finger: sample points of its skin, its triangles with the caps last, their normals, and the number of skin triangles."""
        local = vertices - vertices.mean(0, keepdim=True)
        result = {}
        for name, (faces, loops) in self.parts.items():
            skin = local[faces]
            caps = []
            for loop in loops:
                ring = local[loop]
                center = ring.mean(0).expand_as(ring)
                caps.append(torch.stack([ring.roll(-1, 0), ring, center], dim=1))
            tris = torch.cat([skin, *caps]) if caps else skin
            normals = torch.linalg.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            samples = torch.cat([local[faces.unique()], torch.einsum("sv,fvc->fsc", self.bary, skin).reshape(-1, 3)])
            result[name] = (samples, tris, normals, len(skin))
        return result

    def depths(self, vertices):
        """How deep the samples of each finger are in the others."""
        surfaces = self.surfaces(vertices)
        result = {}
        for name, (points, _, _, _) in surfaces.items():
            for other, (_, tris, normals, nskin) in surfaces.items():
                if name == other:
                    continue
                with torch.no_grad():
                    low = tris.amin((0, 1))
                    high = tris.amax((0, 1))
                    selected = ((points >= low) & (points <= high)).all(-1)
                    ids = torch.nonzero(selected).flatten()
                    if not len(ids):
                        continue
                    inside = mesh_winding_inside(points[ids], tris)
                    ids = ids[inside]
                if not len(ids):
                    continue
                (q, _, _, face) = nearest_surface_mesh(points[ids], tris, normals, chunk=256, return_face_indices=True)
                actual_skin = face < nskin
                depth = (points[ids] - q).norm(dim=-1) * actual_skin
                result[name + "->" + other] = depth
        return result

    def loss(self, vertices):
        """The penalty on the depths."""
        depths = self.depths(vertices)
        return (
            torch.stack([d.square().max() + d.square().mean() for d in depths.values()]).sum() if depths else vertices.sum() * 0.0
        )

    def report(self, vertices):
        """The deepest penetration between fingers (mm)."""
        with torch.no_grad():
            depths = self.depths(vertices)
            pairs = {k: float(v.max() * 1000) for (k, v) in depths.items()}
            return dict(
                finger_penetration_max_mm=max(pairs.values(), default=0.0),
                finger_penetration_samples=sum((int((d > 0.0001).sum()) for d in depths.values())),
                finger_penetration_by_pair_mm=pairs,
            )
