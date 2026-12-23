"""Penetration between the fingers of a hand.

Each finger's surface is closed with caps where it is cut from the palm, for the inside test only: a point counts when it is
inside another finger and goes through its skin. The test samples the surfaces.
"""

import numpy as np
import torch
from fulldexart.grasp_synthesis.winding import finger_winding
from fulldexart.grasp_synthesis.grasp_taxonomy.primitive_sdf import closest_mesh_points, mesh_winding_inside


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
        self.skin_ids = {name: faces.unique() for name, (faces, _) in self.parts.items()}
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
            samples = torch.cat([local[self.skin_ids[name]], torch.einsum("sv,fvc->fsc", self.bary, skin).reshape(-1, 3)])
            result[name] = (samples, tris, normals, len(skin))
        return result

    @staticmethod
    @torch.no_grad()
    def _inside_pairs(surfaces):
        # Query each closed mesh once for all four opposing fingers. Winding
        # reductions run over triangles only, independently for each point.
        hits = {}
        for other, (_, tris, _, _) in surfaces.items():
            sources = [(name, s[0]) for name, s in surfaces.items() if name != other]
            if not sources:
                continue
            points = torch.cat([p for _, p in sources])
            lo, hi = tris.amin((0, 1)), tris.amax((0, 1))
            ids = torch.nonzero(((points >= lo) & (points <= hi)).all(-1)).flatten()
            if not len(ids):
                continue
            inside = mesh_winding_inside(points[ids], tris)
            selected = ids[inside]
            if not len(selected):
                continue
            # One small transfer for all split boundaries on this mesh.
            ends = np.cumsum([len(p) for _, p in sources])
            cuts = torch.searchsorted(selected, selected.new_tensor(ends[:-1])).tolist()
            for (name, _), start, a, b in zip(sources, [0, *ends[:-1]], [0, *cuts], [*cuts, len(selected)]):
                if a != b:
                    hits[name, other] = selected[a:b] - int(start)
        return hits

    def depths(self, vertices, *, mask_graph=None):
        """How deep the samples of each finger are in the others."""
        hits = None
        if mask_graph is not None:
            hits = self.replay_hits(vertices.detach(), mask_graph)
            if not hits:
                return {}
        surfaces = self.surfaces(vertices)
        if hits is None:
            hits = self._inside_pairs(surfaces)
        result = {}
        # Keep the original pair order for distance gradients and loss sums.
        for name, (points, _, _, _) in surfaces.items():
            for other, (_, tris, _, nskin) in surfaces.items():
                ids = hits.get((name, other))
                if ids is None:
                    continue
                ids = torch.as_tensor(ids, device=vertices.device)
                q, face = closest_mesh_points(points[ids].float(), tris, chunk=256)
                actual_skin = face < nskin
                depth = (points[ids] - q).norm(dim=-1) * actual_skin
                result[name + "->" + other] = depth
        return result

    def loss(self, vertices, *, depths=None):
        """The penalty on the depths."""
        depths = self.depths(vertices) if depths is None else depths
        return (
            torch.stack([d.square().max() + d.square().mean() for d in depths.values()]).sum() if depths else vertices.sum() * 0.0
        )

    def report(self, vertices, *, depths=None):
        """The deepest penetration between fingers (mm)."""
        with torch.no_grad():
            depths = self.depths(vertices) if depths is None else depths
            pairs = {k: float(v.max() * 1000) for (k, v) in depths.items()}
            return dict(
                finger_penetration_max_mm=max(pairs.values(), default=0.0),
                finger_penetration_samples=sum((int((d > 0.0001).sum()) for d in depths.values())),
                finger_penetration_by_pair_mm=pairs,
            )

    @torch.no_grad()
    def contact_mask(self, vertices, capacity=1536):
        """Fixed-size winding queries for CUDA replay. Report overflow for an exact retry.

        Rows follow destination fingers, columns are concatenated source samples.
        Sorting the candidate indices keeps the original order. The sentinel column
        absorbs unused slots, including when a bounding box is entirely empty.
        """
        surfaces = self.surfaces(vertices)
        flags, overflow = [], []
        for other, (_, tris, _, _) in surfaces.items():
            points = torch.cat([s[0] for name, s in surfaces.items() if name != other])
            lo, hi = tris.amin((0, 1)), tris.amax((0, 1))
            mask = ((points >= lo) & (points <= hi)).all(-1)
            n = len(points)
            ids = torch.where(mask, torch.arange(n, device=vertices.device), n)
            ids = ids.sort().values[:capacity]
            selected = points[ids.clamp_max(n - 1)]
            fast = finger_winding(selected, tris)
            if fast is None:
                inside = mesh_winding_inside(selected, tris)
            else:
                inside, uncertain = fast
                # Use the same unrestricted Torch retry as a capacity overflow.
                overflow.append((uncertain & (ids < n)).any())
            row = mask.new_zeros(n + 1)
            row.scatter_(0, ids, inside & (ids < n))
            flags.append(row[:-1])
            overflow.append(mask.sum() > capacity)
        return torch.cat([torch.stack(overflow).any().view(1), *flags])

    @torch.no_grad()
    def replay_hits(self, vertices, graph):
        """One host transfer for all variable-length contact lists."""
        flags = graph(vertices).cpu().numpy()
        if flags[0]:
            return {k: v.cpu().numpy() for k, v in self._inside_pairs(self.surfaces(vertices)).items()}
        hits = {}
        offset = 1
        for other in self.parts:
            for name, (faces, _) in self.parts.items():
                if name == other:
                    continue
                end = offset + len(self.skin_ids[name]) + len(faces) * len(self.bary)
                ids = np.flatnonzero(flags[offset:end])
                if len(ids):
                    hits[name, other] = ids
                offset = end
        return hits
