"""Small, connected contact neighborhoods; annotations remain unchanged.

Distances are metres. Mesh-edge geodesics avoid jumping between nearby fingers.
Coverage is a geometric support proxy, not a force-closure certificate.
"""
import heapq
import numpy as np

DEFAULTS = dict(radius_m=0.004, gap_m=0.0015, coverage_min=0.5,
                patch_weight=64., opposition_weight=8., opposition_cos_min=0.3,
                gate_enabled=True, material_sliding_m=0.002)


def neighborhoods(vertices, faces, groups, radius_m=0.004):
    vertices, faces = np.asarray(vertices), np.asarray(faces, int)
    adjacency = [[] for _ in vertices]
    for a, b in np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                                faces[:, [2, 0]]]), axis=1), axis=0):
        length = float(np.linalg.norm(vertices[a] - vertices[b]))
        adjacency[a].append((int(b), length)); adjacency[b].append((int(a), length))
    result = []
    for group in groups:
        seeds = np.unique(faces[np.asarray(group, int)])
        distance = np.full(len(vertices), np.inf); distance[seeds] = 0.
        queue = [(0., int(v)) for v in seeds]; heapq.heapify(queue)
        while queue:
            d, a = heapq.heappop(queue)
            if d != distance[a]: continue
            for b, length in adjacency[a]:
                nd = d + length
                if nd <= radius_m and nd < distance[b]:
                    distance[b] = nd; heapq.heappush(queue, (nd, b))
        result.append(np.flatnonzero(np.all(distance[faces] <= radius_m, axis=1)))
    return result


class ContactPatches:
    def __init__(self, vertices, faces, groups, device, policy):
        import torch
        self.policy = {**DEFAULTS, **policy}
        self.faces = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=device)
        self.groups = [torch.as_tensor(g, dtype=torch.long, device=device) for g in
                       neighborhoods(vertices.detach().cpu().numpy(), faces, groups,
                                     self.policy['radius_m'])]
        # Three interior samples per triangle catch support missed by vertices.
        self.bary = torch.tensor([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6],
                                  [1/6, 1/6, 2/3]], device=device)
        self.weights = []
        for group in self.groups:
            tri = vertices[self.faces[group]]
            area = torch.linalg.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]).norm(dim=-1)
            self.weights.append((area / area.sum().clamp(min=1e-12)).detach())

    def evaluate(self, vertices, target_triangles, target_normals, opposition,
                 *, batched=False, collect_metrics=True, surface_query=None):
        import torch
        from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as PSDF
        losses, coverages = [], []
        patch_points = [torch.einsum('sv,fvc->fsc', self.bary, vertices[self.faces[group]])
                        for group in self.groups]
        closest_batches = None
        if batched and patch_points:
            lengths = [p.numel()//3 for p in patch_points]
            combined = torch.cat([p.reshape(-1, 3) for p in patch_points])
            result = (surface_query.nearest(combined) if surface_query is not None else
                      PSDF.nearest_surface_mesh(combined, target_triangles, target_normals, chunk=256))
            closest_batches = result[0].split(lengths)
        for index, (points, weights) in enumerate(zip(patch_points, self.weights)):
            if closest_batches is None:
                closest, _, _ = PSDF.nearest_surface_mesh(points.reshape(-1, 3), target_triangles,
                                                         target_normals, chunk=256)
            else:
                closest = closest_batches[index]
            gap = (points.reshape(-1, 3)-closest).norm(dim=-1).reshape(-1, 3)
            losses.append((weights * torch.relu(gap-self.policy['gap_m']).mean(dim=1)).sum()/0.01)
            coverages.append((weights * (gap <= self.policy['gap_m']).float().mean(dim=1)).sum())
        zero = vertices.sum()*0.
        opposing = []
        if opposition is not None:
            for group in opposition.groups:
                _, centers = opposition._patch_geometry(vertices, opposition.faces, group.faces)
                _, normals, _ = (surface_query.nearest(centers) if surface_query is not None else
                                  PSDF.nearest_surface_mesh(centers, target_triangles, target_normals))
                for left, right in group.pairs:
                    delta = centers[right]-centers[left]
                    direction = delta/delta.norm().clamp(min=1e-8)
                    opposing.extend([(-direction*normals[left]).sum(), (direction*normals[right]).sum()])
        cosines = torch.stack(opposing) if opposing else None
        patch = torch.stack(losses).mean() if losses else zero
        normal_loss = torch.relu(self.policy['opposition_cos_min']-cosines).pow(2).mean() if opposing else zero
        if not collect_metrics:
            return patch, normal_loss, {}
        metrics = dict(contact_patch_min_coverage=float(torch.stack(coverages).min().detach()) if coverages else 0.,
                       contact_patch_opposition_min_cos=float(cosines.min().detach()) if opposing else 1.)
        metrics['contact_patch_gate_pass'] = (not self.policy['gate_enabled'] or (metrics['contact_patch_min_coverage'] >= self.policy['coverage_min']
            and (not self.policy['opposition_weight'] or metrics['contact_patch_opposition_min_cos'] >= self.policy['opposition_cos_min'])))
        return patch, normal_loss, metrics
