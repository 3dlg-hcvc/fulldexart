"""Self-penetration of the body: points sampled on the surface of each body part, and how far they lie behind the nearest
surface of every part that is not its neighbour.
"""

from __future__ import annotations
import numpy as np

PARTS = {
    "torso": (0, 3, 6, 9),
    "head": (12, 15, 22, 23, 24),
    "l_arm_upper": (13, 16),
    "l_arm_lower": (18,),
    "l_hand": tuple([20] + list(range(25, 40))),
    "r_arm_upper": (14, 17),
    "r_arm_lower": (19,),
    "r_hand": tuple([21] + list(range(40, 55))),
    "l_leg_upper": (1, 4),
    "l_leg_lower": (7, 10),
    "r_leg_upper": (2, 5),
    "r_leg_lower": (8, 11),
}


def _key(a, b):
    return (a, b) if a < b else (b, a)


ADJACENT = {
    _key(a, b)
    for (a, b) in (
        ("torso", "head"),
        ("torso", "l_arm_upper"),
        ("torso", "r_arm_upper"),
        ("l_arm_upper", "l_arm_lower"),
        ("l_arm_lower", "l_hand"),
        ("r_arm_upper", "r_arm_lower"),
        ("r_arm_lower", "r_hand"),
        ("torso", "l_leg_upper"),
        ("torso", "r_leg_upper"),
        ("l_leg_upper", "l_leg_lower"),
        ("r_leg_upper", "r_leg_lower"),
        ("head", "l_arm_upper"),
        ("head", "r_arm_upper"),
        ("l_leg_upper", "r_leg_upper"),
    )
}


class BodySelfCollision:
    """Self-penetration of a body model with shape `betas`. deterministic: the gradient is the same in every run on a GPU
    (slightly slower).
    """

    def __init__(self, model, betas, device="cpu", vertices_per_part=180, penetration_band=0.05, deterministic=True):
        import torch

        weights = model.lbs_weights.detach().to(device)
        names = list(PARTS)
        group = []
        for name in names:
            columns = [j for j in PARTS[name] if j < weights.shape[1]]
            group.append(weights[:, columns].sum(dim=-1))
        score = torch.stack(group, dim=-1)
        assignment = score.argmax(dim=-1)
        assignment[score.max(dim=-1).values < 0.5] = -1
        self.device = device
        self.names = names
        self.deterministic = bool(deterministic)
        self.penetration_band = float(penetration_band)
        self.members = {}
        for index, name in enumerate(names):
            member = torch.nonzero(assignment == index).flatten()
            if len(member) < 8:
                continue
            if len(member) > vertices_per_part:
                pick = torch.linspace(0, len(member) - 1, vertices_per_part)
                member = member[pick.long()]
            self.members[name] = member
        faces = torch.as_tensor(np.asarray(model.faces, np.int64), dtype=torch.long, device=device)
        template = model.v_template.detach().to(device)
        if template.ndim == 3:
            template = template[0]
        self.surface_faces = {}
        self.surface_bary = {}
        for index, name in enumerate(names):
            part_faces = faces[(assignment[faces] == index).all(dim=-1)]
            if not len(part_faces):
                continue
            triangles = template[part_faces]
            area = 0.5 * torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1).norm(
                dim=-1
            )
            count = min(int(vertices_per_part), len(part_faces))
            cumulative = area.cumsum(dim=0)
            quantiles = (torch.arange(count, device=device, dtype=area.dtype) + 0.5) / float(count) * cumulative[-1]
            selected = torch.searchsorted(cumulative, quantiles).clamp(max=len(part_faces) - 1)
            self.surface_faces[name] = part_faces[selected]
            sequence = torch.arange(count, device=device, dtype=area.dtype) + 0.5
            u = torch.frac(sequence * 0.6180339887498949)
            v = torch.frac(sequence * 0.414213562373095)
            root_u = torch.sqrt(u)
            self.surface_bary[name] = torch.stack((1.0 - root_u, root_u * (1.0 - v), root_u * v), dim=-1)
        self.pairs = [
            (a, b)
            for (i, a) in enumerate(self.surface_faces)
            for b in list(self.surface_faces)[i + 1 :]
            if _key(a, b) not in ADJACENT
        ]

    def _surface(self, vertices, name):
        import torch

        triangles = vertices[:, self.surface_faces[name]]
        bary = self.surface_bary[name].to(device=vertices.device, dtype=vertices.dtype)
        points = (triangles * bary[None, :, :, None]).sum(dim=2)
        normals = torch.cross(triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0], dim=-1)
        normals = normals / normals.norm(dim=-1, keepdim=True).clamp(min=1e-09)
        return (points, normals)

    def _directed_penetration(self, source, target, target_normals, band):
        import torch

        (distance, nearest) = torch.cdist(source, target).min(dim=-1)
        if self.deterministic:
            rows = torch.arange(source.shape[0], device=source.device)[:, None]
            (surface, normal) = (target[rows, nearest], target_normals[rows, nearest])
        else:
            gather = nearest[..., None].expand(-1, -1, 3)
            surface = torch.gather(target, 1, gather)
            normal = torch.gather(target_normals, 1, gather)
        signed = ((source - surface) * normal).sum(dim=-1)
        active = (distance.detach() < float(band)).to(source.dtype)
        return torch.relu(-signed) * active

    def penetration_depths(self, vertices, keep=None):
        import torch

        pairs = self.pairs if keep is None else [self.pairs[i] for i in keep]
        names = {name for pair in pairs for name in pair}
        surfaces = {name: self._surface(vertices, name) for name in self.surface_faces if name in names}
        out = []
        for a, b in pairs:
            (left, left_normal) = surfaces[a]
            (right, right_normal) = surfaces[b]
            out.append(
                torch.cat(
                    (
                        self._directed_penetration(left, right, right_normal, self.penetration_band),
                        self._directed_penetration(right, left, left_normal, self.penetration_band),
                    ),
                    dim=-1,
                )
            )
        return torch.stack(out, dim=1)
