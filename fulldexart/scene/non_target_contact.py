"""Clearance of the hand from the parts it does not grasp.

The grasped part is left out. With ``rigid_group`` the parts that move rigidly with it are left out too, as the episode lists them
in stage3/grasp_group.json ({"<part>": [parts]}, e.g. a handle, its mounts and its door): the hand may rest against them, and
only the whole-object collision keeps it out of them.
"""

from copy import copy
import hashlib
import json
from pathlib import Path
import numpy as np

PENETRATION_TOL_MM = 0.75


def gate_pass(min_clearance_mm):
    """Whether the hand stays out of the other parts (a depth of PENETRATION_TOL_MM is allowed); the clearance itself is a preference."""
    return bool(float(min_clearance_mm) >= -PENETRATION_TOL_MM)


def grasp_group(episode, pid, rigid_group=False):
    """The parts that count as the grasped one: the part, with `rigid_group` also those of the episode's stage3/grasp_group.json."""
    pid = int(pid)
    if rigid_group:
        f = Path(episode) / "stage3" / "grasp_group.json"
        if f.exists():
            g = json.loads(f.read_text(encoding="utf-8")).get(str(pid))
            if g:
                return sorted({pid, *(int(x) for x in g)})
    return [pid]


def grasp_group_mesh(episode, pid, rigid_group=False):
    """The grasped part and the parts rigid with it as one mesh in world coordinates; None when the part is alone."""
    group = grasp_group(episode, pid, rigid_group)
    if len(group) <= 1:
        return None
    import trimesh
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene import object_collision as OC

    parts = OC._dedupe_pids(EO.load_object(Path(episode) / "stage3")["part_world"])
    (Vs, Fs, n) = ([], [], 0)
    for p in group:
        q = p if p in parts else p - OC.DUPLICATE_PID_OFFSET
        if q not in parts or (q in group and q != p):
            continue
        (V, F) = (np.asarray(parts[q][0], float), np.asarray(parts[q][1], np.int64))
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    return trimesh.Trimesh(np.concatenate(Vs), np.concatenate(Fs), process=False) if Vs else None


def policy(episode):
    """The preferred clearance from the other parts (m), from the schema's grasp optimization (3 mm by default)."""
    from fulldexart.scene.config import asset_collection
    from fulldexart.scene.interaction_fitting_strategies import episode_policy

    spec = episode_policy(json.loads((Path(episode) / "scenario.json").read_text(encoding="utf-8")), assets=asset_collection(episode)) or {}
    value = spec.get("non_target_clearance_mm", 3.0)
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("the clearance from other parts must be positive and finite")
    return value / 1000.0


class NonTargetContact:
    """The signed distance field of the other parts, and the hand's clearance from it."""

    def __init__(self, episode, pid, device, output, focus=None, focus_radius=0.18, rigid_group=False, *, coarse_cache=None):
        """`focus`: a point the hand stays near. The field then has 0.75 mm voxels within `focus_radius` of it and 4 mm elsewhere; without
        it, 0.75 mm around the whole object. The fields are stored in `output` when supplied.
        """
        from fulldexart.scene.object_collision import scene_geometry, SceneCollision

        def cache(name):
            return Path(output) / name if output is not None else None

        self.margin = policy(episode)
        self.field = None
        group = grasp_group(episode, pid, rigid_group)
        gtag = "" if group == [int(pid)] else ".g" + hashlib.md5(json.dumps(group).encode()).hexdigest()[:8]
        self.group = group
        # The pair worker owns this cache for one immutable episode. Only the
        # coarse field is common to seats. Never refine the cached template.
        shared = coarse_cache if output is None and focus is not None else None
        cache_key = (Path(episode), tuple(group), device)
        if shared is not None and cache_key in shared:
            self.field = copy(shared[cache_key])
        else:
            v, f, info = scene_geometry(Path(episode) / "stage3", exclude_pids=group, allow_empty=True)
            if not len(f):
                return
            self.field = SceneCollision(v, f, device=device, info=info)
            if focus is None:
                self.field.build_grid(pitch=0.00075, pad=0.025, cache_path=cache(f"non_target_sdf{gtag}.npz"))
                return
            self.field.build_grid(
                pitch=0.004, pad=0.03, cache_path=cache(f"non_target_sdf.coarse.{int(pid)}{gtag}.npz")
            )
            if shared is not None:
                shared[cache_key] = copy(self.field)
        focus = np.asarray(focus, float).reshape(3)
        key = f"{int(pid)}{gtag}.{'_'.join((f'{x:+.3f}' for x in focus))}.r{float(focus_radius):.2f}"
        self.field.refine(
            focus, radius=float(focus_radius), pitch=0.00075, cache_path=cache(f"non_target_sdf.fine.{key}.npz")
        )

    def samples(self, vertices, faces):
        """The vertices, triangle centres and edge midpoints of the hand."""
        import torch

        triangles = vertices[faces]
        return torch.cat(
            [
                vertices,
                triangles.mean(1),
                (triangles[:, 0] + triangles[:, 1]) / 2,
                (triangles[:, 1] + triangles[:, 2]) / 2,
                (triangles[:, 2] + triangles[:, 0]) / 2,
            ]
        )

    def loss(self, vertices, faces):
        """The penalty on coming closer than the preferred clearance."""
        import torch

        if self.field is None:
            return vertices.sum() * 0
        distance = self.field.signed_distance(self.samples(vertices, faces))
        excess = torch.relu(self.margin + 0.001 - distance)
        return 200000 * (excess.square().mean() + excess.square().max())

    def report(self, vertices, faces):
        """The smallest clearance of the hand (mm), against the preference and the gate."""
        if self.field is None:
            return dict(non_target_contact_gate_pass=True)
        distance = self.field.signed_distance(self.samples(vertices, faces))
        minimum = float(distance.min())
        return dict(
            non_target_contact_gate_pass=gate_pass(minimum * 1000),
            non_target_preferred_clearance_met=minimum >= self.margin,
            non_target_min_clearance_mm=minimum * 1000,
            non_target_required_clearance_mm=self.margin * 1000,
            non_target_violating_samples=int((distance < self.margin).sum()),
        )
