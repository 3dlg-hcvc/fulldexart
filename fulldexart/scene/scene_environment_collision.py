"""Distance of the body to the room around it: everything of the scene but the object and the floor.

The room is the scene file of the episode, without the furniture behind the person (episode_scene_filter). Only the triangles near the
asked volume are read; they become one signed distance field in the solver frame (y-up, centred on the room). The object has its own
fields (moving_part_barrier); the floor is the business of the feet."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

SCENE_GRID_PITCH_M = 0.012
SCENE_GRID_PAD_M = 0.035
FLOOR_EXCLUDE_HEIGHT_M = 0.03  # triangles below this height are the floor


def room_preview_path(episode_dir) -> Path:
    """The scene file of an episode: stage1/filtered_scene/room_preview.glb once the scene is filtered, else stage1/room_preview.glb."""
    stage = Path(episode_dir).resolve() / "stage1"
    filtered = stage / "filtered_scene/room_preview.glb"
    if filtered.exists() and filtered.with_name("filter_report.json").exists():
        return filtered
    if not (stage / "room_preview.glb").exists():
        raise FileNotFoundError(f"{stage} has no room_preview.glb")
    return stage / "room_preview.glb"


def room_frame(episode_dir) -> tuple[np.ndarray, float]:
    """The solver frame's origin in the scene: the room's centre (x, y) and the floor height."""
    from fulldexart.scene.episode_frame import frame_metadata_path, load_room_frame

    (centroid, floor_z) = load_room_frame(frame_metadata_path(episode_dir))
    return (np.asarray(centroid, dtype=np.float64).reshape(2), floor_z)


def gltf_to_solver(points, room_centroid, floor_z):
    """Points of the scene file (glTF, y-up) in the solver frame."""
    points = np.asarray(points)
    (cx, cy) = map(float, room_centroid)
    out = np.empty_like(points, dtype=np.result_type(points, np.float64))
    out[..., 0] = points[..., 0] - cx
    out[..., 1] = points[..., 1] - float(floor_z)
    out[..., 2] = points[..., 2] + cy
    return out


def swept_bounds(vertices, *, horizontal_pad_m=0.2, vertical_pad_m=0.1) -> tuple:
    """The box around every vertex of a motion, with a margin: (low, high)."""
    vertices = np.asarray(vertices, np.float64).reshape(-1, 3)
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("no finite vertices to bound")
    pad = np.asarray([horizontal_pad_m, vertical_pad_m, horizontal_pad_m])
    return (vertices.min(axis=0) - pad, vertices.max(axis=0) + pad)


def _above(scene, node) -> list[str]:
    """A node of the scene file and the nodes above it, from the node up."""
    (chain, parents) = ([], scene.graph.transforms.parents)
    while node and node != "world" and node not in chain:
        chain.append(str(node))
        node = parents.get(node)
    return chain


def _is_task_object_node(scene, node, identity) -> bool:
    """Whether a node of the scene file belongs to the episode's object: it, or a node above it, carries the object's name."""
    chain = _above(scene, node)
    if any(name.startswith("hssd_context_") for name in chain):
        return False
    model = str(identity.get("model_id") or "")
    return any(name.startswith("artiverse_") or (model and model in name) for name in chain)


def room_meshes(episode_dir):
    """The meshes of an episode's room (every node of its scene file but those of the object), in the solver frame. Yields (the node and
    the nodes above it, mesh name, vertices, faces)."""
    import trimesh

    episode = Path(episode_dir).resolve()
    identity = json.loads((episode / "episode_identity.json").read_text(encoding="utf-8"))
    (centroid, floor_z) = room_frame(episode)
    scene = trimesh.load(room_preview_path(episode), force="scene", process=False)
    for node in scene.graph.nodes_geometry:
        if _is_task_object_node(scene, str(node), identity):
            continue
        (transform, name) = scene.graph.get(node)
        mesh = scene.geometry[name]
        if hasattr(mesh, "faces") and len(mesh.vertices) and len(mesh.faces):
            vertices = gltf_to_solver(
                trimesh.transform_points(np.asarray(mesh.vertices, np.float64), transform), centroid, floor_z
            )
            yield (_above(scene, str(node)), str(name), vertices, np.asarray(mesh.faces, np.int64))


def load_environment_geometry(episode_dir, bounds, *, floor_exclude_m=FLOOR_EXCLUDE_HEIGHT_M, return_groups=False) -> tuple:
    """The room's triangles that reach into `bounds` (low, high), in the solver frame: (vertices, faces, scene file); with `return_groups`
    (vertices, faces, [(vertices, faces)] per scene node, scene file). A triangle that crosses the box counts even when its corners lie
    outside."""
    (low, high) = (np.asarray(b, np.float64) for b in bounds)
    groups = []
    for _, _, local, faces in room_meshes(episode_dir):
        if np.any(local.max(axis=0) < low) or np.any(local.min(axis=0) > high):
            continue
        triangles = local[faces]
        keep = np.all((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high), axis=1)
        keep &= triangles[:, :, 1].max(axis=1) > float(floor_exclude_m)
        if keep.any():
            (used, compact) = np.unique(faces[keep], return_inverse=True)
            groups.append((local[used], compact.reshape(-1, 3).astype(np.int64)))
    offsets = np.cumsum([0] + [len(v) for (v, _) in groups])
    vertices = np.concatenate([v for (v, _) in groups]) if groups else np.zeros((0, 3), np.float64)
    faces = np.concatenate([f + o for ((_, f), o) in zip(groups, offsets)]) if groups else np.zeros((0, 3), np.int64)
    room = room_preview_path(episode_dir)
    return (vertices, faces, groups, room) if return_groups else (vertices, faces, room)


def aligned_grid_bounds(bounds, pitch_m, pad_m=SCENE_GRID_PAD_M) -> tuple:
    """The box widened by `pad_m` and to whole multiples of the pitch: every field of an episode then samples the same lattice, and a point
    has the same distance in all of them."""
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0]):
        raise ValueError("the bounds of a field are (low, high)")
    return (np.floor((bounds[0] - pad_m) / pitch_m) * pitch_m, np.ceil((bounds[1] + pad_m) / pitch_m) * pitch_m)


def build_environment_field(episode_dir, bounds, *, device="cpu", pitch_m=SCENE_GRID_PITCH_M, use_cache=True):
    """The signed distance field of the room inside `bounds` (object_collision.SceneCollision), kept in the temporary folder."""
    from fulldexart.scene.object_collision import SceneCollision

    episode = Path(episode_dir).resolve()
    bounds = aligned_grid_bounds(bounds, float(pitch_m))
    (vertices, faces, groups, room) = load_environment_geometry(episode, bounds, return_groups=True)
    cache = None
    if use_cache:
        stat = room.stat()
        key = [
            str(episode),
            stat.st_size,
            stat.st_mtime_ns,
            np.round(np.asarray(bounds), 4).tolist(),
            float(pitch_m),
            FLOOR_EXCLUDE_HEIGHT_M,
        ]
        cache = (
            Path(tempfile.gettempdir())
            / "fulldexart_rooms"
            / f"{episode.name}_{hashlib.sha1(json.dumps(key).encode()).hexdigest()[:16]}.npz"
        )
    return SceneCollision(vertices, faces, device=device, info={}).build_grid(
        pitch=float(pitch_m), pad=0.0, bounds=bounds, cache_path=cache, solid_groups=groups
    )


class StaticSceneBarrier:
    """How deep the body stands in the room. `margin_m`: the clearance the body keeps; the hand that holds the part keeps none."""

    def __init__(
        self, case, model, betas, bounds, device="cpu", *, margin_m=0.015, pitch_m=SCENE_GRID_PITCH_M, vertices_per_part=48
    ):
        from fulldexart.scene.moving_part_barrier import body_samples

        (self.proxy_ids, self.columns) = body_samples(model, betas, device, vertices_per_part)
        self.margin_m = float(margin_m)
        self.active_hand_columns = self.columns.get(f"{str(case['active_side']).lower()[0]}_hand", [])
        self.field = build_environment_field(case["episode_dir"], bounds, device=device, pitch_m=pitch_m)

    def margins(self, like):
        """The clearance of every sample, as a tensor like `like`."""
        out = like.new_full((len(self.proxy_ids),), self.margin_m)
        if self.active_hand_columns:
            out[self.active_hand_columns] = 0.0
        return out

    def _beyond_field(self, points):
        """How far points leave the field, less a border of 1.5 voxels: outside it no distance is known."""
        import torch

        if self.field._grid is None:
            return torch.zeros(points.shape[:-1], dtype=points.dtype, device=points.device)
        pitch = float(self.field._grid_pitch)
        low = torch.as_tensor(self.field._grid_low, dtype=points.dtype, device=points.device)
        high = low + pitch * (torch.as_tensor(self.field._grid.shape, dtype=points.dtype, device=points.device) - 1.0)
        return torch.relu(torch.maximum(low + 1.5 * pitch - points, points - (high - 1.5 * pitch))).amax(dim=-1)

    def depths(self, vertices):
        """How far every sample falls short of its clearance (bodies, samples), in metres, for body vertices (bodies, V, 3)."""
        import torch

        points = vertices[:, self.proxy_ids]
        signed = self.field.signed_distance(points.reshape(-1, 3)).reshape(points.shape[:-1])
        margins = self.margins(points[0, :, 0])[None]
        beyond = self._beyond_field(points)
        return torch.maximum(
            torch.clamp(margins - signed, min=0.0), torch.where(beyond > 0.0, beyond + margins, torch.zeros_like(beyond))
        )
