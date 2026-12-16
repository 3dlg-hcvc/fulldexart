"""The scene of a synthetic interaction episode, rebuilt from its scene description.

A scene description (scene.json, described in SCENE_FORMAT.md of the FullDexArt-Synth dataset) holds no geometry. It names an HSSD scene
file (paths.yaml `hssd_scenes`) and an Artiverse object (`artiverse`), and lists what turns them into the scene of the episode: the crop of
the house, the objects taken out, moved and added, the placement of the articulated object and the pose of its parts at the start.

build_scene returns the surfaces of that scene and export_glb writes them as one file. write_episode writes the scene files of an episode
folder; compile_episode.compile_scene_episode adds the interaction, and the folder is ready for the pipeline.

Frames (metres): "hssd", the frame of the scene file, y up; "render_world", z up; "episode", the frame of the episode's motion, y up with
the floor at y = 0."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from fulldexart import paths
from fulldexart.scene import config, segmented_glb

FORMAT = "fulldexart-synth-scene/1"
INSTANCE_TYPES = ("furniture", "door", "window")
NOT_RENDERED = ("behind_start", "unsupported")  # taken out of the rendered scene only: the scene stages find them in the room
CUT_TOLERANCE_M = 1e-6  # a corner this close to a side of the crop lies on it
FLOOR_TOLERANCE_M = 0.02
# the triangles of a box; its corners are numbered 4 ix + 2 iy + iz (0 at its minimum, 1 at its maximum)
BOX = np.array([(1, 3, 0), (4, 1, 0), (0, 3, 2), (2, 4, 0), (1, 7, 3), (5, 1, 4), (5, 7, 1), (3, 7, 2), (6, 4, 2), (2, 7, 6), (6, 5, 4), (7, 5, 6)])
Z_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


@dataclass
class Surface:
    """One item of a scene. name: wall_<k>, hssd_<node>, added_<id> or part_<id>; kind: wall, hssd, added or part; key: its node, id or part
    id; matrix: what places it; triangles: (n, 3, 3), in the frame of the scene."""

    name: str
    kind: str
    key: int | None
    matrix: np.ndarray
    triangles: np.ndarray


@dataclass
class Instance:
    """An object of the house: its node in the scene file, model id, type, name and the matrix that places its model. `geometry`: the nodes
    that hold the model, each with the matrix above it."""

    node: int
    template: str
    kind: str
    name: str
    matrix: np.ndarray
    geometry: list


def _matrix(node) -> np.ndarray:
    """The transform of a glTF node."""
    if "matrix" in node:
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    out = np.eye(4)
    out[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    out[:3, :3] *= np.asarray(node.get("scale", (1.0, 1.0, 1.0)), np.float64)
    out[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return out


def _apply(matrix, points) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _world_box(low, high, matrix) -> tuple:
    """The axis-aligned box around a placed box."""
    corners = np.array([(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    placed = (matrix[:3, :3] @ corners.T).T + matrix[:3, 3]
    return placed.min(axis=0), placed.max(axis=0)


class House:
    """An HSSD scene file (binary glTF). Geometry is read when it is asked for: the files hold whole furnished houses."""

    def __init__(self, path):
        self.path = Path(path)
        with open(path, "rb") as f:
            (magic, version, _, size, kind) = struct.unpack("<4sIII4s", f.read(20))
            if (magic, version, kind) != (b"glTF", 2, b"JSON"):
                raise ValueError(f"{path}: not a binary glTF 2.0 file")
            self.doc = json.loads(f.read(size))
        self.data = 28 + size
        self.nodes = self.doc["nodes"]
        self.roots = self.doc["scenes"][self.doc.get("scene", 0)]["nodes"]

    def _array(self, index) -> np.ndarray:
        accessor = self.doc["accessors"][index]
        view = self.doc["bufferViews"][accessor["bufferView"]]
        (dtype, n, count) = (np.dtype(_DTYPES[accessor["componentType"]]), {"SCALAR": 1, "VEC3": 3}[accessor["type"]], accessor["count"])
        stride = view.get("byteStride") or dtype.itemsize * n
        with open(self.path, "rb") as f:
            f.seek(self.data + view.get("byteOffset", 0) + accessor.get("byteOffset", 0))
            raw = f.read(stride * (count - 1) + dtype.itemsize * n)
        return np.ndarray((count, n), dtype, raw, strides=(stride, dtype.itemsize)).copy()

    def _primitives(self, start):
        """(primitive, world matrix) below the nodes `start`, [(node, the matrix above it)], from the last node to the first."""
        stack = list(start)
        while stack:
            (i, above) = stack.pop()
            matrix = above @ _matrix(self.nodes[i])
            if "mesh" in self.nodes[i]:
                yield from ((p, matrix) for p in self.doc["meshes"][self.nodes[i]["mesh"]]["primitives"])
            stack += [(child, matrix) for child in self.nodes[i].get("children", [])]

    def meshes(self, start) -> list:
        """[(vertices, triangles, world matrix)] below the nodes `start`; lines are left out."""
        out = []
        for p, matrix in self._primitives(start):
            if p.get("mode", 4) == 4:
                vertices = self._array(p["attributes"]["POSITION"]).astype(np.float64)
                triangles = self._array(p["indices"]).astype(np.int64) if "indices" in p else np.arange(len(vertices))
                out.append((vertices, triangles.reshape(-1, 3), matrix))
        return out

    def box(self, start) -> tuple:
        """The axis-aligned box of everything below the nodes `start`, from the extents the file records."""
        boxes = []
        for p, matrix in self._primitives(start):
            extent = self.doc["accessors"][p["attributes"]["POSITION"]]
            boxes.append(_world_box(extent["min"], extent["max"], matrix))
        if not boxes:
            return np.zeros(3), np.zeros(3)
        return np.min([low for (low, _) in boxes], axis=0), np.max([high for (_, high) in boxes], axis=0)

    def instances(self) -> list:
        """The objects of the house in the order of the file. The only child of an object's node places its model."""
        out = []

        def visit(i, above):
            (node, children) = (self.nodes[i], self.nodes[i].get("children", []))
            (extras, matrix) = (node.get("extras") or {}, above @ _matrix(node))
            kind = extras.get("fp_object_type")
            if kind not in INSTANCE_TYPES:
                for child in children:
                    visit(child, matrix)
                return
            if children:
                place = self.nodes[children[0]]
                (matrix, geometry) = (matrix @ _matrix(place), [(c, np.eye(4)) for c in place.get("children", [])])
            else:
                geometry = [(i, np.linalg.inv(_matrix(node)))]
            template = str(extras.get("fp_asset"))
            out.append(Instance(i, template, kind, str(extras.get("fp_name") or template), matrix, geometry))

        for root in self.roots:
            visit(root, np.eye(4))
        return out

    def architecture(self) -> list:
        """The meshes of the building: walls, floors and ceilings."""
        start = []
        for root in self.roots:
            if self.nodes[root].get("name") == "floorplan":
                plan = _matrix(self.nodes[root])
                for group in self.nodes[root].get("children", []):
                    if self.nodes[group].get("name") not in ("furniture", "openings"):
                        above = plan @ _matrix(self.nodes[group])
                        start += [(child, above) for child in self.nodes[group].get("children", [])]
        return self.meshes(start)


def load(path) -> dict:
    """Read a scene description."""
    scene = json.loads(Path(path).read_text(encoding="utf-8"))
    if scene.get("schema") != FORMAT:
        raise ValueError(f"{path}: not a scene description ({FORMAT})")
    return scene


def _checked(path, sha256) -> Path:
    """The file, once it is the one the description names."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{path} differs from the file the scene description names (sha256 {sha256})")
    return Path(path)


def _house(scene) -> House:
    h = scene["hssd"]
    return House(_checked(Path(paths.get("hssd_scenes")) / f"{h['scene_id']}.glb", h["scene_sha256"]))


def _crop(scene) -> tuple:
    """The sides of the crop square: x0, x1, z0, z1 (HSSD frame)."""
    ((x, z), r) = (scene["hssd"]["crop"]["center_xz"], scene["hssd"]["crop"]["radius_m"])
    return x - r, x + r, z - r, z + r


def _room(scene, house, keep=()) -> list:
    """The objects of the room in the order of the scene file, then the added boxes: [(Instance or the box's entry, matrix, world box)].
    An object belongs to the room when its box meets the crop square. `keep`: reasons whose removed objects stay."""
    h = scene["hssd"]
    gone = {(r["id"], r["template"]) for r in h["removed"] if r["reason"] not in keep}
    if "replaced" in h:
        gone.add((h["replaced"]["id"], h["replaced"]["template"]))
    moved = {m["id"]: np.asarray(m["matrix"], np.float64) for m in h.get("moved", [])}
    (x0, x1, z0, z1) = _crop(scene)
    out = []
    for o in house.instances():
        if (o.node, o.template) not in gone:
            matrix = moved.get(o.node, o.matrix)
            (low, high) = _world_box(*house.box(o.geometry), matrix)
            if high[0] >= x0 and low[0] <= x1 and high[2] >= z0 and low[2] <= z1:
                out.append((o, matrix, (low, high)))
    for b in h.get("added", []):
        if (b["id"], b["template"]) not in gone:
            matrix = np.asarray(b["matrix"], np.float64)
            out.append((b, matrix, _world_box(*(np.float32(b[k]).astype(np.float64) for k in ("min", "max")), matrix)))
    return out


def _item_meshes(house, item) -> list:
    """[(vertices, triangles)]: the meshes of an object of the room in its own frame."""
    if isinstance(item, Instance):
        return [(_apply(matrix, vertices), triangles) for (vertices, triangles, matrix) in house.meshes(item.geometry)]
    (low, high) = (np.float32(item[k]).astype(np.float64) for k in ("min", "max"))
    return [(np.array([(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]), BOX)]


def cut(triangles, crop) -> np.ndarray:
    """The part of each triangle inside the crop square."""
    (x0, x1, z0, z1) = crop
    out = []
    for polygon in triangles:
        for axis, side, sign in ((0, x0, -1), (0, x1, 1), (2, z0, -1), (2, z1, 1)):
            out_by = sign * (polygon[:, axis] - side)
            out_by[np.abs(out_by) <= CUT_TOLERANCE_M] = 0.0
            if np.all(out_by <= 0):
                continue
            points = []
            for a, b, da, db in zip(polygon, np.roll(polygon, -1, axis=0), out_by, np.roll(out_by, -1)):
                if da <= 0:
                    points.append(a)
                if da * db < 0:
                    crossing = a + da / (da - db) * (b - a)
                    crossing[axis] = side
                    points.append(crossing)
            polygon = np.array(points)
            if len(points) < 3:
                break
        out += [polygon[[0, k, k + 1]] for k in range(1, len(polygon) - 1)]
    return np.array(out).reshape(-1, 3, 3)


def object_parts(scene) -> dict:
    """{part id: triangles} of the articulated object in its own frame, its parts where they are at the start of the episode."""
    o = scene["object"]
    path = config.asset_dir("artiverse", o["category"], o["source"], o["model_id"]) / f"{o['model_id']}.segmented.glb"
    _checked(path, o["asset_sha256"])
    with tempfile.TemporaryDirectory() as tmp:
        edits = o.get("asset_edits")
        mesh = segmented_glb.load(segmented_glb.edited(path, edits, Path(tmp) / path.name) if edits else path)
    start = {int(pid): np.asarray(m, np.float64) for (pid, m) in o.get("part_start", {}).items()}
    return {
        pid: _apply(start.get(pid, np.eye(4)), mesh.vertices[mesh.faces[mesh.segmentation_map == pid]].astype(np.float64))
        for pid in o["parts"]
    }


def build_scene(scene, frame="episode") -> list:
    """The surfaces of a scene at the start of its episode, as it is rendered: the building cut to the crop square, the objects of the room,
    the added boxes and the parts of the articulated object."""
    (house, crop, frames) = (_house(scene), _crop(scene), scene["frames"])
    to_world = np.asarray(frames["hssd_to_render_world"], np.float64)
    to_frame = {
        "hssd": np.eye(4),
        "render_world": to_world,
        "episode": np.asarray(frames["render_world_to_episode"], np.float64) @ to_world,
    }[frame]
    out = []
    for k, (vertices, triangles, matrix) in enumerate(house.architecture()):
        walls = cut(_apply(matrix, vertices)[triangles], crop)
        out.append(Surface(f"wall_{k}", "wall", None, to_frame, _apply(to_frame, walls)))
    for item, matrix, _ in _room(scene, house):
        (kind, key) = ("hssd", item.node) if isinstance(item, Instance) else ("added", item["id"])
        placed = to_frame @ matrix
        triangles = [vertices[t] for (vertices, t) in _item_meshes(house, item)] or [np.zeros((0, 3, 3))]
        out.append(Surface(f"{kind}_{key}", kind, key, placed, _apply(placed, np.concatenate(triangles))))
    placed = to_frame @ np.asarray(scene["object"]["object_to_hssd"], np.float64)
    out += [Surface(f"part_{pid}", "part", pid, placed, _apply(placed, t)) for (pid, t) in object_parts(scene).items()]
    return out


def _add(target, name, triangles, vertices=None, parent=None) -> None:
    """Add triangles to a trimesh scene as the node `name`: (n, 3, 3) corners, or (n, 3) indices into `vertices`."""
    import trimesh

    if vertices is None:
        (vertices, triangles) = (triangles.reshape(-1, 3), np.arange(3 * len(triangles)).reshape(-1, 3))
    if len(triangles):
        mesh = trimesh.Trimesh(vertices, triangles, process=False)
        target.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=parent)


def export_glb(surfaces, path) -> None:
    """Write the surfaces of a scene as one binary glTF file, a node per item."""
    import trimesh

    scene = trimesh.Scene()
    for s in surfaces:
        _add(scene, s.name, s.triangles)
    scene.export(str(path))


def _z_up(points) -> np.ndarray:
    return _apply(Z_UP, np.asarray(points, np.float64))


def write_episode(scene, folder, filter_record="episode_filter") -> Path:
    """Write the scene files of an episode folder: stage1/ (room_preview.glb, scene_metadata.json, hssd_scene_spec.json,
    placement_result.json, filtered_scene/), accepted_iteration.json and episode_identity.json.

    The room holds every object the scene stages see; the objects behind the person are left out of filtered_scene/, from the record
    `filter_record` of the description (partner_episode_filter: the second episode of a bottle opening, which shares the scene)."""
    import trimesh
    from fulldexart.scene.episode_object import FRONT_AXES
    from fulldexart.scene.episode_scene_filter import CONTEXT, write_filtered
    from fulldexart.scene.hssd_scene import factory_type_for

    (h, o, house, crop) = (scene["hssd"], scene["object"], _house(scene), _crop(scene))
    (category, model, folder) = (o["category"], o["model_id"], Path(folder))
    (folder / "stage1").mkdir(parents=True, exist_ok=True)
    room = trimesh.Scene()
    (x0, x1, z0, z1) = crop
    floor = []
    for k, (vertices, triangles, matrix) in enumerate(house.architecture()):
        walls = _apply(matrix, vertices)[triangles]
        _add(room, f"hssd_{h['scene_id']}.wall.{k:03d}", cut(walls, crop))
        normal = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0])
        level = np.abs(normal[:, 1]) > 0.98 * np.linalg.norm(normal, axis=1)
        level &= np.max(np.abs(walls[:, :, 1] - h["floor_y"]), axis=1) < FLOOR_TOLERANCE_M
        (x, z) = (walls.mean(axis=1)[:, 0], walls.mean(axis=1)[:, 2])
        floor += _z_up(walls[level & (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)])[:, :, :2].tolist()
    (objects, context) = ([], [])
    for i, (item, matrix, box) in enumerate(_room(scene, house, keep=NOT_RENDERED)):
        if isinstance(item, Instance):
            (node, template, kind, label) = (f"{item.template}#{item.node}", item.template, item.kind, item.name)
        else:
            (node, template, kind, label) = (f"added#{item['id']}", item["template"], "furniture", item["part"])
        name = f"{CONTEXT}{i:03d}_{template[:8]}"
        room.graph.update(frame_from=room.graph.base_frame, frame_to=name, matrix=matrix)
        for j, (vertices, triangles) in enumerate(_item_meshes(house, item)):  # a node per mesh: each closes a volume of its own
            _add(room, f"{name}.{j:03d}", triangles, vertices, parent=name)
        corners = _z_up(box)
        objects.append(
            dict(
                name=name,
                factory_type=factory_type_for(template, kind, label),
                world_bbox_min=corners.min(axis=0).tolist(),
                world_bbox_max=corners.max(axis=0).tolist(),
                hssd_model_id=template,
                hssd_instance_id=node,
                hssd_object_type=kind,
                hssd_name=label,
            )
        )
        context.append(dict(instance_id=node, model_id=template))
    holder = f"artiverse_{category}"
    room.graph.update(frame_from=room.graph.base_frame, frame_to=holder, matrix=np.asarray(o["object_to_hssd"], np.float64))
    for pid, triangles in object_parts(scene).items():
        _add(room, f"{holder}_{model}_{pid}", triangles, parent=holder)
    room.export(str(folder / "stage1/room_preview.glb"))

    bounds = dict(min_x=x0, max_x=x1, min_y=-z1, max_y=-z0)
    centre = [(x0 + x1) / 2, (-z1 - z0) / 2]
    placement = dict(scene["stages"]["placement"], category=category, model_id=model, object_name=holder)
    front = max(FRONT_AXES, key=lambda a: float(np.dot(FRONT_AXES[a], o["front"])))
    files = {
        "stage1/scene_metadata.json": dict(
            source="hssd",
            scene_id=h["scene_id"],
            room_bounds=dict(bounds, floor_z=h["floor_y"]),
            room_layout=dict(triangles_xy=floor, centroid_xy=centre),
            objects=objects,
            hssd_interaction_crop=bounds,
        ),
        "stage1/hssd_scene_spec.json": dict(scene_id=h["scene_id"], target=dict(model_id=model), context=context),
        "stage1/placement_result.json": placement,
        "accepted_iteration.json": placement,
        "episode_identity.json": dict(
            category=category,
            model_id=model,
            asset_source=o["source"],
            hssd_scene_id=h["scene_id"],
            room_id=f"hssd_{h['scene_id']}",
            object_front=dict(axis_local=front, vector_local=o["front"]),
        ),
    }
    for name, value in files.items():
        (folder / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    write_filtered(folder, scene["stages"][filter_record])
    return folder
