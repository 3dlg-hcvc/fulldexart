"""Triangles and part labels of a segmented object file (binary glTF 2.0).

Every child of the scene's root node is one part of the object. Its ``extras`` hold the part ``id`` and ``label``, and
the triangles of the node and of all its descendants belong to that part. A child of a part node may carry a finer part
id in the same way (``extras`` of type ``PartInit`` are not parts).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


@dataclass(frozen=True)
class SegmentedObject:
    """The triangles of an object in its own frame, and the part of each triangle.

    vertices: (V, 3) float32. faces: (F, 3) uint32. segmentation_map: (F,) int32 part ids. fine_segmentation_map: (F,)
    int32 finer part ids; a triangle without one has its part id.
    """

    vertices: np.ndarray
    faces: np.ndarray
    segmentation_map: np.ndarray
    fine_segmentation_map: np.ndarray


def load(path) -> SegmentedObject:
    """Read the triangles and part ids of a segmented ``.glb`` file."""
    doc, blob = _read_glb(Path(path))
    scenes = doc.get("scenes") or []
    if len(scenes) != 1:
        raise ValueError(f"{path}: one scene expected, {len(scenes)} found")
    nodes, roots = doc.get("nodes") or [], scenes[0].get("nodes") or []
    if not roots:
        raise ValueError(f"{path}: the scene has no node")
    vertices, faces, face_node = _triangles(doc, blob, nodes, roots, path)
    part, fine = _part_ids(nodes, roots[0], face_node, path)
    return SegmentedObject(vertices, faces, part, fine)


def edited(path, edits, out) -> Path:
    """Write a copy of a segmented ``.glb`` file with the edits of a scene description, in order -> its path. An edit is
    {"op": "set_root_matrix", "matrix": 4x4}, {"op": "remove_primitive", "mesh", "primitive"} or
    {"op": "drop_attribute", "mesh", "primitive", "attribute"}; primitives keep their numbers until all edits are made."""
    doc, blob = _read_glb(Path(path))
    for edit in edits:
        if edit["op"] == "set_root_matrix":
            (root,) = doc["scenes"][doc.get("scene", 0)]["nodes"]
            node = {k: v for k, v in doc["nodes"][root].items() if k not in ("translation", "rotation", "scale")}
            doc["nodes"][root] = dict(node, matrix=np.asarray(edit["matrix"], np.float64).T.reshape(-1).tolist())
        elif edit["op"] == "remove_primitive":
            doc["meshes"][edit["mesh"]]["primitives"][edit["primitive"]] = None
        elif edit["op"] == "drop_attribute":
            del doc["meshes"][edit["mesh"]]["primitives"][edit["primitive"]]["attributes"][edit["attribute"]]
        else:
            raise ValueError(f"unknown edit {edit['op']}")
    for mesh in doc["meshes"]:
        mesh["primitives"] = [p for p in mesh["primitives"] if p is not None]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    Path(out).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)
    return Path(out)


def _read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 12 or struct.unpack_from("<4sI", data) != (b"glTF", 2):
        raise ValueError(f"{path}: not a binary glTF 2.0 file")
    doc, blob, offset = None, b"", 12
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from("<I4s", data, offset)
        chunk = data[offset + 8 : offset + 8 + size]
        if kind == b"JSON":
            doc = json.loads(chunk)
        elif kind == b"BIN\0" and not blob:
            blob = chunk
        offset += 8 + size
    if doc is None:
        raise ValueError(f"{path}: no JSON chunk")
    return doc, blob


def _accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    accessor = doc["accessors"][index]
    view = doc["bufferViews"][accessor["bufferView"]]
    if doc["buffers"][view["buffer"]].get("uri") is not None or accessor.get("sparse"):
        raise ValueError("external buffers and sparse accessors are not supported")
    dtype, n = np.dtype(_DTYPES[accessor["componentType"]]), _COMPONENTS[accessor["type"]]
    if view.get("byteStride") not in (None, dtype.itemsize * n):
        raise ValueError("interleaved attributes are not supported")
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    values = np.frombuffer(blob, dtype=dtype, count=accessor["count"] * n, offset=start).copy()
    return values if n == 1 else values.reshape(accessor["count"], n)


def _rotation(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w, 0],
            [2 * x * y + 2 * z * w, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * x * w, 0],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x**2 - 2 * y**2, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def _local_transform(node: dict) -> np.ndarray:
    """The node's 4x4 transform relative to its parent: its matrix, or translation @ rotation @ scale."""
    if node.get("matrix") is not None:
        if len(node["matrix"]) != 16:
            raise ValueError("a node matrix needs 16 values")
        return np.array(node["matrix"], dtype=np.float32).reshape(4, 4).T
    local = np.eye(4, dtype=np.float32)
    t, q, s = node.get("translation"), node.get("rotation"), node.get("scale")
    if t is not None and not np.allclose(t, [0, 0, 0]):
        move = np.eye(4, dtype=np.float32)
        move[:3, 3] = t
        local = move @ local
    if q is not None and not np.allclose(q, [0, 0, 0, 1]):
        local = local @ _rotation(np.asarray(q))
    if s is not None and not np.allclose(s, [1, 1, 1]):
        size = np.eye(4, dtype=np.float32)
        size[0, 0], size[1, 1], size[2, 2] = s
        local = local @ size
    return local


def _triangles(doc, blob, nodes, roots, path):
    """World vertices, faces and the node of each face, depth first with children before their parent."""
    order = []

    def visit(i, parent):
        world = parent @ _local_transform(nodes[i])
        for child in nodes[i].get("children") or []:
            visit(child, world)
        if nodes[i].get("mesh") is not None:
            order.append((i, world))

    for root in roots:
        visit(root, np.eye(4, dtype=np.float32))
    vertices, faces, face_node, offset = [], [], [], 0
    for i, world in order:
        points = []
        for primitive in doc["meshes"][nodes[i]["mesh"]]["primitives"]:
            position = primitive["attributes"].get("POSITION")
            if primitive.get("indices") is not None:
                triangles = _accessor(doc, blob, primitive["indices"]).reshape(-1, 3)
            else:
                triangles = np.arange(doc["accessors"][position]["count"]).reshape(-1, 3)
            count = 0
            if position is not None:
                xyz = _accessor(doc, blob, position)
                if xyz.dtype != np.float32:
                    xyz = xyz.astype(np.float32)
                points.append(xyz)
                count = len(xyz)
            faces.append(triangles.astype(np.uint32) + np.uint32(offset))
            face_node.append(np.full(len(triangles), i, dtype=np.int32))
            offset += count
        if points:
            xyz = np.vstack(points)
            if xyz.shape[1] != 3:
                raise ValueError(f"{path}: vertex positions need 3 components")
            h = np.hstack((xyz, np.ones((len(xyz), 1), dtype=xyz.dtype)))
            h = (world @ h.T).T
            vertices.append(h[:, :3] / h[:, 3][:, np.newaxis])
    if not faces:
        raise ValueError(f"{path}: no triangles")
    return (
        np.vstack(vertices).astype(np.float32, copy=False) if vertices else np.empty((0, 3), np.float32),
        np.vstack(faces),
        np.concatenate(face_node),
    )


def _descendants(nodes, i):
    out = []
    for child in nodes[i].get("children") or []:
        out += [child] + _descendants(nodes, child)
    return out


def _part_ids(nodes, root, face_node, path):
    """Part id and finer part id of each triangle."""
    part, fine = np.zeros(len(face_node), np.int32), np.full(len(face_node), -1, dtype=np.int32)
    covered, ids = np.zeros(len(face_node), bool), set()
    for i in nodes[root].get("children") or []:
        extras = nodes[i].get("extras") or {}
        if "id" not in extras or "label" not in extras:
            raise ValueError(f"{path}: node {nodes[i].get('name')} has no part id and label")
        for child in nodes[i].get("children") or []:
            finer = nodes[child].get("extras")
            if finer is None or "id" not in finer or finer.get("type") == "PartInit":
                continue
            fine[np.isin(face_node, [child] + _descendants(nodes, child))] = int(finer["id"])
        of_part = np.isin(face_node, [i] + _descendants(nodes, i))
        part[of_part], covered[of_part] = int(extras["id"]), True
        ids.add(int(extras["id"]))
    if not covered.all() or len(np.unique(part)) != len(ids):
        raise ValueError(f"{path}: every part needs triangles and every triangle needs a part")
    fine[fine == -1] = part[fine == -1]
    return part, fine
