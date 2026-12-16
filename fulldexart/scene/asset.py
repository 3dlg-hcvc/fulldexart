"""An articulated object of an object collection: its mesh files, joints and part hierarchy.

The joints come from the object's articulation file, the part hierarchy from the same file and the part nodes of its segmented
mesh (part_tree), and its size from the mesh.
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
import math
from pathlib import Path
from typing import Optional
from fulldexart.scene import config

GLB_DIMS_SENTINEL = (1.0, 1.0, 1.0)


def _valid_dims(dims: tuple[float, float, float] | None) -> bool:
    if dims is None:
        return False
    return all((isinstance(v, (int, float)) and math.isfinite(float(v)) and (float(v) > 0.0) for v in dims))


def _measure_glb_scene_bounds(glb_path: Path) -> tuple[float, float, float] | None:
    """The (width, depth, height) of the scene graph, node transforms applied."""
    import trimesh

    scene = trimesh.load(str(glb_path), force="scene", process=False)
    bounds = getattr(scene, "bounds", None)
    if bounds is None:
        return None
    ext = bounds[1] - bounds[0]
    dims = (max(float(ext[0]), 0.01), max(float(ext[2]), 0.01), max(float(ext[1]), 0.01))
    return dims if _valid_dims(dims) else None


def _measure_glb_accessor_bounds(glb_path: Path) -> tuple[float, float, float] | None:
    """The same from the bounds of each primitive, without node transforms."""
    import pygltflib
    import numpy as np

    glb = pygltflib.GLTF2().load(str(glb_path))
    gx_min = gy_min = gz_min = float("inf")
    gx_max = gy_max = gz_max = float("-inf")
    found = False
    blob: bytes | None = None
    for mesh in glb.meshes:
        for prim in mesh.primitives:
            pos_idx = prim.attributes.POSITION
            if pos_idx is None:
                continue
            acc = glb.accessors[pos_idx]
            if acc.min and acc.max and (len(acc.min) >= 3) and (len(acc.max) >= 3):
                gx_min = min(gx_min, acc.min[0])
                gx_max = max(gx_max, acc.max[0])
                gy_min = min(gy_min, acc.min[1])
                gy_max = max(gy_max, acc.max[1])
                gz_min = min(gz_min, acc.min[2])
                gz_max = max(gz_max, acc.max[2])
                found = True
            else:
                if blob is None:
                    blob = glb.binary_blob()
                bv = glb.bufferViews[acc.bufferView]
                off = (bv.byteOffset or 0) + (acc.byteOffset or 0)
                raw = np.frombuffer(blob[off : off + acc.count * 12], dtype=np.float32)
                pts = raw.reshape(-1, 3)
                gx_min = min(gx_min, float(pts[:, 0].min()))
                gx_max = max(gx_max, float(pts[:, 0].max()))
                gy_min = min(gy_min, float(pts[:, 1].min()))
                gy_max = max(gy_max, float(pts[:, 1].max()))
                gz_min = min(gz_min, float(pts[:, 2].min()))
                gz_max = max(gz_max, float(pts[:, 2].max()))
                found = True
    if not found or gx_min == float("inf"):
        return None
    dims = (max(gx_max - gx_min, 0.01), max(gz_max - gz_min, 0.01), max(gy_max - gy_min, 0.01))
    return dims if _valid_dims(dims) else None


@lru_cache(maxsize=256)
def measure_glb_dims_with_source(glb_path: Path) -> tuple[tuple[float, float, float], str]:
    """((width, depth, height) in metres, where they were measured) of a mesh file.

    Object files are y-up (x right, y up, z toward the viewer): width, depth and height are the extents along x, z and y. A file
    that cannot be read has the size (1, 1, 1) and the source 'unreadable'.
    """
    errors: list[str] = []
    try:
        dims = _measure_glb_scene_bounds(glb_path)
        if dims is not None:
            return (dims, "scene_bounds")
    except Exception as exc:
        errors.append(f"scene_bounds={exc}")
    try:
        dims = _measure_glb_accessor_bounds(glb_path)
        if dims is not None:
            return (dims, "accessor_bounds")
    except Exception as exc:
        errors.append(f"accessor_bounds={exc}")
    if errors:
        print(f"could not measure {glb_path}: {'; '.join(errors)}")
    return (GLB_DIMS_SENTINEL, "unreadable")


_FIXED_JOINT_TYPES = {"fixed", "free"}


@dataclass
class Articulation:
    """A joint: the part it moves, its axis and origin in the object frame, its range (rad or m) and the parts it hangs on."""

    pid: int
    joint_type: str
    axis: list[float]
    origin: list[float]
    range_min: float = 0.0
    range_max: float = 0.0
    trans_range_min: float | None = None
    trans_range_max: float | None = None
    prismatic_range_min: float | None = None
    prismatic_range_max: float | None = None
    base_pids: list[int] = field(default_factory=list)

    @property
    def is_movable(self) -> bool:
        """Whether the joint moves (neither fixed nor free)."""
        return self.joint_type not in _FIXED_JOINT_TYPES


ARTICULATION_SUFFIXES = (".verified.articulations.json", ".corrected.articulations.json", ".articulations.json")


class ArtiverseAsset:
    """One object of the collection `assets` (a configs/paths.yaml entry): its folder is <collection>/<category>/<source>/<model id>."""

    def __init__(self, category: str, source: str, model_id: str, *, assets: str):
        self.category = category
        self.source = source
        self.model_id = model_id
        self.assets = assets
        self.asset_dir = config.asset_dir(assets, category, source, model_id)
        if not self.asset_dir.exists():
            raise FileNotFoundError(f"Asset not found: {self.asset_dir}")
        self._articulations: Optional[list[Articulation]] = None

    @property
    def segmented_glb(self) -> Path:
        return self.asset_dir / f"{self.model_id}.segmented.glb"

    @property
    def glb(self) -> Path:
        return self.asset_dir / f"{self.model_id}.glb"

    @cached_property
    def glb_dims_info(self) -> tuple[tuple[float, float, float], str]:
        """((width, depth, height), where they were measured), from the segmented mesh or else the plain one."""
        for label, candidate in (("segmented_glb", self.segmented_glb), ("glb", self.glb)):
            if not candidate.exists():
                continue
            (dims, source) = measure_glb_dims_with_source(candidate)
            if source != "unreadable":
                return (dims, f"{label}_{source}")
        return (GLB_DIMS_SENTINEL, "unavailable")

    @property
    def glb_dims(self) -> tuple[float, float, float]:
        """(width, depth, height) in metres."""
        return self.glb_dims_info[0]

    @property
    def glb_dims_source(self) -> str:
        return self.glb_dims_info[1]

    @property
    def articulations(self) -> list[Articulation]:
        if self._articulations is None:
            self._articulations = self._load_articulations()
        return self._articulations

    def _articulation_file(self) -> dict:
        for suffix in ARTICULATION_SUFFIXES:
            p = self.asset_dir / f"{self.model_id}{suffix}"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        return {}

    def _load_articulations(self) -> list[Articulation]:
        return [
            Articulation(
                pid=a["pid"],
                joint_type=a.get("type", "fixed"),
                axis=a.get("axis", [0, 0, 1]),
                origin=a.get("origin", [0, 0, 0]),
                range_min=a.get("rangeMin", 0.0),
                range_max=a.get("rangeMax", 0.0),
                trans_range_min=a.get("transRangeMin"),
                trans_range_max=a.get("transRangeMax"),
                prismatic_range_min=a.get("prismatic_rangeMin"),
                prismatic_range_max=a.get("prismatic_rangeMax"),
                base_pids=a.get("base", []),
            )
            for a in self._articulation_file().get("articulations", [])
        ]

    @property
    def interactive_articulations(self) -> list[Articulation]:
        """The joints that move."""
        return [a for a in self.articulations if a.is_movable]

    @property
    def base_pid(self) -> int:
        """The id of the static root part."""
        return self._articulation_file().get("objectBaseId", 1)

    @cached_property
    def part_parent_by_pid(self) -> dict[int, int]:
        """Child part -> parent part (part_tree.parent_map)."""
        from fulldexart.scene.part_tree import parent_map

        return parent_map(self.segmented_glb)

    def is_descendant_pid(self, child_pid: int, ancestor_pid: int) -> bool:
        cur = int(child_pid)
        ancestor_pid = int(ancestor_pid)
        seen = set()
        while cur in self.part_parent_by_pid and cur not in seen:
            if cur == ancestor_pid:
                return True
            seen.add(cur)
            cur = int(self.part_parent_by_pid[cur])
        return cur == ancestor_pid

    def __repr__(self) -> str:
        n = len(self.interactive_articulations)
        return f"ArtiverseAsset({self.category}/{self.source}/{self.model_id[:8]}... [{n} interactive joints])"
