"""The room of an episode (stage1/scene_metadata.json): its outline, room_layout with the floor as triangles (triangles_xy) in the scene, and
what stands in it."""

from __future__ import annotations

import json
from pathlib import Path

TOUCHES = 1e-08
AROUND_ROOM_M = 0.35  # an object belongs to the room when it lies within the room's bounds widened by this,
MIN_SHARE = 0.2  # with at least this share of its footprint or with its centre


def room_layout_triangles(room_layout: dict | None) -> list:
    """The triangles of the floor, [[x, y] x 3]; none without a layout."""
    return (room_layout or {}).get("triangles_xy") or []


def _in_triangle(x, y, triangle) -> bool:
    ((x1, y1), (x2, y2), (x3, y3)) = triangle
    area = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(area) < TOUCHES:
        return False
    a = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / area
    b = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / area
    return a >= -TOUCHES and b >= -TOUCHES and 1.0 - a - b >= -TOUCHES


def point_in_room_layout_xy(x: float, y: float, room_layout: dict | None) -> bool:
    """Whether a point lies in the room."""
    return any(_in_triangle(x, y, triangle) for triangle in room_layout_triangles(room_layout))


def point_in_room_layout_with_clearance(x: float, y: float, room_layout: dict | None, clearance: float) -> bool:
    """Whether a point lies in the room with about `clearance` to its walls: it and eight points around it are inside."""
    d = clearance * 0.7
    around = [
        (0.0, 0.0),
        (clearance, 0.0),
        (-clearance, 0.0),
        (0.0, clearance),
        (0.0, -clearance),
        (d, d),
        (d, -d),
        (-d, d),
        (-d, -d),
    ]
    return all(point_in_room_layout_xy(x + dx, y + dy, room_layout) for (dx, dy) in around)


def _stands_in_room(item: dict, bounds: dict, room_layout: dict | None) -> bool:
    ((x0, y0), (x1, y1)) = (item["world_bbox_min"][:2], item["world_bbox_max"][:2])
    (left, right) = (bounds["min_x"] - AROUND_ROOM_M, bounds["max_x"] + AROUND_ROOM_M)
    (front, back) = (bounds["min_y"] - AROUND_ROOM_M, bounds["max_y"] + AROUND_ROOM_M)
    shared = max(0.0, min(x1, right) - max(x0, left)) * max(0.0, min(y1, back) - max(y0, front))
    centre = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    if shared / max(1e-06, (x1 - x0) * (y1 - y0)) < MIN_SHARE and not (left <= centre[0] <= right and front <= centre[1] <= back):
        return False
    footprint = [centre, (x0, y0), (x0, y1), (x1, y0), (x1, y1)]
    return not room_layout_triangles(room_layout) or any(point_in_room_layout_xy(x, y, room_layout) for (x, y) in footprint)


def room_metadata(episode_dir) -> dict:
    """The description of the episode's room (room_bounds, room_layout, objects with their boxes) with the objects of this room only and the
    target object where it was placed."""
    metadata = json.loads((Path(episode_dir) / "stage1" / "scene_metadata.json").read_text(encoding="utf-8"))
    placed = json.loads((Path(episode_dir) / "accepted_iteration.json").read_text(encoding="utf-8"))
    target = dict(name=placed["object_name"], factory_type=placed["category"])
    target.update({k: [float(v) for v in placed[k]] for k in ("world_bbox_min", "world_bbox_max")})
    (bounds, layout) = (metadata["room_bounds"], metadata.get("room_layout"))
    return dict(metadata, objects=[o for o in metadata["objects"] if _stands_in_room(o, bounds, layout)] + [target])
