"""The rooms of an HSSD scene: the floor polygons of the regions in its scene state (<scene id>.scenestate.json of the HSSD scene states,
paths.yaml `hssd_sstk`), in metres, z up."""

from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from fulldexart import paths

MIN_ROOM_AREA_M2 = 1.5


def polygon_area(points) -> float:
    """Unsigned area of a simple polygon."""
    p = np.asarray(points, dtype=np.float64)[:, :2]
    if len(p) < 3:
        return 0.0
    (x, y) = (p[:, 0], p[:, 1])
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def point_in_polygon(x, y, polygon) -> bool:
    """Whether a ray from the point crosses the outline an odd number of times."""
    p = np.asarray(polygon, dtype=np.float64)[:, :2]
    inside = False
    for (xi, yi), (xj, yj) in zip(p, np.roll(p, 1, axis=0)):
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
    return inside


def _grown(polygon, amount) -> np.ndarray:
    """The outline pushed away from its centroid: it catches an object whose centre lies in the wall it hangs on."""
    p = np.asarray(polygon, dtype=np.float64)[:, :2]
    centre = p.mean(axis=0)
    length = np.linalg.norm(p - centre, axis=1, keepdims=True)
    return centre + (p - centre) * ((length + amount) / np.where(length > 1e-09, length, 1.0))


@dataclass
class HssdRoom:
    """A room of the scene."""

    room_id: str
    room_type: str | None
    floor_polygons: list
    area_m2: float

    def contains_xy(self, x, y, grow=0.0) -> bool:
        return any(point_in_polygon(x, y, _grown(p, grow) if grow else p) for p in self.floor_polygons)


def parse_rooms(scene_id) -> list:
    """Every room of a scene with a floor of at least MIN_ROOM_AREA_M2, largest first."""
    path = Path(paths.get("hssd_sstk")) / f"{scene_id}.scenestate.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: the stance atlas needs the scene state to keep the person in the room of the object")
    arch = json.loads(path.read_text(encoding="utf-8"))["scene"]["arch"]
    floors = {}
    for element in arch.get("elements") or []:
        points = element.get("points") or []
        if element.get("type") == "Floor" and element.get("roomId") and points:
            for ring in points if isinstance(points[0][0], (list, tuple)) else [points]:
                floors.setdefault(element["roomId"], []).append(np.asarray(ring, dtype=np.float64)[:, :2])
    rooms = [
        HssdRoom(
            str(r.get("id")), r.get("type"), floors[str(r.get("id"))], sum(polygon_area(p) for p in floors[str(r.get("id"))])
        )
        for r in arch.get("regions") or []
        if str(r.get("id")) in floors
    ]
    return sorted((r for r in rooms if r.area_m2 >= MIN_ROOM_AREA_M2), key=lambda r: -r.area_m2)
