"""The frame an episode is solved in: y up, right-handed, in metres, with its origin on the floor in the middle of the room.

The scene and the object of an episode are z up; the body, the solvers and the motions are y up in this frame. It is recorded in
stage2/manipulation_frame.json: room_centroid_bl (x and y of its origin in the scene), floor_z_bl (the height of the floor) and
solver_frame (its name)."""

from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

RIGHT_HANDED_YUP = "right_handed_yup_v1"


def frame_metadata_path(episode_dir) -> Path:
    """The frame file of an episode."""
    return Path(episode_dir).resolve() / "stage2/manipulation_frame.json"


@lru_cache(maxsize=None)
def _read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_room_frame(path) -> tuple[list[float], float]:
    """([x, y], height of the floor) of a frame file, read once per process."""
    frame = _read(str(path))
    (x, y) = frame["room_centroid_bl"]
    return ([float(x), float(y)], float(frame["floor_z_bl"]))


def world_to_solver(episode_dir) -> np.ndarray:
    """The transform (4x4) from the scene of an episode to its frame: (x, y, z) -> (x - cx, z - floor, cy - y)."""
    ((cx, cy), floor) = load_room_frame(frame_metadata_path(episode_dir))
    return np.array([[1, 0, 0, -cx], [0, 0, 1, -floor], [0, -1, 0, cy], [0, 0, 0, 1.0]])


def points_to_solver(episode_dir, points) -> np.ndarray:
    """Points (..., 3) of the scene of an episode in its frame."""
    ((cx, cy), floor) = load_room_frame(frame_metadata_path(episode_dir))
    points = np.asarray(points, np.float64)
    return np.stack([points[..., 0] - cx, points[..., 2] - floor, -(points[..., 1] - cy)], axis=-1)
