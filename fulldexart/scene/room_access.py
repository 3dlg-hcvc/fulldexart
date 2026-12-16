"""Whether a person can stand at a place and reach the object from there: no wall between the shoulder and the hand, and free floor to
arrive on.

A straight line from the shoulder above the place to each wrist position must cross no wall; its last WRIST_CLEARANCE_M are left out, as
a wrist may touch a wall. Door and window openings are holes in the walls, and furniture does not count: an arm reaches over a counter.
The floor counts as free where a disc of BODY_RADIUS_M fits between everything up to head height; the place must lie within NEAR_M of a
connected free region long enough to walk in from."""

from pathlib import Path

import numpy as np

HALF_SIZE_M = 3.2  # the square around the object that is read
CELL_M = 0.05
LOW_M, HIGH_M = 0.05, 1.7  # what blocks the floor: everything between these heights
BODY_RADIUS_M = 0.15
NEAR_M = 0.45
WALK_M = 0.5  # the shortest way in
WRIST_CLEARANCE_M = 0.05
SHOULDERS = [16, 17]  # SMPL-X


def segment_crossings(start, end, triangles) -> np.ndarray:
    """How many of the triangles (n, 3, 3) each segment start -> end (k, 3) crosses."""
    count = np.zeros(len(start), int)
    if not len(triangles):
        return count
    (a, e1, e2) = (triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    step = max(1, 4000000 // len(triangles))
    for k in range(0, len(start), step):
        way = (end - start)[k : k + step, None, :]
        p = np.cross(way, e2[None])
        det = np.sum(e1[None] * p, -1)
        crosses = np.abs(det) > 1e-09
        inverse = np.where(crosses, 1.0 / np.where(crosses, det, 1.0), 0.0)
        to = start[k : k + step, None, :] - a[None]
        u = np.sum(to * p, -1) * inverse
        q = np.cross(to, e1[None])
        v = np.sum(way * q, -1) * inverse
        along = np.sum(e2[None] * q, -1) * inverse
        count[k : k + step] = (crosses & (u >= 0) & (v >= 0) & (u + v <= 1) & (along >= 0) & (along <= 1)).sum(1)
    return count


class RoomAccess:
    """The walls and the free floor of an episode's room around `centre_xy`. Points are given in the episode world (z up)."""

    def __init__(self, episode, centre_xy):
        from scipy import ndimage
        from fulldexart.scene.episode_frame import points_to_solver
        from fulldexart.scene.episode_object import load_object
        from fulldexart.scene.scene_environment_collision import room_frame, room_meshes

        self.episode = Path(episode)
        self.floor_z = float(room_frame(episode)[1])
        centre = points_to_solver(episode, [centre_xy[0], centre_xy[1], self.floor_z])
        low = np.array([centre[0] - HALF_SIZE_M, -1.0, centre[2] - HALF_SIZE_M])
        high = np.array([centre[0] + HALF_SIZE_M, 4.0, centre[2] + HALF_SIZE_M])
        (walls, furniture) = ([], [])
        for above, name, vertices, faces in room_meshes(episode):
            triangles = vertices[faces]
            triangles = triangles[np.all((triangles.max(1) >= low) & (triangles.min(1) <= high), axis=1)]
            if len(triangles):
                (walls if ".wall" in above[0] or ".wall" in name else furniture).append(triangles)
        wall = np.concatenate(walls) if walls else np.zeros((0, 3, 3))
        normal = np.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0])
        steep = np.abs(normal[:, 1] / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)) < 0.5
        self.walls = wall[steep]
        self.has_walls = bool(len(self.walls))
        self.origin = centre[[0, 2]] - HALF_SIZE_M
        self.n = int(round(2 * HALF_SIZE_M / CELL_M)) + 1
        blocked = np.zeros((self.n, self.n), bool)
        parts = load_object(self.episode / "stage3")["part_world"].items()
        for triangles in [
            *walls,
            *furniture,
            *(points_to_solver(episode, v)[np.asarray(f, np.int64)] for (pid, (v, f)) in parts if int(pid) < 10000 and len(f)),
        ]:
            self._block(blocked, triangles)
        clearance = ndimage.distance_transform_edt(~blocked) * CELL_M
        (regions, _) = ndimage.label(clearance >= BODY_RADIUS_M, structure=np.ones((3, 3), bool))
        free = np.zeros(regions.shape, bool)
        for k, (rows, columns) in enumerate(ndimage.find_objects(regions), 1):
            if CELL_M * float(np.hypot(rows.stop - rows.start, columns.stop - columns.start)) >= WALK_M + NEAR_M:
                free[rows, columns] |= regions[rows, columns] == k
        self._to_floor = ndimage.distance_transform_edt(~free) * CELL_M if free.any() else np.full(regions.shape, np.inf)
        with np.load(self.episode / "stage2/manipulation_seed_motion.npz", allow_pickle=True) as z:
            self.shoulder_m = float(np.asarray(z["smplx_joints"])[0][SHOULDERS, 1].mean())

    def _cells(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The floor cells of points (solver frame), and which of them are on the grid."""
        cells = np.floor((points[:, [0, 2]] - self.origin) / CELL_M).astype(int)
        return (cells, (cells >= 0).all(1) & (cells < self.n).all(1))

    def _block(self, blocked, triangles) -> None:
        """Mark the cells under the part of a surface between LOW_M and HIGH_M, from its corners and random points on it."""
        y = triangles[:, :, 1]
        triangles = triangles[(y.max(1) >= LOW_M) & (y.min(1) <= HIGH_M)]
        if not len(triangles):
            return
        sides = (triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        area = 0.5 * np.linalg.norm(np.cross(*sides), axis=1)
        rows = np.repeat(np.arange(len(triangles)), np.maximum((area / (0.4 * CELL_M) ** 2).astype(int), 1))
        u = np.random.default_rng(0).random((len(rows), 2))
        outside = u.sum(1) > 1
        u[outside] = 1 - u[outside]
        t = triangles[rows]
        points = np.concatenate(
            [t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + u[:, 1:] * (t[:, 2] - t[:, 0]), triangles.reshape(-1, 3)]
        )
        (cells, inside) = self._cells(points[(points[:, 1] >= LOW_M) & (points[:, 1] <= HIGH_M)])
        blocked[cells[inside, 0], cells[inside, 1]] = True

    def _standing(self, xy) -> np.ndarray:
        from fulldexart.scene.episode_frame import points_to_solver

        xy = np.asarray(xy, float).reshape(-1, 2)
        return points_to_solver(self.episode, np.c_[xy, np.full(len(xy), self.floor_z)])

    def line_ok(self, xy, wrists) -> np.ndarray:
        """Per place: no wall between the shoulder there and any of the wrist positions (all of them when the room has no walls)."""
        from fulldexart.scene.episode_frame import points_to_solver

        shoulder = self._standing(xy)
        shoulder[:, 1] = self.shoulder_m
        ok = np.ones(len(shoulder), bool)
        if self.has_walls:
            for wrist in points_to_solver(self.episode, np.asarray(wrists, float).reshape(-1, 3)):
                way = shoulder - wrist
                end = wrist + way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-09) * WRIST_CLEARANCE_M
                ok &= segment_crossings(shoulder, end, self.walls) == 0
        return ok

    def floor_ok(self, xy) -> np.ndarray:
        """Per place: free floor to walk in from within NEAR_M."""
        (cells, inside) = self._cells(self._standing(xy))
        cells = np.clip(cells, 0, self.n - 1)
        return inside & (self._to_floor[cells[:, 0], cells[:, 1]] <= NEAR_M)

    def mask(self, xy, wrists) -> np.ndarray:
        """Per place: both."""
        return self.line_ok(xy, wrists) & self.floor_ok(xy)
