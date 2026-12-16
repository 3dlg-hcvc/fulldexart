"""Free floor around an object: whether a body fits at a point and a path between two points through free floor."""

from __future__ import annotations
import math
import numpy as np
from fulldexart.scene.room_geometry import (
    point_in_room_layout_xy,
    point_in_room_layout_with_clearance,
    room_layout_triangles,
)


def _free_floor_predicate(scene_metadata: dict, ignore_names: tuple[str, ...] = ()):
    layout = scene_metadata.get("room_layout") or {}
    has_polygon = bool(room_layout_triangles(layout))
    objects = scene_metadata.get("objects") or []

    def is_free(x: float, y: float) -> bool:
        if has_polygon and (not point_in_room_layout_xy(x, y, layout)):
            return False
        for obj in objects:
            name = str(obj.get("name") or "")
            if any((pat and pat in name for pat in ignore_names)):
                continue
            bmin = obj.get("world_bbox_min") or obj.get("aabb_min")
            bmax = obj.get("world_bbox_max") or obj.get("aabb_max")
            if not bmin or not bmax or len(bmin) < 2 or (len(bmax) < 2):
                continue
            if float(bmin[0]) - 0.3 <= x <= float(bmax[0]) + 0.3 and float(bmin[1]) - 0.3 <= y <= float(bmax[1]) + 0.3:
                return False
        return True

    return is_free


def _floor_start_xy(
    scene_metadata: dict, room_centroid_xy: tuple[float, float], ignore_names: tuple[str, ...] = ()
) -> tuple[float, float]:
    is_free = _free_floor_predicate(scene_metadata, ignore_names)
    (cx, cy) = (float(room_centroid_xy[0]), float(room_centroid_xy[1]))
    if is_free(cx, cy):
        return (cx, cy)
    bounds = scene_metadata.get("room_bounds") or {}
    min_x = float(bounds.get("min_x", cx - 3.0))
    max_x = float(bounds.get("max_x", cx + 3.0))
    min_y = float(bounds.get("min_y", cy - 3.0))
    max_y = float(bounds.get("max_y", cy + 3.0))
    best: tuple[float, float] | None = None
    best_d2 = math.inf
    for i in range(48):
        x = min_x + (i + 0.5) * (max_x - min_x) / 48
        for j in range(48):
            y = min_y + (j + 0.5) * (max_y - min_y) / 48
            if not is_free(x, y):
                continue
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = (x, y)
    if best is None:
        raise ValueError("No free floor point found inside the room layout for the Stage 2 start pose.")
    return best


def _segment_is_free(
    p0: tuple[float, float],
    p1: tuple[float, float],
    room_layout: dict | None,
    inflated_aabbs: list[tuple[float, float, float, float]],
) -> bool:
    (dx, dy) = (p1[0] - p0[0], p1[1] - p0[1])
    length = math.hypot(dx, dy)
    n = max(1, int(math.ceil(length / 0.1)))
    has_polygon = bool(room_layout_triangles(room_layout)) if room_layout else False
    for i in range(n + 1):
        t = i / n
        x = p0[0] + t * dx
        y = p0[1] + t * dy
        if has_polygon and (not point_in_room_layout_with_clearance(x, y, room_layout, 0.3)):
            return False
        for x0, y0, x1, y1 in inflated_aabbs:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return False
    return True


def _plan_room_path_xy(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    scene_metadata: dict | None,
    room_layout: dict | None,
    skip_object_names: tuple[str, ...] = (),
) -> list[tuple[float, float]]:
    layout = room_layout or (scene_metadata or {}).get("room_layout") or {}
    objects = (scene_metadata or {}).get("objects") or []
    inflated_aabbs: list[tuple[float, float, float, float]] = []
    for obj in objects:
        if obj.get("name") in skip_object_names or obj.get("factory_type") in skip_object_names:
            continue
        bmin = obj.get("world_bbox_min") or obj.get("aabb_min")
        bmax = obj.get("world_bbox_max") or obj.get("aabb_max")
        if not bmin or not bmax or len(bmin) < 2 or (len(bmax) < 2):
            continue
        inflated_aabbs.append((float(bmin[0]) - 0.3, float(bmin[1]) - 0.3, float(bmax[0]) + 0.3, float(bmax[1]) + 0.3))
    if _segment_is_free(start_xy, end_xy, layout, inflated_aabbs):
        return [start_xy, end_xy]
    triangles = room_layout_triangles(layout)
    if triangles:
        xs = [pt[0] for tri in triangles for pt in tri]
        ys = [pt[1] for tri in triangles for pt in tri]
        (bx0, bx1) = (min(xs) - 0.5, max(xs) + 0.5)
        (by0, by1) = (min(ys) - 0.5, max(ys) + 0.5)
    else:
        bounds = (scene_metadata or {}).get("room_bounds") or {}
        bx0 = float(bounds.get("min_x", -3.0))
        bx1 = float(bounds.get("max_x", 3.0))
        by0 = float(bounds.get("min_y", -3.0))
        by1 = float(bounds.get("max_y", 3.0))
    nx = max(2, int(math.ceil((bx1 - bx0) / 0.2)))
    ny = max(2, int(math.ceil((by1 - by0) / 0.2)))

    def cell_to_xy(i: int, j: int) -> tuple[float, float]:
        return (bx0 + (i + 0.5) * (bx1 - bx0) / nx, by0 + (j + 0.5) * (by1 - by0) / ny)

    def xy_to_cell(x: float, y: float) -> tuple[int, int]:
        return (
            int(np.clip(int((x - bx0) / (bx1 - bx0) * nx), 0, nx - 1)),
            int(np.clip(int((y - by0) / (by1 - by0) * ny), 0, ny - 1)),
        )

    has_polygon = bool(triangles)
    free = np.zeros((nx, ny), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            (x, y) = cell_to_xy(i, j)
            if has_polygon and (not point_in_room_layout_with_clearance(x, y, layout, 0.3)):
                continue
            blocked = False
            for x0, y0, x1, y1 in inflated_aabbs:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    blocked = True
                    break
            if not blocked:
                free[i, j] = True

    def nearest_free_cell(x: float, y: float) -> tuple[int, int] | None:
        (i0, j0) = xy_to_cell(x, y)
        if free[i0, j0]:
            return (i0, j0)
        max_r = max(nx, ny)
        for r in range(1, max_r + 1):
            for di in range(-r, r + 1):
                for dj in (-r, r):
                    (i, j) = (i0 + di, j0 + dj)
                    if 0 <= i < nx and 0 <= j < ny and free[i, j]:
                        return (i, j)
                for dj2 in range(-r + 1, r):
                    for di2 in (-r, r):
                        (i, j) = (i0 + di2, j0 + dj2)
                        if 0 <= i < nx and 0 <= j < ny and free[i, j]:
                            return (i, j)
        return None

    s_cell = nearest_free_cell(*start_xy)
    e_cell = nearest_free_cell(*end_xy)
    if s_cell is None or e_cell is None:
        return [start_xy, end_xy]
    if s_cell == e_cell:
        return [start_xy, end_xy]
    import heapq

    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {s_cell: 0.0}
    open_heap: list[tuple[float, tuple[int, int]]] = []

    def heuristic(c: tuple[int, int]) -> float:
        return math.hypot(c[0] - e_cell[0], c[1] - e_cell[1])

    heapq.heappush(open_heap, (heuristic(s_cell), s_cell))
    closed: set[tuple[int, int]] = set()
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while open_heap:
        (_, current) = heapq.heappop(open_heap)
        if current == e_cell:
            break
        if current in closed:
            continue
        closed.add(current)
        for di, dj in neighbors:
            n = (current[0] + di, current[1] + dj)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n[0], n[1]]:
                continue
            step_cost = math.hypot(di, dj)
            tentative = g_score[current] + step_cost
            if tentative < g_score.get(n, math.inf):
                g_score[n] = tentative
                came_from[n] = current
                heapq.heappush(open_heap, (tentative + heuristic(n), n))
    else:
        return [start_xy, end_xy]
    path_cells: list[tuple[int, int]] = [e_cell]
    cur = e_cell
    while cur != s_cell:
        prev = came_from.get(cur)
        if prev is None:
            return [start_xy, end_xy]
        path_cells.append(prev)
        cur = prev
    path_cells.reverse()
    path_xy = [cell_to_xy(*c) for c in path_cells]
    path_xy[0] = start_xy
    path_xy[-1] = end_xy
    simplified = [path_xy[0]]
    i = 0
    while i < len(path_xy) - 1:
        j = len(path_xy) - 1
        while j > i + 1:
            if _segment_is_free(path_xy[i], path_xy[j], layout, inflated_aabbs):
                break
            j -= 1
        simplified.append(path_xy[j])
        i = j
    return simplified
