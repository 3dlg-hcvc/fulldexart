"""The pressing rule for kinematic hands (supplement, "Finger forces"), and the skin the simulated hand takes from the motion.

Per side, frame and finger: the finger presses (gate 1) while a vertex of it on the evaluated hand surface is within `distance` of
the part, the gate ramping over `ramp` frames for a full swing; the replay closes a pressing finger's joint targets along their
flexion axes so that the finger presses with a fraction of its digit's force limit. The simulated skin is linear blend skinning of
the bind hand; when the evaluated surface has pose correctives, their mean offset over the frames in which the hand touches the
part is added to the bind vertices, so the skin matches the evaluated surface where contact happens.
"""
import numpy as np
from scipy.spatial.transform import Rotation

FINGER_LINKS = {"index": (1, 2, 3), "middle": (4, 5, 6), "little": (7, 8, 9), "ring": (10, 11, 12), "thumb": (13, 14, 15)}   # rig links


def part_poses(axis, pivot, part_T0, q, revolute):
    """world poses of the part at joint values q (relative to its start pose part_T0), one frame at a time."""
    axis, pivot, T0 = np.asarray(axis, float), np.asarray(pivot, float), np.asarray(part_T0, float)
    axis = axis / np.linalg.norm(axis)
    out = []
    for qi in np.asarray(q, float):
        M = np.eye(4)
        if revolute:
            R = Rotation.from_rotvec(axis * qi).as_matrix()
            M[:3, :3], M[:3, 3] = R, pivot - R @ pivot
        else:
            M[:3, 3] = axis * qi
        out.append(M @ T0)
    return np.array(out)


def gates(dist, distance, ramp):
    """(T, 5) rate-limited pressing gates and the raw ones, from per-frame finger distances to the part (T, 5)."""
    raw = (dist <= distance).astype(float)
    g = np.zeros_like(raw)
    for t in range(len(raw)):
        prev = g[t - 1] if t else raw[0]
        g[t] = np.clip(raw[t], prev - 1.0 / ramp, prev + 1.0 / ramp)
    return g, raw


def finger_distances(grid, poses, surface, skin_weights):
    """(T, 5) per finger (index, middle, little, ring, thumb), the signed distance of its nearest surface vertex to the part."""
    link = np.asarray(skin_weights).argmax(1)
    dist = np.full((len(surface), 5), np.inf)
    for t in range(len(surface)):
        d = grid.sdf(poses[t], surface[t])
        for j, links in enumerate(FINGER_LINKS.values()):
            dist[t, j] = d[np.isin(link, links)].min()
    return dist


def pressing_and_skin(grid, poses, surface, offsets, geo, use_correctives, fallback, distance, ramp):
    """(gates (T, 5) float32, bind vertices of the simulated skin) of one hand. surface / offsets: the evaluated hand surface and
    its pose-corrective offsets per frame (T, 778, 3); fallback: the frames that stand for contact when the hand never touches."""
    dist = finger_distances(grid, poses, surface, geo["skin_weights"])
    g, raw = gates(dist, distance, ramp)
    touch = raw.any(1)
    if not touch.any():
        touch = np.asarray(fallback, bool).copy()
        if not touch.any():
            touch[:] = True
    corr = offsets[touch].mean(0) if use_correctives else np.zeros_like(offsets[0])
    return g.astype(np.float32), geo["hand_vertices"] + corr
