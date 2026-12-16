"""Points on the surface of a superquadric mesh."""

import numpy as np
import trimesh


def oriented_projection(mesh, points, normals, *, distance_weight=1.0, normal_weight=0.0):
    """The nearest point among the faces whose normal opposes the hand's surface normal, so that a hand that goes through a thin
    primitive keeps its side. Distance and normal weights select by the same energy as the fit (default: the nearest only).
    """
    nearest = []
    face_ids = []
    for point, normal in zip(points, normals):
        ids = np.flatnonzero(mesh.face_normals @ normal < 0)
        if not len(ids):
            raise ValueError("no surface opposes the contact")
        closest = trimesh.triangles.closest_point(mesh.triangles[ids], np.broadcast_to(point, (len(ids), 3)))
        score = distance_weight * np.sum((closest - point) ** 2, axis=1)
        if normal_weight:
            score = score + normal_weight * (1 + mesh.face_normals[ids] @ normal) ** 2
        best = np.argmin(score)
        nearest.append(closest[best])
        face_ids.append(ids[best])
    return (np.asarray(nearest), np.asarray(face_ids))
