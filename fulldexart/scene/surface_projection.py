"""The point of a mesh nearest to a hand contact among the faces that oppose the contact."""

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


def project_pins(mesh, points, normals, *, distance_weight, normal_weight):
    """Evaluate all the fitting pins in one trimesh call, preserving face order and ties."""
    fn = np.asarray(mesh.face_normals)
    # Keep the original matrix-vector products so nearly perpendicular
    # faces pass the same strict sign test as oriented_projection.
    rows, ids = np.nonzero(np.stack([fn @ n < 0 for n in normals]))
    sizes = np.bincount(rows, minlength=len(points))
    if not sizes.all():
        raise ValueError("no surface opposes the contact")
    closest = trimesh.triangles.closest_point(mesh.triangles[ids], points[rows])
    score = distance_weight * np.sum((closest - points[rows]) ** 2, axis=1)
    offsets = np.r_[0, sizes.cumsum()]
    best = []
    for normal, start, end in zip(normals, offsets, offsets[1:]):
        local = score[start:end] + normal_weight * (1 + fn[ids[start:end]] @ normal) ** 2
        best.append(start + np.argmin(local))
    return closest[best], ids[best]
