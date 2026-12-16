"""The circle of standing positions around the point where the hand touches the part (solver frame, y up)."""

import numpy as np

CIRCLE_FACING_CONTRACT = "root_forward_faces_contact_pivot"


def face_target(root, target):
    """The upright body orientation (axis-angle) whose forward axis (z) points at the target."""
    direction = np.asarray(target, float) - np.asarray(root, float)
    if not np.isfinite(direction).all() or np.linalg.norm(direction[[0, 2]]) < 1e-09:
        raise ValueError("the target is above or below the root")
    return np.array([0.0, np.arctan2(direction[0], direction[2]), 0.0])


def full_arm_length(joints, side):
    """Shoulder to elbow to wrist (m), from SMPL-X joints."""
    if side not in ("left", "right"):
        raise ValueError(f"no {side} arm")
    (shoulder, elbow, wrist) = (17, 19, 21) if side == "right" else (16, 18, 20)
    j = np.asarray(joints, float)
    length = float(np.linalg.norm(j[elbow] - j[shoulder]) + np.linalg.norm(j[wrist] - j[elbow]))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("the arm has no length")
    return length


def circle_root(base_root, pivot, rotation, radius):
    """The body's root moved to `radius` from the pivot and turned about it by `rotation`, at its own height."""
    (base_root, pivot) = (np.asarray(base_root, float), np.asarray(pivot, float))
    offset = base_root - pivot
    old_radius = np.linalg.norm(offset[[0, 2]])
    if old_radius < 1e-09 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("the circle has no radius or the root stands on the pivot")
    offset[[0, 2]] *= radius / old_radius
    moved = rotation @ offset + pivot
    return moved
