"""How well contacts drive a joint."""

import torch


def motion_drive_cos(points, hand_normals, object_normals, axis, origin, delta, joint_type):
    """The cosine between each contact's push and the motion of its point as the joint moves."""
    axis = axis / axis.norm().clamp_min(1e-09)
    if joint_type in ("revolute", "continuous"):
        velocity = torch.linalg.cross(axis.expand_as(points), points - origin, dim=1)
    elif joint_type == "prismatic":
        velocity = axis.expand_as(points)
    else:
        raise ValueError("Motion contact objective needs a resolved articulated joint")
    velocity = velocity * (1.0 if delta > 0 else -1.0 if delta < 0 else 0.0)
    velocity = velocity / velocity.norm(dim=1, keepdim=True).clamp_min(1e-09)
    return torch.minimum((hand_normals * velocity).sum(dim=1), (-object_normals * velocity).sum(dim=1)).max()


def opposition_motion_cos(centers, axis, origin, delta, joint_type):
    """How far an opposition lines up with the motion of the part at the grasp (absolute cosine: either side of the grasp can drive, the
    other supports).
    """
    axis = axis / axis.norm().clamp_min(1e-09)
    midpoint = centers.mean(0)
    velocity = (
        torch.linalg.cross(axis, midpoint - origin)
        if joint_type in ("revolute", "continuous")
        else axis
        if joint_type == "prismatic"
        else None
    )
    if velocity is None:
        raise ValueError("Unsupported articulated joint")
    velocity = velocity * float(delta)
    direction = centers[1] - centers[0]
    return ((direction * velocity).sum() / (direction.norm() * velocity.norm()).clamp_min(1e-12)).abs()
