"""Contact of the feet with the floor: the vertices of the soles, and points of each sole that hold the pose of the foot.

Heights are those of the solver frame, whose floor is at 0 (episode_frame)."""

import numpy as np

FOOT_JOINTS = {"left": (7, 10), "right": (8, 11)}  # SMPL-X: ankle and toes
FOOT_WEIGHT_MIN = 0.4  # a vertex of the foot follows these joints with at least this share of its skinning weight
SOLE_BAND_M = 0.012  # the sole: the vertices of the foot up to this height above its lowest one, on the body in its rest pose
ANCHORS_PER_FOOT = 6


def _spread(points, count) -> list[int]:
    """`count` points that cover a set in the plane: the two farthest apart, the one farthest from their line, then each time the point
    farthest from those already taken."""
    points = np.asarray(points, np.float64)
    distance = np.linalg.norm(points[:, None] - points[None], axis=-1)
    (first, second) = np.unravel_index(int(distance.argmax()), distance.shape)
    edge = points[second] - points[first]
    length = float(np.linalg.norm(edge))
    off_line = np.abs(edge[0] * (points[:, 1] - points[first, 1]) - edge[1] * (points[:, 0] - points[first, 0])) / length
    chosen = [int(first), int(second), int(off_line.argmax())]
    if off_line[chosen[2]] < 0.01:
        raise ValueError("the sole is no wider than a line")
    while len(chosen) < min(count, len(points)):
        nearest = distance[:, chosen].min(axis=1)
        nearest[chosen] = -1.0
        chosen.append(int(nearest.argmax()))
    return chosen


def build_sole_contacts(model, betas, device="cpu") -> dict:
    """The soles of a body: {left, right: {sole_vertex_ids, anchor_vertex_ids}} and both feet together under the same two keys (the
    anchors: ANCHORS_PER_FOOT vertices that cover the sole, left foot first)."""
    import torch
    from fulldexart.scene.pose_refinement import body_geometry

    weights = model.lbs_weights.detach().to(device)
    betas = torch.as_tensor(betas, dtype=weights.dtype, device=device).reshape(1, -1)
    zeros = [torch.zeros(1, n, dtype=weights.dtype, device=device) for n in (63, 3, 3)]
    with torch.no_grad():
        vertices = body_geometry(*zeros, dict(model=model, betas=betas), return_verts=True).vertices[0]
    soles = {}
    for side, joints in FOOT_JOINTS.items():
        foot = torch.nonzero(weights[:, list(joints)].sum(dim=-1) >= FOOT_WEIGHT_MIN).flatten()
        height = vertices[foot, 1]
        sole = foot[height <= height.min() + SOLE_BAND_M]
        anchors = _spread(vertices[sole][:, [0, 2]].cpu().numpy(), ANCHORS_PER_FOOT)
        soles[side] = dict(sole_vertex_ids=sole, anchor_vertex_ids=sole[torch.as_tensor(anchors, device=sole.device)])
    together = {key: torch.cat([soles[side][key] for side in FOOT_JOINTS]) for key in ("sole_vertex_ids", "anchor_vertex_ids")}
    return dict(soles, sole_vertex_ids=torch.unique(together["sole_vertex_ids"]), anchor_vertex_ids=together["anchor_vertex_ids"])


def sole_points(vertices, contacts: dict):
    """The sole anchors (T, 12, 3) of body vertices (T, V, 3), left foot first."""
    return vertices[:, contacts["anchor_vertex_ids"]]
