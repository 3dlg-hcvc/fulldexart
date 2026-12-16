"""Where along a part a hand drives its joint best: near the far end of a door's handle it needs less force than near the hinge.

A hand placed on a turning part may slide along the longest direction of the part, keeping its orientation. A place is scored from
samples of the surfaces: how close the contact region lies to the part and how well it faces it, how deep the hand is in the object, also
while the part turns, and how long its lever arm is."""

import numpy as np

PLACES = 21
LEVER_WEIGHT = 0.35
NEAR_M = 0.015  # a hand vertex farther than this from a surface sample is not inside the object there


def surface_samples(vertices, faces, count=6000):
    """(points, normals): `count` samples of a surface, uniform in area, with a fixed seed."""
    tri = np.asarray(vertices)[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    (tri, cross, area) = (a[area > 1e-12] for a in (tri, cross, area))
    if not len(tri):
        raise ValueError("the surface has no area")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tri), count, p=area / area.sum())
    uv = rng.random((count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    pts = tri[idx, 0] + uv[:, 0, None] * (tri[idx, 1] - tri[idx, 0]) + uv[:, 1, None] * (tri[idx, 2] - tri[idx, 0])
    return (pts, cross[idx] / area[idx, None])


def slide_along_part(
    vertices,
    hand_faces,
    contact_faces,
    *,
    target_vertices,
    target_faces,
    object_vertices,
    object_faces,
    axis,
    origin,
    joint_type,
    delta,
    reference_contact,
):
    """The translation that takes a placed hand to the best place along the part, or None when it stays: the part does not turn, is not
    longer in one direction, has no room beside the contact, or no place is better.

    `vertices`, `hand_faces`: the hand; `contact_faces`: its annotated contact triangles; `reference_contact`: the point of the part it was
    placed on; axis, origin, joint_type, delta: the joint (axis a unit vector) and how far it turns (episode_context). All in one frame."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if joint_type not in ("revolute", "continuous"):
        return None
    (points, normals) = surface_samples(target_vertices, target_faces)
    centered = points - points.mean(0)
    (_, spread, directions) = np.linalg.svd(centered, full_matrices=False)
    if spread[0] < 1.5 * spread[1]:
        return None
    hand = np.asarray(vertices, float)
    contact = np.asarray(hand_faces, int)[np.unique(np.asarray(contact_faces, int))]
    pins = np.unique(contact)
    patch = hand[pins]
    along = centered @ directions[0]
    extent = np.ptp(along)
    margin = max(np.ptp((patch - patch.mean(0)) @ directions[0]) / 2, 0.08 * extent)
    (low, high) = np.quantile(along, [0.02, 0.98]) + [margin, -margin]
    if low >= high:
        return None

    part_tree = cKDTree(points)
    (object_vertices, object_faces) = (np.asarray(object_vertices), np.asarray(object_faces))
    whole = surface_samples(object_vertices, object_faces, 10000)
    of_part = cKDTree(np.asarray(target_vertices)).query(object_vertices)[0] < 1e-06
    others = object_faces[~of_part[object_faces].all(axis=1)]
    whole = (*whole, cKDTree(whole[0]))
    rest = None
    if len(others):
        rest = surface_samples(object_vertices, others, 6000)
        rest = (*rest, cKDTree(rest[0]))
    turns = [Rotation.from_rotvec(axis * delta * fraction).as_matrix() for fraction in (0.33, 0.67, 1.0)]
    size = max(np.linalg.norm(np.ptp(patch, axis=0)), 0.01)
    longest = max(float(np.quantile(np.linalg.norm(np.cross(axis, points - origin), axis=1), 0.95)), 1e-06)

    def depth(V, surface):
        """How deep the hand is in a surface: the 98th percentile over its vertices."""
        (samples, outward, tree) = surface
        (distance, i) = tree.query(V)
        inside = np.maximum(-np.sum((V - samples[i]) * outward[i], axis=1), 0)
        inside[distance > NEAR_M] = 0
        return float(np.quantile(inside, 0.98))

    def cost(V):
        gap = max(float(np.mean(part_tree.query(V[face])[0])) for face in contact)
        swept = max([0.0] + [depth(V @ turn.T + (origin - turn @ origin), rest) for turn in turns]) if rest else 0.0
        lever = np.linalg.norm(np.cross(axis, V[pins].mean(0) - origin))
        facing = np.cross(V[contact[:, 1]] - V[contact[:, 0]], V[contact[:, 2]] - V[contact[:, 0]])
        facing /= np.maximum(np.linalg.norm(facing, axis=1)[:, None], 1e-12)
        (_, i) = part_tree.query(V[contact].mean(axis=1))
        opposition = float(np.mean(np.sum(-normals[i] * facing, axis=1)))
        return (
            3 * (gap / size)
            + 8 * (depth(V, whole) / size)
            + 8 * swept / size
            - LEVER_WEIGHT * min(lever / longest, 1.0)
            + 1.5 * (1 - opposition)
        )

    best = (cost(hand), None)
    for x in np.linspace(low, high, PLACES):
        near = np.abs(along - x) < max(0.04 * extent, 0.002)
        if near.sum() >= 10:
            shift = points[near].mean(0) - np.asarray(reference_contact)
            value = cost(hand + shift)
            if value < best[0]:
                best = (value, shift)
    return best[1]


def episode_context(ep, record, scenario, world_matrix, feature):
    """What slide_along_part needs of an episode: the joint in the world (axis, origin, joint_type), how far it moves and the part; None when
    the schema's action does not move a joint. `feature`: grasp_transfer.grasp_feature_for_pid."""
    import json
    from pathlib import Path
    from fulldexart.scene.grasp import part_articulation_transform
    from fulldexart.scene.interaction_program import joint_value

    action = next(n for n in record["program"]["nodes"] if n["id"] == scenario["interaction_action_id"])
    if action["action"] != "articulate":
        return None
    state = json.loads((Path(ep) / "input_state.json").read_text(encoding="utf-8"))
    bound = json.loads((Path(ep) / "bound_program.json").read_text(encoding="utf-8"))
    motion = next(n for n in bound["nodes"] if n["id"] == action["id"])
    joints = state["scene"]["objects"][motion["target"]]["joints"]
    joint = joints[motion["joint"]]
    before = np.eye(4)  # the joints of the same part that come first
    for other in sorted(joints.values(), key=lambda j: (j["index"], j.get("source_coordinate") or 0)):
        if other["id"] == joint["id"]:
            break
        if other["pid"] == joint["pid"]:
            before = before @ part_articulation_transform(other["type"], other["axis"], other["origin"], other["value"])
    M = np.asarray(world_matrix) @ before
    axis = M[:3, :3] @ np.asarray(joint["axis"], float)
    return dict(
        axis=axis / np.linalg.norm(axis),
        origin=M[:3, :3] @ np.asarray(joint["origin"]) + M[:3, 3],
        joint_type=joint["type"],
        delta=joint_value(joint, motion["value"], motion["unit"]) - joint["value"],
        target_vertices=feature["verts"],
        target_faces=feature["faces"],
    )
