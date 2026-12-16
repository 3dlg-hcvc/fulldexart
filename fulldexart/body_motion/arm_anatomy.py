"""Arm geometry of the body model: shoulder twist, elbow axes and the fixed hand pose of a stance."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ARM = {
    "left": {"collar": 13, "shoulder": 16, "elbow": 18, "wrist": 20, "hand": (25, 28, 31), "anchors": (20, 25, 28, 31)},
    "right": {
        "collar": 14,
        "shoulder": 17,
        "elbow": 19,
        "wrist": 21,
        "hand": (40, 43, 46),
        "anchors": (21, 40, 43, 46),
    },
}


def accepted_smplx_hand_joint_target(case, side):
    """Wrist and knuckle positions of the episode's accepted grasp, the target of the hand."""
    side = str(side).lower()
    if side not in ARM:
        raise ValueError(f"unknown SMPL-X hand side {side!r}")
    override = case.get("accepted_smplx_hand_joint_target_override_yup")
    if override is not None:
        points = np.asarray(override["points_yup"], np.float64)
        ids = np.asarray(ARM[side]["anchors"], np.int64)
        if points.shape != (len(ids), 3):
            raise ValueError(
                f"accepted hand-joint override must contain wrist plus three MCP targets with shape {(len(ids), 3)}, got {points.shape}"
            )
        override_side = str(override.get("side", side)).lower()
        if override_side != side:
            raise ValueError(f"accepted hand-joint override is {override_side}, not {side}")
        return {
            "path": str(override.get("path", "in_memory_roll_candidate")),
            "coord_system": "right_handed_yup_v1",
            "joint_ids": ids,
            "points_yup": points.copy(),
            "contract": str(override.get("contract", "active_wrist_plus_index_middle_pinky_bases_roll_candidate")),
            "orientation_candidate": dict(override.get("orientation_candidate") or {}),
        }
    path = Path(case["episode_dir"]) / "stage3" / "grasp_pose.npz"
    if not path.exists():
        return None
    grasp_pose = np.load(path, allow_pickle=True)
    coord_system = str(grasp_pose["coord_system"] if "coord_system" in grasp_pose.files else "yup").lower()
    if "yup" not in coord_system and "y-up" not in coord_system:
        raise ValueError(f"accepted grasp joints must be Y-up, got {coord_system!r}")
    joints = np.asarray(grasp_pose["smplx_joints"], np.float64)
    if joints.ndim != 3 or joints.shape[0] != 1 or joints.shape[-1] != 3:
        raise ValueError(f"{path} must contain one accepted SMPL-X joint frame, got {joints.shape}")
    ids = np.asarray(ARM[side]["anchors"], np.int64)
    if ids.max(initial=-1) >= joints.shape[1]:
        raise ValueError(f"{path} lacks active-hand joint ids {ids.tolist()}")
    return {
        "path": path,
        "coord_system": coord_system,
        "joint_ids": ids,
        "points_yup": joints[0, ids].copy(),
        "contract": "active_wrist_plus_index_middle_pinky_bases",
    }


def fixed_hand_pose_inputs(plan, device):
    """The hand poses of a stance as model inputs."""
    import torch

    result = {}
    for name in ("left_hand_pose", "right_hand_pose"):
        if name not in plan:
            continue
        value = np.asarray(plan[name], np.float32)
        if value.ndim > 1:
            value = value[0]
        result[name] = torch.as_tensor(value, device=device).reshape(1, 45)
    return result


COLLISION_VERTICES_PER_PART = 96


def _sample_frames(articulation, k, *, timeline_frames=False):
    """k frames of an articulation, evenly spaced in the part's value (timeline_frames: every frame)."""
    if timeline_frames:
        if int(k) != len(articulation["frames"]):
            raise ValueError("Timeline solve requires exactly one body pose per authored frame")
        return np.arange(int(k), dtype=int)
    values = np.asarray([f["value"] for f in articulation["frames"]], np.float64)
    span = values[-1] - values[0]
    if abs(span) < 1e-09:
        return np.linspace(0, len(values) - 1, k).round().astype(int)
    wanted = values[0] + span * np.linspace(0.0, 1.0, k)
    return np.array([int(np.abs(values - w).argmin()) for w in wanted])


def twist_about(rotvec, axis):
    """Twist (degrees) of rotation vectors about an axis (swing-twist split), differentiable."""
    import torch

    theta = rotvec.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    vector = rotvec * torch.where(theta > 1e-06, torch.sin(half) / theta.clamp(min=1e-06), torch.full_like(theta, 0.5))
    projected = (vector * axis).sum(-1, keepdim=True) * axis
    scalar = torch.cos(half)
    flip = torch.sign(scalar).detach()
    flip = torch.where(flip == 0, torch.ones_like(flip), flip)
    (scalar, projected) = (scalar * flip, projected * flip)
    norm = torch.sqrt((scalar * scalar).sum(-1) + (projected * projected).sum(-1)).clamp(min=1e-09)
    return torch.rad2deg(2.0 * torch.atan2((projected * axis).sum(-1) / norm, scalar[..., 0] / norm))


def elbow_anatomy_axes(model, betas, device, side):
    """Rest axes of an elbow: the forearm and the hinge it bends about."""
    import torch
    from fulldexart.scene.pose_refinement import body_geometry

    side = str(side).lower()
    if side not in ARM:
        raise ValueError(f"unknown anatomical side {side!r}")
    idx = ARM[side]
    with torch.no_grad():
        out = body_geometry(
            torch.zeros(1, 63, device=device),
            torch.zeros(1, 3, device=device),
            torch.zeros(1, 3, device=device),
            {"model": model, "betas": betas},
        )
        joints = out.joints[0, :55]
        forearm = joints[idx["wrist"]] - joints[idx["elbow"]]
        forearm = forearm / forearm.norm().clamp(min=1e-09)
        hinge = torch.tensor([0.0, -1.0 if side == "left" else 1.0, 0.0], device=device, dtype=forearm.dtype)
        hinge = hinge - (hinge * forearm).sum() * forearm
        hinge = hinge / hinge.norm().clamp(min=1e-09)
    return (forearm, hinge)


def shoulder_twist_axis(model, betas, device, side):
    """Axis of the upper arm in the rest pose, from the shoulder to the elbow: the axis the shoulder twists about."""
    import torch
    from fulldexart.scene.pose_refinement import body_geometry

    idx = ARM[side]
    with torch.no_grad():
        out = body_geometry(
            torch.zeros(1, 63, device=device),
            torch.zeros(1, 3, device=device),
            torch.zeros(1, 3, device=device),
            {"model": model, "betas": betas},
        )
        joints = out.joints[0, :55]
        axis = joints[idx["elbow"]] - joints[idx["shoulder"]]
        return axis / axis.norm().clamp(min=1e-09)


def elbow_anatomy(rotvec, rest_forearm, hinge_axis):
    """Elbow rotation vectors as flexion about the hinge, bending away from it (its size) and twist about the forearm
    (degrees).
    """
    import torch

    rv = rotvec.reshape(-1, 3)
    forearm = rest_forearm.reshape(1, 3).expand(len(rv), -1)
    forearm = forearm / forearm.norm(dim=-1, keepdim=True).clamp(min=1e-09)
    hinge = hinge_axis.reshape(1, 3).expand(len(rv), -1)
    hinge = hinge - (hinge * forearm).sum(dim=-1, keepdim=True) * forearm
    hinge = hinge / hinge.norm(dim=-1, keepdim=True).clamp(min=1e-09)
    theta = rv.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    scale = torch.where(theta > 1e-07, torch.sin(half) / theta.clamp(min=1e-09), 0.5 - theta.square() / 48.0)
    q_w = torch.cos(half)
    q_v = rv * scale
    twist_v = (q_v * forearm).sum(dim=-1, keepdim=True) * forearm
    twist_norm = torch.sqrt(q_w.square() + twist_v.square().sum(dim=-1, keepdim=True)).clamp(min=1e-09)
    twist_w = q_w / twist_norm
    twist_v = twist_v / twist_norm
    twist_sign = torch.where(twist_w < 0.0, -1.0, 1.0)
    twist_w = twist_w * twist_sign
    twist_v = twist_v * twist_sign
    swing_w = q_w * twist_w + (q_v * twist_v).sum(dim=-1, keepdim=True)
    swing_v = -q_w * twist_v + twist_w * q_v - torch.cross(q_v, twist_v, dim=-1)
    swing_sign = torch.where(swing_w < 0.0, -1.0, 1.0)
    swing_w = swing_w * swing_sign
    swing_v = swing_v * swing_sign
    swing_v_norm = swing_v.norm(dim=-1, keepdim=True)
    swing_angle = 2.0 * torch.atan2(swing_v_norm, swing_w.clamp(min=1e-09))
    swing_rotvec = swing_v * torch.where(
        swing_v_norm > 1e-07, swing_angle / swing_v_norm.clamp(min=1e-09), torch.full_like(swing_v_norm, 2.0)
    )
    flexion_rad = (swing_rotvec * hinge).sum(dim=-1)
    sideways = swing_rotvec - flexion_rad[:, None] * hinge
    forbidden_swing = torch.rad2deg(sideways.norm(dim=-1))
    flexion = torch.rad2deg(flexion_rad)
    axial_twist = torch.rad2deg(2.0 * torch.atan2((twist_v * forearm).sum(dim=-1), twist_w[:, 0]))
    return (flexion, forbidden_swing, axial_twist)


def _stage_b_motion_payload(plan, result, active_side):
    """A solved stance as the arrays of its file."""
    payload = {
        key: plan_value
        for (key, plan_value) in plan.items()
        if key not in ("body_pose", "global_orient", "transl", "smplx_joints", "smplx_vertices", "smplx_frame_ids")
    }
    side = str(active_side).lower()
    payload.update(
        {
            "body_pose": result["pose"],
            "global_orient": result["global_orient"],
            "transl": result["transl"],
            "sampled_frames": np.asarray(result["frames"]),
            "active_side": np.asarray(side),
            "requested_hand_side": np.asarray(side),
            "source_part_rotation_deg": np.asarray(
                result.get("source_part_rotation_deg", result.get("part_rotation_deg")), dtype=np.float32
            ),
            "target_part_rotation_deg": np.asarray(
                result.get("target_part_rotation_deg", result.get("part_rotation_deg")), dtype=np.float32
            ),
            "grip_roll_path_deg": np.asarray(
                result.get("grip_roll_path_deg", [result.get("grip_roll_deg", 0.0)]), dtype=np.float32
            ),
            "step_schedule_json": np.asarray(json.dumps(result.get("step_schedule") or [])),
            "step_count": np.asarray(result.get("step_count", 0), dtype=np.int32),
        }
    )
    if result.get("coupled_hand") is not None and side + "_hand_pose" in result:
        payload[side + "_hand_pose"] = np.asarray(result[side + "_hand_pose"])
    return payload
