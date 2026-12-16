"""The body at the moment of contact (arm inverse kinematics to the hand of a placed grasp), and geometry other stages share: the
transform of a part at a joint value, SMPL-X forward kinematics, motion files.

Frames: the scene is z-up; SMPL-X parameters, joints and vertices are y-up, centred on the room (world_to_yup); part vertices of an
object file are in its own y-up frame. Motion files hold body_pose (N, 63), global_orient (N, 3), transl (N, 3), left_hand_pose and
right_hand_pose (N, 45) in axis-angle radians, the SMPL-X joints of every frame and the vertices of a few (smplx_frame_ids).
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Sequence
import numpy as np

ARM_JOINTS = {"left": (12, 15, 17, 19), "right": (13, 16, 18, 20)}  # body_pose index of collar, shoulder, elbow, wrist
SPINE_JOINTS = (2, 5, 8)
WRIST = {"left": 20, "right": 21}  # SMPL-X joint
KNUCKLES = {"left": (28, 25, 31), "right": (43, 40, 46)}  # SMPL-X joints at the base of the middle, index and little finger
CONVERGED_M = 0.003
CONVERGED_DEG = 3.0
_ROTATIONAL_JOINT_TYPES = {"revolute", "continuous", "cylindrical", "screw", "universal"}


def world_to_yup(point_zup, room_centroid, floor_z):
    """A point of the scene (z-up) in the body's coordinates: y-up, right-handed, centred on the room, the floor at 0."""
    p = np.asarray(point_zup, dtype=np.float64)
    return np.array([p[0] - float(room_centroid[0]), p[2] - float(floor_z), -(p[1] - float(room_centroid[1]))], dtype=np.float64)


def direction_zup_to_yup(d_zup):
    """A direction through world_to_yup (no translation)."""
    d = np.asarray(d_zup, dtype=np.float64)
    return np.array([d[0], d[2], -d[1]], dtype=np.float64)


def _rotation_matrix_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / n
    (c, s) = (math.cos(angle), math.sin(angle))
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def part_articulation_transform(
    joint_type: str, axis: Sequence[float], origin: Sequence[float], value: float, *, translation_value: float = 0.0
) -> np.ndarray:
    """4x4 transform of the part in the object's own frame at the joint value `value` (rad or m), from its pose in the object file.

    prismatic: along the axis; revolute and continuous: about the axis through the origin; screw and cylindrical: the same rotation
    and `translation_value` along the axis; fixed and free: identity.
    """
    T = np.eye(4, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    if joint_type == "prismatic":
        n = float(np.linalg.norm(axis))
        if n < 1e-12:
            return T
        T[:3, 3] = axis / n * float(value)
        return T
    if joint_type in _ROTATIONAL_JOINT_TYPES:
        R = _rotation_matrix_axis_angle(axis, float(value))
        T[:3, :3] = R
        T[:3, 3] = origin - R @ origin
        if joint_type in {"screw", "cylindrical"} and abs(float(translation_value)) > 1e-12:
            n = float(np.linalg.norm(axis))
            if n > 1e-12:
                T[:3, 3] = T[:3, 3] + axis / n * float(translation_value)
        return T
    return T


def _arm_rest(smplx_model, betas, side):
    """The rest joints of a body shape and the joint chain from the pelvis to the wrist. The arm solve needs these joints only, so the
    vertices are never skinned."""
    import torch
    from smplx.lbs import blend_shapes, vertices2joints

    betas = betas.to(dtype=smplx_model.v_template.dtype)
    expression = betas.new_zeros((1, int(smplx_model.num_expression_coeffs)))
    with torch.no_grad():
        dirs = torch.cat([smplx_model.shapedirs, smplx_model.expr_dirs], dim=-1)
        shaped = smplx_model.v_template.unsqueeze(0) + blend_shapes(torch.cat([betas, expression], dim=-1), dirs)
        rest = vertices2joints(smplx_model.J_regressor, shaped)
    (chain, joint) = ([], WRIST[side])
    while joint >= 0:
        chain.insert(0, joint)
        joint = int(smplx_model.parents[joint])
    return (rest, smplx_model.pose_mean.detach().reshape(55, 3)[:22], chain)


def _wrist_and_knuckles(body_pose, global_orient, transl, rest, pose_mean, chain, side):
    """The positions of the wrist and of the middle, index and little finger bases for a body pose, differentiable in it."""
    import torch
    from smplx.lbs import batch_rodrigues

    local = torch.cat([global_orient.reshape(1, 1, 3), body_pose.reshape(1, 21, 3)], dim=1) + pose_mean.unsqueeze(0)
    rotations = batch_rodrigues(local[:, chain].reshape(-1, 3)).reshape(1, len(chain), 3, 3)
    (position, rotation) = (rest[:, chain[0]], rotations[:, 0])
    for k, (parent, child) in enumerate(zip(chain[:-1], chain[1:]), 1):
        position = position + torch.matmul(rotation, (rest[:, child] - rest[:, parent]).unsqueeze(-1)).squeeze(-1)
        rotation = torch.matmul(rotation, rotations[:, k])
    out = [position + transl]
    for j in KNUCKLES[side]:
        out.append(position + torch.matmul(rotation, (rest[:, j] - rest[:, chain[-1]]).unsqueeze(-1)).squeeze(-1) + transl)
    return [p[0] for p in out]


def solve_arm_ik(
    smplx_model, body_pose, global_orient, transl, betas, side, wrist, palm_forward, across_knuckles, *, device="cuda"
):
    """The body pose (63) whose spine and arm bring the wrist to `wrist`, the middle finger's base along `palm_forward` from it and the
    knuckles (index to little finger) along `across_knuckles`.

    The loss is the squared wrist error, the two direction errors and a small penalty on leaving the initial pose. Adam fits the
    position alone first, then L-BFGS fits everything: oriented from the start, the forearm would twist before the shoulder and the
    elbow are near the target."""
    import torch

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    smplx_model = smplx_model.to(dev).eval()

    def tensor(x):
        return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev)

    def unit(x):
        v = np.asarray(x, dtype=np.float32)
        return tensor(v / float(np.linalg.norm(v)))

    (pose, orient, shift) = (
        tensor(body_pose).view(21, 3).clone(),
        tensor(global_orient).unsqueeze(0),
        tensor(transl).unsqueeze(0),
    )
    (target, palm, across) = (tensor(wrist), unit(palm_forward), unit(across_knuckles))
    joints = sorted((*SPINE_JOINTS, *ARM_JOINTS[side]))
    free = pose[joints].clone().detach().requires_grad_(True)
    initial = free.detach().clone()
    chain = _arm_rest(smplx_model, tensor(betas).unsqueeze(0), side)

    def hand():
        full = pose.clone()
        full[joints] = free
        (wrist_at, middle, index, little) = _wrist_and_knuckles(full, orient, shift, *chain, side)
        (along, over) = (middle - wrist_at, little - index)
        return (wrist_at, (along / (along.norm() + 1e-08) * palm).sum(), (over / (over.norm() + 1e-08) * across).sum())

    def loss(oriented):
        (wrist_at, cos_palm, cos_across) = hand()
        total = (wrist_at - target).pow(2).sum()
        if oriented:
            total = total + 0.5 * (1.0 - cos_palm) + 0.5 * (1.0 - cos_across)
        return total + 0.0001 * (free - initial).pow(2).sum()

    def converged(oriented):
        with torch.no_grad():
            (wrist_at, cos_palm, cos_across) = hand()
            near = float(torch.linalg.norm(wrist_at - target)) <= CONVERGED_M
            return near and (not oriented or min(float(cos_palm), float(cos_across)) >= math.cos(math.radians(CONVERGED_DEG)))

    adam = torch.optim.Adam([free], lr=0.05)
    for step in range(384):
        adam.zero_grad()
        loss(False).backward()
        adam.step()
        if step % 4 == 3 and converged(False):
            break
    lbfgs = torch.optim.LBFGS([free], lr=1.0, max_iter=10, history_size=15, tolerance_grad=1e-07, tolerance_change=1e-09)

    def closure():
        lbfgs.zero_grad()
        value = loss(True)
        value.backward()
        return value

    for _ in range(32):
        try:
            lbfgs.step(closure)
        except RuntimeError:
            break
        if converged(True):
            break
    pose[joints] = free.detach()
    return canonicalize_axis_angle(pose.view(63).cpu().numpy()).astype(np.float32)


def pose_at_contact(grasp_npz, seed_npz, smplx_model, betas, *, room_centroid, floor_z, device="cuda"):
    """The body holding the placed grasp: the seed's body with the arm solved for the wrist and palm of the hand in `grasp_npz`
    (stage3/grounded_grasp/mano_world.npz) and that hand's fingers -> one-frame arrays body_pose, global_orient, transl,
    left_hand_pose, right_hand_pose (y-up, centred on the room)."""
    grasp = np.load(grasp_npz, allow_pickle=True)
    seed = np.load(seed_npz, allow_pickle=True)
    side = "right" if bool(grasp["is_rhand"]) else "left"
    body = {
        k: np.asarray(seed[k][-1], np.float32)
        for k in ("body_pose", "global_orient", "transl", "left_hand_pose", "right_hand_pose")
    }
    axes = []
    for k in ("palm_forward_world_zup", "across_knuckles_world_zup"):
        axis = np.asarray(grasp[k], np.float64).reshape(3)
        axes.append(direction_zup_to_yup(axis / (np.linalg.norm(axis) + 1e-12)))
    wrist = world_to_yup(np.asarray(grasp["wrist_world"], np.float64).reshape(3), room_centroid, floor_z)
    body["body_pose"] = solve_arm_ik(
        smplx_model, body["body_pose"], body["global_orient"], body["transl"], betas, side, wrist, *axes, device=device
    )
    relaxed = getattr(smplx_model, f"{side}_hand_mean").detach().cpu().numpy()
    body[f"{side}_hand_pose"] = np.asarray(grasp["hand_pose"], np.float32).reshape(45) - np.asarray(relaxed, np.float32).reshape(
        45
    )
    return {k: v[None] for (k, v) in body.items()}


def canonicalize_axis_angle(value: np.ndarray) -> np.ndarray:
    """The same rotations as axis-angle vectors of at most 180 degrees.

    The optimizer may end at an equivalent vector of several turns, which a pose prior or an interpolation would misread.
    """
    from scipy.spatial.transform import Rotation

    array = np.asarray(value)
    shape = array.shape
    if not shape or shape[-1] % 3:
        raise ValueError(f"axis-angle payload must end in 3J values, got {shape}")
    return Rotation.from_rotvec(array.reshape(-1, 3)).as_rotvec().reshape(shape)


def pin_kinematic_tree_to_host(model):
    """Keep the parent table of a SMPL-X or MANO model on the CPU -> the model.

    smplx reads the table one joint at a time in a Python loop; on the GPU each read waits for the queue, which doubles the time of a
    forward pass. The table is only an index, so the results are the same. It is stored as a plain attribute, so that moving the
    model does not take it along.
    """
    parents = getattr(model, "parents", None)
    if parents is None:
        return model
    model._buffers.pop("parents", None)
    model.parents = parents.detach().cpu()
    return model


def match_smplx_beta_width(smplx_model, betas: np.ndarray) -> np.ndarray:
    """Shape coefficients cut or zero-padded to the number the model takes (the coefficients share one basis)."""
    source = np.asarray(betas, dtype=np.float32)
    if source.ndim == 0:
        source = source.reshape(1)
    expected = int(smplx_model.num_betas)
    result = np.zeros((*source.shape[:-1], expected), np.float32)
    shared = min(int(source.shape[-1]), expected)
    result[..., :shared] = source[..., :shared]
    return result


def smplx_forward_full(
    smplx_model,
    body_pose,
    global_orient,
    transl,
    betas,
    left_hand_pose,
    right_hand_pose,
    *,
    vertex_frame_ids: Sequence[int],
    device: str = "cuda",
) -> dict:
    """The SMPL-X joints of every frame, and the vertices of the frames `vertex_frame_ids`."""
    import torch

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = smplx_model.to(device).eval()
    frames = sorted({int(i) for i in vertex_frame_ids})
    parameters = dict(
        body_pose=body_pose,
        global_orient=global_orient,
        transl=transl,
        left_hand_pose=left_hand_pose,
        right_hand_pose=right_hand_pose,
        leye_pose=np.zeros((len(body_pose), 3)),
        reye_pose=np.zeros((len(body_pose), 3)),
    )
    shape = torch.from_numpy(match_smplx_beta_width(model, betas).reshape(1, -1)).to(device)
    (joints, vertices) = ([], [])
    with torch.no_grad():
        for i in range(len(body_pose)):
            out = model(
                betas=shape,
                return_verts=True,
                **{k: torch.from_numpy(np.asarray(v[i : i + 1], np.float32)).to(device) for (k, v) in parameters.items()},
            )
            joints.append(out.joints[0].cpu().numpy())
            if i in frames:
                vertices.append(out.vertices[0].cpu().numpy())
    return {
        "smplx_joints": np.stack(joints),
        "smplx_vertices": np.stack(vertices),
        "smplx_faces": np.asarray(model.faces, dtype=np.int32),
        "smplx_frame_ids": np.asarray(frames, dtype=np.int32),
    }


def write_motion_npz(
    out_path: Path,
    *,
    body_pose: np.ndarray,
    global_orient: np.ndarray,
    transl: np.ndarray,
    left_hand_pose: np.ndarray,
    right_hand_pose: np.ndarray,
    fps: float,
    backend: str,
    smplx_extras: dict | None = None,
    coord_system: str = "yup",
) -> Path:
    payload: dict[str, np.ndarray] = {
        "body_pose": body_pose.astype(np.float32),
        "global_orient": global_orient.astype(np.float32),
        "transl": transl.astype(np.float32),
        "left_hand_pose": left_hand_pose.astype(np.float32),
        "right_hand_pose": right_hand_pose.astype(np.float32),
        "fps": np.array(float(fps), dtype=np.float32),
        "backend": np.array(str(backend)),
        "coord_system": np.array(str(coord_system)),
    }
    if smplx_extras:
        for k, v in smplx_extras.items():
            payload[k] = v
    payload["smplx_joint_names"] = np.asarray(
        [
            "pelvis",
            "left_hip",
            "right_hip",
            "spine1",
            "left_knee",
            "right_knee",
            "spine2",
            "left_ankle",
            "right_ankle",
            "spine3",
            "left_foot",
            "right_foot",
            "neck",
            "left_collar",
            "right_collar",
            "head",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "jaw",
            "left_eye_smplhf",
            "right_eye_smplhf",
        ]
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    return out_path
