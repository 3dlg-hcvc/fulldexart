"""The body seed of an episode: a neutral body standing in front of the placed grasp, and the targets of its body solve.

A relaxed standing pose is put on the floor at a horizontal distance at which the arm reaches the hand of the placed grasp, and
faces the way a person faces the object (the camera of the grasp placement). compiled_interaction_targets then solves the arm for that
hand and writes the motion of the part. No approach motion is made."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
from fulldexart.scene.episode_frame import RIGHT_HANDED_YUP
from fulldexart.scene.grasp import smplx_forward_full, world_to_yup, write_motion_npz

REACH = 0.82  # shoulder-to-hand distance of the seed, as a share of the arm's length
ARM = {"left": (16, 18, 20), "right": (17, 19, 21)}  # SMPL-X shoulder, elbow, wrist
# A relaxed standing pose: the axis-angle rotations (radians) of SMPL-X joints 1-21, the mean pose of VPoser v2.0.
STANDING_POSE = np.array(
    [
        [-0.19479644, 0.04677905, 0.10782391],  # left hip
        [-0.25738758, -0.059050795, -0.12664461],  # right hip
        [0.2464249, 0.0034894433, 0.013404723],  # lower spine
        [0.41449508, -0.029507834, -0.084195845],  # left knee
        [0.48409143, -0.031652182, 0.057424624],  # right knee
        [0.039002217, -0.04594566, 0.0065200604],  # middle spine
        [-0.19932362, 0.20932229, 0.0400993],  # left ankle
        [-0.21051008, -0.15003568, 0.05465909],  # right ankle
        [0.036076043, 0.0028132838, 0.01018116],  # upper spine
        [-0.00053333805, -0.00010807436, -0.00022013545],  # left foot
        [-0.0005873192, -0.0005581641, 2.0249667e-05],  # right foot
        [0.023677152, 0.018992309, -0.03800657],  # neck
        [-0.0034531972, -0.062557526, -0.25056958],  # left collar
        [0.008933249, 0.13243772, 0.20931192],  # right collar
        [-0.100119784, -0.0011051917, 0.059661467],  # head
        [0.11459776, -0.18870114, -0.7231215],  # left shoulder
        [0.14195336, 0.22590716, 0.7307315],  # right shoulder
        [0.09398839, -0.8953471, 0.12937613],  # left elbow
        [0.08441697, 0.96740675, -0.20889065],  # right elbow
        [-0.27009907, -0.22032872, 0.076709256],  # left wrist
        [-0.21305773, 0.18766908, -0.051116195],  # right wrist
    ],
    np.float32,
).reshape(63)


def load_body_model():
    """The SMPL-X model of the scene stages (male, 10 shape coefficients)."""
    import smplx
    from fulldexart.scene.body_model import smplx_model_file
    from fulldexart.scene.grasp import pin_kinematic_tree_to_host

    return pin_kinematic_tree_to_host(
        smplx.create(str(smplx_model_file("male")), model_type="smplx", gender="male", num_betas=10, use_pca=False, batch_size=1)
    )


def solver_frame_of(scene_metadata) -> dict:
    """The solver frame of an episode (stage2/manipulation_frame.json): y-up, right-handed, centred on the room's floor area."""
    centroid = (scene_metadata.get("room_layout") or {}).get("centroid_xy")
    bounds = scene_metadata["room_bounds"]
    if not centroid:
        centroid = [0.5 * (bounds["min_x"] + bounds["max_x"]), 0.5 * (bounds["min_y"] + bounds["max_y"])]
    return dict(
        schema=1,
        solver_frame=RIGHT_HANDED_YUP,
        room_centroid_bl=[float(v) for v in centroid[:2]],
        floor_z_bl=float(bounds.get("floor_z", 0.0)),
        source="room_geometry_no_approach",
    )


def _facing(camera_path) -> np.ndarray:
    """The horizontal direction (x, z) in which the camera of the placement looks at the object."""
    camera = np.load(camera_path, allow_pickle=True)
    (eye, target) = (np.asarray(camera[k], np.float64).reshape(3) for k in ("eye", "target"))
    direction = np.asarray([target[0] - eye[0], -(target[1] - eye[1])], np.float64)
    return direction / float(np.linalg.norm(direction))


def _standing_body(model, body_pose, betas, hand, facing, side, device) -> tuple[dict, dict]:
    """The body in `body_pose` on the floor, facing `facing`, with its shoulder at REACH of the arm's length from `hand` where that
    leaves 16 to 52 cm of horizontal distance -> (its parameters, a record of the placement)."""
    facing = facing / (np.linalg.norm(facing) + 1e-12)
    orient = np.asarray([0.0, math.atan2(facing[0], facing[1]), 0.0], np.float32)
    relaxed = np.zeros((1, 45), np.float32)
    at_origin = smplx_forward_full(
        model,
        body_pose[None],
        orient[None],
        np.zeros((1, 3), np.float32),
        betas,
        relaxed,
        relaxed,
        vertex_frame_ids=[0],
        device=device,
    )
    ground = -float(np.asarray(at_origin["smplx_vertices"][0], np.float64)[:, 1].min())
    joints = np.asarray(at_origin["smplx_joints"][0], np.float64)
    (shoulder, elbow, wrist) = ARM[side]
    arm = float(np.linalg.norm(joints[elbow] - joints[shoulder])) + float(np.linalg.norm(joints[wrist] - joints[elbow]))
    vertical = float(hand[1] - float(joints[shoulder, 1] + ground))
    distance = math.sqrt(max(REACH * arm * (REACH * arm) - vertical * vertical, 0.0))
    distance = float(np.clip(distance, 0.16, min(0.52, 0.92 * arm)))
    root = hand[[0, 2]] - facing * distance - joints[shoulder, [0, 2]]
    body = dict(
        body_pose=body_pose[None],
        global_orient=orient[None],
        transl=np.asarray([[root[0], ground, root[1]]], np.float32),
        left_hand_pose=relaxed,
        right_hand_pose=relaxed,
    )
    return (body, dict(target_yup=hand.tolist(), facing_xz=facing.tolist(), arm_length_m=arm, shoulder_distance_m=distance))


def prepare(episode_dir, *, device="cuda:0") -> dict:
    """Write stage2/manipulation_frame.json, stage2/manipulation_seed_motion.npz, stage2/manipulation_seed.json and the stage-3 targets
    of an episode with a placed grasp (grasp_placement) -> the record in manipulation_seed.json."""
    from fulldexart.scene.compiled_interaction_targets import prepare_bound_targets

    ep = Path(episode_dir).resolve()
    (scenario, placement, metadata) = (
        json.loads((ep / f).read_text(encoding="utf-8")) for f in ("scenario.json", "accepted_iteration.json", "stage1/scene_metadata.json")
    )
    grasp = np.load(ep / "stage3/grounded_grasp/mano_world.npz", allow_pickle=True)
    side = "right" if bool(grasp["is_rhand"]) else "left"
    if side != scenario["grasp_parts"][0]["hand"]:
        raise ValueError(
            f"{ep.name}: the placed grasp is a {side} hand, the episode's hand is the {scenario['grasp_parts'][0]['hand']} one"
        )
    stage2 = ep / "stage2"
    stage2.mkdir(exist_ok=True)
    frame = solver_frame_of(metadata)
    (stage2 / "manipulation_frame.json").write_text(json.dumps(frame, indent=2), encoding="utf-8")
    betas = np.zeros(10, np.float32)
    shape = scenario.get("body_betas")
    if shape is not None:
        betas[: min(10, len(shape))] = np.asarray(shape, np.float32)[:10]
    model = load_body_model()
    hand = world_to_yup(np.asarray(grasp["wrist_world"], np.float64).reshape(3), frame["room_centroid_bl"], frame["floor_z_bl"])
    (body, record) = _standing_body(
        model, STANDING_POSE.copy(), betas, hand, _facing(ep / "stage3/manipulation_matching_camera.npz"), side, device
    )
    fk = smplx_forward_full(
        model,
        body["body_pose"],
        body["global_orient"],
        body["transl"],
        betas,
        body["left_hand_pose"],
        body["right_hand_pose"],
        vertex_frame_ids=[0],
        device=device,
    )
    seed_path = stage2 / "manipulation_seed_motion.npz"
    write_motion_npz(
        seed_path,
        **body,
        fps=30.0,
        backend="neutral_task_relative_manipulation_seed",
        coord_system=RIGHT_HANDED_YUP,
        smplx_extras=dict(fk, production_betas=betas if shape is None else np.asarray(shape, np.float32)),
    )
    record = dict(episode=ep.name, side=side, manipulation_frame=frame, seed=record)
    (stage2 / "manipulation_seed.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    prepare_bound_targets(ep, scenario, placement, model, seed_path, betas, frame, device)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stand a neutral body in front of the placed grasp and write the targets of its body solve."
    )
    parser.add_argument("episode", help="episode folder")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(prepare(args.episode, device=args.device)["seed"], indent=2))


if __name__ == "__main__":
    main()
