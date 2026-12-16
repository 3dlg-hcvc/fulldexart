"""The body seed of an episode: a neutral body standing in front of the placed grasp, and the targets of its body solve.

The mean pose of the pose prior stands on the floor at a horizontal distance at which the arm reaches the hand of the placed grasp, and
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


def _mean_pose(device) -> np.ndarray:
    import torch
    from fulldexart.scene.body_model import load_vposer

    vposer = load_vposer(device)
    with torch.no_grad():
        pose = vposer.decode(torch.zeros(1, 32, device=next(vposer.parameters()).device))["pose_body"]
    return pose.reshape(63).detach().cpu().numpy().astype(np.float32)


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
        model, _mean_pose(device), betas, hand, _facing(ep / "stage3/manipulation_matching_camera.npz"), side, device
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
