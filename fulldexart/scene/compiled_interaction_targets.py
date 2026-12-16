"""The targets of the body solve for a bound interaction: the body at the moment of contact and the motion of the part.

The episode's object is at the joint values of the start of the interaction, so the part's transforms are relative to that state. The
duration follows from the path of the hand, which moves rigidly with the part."""

import json
import numpy as np

FPS = 30.0
PATH_SAMPLES = 129


def relative_part_transforms(joints, joint_id, values) -> np.ndarray:
    """The transforms of a part in the object's frame at the joint values `values`, relative to the joint's own value: (N, 4, 4).
    `joints`: {id: joint record} of the episode; the other joints of the part keep their values. A screw joint bound as its turn moves
    along its axis by its lift (trans_range_min to trans_range_max over the range of the turn)."""
    from fulldexart.scene.grasp import part_articulation_transform

    joint = joints[joint_id]
    chain = sorted(
        (j for j in joints.values() if j["pid"] == joint["pid"]), key=lambda j: (j["index"], j.get("source_coordinate") or 0)
    )

    def transform(j, value):
        if j.get("trans_range_max") is None:
            return part_articulation_transform(j["type"], j["axis"], j["origin"], value)
        (lo, hi) = (float(j["range_min"]), float(j["range_max"]))
        share = 0.0 if abs(hi - lo) < 1e-12 else min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))
        start = float(j.get("trans_range_min") or 0.0)
        return part_articulation_transform(
            "screw", j["axis"], j["origin"], value, translation_value=start + (float(j["trans_range_max"]) - start) * share
        )

    def composed(value):
        M = np.eye(4)
        for j in chain:
            M = M @ transform(j, value if j["id"] == joint_id else j["value"])
        return M

    start_inverse = np.linalg.inv(composed(joint["value"]))
    return np.asarray([composed(v) @ start_inverse for v in values])


def prepare_bound_targets(ep, scenario, placement, model, seed_path, betas, frame, device) -> None:
    """Write stage3/grasp_pose.npz (the body holding the placed grasp), articulation_state.json (the joint's value and the part's
    transform per frame), articulation_motion.npz (that body held over those frames, the solver's initial motion) and
    stage3_summary.json. `frame`: the solver frame (stage2/manipulation_frame.json)."""
    from fulldexart.body_motion.manipulation_timing import derive_manipulation_timing, smoothstep_progress
    from fulldexart.scene.config import asset_collection, asset_dir
    from fulldexart.scene.episode_object import placement_world_matrix
    from fulldexart.scene.grasp import pose_at_contact, smplx_forward_full, write_motion_npz
    from fulldexart.scene.interaction_program import joint_value
    from fulldexart.scene.part_tree import descendants, parent_map

    stage3 = ep / "stage3"
    grasp_path = stage3 / "grounded_grasp/mano_world.npz"
    body = pose_at_contact(
        grasp_path, seed_path, model, betas, room_centroid=frame["room_centroid_bl"], floor_z=frame["floor_z_bl"], device=device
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
    write_motion_npz(
        stage3 / "grasp_pose.npz",
        **body,
        fps=FPS,
        backend="static_hand_target_body_ik_only",
        smplx_extras=fk,
        coord_system=frame["solver_frame"],
    )

    bound = json.loads((ep / "bound_program.json").read_text(encoding="utf-8"))
    action = next(n for n in bound["nodes"] if n["id"] == scenario["interaction_action_id"])
    joints = json.loads((ep / "input_state.json").read_text(encoding="utf-8"))["scene"]["objects"][action["target"]]["joints"]
    joint = joints[action["joint"]]
    (start, end) = (joint["value"], joint_value(joint, action["value"], action["unit"]))
    if abs(end - start) < 1e-09:
        raise ValueError(f"{ep.name}: the interaction does not move its joint")
    M = placement_world_matrix(placement)
    world = (
        M[None] @ relative_part_transforms(joints, joint["id"], np.linspace(start, end, PATH_SAMPLES)) @ np.linalg.inv(M)[None]
    )
    wrist = np.load(grasp_path, allow_pickle=True)["wrist_world"]
    timing = derive_manipulation_timing(np.einsum("nij,j->ni", world[:, :3, :3], wrist) + world[:, :3, 3], world[:, :3, :3])
    count = timing["frames"]
    values = start + (end - start) * smoothstep_progress(count)
    transforms = relative_part_transforms(joints, joint["id"], values)
    model_dir = asset_dir(asset_collection(ep), scenario["object_class"], scenario["asset_source"], scenario["model_id"])
    parents = {int(k): int(v) for (k, v) in parent_map(model_dir / f"{scenario['model_id']}.segmented.glb").items()}
    (stage3 / "articulation_state.json").write_text(
        json.dumps(
            dict(
                actuated_pid=joint["pid"],
                joint_type=joint["type"],
                bound_joint_id=joint["id"],
                fps=FPS,
                affected_pids=descendants(parents, joint["pid"]),
                parent_by_pid={str(k): v for (k, v) in parents.items()},
                timing=timing,
                source="bound_program_relative_to_compiled_initial_state",
                frames=[
                    dict(frame=i, value=float(v), transform_local_yup=T.tolist())
                    for (i, (v, T)) in enumerate(zip(values, transforms))
                ],
            ),
            indent=2,
        ), encoding="utf-8"
    )
    motion = dict(np.load(stage3 / "grasp_pose.npz", allow_pickle=True))
    for key in ("body_pose", "global_orient", "transl", "left_hand_pose", "right_hand_pose", "smplx_joints"):
        motion[key] = np.repeat(motion[key], count, axis=0)
    np.savez_compressed(
        stage3 / "articulation_motion.npz", **dict(motion, backend=np.asarray("unoptimized_bound_action_target_carrier"))
    )
    (stage3 / "stage3_summary.json").write_text(
        json.dumps(dict(scenario=scenario, source="bound_action_body_targets", bound_joint_id=joint["id"]), indent=2), encoding="utf-8"
    )
