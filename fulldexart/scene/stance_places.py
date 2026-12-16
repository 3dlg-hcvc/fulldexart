"""The stance atlas of an episode: 16 places to stand around the object and which of them are free.

The places lie on a circle around the point where the placed hand touches the part, at the length of the arm, at equal angles; the body
faces that point. A place is free when it lies in the room of the object and neither thigh is deeper than 20 mm in the room, in the
object or in its closed part. When no place is free, the circle is made once more with a 1.25 times larger radius. Furniture behind the
first place is left out of the scene (episode_scene_filter).

Writes stage3/on_demand/stance_atlas.json (seeds: the places; scene_filter: the report of the scene filter) and the bodies at the places,
stance_atlas_seeds.npz (smplx_joints, smplx_vertices, smplx_faces)."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

PLACES = 16
RADIUS_MULTIPLIERS = (1.0, 1.25)
ROOM_GROWTH_M = 0.35  # an object whose centre lies in a wall belongs to the room this close


def load_atlas(episode_dir) -> tuple[dict, dict]:
    """(the atlas, {name: array} of the bodies at its places)."""
    from fulldexart.scene.config import stance_atlas_path

    atlas = json.loads(stance_atlas_path(episode_dir).read_text(encoding="utf-8"))
    with np.load(stance_atlas_path(episode_dir).with_name("stance_atlas_seeds.npz"), allow_pickle=True) as data:
        return (atlas, {k: np.asarray(data[k]) for k in data.files})


def _places(case, multiplier) -> tuple[list, dict]:
    """The places of a circle at `multiplier` times the arm's length and the bodies there, (PLACES, ...) arrays."""
    from fulldexart.scene.body_model import full_shape_smplx
    from fulldexart.scene.circle_radius import circle_root, face_target, full_arm_length
    from fulldexart.scene.grasp import smplx_forward_full

    seed = np.load(Path(case["episode_dir"]) / "stage2/manipulation_seed_motion.npz", allow_pickle=True)
    (pose, orient, root) = (np.asarray(seed[k][0], np.float32) for k in ("body_pose", "global_orient", "transl"))
    model = full_shape_smplx("cpu")
    relaxed = np.zeros((1, 45), np.float32)
    joints = smplx_forward_full(
        model,
        pose[None],
        orient[None],
        root[None],
        np.zeros(model.num_betas, np.float32),
        relaxed,
        relaxed,
        vertex_frame_ids=[0],
        device="cpu",
    )["smplx_joints"][0]
    radius = full_arm_length(joints, case["active_side"]) * multiplier
    pivot = np.asarray(case["contact_contract"]["pivot_yup_m"], np.float64)
    (seeds, orients, roots) = ([], [], [])
    for index in range(PLACES):
        azimuth = 360.0 * index / PLACES
        (c, s) = (np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth)))
        place = circle_root(root, pivot, np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], np.float64), radius)
        facing = face_target(place, pivot)
        seeds.append(
            dict(
                index=index,
                candidate_id=f"circle_{index:02d}",
                azimuth_deg=azimuth,
                radius_m=radius,
                radius_multiplier=multiplier,
                root_yup_m=place.tolist(),
                pivot_yup_m=pivot.tolist(),
                global_orient_axis_angle=facing.tolist(),
            )
        )
        orients.append(facing.astype(np.float32))
        roots.append(place.astype(np.float32))
    return (
        seeds,
        dict(
            body_pose=np.repeat(pose[None], PLACES, axis=0),
            global_orient=np.asarray(orients, np.float32),
            transl=np.asarray(roots, np.float32),
        ),
    )


def _object_room(episode, metadata):
    """(the rooms of the scene, the one the object stands in); None for a scene without rooms or an object outside of them."""
    from fulldexart.scene.hssd_rooms import parse_rooms

    if metadata.get("source") != "hssd":
        return None
    placement = json.loads((episode / "stage1/placement_result.json").read_text(encoding="utf-8"))
    rooms = sorted(parse_rooms(metadata["scene_id"]), key=lambda r: r.area_m2)
    for growth in (0.0, ROOM_GROWTH_M):
        room = next((r for r in rooms if r.contains_xy(float(placement["cx"]), float(placement["cy"]), grow=growth)), None)
        if room is not None:
            return room
    return None


def _outside(episode, case, seeds) -> list:
    """Per place, why it lies outside: not in the episode's crop of the scene, not in the object's room."""
    from fulldexart.scene.episode_frame import load_room_frame

    metadata = json.loads((episode / "stage1/scene_metadata.json").read_text(encoding="utf-8"))
    bounds = metadata.get("hssd_interaction_crop") or metadata["room_bounds"]
    room = _object_room(episode, metadata)
    (centroid, _) = load_room_frame(case["approach_params"])
    out = []
    for seed in seeds:
        (x, y) = (float(seed["root_yup_m"][0] + centroid[0]), float(-seed["root_yup_m"][2] + centroid[1]))
        reasons = (
            []
            if bounds["min_x"] <= x <= bounds["max_x"] and bounds["min_y"] <= y <= bounds["max_y"]
            else ["outside_scene_bounds"]
        )
        if room is not None and not room.contains_xy(x, y):
            reasons.append("outside_target_room_region")
        out.append(reasons)
    return out


def _thigh_depths(case, vertices, device) -> dict:
    """{static_scene | fixed_task_object | closed_part: the depth (mm) of the deeper thigh, beyond the clearance, per body}."""
    import torch
    from fulldexart.body_motion.body_clearance import upper_leg_penetration_mm
    from fulldexart.scene.body_model import full_shape_smplx
    from fulldexart.scene.moving_part_barrier import MovingPartBarrier, StaticTaskObjectBarrier
    from fulldexart.scene.scene_environment_collision import StaticSceneBarrier, swept_bounds

    model = full_shape_smplx(device)
    (betas, side, every) = (
        torch.zeros(1, model.num_betas, device=device),
        case["active_side"],
        dict(device=device, vertices_per_part=vertices.shape[1]),
    )
    moving = MovingPartBarrier(case, model, betas, side, 1, **every)
    fixed = StaticTaskObjectBarrier(case, model, betas, side, excluded_pids=moving.samples["affected_pids_source"], **every)
    room = StaticSceneBarrier(
        case, model, betas, swept_bounds(vertices, horizontal_pad_m=0.16, vertical_pad_m=0.12), pitch_m=0.008, **every
    )
    bodies = torch.as_tensor(vertices, device=device)
    out = {}
    for name, barrier in (("static_scene", room), ("fixed_task_object", fixed), ("closed_part", moving)):
        with torch.no_grad():
            depths = barrier.depths(bodies)
            margins = barrier.margins(depths).cpu().numpy()
        out[name] = [float(upper_leg_penetration_mm(row, margins, barrier.columns)[0]) for row in depths.cpu().numpy()]
    return out


def _bodies(case, places, device) -> dict:
    """The joints and vertices of the bodies at the places, with the hands of the placed grasp."""
    from fulldexart.scene.body_model import full_shape_smplx
    from fulldexart.scene.grasp import smplx_forward_full

    model = full_shape_smplx(device)
    grasp = np.load(case["plan_motion"], allow_pickle=True)
    hands = [np.repeat(np.asarray(grasp[k][:1], np.float32), PLACES, axis=0) for k in ("left_hand_pose", "right_hand_pose")]
    return smplx_forward_full(
        model,
        places["body_pose"],
        places["global_orient"],
        places["transl"],
        np.zeros(model.num_betas, np.float32),
        *hands,
        vertex_frame_ids=range(PLACES),
        device=device,
    )


def build(episode_dir, *, device="cuda:0", radius_multipliers=RADIUS_MULTIPLIERS) -> dict:
    """Make the stance atlas of an episode whose body seed is ready (body_seed); the radii are tried in order until one has
    a free place -> the atlas."""
    from scipy.spatial.transform import Rotation
    from fulldexart.body_motion.solver_case import _episode_case_bundle
    from fulldexart.body_motion.body_clearance import DEEP_LEG_THRESHOLD_MM, SEED_FILTER_CONTRACT
    from fulldexart.scene.circle_radius import CIRCLE_FACING_CONTRACT
    from fulldexart.scene.config import stance_atlas_path
    from fulldexart.scene.episode_scene_filter import filter_episode

    episode = Path(episode_dir).resolve()
    (_, case, _) = _episode_case_bundle(episode)
    (scene_filter, attempts) = (None, [])
    for multiplier in radius_multipliers:
        (seeds, places) = _places(case, multiplier)
        if not attempts:
            scene_filter = filter_episode(
                episode, places["transl"][0], Rotation.from_rotvec(places["global_orient"][0]).apply([0.0, 0.0, 1.0])
            )
        bodies = _bodies(case, places, device)
        (outside, thighs) = (_outside(episode, case, seeds), _thigh_depths(case, bodies["smplx_vertices"], device))
        for i, seed in enumerate(seeds):
            depth = {name: values[i] for (name, values) in thighs.items()}
            reasons = outside[i] + [
                f"{name}_deep_upper_leg_penetration" for (name, mm) in depth.items() if mm > DEEP_LEG_THRESHOLD_MM
            ]
            seed["filter"] = dict(
                accepted=not reasons, reasons=reasons, policy=SEED_FILTER_CONTRACT, upper_leg_penetration_mm=depth
            )
        free = sum(s["filter"]["accepted"] for s in seeds)
        attempts.append(dict(radius_multiplier=multiplier, radius_m=seeds[0]["radius_m"], accepted_count=free))
        print(f"stance circle of {seeds[0]['radius_m']:.3f} m: {free} of {PLACES} places are free", flush=True)
        if free:
            break
    path = stance_atlas_path(episode)
    path.parent.mkdir(parents=True, exist_ok=True)
    npz = path.with_name("stance_atlas_seeds.npz")
    np.savez_compressed(npz, **places, **{k: bodies[k] for k in ("smplx_joints", "smplx_vertices", "smplx_faces")})
    atlas = dict(
        episode=episode.name,
        radius_attempts=attempts,
        seed_contract=dict(facing=CIRCLE_FACING_CONTRACT, radius_multiplier=multiplier),
        scene_filter=scene_filter,
        seeds=seeds,
    )
    path.write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    return atlas


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the free places to stand around the object of an episode.")
    parser.add_argument("episode", help="episode folder")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    build(args.episode, device=args.device)


if __name__ == "__main__":
    main()
