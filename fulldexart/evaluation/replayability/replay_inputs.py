"""The simulation input of one pipeline run (an .npz read by simulation/replay.py), over the run's evaluated clip.

Reference: the part motion of the run, i.e. the one its deformable hand simulation realised, relative to the clip's first frame.
Object: the part's joint as it acts in that motion, placed in the room; the joint range of the object (the range of the motion with a
margin for a joint without limits), never tighter than the motion; signed-distance grids of the part and of the rest of the object
(colliders.py). Hands: both MANO hands per frame, the simulated hand on the simulated frames and the body's hands elsewhere, with the
digit forces and the wrist force feed-forward of the simulated hand. The part's mass is the one its hand simulation used.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from fulldexart import config as pipeline_config
from fulldexart.pipeline import cosim_forces, parahome_export, wrist_force, mano_hand
from fulldexart.scene.episode_frame import world_to_solver
from fulldexart.scene.episode_object import object_world_matrix

from ..metrics.kinematic import surface_scene
from ..parahome import config, dataset
from ..parahome.predictions import SIDE
from ..simulation.hand_rig import HandRig
from ..simulation.hands import mano_hand_rig
from ..simulation.scoring import part_poses
from . import clips, colliders

DUPLICATE_PID = 10000               # part ids from here on are copies of other parts
NEAR_M = 0.05                       # a hand this close to the rest of the object gets the fine collider there
MARGIN = {"revolute": np.radians(20.0), "prismatic": 0.02}      # range around the motion of a joint without limits (rad / m)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def episode_of(run):
    """the interaction episode of a run: the folder that holds its stage3."""
    return next(p.parent for p in run.absolute().parents if p.name == "stage3")


def part_meshes(episode, moving):
    """(vertices, faces) of the moving parts and of the other parts, object frame, at the episode's start state."""
    with np.load(episode / "stage3" / "articulated_object_parts.npz", allow_pickle=True) as z:
        parts = {int(p): (np.asarray(v, float), np.asarray(f, int)) for p, v, f in zip(z["pids"], z["vertices"], z["faces"]) if p < DUPLICATE_PID}

    def merged(pids):
        start = np.cumsum([0] + [len(parts[p][0]) for p in pids])
        return np.concatenate([parts[p][0] for p in pids]), np.concatenate([parts[p][1] + s for p, s in zip(pids, start)])
    return merged(moving), merged([p for p in parts if p not in moving])


def write_mesh(path, v, f):
    with open(path, "w", encoding="utf-8") as out:
        out.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v)
        out.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
    return str(path)


def asset_joint(episode, joint_id):
    """the object's record of the joint (axis, origin, range), or {}."""
    objects = ((load_json(episode / "input_state.json").get("scene") or {}).get("objects") or {}).values()
    return next((o["joints"][joint_id] for o in objects if joint_id in (o.get("joints") or {})), {})


def acting_joint(q, transforms, revolute, origin):
    """(axis, pivot) of the joint in the object frame, from the part's transforms at the joint values q: a part on a second joint
    turns about that joint's current axis. pivot: the axis point nearest the object's joint origin (None for a prismatic joint)."""
    dq = q - q[0]
    reach = np.abs(dq).max()
    i = int(np.argmin(np.abs(np.abs(dq) - (min(reach, 1.5) if revolute else reach))))      # below 180 degrees
    R, t = transforms[i][:3, :3], transforms[i][:3, 3]
    if not revolute:
        return t / np.linalg.norm(t) * np.sign(dq[i]), None
    w = Rotation.from_matrix(R).as_rotvec()
    axis = w / np.linalg.norm(w) * np.sign(dq[i])
    p = np.linalg.lstsq(np.eye(3) - R, t, rcond=None)[0]
    o = p if origin is None else np.asarray(origin, float)
    return axis, p + axis * np.dot(o - p, axis)


def hands_in_room(motion, follow, world):
    """{side: (global_orient, hand_pose, transl)} of both MANO hands per frame, in the room."""
    hand = json.loads(str(motion["native_smplx_hand_json"])) if "native_smplx_hand_json" in motion else {}
    gender, n_betas = str(hand.get("gender", "male")).lower(), parahome_export.RUN_BETAS
    betas = np.asarray(motion["production_betas"], float).reshape(-1)
    betas = np.pad(betas, (0, max(0, n_betas - len(betas))))[:n_betas]
    go, bp, tl, lh, rh = (np.asarray(motion[k], float) for k in ("global_orient", "body_pose", "transl", "left_hand_pose", "right_hand_pose"))
    model = parahome_export.smplx_model(gender, n_betas, False)
    flat = [pose + mean.numpy().astype(float).reshape(1, 45) for pose, mean in ((lh, model.left_hand_mean), (rh, model.right_hand_mean))]
    joints = parahome_export.body_joints(parahome_export.smplx_model(gender, n_betas, False, len(go)), betas, go, bp, tl, lh, rh)
    hands, _ = mano_hand.hands(follow, model, betas, go, bp, *flat, joints, world[:3, :3], world[:3, 3], mano_hand.hand_vertex_ids(),
                                   parahome_export.posed, str(motion["active_side"]))
    return {s: (h["global_orient"], h["hand_pose"], h["transl"]) for s, h in hands.items()}


def simulated_mass(episode, run, report):
    """the part's mass (kg) in the run's deformable hand simulation: the part model of its inputs, the folder of the grasp candidate
    made for the same body run."""
    for seat in sorted((episode / "stage3" / "continuous_grasp" / run.parent.parent.name).glob("*/seat.json")):
        if load_json(seat).get("body_run") == report["meta"]["body_run"] and (seat.parent / "part_model.json").exists():
            return float(load_json(seat.parent / "part_model.json")["mass_kg"])
    raise FileNotFoundError(f"{run}: no part model for the simulated body run {report['meta']['body_run']}")


def hands_box(hands, base_mesh):
    """(lo, hi) of the hand vertices that come within NEAR_M of the rest of the object over the clip, or None. hands: (rig, targets)."""
    scene = surface_scene(*colliders.load_mesh(base_mesh))
    points = [v[colliders.surface_distance(scene, v) < NEAR_M] for rig, targets in hands for v in map(rig.vertices, targets)]
    points = np.concatenate(points)
    return (points.min(0), points.max(0)) if len(points) else None


def write(run_dir, work):
    """writes <work>/input.npz with its meshes and grids; returns None, or why the run has no replay."""
    run, work = Path(run_dir), Path(work)
    episode = episode_of(run)
    track = load_json(run / "articulation_state.timeline.json")
    joint_type = track["joint_type"]
    if joint_type not in ("revolute", "continuous", "prismatic"):
        return "the part is carried without a joint"
    kind = "prismatic" if joint_type == "prismatic" else "revolute"
    M = np.asarray(object_world_matrix(episode)[0], float)
    scale = float(abs(np.linalg.det(M[:3, :3])) ** (1 / 3))
    value = np.array([f["value"] for f in track["frames"]], float)
    transforms = np.array([f["transform_local_yup"] for f in track["frames"]], float)
    q = value * (1.0 if kind == "revolute" else scale)
    moving = [int(p) for p in track.get("affected_pids") or [track["actuated_pid"]]]
    (part_v, part_f), (base_v, base_f) = part_meshes(episode, moving)
    part_v, base_v = (v @ M[:3, :3].T + M[:3, 3] for v in (part_v, base_v))

    with np.load(run / "hand_sim" / "follow.npz") as z:
        follow = dict(z)
    report = load_json(run / "hand_sim" / "report.json")
    world = np.linalg.inv(world_to_solver(episode))
    threads = torch.get_num_threads()
    torch.set_num_threads(int(pipeline_config.load().pipeline.export.threads))          # the body model's rounding depends on them
    try:
        with np.load(run / "manipulation_motion_full.npz", allow_pickle=True) as motion:
            hands = hands_in_room(motion, follow, world)
            joints = np.asarray(motion["smplx_joints"], float) @ world[:3, :3].T + world[:3, 3]
            active = str(motion["active_side"])
        rigs = {side: mano_hand_rig(config.mano_file(side), *hands[name], side) for side, name in SIDE.items()}
    finally:
        torch.set_num_threads(threads)
    active_side = next(side for side, name in SIDE.items() if name == active)

    work.mkdir(parents=True, exist_ok=True)
    part_mesh, base_mesh = write_mesh(work / "part.obj", part_v, part_f), write_mesh(work / "base.obj", base_v, base_f)
    geometry, targets = rigs[active_side]
    distance = clips.HandPartDistance(joints, active, follow, HandRig(geometry), targets, dataset.surface_samples(part_mesh),
                                      M @ transforms @ np.linalg.inv(M))
    clip = clips.evaluated_clip(q, kind, distance)
    if clip is None:
        return "no clip: the part barely moves or the hands do not drive it"
    a, b = clip["frames"]

    record = asset_joint(episode, track.get("bound_joint_id"))
    axis, pivot = acting_joint(value, transforms, kind == "revolute", record.get("origin"))
    axis = M[:3, :3] @ axis
    axis = axis / np.linalg.norm(axis)
    pivot = part_v.mean(0) if pivot is None else M[:3, :3] @ pivot + M[:3, 3]
    lo, hi = record.get("range_min"), record.get("range_max")
    if joint_type == "continuous" or lo is None or hi is None or hi <= lo:
        lo, hi = q.min() - MARGIN[kind], q.max() + MARGIN[kind]
    else:
        lo, hi = (x * (1.0 if kind == "revolute" else scale) for x in (lo, hi))
    lo, hi = min(float(lo), float(q.min())), max(float(hi), float(q.max()))

    force = {active: cosim_forces.digit_forces(follow, report, len(q))}
    wrist = wrist_force.wrist_feed_forward(q - q[0], dict(type=kind, axis=axis, pivot=pivot), follow, report)
    flexion = config.data_file(config.settings()["parahome"]["finger_flexion_axes"])
    voxel = config.settings()["kinematic"]["grid_voxel_m"]
    out = dict(sides=np.array(list(SIDE)), axis=axis, pivot=pivot, q_rel=q[a:b + 1] - q[a], base_T=np.eye(4),
               part_T0=part_poses(axis, pivot, np.eye(4), [q[a] - q[0]], kind == "revolute")[0])
    for side, name in SIDE.items():
        geometry, targets = rigs[side]
        out.update({f"hand_{side}_{k}": v for k, v in geometry.items()})
        out[f"hand_{side}_targets"] = targets[a:b + 1]
        out[f"flexion_axes_{side}"] = np.asarray(flexion[name], float)
        out[f"finger_force_{side}"] = force.get(name, np.zeros((len(q), 5)))[a:b + 1].astype(np.float32)
        out[f"wrist_force_{side}"], out[f"wrist_torque_{side}"] = (x[a:b + 1] for x in wrist[name])
    out["part_sdf"] = colliders.whole_grid(part_mesh, voxel["part"], work / "part.npz", origin=pivot)
    out["base_sdf"] = colliders.whole_grid(base_mesh, voxel["base"], work / "base.npz")
    box = hands_box([(HandRig(rigs[side][0]), out[f"hand_{side}_targets"]) for side in SIDE], base_mesh)
    fine = None if box is None else colliders.hand_grid(base_mesh, out["base_sdf"], box, work / "base_hands.npz")
    if fine is not None:                    # the replay reads the fine grid only
        Path(out["base_sdf"]).unlink()
        out["base_sdf"] = fine
    meta = dict(clip=run.name, part="part", kind=kind, frames=[a, b], pieces=clip["pieces"], own_timing=False, active_side=active,
                range=[lo, hi], q0=float(q[a]), closed_limit=dict(q=lo, side="lo"), mass_kg=simulated_mass(episode, run, report))
    tmp = work / "input.tmp.npz"
    np.savez(tmp, meta=json.dumps(meta), **out)
    tmp.replace(work / "input.npz")
    return None
