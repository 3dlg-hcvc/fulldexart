"""Where the placed hand touches the part: the point a stance is planned around.

The hand of the placed grasp is a MANO hand; the body has a SMPL-X hand of another shape. The body's hand is moved rigidly onto the
placed one, and the point is the vertex of it that corresponds to the placed hand's vertex nearest the part."""

from pathlib import Path
import numpy as np


def _rigid_align(source, target) -> np.ndarray:
    """The points of `source` moved by the rotation and translation that bring them nearest to those of `target` (same order)."""
    (source, target) = (np.asarray(source, np.float64), np.asarray(target, np.float64))
    (source_mean, target_mean) = (source.mean(axis=0), target.mean(axis=0))
    (u, _, vt) = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return (source - source_mean) @ rotation + target_mean


def placed_hand(case) -> tuple[np.ndarray, str]:
    """The vertices (778, 3) of the placed grasp's hand in the solver frame, and its side."""
    import torch
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as mano_contact
    from fulldexart.scene.episode_frame import points_to_solver

    data = np.load(Path(case["episode_dir"]) / "stage3/grounded_grasp/mano_world.npz", allow_pickle=True)
    params = {key: data[key] for key in ("betas", "global_orient", "hand_pose", "transl", "scale")}
    params["is_rhand"] = bool(data["is_rhand"])
    with torch.no_grad():
        (vertices, _) = mano_contact.mano_forward(params, "cpu")
    return (points_to_solver(case["episode_dir"], vertices.detach().cpu().numpy()), "right" if params["is_rhand"] else "left")


def resolve_contact_contract(case, requested_side, contact_pid) -> dict:
    """dict(active_smplx_slot: the hand's side, contact_pid, pivot_yup_m: the point of the body's hand nearest the part), in the solver
    frame; raises when the placed grasp is of the other hand."""
    import trimesh
    from fulldexart.scene.body_model import mano_smplx_vertex_ids
    from fulldexart.scene.episode_object import load_object
    from fulldexart.scene.episode_frame import world_to_solver
    from fulldexart.scene.moving_part_barrier import apply_affine

    (hand, side) = placed_hand(case)
    if side != str(requested_side).lower():
        raise ValueError(f"{case['episode_dir']}: the placed grasp is a {side} hand, the {requested_side} one is asked for")
    parts = load_object(Path(case["episode_dir"]) / "stage3")["part_world"]
    pid = int(contact_pid) if int(contact_pid) in parts else 10000 + int(contact_pid)
    (vertices, faces) = parts[pid]
    mesh = trimesh.Trimesh(
        vertices=apply_affine(vertices, world_to_solver(case["episode_dir"])), faces=np.asarray(faces, np.int64), process=False
    )
    nearest = int(np.argmin(trimesh.proximity.closest_point(mesh, hand)[1]))
    body = np.load(case["active_side_contract"]["target_npz"], allow_pickle=True)["smplx_vertices"]
    body_hand = np.asarray(body, np.float64).reshape(-1, 10475, 3)[0][np.asarray(mano_smplx_vertex_ids(side), np.int64)]
    return dict(active_smplx_slot=side, contact_pid=int(contact_pid), pivot_yup_m=_rigid_align(body_hand, hand)[nearest].tolist())
