"""The task object of an episode: its placement in the room, its parts in world coordinates and in the solver frame, and its
front.

The parts are the rest meshes of stage3/articulated_object_parts.npz, placed by the episode's placement (accepted_iteration.json,
else stage1/placement_result.json).

"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def placement_world_matrix(placement: dict) -> np.ndarray:
    """The 4x4 object-to-world matrix of a placement record: the object file's y-up axes to the scene's z-up world.

    A recorded ``world_matrix`` is used unless it has no translation while the placement is away from the origin (an object whose
    vertices already hold its placement is recorded with the identity); then the matrix is built from cx, cy, floor_z, obj_h,
    rotation and scale."""
    pos = placement.get("position") if isinstance(placement.get("position"), dict) else placement
    wm_list = placement.get("world_matrix") or (pos.get("world_matrix") if isinstance(pos, dict) else None)
    if wm_list is not None:
        wm = np.asarray(wm_list, dtype=np.float64)
        if wm.shape == (4, 4):
            moved = any(abs(wm[i, 3]) > 1e-6 for i in range(3))
            off_origin = abs(float(pos.get("cx", 0.0) or 0.0)) > 1e-6 or abs(float(pos.get("cy", 0.0) or 0.0)) > 1e-6
            if moved or not off_origin:
                y_up_to_z_up = np.array(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64
                )
                return wm @ y_up_to_z_up
    scale = float(pos.get("scale", placement.get("scale", 1.0)) or 1.0)
    rot_z = float(pos.get("total_rotation_z", pos.get("rotation_z", 0.0)) or 0.0)
    cx = float(pos.get("cx", 0.0) or 0.0)
    cy = float(pos.get("cy", 0.0) or 0.0)
    floor_z = float(pos.get("floor_z", 0.0) or 0.0)
    obj_h = float(pos.get("obj_h", placement.get("obj_h", 0.0)) or 0.0)
    (c, s) = (float(np.cos(rot_z)), float(np.sin(rot_z)))
    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = (c * scale, s * scale, 0.0)
    M[:3, 1] = (0.0, 0.0, scale)
    M[:3, 2] = (s * scale, -c * scale, 0.0)
    M[:3, 3] = (cx, cy, floor_z + 0.5 * obj_h)
    return M


def to_world(verts_local_yup: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Vertices (N, 3) of the object file in world coordinates, through a placement's matrix."""
    vh = np.c_[verts_local_yup, np.ones(len(verts_local_yup))]
    return (M @ vh.T).T[:, :3]


def object_world_matrix(ep_dir: Path) -> tuple[np.ndarray, dict]:
    """(4x4 object-to-world matrix, the placement record) of the episode's accepted placement, else of its stage-1 placement."""
    ep_dir = Path(ep_dir)
    for cand in (ep_dir / "accepted_iteration.json", ep_dir / "stage1" / "placement_result.json"):
        if not cand.exists():
            continue
        placement = json.loads(cand.read_text(encoding="utf-8"))
        if "world_matrix" not in placement and "position" in placement:
            placement = placement["position"]
        if "world_matrix" in placement:
            return (placement_world_matrix(placement), placement)
    raise FileNotFoundError(f"no placement_result with world_matrix under {ep_dir}")


FRONT_AXES = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}


def object_front(ep_dir: Path) -> dict:
    """The object's front as a horizontal unit vector in the episode world (z up).

    The axis is recorded in the object's own frame in episode_identity.json (`object_front`): the side the placement turns toward
    the room. Objects do not share one front axis, so an episode without a recorded front raises.

    """
    ep_dir = Path(ep_dir)
    record = json.loads((ep_dir / "episode_identity.json").read_text(encoding="utf-8")).get("object_front") or {}
    axis = record.get("axis_local")
    if axis not in FRONT_AXES:
        raise ValueError(f"{ep_dir.name}: no recorded object front (episode_identity.json object_front)")
    local = np.asarray(record.get("vector_local") or FRONT_AXES[axis], np.float64)
    (M, _) = object_world_matrix(ep_dir)
    full = np.asarray(M, np.float64)[:3, :3] @ local
    flat = full.copy()
    flat[2] = 0.0
    if np.linalg.norm(flat) < 0.7 * np.linalg.norm(full):
        raise ValueError(f"{ep_dir.name}: the recorded front {axis} is not horizontal in the scene")
    return dict(front_zup=flat / np.linalg.norm(flat), axis_local=axis, source=record.get("source"))


def load_object(stage3_dir: Path, contact_pids: list[int] | None = None) -> dict:
    """The object in world coordinates (z up): the vertices and faces of all parts and of `contact_pids` (all parts when None),
    the placement, and the parts by pid.
    """
    stage3_dir = Path(stage3_dir)
    (M, placement) = object_world_matrix(stage3_dir.parent)
    parts = np.load(stage3_dir / "articulated_object_parts.npz", allow_pickle=True)
    pids = [int(p) for p in parts["pids"]]
    flips = {}
    sidecar = stage3_dir / "part_face_orientation.npz"
    if sidecar.exists():
        with np.load(sidecar) as data:
            flips = {int(key.split("_", 1)[1]): np.asarray(data[key], np.int64) for key in data.files if key.startswith("pid_")}
    (v_chunks, f_chunks, off) = ([], [], 0)
    (con_v, con_f, coff) = ([], [], 0)
    per_pid = {}
    want = set(contact_pids) if contact_pids else None
    for pid, v, f in zip(pids, parts["vertices"], parts["faces"]):
        vw = to_world(np.asarray(v, dtype=np.float64), M)
        fa = np.asarray(f, dtype=np.int64)
        if pid in flips and len(flips[pid]):
            fa = fa.copy()
            fa[flips[pid]] = fa[flips[pid]][:, [0, 2, 1]]
        per_pid[pid] = (vw, fa)
        v_chunks.append(vw)
        f_chunks.append(fa + off)
        off += len(vw)
        if want is None or pid in want:
            con_v.append(vw)
            con_f.append(fa + coff)
            coff += len(vw)
    obj_v = np.concatenate(v_chunks, 0)
    obj_f = np.concatenate(f_chunks, 0)
    return {
        "object_vertices": obj_v,
        "object_faces": obj_f,
        "contact_vertices": np.concatenate(con_v, 0) if con_v else obj_v,
        "contact_faces": np.concatenate(con_f, 0) if con_f else obj_f,
        "object_world_matrix": M,
        "placement": placement,
        "pids": pids,
        "part_world": per_pid,
    }


def part_frames(episode_dir: Path, art_json=None):
    """Per-frame 4x4 transforms (solver frame) that carry the rest part meshes to each frame of the part motion
    (stage3/articulation_state.json, or `art_json`) -> (transforms, the motion record)."""
    from fulldexart.scene.episode_frame import world_to_solver

    episode_dir = Path(episode_dir)
    (Mo, _) = object_world_matrix(episode_dir)
    art = json.loads(Path(art_json or episode_dir / "stage3/articulation_state.json").read_text(encoding="utf-8"))
    W = world_to_solver(episode_dir)
    Wi = np.linalg.inv(W)
    Moi = np.linalg.inv(Mo)
    Ts = [W @ Mo @ np.asarray(f["transform_local_yup"], float) @ Moi @ Wi for f in art["frames"]]
    return (np.array(Ts), art)


def reference_transform(episode_dir: Path, art, Ts):
    """The transform a part motion is relative to (solver frame, as part_frames): the record's reference_local_yup when it
    has one (the part's pose in the stage-3 geometry), else the transform of its reference frame (default 0)."""
    Lr = art.get("reference_local_yup") if isinstance(art, dict) else None
    if Lr is None:
        return Ts[int((art or {}).get("reference_frame", 0) or 0)]
    from fulldexart.scene.episode_frame import world_to_solver

    (Mo, _) = object_world_matrix(Path(episode_dir))
    W = np.asarray(world_to_solver(Path(episode_dir)), float)
    return W @ np.asarray(Mo, float) @ np.asarray(Lr, float) @ np.linalg.inv(np.asarray(Mo, float)) @ np.linalg.inv(W)
