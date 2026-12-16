"""How deep the body stands in the episode's object: in the part that moves, at several values of its joint, and in the parts that stay.

The object's parts are brought into the solver frame (y-up, centred on the room). The moving part is one signed distance field, carried
along by the part's transforms; the rest of the object is another. The body is sampled by surface vertices per body region. The hand
that holds the part is left out of the moving part's samples: its contact is the purpose of the interaction."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from fulldexart.scene.episode_frame import world_to_solver

CLEARANCE_M = 0.01
GRID_PITCH_M = 0.006
VERTICES_PER_PART = 48


def apply_affine(points, matrix):
    """Points (..., 3), arrays or tensors, through a 4x4 matrix in their own precision."""
    import torch

    if isinstance(points, torch.Tensor):
        transform = torch.as_tensor(matrix, dtype=points.dtype, device=points.device)
    else:
        points = np.asarray(points)
        transform = np.asarray(matrix, dtype=points.dtype)
    return points @ transform[:3, :3].T + transform[:3, 3]


def _without_contained(parts, pids, tolerance=1e-09) -> list:
    """The parts whose vertices do not all lie on another, larger one: a door's mesh holds its handle's, and two copies of a surface would
    break the distance field."""
    from scipy.spatial import cKDTree

    kept = []
    for pid in sorted(pids, key=lambda p: len(parts[p][0]), reverse=True):
        vertices = np.asarray(parts[pid][0], np.float64)
        if not any(
            len(vertices) <= len(parts[o][0])
            and float(cKDTree(np.asarray(parts[o][0], np.float64)).query(vertices, k=1)[0].max()) <= tolerance
            for o in kept
        ):
            kept.append(pid)
    return [pid for pid in pids if pid in kept]


def articulated_part_samples(case, k, state_path=None) -> dict:
    """The moving parts at `k` frames of the motion evenly spaced in the joint's value, in the solver frame: dict(base_vertices and faces at
    the first frame, sampled_vertices (k, V, 3), relative_transforms (k, 4, 4) from the first frame, selected_frames, sampled_values,
    affected_pids, affected_pids_source (the parts the motion names))."""
    from fulldexart.body_motion.arm_anatomy import _sample_frames
    from fulldexart.scene.episode_object import load_object, placement_world_matrix
    from fulldexart.scene.object_collision import _dedupe_pids

    state = json.loads(Path(state_path or case["authored_articulation"]).read_text(encoding="utf-8"))
    selected = _sample_frames(state, int(k))
    frames = [state["frames"][int(i)] for i in selected]
    parts = _dedupe_pids(load_object(Path(case["episode_dir"]) / "stage3")["part_world"])
    moving = [int(pid) for pid in state["affected_pids"]]
    pids = _without_contained(parts, moving)
    (vertices, faces, offset) = ([], [], 0)
    for pid in pids:
        vertices.append(np.asarray(parts[pid][0], np.float64))
        faces.append(np.asarray(parts[pid][1], np.int64) + offset)
        offset += len(parts[pid][0])
    to_solver = world_to_solver(case["episode_dir"])
    from_solver = np.linalg.inv(to_solver)
    M = np.asarray(placement_world_matrix(json.loads(Path(case["placement"]).read_text(encoding="utf-8"))), np.float64)
    transforms = [np.asarray(f["transform_local_yup"], np.float64) for f in frames]
    relative = np.stack([to_solver @ _world_delta(M, T, transforms[0]) @ from_solver for T in transforms])
    base = apply_affine(np.concatenate(vertices, axis=0), to_solver)
    return dict(
        base_vertices=base,
        faces=np.concatenate(faces, axis=0),
        sampled_vertices=np.stack([apply_affine(base, T) for T in relative]),
        relative_transforms=relative,
        selected_frames=selected,
        sampled_values=np.asarray([f["value"] for f in frames], np.float64),
        affected_pids=pids,
        affected_pids_source=moving,
    )


def _closest_rotation(matrix) -> np.ndarray:
    (u, _, vt) = np.linalg.svd(np.asarray(matrix, np.float64))
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def _world_delta(M, transform, reference) -> np.ndarray:
    """The rigid scene transform that takes a part placed by `M` from `reference` to `transform` (both in the object's frame): a turn
    about the joint's pivot and a slide, also when `M` scales the object differently along its axes."""
    local = transform @ np.linalg.inv(reference)
    rotation = _closest_rotation(local[:3, :3])
    linear = M[:3, :3]
    turned = _closest_rotation(linear @ rotation @ np.linalg.inv(linear))
    system = np.eye(3, dtype=np.float64) - rotation
    pivot = np.linalg.lstsq(system, local[:3, 3], rcond=None)[0]
    slide = local[:3, 3] - system @ pivot
    pivot = (M @ np.r_[pivot, 1.0])[:3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = turned
    out[:3, 3] = pivot - turned @ pivot + linear @ slide
    return out


def body_samples(model, betas, device, vertices_per_part, without=None) -> tuple:
    """(vertex ids of the body's surface samples, {body region: their columns}), without the region `without`."""
    import torch
    from fulldexart.body_motion.body_self_collision import BodySelfCollision

    regions = BodySelfCollision(model, betas, device=device, vertices_per_part=vertices_per_part).members
    regions = {name: ids for (name, ids) in regions.items() if name != without}
    ids = torch.cat(list(regions.values())).unique().sort().values
    columns = {}
    for name, members in regions.items():
        at = torch.searchsorted(ids, members)
        columns[name] = at[(at < len(ids)) & (ids[at.clamp(max=len(ids) - 1)] == members)].detach().cpu().tolist()
    return (ids, columns)


def _grid_file(kind, case, pids, pitch, *arrays) -> Path:
    digest = hashlib.sha1(b"".join(a.tobytes() for a in arrays)).hexdigest()[:12]
    return (
        Path(tempfile.gettempdir())
        / "fulldexart_barriers"
        / f"{kind}_{Path(case['episode_dir']).name}_{'-'.join(map(str, pids)) or 'none'}_{digest}_{1000 * pitch:g}mm.npz"
    )


class StaticTaskObjectBarrier:
    """The parts of the object that do not move. `margin_m`: the clearance the body keeps; the hand that holds the part keeps none."""

    def __init__(
        self,
        case,
        model,
        betas,
        active_side,
        device="cpu",
        *,
        excluded_pids=(),
        vertices_per_part=VERTICES_PER_PART,
        whole_carry=False,
    ):
        from fulldexart.scene.object_collision import SceneCollision, scene_geometry

        pids = sorted({int(p) for p in excluded_pids})
        carried = whole_carry or json.loads(Path(case["authored_articulation"]).read_text(encoding="utf-8"))["joint_type"] == "rigid"
        (vertices, faces, _) = scene_geometry(Path(case["episode_dir"]) / "stage3", exclude_pids=pids, allow_empty=carried)
        vertices = apply_affine(vertices, world_to_solver(case["episode_dir"]))
        self.margin_m = CLEARANCE_M
        (self.proxy_ids, self.columns) = body_samples(model, betas, device, vertices_per_part)
        self.active_hand_columns = self.columns.get(f"{str(active_side).lower()[0]}_hand", [])
        self.barrier = None
        if len(faces):
            cache = _grid_file(
                "fixed_object", case, pids, GRID_PITCH_M, np.asarray(vertices, np.float32), np.asarray(faces, np.int32)
            )
            self.barrier = SceneCollision(vertices, faces, device=device, info={}).build_grid(
                pitch=GRID_PITCH_M, pad=0.06, cache_path=cache
            )

    def margins(self, like):
        """The clearance of every sample, as a tensor like `like`."""
        out = like.new_full((len(self.proxy_ids),), self.margin_m)
        if self.active_hand_columns:
            out[self.active_hand_columns] = 0.0
        return out

    def depths(self, vertices):
        """How far every sample falls short of its clearance (bodies, samples), in metres, for body vertices (bodies, V, 3)."""
        points = vertices[:, self.proxy_ids]
        if self.barrier is None:
            return points[..., 0] * 0.0
        signed = self.barrier.signed_distance(points.reshape(-1, 3)).reshape(len(vertices), -1)
        return (self.margins(signed)[None] - signed).clamp(min=0.0)


class MovingPartBarrier:
    """The moving parts at `k` frames of their motion."""

    def __init__(self, case, model, betas, active_side, k, device="cpu", *, state_path=None, vertices_per_part=VERTICES_PER_PART):
        from fulldexart.scene.object_collision import SceneCollision

        self.k = int(k)
        self.margin_m = CLEARANCE_M
        self.samples = articulated_part_samples(case, self.k, state_path)
        (self.proxy_ids, self.columns) = body_samples(
            model, betas, device, vertices_per_part, without=f"{str(active_side).lower()[0]}_hand"
        )
        (base, transforms) = (self.samples["base_vertices"], self.samples["relative_transforms"])
        cache = _grid_file(
            "moving_part",
            case,
            self.samples["affected_pids"],
            GRID_PITCH_M,
            np.asarray(base, np.float32),
            np.asarray(transforms, np.float32),
        )
        field = SceneCollision(base, self.samples["faces"], device=device, info={}).build_grid(
            pitch=GRID_PITCH_M, pad=0.04, cache_path=cache
        )
        self.barriers = [
            field.transformed(lambda p, M=T: apply_affine(p, M), inverse=lambda p, M=np.linalg.inv(T): apply_affine(p, M))
            for T in transforms
        ]

    def margins(self, like):
        return like.new_full((len(self.proxy_ids),), self.margin_m)

    def depths(self, vertices):
        """As StaticTaskObjectBarrier.depths, for bodies in groups of k: the i-th body of a group against the part at the i-th frame."""
        import torch

        groups = vertices[:, self.proxy_ids].reshape(-1, self.k, len(self.proxy_ids), 3)
        depths = [
            b.penetration(groups[:, i].reshape(-1, 3), margin=self.margin_m).reshape(len(groups), -1)
            for (i, b) in enumerate(self.barriers)
        ]
        return torch.stack(depths, dim=1).reshape(len(vertices), -1)
