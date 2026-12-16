"""The episode's solver case: the object, its articulation and the body the stance planning works on."""

from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np


def _materialize_manipulation_target_seed(
    grasp_pose: str | Path, articulation_motion: str | Path, output: str | Path
) -> Path:
    grasp_pose = Path(grasp_pose)
    articulation_motion = Path(articulation_motion)
    output = Path(output)
    grasp = np.load(grasp_pose, allow_pickle=True)
    motion = np.load(articulation_motion, allow_pickle=True)
    if "body_pose" not in motion.files or len(motion["body_pose"]) < 2:
        raise ValueError(f"{articulation_motion} has no multi-frame articulation timeline")
    n_frames = int(len(motion["body_pose"]))
    if output.is_file() and output.stat().st_mtime_ns >= max(
        grasp_pose.stat().st_mtime_ns, articulation_motion.stat().st_mtime_ns
    ):
        try:
            existing = np.load(output, allow_pickle=True)
            if (
                str(existing.get("backend", "")) == "accepted_grasp_broadcast"
                and str(existing.get("manipulation_target_source", "")) == str(grasp_pose.resolve())
                and ("body_pose" in existing.files)
                and (len(existing["body_pose"]) == n_frames)
            ):
                return output
        except (OSError, ValueError, KeyError):
            pass
    frame_keys = {"body_pose", "global_orient", "transl", "left_hand_pose", "right_hand_pose", "smplx_joints"}
    required = {"body_pose", "global_orient", "transl", "smplx_joints"}
    missing = required - set(grasp.files)
    if missing:
        raise ValueError(f"{grasp_pose} lacks required fields {sorted(missing)}")
    payload = {}
    for key in grasp.files:
        if key in ("smplx_vertices", "smplx_frame_ids"):
            continue
        value = np.asarray(grasp[key])
        if key in frame_keys:
            if value.ndim == 0 or len(value) != 1:
                raise ValueError(f"accepted grasp field {key} must have one frame, got {value.shape}")
            value = np.repeat(value, n_frames, axis=0)
        payload[key] = value
    payload.update(
        {
            "backend": np.asarray("accepted_grasp_broadcast"),
            "manipulation_target_source": np.asarray(str(grasp_pose.resolve())),
            "object_motion_source": np.asarray("authored_link_transforms"),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.stem}.{os.getpid()}.npz")
    np.savez_compressed(partial, **payload)
    partial.replace(output)
    return output


_BUNDLE: dict = {}


def _episode_case_bundle(episode_dir: str | Path):
    import copy

    k = str(Path(episode_dir).resolve())
    if k not in _BUNDLE:
        _BUNDLE[k] = _episode_case_bundle_build(episode_dir)
    return copy.deepcopy(_BUNDLE[k])


def _episode_case_bundle_build(episode_dir: str | Path):
    episode = Path(episode_dir).resolve()
    stage = episode / "stage3"
    summary = json.loads((stage / "stage3_summary.json").read_text(encoding="utf-8"))
    scenario = summary.get("scenario") or {}
    grasp_parts = scenario.get("grasp_parts") or []
    grasp_part = grasp_parts[0] if grasp_parts else {}
    side = str(grasp_part.get("hand") or "right").lower()
    if side not in ("left", "right"):
        raise ValueError(f"unsupported active hand {side!r}")
    articulation = stage / "articulation_state.json"
    state = json.loads(articulation.read_text(encoding="utf-8"))
    static_target = bool(state.get("static_target_only"))
    values = np.asarray([frame["value"] for frame in state.get("frames") or []], dtype=np.float64)
    if len(values) < (1 if static_target else 2):
        raise ValueError("the articulation has fewer than two frames")
    target_deg = float(np.degrees(abs(values[-1] - values[0])))
    placement = episode / "accepted_iteration.json"
    if not placement.exists():
        placement = episode / "stage1" / "placement_result.json"
    grasp_pose = stage / "grasp_pose.npz"
    articulation_motion = stage / "articulation_motion.npz"
    plan = stage / "manipulation_target_seed.npz"
    from fulldexart.scene.episode_frame import frame_metadata_path

    frame_metadata = frame_metadata_path(episode)
    for path in (articulation, placement, grasp_pose, frame_metadata):
        if not path.exists():
            raise FileNotFoundError(path)
    if static_target:
        plan = grasp_pose
    else:
        _materialize_manipulation_target_seed(grasp_pose, articulation_motion, plan)
    identity_path = episode / "episode_identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else {}
    name = f"{identity.get('category', episode.name)}_{str(identity.get('model_id') or '')[:8]}|generic_grasp"
    case = {
        "name": name,
        "short": episode.name,
        "episode_dir": str(episode),
        "interaction": str(stage / "production_interaction" / "generic"),
        "plan_motion": str(plan),
        "articulation": str(articulation),
        "authored_articulation": str(articulation),
        "placement": str(placement),
        "approach_params": str(frame_metadata),
        "active_side": side,
        "active_side_contract": {
            "active_smplx_slot": side,
            "target_npz": str(grasp_pose),
            "source": "generic_stage3_static_grasp_seed",
        },
        "manipulation_target_source": "accepted_grasp_broadcast",
        "target_travel_deg": None if static_target or state.get("joint_type") == "rigid" else target_deg,
        "authored_rigid_motion": state.get("joint_type") == "rigid",
        "static_target_only": static_target,
        "contact_pid": None if grasp_part.get("pid") is None else int(grasp_part["pid"]),
    }
    if case["contact_pid"] is None:
        raise ValueError("the interaction names no contact part")
    from fulldexart.scene.task_hand_contact import resolve_contact_contract

    contact_contract = resolve_contact_contract(case, side, int(case["contact_pid"]))
    case["requested_hand_side"] = side
    case["contact_contract"] = contact_contract
    case["active_side"] = contact_contract["active_smplx_slot"]
    case["active_side_contract"] = {
        **case["active_side_contract"],
        "requested_hand_side": side,
        "active_smplx_slot": case["active_side"],
        "geometric_verification": contact_contract,
    }
    return (name, case, {"production_manifest": "", "episode": str(episode)})
