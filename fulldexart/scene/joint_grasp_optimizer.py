"""The starting point of a grasp's optimization: a grasp template placed on its part, for one hand of the episode.

fitting_source takes the placement of the template (stage3/grasp_retargeting.json) and gives the hand at the episode's hand size, as a
hand of the body model, turned so that its contacts can move the part; the primitive it holds; the part's surface inside and near that
primitive; and the whole object's distance field."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from fulldexart.grasp_synthesis import grasp_episode as GE
from fulldexart.grasp_synthesis import grasp_transfer as GT
from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
from fulldexart.grasp_synthesis.grasp_taxonomy import oppositions as OPPX
from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG
from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as PSDF

__all__ = ["HR", "K", "OPPX", "PSDF", "fitting_source"]  # the grasp synthesis stages read the hand modules here
LENGTHS = ("radius", "height", "radius_base", "radius_top", "half_extents", "half_sizes", "thickness")


def _scaled_dimension_ranges(dim_ranges, scale) -> dict:
    """The size ranges of a template's primitive for a hand `scale` times as large."""
    return {
        key: (np.asarray(value, float) * (float(scale) if key in LENGTHS else 1.0)).tolist()
        for (key, value) in (dim_ranges or {}).items()
    }


def _mesh_surface_gap(points, vertices, faces) -> np.ndarray:
    """The distance of each point to a triangle surface, in metres."""
    import trimesh

    return np.asarray(trimesh.proximity.closest_point(trimesh.Trimesh(vertices, faces, process=False), points)[1], float)


def _json_default(value):
    """json.dumps(default=): arrays as lists, numpy numbers as numbers, paths as text."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _placed_orientation(episode, report, row, grasp, record, scenario, approach, device) -> np.ndarray:
    """The hand's orientation of the placement: from the annotated keyframe, unless the placement did not use it, else from the placed
    hand; the template's own when the template was not placed."""
    from fulldexart.grasp_synthesis.grasp_orientation_source import resolve
    from fulldexart.scene.annotated_keyframes import select_keyframe
    from fulldexart.scene.grasp_placement import schema_category

    keyframe = select_keyframe(
        row["grasp_template"],
        schema_category(record),
        scenario["action"],
        scenario["interaction_semantic_part"],
        source_observations=record["source_observations"],
    )
    placed = (row.get("artifacts") or {}).get("mano_world.npz")
    (orientation, source) = resolve(
        grasp,
        keyframe or row.get("observation"),
        device,
        placed_path=placed and episode / placed,
        facing=GT.facing_frame(np.array([0.0, 0.0, -1.0]), approach),
        use_recording=report.get("use_recording", True),
    )
    if placed and source == "canonical_grasp":
        raise FileNotFoundError(f"the placed hand {episode / placed} is missing")
    return orientation


def _moved(hand, primitive, scale, rotation, translation, device) -> tuple[dict, dict]:
    return (
        PG.transform_params(hand, scale, rotation, translation, device),
        PG.transform_primitive(primitive, scale, rotation, translation),
    )


def _vertices(hand, device) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and joints of a hand."""
    import torch

    with torch.no_grad():
        (vertices, joints) = K.mano_forward(hand, device)
    return (vertices.detach().cpu().numpy(), joints.detach().cpu().numpy())


def _placed(episode, candidate_id, device, hand_side, regrip) -> dict:
    """The placed template, before the schema's grasp optimization policy."""
    from fulldexart.grasp_synthesis.grasp_execution_policy import require_prehensile_fitting
    from fulldexart.scene.articulation_seating import episode_context, slide_along_part
    from fulldexart.scene.config import asset_collection
    from fulldexart.scene.grasp_placement import admissible_grasps
    from fulldexart.scene.episode_object import load_object
    from fulldexart.scene.native_smplx_hand import bind_seed
    from fulldexart.scene.native_smplx_hand import episode_context as body_context
    from fulldexart.scene.object_collision import interaction_field
    from fulldexart.scene.part_mesh_repair import repair_part

    report = json.loads((episode / "stage3/grasp_retargeting.json").read_text(encoding="utf-8"))
    row = next((r for key in ("id", "grasp_template") for r in report["candidates"] if r.get(key) == candidate_id), None)
    if row is None:
        raise KeyError(f"{episode.name}: {candidate_id} was not placed")
    grasp = GE.load_grasp(row["grasp_template"])
    require_prehensile_fitting(grasp)
    scenario = json.loads((episode / "scenario.json").read_text(encoding="utf-8"))
    data = load_object(episode / "stage3")
    feature = GT.grasp_feature_for_pid(
        episode / "stage3/articulated_object_parts.npz",
        int(row["feature_pid"]),
        data["object_world_matrix"],
        grasp["prims"][0]["type"],
    )
    if feature is None:
        raise KeyError(f"{episode.name}: the object has no part {row['feature_pid']}")
    whole = interaction_field(episode / "stage3", feature["center"], device)
    (part_v, part_f) = data["part_world"][int(row["feature_pid"])]
    (part_v, part_f, repair) = repair_part(np.asarray(part_v, float), np.asarray(part_f, np.int64), whole, device)
    record = next(
        r for r in admissible_grasps(scenario, assets=asset_collection(episode)) if r["grasp_template"] == row["grasp_template"]
    )
    camera = np.load(episode / "stage3/manipulation_matching_camera.npz", allow_pickle=True)
    approach = np.asarray(camera["target"], float) - np.asarray(camera["eye"], float)
    approach[2] = 0.0
    approach /= np.linalg.norm(approach) + 1e-09
    orientation = _placed_orientation(episode, report, row, grasp, record, scenario, approach, device)
    contact = np.asarray(row["contact_world_zup"], float)
    (seed_vertices, _) = GT.place_on_axis(
        grasp,
        orientation,
        contact,
        feature["axis"],
        np.array([0.0, 0.0, -1.0]),
        approach,
        offset=float(row.get("offset_m") or 0.0),
        snap_axis=False,
        local_points=feature["verts"],
        local_faces=feature["faces"],
        device=device,
    )
    similarity = PG.similarity_from_seat(grasp["params"], seed_vertices, device=device)
    (hand, primitive) = _moved(grasp["params"], grasp["prims"][0], *similarity, device)
    pins = K.contact_group_vertices(grasp.get("contact_groups"), device=device).tolist()
    (mirror_point, regrip_info) = (contact, None)
    if regrip:
        from fulldexart.scene.regrip import regrip as reshape

        before = _vertices(hand, device)[0]
        (params, primitives, regrip_info) = reshape(grasp, *similarity, part_v, device, **regrip)
        (hand, primitive) = _moved(params, primitives[0], *similarity, device)
        if len(pins):
            mirror_point = contact + (_vertices(hand, device)[0][pins].mean(0) - before[pins].mean(0))
    if hand_side == "left":
        joints = _vertices(hand, device)[1]
        normal = joints[7] - joints[1]
        normal /= np.linalg.norm(normal) + 1e-12
        (hand, _) = GE._right_params_to_left_world(hand, mirror_point, normal, pins, device=device)
        primitive = PG.reflect_primitive_about_plane(primitive, mirror_point, normal)
    else:
        hand = dict(hand, is_rhand=True)
    # the episode's hand size, about the middle of the contacts
    anchor = _vertices(hand, device)[0][pins].mean(0)
    ratio = float(scenario["hand_bone_reference_m"]) / GE.mano_bone_length_sum(hand, device)
    (hand, primitive) = _moved(hand, primitive, ratio, np.eye(3), anchor * (1 - ratio), device)
    hand = bind_seed(hand, body_context(episode), device)
    context = episode_context(episode, record, scenario, data["object_world_matrix"], feature)
    if context is not None:
        contact_faces = K.contact_faces_for_hand(grasp.get("contact_groups"), is_rhand=hand_side == "right", device=device)
        shift = slide_along_part(
            _vertices(hand, device)[0],
            K.mano_faces(hand, device),
            contact_faces,
            object_vertices=data["object_vertices"],
            object_faces=data["object_faces"],
            reference_contact=contact,
            **context,
        )
        if shift is not None:
            (hand, primitive) = _moved(hand, primitive, 1.0, np.eye(3), shift, device)
    scale = similarity[0] * ratio
    vertices = _vertices(hand, device)[0]
    (fit_v, fit_f, _) = PG.extract_voi(
        part_v,
        part_f,
        vertices[np.asarray(pins, int)] if len(pins) else vertices,
        pad_frac=0.1,
        min_pad=max(0.01 * float(scale), 0.0001),
        prim=primitive,
        dim_ranges=_scaled_dimension_ranges(grasp.get("config_space", {}).get("dim_ranges"), scale),
    )
    if not len(fit_f):
        raise RuntimeError(f"{episode.name}: {candidate_id}: the primitive holds no surface of the part")
    return dict(
        row=row,
        grasp=grasp,
        feature=feature,
        articulation_context=context,
        hand=hand,
        hand_side=hand_side,
        primitive=primitive,
        scale=float(scale),
        pins=pins,
        contact=contact,
        orientation_deg=0.0,
        fit_vertices=np.asarray(fit_v, np.float32),
        fit_faces=np.asarray(fit_f, np.int64),
        collision_vertices=np.asarray(part_v, np.float32),
        collision_faces=np.asarray(part_f, np.int64),
        part_repair=repair,
        whole_collision=whole,
        regrip=regrip_info,
    )


def fitting_source(episode, candidate_id, output, device, *, hand_side, regrip=None, placement_cache=None) -> dict:
    """The starting point of the optimization of the template `candidate_id` for the hand `hand_side` (left, right).

    `regrip`: dict(contact, axis, thickness): first re-grip the template for a part of this thickness along this axis at this point
    (regrip). `output`: folder for the files of the schema's grasp optimization policy (interaction_fitting_strategies): the placement is
    turned along a superquadric fitted to the part (part_sq) or to the lever of a faucet handle (region_aligned_lever).

    Returns dict(row, grasp, feature, hand, hand_side, primitive, scale, pins, contact, articulation_context, fit_vertices and fit_faces
    (the part near the primitive), collision_vertices and collision_faces (the part), part_repair, whole_collision, regrip)."""
    from fulldexart.scene.config import asset_collection
    from fulldexart.scene.interaction_fitting_strategies import episode_policy

    episode = Path(episode)
    if hand_side not in ("left", "right"):
        raise ValueError(f"no {hand_side} hand")
    assets = asset_collection(episode)
    scenario = json.loads((episode / "scenario.json").read_text(encoding="utf-8"))
    policy = (episode_policy(scenario, assets=assets) or {}).get("policy", "default")
    # Default fits use the same placed template and whole-object field at
    # every seat. Policies that write a per-candidate asset still run below.
    cacheable = policy == "default" and placement_cache is not None and regrip is None
    key = (episode, candidate_id, str(device), hand_side)
    if cacheable and key in placement_cache:
        return dict(placement_cache[key])
    source = _placed(episode, candidate_id, device, hand_side, regrip)
    if policy == "default":
        if cacheable:
            placement_cache[key] = dict(source)
        return source
    from fulldexart.pipeline.plans import region_sq_fitting as SQ

    if policy == "part_sq":
        folder = Path(output) / "part_sq_asset"
        SQ.prepare_part_asset(
            scenario["asset_source"], scenario["model_id"], int(source["row"]["feature_pid"]), folder, assets=assets
        )
    else:
        folder = Path(output) / "region_sq_asset"
        SQ.prepare_asset(scenario["asset_source"], scenario["model_id"], int(scenario["actuated_pid"]), folder, assets=assets)
    source = SQ.apply_guide(episode, source, folder, device, lever=policy == "region_aligned_lever", axial_roll_deg=0.0)
    return {
        k: v
        for (k, v) in source.items()
        if k not in ("sq_registration", "proxy_fit_vertices", "proxy_fit_faces", "proxy_fit_weight")
    }
