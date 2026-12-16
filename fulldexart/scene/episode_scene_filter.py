"""The room of an episode without the furniture behind the person.

A person stands on one side of the object; furniture wholly behind them, within 2 m, only takes the room to approach. It is left out of
the episode's scene, unless something that stays stands on it. Walls, doors, windows, stairs and the object never go. What stands on what
is read from the meshes: rays from a thing's underside that meet another within 5 cm. The original scene file is not changed; the result
lies in stage1/filtered_scene/ (room_preview.glb, scene_metadata.json, hssd_scene_spec.json, filter_report.json)."""

from pathlib import Path
import json
import re
import numpy as np

REAR_RADIUS_M = 2.0


def is_architecture(obj, labels):
    """Whether an object is part of the building (walls, doors, windows, stairs, railings): by its label or its name."""
    if labels.get("super_category") == "arch" or obj.get("hssd_object_type") in ("door", "window", "architecture"):
        return True
    name = re.sub("([a-z])([A-Z])", "\\1 \\2", obj.get("hssd_name", "")).lower()
    name = re.sub("\\d+", " ", name)
    return bool(
        re.search(
            "\\b(stairs?|staircase|stairway|skirting\\s*board|baseboard|balustrade|railing|balcony rail|banister|handrail|structural beam|structural column|doorframe|window frame)\\b",
            name,
        )
    )


def prune_glb(source, destination, names):
    """A copy of a scene file without the named nodes and everything below them -> how many nodes were removed."""
    from pygltflib import GLTF2

    gltf = GLTF2().load(str(source))
    removed = {i for (i, n) in enumerate(gltf.nodes) if n.name in names}
    pending = list(removed)
    while pending:
        for child in gltf.nodes[pending.pop()].children or []:
            if child not in removed:
                removed.add(child)
                pending.append(child)
    for i, n in enumerate(gltf.nodes):
        if i in removed:
            n.mesh = None
            n.camera = None
            n.skin = None
        n.children = [i for i in n.children or [] if i not in removed]
    for scene in gltf.scenes:
        scene.nodes = [i for i in scene.nodes or [] if i not in removed]
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(destination))
    return len(removed)


def rear_intersection(low, high, origin, forward):
    """Whether a footprint (the xy box `low` to `high`) lies wholly behind a person at `origin` facing `forward` and reaches into the half
    disc of REAR_RADIUS_M behind them.
    """
    from shapely.geometry import Polygon, box

    forward = np.asarray(forward, float)
    forward /= np.linalg.norm(forward)
    (low, high, origin) = (np.asarray(low), np.asarray(high), np.asarray(origin))
    frontmost = np.where(forward >= 0.0, high[:2], low[:2])
    if float(np.dot(frontmost - origin, forward)) > 1e-08:
        return False
    side = np.array([-forward[1], forward[0]])
    angles = np.linspace(-np.pi / 2, np.pi / 2, 129)
    arc = [origin + REAR_RADIUS_M * (-forward * np.cos(a) + side * np.sin(a)) for a in angles]
    return Polygon(arc).intersection(box(*low[:2], *high[:2])).area > 1e-08


def support_edges(objects, source):
    """[[supporting object, what stands on it]] among the objects of a scene and the episode's object ('__task__')."""
    import trimesh

    scene = trimesh.load(source, force="scene", process=False)
    parents = scene.graph.transforms.parents
    groups = {o["name"]: [] for o in objects}
    groups["__task__"] = []
    for node in scene.graph.nodes_geometry:
        ancestor = node
        visited = set()
        while ancestor not in groups and ancestor in parents and (ancestor not in visited):
            if str(ancestor).startswith("artiverse_"):
                ancestor = "__task__"
                break
            visited.add(ancestor)
            ancestor = parents[ancestor]
        if ancestor not in groups:
            continue
        (transform, geom) = scene.graph.get(node)
        mesh = scene.geometry[geom].copy()
        mesh.apply_transform(transform)
        mesh.vertices = np.asarray(mesh.vertices)[:, [0, 2, 1]] * [1, -1, 1]
        groups[ancestor].append(mesh)
    meshes = {n: trimesh.util.concatenate(ms) for (n, ms) in groups.items() if ms}
    objects = list(objects)
    if "__task__" in meshes:
        bounds = meshes["__task__"].bounds
        objects.append({"name": "__task__", "world_bbox_min": bounds[0], "world_bbox_max": bounds[1]})
    edges = []
    for child in objects:
        (cl, ch) = (np.array(child["world_bbox_min"]), np.array(child["world_bbox_max"]))
        for parent in objects:
            if parent is child or parent["name"] not in meshes:
                continue
            (pl, ph) = (np.array(parent["world_bbox_min"]), np.array(parent["world_bbox_max"]))
            (lo, hi) = (np.maximum(cl[:2], pl[:2]), np.minimum(ch[:2], ph[:2]))
            if np.any(hi <= lo) or pl[2] >= cl[2] or ph[2] < cl[2] - 0.05:
                continue
            xy = np.array(np.meshgrid(*[np.linspace(a, b, 5) for (a, b) in zip(lo, hi)])).reshape(2, -1).T
            if child["name"] not in meshes:
                continue
            origins = np.column_stack([xy, np.full(len(xy), cl[2] - 0.06)])
            (underside, _, _) = meshes[child["name"]].ray.intersects_location(
                origins, np.tile([0.0, 0.0, 1.0], (len(xy), 1)), multiple_hits=False
            )
            underside = underside[underside[:, 2] <= cl[2] + 0.05]
            if not len(underside):
                continue
            origins = underside + [0.0, 0.0, 0.005]
            (hits, ray_indices, _) = meshes[parent["name"]].ray.intersects_location(
                origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1)), multiple_hits=False
            )
            if len(hits) and np.any(np.abs(hits[:, 2] - underside[ray_indices, 2]) <= 0.05):
                edges.append([parent["name"], child["name"]])
    return edges


def support_protection(directly_protected, task_objects, edges):
    """(what stays, what carries the object): the things already kept, and everything the object stands on, down to the floor. What carries
    only a kept wall or door is not protected by it.
    """
    task_supports = set(task_objects)
    while True:
        enlarged = task_supports | {
            a for (a, b) in edges if b in task_supports and b not in set(directly_protected) - set(task_objects)
        }
        if enlarged == task_supports:
            return (set(directly_protected) | task_supports, task_supports)
        task_supports = enlarged


def removal_closure(reasons, edges, protected):
    """The removed things with everything that stands on them."""
    reasons = dict(reasons)
    changed = True
    while changed:
        changed = False
        for parent, child in edges:
            if parent in reasons and child not in reasons and (child not in protected):
                reasons[child] = "supported_by:" + parent
                changed = True
    return reasons


POLICY = {"version": 6, "policy": "whole_footprint_behind_reference"}
CONTEXT = "hssd_context_"  # the names of the furniture in the scene file


def filter_episode(episode_dir, root_solver, forward_solver):
    """Filter the scene for a person at `root_solver` (solver frame) facing `forward_solver` -> the report, also when the episode already has it;
    None for a scene that is not an HSSD scene."""
    from fulldexart.scene.hssd_scene import animate_model_reason, fp_object_metadata
    from fulldexart.scene.scene_environment_collision import room_frame

    stage = Path(episode_dir) / "stage1"
    if not (stage / "hssd_scene_spec.json").exists():
        return None
    (metadata, spec) = (json.loads((stage / f).read_text(encoding="utf-8")) for f in ("scene_metadata.json", "hssd_scene_spec.json"))
    ((cx, cy), floor) = room_frame(episode_dir)
    root = np.asarray(root_solver, np.float64)
    (here, ahead) = (np.array([p[0] + cx, -(p[2] - cy), p[1] + float(floor)]) for p in (root, root + forward_solver))
    (origin, forward) = (here[:2], ahead[:2] - here[:2])
    signature = dict(POLICY, root_world=here.tolist(), forward_world_xy=forward.tolist(), **_times(stage))
    report_path = stage / "filtered_scene/filter_report.json"
    if report_path.exists() and report_path.with_name("room_preview.glb").exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous["signature"] == signature:
            return previous
    (objects, target) = (metadata["objects"], spec["target"]["model_id"])
    labels = fp_object_metadata() if any(o["name"].startswith(CONTEXT) for o in objects) else {}
    task = {"__task__"} | {o["name"] for o in objects if o.get("hssd_model_id") == target}
    (kept, removed) = (set(task), {})
    for o in objects:
        if is_architecture(o, labels.get(o.get("hssd_model_id"), {})) or not o["name"].startswith(CONTEXT):
            kept.add(o["name"])
        elif o["name"] not in task and animate_model_reason(o.get("hssd_model_id")):
            removed[o["name"]] = "human_or_animal"
        elif o["name"] not in task and rear_intersection(o["world_bbox_min"], o["world_bbox_max"], origin, forward):
            removed[o["name"]] = "wholly_behind_within_2m_rear_disc"
    edges = support_edges(objects, stage / "room_preview.glb")
    (protected, supports) = support_protection(kept, task, edges)
    removed = removal_closure({k: v for (k, v) in removed.items() if k not in protected}, edges, protected)
    report = {
        "signature": signature,
        "rear_radius_m": REAR_RADIUS_M,
        "removed": removed,
        "protected": sorted(protected),
        "directly_protected": sorted(kept),
        "task_support_protected": sorted(supports),
        "support_edges": edges,
    }
    return write_filtered(episode_dir, report)


def _times(stage) -> dict:
    return {
        f"{key}_mtime_ns": (stage / name).stat().st_mtime_ns
        for (key, name) in (("source", "room_preview.glb"), ("metadata", "scene_metadata.json"))
    }


def write_filtered(episode_dir, report) -> dict:
    """Write stage1/filtered_scene/ of an episode from a filter report (`removed`: {object name: why}) -> the report as written, bound to
    the episode's scene files."""
    stage = Path(episode_dir) / "stage1"
    out = stage / "filtered_scene"
    out.mkdir(exist_ok=True)
    removed = set(report["removed"])
    (metadata, spec) = (json.loads((stage / f).read_text(encoding="utf-8")) for f in ("scene_metadata.json", "hssd_scene_spec.json"))
    gone = {o.get("hssd_instance_id") for o in metadata["objects"] if o["name"] in removed}
    metadata["objects"] = [o for o in metadata["objects"] if o["name"] not in removed]
    spec["context"] = [
        dict(c, source_node_name=f"{CONTEXT}{i:03d}_{c['model_id'][:8]}")
        for (i, c) in enumerate(spec["context"])
        if c["instance_id"] not in gone
    ]
    nodes = prune_glb(stage / "room_preview.glb", out / "room_preview.glb", removed)
    report = dict(
        report,
        signature=dict(report["signature"], **_times(stage)),
        removed_node_count=nodes,
        kept_object_count=len(metadata["objects"]),
    )
    for name, data in (("scene_metadata", metadata), ("hssd_scene_spec", spec), ("filter_report", report)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return report
