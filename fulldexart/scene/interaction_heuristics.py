"""What the parts of an object are like: the labels that decide which grasps an interaction schema admits.

A schema's program asks for labels of the part it moves (its heuristic nodes): how the part's joint works, whether a door has a
handle and of which kind, the shape of a knob, a switch or a faucet's handle. The object catalog lists every part of an object
collection that a schema can move, with its joints; each label is computed from a row of it, from the joints or from the part's
mesh. Catalog and labels are stored in the output root.

label_corrections.json (beside the annotated keyframes) holds the few labels that were corrected by hand, each for one state of
the object's files."""

from __future__ import annotations
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import numpy as np
from fulldexart import paths
from fulldexart.representation import schemas
from fulldexart.scene import config
from fulldexart.scene.asset_split import require_allowed_asset, split_by_category
from fulldexart.scene.interaction_categories import component_parts, is_group, members
from fulldexart.scene.interaction_program import digest

ARTICULATION_SUFFIXES = (".verified.articulations.json", ".corrected.articulations.json", ".articulations.json")
APPLIANCES = ("microwave", "oven")  # their doors and controls have rows of their own
CONTROL_LABELS = ("knob", "button", "control_button", "door_release_button")
CATALOG_VERSION = 2

# label name -> its values; `outputs`: joints a label resolves, as {port: path in the label's record}
REGISTRY = {
    "part_joint_kind": dict(
        version=1, labels=["revolute", "continuous", "prismatic", "prismatic_free", "screw", "none", "multiple"]
    ),
    "cap_articulation": dict(version=1, labels=["prismatic", "screw", "unknown"]),
    "furniture_handle_presence": dict(version=1, labels=["present", "absent", "unknown"]),
    "furniture_handle_type": dict(
        version=3,
        labels=[
            "cavity_handle",
            "solid_handle",
            "knob",
            "articulated_circle",
            "articulated_cavity",
            "articulated_stick",
            "mixed",
            "other",
            "none",
            "unknown",
        ],
    ),
    "knob_shape": dict(
        version=1,
        labels=[
            "round",
            "ribbed_knurled",
            "lobed_polygonal",
            "round_with_pointer",
            "round_with_grip_ridge",
            "bar_two_ears",
            "cross_multi_arm",
            "lever_one_side",
            "push_slide",
            "unknown",
        ],
    ),
    "switch_kind": dict(version=1, labels=["rocker", "toggle_lever", "pull_rod_chain", "push_button", "slide", "unknown"]),
    "lid_handle": dict(version=2, labels=["knob", "loop_bail_tab", "none", "unknown"]),
    "faucet_handle_shape": dict(version=4, labels=["knob", "round_stem_lever", "flat_paddle_lever", "other", "unknown"]),
    "faucet_mechanism": dict(
        version=2, labels=["single_continuous", "dual_revolute", "push_button", "single_revolute", "other", "unknown"]
    ),
    "faucet_joint_roles": dict(
        version=2,
        labels=["resolved", "not_applicable", "unknown"],
        outputs={
            "flow": {"type": "joint", "path": ["roles", "flow"]},
            "temperature": {"type": "joint", "path": ["roles", "temperature"]},
        },
    ),
    "faucet_spout_articulation": dict(
        version=1, labels=["rotational", "not_articulated", "unknown"], outputs={"joint": {"type": "joint", "path": ["joint"]}}
    ),
}


def semantic_parts(directory, model):
    """({part id: label}, where it was read) of an object: from the nodes of its segmented mesh, else from part_names.json."""
    mesh = Path(directory) / f"{model}.segmented.glb"
    if mesh.exists():
        with mesh.open("rb") as stream:
            (magic, version, _) = struct.unpack("<4sII", stream.read(12))
            (size, kind) = struct.unpack("<I4s", stream.read(8))
            if magic != b"glTF" or version != 2 or kind != b"JSON":
                raise ValueError(f"{mesh}: not a binary glTF 2.0 file")
            gltf = json.loads(stream.read(size))
        labels = {}
        for node in gltf.get("nodes", []):
            x = node.get("extras") or {}
            pid = x.get("scenePid", x.get("id"))
            label = x.get("label") or x.get("name") or node.get("name")
            if pid is not None and label:
                labels[int(pid)] = str(label)
        if labels:
            return (labels, "segmented_glb")
    path = Path(directory) / "part_names.json"
    names = json.loads(path.read_text(encoding="utf-8")).get("by_pid", {}) if path.exists() else {}
    return ({int(pid): n.get("segmentation", {}).get("name", "") for (pid, n) in names.items()}, "part_names")


def normalized_joints(data):
    """The joints of an articulation file, one per axis: a universal joint gives two revolute ones. `index` is the joint's place in
    the file, `id` = '<part>:<index>' (with ':axis0' / ':axis1' for a universal joint)."""
    joints = []
    for index, a in enumerate(data.get("articulations", [])):
        axes = [(a.get("axis"), a.get("rangeMin"), a.get("rangeMax"), None)]
        if a.get("type") == "universal":
            axes = [
                (a.get("axis1"), a.get("rangeMin"), a.get("rangeMax"), 0),
                (a.get("axis2"), a.get("rot2RangeMin"), a.get("rot2RangeMax"), 1),
            ]
        for axis, lo, hi, coordinate in axes:
            jid = f"{a['pid']}:{index}" + (f":axis{coordinate}" if coordinate is not None else "")
            joints.append(
                dict(
                    index=index,
                    id=jid,
                    pid=int(a["pid"]),
                    type="revolute" if coordinate is not None else a.get("type", "fixed"),
                    axis=axis or [0, 0, 0],
                    origin=a.get("origin", [0, 0, 0]),
                    range_min=float(lo) if lo is not None and np.isfinite(lo) else 0,
                    range_max=float(hi) if hi is not None and np.isfinite(hi) else 0,
                    source_coordinate=coordinate,
                    motion_states=a.get("motionStates", {}),
                )
            )
    return joints


# ---- the object catalog


def articulation_file(assets, category, source, model):
    """The joints file of an object (verified, else corrected, else as distributed), or None."""
    directory = config.asset_dir(assets, category, source, model)
    return next((directory / f"{model}{s}" for s in ARTICULATION_SUFFIXES if (directory / f"{model}{s}").exists()), None)


def _object(assets, category, source, model):
    """What the rows of an object share, or None when it has no articulation file."""
    directory = config.asset_dir(assets, category, source, model)
    f = articulation_file(assets, category, source, model)
    if f is None:
        return None
    mesh = directory / f"{model}.segmented.glb"
    data = json.loads(f.read_text(encoding="utf-8"))
    (labels, label_source) = semantic_parts(directory, model)
    size = mesh.stat().st_size if mesh.exists() else None
    return dict(
        file=f.name,
        data=data,
        labels=labels,
        label_source=label_source,
        joints=normalized_joints(data),
        has_mesh=size is not None,
        revision=digest({"articulations": data, "labels": labels, "mesh_bytes": size}),
    )


def _row(o, category, source, model, pid, status, **more):
    return dict(
        id=f"{source}/{model}/{pid}",
        category=category,
        source=source,
        model=model,
        pid=pid,
        semantic_status=status,
        semantic_source=o["label_source"],
        part_label=o["labels"].get(pid),
        joints=[j for j in o["joints"] if j["pid"] == pid],
        articulation_source=o["file"],
        asset_revision=o["revision"],
        **more,
    )


def _moves(o, pid, still=("fixed",)):
    return any(j["pid"] == pid and j["type"] not in still for j in o["joints"])


def _faucet_rows(o, category, source, model):
    """Switches and spouts, of a faucet or of an object that carries one."""
    parts = component_parts("faucet", category)
    if parts is None:
        pids = [p for (p, label) in o["labels"].items() if any(w in label.lower() for w in ("switch", "spout"))]
    else:
        pids = [p for (p, label) in o["labels"].items() if label.lower() in parts]
    if not pids and parts is None:
        return [
            dict(
                id=f"{source}/{model}/unresolved",
                category="faucet",
                source=source,
                model=model,
                pid=None,
                joints=[],
                semantic_status="missing_switch_label",
                semantic_source=o["label_source"],
                part_labels=o["labels"],
                unbound_joints=o["joints"],
                articulation_source=o["file"],
                asset_revision=o["revision"],
            )
        ]
    return [_row(o, category, source, model, p, "spout" if "spout" in o["labels"][p].lower() else "switch") for p in sorted(pids)]


def _furniture_rows(o, category, source, model):
    """Doors and drawers, with the handles that hang on them."""
    if not o["has_mesh"]:
        return []
    parents = {int(k): v for (k, v) in (o["data"].get("graphParentByPid") or {}).items()}
    rows = []
    for pid, label in sorted(o["labels"].items()):
        if label in ("door", "drawer"):
            handles = [h for (h, name) in sorted(o["labels"].items()) if name == "handle" and parents.get(h) == pid]
            rows.append(
                _row(
                    o,
                    category,
                    source,
                    model,
                    pid,
                    label,
                    part_graph=bool(parents),
                    handles=[dict(pid=h, joints=[j for j in o["joints"] if j["pid"] == h]) for h in handles],
                )
            )
    return rows


def _bottle_rows(o, category, source, model):
    """Lids, caps and corks."""
    return [
        _row(o, category, source, model, p, label.lower())
        for (p, label) in o["labels"].items()
        if label.lower() in ("lid", "cap", "cork")
    ]


def _appliance_rows(o, category, source, model):
    """The doors, knobs and buttons that move."""
    doors = [
        _row(o, category, source, model, p, "door")
        for (p, label) in o["labels"].items()
        if label.lower() == "door" and _moves(o, p)
    ]
    return doors + [
        _row(o, category, source, model, p, label.lower())
        for (p, label) in o["labels"].items()
        if label.lower() in CONTROL_LABELS and _moves(o, p)
    ]


def _part_rows(o, category, source, model):
    """Every labelled part with a joint. A free joint after a prismatic one marks a part that lifts off."""
    return [
        _row(o, category, source, model, p, label.lower())
        for (p, label) in sorted(o["labels"].items())
        if _moves(o, p, ("fixed", "free"))
    ]


def _target_rows(o, category, source, model):
    """The parts that the category's own schemas move (a storage chest's lid; its doors and drawers are the furniture's)."""
    targets = {
        n["part"]
        for s in schemas.load_schemas(category)
        for n in s["program"]["nodes"]
        if n["kind"] == "target" and not n.get("relation")
    }
    return [r for r in _part_rows(o, category, source, model) if r["semantic_status"] in targets]


def _catalog_groups():
    """[(rows function, categories)]: which parts of which categories are in the catalog."""
    own = {"faucet", "bottle", *APPLIANCES}
    groups = [c for c in schemas.list_categories() if is_group(c)]
    covered = own | set(groups) | {c for g in groups for c in members(g)}
    categories = schemas.list_categories()
    return [
        (_faucet_rows, members("faucet")),
        (_furniture_rows, members("furniture")),
        (_bottle_rows, ("bottle",)),
        (_appliance_rows, APPLIANCES),
        (_part_rows, [c for c in categories if c not in covered]),
        (_target_rows, [c for c in categories if c in covered - own and not is_group(c)]),
    ]


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=4)
def catalog(assets):
    """The movable parts of a collection (a configs/paths.yaml entry), one row each: object, part, label, joints and
    the collection itself (`assets`).

    Building it reads the joints and labels of every object of the split; the rows are stored, keyed by the split and by the size
    and time of those files."""
    from concurrent.futures import ThreadPoolExecutor

    split = split_by_category(assets)
    jobs = [
        (rows, c, s, m)
        for (rows, categories) in _catalog_groups()
        for c in categories
        for (s, m) in sorted(split.get(c, ()))
    ]

    def state(job):
        (_, c, s, m) = job
        out = []
        for name in (".segmented.glb", *ARTICULATION_SUFFIXES):
            try:
                st = (config.asset_dir(assets, c, s, m) / f"{m}{name}").stat()
                out.append([c, s, m, name, st.st_size, st.st_mtime_ns])
            except OSError:
                pass
        return out

    def build(job):
        (rows, c, s, m) = job
        o = _object(assets, c, s, m)
        return [dict(r, assets=assets) for r in rows(o, c, s, m)] if o else []

    with ThreadPoolExecutor(16) as pool:
        key = digest(
            [
                CATALOG_VERSION,
                str(config.meshes_root(assets)),
                [rows.__name__ for (rows, _, _, _) in jobs],
                list(pool.map(state, jobs)),
            ]
        )
        stored = config.output_root() / "cache" / "object_catalog" / f"{assets}.json"
        if stored.exists():
            saved = json.loads(stored.read_text(encoding="utf-8"))
            if saved.get("key") == key:
                return saved["rows"]
        rows = [r for found in pool.map(build, jobs) for r in found]
    _write_json(stored, dict(key=key, rows=rows))
    return json.loads(json.dumps(rows))


def asset_path(source, model, category="faucet", *, assets):
    """The folder of an object of the collection's split."""
    if not source or not model or not category or any("/" in x or ".." in x for x in (source, model, category)):
        raise ValueError(f"not an object: {category}/{source}/{model}")
    require_allowed_asset(category, source, model, assets=assets)
    folder = config.asset_dir(assets, category, source, model)
    if not folder.is_dir():
        raise ValueError(f"{folder} does not exist")
    return folder


@lru_cache(maxsize=24)
def geometry(source, model, category="faucet", *, assets):
    """The meshes of an object's parts in its own frame: [dict(pid, vertices, faces)]."""
    from fulldexart.scene import segmented_glb

    mesh = segmented_glb.load(asset_path(source, model, category, assets=assets) / f"{model}.segmented.glb")
    vertices = np.asarray(mesh.vertices, float)
    faces = np.asarray(mesh.faces, int)
    segments = np.asarray(mesh.segmentation_map, int)
    parts = []
    for pid in np.unique(segments):
        (used, local) = np.unique(faces[segments == pid], return_inverse=True)
        parts.append(dict(pid=int(pid), vertices=vertices[used], faces=local.reshape(-1, 3)))
    return parts


# ---- labels from the joints


def cap_articulation(row, parts):
    joints = [j for j in row["joints"] if j["type"] != "fixed"]
    label = joints[0]["type"] if len(joints) == 1 and joints[0]["type"] in ("screw", "prismatic") else "unknown"
    return dict(label=label, evidence={"joint_ids": [j["id"] for j in joints], "joint_types": [j["type"] for j in joints]})


def part_joint_kind(row, parts):
    """The type of the part's one moving joint; 'prismatic_free' is a part that lifts off at the end of a slide."""
    moving = [j for j in row["joints"] if j["type"] not in ("fixed", "free")]
    label = "none" if not moving else "multiple" if len(moving) > 1 else moving[0]["type"]
    if label == "prismatic" and any(j["type"] == "free" for j in row["joints"]):
        label = "prismatic_free"
    if label not in REGISTRY["part_joint_kind"]["labels"]:
        label = "none"
    return dict(
        label=label,
        evidence={"joint_ids": [j["id"] for j in row["joints"]], "joint_types": [j["type"] for j in row["joints"]]},
        confidence="high",
    )


def furniture_handle_presence(row, parts):
    if not row.get("part_graph"):
        return dict(label="unknown", evidence={"reason": "the object has no part hierarchy"}, confidence="unknown")
    pids = [h["pid"] for h in row.get("handles", [])]
    return dict(label="present" if pids else "absent", evidence={"handle_pids": pids}, confidence="high")


def faucet_mechanism(row, parts):
    types = [j["type"] for j in row["joints"] if j["type"] != "fixed"]
    known = {
        ("continuous",): "single_continuous",
        ("revolute", "revolute"): "dual_revolute",
        ("prismatic",): "push_button",
        ("revolute",): "single_revolute",
    }
    label = known.get(tuple(types), "other" if types else "unknown")
    return dict(label=label, evidence={"joint_types": types}, confidence="high" if label != "unknown" else "unknown")


def faucet_joint_roles(row, parts):
    """Which of the two axes of a faucet handle sets the flow and which the temperature: at one pivot, the axis with the wide swivel
    range sets the temperature, the one with the short tilt the flow."""
    mechanism = faucet_mechanism(row, parts)["label"]
    if row.get("pid") is None or mechanism == "unknown":
        return dict(label="unknown", roles={}, evidence={"reason": "no joint"})
    if mechanism != "dual_revolute":
        return dict(label="not_applicable", roles={}, evidence={"reason": "not two revolute axes"})
    joints = [j for j in row["joints"] if j["type"] != "fixed"]
    axes = np.asarray([j["axis"] for j in joints], float)
    norms = np.linalg.norm(axes, axis=1)
    ranges = np.asarray([abs(j["range_max"] - j["range_min"]) for j in joints])
    evidence = {"ranges_deg": np.rad2deg(ranges).tolist()}
    if not np.isfinite(axes).all() or min(norms) < 1e-09:
        return dict(label="unknown", roles={}, evidence=dict(evidence, reason="an axis is not a direction"))
    axes = axes / norms[:, None]
    alignment = abs(float(axes[0] @ axes[1]))
    cross = np.cross(axes[0], axes[1])
    gap = abs(float((np.asarray(joints[0]["origin"]) - np.asarray(joints[1]["origin"])) @ cross)) / max(
        float(np.linalg.norm(cross)), 1e-12
    )
    temperature = int(np.argmax(ranges))
    flow = 1 - temperature
    evidence.update(axis_alignment=alignment, pivot_distance_m=gap)
    if alignment > 0.5:
        reason = "the axes are nearly parallel"
    elif gap > 0.01:
        reason = "the axes have different pivots"
    elif not (
        ranges[temperature] >= np.deg2rad(60)
        and np.deg2rad(5) <= ranges[flow] <= np.deg2rad(60)
        and ranges[temperature] >= 2.5 * ranges[flow]
    ):
        reason = "the ranges are too similar"
    else:
        return dict(
            label="resolved",
            roles={"flow": joints[flow]["id"], "temperature": joints[temperature]["id"]},
            evidence=evidence,
            confidence="hypothesis",
        )
    return dict(label="unknown", roles={}, evidence=dict(evidence, reason=reason), confidence="unknown")


def faucet_spout_articulation(row, parts):
    """The joint of a spout that swivels."""
    moving = [j for j in row["joints"] if j["type"] != "fixed"]
    if row.get("semantic_status") != "spout" or not moving:
        return dict(label="not_articulated", joint=None, evidence={"joint_ids": []})
    if len(moving) != 1 or moving[0]["type"] not in ("revolute", "continuous"):
        return dict(label="unknown", joint=None, evidence={"joint_ids": [j["id"] for j in moving]})
    return dict(label="rotational", joint=moving[0]["id"], evidence={"joint_ids": [moving[0]["id"]]}, confidence="high")


# ---- labels from the mesh


def furniture_handle_type(row, parts):
    from fulldexart.scene import furniture_handle_type as T

    if not row.get("handles"):
        if row.get("part_graph"):
            return dict(label="none", handles=[], evidence={"reason": "no handle hangs on the part"}, confidence="high")
        return dict(label="unknown", handles=[], evidence={"reason": "the object has no part hierarchy"}, confidence="unknown")
    meshes = {p["pid"]: p for p in parts()}
    handles = [meshes[h["pid"]] for h in row["handles"] if h["pid"] in meshes]
    if row["pid"] not in meshes or not handles:
        return dict(
            label="unknown", handles=[], evidence={"reason": "no mesh of the part or of its handle"}, confidence="unknown"
        )
    result = T.classify_parts(meshes[row["pid"]], handles, {h["pid"]: h["joints"] for h in row["handles"]})
    result["evidence"] = {"handles": [{k: h[k] for k in ("pid", "label", "reason")} for h in result["handles"]]}
    return result


def faucet_handle_shape(row, parts):
    from fulldexart.scene.faucet_handle_shape import classify

    return classify(row, parts())


def knob_shape(row, parts):
    from fulldexart.scene.part_shape import classify_knob

    return classify_knob(row, parts())


def switch_kind(row, parts):
    from fulldexart.scene.part_shape import classify_switch

    return classify_switch(row, parts())


def lid_handle(row, parts):
    from fulldexart.scene.part_shape import classify_lid

    return classify_lid(row, parts())


LABELLERS = {
    "cap_articulation": cap_articulation,
    "part_joint_kind": part_joint_kind,
    "furniture_handle_presence": furniture_handle_presence,
    "furniture_handle_type": furniture_handle_type,
    "faucet_mechanism": faucet_mechanism,
    "faucet_joint_roles": faucet_joint_roles,
    "faucet_spout_articulation": faucet_spout_articulation,
    "faucet_handle_shape": faucet_handle_shape,
    "knob_shape": knob_shape,
    "switch_kind": switch_kind,
    "lid_handle": lid_handle,
}


def predict(heuristic, row):
    """The record of one label (dict with `label`) for a catalog row. `parts` gives a labeller the object's part meshes."""
    return LABELLERS[heuristic](row, lambda: geometry(row["source"], row["model"], row["category"], assets=row["assets"]))


def stored_prediction(heuristic, row):
    """predict, kept in the output root per state of the object's files; a label that cannot be computed is 'unknown'."""
    name = digest([heuristic, REGISTRY[heuristic]["version"], row["id"], row["asset_revision"]])
    path = config.output_root() / "cache" / "object_labels" / row["assets"] / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["prediction"]
    try:
        result = predict(heuristic, row)
    except Exception as e:
        result = {"label": "unknown", "error": str(e), "confidence": "unknown"}
    _write_json(
        path, {"heuristic": heuristic, "asset_id": row["id"], "asset_revision": row["asset_revision"], "prediction": result}
    )
    return result


@lru_cache(maxsize=4)
def _corrections(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reviewed(heuristic, row):
    """A label with its correction: `effective` is the record to use, `prediction` the computed one, `override` the correction (None
    without one), `stale_override` whether it is for another state of the object's files and not used."""
    result = stored_prediction(heuristic, row)
    override = _corrections(str(Path(paths.get("annotations")) / "label_corrections.json")).get(f"{heuristic}|{row['id']}")
    current = bool(override) and override["asset_revision"] == row["asset_revision"]
    return dict(
        prediction=result,
        effective=override["result"] if current else result,
        override=override,
        stale_override=bool(override) and not current,
    )


def catalog_row(asset_id, *, assets, category=None):
    """Build just the requested object's row in the full catalog's traversal order."""
    source, _, rest = str(asset_id).partition("/")
    model = rest.partition("/")[0]
    split = split_by_category(assets)
    for rows, categories in _catalog_groups():
        for c in categories:
            if (source, model) not in split.get(c, ()):
                continue
            obj = _object(assets, c, source, model)
            if obj is None:
                continue
            for row in rows(obj, c, source, model):
                if row["id"] == asset_id and (category is None or row["category"] == category):
                    # Match the JSON representation of catalog(), including label keys.
                    return json.loads(json.dumps(dict(row, assets=assets)))
    raise ValueError(f"{asset_id} is not a movable part of the objects in {assets}")


def object_labels(schema, asset_id, *, assets):
    """{label name: value} of the labels that a schema's program asks for, for the part `asset_id`."""
    names = {n["heuristic"] for n in schema["program"]["nodes"] if n["kind"] == "heuristic" and n.get("enabled", True)}
    if not names:
        return {}
    row = catalog_row(asset_id, assets=assets)
    return {name: reviewed(name, row)["effective"]["label"] for name in names}
