"""From a placed object to an interaction episode: an interaction schema bound to one part of an object.

compile_episode binds a schema to a part of an object (a row of the object catalog): it checks that the schema applies, follows its
program (interaction_program), draws the start and the amount of motion, resolves the hand and finds the grasp templates the object
supports. compile_scene_episode does so for an object placed in a scene (an episode folder written from a scene description) and
writes the episode's files.

An episode folder is named <category>__<interaction>__<model, 8 characters>p<part>__<variant>."""

from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import re
import numpy as np
from fulldexart.representation import schemas
from fulldexart.scene import config

ARTICULATION_PITCH_M = 0.0036285714285714285  # lift per turn of an Edison thread, for a screw joint that records its lift only
OBJECT_COLOR = [170, 175, 185, 255]


def model_short(model_id) -> str:
    return re.sub("[^A-Za-z0-9_-]", "", str(model_id))[:8]


def interaction_short(category, schema_id) -> str:
    """The schema id without its category."""
    return schema_id[len(category) + 1 :] if schema_id.startswith(f"{category}_") else schema_id


def episode_records(category) -> dict:
    """{id: schema} of every schema that can bind an object of `category`: its own, then those of its group and components (a sink
    cabinet's doors take the furniture schemas, its switch the faucet's)."""
    out = {}
    for name in schemas.schema_files_for(category):
        for schema in schemas.load_schemas(name):
            out.setdefault(schema["id"], schema)
    return out


def part_parents(asset) -> dict:
    """{part: the part it hangs on} of an object (a door's handle hangs on the door)."""
    from fulldexart.scene.part_tree import parent_map

    return {int(k): int(v) for (k, v) in parent_map(asset.segmented_glb).items()}


def bind_screw_joints(joints, row) -> None:
    """Bind the screw joints of an object as their turn, in place: type revolute, asset_type screw, the turn as its range and the lift of
    the thread as trans_range_min / trans_range_max. A joint that records only its lift gets the turn of an Edison thread."""
    if not any(j["type"] == "screw" for j in joints.values()):
        return
    from fulldexart.scene.interaction_heuristics import articulation_file

    records = json.loads(articulation_file(row["assets"], row["category"], row["source"], row["model"]).read_text(encoding="utf-8"))[
        "articulations"
    ]
    for j in joints.values():
        if j["type"] != "screw":
            continue
        record = records[j["index"]]
        lift = (float(record.get("transRangeMin") or 0.0), float(record.get("transRangeMax") or 0.0))
        turn = (record.get("rangeMin", record.get("rotRangeMin")), record.get("rangeMax", record.get("rotRangeMax")))
        if None not in turn and float(turn[1]) - float(turn[0]) > 1e-09:
            turn = (float(turn[0]), float(turn[1]))
        elif lift[1] - lift[0] > 1e-09:
            turn = (0.0, (lift[1] - lift[0]) / ARTICULATION_PITCH_M * 2.0 * np.pi)
        else:
            continue
        j.update(
            type="revolute",
            asset_type="screw",
            range_min=turn[0],
            range_max=turn[1],
            trans_range_min=lift[0],
            trans_range_max=lift[1],
        )


def compile_episode(record, row, category, seed=0, *, assets, episode_name) -> dict:
    """Bind a schema (`record`) to the part of the catalog row -> {episode folder name: binding}; raises ValueError when it does not
    apply. A schema with a plan of its own may compile to several episodes (a bottle opening: the pick and the closure).

    A binding holds episode (the schema), program (bound: joints, hand rule, drawn amounts), state (the objects and their joint values,
    input_state.json), action, selection (one grasp template of the pool), hand, classes ({target: {label name: value}}), part (the
    label of the moving part) and scenario (what a plan adds to scenario.json)."""
    from fulldexart.pipeline import plans

    if row["assets"] != assets or row["category"] != category:
        raise ValueError(f"{row['id']} is not a part of a {category} in {assets}")
    node = plans.plan_node(record)
    if node is None:
        return {episode_name: _bind(record, row, category, seed)}
    from fulldexart.pipeline.plans.task import compile_episodes

    folder = config.asset_dir(assets, category, row["source"], row["model"])
    return {
        name: _bind(e["schema"], row, category, seed, plan=e)
        for (name, e) in compile_episodes(record, node, folder, episode_name).items()
    }


def _bind(schema, row, category, seed, plan=None) -> dict:
    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene import interaction_relations as R
    from fulldexart.scene.interaction_hands import resolve_hand
    from fulldexart.scene.interaction_program import joint_value, resolve_specification, select_grasp
    from fulldexart.scene.interaction_quantities import bind_quantities

    (target,) = (n["id"] for n in schema["program"]["nodes"] if n["kind"] == "target" and not n.get("relation"))
    joints = {j["id"]: dict(j, value=0.0) for j in ([plan["joint"]] if plan else row["joints"])}
    if not plan:
        bind_screw_joints(joints, row)
    bound = dict(category=category, source=row["source"], model=row["model"], asset_id=row["id"], joints=joints)
    state = {
        "scene": {"objects": {target: bound}},
        "state_sampling": {"seed": seed},
        "grasp_selection": {"mode": "random", "seed": seed},
        "seed": seed,
    }
    R.bind(schema["program"], state, row)
    (program, labels) = resolve_specification(schema, state, lambda n: H.reviewed(n["heuristic"], row)["effective"])
    program = bind_quantities(program, state)
    for n in program["nodes"]:
        if n["kind"] == "state":
            joint = state["scene"]["objects"][n["target"]]["joints"][n["joint"]]
            joint["value"] = joint_value(joint, n["value"], n["unit"])
    actions = [n for n in program["nodes"] if n["kind"] == "action" and n.get("enabled", True)]
    if len(actions) != 1:
        raise ValueError(f"{schema['id']}: an episode moves one joint; {len(actions)} actions need an interaction plan")
    action = actions[0]
    classes = {target: {n["heuristic"]: labels[n["id"]]["label"] for n in program["nodes"] if n["id"] in labels}}
    kinds = {n["id"]: n["kind"] for n in program["nodes"]}
    pool_id = next(
        (e["from"] for e in program["edges"] if e["to"] == action["id"] and kinds[e["from"]] in schemas.POOL_KINDS), None
    )
    if pool_id is None:
        raise ValueError(f"{schema['id']}: no grasp pool is connected to the action")
    (pool, unsupported) = supported_grasps(schema, schemas.grasp_pool(schema, classes, pool_id), row, category)
    if not pool:
        raise ValueError(
            f"{schema['id']}: the object supports no grasp: " + ("; ".join(unsupported) or "the pool is empty for its labels")
        )
    selection = select_grasp(pool, state["grasp_selection"])
    state["selected_grasps"] = {action["id"]: selection}
    return dict(
        episode=schema,
        program=program,
        state=state,
        action=action,
        selection=selection,
        hand=resolve_hand(action, state, schema["id"]),
        classes=classes,
        part=plan["part"] if plan else row["semantic_status"],
        scenario=plan["scenario"] if plan else {},
    )


def supported_grasps(schema, pool, row, category) -> tuple[list, list]:
    """(the grasps of the pool that the object supports, why it does not support the others).

    A grasp made on a sub-part (a door's handle) needs that part on the object, moving with the interaction part, or the part that the
    schema names instead (missing_subpart_fallback: the door). grasp_placement.resolve_target_part places it by the same rule."""
    from fulldexart.scene import grasp_placement as G
    from fulldexart.scene.asset import ArtiverseAsset

    made_on = [
        None if schema.get("fallback_part") else G.grasp_contact_part(schema, grasp["source_observations"]) for grasp in pool
    ]
    if not any(made_on):
        return (list(pool), [])
    asset = ArtiverseAsset(category, row["source"], row["model"], assets=row["assets"])
    attachment = G.asset_part_attachment(asset.segmented_glb)
    labels = G.part_labels(asset.asset_dir, attachment["pids"])
    interest = schema["part_of_interest"]
    (kept, unsupported) = ([], [])
    for grasp, part in zip(pool, made_on):
        names = [name for name in (part, schema.get("missing_subpart_fallback")) if name]
        if part is None or any(G.required_part_instances(labels, name, interest, int(row["pid"]), attachment) for name in names):
            kept.append(grasp)
        else:
            unsupported.append(
                f"{grasp['grasp_template']} is made on a {part}, which the {interest} of this object does not have"
            )
    return (kept, unsupported)


@lru_cache(maxsize=1)
def hand_bone_reference() -> float:
    """The bone lengths of the neutral MANO hand, summed (m): the size the grasp stages scale a hand by."""
    from fulldexart.grasp_synthesis.grasp_episode import mano_bone_length_sum

    zeros = {k: np.zeros(n, np.float32) for (k, n) in (("betas", 10), ("hand_pose", 45), ("global_orient", 3), ("transl", 3))}
    return mano_bone_length_sum(dict(zeros, scale=1.0, is_rhand=True), "cpu")


def _object_joints(state, source, model) -> dict:
    """The bound joints of one object, over the targets that stand for its parts."""
    return {
        k: j
        for o in state["scene"]["objects"].values()
        if (o["source"], o["model"]) == (source, model)
        for (k, j) in o["joints"].items()
    }


def write_object_files(episode_dir, asset_edits=None, part_parents=None) -> dict:
    """Write the episode's object at its initial joint values (input_state.json): stage3/articulated_object_parts.npz (pids, vertices,
    faces; fine parts from 10000) and stage1/compiled_initial_state.glb -> dict(transforms {part: 4x4}, winding).

    `asset_edits`: changes to the object file before it is read, as a scene description lists them (segmented_glb.edited);
    `part_parents`: {part: the part it hangs on} instead of the object's own hierarchy."""
    import tempfile
    import trimesh
    from fulldexart.scene import segmented_glb
    from fulldexart.scene.part_tree import parent_map
    from fulldexart.scene.part_states import restore_compiled_part_metadata, transformed_parts

    ep = Path(episode_dir)
    identity = json.loads((ep / "episode_identity.json").read_text(encoding="utf-8"))
    (category, source, model) = (identity["category"], identity["asset_source"], identity["model_id"])
    path = config.asset_dir(config.asset_collection(ep), category, source, model) / f"{model}.segmented.glb"
    with tempfile.TemporaryDirectory() as tmp:
        mesh = segmented_glb.load(segmented_glb.edited(path, asset_edits, Path(tmp) / path.name) if asset_edits else path)
    joints = _object_joints(json.loads((ep / "input_state.json").read_text(encoding="utf-8")), source, model)
    parents = {int(k): int(v) for (k, v) in (part_parents if part_parents is not None else parent_map(path)).items()}
    (parts, transforms) = transformed_parts(
        np.asarray(mesh.vertices, float),
        np.asarray(mesh.faces, int),
        np.asarray(mesh.segmentation_map, int),
        np.asarray(mesh.fine_segmentation_map, int),
        joints,
        orient=True,
        parents=parents,
    )
    winding = transforms.pop("_winding")
    for folder in ("stage1", "stage3"):
        (ep / folder).mkdir(exist_ok=True)
    np.savez_compressed(
        ep / "stage3/articulated_object_parts.npz",
        pids=np.array([p for (p, _, _) in parts]),
        vertices=np.array([v for (_, v, _) in parts], dtype=object),
        faces=np.array([f for (_, _, f) in parts], dtype=object),
    )
    scene = trimesh.Scene()
    for pid, v, f in parts:
        if pid < 10000:
            part = trimesh.Trimesh(v, f, process=False)
            part.visual.face_colors = OBJECT_COLOR
            scene.add_geometry(part, node_name=f"artiverse_{category}_{model}_{pid}")
    scene.export(ep / "stage1/compiled_initial_state.glb")
    restore_compiled_part_metadata(ep / "stage1/compiled_initial_state.glb", path)
    return dict(transforms=transforms, winding=winding)


def compile_scene_episode(episode_dir, part, schema_id, *, seed=0, asset_edits=None, part_parents=None) -> list:
    """Bind the schema `schema_id` to the part `part` of the object placed in a scene -> the episode folders written.

    `episode_dir` holds the scene's files and episode_identity.json (written from a scene description). Adds scenario.json,
    interaction_episode.json, bound_program.json, input_state.json, stage3/grasp_placement.json and the object files, and the
    interaction to episode_identity.json. A bottle opening compiles to two episodes: the folder of the second one, beside
    `episode_dir`, must hold the same scene."""
    from fulldexart.scene.interaction_hands import placement_side
    from fulldexart.scene.interaction_heuristics import catalog_row
    from fulldexart.scene.interaction_program import joint_value

    ep = Path(episode_dir).resolve()
    identity = json.loads((ep / "episode_identity.json").read_text(encoding="utf-8"))
    (category, source, model) = (identity["category"], identity["asset_source"], identity["model_id"])
    assets = config.asset_collection(ep)
    row = catalog_row(f"{source}/{model}/{int(part)}", assets=assets)
    bindings = compile_episode(episode_records(category)[schema_id], row, category, seed, assets=assets, episode_name=ep.name)
    folders = [ep.parent / name for name in bindings]
    for folder in folders:
        if not (folder / "episode_identity.json").exists():
            raise FileNotFoundError(f"{folder}: write the scene of this episode first")

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2), encoding="utf-8")

    for folder, b in zip(folders, bindings.values()):
        (schema, state, action, template) = (b["episode"], b["state"], b["action"], b["selection"]["grasp"]["grasp_template"])
        for name, value in (("interaction_episode", schema), ("bound_program", b["program"]), ("input_state", state)):
            write(folder / f"{name}.json", value)
        files = write_object_files(folder, asset_edits, part_parents)
        joint = state["scene"]["objects"][action["target"]]["joints"][action["joint"]]
        (side, pid) = (placement_side(b["hand"]), joint["pid"])
        others = [o for (key, o) in state["scene"]["objects"].items() if key != action["target"]]
        write(
            folder / "scenario.json",
            dict(
                object_class=category,
                asset_source=source,
                model_id=model,
                asset_id=row["id"],
                action=schema["action"],
                description=schema["description"],
                interaction_episode_id=schema["id"],
                interaction_episode_snapshot=schema,
                interaction_action_id=action["id"],
                interaction_semantic_part=b["part"],
                seed=seed,
                grasp_selection=state["grasp_selection"],
                state_values=state["resolved_values"],
                grasp_execution="prehensile",
                hand_resolution=b["hand"],
                hand_dominant=side,
                hand_bone_reference_m=hand_bone_reference(),
                grasp_parts=[dict(pid=pid, hand=side, role="actuate")],
                interaction_parts=[dict(pid=pid, interaction_type=schema["action"], interaction_description=schema["name"])],
                actuated_pid=pid,
                articulation_index=joint["index"],
                articulation_start_value=joint["value"],
                articulation_end_value=joint_value(joint, action["value"], action["unit"]),
                initial_joint_values={k: j["value"] for (k, j) in _object_joints(state, source, model).items()},
                initial_part_transforms=files["transforms"],
                opened_before=[
                    dict(pid=o["pid"], part=o["part"], joints={k: j["value"] for (k, j) in o["joints"].items()}) for o in others
                ],
                **b["scenario"],
            ),
        )
        write(
            folder / "stage3/grasp_placement.json",
            dict(
                candidates=[
                    dict(
                        id=template,
                        grasp_template=template,
                        interaction_episode_id=schema["id"],
                        observation=b["selection"].get("observation"),
                        status="queued",
                        accepted=False,
                        artifacts={},
                    )
                ]
            ),
        )
        write(
            folder / "episode_identity.json",
            dict(
                json.loads((folder / "episode_identity.json").read_text(encoding="utf-8")),
                run_name=folder.name,
                asset_id=row["id"],
                part_pid=pid,
                part_label=b["part"],
                interaction_episode_id=schema["id"],
                interaction_short=interaction_short(category, schema["id"]),
                action=schema["action"],
                seed=seed,
                winding_repair=files["winding"],
            ),
        )
    return folders
