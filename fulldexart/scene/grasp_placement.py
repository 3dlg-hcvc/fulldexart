"""Grasp placement: put every admissible grasp template on the episode's object.

The episode's schema lists the grasp templates that its action admits for the labels of the object. Each is placed on the part its
annotation names, in the orientation of the hand in its annotated keyframe (the template's own when that hand was not measured), fitted
to the part there, and scored by its contact, its opposition and its collision with the whole object. The best one gives the body its
first hand; the grasp synthesis starts from all of them. The templates are placed side by side, each in a process of its own
(fulldexart.parallel; its output: stage3/logs/placement/<template>.log).

Written to stage3 of the episode:
  manipulation_matching_camera.npz       a view of the object from its front (eye, target): the direction the hands come from
  grounded_grasp_candidates/<template>   the placed hands (mano_world.npz)
  grounded_grasp                         the best of them
  grasp_retargeting.json                 category, use_recording, selected, accepted (whether the best one passes the collision limits) and
                                         candidates: per template its part (feature_pid), contact point, keyframe, orientation and score
"""

from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
from fulldexart.scene.object_collision import (
    DUPLICATE_PID_OFFSET as FINE,
)  # an episode numbers the fine parts of its object from here

CONTACT_ALLOWANCE_M = 0.002  # hand vertices up to this deep in the object are in contact; the limits count what is deeper
MAX_PENETRATION_MM = 3.0
MAX_COLLIDING_FRACTION = 0.02
FIT_STEPS = 250
VIEW_DEG = 60.0
ONE_GRASP = dict(ram_gb=3, gpu_gb=2, cores=1)  # what the placement of one template takes at most


def schema_category(schema: dict) -> str:
    """The object category a schema is written for: the faucet for a sink cabinet's faucet, furniture for a nightstand's drawer."""
    return next(n["category"] for n in schema["program"]["nodes"] if n["kind"] == "target")


def grasp_contact_part(schema: dict, keyframes: list) -> str | None:
    """The sub-part a grasp is made on (a door's handle), or None when its annotation names none: the part that most of its keyframes
    show, if the schema lists it, else the only part the schema lists beside its part of interest."""
    target = schema["part_of_interest"]
    listed = [p for p in schema.get("annotation_parts") or [] if p and p != target]
    shown = Counter(k["part"] for k in keyframes if k.get("part") and k["part"] != target)
    if shown:
        part = shown.most_common(1)[0][0]
        if not listed or part in listed:
            return part
    return listed[0] if len(listed) == 1 else None


def admissible_grasps(scenario: dict, *, assets: str) -> list[dict]:
    """The grasps of an episode: for each template that its action admits for the object, the episode's schema with grasp_template,
    source_observations (the keyframes it cites), borrowed (they show another object) and required_part (the sub-part it is made on, or
    None). A scenario with `grasp_execution` takes only the templates that close around the part (prehensile) or only those that press
    it. `assets`: the episode's object collection (config.asset_collection)."""
    from fulldexart.grasp_synthesis.grasp_execution_policy import filter_execution
    from fulldexart.representation.schemas import POOL_KINDS, grasp_pool
    from fulldexart.scene.interaction_applicability import evaluate
    from fulldexart.scene.interaction_heuristics import object_labels

    schema = scenario["interaction_episode_snapshot"]
    program = schema["program"]
    kinds = {n["id"]: n["kind"] for n in program["nodes"]}
    labels = object_labels(schema, scenario["asset_id"], assets=assets)
    admission = evaluate(
        program, {n["id"]: {"label": labels.get(n["heuristic"])} for n in program["nodes"] if n["kind"] == "heuristic"}
    )
    if admission["status"] != "applicable":
        raise ValueError(f"{schema['id']} is {admission['status'].replace('_', ' ')} to this object: {admission['conditions']}")
    action = scenario["interaction_action_id"]
    pool_id = next(e["from"] for e in program["edges"] if e["to"] == action and kinds[e["from"]] in POOL_KINDS)
    pool = grasp_pool(schema, {node: labels for (node, kind) in kinds.items() if kind == "target"}, pool_id=pool_id)
    if scenario.get("grasp_execution"):
        pool = filter_execution(pool, scenario["grasp_execution"])
    return [
        dict(
            schema,
            grasp_template=grasp["grasp_template"],
            source_observations=grasp["source_observations"],
            borrowed=any(p["kind"] == "borrowed" for p in grasp["pool_provenance"]),
            required_part=None if schema.get("fallback_part") else grasp_contact_part(schema, grasp["source_observations"]),
        )
        for grasp in pool
    ]


def part_labels(asset_dir, pids) -> list[dict]:
    """The labelled parts of an object (its part_names.json) among the parts `pids` of an episode: dicts of pid, asset_pid (its number in
    the asset), label and level (coarse or fine)."""
    (rows, seen) = ([], set())
    for asset_pid, names in json.loads((Path(asset_dir) / "part_names.json").read_text(encoding="utf-8"))["by_pid"].items():
        for key, level, offset in (
            ("fine_segmentation", "fine", FINE),
            ("fin_segmentation", "fine", FINE),
            ("segmentation", "coarse", 0),
        ):
            entry = names.get(key) or {}
            label = (entry.get("label") or entry.get("name") or "").strip().lower()
            pid = int(asset_pid) + offset
            if label and pid in pids and (pid, label) not in seen:
                seen.add((pid, label))
                rows.append(dict(pid=pid, asset_pid=int(asset_pid), label=label, level=level))
    return rows


def asset_part_attachment(segmented_glb) -> dict:
    """How the parts of an object move together: parents (the part each one hangs on), fine_owners (the coarse parts whose triangles each
    fine part shares: a door handle moves with its door) and pids (all parts, as an episode numbers them)."""
    from fulldexart.scene import segmented_glb as SG
    from fulldexart.scene.part_tree import parent_map

    mesh = SG.load(segmented_glb)
    (coarse, fine) = (np.asarray(mesh.segmentation_map, int), np.asarray(mesh.fine_segmentation_map, int))
    owners = {int(pid): {int(p) for p in np.unique(coarse[fine == pid])} for pid in np.unique(fine)}
    pids = {int(p) for p in np.unique(coarse)} | {FINE + p for p in owners}
    return dict(parents={int(k): int(v) for (k, v) in parent_map(segmented_glb).items()}, fine_owners=owners, pids=pids)


def _words(text) -> tuple[str, ...]:
    return tuple(re.findall("[a-z0-9]+", str(text or "").lower()))


def _hangs_on(pid, part, parents) -> bool:
    """Whether a part is `part` or hangs on it, directly or not."""
    seen = set()
    while pid != part and pid in parents and pid not in seen:
        seen.add(pid)
        pid = parents[pid]
    return pid == part


def required_part_instances(labels: list[dict], part: str, carrier: str, actuated_pid: int, attachment: dict) -> list[dict]:
    """The labelled parts named `part` that move with the actuated part. A name may include the carrier: door_handle is the handle of a
    door."""
    (part, carrier, out) = (_words(part), _words(carrier), [])
    for row in labels:
        label = _words(row["label"])
        if label == part or (carrier and (label == carrier + part or part == carrier + label)):
            carriers = [row["asset_pid"]] if row["level"] == "coarse" else attachment["fine_owners"].get(row["asset_pid"], ())
            if any(_hangs_on(c, actuated_pid, attachment["parents"]) for c in carriers):
                out.append(row)
    return out


def _nearest(rows, actuated_pid, part_world, level) -> dict:
    """Of several labelled parts the one with the longest name, then the actuated part itself, then the one nearest to it, then the one of
    this level."""

    def box(pid):
        return (np.min(part_world[pid][0], axis=0), np.max(part_world[pid][0], axis=0))

    def order(row):
        (low, high), (lo, hi) = box(actuated_pid), box(row["pid"])
        gap = float(np.linalg.norm(np.maximum(np.maximum(lo - high, low - hi), 0.0)))
        return (-len(_words(row["label"])), row["asset_pid"] != actuated_pid, gap, row["level"] != level, row["pid"])

    return min(rows, key=order)


def resolve_target_part(record: dict, actuated_pid: int, part_world: dict, labels: list[dict], attachment: dict | None) -> dict:
    """The labelled part a grasp is placed on (a row of `labels`); raises LookupError when the object has none.

    A grasp made on a sub-part (required_part) takes the one that moves with the actuated part, or the part that the schema names instead
    (missing_subpart_fallback). Another grasp takes a part that the schema's description names besides its part of interest, else the
    schema's fallback_part, else its part of interest."""
    interest = record["part_of_interest"]
    if record["required_part"]:
        for name in (record["required_part"], record.get("missing_subpart_fallback")):
            rows = required_part_instances(labels, name, interest, actuated_pid, attachment) if name else []
            if rows:
                return _nearest(rows, actuated_pid, part_world, "coarse")
        raise LookupError(f"this object has no {record['required_part']} that moves with its {interest}")
    named = any(_words(r["label"]) == _words(interest) for r in labels)
    text = f" {' '.join(_words(interest if named else record['description'] + ' ' + record['name']))} "
    fallbacks = [_words(name) for name in (record.get("fallback_part"), interest) if name]
    rows = [r for r in labels if f" {' '.join(_words(r['label']))} " in text and _words(r["label"]) not in fallbacks]
    if rows:
        return _nearest(rows, actuated_pid, part_world, "fine")
    for name in fallbacks:
        rows = [r for r in labels if _words(r["label"]) == name]
        if rows:
            return _nearest(rows, actuated_pid, part_world, "coarse")
    raise LookupError(f"this object has no part named {' or '.join('_'.join(name) for name in fallbacks)}")


def _front_view(front, low, high) -> tuple[np.ndarray, np.ndarray]:
    """(eye, target) of a view from the direction `front` that frames the box low..high."""
    front = np.array([front[0], front[1], 0.0])
    front /= np.linalg.norm(front) + 1e-09
    extent = np.maximum(high - low, 0.001)
    distance = max(0.65, 1.18 * (0.5 * float(np.linalg.norm(extent))) / np.sin(np.deg2rad(VIEW_DEG) / 2.0))
    target = 0.5 * (low + high)
    eye = target + distance * front
    eye[2] += 0.18 * float(extent[2])
    return (eye, target)


def _score(quality) -> float:
    """The cost of a placed grasp from its measures (grasp_transfer.grasp_quality): contacts off the surface, contacts that do not oppose
    it, depth in the rest of the object, the primitive off the part's axis, and the collision with the whole object against its limits."""
    collision = quality["object_collision"]
    excess = max(
        collision["max_residual_penetration_mm"] / MAX_PENETRATION_MM,
        collision["deep_collision_fraction"] / MAX_COLLIDING_FRACTION,
    )
    return float(
        4.0 * (1.0 - np.clip(quality["contact_frac"], 0.0, 1.0))
        + 2.0 * (1.0 - np.clip((quality["opp_normal"] + 1.0) * 0.5, 0.0, 1.0))
        + 0.03 * max(1000.0 * quality["slab_pen"], 0.0)
        + 0.01 * max(quality.get("axis_err_deg", 0.0), 0.0)
        + 20.0 * excess * excess
    )


def _load_episode(episode_dir: str | Path) -> SimpleNamespace:
    """The object of an episode, its labelled parts and the grasps its action admits, as the placement needs them."""
    from fulldexart.grasp_synthesis.grasp_execution_policy import grasp_execution
    from fulldexart.scene.asset import ArtiverseAsset
    from fulldexart.scene.asset_split import require_allowed_asset
    from fulldexart.scene.config import asset_collection
    from fulldexart.scene.episode_object import load_object

    ep = Path(episode_dir).resolve()
    scenario = json.loads((ep / "scenario.json").read_text(encoding="utf-8"))
    category = json.loads((ep / "episode_identity.json").read_text(encoding="utf-8"))["category"]
    (source, model, assets) = (scenario["asset_source"], scenario["model_id"], asset_collection(ep))
    require_allowed_asset(category, source, model, assets=assets)
    records = admissible_grasps(scenario, assets=assets)
    kinds = {grasp_execution(r["grasp_template"]) for r in records}
    if kinds != {"prehensile"}:
        raise ValueError(
            f"{ep.name}: the grasp pool mixes templates that close around the part with templates that press it: set grasp_execution"
            if len(kinds) == 2
            else f"{ep.name}: no template of the grasp pool closes around the part; the push placement takes the object and the joint "
            "from a prehensile placement of the same episode"
        )
    data = load_object(ep / "stage3")
    asset = ArtiverseAsset(category, source, model, assets=assets)
    placement = json.loads((ep / "accepted_iteration.json").read_text(encoding="utf-8"))
    box = (np.asarray(placement[k], float) for k in ("world_bbox_min", "world_bbox_max"))
    (eye, target) = _front_view(np.asarray(data["object_world_matrix"], float)[:3, 2], *box)
    return SimpleNamespace(
        folder=ep,
        stage3=ep / "stage3",
        scenario=scenario,
        category=category,
        grasps={r["grasp_template"]: r for r in records},
        vertices=data["object_vertices"],
        faces=data["object_faces"],
        parts=data["part_world"],
        to_world=data["object_world_matrix"],
        labels=part_labels(asset.asset_dir, data["part_world"]),
        attachment=asset_part_attachment(asset.segmented_glb) if any(r["required_part"] for r in records) else None,
        view=(eye, target),
    )


def _locate(e: SimpleNamespace, record: dict, row: dict) -> tuple[dict, dict, dict, dict, np.ndarray]:
    """The keyframe of a grasp, the part it is made on and the point of the part where the hand goes -> (grasp, keyframe, part, feature,
    contact). `row`, the grasp's row of the report, gets each of them as it is found."""
    import trimesh
    from fulldexart.grasp_synthesis import grasp_episode as GE
    from fulldexart.grasp_synthesis import grasp_transfer as GT
    from fulldexart.scene.annotated_keyframes import select_keyframe

    template = record["grasp_template"]
    grasp = GE.load_grasp(template)
    row["observation"] = keyframe = select_keyframe(
        template,
        schema_category(record),
        e.scenario["action"],
        e.scenario["interaction_semantic_part"],
        source_observations=record["source_observations"],
        cited_only=True,
        any_object=record["borrowed"],
    )
    part = resolve_target_part(record, int(e.scenario["actuated_pid"]), e.parts, e.labels, e.attachment)
    family = grasp["prims"][0]["type"]
    feature = GT.grasp_feature_for_pid(e.stage3 / "articulated_object_parts.npz", part["pid"], e.to_world, family)
    row.update(feature_pid=part["pid"], feature_label=part["label"])
    # the mean vertex of a hollow part (a lid, a bin) lies inside it: the contact is the point of the surface nearest to it
    surface = trimesh.Trimesh(feature["verts"], feature["faces"], process=False)
    contact = trimesh.proximity.closest_point(surface, feature["center"][None])[0][0]
    row["contact_world_zup"] = contact.tolist()
    return (grasp, keyframe, part, feature, contact)


def place_grasp(e: SimpleNamespace, template: str, center, *, device: str, use_recording: bool) -> dict:
    """Place one grasp template on the object of the episode `e` (_load_episode) -> its row of the report; the hand goes to
    stage3/grounded_grasp_candidates/<template>. `center`: the point around which the object's distance field is finer."""
    from fulldexart.grasp_synthesis import grasp_episode as GE
    from fulldexart.grasp_synthesis import grasp_transfer as GT
    from fulldexart.grasp_synthesis.grasp_orientation_source import resolve
    from fulldexart.scene.articulation_seating import episode_context
    from fulldexart.scene.interaction_hands import placement_side
    from fulldexart.scene.object_collision import interaction_field

    (record, bones) = (e.grasps[template], e.scenario["hand_bone_reference_m"])
    (eye, target) = e.view
    approach = target - eye
    approach[2] = 0.0
    approach /= np.linalg.norm(approach) + 1e-09
    gravity = np.array([0.0, 0.0, -1.0])
    row = dict(id=template, grasp_template=template, status="rejected", accepted=False)
    try:
        (grasp, keyframe, part, feature, contact) = _locate(e, record, row)
        whole = interaction_field(e.stage3, center, device)
        (orientation, row["orientation_source"]) = resolve(grasp, keyframe, device, use_recording=use_recording)
        if use_recording and record["source_observations"] and row["orientation_source"] != "selected_real_frame":
            print(f"{e.folder.name}: {template} takes its own orientation, no hand was measured in its keyframe", flush=True)
        at = (contact, feature["axis"], gravity, approach)
        row["offset_m"] = offset = GT.self_calibrated_offset(
            grasp,
            orientation,
            *at,
            e.vertices,
            e.faces,
            feature["verts"],
            feature=feature,
            max_frac=0.15,
            hand_bone_reference_m=bones,
        )
        (hand, _) = GT.place_on_axis(
            grasp,
            orientation,
            *at,
            offset=offset,
            snap_axis=False,
            local_points=feature["verts"],
            local_faces=feature["faces"],
            hand_bone_reference_m=bones,
        )
        result = GE.ground_grasp(
            grasp,
            hand,
            np.asarray(e.parts[part["pid"]][0], float),
            np.asarray(e.parts[part["pid"]][1], np.int64),
            reshape_iters=FIT_STEPS,
            mold_iters=FIT_STEPS,
            device=device,
            hand_bone_reference_m=bones,
            whole_object_collision=whole,
            viewer_object_world=(e.vertices, e.faces),
            seating_context=episode_context(e.folder, record, e.scenario, e.to_world, feature),
            seating_reference_contact=contact,
        )
        GE.retarget_grounded_result_hand(result, placement_side(e.scenario["hand_resolution"]), contact, device=device)
        folder = e.stage3 / "grounded_grasp_candidates" / template
        GE.write_grounded_artifacts(result, template, folder, device=device)
        quality = GT.grasp_quality(
            result, e.vertices, e.faces, feat=feature, whole_object_collision=whole, collision_allowance_m=CONTACT_ALLOWANCE_M
        )
        row.update(quality=quality, artifacts={"mano_world.npz": str((folder / "mano_world.npz").relative_to(e.folder))})
        if not quality["mesh_ok"]:
            raise ValueError("the fit tore the hand's mesh")
        row["score"] = _score(quality)
        (depth, share) = (quality["object_collision"][k] for k in ("max_residual_penetration_mm", "deep_collision_fraction"))
        if depth <= MAX_PENETRATION_MM and share <= MAX_COLLIDING_FRACTION:
            row.update(status="placed", accepted=True)
        else:
            row["reason"] = f"the hand is {depth:.1f} mm in the object, {100.0 * share:.1f} % of it deeper than the contact allowance"
    except Exception as error:  # one template that cannot be placed leaves the others
        row["reason"] = f"{type(error).__name__}: {str(error)[:220]}"
    return row


def place_grasps(episode_dir: str | Path, *, device: str = "cuda:0", use_recording: bool = True, at_once: str | int = "auto") -> dict:
    """Place every admissible grasp template of an episode on its object -> the report (stage3/grasp_retargeting.json). With
    `use_recording=False` the hand starts in the template's own orientation, not in that of its annotated keyframe. `at_once`: how many
    templates are placed at the same time (runtime.at_once)."""
    from fulldexart.parallel import Pool
    from fulldexart.scene.object_collision import interaction_field

    e = _load_episode(episode_dir)
    (stage3, work) = (e.stage3, e.stage3 / "logs/placement")
    np.savez(stage3 / "manipulation_matching_camera.npz", eye=e.view[0], target=e.view[1])
    for folder in (stage3 / "grounded_grasp", stage3 / "grounded_grasp_candidates", work):
        shutil.rmtree(folder, ignore_errors=True)
    work.mkdir(parents=True)
    center = np.zeros(3)
    for record in e.grasps.values():  # the grasps share one distance field, finer around the first of them whose part is found
        try:
            center = _locate(e, record, {})[3]["center"]
            break
        except Exception:  # the row of this grasp says why
            continue
    interaction_field(stage3, center)

    def place(template, env):
        command = [sys.executable, "-u", "-m", "fulldexart.scene.grasp_placement", str(e.folder), "--template", template]
        command += ["--center=" + ",".join(repr(float(x)) for x in center)] + ([] if use_recording else ["--template-orientation"])
        threads = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
        with open(work / f"{template}.log", "a", encoding="utf-8") as log:
            subprocess.run(command, env=dict(env, **threads), stdout=log, stderr=subprocess.STDOUT)

    for number in (at_once, 1):  # a template whose process stopped, for want of memory, is placed again when the others are done
        left = [t for t in e.grasps if not (work / f"{t}.json").exists()]
        if left:
            with Pool(number, device, **ONE_GRASP) as pool:
                pool.map(place, left)
    rows = []
    for template in e.grasps:
        row = dict(id=template, grasp_template=template, status="rejected", accepted=False, reason="the process of this template stopped")
        if (work / f"{template}.json").exists():
            row = json.loads((work / f"{template}.json").read_text(encoding="utf-8"))
        rows.append(row)
    scored = [r for r in rows if "score" in r]
    best = min([r for r in scored if r["accepted"]] or scored, key=lambda r: r["score"], default=None)
    report = dict(category=e.category, use_recording=use_recording, candidates=rows)
    report.update(selected=best and best["id"], accepted=bool(best and best["accepted"]))
    (stage3 / "grasp_retargeting.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    if best is None:
        raise RuntimeError(f"{e.folder.name}: no grasp template could be placed, see {stage3 / 'grasp_retargeting.json'}")
    shutil.copytree(stage3 / "grounded_grasp_candidates" / best["id"], stage3 / "grounded_grasp")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Place every admissible grasp template of an episode on its object.")
    parser.add_argument("episode", help="episode folder")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--template-orientation",
        action="store_true",
        help="the hand orientation of the templates, not of their annotated keyframes",
    )
    parser.add_argument("--at-once", default="auto", help="templates placed at the same time: auto or a number (runtime.at_once)")
    parser.add_argument("--template", help="place this template only, for the run that places all of them (with --center)")
    parser.add_argument("--center", metavar="X,Y,Z", help="the point around which the object's distance field is finer")
    args = parser.parse_args()
    use_recording = not args.template_orientation
    if args.template:
        from fulldexart.grasp_synthesis.determinism import deterministic_mode
        from fulldexart.parallel import stop_without_memory

        deterministic_mode()
        stop_without_memory()
        e = _load_episode(args.episode)
        center = np.array([float(x) for x in args.center.split(",")])
        row = place_grasp(e, args.template, center, device=args.device, use_recording=use_recording)
        (e.stage3 / f"logs/placement/{args.template}.json").write_text(json.dumps(row, default=float), encoding="utf-8")
        return
    report = place_grasps(args.episode, device=args.device, use_recording=use_recording, at_once=args.at_once)
    for row in report["candidates"]:
        print(row["id"], row["status"], f"{row['score']:.3f}" if "score" in row else "", row.get("reason", ""))
    print("selected", report["selected"], "within the collision limits" if report["accepted"] else "beyond the collision limits")


if __name__ == "__main__":
    main()
