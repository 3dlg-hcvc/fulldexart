"""The interpreter of interaction schemas: it binds a schema's program to one object.

A program is a graph of typed nodes (format: fulldexart/representation/schemas.py). resolve_specification
  1. gives each relation target (the parts in the way of the motion) one copy of its nodes per such part of the object,
  2. checks the graph (validate),
  3. computes the object's labels and requires the schema's conditions (interaction_applicability),
  4. follows the wires (wired): every state, action and hand rule gets its target and joint, the action also its hand rule, its
     placement and its grasp optimization policy; a joint declared 'auto' is the target's only moving joint.
The amounts of motion are then drawn (interaction_quantities.bind_quantities) and a grasp template is selected (select_grasp)."""

from __future__ import annotations
import copy
import hashlib
import json
import math
import random
import re
from fulldexart.representation.schemas import POOL_KINDS

VERSIONS = {"version": 1, "wiring_version": 5}
HANDS = ("left", "right", "rule", "either", "inherit", "dominant", "non_dominant")  # interaction_hands.resolve_hand

# node kind -> (inputs, outputs), each {port: type of the value}
_GRASPS = {"grasps": "grasps"}
PORTS = {
    "target": ({}, {"target": "target"}),
    "joint": ({"target": "target"}, {"joint": "joint"}),
    "heuristic": ({"target": "target"}, {"classification": "classification"}),
    "applicability": ({"conditions": "condition"}, {"condition": "condition"}),
    "state": ({"joint": "joint"}, {"condition": "condition"}),
    "action": (
        {
            "joint": "joint",
            "grasps": "grasps",
            "placement": "placement",
            "grasp_optimization": "grasp_optimization",
            "condition": "condition",
            "after": "control",
        },
        {"then": "control"},
    ),
    "hand_rule": ({"target": "target", "joint": "joint"}, {"hand": "hand"}),
    "annotated_grasps": ({}, _GRASPS),
    "manual_grasps": ({}, _GRASPS),
    "borrowed_grasps": ({}, _GRASPS),
    "filter_grasps": ({"pool": "grasps", "classification": "classification"}, _GRASPS),
    "merge_grasps": ({"pools": "grasps"}, _GRASPS),
    "grasp_optimization": (
        {"classification": "classification", "joint": "joint", "target": "target"},
        {"grasp_optimization": "grasp_optimization"},
    ),
    "placement": ({}, {"placement": "placement"}),
    "checkpoint": ({"after": "control"}, {"then": "control"}),
    "plan": ({}, {}),
}
SINGLE_INPUTS = ("target", "joint", "hand", "placement", "grasp_optimization")


def digest(value) -> str:
    """sha256 of a JSON value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def node_ports(node):
    """(inputs, outputs) of a node: a label that resolves joints gives those instead of its classification, a required one its
    condition; an action takes a hand only from a hand rule."""
    from fulldexart.scene.interaction_heuristics import REGISTRY

    (inputs, outputs) = (dict(x) for x in PORTS[node["kind"]])
    if node["kind"] == "heuristic":
        resolved = REGISTRY[node["heuristic"]].get("outputs")
        if resolved:
            outputs = {k: v["type"] for (k, v) in resolved.items()}
        if node.get("mode") != "classify":
            outputs["condition"] = "condition"
    if node["kind"] == "action" and node.get("hand") == "rule":
        inputs["hand"] = "hand"
    return (inputs, outputs)


def _validate_node(n, labels):
    from fulldexart.scene.interaction_fitting_strategies import validate_policy
    from fulldexart.scene.interaction_hands import HAND_RULES
    from fulldexart.scene.interaction_heuristics import REGISTRY
    from fulldexart.scene.interaction_quantities import validate_quantity

    kind = n["kind"]
    if kind == "placement" and n.get("policy") != "articulation_contact":
        raise ValueError("the placement policy is articulation_contact")
    if kind == "hand_rule" and n.get("rule") not in HAND_RULES:
        raise ValueError(f"the hand rule is one of {', '.join(HAND_RULES)}")
    if kind == "grasp_optimization":
        validate_policy(n)
    if kind == "action":
        if n.get("action") != "articulate":
            raise ValueError("an action moves a joint (articulate); other actions run in an interaction plan")
        if n.get("hand", "either") not in HANDS:
            raise ValueError(f"the hand is one of {', '.join(HANDS)}")
    if kind == "state" and n.get("mode") != "initial":
        raise ValueError("a state sets the joint's initial value (mode initial)")
    if kind in ("state", "action"):
        validate_quantity(n)
    if kind == "heuristic":
        if n.get("heuristic") not in REGISTRY:
            raise ValueError(f"no label {n.get('heuristic')}")
        if n.get("mode") != "classify" and n.get("expect") not in REGISTRY[n["heuristic"]]["labels"]:
            raise ValueError(f"{n['heuristic']} has no value {n.get('expect')}")
    if kind in POOL_KINDS:
        asked = [n.get("fixed_labels", {}), n.get("query", {}).get("heuristic_labels", {})] + [
            g.get("heuristic_labels", {}) for g in n.get("grasps", [])
        ]
        for name, value in (x for a in asked for x in a.items()):
            if value not in labels.get(name, ()):
                raise ValueError(f"no label {name} = {value}")
        if any(not g.get("grasp_template") for g in n.get("grasps", [])):
            raise ValueError("a grasp names its grasp template")


def validate(program, own_labels=None):
    """Raise ValueError unless the program is well formed. `own_labels` = {label: values} the schema defines itself
    (annotation_schema)."""
    from fulldexart.scene.interaction_applicability import validate_gate
    from fulldexart.scene.interaction_heuristics import REGISTRY
    from fulldexart.scene.interaction_relations import validate_relation

    if any(program.get(k) != v for (k, v) in VERSIONS.items()):
        raise ValueError(f"the program is not of {VERSIONS}")
    labels = {**{k: v["labels"] for (k, v) in REGISTRY.items()}, **(own_labels or {})}
    by = {}
    for n in program["nodes"]:
        if not re.fullmatch("[A-Za-z0-9_-]+", str(n.get("id") or "")) or n["id"] in by:
            raise ValueError(f"node ids are unique and made of letters, digits, '_' and '-': {n.get('id')}")
        if n.get("kind") not in PORTS:
            raise ValueError(f"{n['id']}: unknown node kind {n.get('kind')}")
        by[n["id"]] = n
    for n in by.values():
        try:
            _validate_node(n, labels)
            if n.get("relation"):
                validate_relation(n, by)
            if n.get("target") and by.get(n["target"], {}).get("kind") != "target":
                raise ValueError("its target is not a target node")
        except ValueError as e:
            raise ValueError(f"{n['id']}: {e}") from e
    (taken, inputs) = (set(), {k: [] for k in by})
    for e in program["edges"]:
        (a, b, out, into) = (e.get("from"), e.get("to"), e.get("from_port"), e.get("to_port"))
        if a not in by or b not in by or a == b:
            raise ValueError(f"an edge connects two nodes: {a} -> {b}")
        (gives, takes) = (node_ports(by[a])[1].get(out), node_ports(by[b])[0].get(into))
        if gives is None or gives != takes:
            raise ValueError(f"{a}.{out} does not fit {b}.{into}")
        if (a, out, b, into) in taken or (
            (b, into) in taken and (into in SINGLE_INPUTS or by[b]["kind"] == "grasp_optimization")
        ):
            raise ValueError(f"{b}.{into} is connected twice")
        taken |= {(a, out, b, into), (b, into)}
        inputs[b].append(e)
    for n in by.values():
        pools = sum(by[e["from"]]["kind"] in POOL_KINDS for e in inputs[n["id"]])
        if n["kind"] in ("action", "filter_grasps") and pools > 1:
            raise ValueError(f"{n['id']}: combine the pools first (merge_grasps)")
        if n["kind"] == "filter_grasps" and (
            not pools or not (n.get("fixed_labels") or any(e["to_port"] == "classification" for e in inputs[n["id"]]))
        ):
            raise ValueError(f"{n['id']}: a filter takes a pool and the labels to match")
    validate_gate(program, by)
    waiting = {k: {e["from"] for e in v} for (k, v) in inputs.items()}
    while waiting:
        ready = [k for (k, v) in waiting.items() if not v & waiting.keys()]
        if not ready:
            raise ValueError("the program has a cycle")
        for k in ready:
            del waiting[k]


def wired(program, results=None, strict=False):
    """A copy of the program whose nodes hold what their inputs give them: `target`, `joint` (and `joint_input`, where it comes
    from), an action also `hand_input`, `placement_policy` and `grasp_optimization`.

    `results` = {heuristic node: its label record}. Without them, what a label decides stays 'unresolved' (a joint) or `pending` (a
    policy); `strict` raises for every enabled node that stays so."""
    from fulldexart.scene.interaction_fitting_strategies import action_policy
    from fulldexart.scene.interaction_heuristics import REGISTRY

    p = copy.deepcopy(program)
    results = results or {}
    by = {n["id"]: n for n in p["nodes"]}
    wires = {}
    for e in p["edges"]:
        wires.setdefault(e["to_port"], []).append((by[e["from"]], e["from_port"], by[e["to"]]))
    for provider, _, n in wires.get("placement", []):
        if provider.get("enabled", True):
            n["placement_policy"] = provider["policy"]
        elif strict:
            raise ValueError(f"{n['id']}: its placement is disabled")
    targets = {n["id"]: provider["id"] for (provider, _, n) in wires.get("target", [])}
    for key, target in targets.items():
        by[key]["target"] = target
    for provider, _, n in wires.get("hand", []):
        if provider.get("enabled", True):
            n["hand_input"] = {"node": provider["id"], "rule": provider["rule"]}
    for provider, port, n in wires.get("joint", []):
        if not provider.get("enabled", True):
            if strict and n.get("enabled", True):
                raise ValueError(f"{n['id']}: its joint comes from a disabled node")
            continue
        if n["id"] in targets and provider.get("target") not in (None, targets[n["id"]]):
            raise ValueError(f"{n['id']}: its joint is not the target's")
        n["target"] = provider.get("target", n.get("target"))
        n["joint_input"] = {"node": provider["id"], "output": port}
        if provider["kind"] == "joint":
            joint = provider.get("joint")
        else:
            joint = results.get(provider["id"])
            for key in REGISTRY[provider["heuristic"]]["outputs"][port]["path"]:
                joint = joint.get(key) if isinstance(joint, dict) else None
        if joint is None and strict and n.get("enabled", True):
            raise ValueError(f"{n['id']}: {provider['id']}.{port} gives no joint")
        n["joint"] = joint or "unresolved"
    for n in p["nodes"]:
        if strict and n["kind"] == "action" and n.get("enabled", True) and n.get("hand") == "rule" and "hand_input" not in n:
            raise ValueError(f"{n['id']}: no hand rule is connected")
    for provider, _, n in wires.get("grasp_optimization", []):
        if provider.get("enabled", True):
            classifier = next((a for (a, _, b) in wires.get("classification", []) if b is provider), None)
            policy = action_policy(provider, n, classifier, results, strict)
            if policy:
                n["grasp_optimization"] = policy
    return p


def resolve_specification(schema, state, label_of):
    """(the program bound to the objects of `state`, {heuristic node: its label record}); raises when the object does not meet the
    schema's conditions. `label_of(node)` gives the label record of a heuristic node."""
    from fulldexart.scene.interaction_applicability import require
    from fulldexart.scene.interaction_relations import expand

    program = expand(schema["program"], state)
    validate(program, {k: v["labels"] for (k, v) in (schema.get("annotation_schema") or {}).items()})
    asked = [n for n in program["nodes"] if n["kind"] == "heuristic" and n.get("enabled", True)]
    results = {n["id"]: label_of(n) for n in asked if n.get("mode") != "classify"}
    require(program, results)
    results.update({n["id"]: label_of(n) for n in asked if n["id"] not in results})
    bound = wired(program, results, strict=True)
    objects = state["scene"]["objects"]
    for n in bound["nodes"]:
        if not n.get("enabled", True) or not n.get("joint_input"):
            continue
        joints = objects.get(n.get("target"), {}).get("joints", {})
        if n["joint"] == "auto":
            moving = [k for (k, j) in joints.items() if j.get("type") not in ("fixed", "free")]
            if len(moving) != 1:
                raise ValueError(
                    f"{n['id']}: an auto joint needs a target with one moving joint, {n.get('target')} has {len(moving)}"
                )
            n["joint"] = moving[0]
            n["joint_input"]["auto"] = True
        if n["joint"] not in joints:
            raise ValueError(f"{n['id']}: {n.get('target')} has no joint {n['joint']}")
    by = {n["id"]: n for n in bound["nodes"]}
    for n in bound["nodes"]:
        if n["kind"] == "action" and n.get("grasp_optimization"):
            n["grasp_optimization"]["joint"] = by[n["grasp_optimization"]["provider"]].get("joint")
    return (bound, results)


def joint_value(joint, value, unit):
    """A joint value (rad or m) from an amount in degrees or in percent of the joint's travel."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("a joint value is a finite number")
    if unit == "deg" and joint["type"] in ("revolute", "continuous", "screw"):
        v = math.radians(value)
    elif unit == "percent" and joint["type"] in ("prismatic", "screw", "revolute"):
        if not 0 <= value <= 100:
            raise ValueError("the travel of a joint is 0..100 percent")
        v = joint["range_min"] + value / 100 * (joint["range_max"] - joint["range_min"])
    else:
        raise ValueError(f"a {joint['type']} joint does not move in {unit}")
    if joint["type"] != "continuous" and not joint["range_min"] - 1e-08 <= v <= joint["range_max"] + 1e-08:
        raise ValueError("the joint value lies outside the limits of the joint")
    return v


def state_joint(state, target, joint):
    """The record of a joint of the bound object `target`."""
    try:
        return state["scene"]["objects"][target]["joints"][str(joint)]
    except KeyError as e:
        raise ValueError(f"no bound joint {target}/{joint}") from e


def select_grasp(pool, selection):
    """One grasp of the pool: uniformly by `selection['seed']` (mode random) or `selection['index']` (mode index). With annotated
    keyframes, one of them is drawn with it (`observation`)."""
    if not pool:
        raise ValueError("the schema admits no grasp for this object")
    (mode, seed, index) = (selection.get("mode", "random"), selection.get("seed"), selection.get("index"))
    if mode == "random":
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("a random selection needs an integer seed")
        index = random.Random(seed).randrange(len(pool))
    elif mode != "index" or not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(pool):
        raise ValueError(f"the selection is random, or an index in 0..{len(pool) - 1}")
    out = dict(index=index, pool_size=len(pool), grasp=copy.deepcopy(pool[index]), mode=mode, seed=seed)
    observations = sorted(pool[index].get("source_observations") or [], key=digest)
    if observations:
        i = random.Random(f"{seed or 0}:keyframe:{digest(pool[index])}").randrange(len(observations))
        out.update(observation=copy.deepcopy(observations[i]), observation_index=i)
    return out
