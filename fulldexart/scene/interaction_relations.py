"""Relation targets: target nodes that stand for the parts in some relation to another target.

    {'kind': 'target', 'relation': 'obstructing', 'of': 'target', 'reasons': ['sweep', 'access']}

stands for every part of the object that must be opened before the `of` target can move (part_obstruction): none on most objects,
the door in front of a fridge bin, the lid over a toilet seat. The nodes fed only by it (its joint and that joint's initial, opened
state) are copied once per such part, and dropped when there is none, so that everything after the compile sees plain targets. A
copied state in percent is raised to the opening that clears the way on this object (`clear_percent`)."""

import copy

RELATIONS = {"obstructing": ("sweep", "access")}  # the part's motion would sweep through them; they keep the hand from it


def relation_targets(program):
    return [n for n in program["nodes"] if n["kind"] == "target" and n.get("relation")]


def validate_relation(node, by):
    if node["relation"] not in RELATIONS:
        raise ValueError(f"the relation is one of {', '.join(RELATIONS)}")
    of = by.get(node.get("of"), {})
    if of.get("kind") != "target" or of.get("relation"):
        raise ValueError("a relation target relates to a plain target")
    reasons = node.get("reasons", RELATIONS[node["relation"]])
    if not reasons or not set(reasons) <= set(RELATIONS[node["relation"]]):
        raise ValueError(f"the reasons are among {', '.join(RELATIONS[node['relation']])}")


def owned(program, root):
    """The relation target and every node fed only by it."""
    inputs = {n["id"]: set() for n in program["nodes"]}
    for e in program["edges"]:
        inputs[e["to"]].add(e["from"])
    (out, grew) = ({root}, True)
    while grew:
        more = {k for (k, v) in inputs.items() if k not in out and v and v <= out}
        (out, grew) = (out | more, bool(more))
    return out


def bind(program, state, row):
    """Records on the `of` objects of `state` the parts each relation target stands for on the object of this catalog row."""
    from fulldexart.scene.part_obstruction import blockers

    for node in relation_targets(program):
        reasons = set(node.get("reasons", RELATIONS[node["relation"]]))
        state["scene"]["objects"][node["of"]].setdefault("relations", {})[node["id"]] = select(blockers(row), reasons)


def select(found, reasons):
    """The parts directly in the way for one of `reasons`, then those in the way of them in turn ('via': a drawer behind a door)."""
    kept = {b["pid"]: b for b in found if "via" not in b and reasons & set(b["reason"])}
    grew = True
    while grew:
        more = {b["pid"]: b for b in found if b["pid"] not in kept and b.get("via") in kept}
        kept.update(more)
        grew = bool(more)
    return sorted(kept.values(), key=lambda b: b["pid"])


def _raise_to(node, clear, part):
    """Raise a state in percent to the opening that clears the way."""
    if node["kind"] != "state" or node["unit"] != "percent":
        return
    q = node["quantity"]
    if q["kind"] == "range":
        q["min"] = max(q["min"], clear)
    if (q["kind"] == "range" and q["min"] > q["max"]) or (q["kind"] == "exact" and q["value"] < clear):
        raise ValueError(f"{node['id']}: the {part} clears the way only past {clear} % of its travel")


def expand(program, state):
    """The program with a copy of each relation target's nodes per part recorded by bind; every copy gets its object in `state`."""
    program = copy.deepcopy(program)
    objects = state["scene"]["objects"]
    for root in relation_targets(program):
        of = objects[root["of"]]
        group = owned(program, root["id"])
        nodes = [n for n in program["nodes"] if n["id"] in group]
        edges = [e for e in program["edges"] if e["from"] in group or e["to"] in group]
        program["nodes"] = [n for n in program["nodes"] if n["id"] not in group]
        program["edges"] = [e for e in program["edges"] if e not in edges]
        for k, part in enumerate(of["relations"][root["id"]], 1):
            if part.get("clear_percent") is None:
                raise ValueError(f"{root['id']}: opening the {part['label']} (part {part['pid']}) never clears the way")
            name = {i: f"{i}_{k}" for i in group}
            for n in copy.deepcopy(nodes):
                is_root = n["id"] == root["id"]
                n["id"] = name[n["id"]]
                if n.get("target") in name:
                    n["target"] = name[n["target"]]
                if is_root:
                    n.update(
                        part=part["label"],
                        pid=part["pid"],
                        label=f"{root.get('label') or 'Part in the way'}: {part['label']} {part['pid']}",
                    )
                    n["bound_relation"] = dict(
                        relation=n.pop("relation"),
                        of=n.pop("of"),
                        reason=part["reason"],
                        clear_percent=part["clear_percent"],
                        lift_off=part.get("lift_off", False),
                    )
                _raise_to(n, part["clear_percent"], part["label"])
                program["nodes"].append(n)
            program["edges"] += [{**e, "from": name.get(e["from"], e["from"]), "to": name.get(e["to"], e["to"])} for e in edges]
            objects[name[root["id"]]] = dict(
                category=of["category"],
                source=of["source"],
                model=of["model"],
                asset_id=f"{of['source']}/{of['model']}/{part['pid']}",
                pid=part["pid"],
                part=part["label"],
                joints={j["id"]: dict(j, value=j["range_min"]) for j in part["joints"]},
            )
    return program
