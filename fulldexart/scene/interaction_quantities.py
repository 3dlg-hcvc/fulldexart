"""The amounts of a program's states and actions: one value (exact), an interval (range) or several (ranges), in degrees or in
percent of the joint's travel. A value is drawn uniformly from an interval; with `clamp`, intervals are cut to the joint's limits."""

import copy
import math
import random


def _intervals(quantity):
    return [quantity] if quantity["kind"] == "range" else quantity["intervals"]


def validate_quantity(node):
    """Raise ValueError unless the node has a complete quantity and unit."""
    (q, unit) = (node.get("quantity") or {}, node.get("unit"))
    keys = {"exact": {"kind", "value"}, "range": {"kind", "min", "max"}, "ranges": {"kind", "intervals"}}.get(q.get("kind"))
    if keys is None or set(q) - {"clamp"} != keys or unit not in ("deg", "percent"):
        raise ValueError("a quantity is exact (value), a range (min, max) or ranges (intervals), in deg or percent")
    bounds = [(q["value"], q["value"])] if q["kind"] == "exact" else [(i["min"], i["max"]) for i in _intervals(q)]
    for lo, hi in bounds:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (lo, hi)) or lo > hi:
            raise ValueError("the bounds of a quantity are finite and in order")
        if unit == "percent" and not (0 <= lo and hi <= 100):
            raise ValueError("the travel of a joint is 0..100 percent")
    if not bounds:
        raise ValueError("ranges need at least one interval")


def joint_limits(joint, unit):
    """The joint's limits in `unit`, or None when it has none (a continuous joint)."""
    if unit == "deg" and joint["type"] in ("revolute", "screw"):
        return (math.degrees(joint["range_min"]), math.degrees(joint["range_max"]))
    if unit == "percent" and joint["type"] in ("prismatic", "screw", "revolute"):
        return (0.0, 100.0)
    return None


def _clamped(node, quantity, joint):
    limits = joint_limits(joint, node["unit"])
    if quantity["kind"] == "exact" or not quantity.get("clamp") or not limits:
        return quantity
    cut = [dict(i, min=max(i["min"], limits[0]), max=min(i["max"], limits[1])) for i in _intervals(quantity)]
    kept = [i for i in cut if i["min"] <= i["max"]]
    if not kept:
        raise ValueError(f"{node['id']}: the range lies outside the limits of the joint")
    return dict(quantity, intervals=kept) if quantity["kind"] == "ranges" else kept[0]


def bind_quantities(program, state):
    """A copy of the program with a `value` in every enabled state and action (a state also `min` and `max` when it is a range).
    The draws are seeded by state['state_sampling']['seed'] and the node's id; state['resolved_values'] = {node: value}."""
    from fulldexart.scene.interaction_program import joint_value, state_joint

    program = copy.deepcopy(program)
    values = {}
    for n in program["nodes"]:
        if n["kind"] not in ("state", "action") or not n.get("enabled", True):
            continue
        joint = state_joint(state, n["target"], n["joint"])
        q = _clamped(n, n["quantity"], joint)
        intervals = [] if q["kind"] == "exact" else _intervals(q)
        for v in [q["value"]] if not intervals else [v for i in intervals for v in (i["min"], i["max"])]:
            joint_value(joint, v, n["unit"])
        if not intervals:
            value = q["value"]
        else:
            rng = random.Random(f"{state['state_sampling']['seed']}:{n['id']}")
            i = intervals[0]
            if q["kind"] == "ranges":
                widths = [i["max"] - i["min"] for i in intervals]
                i = rng.choices(intervals, weights=widths, k=1)[0] if any(widths) else intervals[0]
            value = rng.uniform(i["min"], i["max"])
        values[n["id"]] = n["value"] = value
        if n["kind"] == "state" and q["kind"] == "range":
            n.update(min=q["min"], max=q["max"])
    state["resolved_values"] = values
    return program
