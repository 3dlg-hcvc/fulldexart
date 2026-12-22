"""How a schema's grasp_optimization node shapes the optimization of a grasp.

The node names one policy, or one method per value of the label wired to it (`routes`):
  default               the grasp is optimized from its placement on the part
  region_aligned_lever  the placement is first turned along the stem or paddle of a faucet handle
  reject                the object is refused
  part_aligned          (policy) the placement is first turned along the principal axes of the whole part; with
                        non_target_clearance_mm, the preferred clearance from the other parts"""

import math

METHODS = ("default", "region_aligned_lever", "reject")
LEVER_LABELS = ("round_stem_lever", "flat_paddle_lever")


def validate_policy(node):
    """Raise ValueError unless the node names part_aligned or a method per label."""
    if node.get("policy") == "part_aligned":
        margin = node.get("non_target_clearance_mm", 1.0)
        if not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin <= 0:
            raise ValueError("the clearance from other parts is positive")
        return
    routes = node.get("routes")
    if not isinstance(routes, dict) or not routes or any(v not in METHODS for v in routes.values()):
        raise ValueError(f"a grasp optimization has the policy part_aligned or routes to {', '.join(METHODS)}")
    if node.get("fallback", "reject") not in ("default", "reject") or routes.get("unknown", "reject") != "reject":
        raise ValueError("the fallback is default or reject; an unknown label is rejected")


def _method(node, classifier, label, strict):
    if strict and label in (None, "unknown"):
        raise ValueError(f"{node['id']}: {classifier['heuristic']} is unknown")
    method = node["routes"].get(label, node.get("fallback", "reject"))
    if method == "reject" and strict:
        raise ValueError(f"{node['id']}: a part with {classifier['heuristic']} = {label} is refused")
    if method == "region_aligned_lever" and (classifier["heuristic"] != "faucet_handle_shape" or label not in LEVER_LABELS):
        raise ValueError(f"{node['id']}: region_aligned_lever is for the stems and paddles of faucet handles")
    return method


def action_policy(node, action, classifier, results, strict):
    """The policy record of an action from its grasp_optimization node and the label that node reads: dict(policy, provider, target,
    joint, label, pending); `pending` while the label is not known. None when no label is wired to its routes."""
    if node.get("policy") == "part_aligned":
        if not node.get("target") or node["target"] != action.get("target"):
            raise ValueError(f"{node['id']}: its target is not the action's")
        record = dict(policy="part_aligned", provider=node["id"], target=node["target"], pending=False)
        if "non_target_clearance_mm" in node:
            record["non_target_clearance_mm"] = float(node["non_target_clearance_mm"])
        return record
    if classifier is None or (strict and not node.get("joint_input")):
        if strict:
            raise ValueError(f"{node['id']}: routes need a label and the action's joint")
        return None
    if action.get("target") and classifier.get("target") != action["target"]:
        raise ValueError(f"{node['id']}: its label is not of the action's target")
    if node.get("joint") and action.get("joint") and node["joint"] != action["joint"]:
        raise ValueError(f"{node['id']}: its joint is not the action's")
    label = results.get(classifier["id"], {}).get("label") if classifier.get("enabled", True) else None
    return dict(
        policy=_method(node, classifier, label, strict),
        label=label,
        pending=label is None,
        provider=node["id"],
        classification_node=classifier["id"],
        target=classifier.get("target"),
        joint=node.get("joint"),
    )


def episode_policy(scenario, *, assets):
    """The grasp optimization policy of an episode's action, from the schema it records and the labels of its object; None without
    one."""
    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene.interaction_program import wired

    schema = scenario.get("interaction_episode_snapshot")
    if not schema:
        return None
    nodes = {n["id"]: n for n in schema["program"]["nodes"]}
    action = scenario["interaction_action_id"]
    if not any(
        e["to"] == action and e["to_port"] == "grasp_optimization" and nodes[e["from"]].get("enabled", True)
        for e in schema["program"]["edges"]
    ):
        return None
    policy = next(n for n in wired(schema["program"])["nodes"] if n["id"] == action).get("grasp_optimization")
    if policy and policy["pending"]:
        row = H.catalog_row(scenario["asset_id"], assets=assets)
        asked = [
            n
            for n in nodes.values()
            if n["kind"] == "heuristic"
            and n.get("enabled", True)
            and (n["id"] == policy["classification_node"] or H.REGISTRY[n["heuristic"]].get("outputs"))
        ]
        results = {n["id"]: H.reviewed(n["heuristic"], row)["effective"] for n in asked}
        policy = next(n for n in wired(schema["program"], results)["nodes"] if n["id"] == action)["grasp_optimization"]
        if policy["pending"] or policy["label"] == "unknown":
            raise ValueError(
                f"{policy['provider']}: {nodes[policy['classification_node']]['heuristic']} of {row['id']} is unknown"
            )
    if policy and policy.get("joint") == "auto":
        policy["joint"] = f"{scenario['actuated_pid']}:{scenario['articulation_index']}"
    return policy
