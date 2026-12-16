"""The conditions under which a schema applies to an object: its heuristic nodes in require mode, combined by applicability nodes
(all / any); the program's `applicability` names the node that decides."""


def evaluate(program, results):
    """{'status': applicable | not_applicable | unresolved, 'conditions': {node: {'status', 'reason'}}} for the label records
    `results` = {heuristic node: {'label': ...}}. A label that is missing or unknown leaves its condition unresolved."""
    by = {n["id"]: n for n in program["nodes"]}
    conditions = {}

    def check(key):
        if key in conditions:
            return conditions[key]["status"]
        node = by[key]
        if not node.get("enabled", True):
            (status, reason) = ("unresolved", "the condition is disabled")
        elif node["kind"] == "heuristic":
            (label, expected) = (results.get(key, {}).get("label"), node.get("expect"))
            failed = label in (None, "", "unknown") or results[key].get("error")
            status = "unresolved" if failed else "applicable" if label == expected else "not_applicable"
            reason = f"{node['heuristic']}: expected {expected}, got {label or 'no label'}"
        else:
            values = [check(e["from"]) for e in program["edges"] if e["to"] == key and e["to_port"] == "conditions"]
            every = node.get("operator", "all") == "all"
            (decides, otherwise) = ("not_applicable", "applicable") if every else ("applicable", "not_applicable")
            status = "unresolved" if not values else next((v for v in (decides, "unresolved") if v in values), otherwise)
            reason = f"{'all' if every else 'any'} of {len(values)} conditions"
        conditions[key] = {"status": status, "reason": reason}
        return status

    gate = program.get("applicability")
    return {"status": check(gate) if gate else "applicable", "conditions": conditions}


def require(program, results):
    """evaluate, raising ValueError unless the schema applies."""
    report = evaluate(program, results)
    if report["status"] != "applicable":
        reasons = [v["reason"] for v in report["conditions"].values() if v["status"] != "applicable"]
        raise ValueError("the schema is " + report["status"].replace("_", " ") + " to this object: " + "; ".join(reasons))
    return report


def validate_gate(program, by):
    """Every required label and every group of conditions leads to the program's applicability node."""
    gate = program.get("applicability")
    conditions = [
        n
        for n in by.values()
        if n["kind"] == "applicability" or (n["kind"] == "heuristic" and n.get("mode") != "classify" and n.get("enabled", True))
    ]
    if gate is None and not conditions:
        return
    if by.get(gate, {}).get("kind") != "applicability":
        raise ValueError("the program's applicability names no applicability node")
    (reached, todo) = (set(), [gate])
    while todo:
        key = todo.pop()
        if key not in reached:
            reached.add(key)
            todo += [e["from"] for e in program["edges"] if e["to"] == key]
    for n in conditions:
        if n.get("operator", "all") not in ("all", "any"):
            raise ValueError(f"{n['id']}: the operator is all or any")
        if n["id"] not in reached:
            raise ValueError(f"{n['id']}: the condition is not connected to {gate}")
