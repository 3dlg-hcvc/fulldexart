"""Custom interaction plans.

For most objects the motion plan is the same: approach the object, reach, grasp, manipulate the part and release it. An
interaction schema can replace this default plan with a custom module by a program node of kind ``plan`` that names the module
(``{"id": "plan", "kind": "plan", "module": "<name>", ...}``, the other keys are the plan's parameters). A custom plan sets
its own key pose requirements and runs the pipeline steps in the order it needs (for example grasp synthesis several times).

Plans: ``pick_and_actuate`` (pick a tool up, actuate its part with the holding hand, put it down: spray bottles, aerosol cans),
``press_and_receive`` (press a pump with one hand while the other hand is cupped under the spout: soap dispensers) and
``bimanual_open`` (one hand picks up and holds a bottle, the other unscrews the cap in several rotations, or pulls the cork,
and moves it away).
"""
import importlib

PLAN_KIND = "plan"


def plan_node(schema):
    """The schema's plan node, or None when the schema uses the default plan."""
    nodes = [n for n in schema.get("program", {}).get("nodes", []) if n.get("kind") == PLAN_KIND]
    if len(nodes) > 1:
        raise ValueError(f"schema {schema.get('id')!r} has {len(nodes)} plan nodes; at most one is allowed")
    return nodes[0] if nodes else None


def load(name):
    """The plan module named by a plan node."""
    return importlib.import_module(f"{__name__}.{name}")
