"""The hand that makes an interaction.

The hand of a schema's action is fixed (left, right), the hand of the selected keyframe (inherit), drawn (either, or the roles
dominant and non_dominant of one person), or decided on the object by a hand rule (rule):
  opening_side  a part on an upright hinge: the hand on the hinge's side of the grasp, seen by a person who faces the part from the
                side it opens to; any other part as part_side
  part_side     the object does not separate the hands: each stance takes the hand on the side of the body where the part lies
Where the object leaves both hands, hand_plan draws which one comes first. Until a rule is applied, grasps are placed for the right
hand (placement_side)."""

import hashlib
import json
from pathlib import Path
import random
import numpy as np

HAND_RULES = ("part_side", "opening_side")
MIDLINE_BAND_M = 0.03  # a hinge this close to the grasp separates no hand


def resolve_hand(action, state, schema_id) -> dict:
    """The hand of a bound action as the episode records it: dict(hand, requested, reason, ...), `hand` left, right or rule."""
    requested = action.get("hand", "either")
    seed = state["grasp_selection"]["seed"]

    def draw(token):
        return random.Random(hashlib.sha256(token.encode()).hexdigest()).choice(["left", "right"])

    if requested in ("left", "right"):
        return {"hand": requested, "requested": requested, "reason": "fixed by the schema"}
    if requested == "rule":
        provider = action["hand_input"]
        return {
            "hand": "rule",
            "requested": "rule",
            "reason": "decided on the object by the hand rule",
            "rule": provider["rule"],
            "provider": provider["node"],
        }
    if requested in ("dominant", "non_dominant"):
        dominant = draw(f"{seed}:{schema_id}:hand_roles")
        hand = dominant if requested == "dominant" else "right" if dominant == "left" else "left"
        return {"hand": hand, "requested": requested, "reason": "role of the hand", "seed": seed}
    observation = state["selected_grasps"][action["id"]].get("observation")
    if requested == "inherit" and observation is not None:
        return {"hand": observation["hand"], "requested": requested, "reason": "selected keyframe"}
    return {"hand": draw(f"{seed}:{schema_id}:{action['id']}:hand"), "requested": requested, "reason": "drawn", "seed": seed}


def placement_side(resolution) -> str:
    """The hand a grasp is placed for: the resolved one, the right hand while a rule is to decide."""
    hand = resolution.get("hand", "right")
    return "right" if hand == "rule" else hand


def object_hand_options(rule, geometry) -> dict:
    """The hands a rule allows on the object (`geometry`: episode_hand_geometry), measured in the scene, z up, on the floor plane:
    dict(options, offset_m (the hinge's offset from the grasp, positive to the right), reference, facing_zup, per_stance)."""
    up = np.array([0.0, 0.0, 1.0])

    def flat(v):
        return np.asarray(v, float) - up * (np.asarray(v, float) @ up)

    hinge = geometry.get("hinge")
    if rule == "opening_side" and hinge is not None and abs(hinge["axis_zup"] @ up) > 0.7:
        opening = flat(hinge["opening_zup"])
        if np.linalg.norm(opening) > 1e-06:
            opening /= np.linalg.norm(opening)
            offset = float(flat(hinge["point_zup"] - geometry["contact_zup"]) @ np.cross(up, opening))
            options = ["right"] if offset > MIDLINE_BAND_M else ["left"] if offset < -MIDLINE_BAND_M else ["left", "right"]
            return dict(options=options, offset_m=offset, reference="hinge", facing_zup=opening.tolist(), per_stance=False)
    front = flat(geometry["front_zup"])
    if np.linalg.norm(front) < 1e-06:
        raise ValueError("the object front is not horizontal")
    return dict(
        options=["left", "right"],
        offset_m=0.0,
        reference="stance",
        facing_zup=(front / np.linalg.norm(front)).tolist(),
        per_stance=True,
    )


def opening_direction(joint) -> float:
    """+1 or -1: the sign of the joint motion that opens the part, from its closed value (motion_states.closed, else the lower limit)
    to the limit farther from it. The current value does not say: a closing episode starts open."""
    (lo, hi) = (float(joint["range_min"]), float(joint["range_max"]))
    closed = ((joint.get("motion_states") or {}).get("closed") or {}).get("value")
    closed = lo if closed is None else float(closed)
    return 1.0 if abs(hi - closed) >= abs(lo - closed) else -1.0


def episode_hand_geometry(episode_dir, case, pivot_yup) -> dict:
    """What the hand rules measure, in the scene (z up): the grasp point (`pivot_yup`, the centre of the stance circle in the body's
    frame), the object's front and, for a rotating joint, its hinge: the point of the axis level with the grasp, the axis and the
    direction in which the grasp point moves as the part opens."""
    from fulldexart.body_motion import stance_atlas as S
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene.grasp import part_articulation_transform

    ep = Path(episode_dir)
    contact = S._from_solver(case, np.asarray(pivot_yup, float)[None])[0]
    out = dict(contact_zup=contact, front_zup=np.asarray(EO.object_front(ep)["front_zup"], float))
    bound = json.loads((ep / "bound_program.json").read_text(encoding="utf-8"))
    action = next(n for n in bound["nodes"] if n["id"] == json.loads((ep / "scenario.json").read_text(encoding="utf-8"))["interaction_action_id"])
    joints = json.loads((ep / "input_state.json").read_text(encoding="utf-8"))["scene"]["objects"][action["target"]]["joints"]
    joint = joints[action["joint"]]
    if joint["type"] not in ("revolute", "continuous"):
        return out
    world = np.asarray(EO.object_world_matrix(ep)[0], float)
    for other in sorted(joints.values(), key=lambda x: (x["index"], x.get("source_coordinate") or 0)):
        if other["id"] == joint["id"]:
            break
        if other["pid"] == joint["pid"]:
            world = world @ part_articulation_transform(other["type"], other["axis"], other["origin"], other["value"])
    axis = world[:3, :3] @ np.asarray(joint["axis"], float)
    axis /= np.linalg.norm(axis)
    origin = world[:3, :3] @ np.asarray(joint["origin"], float) + world[:3, 3]
    turn = part_articulation_transform(joint["type"], joint["axis"], joint["origin"], opening_direction(joint) * 0.001)
    moved = (world @ turn @ (np.linalg.inv(world) @ np.r_[contact, 1.0]))[:3]
    out["hinge"] = dict(
        point_zup=origin + axis * ((contact - origin) @ axis),
        axis_zup=axis,
        opening_zup=(moved - contact) / max(np.linalg.norm(moved - contact), 1e-12),
    )
    return out


def hand_plan(scenario, geometry=None) -> dict:
    """The hands an episode tries, in order: dict(mode, order, options, reason, ...). `geometry`: episode_hand_geometry, for a hand
    rule."""
    resolution = scenario["hand_resolution"]
    token = f"{scenario['seed']}:{scenario['asset_id']}:{scenario['interaction_episode_id']}:hand"
    drawn = random.Random(int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)).choice(["left", "right"])
    if resolution["hand"] == "rule":
        measured = object_hand_options(resolution["rule"], geometry)
        if measured["reference"] == "hinge":
            reason = f"the hinge is {abs(measured['offset_m']) * 100:.1f} cm {'right' if measured['offset_m'] >= 0 else 'left'} of the grasp, seen from where the part opens to"
        else:
            reason = "the part does not open sideways: each stance takes the hand on the side of the body where the part lies"
        order = measured["options"]
        if len(order) == 2:
            (order, reason) = ([drawn, "left" if drawn == "right" else "right"], f"{reason}; seeded draw")
        return dict(
            measured, mode="rule", rule=resolution["rule"], order=order, offset_m=round(measured["offset_m"], 4), reason=reason
        )
    if resolution.get("reason") == "drawn":
        return dict(mode="drawn", order=[drawn], options=[drawn], reason="seeded draw")
    return dict(mode="schema", order=[resolution["hand"]], options=[resolution["hand"]], reason=resolution["reason"])
