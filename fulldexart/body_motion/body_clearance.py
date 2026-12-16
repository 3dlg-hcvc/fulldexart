"""Clearance of a standing body from the object and the room, for the whole body and for the legs."""

import numpy as np

SEED_FILTER_CONTRACT = "upper_leg_geometric_penetration"
SEED_CLEARANCE_TOLERANCE_MM = 2.0


def whole_body_clearance_mm(depths):
    values = np.asarray(depths, float).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite whole-body clearance evidence")
    return float(np.maximum(values, 0).max() * 1000.0)


LEG_PARTS = ("l_leg_upper", "l_leg_lower", "r_leg_upper", "r_leg_lower")
DEEP_LEG_THRESHOLD_MM = 20.0


def leg_penetration_mm(depths, margins, members, *, parts=LEG_PARTS):
    depth = np.asarray(depths, float).reshape(-1)
    margin = np.broadcast_to(np.asarray(margins, float), depth.shape)
    if not np.isfinite(depth).all() or not np.isfinite(margin).all():
        raise ValueError("Nonfinite seed collision evidence")
    missing = [name for name in parts if not len(members.get(name, []))]
    if missing:
        raise ValueError("Missing lower-body collision samples: " + str(missing))
    geometric = np.maximum(depth - margin, 0) * 1000
    parts = {name: float(geometric[np.asarray(members[name], int)].max()) for name in parts}
    return (max(parts.values()), parts)


UPPER_LEG_PARTS = ("l_leg_upper", "r_leg_upper")


def upper_leg_penetration_mm(depths, margins, members):
    return leg_penetration_mm(depths, margins, members, parts=UPPER_LEG_PARTS)
