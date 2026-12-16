"""Ranges of the body's joint angles on the axes of the body model (degrees)."""

SHOULDER_TWIST_MIN_DEG = -70.0
SHOULDER_TWIST_MAX_DEG = 10.0


def side_signed(value, side):
    return value if side == "right" else -value
