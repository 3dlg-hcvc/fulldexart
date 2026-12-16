"""Per-vertex segmentation of the MANO hand into selectable regions, from which the
*virtual fingers* (arbitrary groups of regions that act jointly) are built.

The segmentation is the anatomically-grounded **anchor-based** one from manotorch
(lixiny/manotorch): 17 regions = 15 finger phalanges + 2 palm regions, derived from
the contact-anchor structure rather than heuristic thresholds. See
`manotorch_iface.py`. The labeling is pose-independent (keyed by MANO vertex index),
so `region_of_vertex` is a fixed (778,) array.
"""
from fulldexart.grasp_synthesis.grasp_taxonomy import manotorch_iface as MI

MANO_FINGER_ORDER = ["Index", "Mid", "Pinky", "Ring", "Thumb"]   # MANO joint order

_CACHE = {}


def region_of_vertex():
    """(778,) int array: anchor-based region id (0..16) per MANO vertex."""
    return MI.merged_vertex_assignment()


def regions():
    """Region metadata: id/name/label/color/default_finger/kind."""
    if "regions" not in _CACHE:
        _CACHE["regions"] = MI.regions_meta()
    return _CACHE["regions"]


def proximal_joint_index(finger_name):
    """MANO joint index (1..15) of the proximal (MCP) joint of `finger_name`
    (FINGERS naming). This is the kinematic parent a virtual-finger articulation
    actuates."""
    return 1 + 3 * MANO_FINGER_ORDER.index(finger_name)
