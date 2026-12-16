"""The anchor-based MANO hand segmentation of manotorch (lixiny/manotorch): 17 anatomical regions (15 phalanges + 2 palm
regions) over the 778 vertices of the right MANO hand, the selectable regions of the virtual fingers.

The per-vertex region ids are read from manotorch's assets/anchor/merged_vertex_assignment.txt (the mano_regions entry of
configs/paths.yaml); the file is not redistributed with the release.
"""
import numpy as np

from fulldexart import paths

_C = {}


# ---------------------------------------------------------------- segmentation
# anchor-based merged_vertex_assignment: 17 regions over the 778 verts.
#   0,1,2  Thumb  prox/mid/dist   (thumb regions include the thenar base)
#   3,4,5  Index  prox/mid/dist
#   6,7,8  Mid
#   9,10,11 Ring
#   12,13,14 Pinky
#   15 palm (metacarpus / upper palm)   16 palm (wrist / lower palm)
_FINGER_OF_REGION = {0: "Thumb", 1: "Thumb", 2: "Thumb", 3: "Index", 4: "Index", 5: "Index",
                     6: "Mid", 7: "Mid", 8: "Mid", 9: "Ring", 10: "Ring", 11: "Ring",
                     12: "Pinky", 13: "Pinky", 14: "Pinky", 15: None, 16: None}
_PHAL_OF_REGION = {0: "proximal", 1: "middle", 2: "distal", 3: "proximal", 4: "middle", 5: "distal",
                   6: "proximal", 7: "middle", 8: "distal", 9: "proximal", 10: "middle", 11: "distal",
                   12: "proximal", 13: "middle", 14: "distal"}
_PALM_NAME = {15: ("palm_upper", "Palm (metacarpus)"), 16: ("palm_lower", "Palm (wrist / heel)")}
_FINGER_COL = {"Thumb": "#ff7a3d", "Index": "#46c2ff", "Mid": "#a0ff3d",
               "Ring": "#ffd23f", "Pinky": "#c46bff"}


def merged_vertex_assignment():
    """(778,) region id (0..16) of every MANO vertex."""
    if "mva" not in _C:
        _C["mva"] = np.loadtxt(paths.get("mano_regions")).astype(np.int64)
    return _C["mva"]


def regions_meta():
    """Region metadata (id/name/label/color/default_finger/kind)."""
    out = []
    for rid in range(17):
        f = _FINGER_OF_REGION[rid]
        if f is not None:
            ph = _PHAL_OF_REGION[rid]
            out.append({"id": rid, "name": f"{f.lower()}_{ph}", "label": f"{f} {ph}",
                        "color": _FINGER_COL[f], "default_finger": f, "kind": "phalange"})
        else:
            nm, lab = _PALM_NAME[rid]
            out.append({"id": rid, "name": nm, "label": lab, "color": "#9aa3b2",
                        "default_finger": None, "kind": "palm"})
    return out
