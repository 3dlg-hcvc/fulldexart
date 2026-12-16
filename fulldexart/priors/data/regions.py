"""Body regions and rest vertices of the SMPL-X mesh.

A vertex belongs to the region of the joint with its largest skinning weight; the torso is split into front and back by
the rest-pose normal and the hand into palm and fingers.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from fulldexart import paths

REGIONS = ["head", "neck", "torso_front", "torso_back", "pelvis", "upper_arm", "forearm",
           "palm", "fingers", "thigh", "shin", "foot"]

# SMPL-X joint index -> region (torso joints resolved into front / back below; joints 25..54 are fingers)
_J2R = {0: "pelvis", 1: "thigh", 2: "thigh", 3: "torso", 4: "shin", 5: "shin", 6: "torso",
        7: "foot", 8: "foot", 9: "torso", 10: "foot", 11: "foot", 12: "neck", 13: "torso",
        14: "torso", 15: "head", 16: "upper_arm", 17: "upper_arm", 18: "forearm", 19: "forearm",
        20: "palm", 21: "palm", 22: "head", 23: "head", 24: "head"}


def _neutral_model():
    return np.load(os.path.join(paths.get("smplx_models"), "SMPLX_NEUTRAL.npz"), allow_pickle=True)


@lru_cache(maxsize=1)
def smplx_rest_vertices() -> np.ndarray:
    """(10475, 3) rest vertices of the neutral SMPL-X template (topology-level lookups, e.g. the body side)."""
    return _neutral_model()["v_template"]


@lru_cache(maxsize=1)
def smplx_regions() -> np.ndarray:
    """(10475,) region index of every SMPL-X vertex."""
    d = _neutral_model()
    W, V, F = d["weights"], d["v_template"], d["f"].astype(np.int64)
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    j = W.argmax(1)
    out = np.empty(len(V), np.int64)
    for i, jj in enumerate(j):
        r = _J2R.get(int(jj), "fingers")
        if r == "torso":
            r = "torso_front" if n[i, 2] >= 0 else "torso_back"     # the SMPL-X rest pose faces +z
        out[i] = REGIONS.index(r)
    return out
