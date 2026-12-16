"""Anatomical-plausibility prior for MANO hand pose.

MANO ships a PCA model of natural hand articulation: a pose is
    theta = hands_mean + c @ hands_components            (c ~ N(0, I))
where `hands_components` (45x45) are PCA directions scaled by sqrt(variance), so
the training coefficients have unit variance per component. Given any full
axis-angle pose `theta`, its whitened coefficients are
    c = (theta - hands_mean) @ inv(hands_components)
and a standard-normal prior `||c||^2` is a Mahalanobis distance to the data
manifold. Implausible motions (e.g. twisting a phalange about its bone axis)
lie in low-variance components, so realising them requires large `c` -> heavily
penalised. This is the standard MANO pose prior (a la SMPLify-X / Embodied Hands).
"""
import os
import pickle
import numpy as np
import torch

from fulldexart import paths

_cache = {}


def mano_file(is_rhand=True):
    """The MANO model file of the right (left) hand: MANO_RIGHT.pkl (MANO_LEFT.pkl) in the mano_models entry of
    configs/paths.yaml."""
    return os.path.join(paths.get("mano_models"), "MANO_RIGHT.pkl" if is_rhand else "MANO_LEFT.pkl")


def _mats(device):
    if device not in _cache:
        d = pickle.load(open(mano_file(), "rb"), encoding="latin1")
        C = np.asarray(d["hands_components"], np.float64)     # (45,45) rows = components
        mean = np.asarray(d["hands_mean"], np.float64)        # (45,)
        Cinv = np.linalg.inv(C)                               # theta->coeffs: (theta-mean)@Cinv
        _cache[device] = (torch.tensor(mean, dtype=torch.float32, device=device),
                          torch.tensor(Cinv, dtype=torch.float32, device=device))
    return _cache[device]


def pose_coeffs(hand_pose):
    """Whitened PCA coefficients of a (45,) axis-angle hand pose (torch tensor)."""
    mean, Cinv = _mats(hand_pose.device)
    return (hand_pose - mean) @ Cinv


def pose_prior(hand_pose):
    """Standard-normal anatomical prior: mean squared whitened PCA coefficient."""
    return pose_coeffs(hand_pose).pow(2).mean()
