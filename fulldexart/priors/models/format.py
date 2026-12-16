"""Clip file of the motion corpus: one SMPL-X motion clip per file (<motion_corpus>/clips/<source>/<clip_id>.npz).

Every clip is at 30 Hz in a z-up world frame, in metres, with the floor at z = 0; rotations are axis-angle (radians).

  clip_id, source, embodiment       str (embodiment "smplx")
  fps                               float (30)
  gender                            str: male, female or neutral
  transl                            (T, 3) root translation
  landmarks                         (T, L, 3) body landmarks (fulldexart.priors.models.smplx_body.LANDMARKS) on the
                                    clip's own SMPL-X surface
  valid                             (T,) bool: frame usable (source quality and conversion masks combined)
  fit_err                           (T,) mean surface error (m) of the conversion; 0 for native SMPL-X data
  route                             str: conversion route
  obs_mask                          (L,) bool: landmarks observed (not inferred) in the source
  global_orient                     (T, 3) root rotation in the world frame
  body_pose                         (T, 21, 3) local rotations of the 21 body joints
  left_hand_pose, right_hand_pose   (T, 15, 3) finger rotations (flat_hand_mean=True)
  hand_valid                        (T,) bool
  betas                             (B,) shape coefficients
  v_template                        (10475, 3) personalised template (optional)
float64 arrays are stored as float32.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def save_clip(d: dict, path) -> Path:
    """write the clip `d` to `path` atomically (a sibling file moved into place); None values are skipped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            v = v.astype(np.float32)
        out[k] = v
    tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return path


def load_clip(path) -> dict:
    """the clip at `path`; scalar strings and numbers come back as Python values."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray) and v.shape == () and v.dtype.kind in "US":
            d[k] = str(v)
        elif isinstance(v, np.ndarray) and v.shape == () and v.dtype.kind in "fi":
            d[k] = v.item()
    return d
