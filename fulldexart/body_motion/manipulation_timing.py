"""Duration and time law of a manipulation from the motion of the hand: how far it travels and turns."""

from __future__ import annotations
import math
import numpy as np

HAND_LINEAR_SPEED_MPS = 0.3
HAND_ANGULAR_SPEED_DEG_S = 60.0
POSTURAL_ALLOWANCE_S = 0.5
MIN_MANIPULATION_SECONDS = 0.8
TIMING_PATH_SAMPLES = 129


def smoothstep_progress(n_frames: int) -> np.ndarray:
    n_frames = int(n_frames)
    if n_frames < 2:
        raise ValueError("a manipulation timeline needs at least two frames")
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    return t * t * (3.0 - 2.0 * t)


def rotation_path_degrees(rotations: np.ndarray) -> float:
    rotations = np.asarray(rotations, np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations must have shape [T,3,3], got {rotations.shape}")
    if len(rotations) < 2:
        return 0.0
    total = 0.0
    for first, second in zip(rotations[:-1], rotations[1:]):
        (u0, _, vt0) = np.linalg.svd(first)
        (u1, _, vt1) = np.linalg.svd(second)
        r0 = u0 @ vt0
        r1 = u1 @ vt1
        relative = r1 @ r0.T
        cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
        total += math.degrees(math.acos(cosine))
    return float(total)


def derive_manipulation_timing(
    wrist_path_m: np.ndarray,
    wrist_rotations: np.ndarray,
    *,
    fps: float = 30.0,
    linear_speed_mps: float = HAND_LINEAR_SPEED_MPS,
    angular_speed_deg_s: float = HAND_ANGULAR_SPEED_DEG_S,
    postural_allowance_s: float = POSTURAL_ALLOWANCE_S,
    minimum_seconds: float = MIN_MANIPULATION_SECONDS,
    peak_factor: float = 1.5,
) -> dict:
    path = np.asarray(wrist_path_m, np.float64)
    if path.ndim != 2 or path.shape[1] != 3:
        raise ValueError(f"wrist path must have shape [T,3], got {path.shape}")
    rotations = np.asarray(wrist_rotations, np.float64)
    if len(path) != len(rotations):
        raise ValueError("wrist path and rotation path must have equal length")
    if float(fps) <= 0.0 or float(linear_speed_mps) <= 0.0:
        raise ValueError("fps and linear speed must be positive")
    if float(angular_speed_deg_s) <= 0.0:
        raise ValueError("angular speed must be positive")
    linear_arc = float(np.linalg.norm(np.diff(path, axis=0), axis=-1).sum()) if len(path) >= 2 else 0.0
    angular_arc = rotation_path_degrees(rotations)
    linear_travel_s = linear_arc / float(linear_speed_mps)
    angular_travel_s = angular_arc / float(angular_speed_deg_s)
    governing = max(linear_travel_s, angular_travel_s)
    duration_s = max(float(minimum_seconds), float(peak_factor) * governing + float(postural_allowance_s))
    frames = int(math.ceil(duration_s * float(fps))) + 1
    realized_s = (frames - 1) / float(fps)
    return {
        "policy": "rigid_wrist_path_peak_speed" if float(peak_factor) != 1.0 else "rigid_wrist_path_mean_speed",
        "peak_factor": float(peak_factor),
        "frames": frames,
        "fps": float(fps),
        "duration_s": float(realized_s),
        "requested_duration_s": float(duration_s),
        "wrist_linear_arc_m": linear_arc,
        "wrist_angular_arc_deg": angular_arc,
        "linear_speed_limit_mps": float(linear_speed_mps),
        "angular_speed_limit_deg_s": float(angular_speed_deg_s),
        "postural_allowance_s": float(postural_allowance_s),
        "minimum_seconds": float(minimum_seconds),
        "easing": "cubic_smoothstep",
        "category_specific_constants": False,
    }


__all__ = [
    "HAND_LINEAR_SPEED_MPS",
    "HAND_ANGULAR_SPEED_DEG_S",
    "POSTURAL_ALLOWANCE_S",
    "MIN_MANIPULATION_SECONDS",
    "TIMING_PATH_SAMPLES",
    "derive_manipulation_timing",
    "rotation_path_degrees",
    "smoothstep_progress",
]
