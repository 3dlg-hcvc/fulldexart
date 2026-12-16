"""Rotations, resampling, floor estimate and low-pass filters of the corpus conversion.

World frame of every clip: right-handed, Z up, metres, floor at z = 0; heading and planar position as recorded.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

TARGET_FPS = 30.0

# Y up -> Z up: +90 deg about X, (x, y, z)_yup -> (x, -z, y)_zup
Y_TO_Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


# ------------------------------------------------------------------ rotations

def aa_to_quat(aa: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 4) quaternion (x, y, z, w)."""
    sh = aa.shape[:-1]
    return R.from_rotvec(aa.reshape(-1, 3)).as_quat().reshape(*sh, 4)


def quat_to_aa(q: np.ndarray) -> np.ndarray:
    sh = q.shape[:-1]
    return R.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(*sh, 3)


def mat_to_aa(m: np.ndarray) -> np.ndarray:
    sh = m.shape[:-2]
    return R.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(*sh, 3)


def make_quat_continuous(q: np.ndarray) -> np.ndarray:
    """Flip signs along time (axis 0) so that consecutive quaternions have a positive dot product."""
    q = q.copy()
    for t in range(1, q.shape[0]):
        flip = (q[t] * q[t - 1]).sum(-1) < 0
        q[t][flip] *= -1
    return q


def rotate_root(global_orient_aa: np.ndarray, transl: np.ndarray, Rw: np.ndarray,
                pelvis_rest: np.ndarray | None = None):
    """Apply a world rotation Rw to a body given by its root orientation and translation.

    The root joint of an SMPL-family body is not at the origin, so rotating the world about the origin changes transl
    by (Rw - I) @ pelvis_rest.
    """
    go = R.from_matrix(Rw) * R.from_rotvec(global_orient_aa)
    t = transl @ Rw.T
    if pelvis_rest is not None:
        t = t + (pelvis_rest @ Rw.T - pelvis_rest)
    return go.as_rotvec(), t


# ------------------------------------------------------------------ resampling

def _gauss_kernel(sigma: float) -> np.ndarray:
    if sigma <= 1e-6:
        return np.ones(1)
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _lowpass(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass along axis 0 with edge padding."""
    k = _gauss_kernel(sigma)
    if len(k) == 1 or x.shape[0] < 2:
        return x
    r = len(k) // 2
    xp = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
    out = np.zeros_like(x, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * xp[i:i + x.shape[0]]
    return out


def sample_times(n_src: int, src_fps: float, dst_fps: float = TARGET_FPS) -> np.ndarray:
    """Fractional source-frame indices of the target time base (starting at t = 0)."""
    dur = (n_src - 1) / src_fps
    n = int(np.floor(dur * dst_fps + 1e-6)) + 1
    return np.arange(n) * (src_fps / dst_fps)


def resample_linear(x: np.ndarray, src_fps: float, dst_fps: float = TARGET_FPS) -> np.ndarray:
    """Anti-aliased resampling of a Euclidean signal (T, ...) to dst_fps."""
    if abs(src_fps - dst_fps) < 1e-6:
        return x.astype(np.float32)
    ratio = src_fps / dst_fps
    xf = _lowpass(x.astype(np.float64), 0.5 * ratio) if ratio > 1 else x.astype(np.float64)
    f = sample_times(x.shape[0], src_fps, dst_fps)
    i0 = np.clip(np.floor(f).astype(int), 0, x.shape[0] - 1)
    i1 = np.clip(i0 + 1, 0, x.shape[0] - 1)
    a = (f - i0).reshape(-1, *([1] * (x.ndim - 1)))
    return ((1 - a) * xf[i0] + a * xf[i1]).astype(np.float32)


def resample_rotvec(aa: np.ndarray, src_fps: float, dst_fps: float = TARGET_FPS) -> np.ndarray:
    """Rotation-aware anti-aliased resampling of axis-angle tracks (T, J, 3) or (T, 3).

    Low-pass = Gaussian-weighted chordal averaging of sign-continuous quaternions, then slerp at the target times.
    """
    squeeze = aa.ndim == 2
    if squeeze:
        aa = aa[:, None]
    if abs(src_fps - dst_fps) < 1e-6:
        out = aa.astype(np.float32)
        return out[:, 0] if squeeze else out
    T, J, _ = aa.shape
    q = make_quat_continuous(aa_to_quat(aa))                   # (T, J, 4)
    ratio = src_fps / dst_fps
    if ratio > 1:
        q = _lowpass(q, 0.5 * ratio)
        q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12
    f = sample_times(T, src_fps, dst_fps)
    i0 = np.clip(np.floor(f).astype(int), 0, T - 1)
    i1 = np.clip(i0 + 1, 0, T - 1)
    a = (f - i0)[:, None, None]
    q0, q1 = q[i0], q[i1]
    dot = (q0 * q1).sum(-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.abs(dot).clip(-1, 1)
    theta = np.arccos(dot)
    s = np.sin(theta)
    small = s < 1e-6
    w0 = np.where(small, 1 - a, np.sin((1 - a) * theta) / np.where(small, 1, s))
    w1 = np.where(small, a, np.sin(a * theta) / np.where(small, 1, s))
    qo = w0 * q0 + w1 * q1
    qo /= np.linalg.norm(qo, axis=-1, keepdims=True)
    out = quat_to_aa(qo).astype(np.float32)
    return out[:, 0] if squeeze else out


def resample_mask(m: np.ndarray, src_fps: float, dst_fps: float = TARGET_FPS) -> np.ndarray:
    """Boolean validity: a target sample is valid only if both neighbouring source frames are valid."""
    f = sample_times(m.shape[0], src_fps, dst_fps)
    i0 = np.clip(np.floor(f).astype(int), 0, m.shape[0] - 1)
    i1 = np.clip(i0 + 1, 0, m.shape[0] - 1)
    return m[i0] & m[i1]


# ------------------------------------------------------------------ floor and filters

def floor_height(foot_z: np.ndarray, pct: float = 2.0) -> float:
    """Robust floor estimate from the lowest foot landmarks (T, K) over a clip."""
    lo = foot_z.min(axis=1)
    return float(np.percentile(lo, pct))


def lowpass_zero_phase(x: np.ndarray, fps: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass along time (axis 0): no lag, edges handled by padding."""
    from scipy.signal import butter, filtfilt
    if cutoff_hz >= 0.5 * fps or len(x) < 3 * (order + 1):
        return x.astype(np.float32)
    b, a = butter(order, cutoff_hz / (0.5 * fps))
    return filtfilt(b, a, x.astype(np.float64), axis=0, padlen=min(len(x) - 1, 3 * max(len(a), len(b)))).astype(np.float32)


def smooth_rotvec(aa: np.ndarray, fps: float, cutoff_hz: float) -> np.ndarray:
    """Zero-phase low-pass of axis-angle tracks (T, J, 3) or (T, 3) on sign-continuous quaternions."""
    squeeze = aa.ndim == 2
    if squeeze:
        aa = aa[:, None]
    q = make_quat_continuous(aa_to_quat(aa))
    q = lowpass_zero_phase(q, fps, cutoff_hz)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12
    out = quat_to_aa(q).astype(np.float32)
    return out[:, 0] if squeeze else out
