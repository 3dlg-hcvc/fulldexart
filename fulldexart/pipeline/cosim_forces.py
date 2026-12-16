"""Digit forces and part state of the deformable hand simulation, as the prediction gives them.

The hand-part co-simulation records, per simulated frame, the normal load each digit of the simulated hand presses on the part with
(report.json rows: groups.<digit>.normal_n, N; a digit is the set of MANO vertices whose largest skin weight is one of its joints)
and the part's simulated joint value (follow.npz theta_deg: degrees for revolute joints, millimetres for prismatic ones). The
report's joint_frame is the simulated part's joint: kind, axis_dir, axis_point and the start value q0.
"""
import numpy as np

DIGITS = ("thumb", "index", "middle", "ring", "little")    # the prediction's finger_force columns
AXIS_COS_MIN = 0.99         # the simulated joint axis and the evaluated joint axis are parallel or antiparallel


def simulated_value(follow, joint_frame):
    """the part's simulated joint value per simulated frame: rad (revolute) or m (prismatic)."""
    th = np.asarray(follow["theta_deg"], float)
    return np.radians(th) if joint_frame["kind"] == "revolute" else th / 1000.0


def digit_forces(follow, report, n_frames):
    """finger_force (n_frames, 5) N of the simulated hand: the digit's normal load on the part on the simulated frames, 0 elsewhere
    and where the digit does not touch."""
    rows = {int(r["frame"]): r for r in report["frames"]}
    out = np.zeros((n_frames, 5))
    for f in np.asarray(follow["frames"], np.int64):
        if not 0 <= f < n_frames:
            continue
        groups = rows.get(int(f), {}).get("groups") or {}
        for c, g in enumerate(DIGITS):
            v = float((groups.get(g) or {}).get("normal_n") or 0.0)
            if v > 0:
                out[f, c] = v
    if not np.isfinite(out).all() or (out < 0).any():
        raise ValueError("digit forces must be finite and non-negative")
    return out


def part_state(follow, joint_frame, axis, n_frames):
    """part_state (n_frames,): the simulated joint value relative to the simulation's start value, signed onto the evaluated joint
    `axis`; 0 before the first simulated frame (the part has not moved), the last simulated value after the last simulated frame
    (the motion holds the part there)."""
    th = simulated_value(follow, joint_frame) - float(joint_frame["q0"])
    fr = np.asarray(follow["frames"], np.int64)
    ev = np.asarray(axis, float)
    sim = np.asarray(joint_frame["axis_dir"], float)
    c = float(ev @ sim / (np.linalg.norm(ev) * np.linalg.norm(sim)))
    if abs(c) < AXIS_COS_MIN:
        raise ValueError(f"the simulated joint axis and the evaluated joint axis are {np.degrees(np.arccos(min(abs(c), 1.0))):.1f} deg apart")
    sgn = 1.0 if c > 0 else -1.0
    f_ = np.arange(n_frames, dtype=np.float64)
    q = sgn * np.interp(f_, fr.astype(np.float64), th, left=0.0, right=float(th[-1]))
    q[f_ < fr[0]] = 0.0
    return q
