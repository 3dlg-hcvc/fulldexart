"""Scores of a simulated part motion against the ground truth (paper Sec. 5.1, supplement "Trajectory Error").

Joint states are relative to the clip's start state (rad for revolute joints, m for prismatic ones).
  success      the final simulated state is within `tolerance` (10 %) of the ground-truth motion range of the ground truth's final
               state: |q_sim[-1] - q_gt[-1]| <= 0.1 |q_ext - q_1|, q_ext the ground-truth state furthest from the start.
  TE           trajectory error: mean over all frames of the clip of |q_sim(t) - q_gt(t)| / |q_ext - q_1|. For a motion with its own
               timing, its part motion's onset (first frame 2 % of the range from the start) is aligned with the ground truth's; the
               simulated state is held at its first / last value outside its own frames.
  hand on part the share of the moving frames with a simulated hand within 1.5 cm of the simulated part (0 inside).
Numpy only at import (end_state_metrics runs inside the SuperDex environment).
"""
import numpy as np


def extent(q):
    """the motion range: the state furthest from the start, minus the start (signed)."""
    q = np.asarray(q, float)
    return float(q[np.argmax(np.abs(q - q[0]))] - q[0])


def end_state_metrics(q_sim, q_gt, revolute, tolerance=0.1):
    """final state error (deg / cm), ground-truth range (deg / cm, signed), progress (final state as a fraction of the range),
    end error as a fraction of the range, success."""
    q_sim, q_gt = np.asarray(q_sim, float), np.asarray(q_gt, float)
    u = np.degrees if revolute else (lambda x: np.asarray(x) * 100)
    goal = q_gt[np.argmax(np.abs(q_gt))]
    ok = abs(goal) > 1e-6
    progress = q_sim[-1] / goal if ok else np.nan
    end_err = abs(q_sim[-1] - q_gt[-1]) / abs(goal) if ok else np.nan
    return dict(final_err=float(u(abs(q_sim[-1] - q_gt[-1]))), gt_extent=float(u(goal)), progress=float(progress), end_err_frac=float(end_err),
                success=bool(ok and end_err <= tolerance), unit="deg" if revolute else "cm")


def onset(q, threshold):
    """the first frame at which q has left its start by `threshold`, or None."""
    q = np.asarray(q, float)
    i = np.flatnonzero(np.abs(q - q[0]) >= threshold)
    return int(i[0]) if len(i) else None


def moving_frames(q, frac=0.02):
    """the frames a part motion is under way: more than frac of its range away from both its start and its end state."""
    q = np.asarray(q, float)
    ext = q[np.argmax(np.abs(q - q[0]))] - q[0]
    if abs(ext) < 1e-9:
        return np.zeros(len(q), bool)
    return (np.abs(q - q[0]) >= frac * abs(ext)) & (np.abs(q - q[-1]) >= frac * abs(ext))


def trajectory_error(q_sim, q_gt, own_part_motion=None, onset_fraction=0.02):
    """TE (fraction of the ground-truth range; None for a zero range). own_part_motion: the method's own part motion (its own
    timing), whose onset is aligned with the ground truth's."""
    qs, qg = np.asarray(q_sim, float), np.asarray(q_gt, float)
    ext = abs(extent(qg))
    if ext <= 1e-6:
        return None
    if own_part_motion is None:
        if len(qs) != len(qg):
            return None
        idx = np.arange(len(qg))
    else:
        og = onset(qg, onset_fraction * ext)
        oo = onset(own_part_motion, onset_fraction * ext)
        if oo is None:
            oo = onset(qs, onset_fraction * ext)
        idx = np.clip(np.arange(len(qg)) - (og or 0) + (oo or 0), 0, len(qs) - 1)
    return float(np.mean(np.abs(qs[idx] - qg)) / ext)


def part_poses(axis, pivot, part_T0, q, revolute):
    """world poses (T, 4, 4) of the part at joint values q (relative to its start pose part_T0)."""
    q = np.asarray(q, float)
    from scipy.spatial.transform import Rotation
    M = np.tile(np.eye(4), (len(q), 1, 1))
    if revolute:
        R = Rotation.from_rotvec(np.asarray(axis, float)[None] * q[:, None]).as_matrix()
        M[:, :3, :3], M[:, :3, 3] = R, pivot - R @ pivot
    else:
        M[:, :3, 3] = np.asarray(axis, float)[None] * q[:, None]
    return M @ np.asarray(part_T0, float)


def hand_on_part(result, replay_input, moving, part_mesh, part_grid, near=0.015):
    """share of the moving frames (bool per simulated frame) with a simulated hand within `near` of the simulated part's
    surface; part_mesh (v, f) and part_grid (metrics.sdf.Grid) in the part's scan frame."""
    import open3d as o3d
    from .hand_rig import HandRig
    from ..metrics.kinematic import surface_scene
    z = replay_input
    n = len(result["q_sim"])
    poses = part_poses(z["axis"], z["pivot"], z["part_T0"], result["q_sim"], result["kind"] == "revolute")
    rigs = {}
    for side in result["sides"]:
        geo = {k[len(f"hand_{side}_"):]: z[k] for k in z.files if k.startswith(f"hand_{side}_") and not k.endswith("_targets")}
        rigs[side] = HandRig(geo)
    surf = surface_scene(*part_mesh)
    mv = np.zeros(n, bool)
    mv[:min(n, len(moving))] = np.asarray(moving, bool)[:n]
    dist = []
    for t in np.flatnonzero(mv):
        hv = np.concatenate([rigs[s].vertices(np.asarray(result["hand_q_sim"][s][t], float)) for s in result["sides"]])
        if part_grid.min_depth(poses[t], hv)[0] > 0:
            dist.append(0.0)
            continue
        Ti = np.linalg.inv(poses[t])
        local = (hv @ Ti[:3, :3].T + Ti[:3, 3]).astype(np.float32)
        dist.append(float(surf.compute_distance(o3d.core.Tensor(local)).numpy().min()))
    dist = np.asarray(dist)
    return dict(moving_frames=int(mv.sum()), hand_on_part=float((dist < near).mean()) if len(dist) else None,
                hand_part_dist_mm=1000 * float(dist.mean()) if len(dist) else None)
