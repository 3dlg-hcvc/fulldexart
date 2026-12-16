"""The articulation of a ParaHome part: its 1-DoF joint fitted to the tracked poses, and its pose at a joint value."""
import numpy as np
from scipy.spatial.transform import Rotation

from . import dataset


def fit_joint(seq, part):
    """the part's joint in its object's base frame, fitted to every third tracked frame of the recording: axis, pivot, scale
    (joint units to metres for prismatic joints, 1 for revolute ones), the reference pose `ref` (base -> part) at joint value
    `q_ref` (the frame nearest the median joint value)."""
    kind = dataset.kind(part)
    obj = part.rsplit("_", 1)[0]
    ot = dataset.object_poses(seq)
    js = dataset.joint_states(seq)[part]
    fr = [f for f in sorted(js) if f in ot][::3]
    rel = np.array([np.linalg.inv(np.asarray(ot[f][f"{obj}_base"])) @ np.asarray(ot[f][part]) for f in fr])
    q = np.array([js[f] for f in fr], float)
    ref = int(np.argmin(np.abs(q - np.median(q))))
    dq = q - q[ref]
    use = np.abs(dq) > (0.1 if kind == "revolute" else 0.02)
    if kind == "revolute":
        rv = np.array([Rotation.from_matrix(r[:3, :3] @ rel[ref, :3, :3].T).as_rotvec() for r in rel[use]])
        axis = (rv / dq[use, None]).mean(0)
        axis /= np.linalg.norm(axis)
        # pivot: the part-local point that stays put, (R_t - R_ref) p = t_ref - t_t
        M = np.concatenate([r[:3, :3] - rel[ref, :3, :3] for r in rel[use]])
        b = np.concatenate([rel[ref, :3, 3] - r[:3, 3] for r in rel[use]])
        p_local = np.linalg.lstsq(M, b, rcond=None)[0]
        pivot = rel[ref, :3, :3] @ p_local + rel[ref, :3, 3]
        scale = 1.0
    else:
        axis = np.linalg.lstsq(dq[use, None], np.array([r[:3, 3] - rel[ref, :3, 3] for r in rel[use]]), rcond=None)[0][0]
        scale = float(np.linalg.norm(axis))
        axis /= scale
        pivot = rel[ref, :3, 3].copy()
    return dict(kind=kind, axis=axis, pivot=pivot, scale=scale, ref=rel[ref], q_ref=float(q[ref]))


def part_poses(joint, base_T, q):
    """world poses of the part at ParaHome joint values q, on the fitted joint of an object whose base is at base_T."""
    out = []
    for qi in q:
        d = qi - joint["q_ref"]
        T = joint["ref"].copy()
        if joint["kind"] == "revolute":
            R = Rotation.from_rotvec(joint["axis"] * d).as_matrix()
            T[:3, :3] = R @ joint["ref"][:3, :3]
            T[:3, 3] = R @ (joint["ref"][:3, 3] - joint["pivot"]) + joint["pivot"]
        else:
            T[:3, 3] = joint["ref"][:3, 3] + joint["axis"] * d * joint["scale"]
        out.append(base_T @ T)
    return out


def closed_limit(seq, part, sign):
    """the closed end of the part's joint in its recording: its most-closed joint value, and on which side of the range it
    lies (the simulation's joint limit on that side)."""
    v = np.array(list(dataset.joint_states(seq)[part].values()), float)
    return {"q": float(v.min() if sign > 0 else v.max()), "side": "lo" if sign > 0 else "hi"}
