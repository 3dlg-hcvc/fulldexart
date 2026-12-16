"""The grasped part as one consistent surface.

Object files may hold every triangle of a part twice, once per winding. Then half the normals point into the part, no two faces are
neighbours, and nothing opposes a contact. repair_part welds coincident vertices, drops degenerate faces and keeps one copy of a
repeated triangle: the one whose normal leaves the object (its distance field, 1 mm off the face), or the first where the field
cannot tell, as on a thin open shell. Triangles listed once keep their winding.
"""

import numpy as np


def enabled() -> bool:
    """Whether parts are repaired (always)."""
    return True


def _same_winding(a, b):
    """Per row: whether triangle b is triangle a with the same winding."""
    same = np.zeros(len(a), bool)
    for r in range(3):
        same |= np.all(np.roll(a, r, axis=1) == b, axis=1)
    return same


def repair_part(vertices, faces, field=None, device="cpu", weld_m=1e-06, probe_m=0.001, min_sd_gap=0.0005):
    """(vertices, faces, info). ``field``: the object's signed distance (object_collision.SceneCollision, negative inside); without it
    a repeated triangle keeps its first copy.
    """
    V = np.asarray(vertices, np.float64)
    F = np.asarray(faces, np.int64)
    info = dict(faces_in=int(len(F)), vertices_in=int(len(V)))
    if not len(F):
        return (V, F, dict(info, changed=False))
    (_, first, inv) = np.unique(np.round(V / weld_m).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    Vw = V[first]
    Fw = inv.reshape(-1)[F]
    keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    degenerate = int((~keep).sum())
    Fw = Fw[keep]
    (_, group, counts) = np.unique(np.sort(Fw, 1), axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    duplicates = int(len(Fw) - len(counts))
    score = np.zeros(len(Fw))
    dup = np.flatnonzero(counts[group] > 1)
    if field is not None and len(dup):
        import torch

        tri = Vw[Fw[dup]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        c = tri.mean(1)
        with torch.no_grad():
            front = (
                field.signed_distance(torch.tensor(c + probe_m * n, dtype=torch.float32, device=device)).reshape(-1).cpu().numpy()
            )
            back = (
                field.signed_distance(torch.tensor(c - probe_m * n, dtype=torch.float32, device=device)).reshape(-1).cpu().numpy()
            )
        vote = front - back
        score[dup] = np.where(np.abs(vote) > min_sd_gap, vote, 0.0)
    idx = np.arange(len(Fw))
    order = np.lexsort((idx, -score, group))
    lead = np.r_[True, group[order][1:] != group[order][:-1]]
    (g_lead, c_lead) = (group[order][lead], order[lead])
    first_by_group = np.unique(group, return_index=True)[1]
    flipped = int((~_same_winding(Fw[first_by_group[g_lead]], Fw[c_lead])).sum())
    Fout = Fw[np.sort(c_lead)].copy()
    info.update(
        faces_out=int(len(Fout)),
        vertices_out=int(len(Vw)),
        welded=int(len(V) - len(Vw)),
        degenerate=degenerate,
        duplicates=duplicates,
        flipped=flipped,
        changed=bool(len(V) != len(Vw) or degenerate or duplicates),
    )
    return (Vw, Fout, info)
