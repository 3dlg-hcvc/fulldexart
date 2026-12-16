"""Pad contact: does each annotated finger pad touch the part, and does it face it?

A pad is the annotated contact triangles of one finger (contact_regions of the grasp template). It is in contact when its nearest
point (15 samples per triangle, corners included) is within NEAR_MM of the part, and it faces the part there: the angle between
the pad's outward normal and the part's inward normal is at most FACING_DEG, over the part's faces within 1 mm (at an edge,
either side counts). The part's faces are oriented by the gradient of its signed distance over +-0.75 mm; the direction to the
nearest point would flip when the pad lies on the surface.
"""

import numpy as np

NEAR_MM = 1.5
FACING_DEG = 60.0
FINGER_OF_REGION = {r: (0 if r <= 2 else 1 + (r - 3) // 3) if r <= 14 else 5 for r in range(17)}
_BARY = np.array([(i / 4, j / 4, 1 - i / 4 - j / 4) for i in range(5) for j in range(5 - i)])
_PROBES = (
    np.concatenate(
        [np.eye(3), -np.eye(3), np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 1.7320508075688772]
    )
    * 0.001
)
_AXES = np.concatenate([np.eye(3), -np.eye(3)]) * 0.00075


def measure(V, F, contact_faces, part, signed_distance=None, regions=None):
    """The worst pad's distance (pad_near_mm) and facing angle (pad_facing_deg), and every pad's values (pads).

    V (n, 3) and F (k, 3): the hand mesh (m); contact_faces: the annotated face ids; part: trimesh.Trimesh. ``signed_distance``:
    points (m, 3) -> metres, negative inside, to orient the part's faces (None: their stored normals); ``regions``: the hand region
    of each vertex (None: hand_regions.region_of_vertex()).
    """
    import trimesh

    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    cf = np.asarray(contact_faces, np.int64).reshape(-1)
    if not len(cf):
        return dict(pad_near_mm=float("nan"), pad_facing_deg=float("nan"), pads=[])
    if regions is None:
        from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR

        regions = HR.region_of_vertex()
    reg = np.asarray(regions)
    T = V[F]
    c0 = V.mean(0)
    vol = np.einsum("ij,ij->i", T[:, 0] - c0, np.cross(T[:, 1] - c0, T[:, 2] - c0)).sum()
    sgn = 1.0 if vol >= 0 else -1.0
    fin = np.array([np.bincount([FINGER_OF_REGION.get(int(reg[v]), 5) for v in F[f]]).argmax() for f in cf])
    pads = []
    for g in sorted(set(fin.tolist())):
        fs = cf[fin == g]
        S = np.concatenate([_BARY @ V[F[f]] for f in fs])
        N = np.repeat(
            np.array([sgn * np.cross(V[F[f]][1] - V[F[f]][0], V[F[f]][2] - V[F[f]][0]) for f in fs]), len(_BARY), axis=0
        )
        (cp, dist, tid) = trimesh.proximity.closest_point(part, S)
        k = int(np.argmin(dist))
        (n, c) = (N[k] / np.linalg.norm(N[k]), cp[k])
        (_, _, near) = trimesh.proximity.closest_point(part, c[None] + _PROBES)
        fn = part.face_normals[np.unique(np.r_[near, tid[k]])]
        if signed_distance is not None:
            f_ = np.asarray(signed_distance(c[None] + _AXES), float).reshape(-1)
            fn = fn * np.sign(fn @ (f_[:3] - f_[3:]))[:, None]
        cosang = float((fn @ -n).max())
        pads.append(
            dict(
                finger=int(g),
                near_mm=round(float(dist[k]) * 1000, 3),
                facing_deg=round(float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))), 1),
            )
        )
    return dict(pad_near_mm=max((p["near_mm"] for p in pads)), pad_facing_deg=max((p["facing_deg"] for p in pads)), pads=pads)


def _get(m, key):
    v = m.get(key, m.get(f"pad_contact_{key[4:]}") if key.startswith("pad_") else None)
    return float("nan") if v is None else float(v)


def ok(m, facing_deg=None):
    """Whether both conditions hold, on measure()'s output or on a fit's metrics (pad_contact_near_mm, pad_contact_facing_deg)."""
    (near, facing) = (_get(m, "pad_near_mm"), _get(m, "pad_facing_deg"))
    return bool(near <= NEAR_MM and facing <= (FACING_DEG if facing_deg is None else facing_deg))


def torch_field(field, device):
    """The signed distance of an object_collision.SceneCollision as the callable measure() takes."""
    import torch

    def sd(P):
        with torch.no_grad():
            return (
                field.signed_distance(torch.tensor(np.asarray(P), dtype=torch.float32, device=device)).reshape(-1).cpu().numpy()
            )

    return sd
