"""Pad coverage: how much of a fingertip pad's footprint has the part under it.

The flat seat of a pad (placement.patch_support) is the share of a disk footprint (radius 7 mm) the surface fills
within 1 mm of the pad's plane, facing within 30 deg. Coverage is the share of the same footprint under which the part is
there for a fingertip at all: curving away by at most the pulp's give (CONFORM_MM: a rounded bar, a knob's body), not cut
off by an edge (a fin's end, a plate's rim). The footprint is sampled on rings in the pad's plane; a sample is covered when
the nearest surface point lies under it (within TANGENT_MM of straight below), between PLANE_MM above and CONFORM_MM below
the pad's plane, facing the pad (within FACE_DEG). Flat faces read 1, as the flat seat does; rounded bars read about 1; an
overhang reads the share actually over the part.

The affordance field's contact support (affordance_field.proposal_field) combines both by the friction share rho of the
task: support = coverage ** (1 - rho) x flat ** rho. What friction holds needs the flat seat; what the pads push needs the
part under them.
"""
import numpy as np
from scipy.spatial import cKDTree

RADIUS = 0.007          # the flat seat's footprint (placement.patch_support; about 1.5 cm^2)
CONFORM_MM = 3.0        # how far the surface may curve away under the pad: a fingertip pulp's give
PLANE_MM = 1.0          # ... and stand above the pad's plane (patch_support's tolerance)
TANGENT_MM = 1.5        # the surface found must be under the sample, not beside it (an edge)
FACE_DEG = 60.          # the surface there faces the pad's way
PITCH_MM = 0.3          # the surface is resampled this densely (the fine surface's own samples gather at edges and sit
                        # millimetres apart inside flat faces)
MAX_SAMPLES = 2_000_000
RINGS = ((0., 1), (1. / 3, 6), (2. / 3, 10), (1., 14))   # (radius share, samples): about uniform over the disk


def dense_surface(V, F, N, pitch=PITCH_MM / 1000., seed=0):
    """The surface (V, F) resampled about `pitch` apart (area-weighted random points), each with the barycentric blend of
    its triangle's vertex normals N (oriented as N)."""
    V = np.asarray(V, float); F = np.asarray(F, np.int64); N = np.asarray(N, float)
    T = V[F]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    n_s = int(min(MAX_SAMPLES, max(1000, area.sum() / pitch ** 2)))
    rng = np.random.default_rng(seed)
    f = rng.choice(len(F), size=n_s, p=area / area.sum())
    r1, r2 = rng.random(n_s), rng.random(n_s)
    s1 = np.sqrt(r1)
    b = np.stack([1. - s1, s1 * (1. - r2), s1 * r2], 1)
    X = (T[f] * b[:, :, None]).sum(1)
    Nn = (N[F[f]] * b[:, :, None]).sum(1)
    keep = np.linalg.norm(Nn, axis=1) > 1e-9                # vertex normals cancelling (or missing): no direction
    return X[keep], Nn[keep] / np.linalg.norm(Nn[keep], axis=1, keepdims=True)


def pad_coverage(V, N, F=None, radius=RADIUS, idx=None):
    """Per surface vertex (or those in idx): the covered share of a pad footprint centred there, in [0, 1]. With the faces
    F the surface is resampled densely first (dense_surface); without, its own vertices are the samples."""
    V = np.asarray(V, float); N = np.asarray(N, float)
    ln = np.linalg.norm(N, axis=1)
    N = np.where(ln[:, None] > 1e-9, N / np.maximum(ln, 1e-12)[:, None], [[0., 0., 1.]])
    idx = np.arange(len(V)) if idx is None else np.asarray(idx, int)
    X, n = V[idx], N[idx]
    no_normal = ln[idx] <= 1e-9                           # a degenerate sample: no pad seats there
    if F is not None:
        V, N = dense_surface(V, F, N)
    alt = np.where(np.abs(n[:, :1]) < 0.9, [[1., 0, 0]], [[0., 1, 0]])
    e1 = np.cross(n, alt); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(n, e1)
    offs, wts = [], []
    for rs, k in RINGS:                                   # ring samples weighted by the annulus each stands for
        th = np.linspace(0., 2 * np.pi, k, endpoint=False) + (0.5 * np.pi / k if k > 1 else 0.)
        offs += [(rs * np.cos(t), rs * np.sin(t)) for t in th]
        wts += [rs if rs > 0 else 1. / 6] * k
    offs = np.asarray(offs) * radius; wts = np.asarray(wts) / np.sum(wts)
    tree = cKDTree(V)
    pitch = float(np.median(tree.query(V[:: max(1, len(V) // 4000)], k=2)[0][:, 1]))
    tang_max = max(TANGENT_MM / 1000., 1.2 * pitch)       # a coarse surface's samples sit up to a pitch apart
    cos_face = np.cos(np.radians(FACE_DEG))
    cov = np.zeros(len(X))
    for (u, v), wt in zip(offs, wts):
        S = X + u * e1 + v * e2
        _, j = tree.query(S)
        D = V[j] - S
        h = (D * n).sum(1)                                # + above the pad's plane, - below it
        tang = np.linalg.norm(D - h[:, None] * n, axis=1)
        ok = (h <= PLANE_MM / 1000.) & (h >= -CONFORM_MM / 1000.) & (tang <= tang_max) & ((N[j] * n).sum(1) >= cos_face)
        cov += wt * ok
    return np.where(no_normal, 0., np.clip(cov, 0., 1.))
