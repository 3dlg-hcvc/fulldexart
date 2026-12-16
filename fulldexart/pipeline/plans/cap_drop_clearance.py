"""Clearance of the closing hand's drop to its rest, with a margin.

The hand the drop test moves (the closure grasp's hand carried rigidly along the path) is not exactly the hand that is generated and
simulated: the bottle rides the holding hand, the arm reaches its wrist targets to a centimetre or two and the fingers settle on the
closure. The test is therefore made on the tested hand dilated by a margin m: every tested point is a ball of radius m, and the bound
stays "no penetration". For the column solids of the room (per cell of the pitch grid a box [ymin, ymax]) this is an exact distance
query; for the body a distance query on its surface (dense samples of the standing body's triangles, the samples' covering radius
taken off, so a point is never read as clear where the true distance is under m).
"""
import numpy as np
from scipy.spatial import cKDTree

from fulldexart.scene.object_collision import _triangle_surface_samples


def _pad(c, n):
    """The solid's cell arrays padded by n free cells on every side (kept on the solid per n)."""
    k = ('_cdc_pad', int(n))
    cache = c.__dict__.setdefault('_cdc', {})
    if k not in cache:
        cache[k] = (np.pad(c.occ, n, constant_values=False), np.pad(np.asarray(c.ymin, np.float64), n, constant_values=0.), np.pad(np.asarray(c.ymax, np.float64), n, constant_values=0.))
    return cache[k]


def _offsets(r, pitch, reach):
    """Cell offsets (di, dk), |.| <= r, whose box can be within reach of a point of the centre cell."""
    d = np.arange(-r, r + 1)
    di, dk = np.meshgrid(d, d, indexing='ij')
    gap = np.hypot(np.maximum(np.abs(di) - 1, 0), np.maximum(np.abs(dk) - 1, 0)) * pitch
    m = gap < reach
    return di[m], dk[m]


def columns_distance(c, Xs, reach, chunk=4000):
    """(N,) distance (m) from the y-up points Xs to the column solid c (cell (i, k) is the box [lo_x + i p, lo_x + (i + 1) p] x
    [ymin, ymax] x [lo_z + k p, lo_z + (k + 1) p]), exact where it is under `reach`, inf elsewhere; 0 inside the solid."""
    Xs = np.asarray(Xs, np.float64).reshape(-1, 3)
    out = np.full(len(Xs), np.inf)
    p = float(c.pitch); nx, nz = c.occ.shape
    if not c.occ.any():
        return out
    y_lo, y_hi = float(c.ymin[c.occ].min()), float(c.ymax[c.occ].max())
    near = ((Xs[:, 0] > c.lo[0] - reach) & (Xs[:, 0] < c.lo[0] + nx * p + reach) & (Xs[:, 2] > c.lo[2] - reach) & (Xs[:, 2] < c.lo[2] + nz * p + reach)
            & (Xs[:, 1] > y_lo - reach) & (Xs[:, 1] < y_hi + reach))
    idx = np.flatnonzero(near)
    if not len(idx):
        return out
    r = int(np.ceil(reach / p)) + 1; n = 2 * r + 2
    OCC, YMIN, YMAX = _pad(c, n)
    di, dk = _offsets(r, p, reach)
    for i0 in range(0, len(idx), chunk):
        ii_ = idx[i0:i0 + chunk]; X = Xs[ii_]
        ci = np.floor((X[:, 0] - c.lo[0]) / p).astype(np.int64); ck = np.floor((X[:, 2] - c.lo[2]) / p).astype(np.int64)
        I = ci[:, None] + di[None, :]; K = ck[:, None] + dk[None, :]                     # (M, n_off) cell indices (unpadded)
        occ = OCC[I + n, K + n]
        x0 = c.lo[0] + I * p; z0 = c.lo[2] + K * p
        dx = np.maximum(np.maximum(x0 - X[:, 0:1], X[:, 0:1] - (x0 + p)), 0.)
        dz = np.maximum(np.maximum(z0 - X[:, 2:3], X[:, 2:3] - (z0 + p)), 0.)
        dy = np.maximum(np.maximum(YMIN[I + n, K + n] - X[:, 1:2], X[:, 1:2] - YMAX[I + n, K + n]), 0.)
        d2 = np.where(occ, dx * dx + dy * dy + dz * dz, np.inf).min(1)
        d = np.sqrt(d2)
        out[ii_] = np.where(d < reach, d, np.inf)
    return out


def dilated_depth(solids, Xs, m):
    """Depth (m, >= 0) of the points Xs (y up), each a ball of radius m, in the column solids: m - (distance to the nearest solid),
    and depth + m for a point inside one. 0 <=> every point is at least m from every solid."""
    Xs = np.asarray(Xs, np.float64).reshape(-1, 3)
    worst = 0.
    for s in solids:
        d = s.depth(Xs)
        dm = float(d.max()) if len(d) else 0.
        if dm > 0.:
            worst = max(worst, dm + float(m))
        if m > 0.:
            dist = columns_distance(s, Xs, float(m))
            f = np.isfinite(dist)
            if f.any():
                worst = max(worst, float(m) - float(dist[f].min()))
    return max(worst, 0.)


class BodySurface:
    """The standing body's surface (vertices V, triangles F of the parts kept) as dense samples for a distance query. Every surface
    point lies within `cover` of a sample (0.28 x pitch), so the surface is never nearer than (distance to the nearest sample) -
    cover: `within` reads 'nearer than m' from that lower bound."""

    def __init__(self, V, F, pitch=0.003):
        V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
        self.samples = _triangle_surface_samples(V[F], float(pitch))
        self.cover = float(pitch) * float(np.sqrt(0.25 ** 2 + 0.25 ** 2 / 4.))
        self.tree = cKDTree(self.samples)

    def distance(self, Xs, reach):
        """(N,) lower bound of the distance from the points to the surface (the true distance is within [this, this + cover]),
        inf beyond reach."""
        d, _ = self.tree.query(np.asarray(Xs, np.float64).reshape(-1, 3), distance_upper_bound=float(reach) + self.cover + 1e-9)
        return np.maximum(d - self.cover, 0.)

    def within(self, Xs, m):
        """True when a point may be nearer than m to the surface (never False when one is)."""
        return bool((self.distance(Xs, float(m)) < float(m)).any())
