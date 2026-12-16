"""Exact signed distance to a triangle mesh: brute-force point-triangle distance (Ericson, Real-Time Collision Detection 5.1.5)
and the generalized winding number for the sign, for every query point."""
import numpy as np


def _closest_d2(p, a, b, c):
    """Squared distance from points p to triangles (a, b, c) (broadcast torch tensors)."""
    import torch
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    eps = 1e-30
    den = 1.0 / (va + vb + vc + eps)
    q = a + ab * (vb * den)[..., None] + ac * (vc * den)[..., None]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    q = torch.where(m[..., None], b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6) + eps))[..., None], q)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    q = torch.where(m[..., None], a + ac * (d2 / (d2 - d6 + eps))[..., None], q)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    q = torch.where(m[..., None], a + ab * (d1 / (d1 - d3 + eps))[..., None], q)
    q = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c.expand_as(q), q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b.expand_as(q), q)
    q = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a.expand_as(q), q)
    return ((p - q) ** 2).sum(-1)


class MeshDistance:
    """A triangle mesh (float64) queried for exact signed distances."""

    def __init__(self, v, f, device):
        import torch
        v, f = np.asarray(v, np.float64), np.asarray(f, np.int64)
        self.device = device
        self.tri = torch.tensor(v[f], dtype=torch.float64, device=device)
        self.lo, self.hi = v.min(0), v.max(0)
        self.name = None

    def sdist(self, P, far=0.1, inside_out=None):
        """Signed distance (m, negative inside) of points P; points farther than `far` from the bounding box get +inf.
        inside_out: an optional bool array that receives the winding-number inside flags."""
        import torch
        P = np.asarray(P, np.float64)
        s = np.full(len(P), np.inf)
        near = np.all((P >= self.lo - far) & (P <= self.hi + far), 1)
        if not near.any():
            return s
        Q = torch.tensor(P[near], dtype=torch.float64, device=self.device)
        m = len(self.tri)
        best = torch.full((len(Q),), float('inf'), dtype=torch.float64, device=self.device)
        wind = torch.zeros(len(Q), dtype=torch.float64, device=self.device)
        fstep = min(m, 100_000)
        for f0 in range(0, m, fstep):
            T = self.tri[f0:f0 + fstep]
            step = max(1, 4_000_000 // len(T))          # about 1 GB of pairs per chunk
            for lo in range(0, len(Q), step):
                q = Q[lo:lo + step]
                best[lo:lo + step] = torch.minimum(best[lo:lo + step], _closest_d2(q[:, None], T[None, :, 0], T[None, :, 1], T[None, :, 2]).min(1).values)
                a, b, c = T[None, :, 0] - q[:, None], T[None, :, 1] - q[:, None], T[None, :, 2] - q[:, None]
                la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
                det = (a * torch.cross(b, c, dim=-1)).sum(-1)
                den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
                wind[lo:lo + step] += (2 * torch.atan2(det, den)).sum(1) / (4 * np.pi)
        d = best.sqrt().cpu().numpy()
        ins = np.abs(wind.cpu().numpy()) > 0.5
        s[near] = np.where(ins, -d, d)
        if inside_out is not None:
            inside_out[near] = ins
        return s
