"""Geometry helpers of the grasp validation."""
import numpy as np


def gwn(points, V, F, device='cpu'):
    """Generalized winding number of points with respect to the triangle mesh (V, F) (Jacobson et al. 2013, solid angles);
    float64 on the CPU, float32 in larger chunks on a GPU."""
    import torch
    dt = torch.float64 if str(device) == 'cpu' else torch.float32
    P = torch.as_tensor(np.asarray(points), dtype=dt, device=device)
    T = torch.as_tensor(np.asarray(V)[np.asarray(F)], dtype=dt, device=device)   # (f, 3, 3)
    out = torch.zeros(len(P), dtype=dt, device=device)
    step = 256 if str(device) == 'cpu' else 2048
    for s in range(0, len(P), step):
        a = T[None, :, 0] - P[s:s + step, None]; b = T[None, :, 1] - P[s:s + step, None]; c = T[None, :, 2] - P[s:s + step, None]
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out[s:s + step] = (2 * torch.atan2(num, den)).sum(-1) / (4 * np.pi)
    return out.cpu().numpy().astype(float)
