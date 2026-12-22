"""Geometry helpers of the grasp validation."""
import numpy as np


def gwn(points, V, F, device='cpu'):
    """Generalized winding number of points with respect to the triangle mesh (V, F) (Jacobson et al. 2013, solid angles);
    float64 on the CPU, float32 in larger chunks on a GPU."""
    import torch
    dt = torch.float64 if str(device) == 'cpu' else torch.float32
    P = torch.as_tensor(np.asarray(points), dtype=dt, device=device)
    T = torch.as_tensor(np.asarray(V)[np.asarray(F)], dtype=dt, device=device)   # (f, 3, 3)
    from fulldexart.grasp_synthesis.winding import winding_batch
    return winding_batch(P, T, 256 if str(device) == 'cpu' else 2048).cpu().numpy().astype(float)
