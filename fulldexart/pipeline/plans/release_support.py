"""The support a held object is put back on and released over, as a height field, for the smooth IK's release term (body motion generation).

A held object is put back on a support (counter, table, vanity) and released; the hand then withdraws to the standing pose beside it. The
generator drops the arm toward its hanging pose while the hand is still over the top, and a room field alone cannot clear a cut through a
thin countertop (inside the slab its gradient points to the slab's underside). The rule: after the release the hand stays above the support
while it is over the support's footprint (dilated by margin_h): each hand vertex over the footprint keeps margin_v above the support's top
at that column. The support is the room furniture directly under the hand at the release: of the furniture solids whose column under the
release palm centre is below it, the one with the highest top. The penalty's direction is always up, so a hand over the edge is lifted over
it, never pushed back into the slab; vertices off the dilated footprint are free.
"""
import numpy as np


def support_columns(E, palm_c, pitch=0.01, margin_h=0.015, below_m=1.2):
    """palm_c: (3,) the release palm centre, solver frame (y up). -> dict(name, lo, pitch, top (nx, nz), mask (nx, nz), top_at_palm,
    palm_height) or None when no furniture column lies under the palm."""
    from scipy import ndimage
    from fulldexart.scene import scene_occupancy as SO
    c = np.asarray(palm_c, np.float64)
    lo, hi = c - np.array([1.0, below_m, 1.0]), c + np.array([1.0, 0.05, 1.0])
    best = None
    for s, kind in SO.room_solids(E, lo, hi, pitch):
        if kind != 'furniture':
            continue
        i, k = np.floor((c[[0, 2]] - s.lo[[0, 2]]) / s.pitch).astype(int)
        if not (0 <= i < s.occ.shape[0] and 0 <= k < s.occ.shape[1]) or not s.occ[i, k]:
            continue
        top = float(s.ymax[i, k])
        if top < c[1] and (best is None or top > best[1]):
            best = (s, top)
    if best is None:
        return None
    s, top = best
    r = int(np.ceil(margin_h / s.pitch))
    mask = ndimage.binary_dilation(s.occ, iterations=r) if r > 0 else s.occ.copy()
    _, (ii, kk) = ndimage.distance_transform_edt(~s.occ, return_indices=True)
    ytop = np.where(s.occ, s.ymax, s.ymax[ii, kk])                    # a dilated cell takes its nearest footprint column's top
    return dict(name=s.name, lo=np.asarray(s.lo, np.float64), pitch=float(s.pitch), top=ytop.astype(np.float32), mask=mask,
                top_at_palm=round(top, 4), palm_height=round(float(c[1]), 4), margin_h=float(margin_h))


def to_torch(sup, device):
    import torch
    return dict(sup, top_t=torch.as_tensor(sup['top'], device=device), mask_t=torch.as_tensor(sup['mask'], device=device),
                lo_t=torch.as_tensor(sup['lo'], dtype=torch.float32, device=device))


def below_top(V, sup_t, margin_v):
    """V (..., 3) torch, solver frame -> (...) m below (top + margin_v) for the vertices over the dilated footprint, 0 elsewhere
    (differentiable in y)."""
    import torch
    ij = torch.floor((V[..., [0, 2]] - sup_t['lo_t'][[0, 2]]) / sup_t['pitch']).long()
    nx, nz = sup_t['mask_t'].shape
    ok = (ij[..., 0] >= 0) & (ij[..., 0] < nx) & (ij[..., 1] >= 0) & (ij[..., 1] < nz)
    i_ = ij[..., 0].clamp(0, nx - 1); k_ = ij[..., 1].clamp(0, nz - 1)
    on = ok & sup_t['mask_t'][i_, k_]
    return torch.where(on, torch.relu(sup_t['top_t'][i_, k_] + margin_v - V[..., 1]), torch.zeros_like(V[..., 1]))
