"""Range of motion and comfort bands of the wrist.

The local wrist rotation (hand relative to forearm, axis-angle) is split into twist about the forearm axis, deviation and
flexion (swing about the two axes perpendicular to it); left and right signs mirror. Bands are in degrees per component:
ROM is the 0.1 / 99.9 percentile range over the motion prior's training corpus (the hard limit), COMFORT the 2.5 / 97.5
percentile range over its low reaches (arm extended and raised, wrist below the pelvis), with the 97.5 percentile of the
total angle. Every term is differentiable and functional (usable under torch.func.jacfwd and vmap).
"""

import math
import torch

ROM = {"left": ((-79.8, 58.8), (-47.2, 84.3), (-50.3, 53.1)), "right": ((-77.4, 72.5), (-90.3, 53.8), (-48.5, 52.1))}
ROM_TOTAL = {"left": 94.0, "right": 98.0}
COMFORT = {
    "left": ((-58.3, 19.2), (-18.8, 48.0), (-23.8, 27.6)),
    "right": ((-24.3, 67.0), (-51.5, 22.8), (-26.9, 25.1)),
}
COMFORT_TOTAL = {"left": 67.0, "right": 73.7}


def components(rv, side, axes):
    """Local wrist rotation vectors (..., 3) -> twist, deviation, flexion and the total angle (radians, each
    (...)). axes[side]: (3, 3), rows = the forearm axis and the two swing axes of the rest pose."""
    ax = axes[side].to(rv.device, rv.dtype)
    th = rv.norm(dim=-1, keepdim=True)
    k = rv / th.clamp_min(1e-08)
    q = torch.cat([k * torch.sin(th / 2), torch.cos(th / 2)], -1)
    p = (q[..., :3] * ax[0]).sum(-1)
    tw = 2 * torch.atan2(p, q[..., 3])
    tw = torch.atan2(torch.sin(tw), torch.cos(tw))
    qt = torch.cat([p[..., None] * ax[0], q[..., 3:4]], -1)
    qt = qt / qt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    (x1, y1, z1, w1) = q.unbind(-1)
    (x2, y2, z2, w2) = (-qt[..., 0], -qt[..., 1], -qt[..., 2], qt[..., 3])
    sq = torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        -1,
    )
    sq = sq * torch.where(sq[..., 3:4] < 0, -1.0, 1.0)
    vn = sq[..., :3].norm(dim=-1, keepdim=True)
    sw = sq[..., :3] / vn.clamp_min(1e-08) * (2 * torch.atan2(vn, sq[..., 3:4]))
    total = th[..., 0]
    return (tw, (sw * ax[1]).sum(-1), (sw * ax[2]).sum(-1), total)


def band_excess(rv, side, axes, band, total_max=None):
    """Radians outside a band ((twist lo, hi), (deviation lo, hi), (flexion lo, hi)) in degrees, summed
    over the components, plus the total angle beyond total_max (degrees) when given. (...)."""
    (tw, dv, fx, tot) = components(rv, side, axes)
    exc = torch.zeros_like(tw)
    for v, (lo, hi) in zip((tw, dv, fx), band):
        exc = exc + (math.radians(lo) - v).clamp_min(0) + (v - math.radians(hi)).clamp_min(0)
    if total_max is not None:
        exc = exc + (tot - math.radians(total_max)).clamp_min(0)
    return exc


def rom_excess(rv, side, axes):
    """Radians outside the range of motion."""
    return band_excess(rv, side, axes, ROM[side])


def comfort_excess(rv, side, axes):
    """Radians outside the comfort band, the total angle included."""
    return band_excess(rv, side, axes, COMFORT[side], COMFORT_TOTAL[side])
