"""Signed distance fields of the moving part and of the fixed parts of the object, as the contact law reads them."""

import numpy as np
import torch

from fulldexart.hand_simulation.deformable_hand import obstacles


class _FieldMin:
    """The part's field as the contact law reads it: the fine grid around the grasp combined with a coarser grid of
    the whole moving part. Inside the fine grid's box the smaller of the two, the coarse one biased outward by `bias` so that the
    fine surface wins where both cover it; outside the box the coarse one."""

    def __init__(self, fine, far, bias=0.0005):
        self.fine = obstacles.GridSDF(np.asarray(fine[0], float), float(fine[1]), np.asarray(fine[2], float))
        self.far = obstacles.GridSDF(np.asarray(far[0], float), float(far[1]), np.asarray(far[2], float))
        self.bias = float(bias)
        self.lo = self.fine.origin + self.fine.spacing
        self.hi = self.fine.origin + self.fine.spacing * (np.array(self.fine.values.shape) - 2)

    def query(self, x):
        x = np.asarray(x, float)
        d, g = self.far.query(x)
        d = d + self.bias
        inb = ((x >= self.lo) & (x <= self.hi)).all(1)
        if inb.any():
            d1, g1 = self.fine.query(x[inb])
            use = d1 < d[inb]
            idx = np.flatnonzero(inb)[use]
            d, g = (d.copy(), g.copy())
            d[idx], g[idx] = (d1[use], g1[use])
        return (d, g)

    def distance_t(self, x):
        return self.query_t(x, distance_only=True)[0]

    def query_t(self, x, *, distance_only=False):
        d, g = self.far.query_t(x, distance_only=distance_only)
        d = d + self.bias
        key = (x.device, x.dtype)
        if getattr(self, '_tc', (None,))[0] != key:
            self._tc = (
                key,
                torch.as_tensor(self.lo, dtype=x.dtype, device=x.device),
                torch.as_tensor(self.hi, dtype=x.dtype, device=x.device),
            )
        lo, hi = (self._tc[1], self._tc[2])
        d1, g1 = self.fine.query_t(x, distance_only=distance_only)
        use = ((x >= lo) & (x <= hi)).all(1) & (d1 < d)
        return (torch.where(use, d1, d), None if distance_only else torch.where(use[:, None], g1, g))


class _FixedBody:
    """The field of the fixed parts near the release: their signed distance grid, far outside its box."""

    def __init__(self, z):
        self.g = obstacles.GridSDF(
            np.asarray(z['grid_origin'], float), float(z['grid_spacing']), np.asarray(z['grid_values'], float)
        )
        self.lo = self.g.origin + self.g.spacing
        self.hi = self.g.origin + self.g.spacing * (np.array(self.g.values.shape) - 2)

    def query(self, x):
        x = np.asarray(x, float)
        d, g = self.g.query(x)
        return (np.where(((x >= self.lo) & (x <= self.hi)).all(1), d, 1.0), g)

    def query_t(self, x):
        d, g = self.g.query_t(x)
        key = (x.device, x.dtype)
        if getattr(self, '_tc', (None,))[0] != key:
            self._tc = (
                key,
                torch.as_tensor(self.lo, dtype=x.dtype, device=x.device),
                torch.as_tensor(self.hi, dtype=x.dtype, device=x.device),
            )
        return (torch.where(((x >= self._tc[1]) & (x <= self._tc[2])).all(1), d, torch.ones_like(d)), g)


class _HoldApproach:
    """During the approach of a part that is held still: the part's field with the fixed body added."""

    def __init__(self, part):
        self.part, self.fixed = (part, part.fixed)
        self.fine, self.far = (part.fine, part.fixed.g)

    def query(self, x):
        d, g = self.part.query(x)
        df, gf = self.fixed.query(x)
        use = df < d
        return (np.where(use, df, d), np.where(use[:, None], gf, g))

    def query_t(self, x):
        d, g = self.part.query_t(x)
        df, gf = self.fixed.query_t(x)
        use = df < d
        return (torch.where(use, df, d), torch.where(use[:, None], gf, g))


class _FieldHold(_FieldMin):
    """The part's field during the manipulation of a held part: the fixed body kept for the groups that drive it."""

    def __init__(self, fine, far, fixed, drive_groups, bias=0.0005):
        super().__init__(fine, far, bias)
        self.fixed = _FixedBody(fixed)
        self.drive_groups = tuple(drive_groups)


def _field_of(grid, grid_far=None, hold=None):
    """The part's field for the stepper: the fine grid alone, or combined with the whole-part grid, and the held body."""
    fine = (grid['grid_origin'], float(grid['grid_spacing']), grid['grid_values'])
    if hold is not None:
        far = fine if grid_far is None else (grid_far['grid_origin'], float(grid_far['grid_spacing']), grid_far['grid_values'])
        return _FieldHold(fine, far, hold['field'], hold['drive_groups'])
    if grid_far is None:
        return fine
    return _FieldMin(fine, (grid_far['grid_origin'], float(grid_far['grid_spacing']), grid_far['grid_values']))
