"""plan_obs: a window's plan from the plan model (plan_model) as decoder conditions, so that the decoder follows the plan
exactly.
"""
from __future__ import annotations


import torch

from fulldexart.priors.models.decoder import normalize_obs


def plan_obs(plan, P, n, dev, obs=None):
    """A world plan (pos (P,n,2), h (P,n), head (P,n), ank (P,n,2,3), frot (P,n,2,3,3), optionally wr (P,n,2,3)) -> the
    decoder's observations (decoder.normalize_obs) with the plan prescribed on every frame: the ankles' positions and
    orientations, the wrists' positions (plans with the hands) and the pelvis position, height and heading (seen by every
    frame).  obs: observations to add the plan to (default: none)."""
    o = dict(obs) if obs is not None else normalize_obs({}, P, n, dev)
    end, end_on = o["end"].clone(), o["end_on"].clone()
    end_rot, end_rot_on = o["end_rot"].clone(), o["end_rot_on"].clone()
    for slot, f in ((2, 0), (3, 1)):
        end[:, :, slot], end_on[:, :, slot] = plan["ank"][:, :, f], True
        end_rot[:, :, slot], end_rot_on[:, :, slot] = plan["frot"][:, :, f], True
    if "wr" in plan:                                                       # plans with the hands: the wrists' positions
        for slot, f in ((0, 0), (1, 1)):
            end[:, :, slot], end_on[:, :, slot] = plan["wr"][:, :, f], True
    o.update(end=end, end_on=end_on, end_rot=end_rot, end_rot_on=end_rot_on)
    o["pelvis_xy"], o["pelvis_head"], o["pelvis_h"] = plan["pos"].clone(), plan["head"].clone(), plan["h"].reshape(P, n).clone()
    o["pelvis_on"] = torch.ones(P, n, dtype=torch.bool, device=dev)
    return o
