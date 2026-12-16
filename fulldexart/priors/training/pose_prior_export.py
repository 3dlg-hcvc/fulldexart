"""The released pose prior file: trained weights, the data meta and the calibration tables.

Calibration: per-block quantiles (LEVELS, in percent) of the fixed-order block NLL of held-out validation poses and, for an
any-order model, of the marginal and full-conditional block NLL, so scores read as percentiles of real data; plus the
quantiles of the total NLL.
"""
from pathlib import Path

import numpy as np
import torch

from fulldexart.priors.models.api import PosePrior
from fulldexart.priors.models.state import tilt_to_orient

LEVELS = [0, 0.1, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 99.99, 100]


def export(ckpt, data, out, n=20000, device="cuda"):
    """Calibrate the training checkpoint `ckpt` on `n` poses of `data`/val.npz and write the release file `out`."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    prior = PosePrior.load(ckpt, device=device, canonicalize_inputs=False)   # the arrays are already in the convention
    z = np.load(Path(data) / "val.npz")
    idx = np.random.default_rng(0).choice(len(z["rot"]), min(n, len(z["rot"])), replace=False)
    go = tilt_to_orient(np.zeros(len(idx)), z["root_tilt"][idx]).astype(np.float32)   # the heading does not enter
    args = (go, z["rot"][idx], z["root_h"][idx, 0], torch.as_tensor(z["ctx"][idx], device=device))
    calib = {}
    with torch.no_grad():
        kinds = {"fixed": prior.block_scores}
        if prior.any_order:
            kinds.update(marginal=prior.marginal_scores, conditional=prior.conditional_scores)
        for k, f in kinds.items():
            S = torch.cat([f(*(x[s:s + 4096] for x in args)) for s in range(0, len(idx), 4096)]).cpu().numpy()
            calib[k] = {"levels": LEVELS, "quantiles": np.percentile(S, LEVELS, axis=0).tolist()}
            if k == "fixed":
                calib["total"] = {"levels": LEVELS, "quantiles": np.percentile(S.sum(1), LEVELS).tolist()}
    a, m = ck["args"], ck["meta"]
    info = {"step": ck.get("step"), "canon": m.get("canon"), "canon_tol": m.get("canon_tol"),
            "canon_pronation": m.get("canon_pronation", True), "any_order_p": a.get("any_order_p", 0), "K": a["K"],
            "width": a["width"], "depth": a["depth"]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": ck["state_dict"], "meta": m, "args": a, "calib": calib, "info": info}, out)
    return out
