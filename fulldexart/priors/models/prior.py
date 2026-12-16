"""The pose prior's density: the block charts, the standardisation of the body proportions and the block transformer
(model.BlockAR).  api.PosePrior loads it from the released weights and wraps it for solvers.
"""
from __future__ import annotations

import numpy as np
import torch

from fulldexart.priors.models.model import BlockAR
from fulldexart.priors.models.state import Charts


class Prior(torch.nn.Module):
    """Charts + standardised body proportions + BlockAR: the pose prior's exact per-block density."""

    def __init__(self, meta, **kw):
        super().__init__()
        self.charts = Charts(np.array(meta["ref_q"]), np.array(meta["chart_mu"]), np.array(meta["chart_sd"]))
        self.register_buffer("ctx_mu", torch.tensor(meta["ctx_mu"]))
        self.register_buffer("ctx_sd", torch.tensor(meta["ctx_sd"]))
        self.net = BlockAR(len(meta["ctx_mu"]) + (0), **kw)

    def context(self, ctx, sigma=None):
        c = (ctx - self.ctx_mu) / self.ctx_sd
        return c

    def block_nll(self, root_h, root_tilt, rot, ctx, order=None, noise=0.0, sigma=None, add_sigma_noise=False):
        """Exact per-block NLL (B,16) in nats on SO(3)/R (raw chart units), each block given the blocks before it in
        `order` (default: the fixed order of state.BLOCKS).  noise: dequantisation noise added in raw chart units
        (training); add_sigma_noise: also add Gaussian noise of level sigma ((B,) or scalar, standardised units) to the
        input."""
        tok, lj = self.charts.to_tokens(root_h, root_tilt, rot)
        if not isinstance(noise, float) or noise > 0:
            tok = tok + torch.randn_like(tok) * noise / self.charts.sd
        if add_sigma_noise and sigma is not None:
            sg = torch.as_tensor(sigma, dtype=tok.dtype, device=tok.device)
            sg = sg.expand(len(tok)) if sg.dim() == 0 else sg
            tok = tok + torch.randn_like(tok) * sg[:, None, None]
        n = self.net.block_nll(tok, self.context(ctx, sigma), order)
        return n + self.charts.std_logdet() + lj
