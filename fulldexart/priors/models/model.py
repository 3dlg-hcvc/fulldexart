"""Block-autoregressive density over body poses: the network of the pose prior (its mixture head, MoGHead, is also the
output of the motion prior's plan model and decoder).

    -log p(x | b) = sum_j -log p(x_j | x_<j, b)        (exact chain rule over 16 anatomical blocks)

A causal transformer reads [context(b), x_1, ..., x_15]; output token k parameterises the density of
block k+1 as a mixture of K full-covariance Gaussians in that block's (standardised) chart.  The
per-block NLL is returned so each term is that block's score.  Adding the chart
standardisation log-det and the SO(3) log-Jacobian (state) turns it into an exact NLL on
the rotation manifold, in nats.

Any-order training (`any_order_p`: the share of batches in a random permutation of the blocks; the query embedding
tells the network which block is predicted next) lets the same network score any block given any subset of the other
blocks, e.g. the full conditionals p(x_j | x_-j).  The energy used by a solver is the fixed-order NLL.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fulldexart.priors.models.fastsample import cat_logits
from fulldexart.priors.models.state import BLOCK_DIMS, MAX_DIM

NB = len(BLOCK_DIMS)


def _zero_rows(temperature, B, device):
    """(B,) bool: rows drawn at temperature 0 (temperature a float or a (B,...) tensor)."""
    if torch.is_tensor(temperature):
        return (temperature.reshape(B, -1)[:, 0] == 0)
    return torch.full((B,), float(temperature) == 0.0, dtype=torch.bool, device=device)


class MoGHead(nn.Module):
    """Mixture of K full-covariance Gaussians in d dims (d <= MAX_DIM).
    t0 (set on the instances): how a row drawn at temperature 0 picks its value: "sample" (the default: a component drawn
    by weight, its mean; the temperature scales the spread only), "argmax" (the heaviest component's mean) or "mean" (the
    mixture's mean).  A component drawn at random can make neighbouring frames switch between component means
    centimetres apart."""

    t0 = "sample"
    logit_T = 1.0                                                           # component draw: softmax(logits / logit_T)

    def __init__(self, width: int, d: int, K: int, min_scale: float = 1e-3):
        super().__init__()
        self.d, self.K, self.min_scale = d, K, min_scale
        self.ntri = d * (d + 1) // 2
        self.out = nn.Linear(width, K * (1 + d + self.ntri))
        self.register_buffer("tril_idx", torch.tril_indices(d, d), persistent=False)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():            # start near N(0, I) with spread means
            b = self.out.bias.view(K, 1 + d + self.ntri)
            b.zero_()
            b[:, 1:1 + d] = torch.randn(K, d) * 0.5

    def _params_fast(self, h):
        """params(h) for the no-grad draws, replayed as a CUDA graph per input signature (fastgraph.Graphed: the same
        kernels; eager with autograd or on the CPU)."""
        g = self.__dict__.get("_params_g")
        if g is None:
            from fulldexart.priors.models.fastgraph import Graphed
            g = self.__dict__["_params_g"] = Graphed(self.params, "head_params")
        return g(h)

    def _nll_fast(self, h, x):
        """nll(h, x) (temperature 1) for the no-grad draws, replayed as a CUDA graph."""
        g = self.__dict__.get("_nll_g")
        if g is None:
            from fulldexart.priors.models.fastgraph import Graphed
            g = self.__dict__["_nll_g"] = Graphed(lambda h_, x_: self.nll(h_, x_), "head_nll")
        return g(h, x)

    def candidate_nll(self, h, candidates):
        """Score multiple points per hidden state with one mixture per row."""
        def evaluate(hidden, x):
            logits, mu, L = self.params(hidden)
            diff = (x[:, :, None, :] - mu[:, None]).permute(0, 2, 3, 1)
            z = torch.linalg.solve_triangular(L, diff, upper=False)
            logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
            comp = -0.5 * (z.permute(0, 3, 1, 2) ** 2).sum(-1) - logdet[:, None] - 0.5 * self.d * math.log(2 * math.pi)
            return -torch.logsumexp(F.log_softmax(logits, -1)[:, None] + comp, -1)

        graph = self.__dict__.get("_candidate_nll")
        if graph is None:
            from fulldexart.priors.models.fastgraph import Graphed
            graph = self.__dict__["_candidate_nll"] = Graphed(evaluate, "candidate_nll")
        return graph(h, candidates)

    def params(self, h):
        B = h.shape[0]
        p = self.out(h).view(B, self.K, 1 + self.d + self.ntri)
        logits, mu, tri = p[..., 0], p[..., 1:1 + self.d], p[..., 1 + self.d:]
        L = h.new_zeros(B, self.K, self.d, self.d)
        L[..., self.tril_idx[0], self.tril_idx[1]] = tri
        diag = F.softplus(torch.diagonal(L, dim1=-2, dim2=-1) + 0.5413) + self.min_scale   # softplus(0.5413) = 1
        L = torch.tril(L, -1) + torch.diag_embed(diag)
        return logits, mu, L

    def nll(self, h, x, temperature: float = 1.0):
        """h (B,W), x (B,d) -> (B,) negative log-likelihood (nats).  temperature (float or (B,) per row): of the density
        `sample` draws from at that temperature (component weights unchanged, each component's spread scaled by it)."""
        logits, mu, L = self.params(h)
        diff = (x[:, None, :] - mu).unsqueeze(-1)                          # (B,K,d,1)
        z = torch.linalg.solve_triangular(L, diff, upper=False).squeeze(-1)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        if torch.is_tensor(temperature):
            T = temperature.reshape(-1, 1).to(z.dtype)
            z = z / T[..., None]
            logdet = logdet + self.d * torch.log(T)
        elif temperature != 1.0:
            z = z / temperature
            logdet = logdet + self.d * math.log(temperature)
        comp = -0.5 * (z ** 2).sum(-1) - logdet - 0.5 * self.d * math.log(2 * math.pi)
        return -(torch.logsumexp(F.log_softmax(logits, -1) + comp, -1))

    def _pick(self, logits, mu, temperature, out):
        """t0 != "sample": the rows at temperature 0 replaced by the heaviest component's mean or the mixture's mean."""
        if self.t0 == "sample":
            return out
        z = _zero_rows(temperature, logits.shape[0], logits.device)
        # no early return when no row is at temperature 0 (testing z.any() would sync with the host on every draw):
        # without such rows the torch.where below returns out's values unchanged
        if self.t0 == "argmax":
            v = mu[torch.arange(len(mu), device=mu.device), logits.argmax(-1)]
        else:
            v = (F.softmax(logits, -1)[..., None] * mu).sum(1)
        return torch.where(z[:, None], v, out)

    @torch.no_grad()
    def sample(self, h, temperature: float = 1.0):
        if (h.is_cuda and h.dtype == torch.float32 and torch.is_tensor(temperature)
                and not torch.is_autocast_enabled() and not torch.cuda.is_current_stream_capturing()):
            return self._sample_cuda(h, temperature)
        return self._sample_params(*self._params_fast(h), temperature)

    def _draw_cuda(self, hidden, temp, code, validate):
        """A mixture draw suitable for capture, in the eager generator order."""
        from fulldexart.priors.models import fastsample

        noise = hidden.new_empty((len(hidden), self.K)).exponential_(1)
        eps = torch.randn(len(hidden), self.d, 1, device=hidden.device)
        logits, mu, L = self.params(hidden)
        p, status = fastsample._prep_logits(logits / self.logit_T, code, validate)
        k = (p / noise).argmax(-1)
        idx = torch.arange(len(hidden), device=hidden.device)
        out = mu[idx, k] + (L[idx, k] @ (eps * temp)).squeeze(-1)
        return self._pick(logits, mu, temp, out), status

    def _sample_cuda(self, h, temperature):
        from fulldexart.priors.models.fastgraph import Graphed
        from fulldexart.priors.models import fastsample

        validate = bool(torch.distributions.Distribution._validate_args)
        key = (self.t0, self.logit_T, validate)
        cache = self.__dict__.setdefault("_sample_graphs", {})
        if key not in cache:
            def draw(hidden, temp, code):
                return self._draw_cuda(hidden, temp, code, validate)
            cache[key] = Graphed(draw, "mixture_draw", uses_rng=True)
        code = fastsample._code(h.device)
        out, status = cache[key](h, temperature, code)
        code.copy_(status)
        return out

    def _sample_params(self, logits, mu, L, temperature):
        k = cat_logits(logits / self.logit_T)                           # (no host syncs)
        idx = torch.arange(mu.shape[0], device=mu.device)
        eps = torch.randn(mu.shape[0], self.d, 1, device=mu.device) * temperature
        return self._pick(logits, mu, temperature, mu[idx, k] + (L[idx, k] @ eps).squeeze(-1))

    @torch.no_grad()
    def sample_cfg(self, h, hu, scale: float, temperature: float = 1.0):
        """Classifier-free-guidance-style draw: the mixture's log weights and means extrapolated from the unconditional
        hidden state hu towards the conditional one h by `scale` (1: the conditional mixture), the conditional
        covariances kept."""
        lc, mc, L = self._params_fast(h)
        lu, mu_u, _ = self._params_fast(hu)
        logits = F.log_softmax(lu, -1) + scale * (F.log_softmax(lc, -1) - F.log_softmax(lu, -1))
        mu = mu_u + scale * (mc - mu_u)
        k = cat_logits(logits / self.logit_T)                           # (no host syncs)
        idx = torch.arange(h.shape[0], device=h.device)
        eps = torch.randn(h.shape[0], self.d, 1, device=h.device) * temperature
        return self._pick(logits, mu, temperature, mu[idx, k] + (L[idx, k] @ eps).squeeze(-1))

    @torch.no_grad()
    def log_marginal(self, h, x, known):
        """(B,) log density of the dims `known` (B,d) of x under the mixture's marginal (0 where nothing is known)."""
        out = h.new_zeros(h.shape[0])
        if not bool(known.any()):
            return out
        logits, mu, L = self._params_fast(h)
        S = L @ L.transpose(-1, -2)
        for pat in torch.unique(known, dim=0):
            if not bool(pat.any()):
                continue
            rows = (known == pat).all(-1).nonzero()[:, 0]
            o = pat.nonzero()[:, 0]
            diff = x[rows][:, None, o] - mu[rows][..., o]
            Co = torch.linalg.cholesky(S[rows][..., o[:, None], o])
            z = torch.linalg.solve_triangular(Co, diff[..., None], upper=False)[..., 0]
            ll = -0.5 * (z ** 2).sum(-1) - torch.log(torch.diagonal(Co, dim1=-2, dim2=-1)).sum(-1) - 0.5 * len(o) * math.log(2 * math.pi)
            out[rows] = torch.logsumexp(F.log_softmax(logits[rows], -1) + ll, -1)
        return out

    @torch.no_grad()
    def sample_given(self, h, x, known, temperature=1.0, *, return_log_marginal=False, all_known=False):
        """Sample with the dims `known` (B,d) bool fixed to x (B,d): the exact conditional of the mixture (component
        weights reweighted by the marginal of the known dims, Gaussian conditioning within each component).
        temperature: float or (B,1,1). With return_log_marginal also return the density in log space.
        all_known is a shortcut when the caller already checked the entire mask on the host."""
        # Keep the unconditional draw even for fully pinned rows so the RNG
        # stream is identical. The decoder also needs the observed log density.
        logits, mu, L = self._params_fast(h)
        out = self._sample_params(logits, mu, L, temperature)
        if all_known:
            # No conditioning solve or mask grouping for fully prescribed blocks.
            if not return_log_marginal:
                return x.clone()
            Co = torch.linalg.cholesky(L @ L.transpose(-1, -2))
            diff = x[:, None] - mu
            z = torch.linalg.solve_triangular(Co, diff[..., None], upper=False)[..., 0]
            ll = -0.5 * (z ** 2).sum(-1) - torch.log(torch.diagonal(Co, dim1=-2, dim2=-1)).sum(-1)
            marginal = torch.logsumexp(F.log_softmax(logits, -1) + (ll - 0.5 * self.d * math.log(2 * math.pi)), -1)
            return x.clone(), marginal
        if return_log_marginal:
            marginal = h.new_zeros(h.shape[0])
        if not bool(known.any()):
            return (out, marginal) if return_log_marginal else out
        out = torch.where(known, x, out)
        S = L @ L.transpose(-1, -2)
        T = temperature if torch.is_tensor(temperature) else torch.full((h.shape[0], 1, 1), float(temperature), device=h.device)
        for pat in torch.unique(known, dim=0):
            if not bool(pat.any()) or (not return_log_marginal and bool(pat.all())):
                continue
            rows = (known == pat).all(-1).nonzero()[:, 0]
            o, u = pat.nonzero()[:, 0], (~pat).nonzero()[:, 0]
            mu_r, S_r = mu[rows], S[rows]
            diff = x[rows][:, None, o] - mu_r[..., o]                                   # (R,K,no)
            Co = torch.linalg.cholesky(S_r[..., o[:, None], o])
            z = torch.linalg.solve_triangular(Co, diff[..., None], upper=False)[..., 0]
            ll = -0.5 * (z ** 2).sum(-1) - torch.log(torch.diagonal(Co, dim1=-2, dim2=-1)).sum(-1)
            log_weights = F.log_softmax(logits[rows], -1)
            if return_log_marginal:
                # Preserve log_marginal's order of operations.
                marginal[rows] = torch.logsumexp(log_weights + (ll - 0.5 * len(o) * math.log(2 * math.pi)), -1)
            if not len(u):
                continue
            post = log_weights + ll
            k = cat_logits(post)                                         # (no host syncs)
            ar = torch.arange(len(rows), device=h.device)
            Suo = S_r[ar, k][:, u[:, None], o]                                          # (R,nu,no)
            A = Suo @ torch.cholesky_inverse(Co[ar, k])
            mu_c = mu_r[ar, k][:, u] + (A @ diff[ar, k][..., None])[..., 0]
            S_c = S_r[ar, k][:, u[:, None], u] - A @ Suo.transpose(-1, -2)
            Lc = torch.linalg.cholesky(S_c + 1e-9 * torch.eye(len(u), device=h.device))
            eps = torch.randn(len(rows), len(u), 1, device=h.device) * T[rows]
            val = mu_c + (Lc @ eps)[..., 0]
            if self.t0 != "sample":                                                     # every component's conditional mean
                Aall = S_r[..., u[:, None], o] @ torch.cholesky_inverse(Co)              # (R,K,nu,no)
                mu_all = mu_r[..., u] + (Aall @ diff[..., None])[..., 0]                  # (R,K,nu)
                val = self._pick(post, mu_all, T[rows], val)
            out[rows[:, None], u[None]] = val
        return (out, marginal) if return_log_marginal else out


class BlockAR(nn.Module):
    def __init__(self, ctx_dim: int, width: int = 256, depth: int = 6, heads: int = 8, K: int = 8,
                 dropout: float = 0.0, min_scale: float = 1e-3):
        super().__init__()
        self.width = width
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, width), nn.GELU(), nn.Linear(width, width))
        self.inp = nn.ModuleList([nn.Linear(d, width) for d in BLOCK_DIMS])
        self.block_emb = nn.Parameter(torch.randn(NB, width) * 0.02)     # identity of an input token
        self.query_emb = nn.Parameter(torch.randn(NB, width) * 0.02)     # which block is predicted next
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.tf = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.heads = nn.ModuleList([MoGHead(width, d, K, min_scale) for d in BLOCK_DIMS])

    def _hidden(self, tok, ctx, order, prefix=None):
        """tok (B,NB,MAX_DIM) standardised; order (NB,) permutation, or (B,NB) one permutation per sample ->
        hidden (B,NB,W): h[:, t] predicts block order[t] from ctx and blocks order[:t].
        prefix (B,W): replaces the context token's embedding."""
        c0 = self.ctx(ctx) if prefix is None else prefix
        if order.dim() == 2:                                               # per-sample orders
            emb = torch.stack([self.inp[j](tok[:, j, :BLOCK_DIMS[j]]) + self.block_emb[j] for j in range(NB)], 1)
            src = torch.gather(emb, 1, order[:, :NB - 1, None].expand(-1, -1, self.width))
            x = torch.cat([c0[:, None], src], 1) + self.query_emb[order]
            mask = torch.triu(torch.full((NB, NB), float("-inf"), device=tok.device), 1)
            return self.norm(self.tf(x, mask=mask))
        seq = [c0]
        for t in range(NB - 1):
            j = int(order[t])
            seq.append(self.inp[j](tok[:, j, :BLOCK_DIMS[j]]) + self.block_emb[j])
        x = torch.stack(seq, 1) + self.query_emb[order][None]               # query = next block
        mask = torch.triu(torch.full((NB, NB), float("-inf"), device=tok.device), 1)
        return self.norm(self.tf(x, mask=mask))

    def block_nll(self, tok, ctx, order=None, prefix=None):
        """-> (B,NB) NLL of each block in the standardised chart, indexed by block (not position)."""
        if order is None:
            order = torch.arange(NB, device=tok.device)
        h = self._hidden(tok, ctx, order, prefix)
        out = tok.new_zeros(tok.shape[0], NB)
        if order.dim() == 2:                                               # hidden back to block order
            rank = order.argsort(1)
            hb = torch.gather(h, 1, rank[..., None].expand(-1, -1, h.shape[-1]))
            for j in range(NB):
                out[:, j] = self.heads[j].nll(hb[:, j], tok[:, j, :BLOCK_DIMS[j]])
            return out
        for t in range(NB):
            j = int(order[t])
            out[:, j] = self.heads[j].nll(h[:, t], tok[:, j, :BLOCK_DIMS[j]])
        return out

    @torch.no_grad()
    def sample(self, ctx, temperature: float = 1.0):
        B = ctx.shape[0]
        tok = ctx.new_zeros(B, NB, MAX_DIM)
        order = torch.arange(NB, device=ctx.device)
        for t in range(NB):
            h = self._hidden(tok, ctx, order)
            tok[:, t, :BLOCK_DIMS[t]] = self.heads[t].sample(h[:, t], temperature)
        return tok
