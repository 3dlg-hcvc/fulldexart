"""Categorical draws without host syncs, for the no-grad samplers: the same draws, with the argument checks deferred.

torch.distributions.Categorical(...).sample() validates its argument (`if not valid.all()`: a host sync) and
torch.multinomial(p, 1, True) checks the probabilities twice more (two .item() syncs) before it draws
s = argmax(p / q), q ~ Exp(1) (torch 2.6, aten/native/Distributions.cpp, the n_sample == 1 path). Every sync makes the
sampler wait for all queued kernels, so the GPU never runs ahead of Python. cat_logits / cat_probs launch the same kernels
on the same values - the same random numbers (exponential_ on a tensor of p's shape, eagerly) - and record the three
checks on the device (the deterministic part as one CUDA-graph replay); check() raises the error that Categorical /
multinomial raise first (ValueError / RuntimeError, same wording) at the caller's next host sync point (the samplers call
it once per drawn frame / plan fill). The draws are bitwise those of Categorical(...).sample() whenever it does not
raise; CPU tensors and 1-D arguments go to Categorical itself."""
from __future__ import annotations


import torch
import torch.nn.functional as F

from fulldexart.priors.models.fastgraph import Graphed
_CODE = {}
_MSG = {1: (ValueError, "Expected parameter logits of distribution Categorical to satisfy the constraint "
                        "IndependentConstraint(Real(), 1), but found invalid values (deferred check)"),
        2: (RuntimeError, "probability tensor contains either `inf`, `nan` or element < 0"),
        3: (RuntimeError, "invalid multinomial distribution (sum of probabilities <= 0)"),
        4: (ValueError, "Expected parameter probs of distribution Categorical to satisfy the constraint Simplex(), but "
                        "found invalid values (deferred check)")}


def _code(dev):
    t = _CODE.get(dev)
    if t is None:
        t = _CODE[dev] = torch.zeros((), dtype=torch.int32, device=dev)
    return t


def check():
    """Raise the first recorded failure (one host sync per device), as Categorical / multinomial raise it."""
    for t in list(_CODE.values()):
        c = int(t)
        if c:
            t.zero_()
            cls, msg = _MSG[c]
            raise cls(msg)


def _keep_first(t, bad, code):
    return torch.where((t == 0) & bad, torch.full_like(t, code), t)


def _mn_checks(p, t):
    """multinomial's two checks on 2-D p, as codes 2 / 3 (the first failure kept)."""
    t = _keep_first(t, ~((p.max() < float("inf")) & (p.min() >= 0)), 2)
    return _keep_first(t, (p.sum(1) == 0).sum() != 0, 3)


def _prep_logits(logits, t, validate):
    lg = logits - logits.logsumexp(dim=-1, keepdim=True)                  # Categorical(logits=...)
    if validate:
        t = _keep_first(t, ~(lg == lg).all(), 1)                          # constraints.independent(real, 1)
    p = F.softmax(lg, dim=-1).reshape(-1, lg.shape[-1])                  # .probs (logits_to_probs), probs_2d
    return p, _mn_checks(p, t)


def _prep_probs(probs, t, validate):
    pn = probs / probs.sum(-1, keepdim=True)                             # Categorical(probs=...)
    if validate:
        t = _keep_first(t, ~(torch.all(pn >= 0, dim=-1) & ((pn.sum(-1) - 1).abs() < 1e-6)).all(), 4)   # simplex
    p = pn.reshape(-1, pn.shape[-1])
    return p, _mn_checks(p, t)


_G = {}


def _prep(kind, x, validate):
    key = (kind, validate)
    if key not in _G:
        fn = _prep_logits if kind == "logits" else _prep_probs
        _G[key] = Graphed(lambda x_, t_: fn(x_, t_, validate), f"cat_{kind}")
    t = _code(x.device)
    p, t2 = _G[key](x, t)
    t.copy_(t2)
    return p


def _draw(p, batch_shape):
    q = torch.empty_like(p).exponential_(1)                               # multinomial(p, 1, True)
    torch.div(p, q, out=q)
    return q.argmax(-1, keepdim=True).T.reshape(batch_shape)             # Categorical.sample: (rows, 1).T -> batch


def cat_logits(logits):
    """= torch.distributions.Categorical(logits=logits).sample()."""
    if not logits.is_cuda or logits.dim() < 2:
        return torch.distributions.Categorical(logits=logits).sample()
    return _draw(_prep("logits", logits, bool(torch.distributions.Distribution._validate_args)), logits.shape[:-1])


def cat_probs(probs):
    """= torch.distributions.Categorical(probs=probs).sample()."""
    if not probs.is_cuda or probs.dim() < 2:
        return torch.distributions.Categorical(probs=probs).sample()
    return _draw(_prep("probs", probs, bool(torch.distributions.Distribution._validate_args)), probs.shape[:-1])
