"""Motion blocks, root-move geometry and the block-autoregressive frame model of the motion prior.

    -log p(x_{t+1} | x_{<=t}, dt, b [, target]) = sum_j -log p(d_j | d_<j, history, dt, b [, target])

Frame state = the pose prior's 16 blocks (same charts, state.Charts) plus a `root_move` block: planar pelvis
displacement and heading change since the previous frame, expressed in the previous frame's heading frame (lateral,
forward, d_heading) - so the density is invariant to where the body is and which way it faces, yet it models walking,
turning and stepping.

MotionAR reads a window of up to N+1 frames at a constant stride s (dt = s/30 s, s in 1..45) with a causal temporal
transformer; output i conditions the density of frame i+1.  That density is block-autoregressive over 17 blocks
(root_h, root_tilt, spine, hips, knees, ankles, root_move, neck, girdles, elbows, wrists): each block is predicted as an
increment d_j = (x_j(t+1) - x_j(t)) / c_j(s) in the standardised chart, c_j(s) the data's increment scale at that lag,
by a mixture of K full-covariance Gaussians (model.MoGHead).  root_move sits after the legs (it is scored given the leg
motion, i.e. foot-contact consistency) and the wrists stay last (masking them is an exact marginalisation).  All terms
together are an exact NLL of x_{t+1} in the same measure as the pose prior (nats; chart log-dets, increment scales and
the SO(3) log-Jacobian at x_{t+1}), plus the root move in metres / radians.  A prefix token carries an optional target
frame; every position also gets the target's root pose relative to its own frame and the time left.

The motion prior decoder (decoder.EEBridgePrior) uses MotionAR's per-frame block decoder with its own block layout
(`dims`); DecHiddenInc / DecHiddenKV compute that decoder's hidden states for a frame drawn block by block with fewer
kernel launches.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fulldexart.priors.models.fastgraph import capture
from fulldexart.priors.models.model import MoGHead
from fulldexart.priors.models.state import BLOCK_DIMS, BLOCK_NAMES, MAX_DIM, WRIST_BLOCKS, Charts

LAGS = (1, 2, 4, 8, 15, 30, 45)                 # lags (frames at 30 Hz) of the increment-scale table
STRIDES = (1, 1, 1, 2, 3, 4, 6, 8, 8, 12, 15, 30, 45)   # training stride distribution (uniform over entries)
FPS = 30.0
NS = len(BLOCK_NAMES)                            # 16 static blocks
MOVE = "root_move"
M_NAMES = BLOCK_NAMES[:9] + [MOVE] + BLOCK_NAMES[9:]      # after ankle_r
M_DIMS = [BLOCK_DIMS[BLOCK_NAMES.index(n)] if n != MOVE else 3 for n in M_NAMES]
NM = len(M_NAMES)
M_STATIC = [BLOCK_NAMES.index(n) if n != MOVE else -1 for n in M_NAMES]   # motion block -> static block
M_MOVE = M_NAMES.index(MOVE)
M_WRISTS = [M_NAMES.index(BLOCK_NAMES[k]) for k in WRIST_BLOCKS]
POSE_FEAT = sum(BLOCK_DIMS)                      # 60


# ------------------------------------------------------------------ geometry

def planar_move(pos_a, head_a, pos_b, head_b):
    """Root move from frame a to b in a's heading frame: (lateral, forward, d_heading).  Heading psi:
    body forward in the world is (sin psi, -cos psi) (state: R = Rz(psi) S Rx(90))."""
    d = pos_b - pos_a
    c, s = torch.cos(head_a), torch.sin(head_a)
    lat = c * d[..., 0] + s * d[..., 1]
    fwd = s * d[..., 0] - c * d[..., 1]
    return torch.stack([lat, fwd, head_b - head_a], -1)


def apply_move(pos, head, mv):
    """Inverse of planar_move: the (pos, head) reached by move mv (…,3) from (pos, head)."""
    c, s = torch.cos(head), torch.sin(head)
    dx = c * mv[..., 0] + s * mv[..., 1]
    dy = s * mv[..., 0] - c * mv[..., 1]
    return pos + torch.stack([dx, dy], -1), head + mv[..., 2]



_CONST = {}


def _const(key, make):
    """A constant device tensor built once per key: torch.tensor(list, device=cuda) copies from pageable host memory and
    synchronises the stream, a GPU sync on every call of the sampler's hot path."""
    t = _CONST.get(key)
    if t is None:
        t = _CONST[key] = make()
    return t

def mirror_world(pos, head):
    """World reflection x -> -x (with state.mirror_rot / mirror_tilt on the body)."""
    return torch.stack([-pos[..., 0], pos[..., 1]], -1), -head


def lag_interp(table: torch.Tensor, stride: torch.Tensor) -> torch.Tensor:
    """table (len(LAGS), …) of scales at LAGS -> (B, …) log-log interpolated at `stride` (B,)."""
    # the LAGS tensor built once per device
    lx = torch.log(_const(("lags", str(table.device)), lambda: torch.as_tensor(LAGS, dtype=torch.float32, device=table.device)))
    ls = torch.log(stride.float().clamp(LAGS[0], LAGS[-1]))
    k = torch.searchsorted(lx, ls).clamp(1, len(LAGS) - 1)
    w = ((ls - lx[k - 1]) / (lx[k] - lx[k - 1])).view(-1, *([1] * (table.dim() - 1)))
    lt = torch.log(table)
    return torch.exp(lt[k - 1] * (1 - w) + lt[k] * w)


def increment_scales(z, meta, lags=LAGS, n=200000, seed=0):
    """(len(lags), NM, MAX_DIM) std of increments per motion block at each lag: static blocks in
    standardised chart units, root_move in m / rad (train split arrays `z`)."""
    rng = np.random.default_rng(seed)
    ch = Charts(np.array(meta["ref_q"]), np.array(meta["chart_mu"]), np.array(meta["chart_sd"]))
    rs, rl = z["run_start"], z["run_len"]
    out = np.ones((len(lags), NM, MAX_DIM), np.float32)
    for li, lag in enumerate(lags):
        ok = np.nonzero(rl > lag)[0]
        w = (rl[ok] - lag).astype(np.float64); w /= w.sum()
        r = rng.choice(ok, n, p=w)
        a = rs[r] + (rng.random(n) * (rl[r] - lag)).astype(np.int64)
        b = a + lag
        t = lambda k, i: torch.as_tensor(z[k][i])  # noqa: E731
        with torch.no_grad():
            ta, _ = ch.to_tokens(t("root_h", a), t("root_tilt", a), t("rot", a))
            tb, _ = ch.to_tokens(t("root_h", b), t("root_tilt", b), t("rot", b))
            mv = planar_move(t("pos", a).double(), t("heading", a).double(), t("pos", b).double(), t("heading", b).double()).float()
        d = (tb - ta).numpy()
        for m, sj in enumerate(M_STATIC):
            x = mv.numpy() if sj < 0 else d[:, sj, :M_DIMS[m]]
            # robust scale (MAD) blended with std: increments are heavy-tailed
            mad = 1.4826 * np.median(np.abs(x - np.median(x, 0)), 0)
            out[li, m, :M_DIMS[m]] = np.maximum(0.5 * (mad + x.std(0)), 1e-4)
    return out


# ------------------------------------------------------------------ model

def _mlp(i, w):
    return nn.Sequential(nn.Linear(i, w), nn.GELU(), nn.Linear(w, w))


class MotionAR(nn.Module):
    def __init__(self, ctx_dim, width=256, depth=6, dec_depth=4, heads=8, K=8, dropout=0.1, N=32, min_scale=1e-3,
                 dims=None):
        super().__init__()
        self.N, self.width = N, width
        # per-frame block layout: the motion blocks by default; `dims` gives another layout (the decoder's limb charts,
        # decoder.layout)
        self.dims = list(M_DIMS if dims is None else dims)
        nm = len(self.dims)
        self.nm = nm
        # per-frame block order: the layout's own order (M_NAMES: root_move after the legs)
        order = list(range(nm))
        self.register_buffer("order", torch.tensor(order), persistent=False)
        self.ctx = _mlp(ctx_dim + 2, width)                              # proportions + (dt, log dt)
        self.tgt = _mlp(POSE_FEAT, width)
        self.no_tgt = nn.Parameter(torch.zeros(width))
        # pose, move from the previous frame, first-frame flag
        self.frame = _mlp(POSE_FEAT + 3 + 1 + (0) + (0), width)
        # target root relative to the frame + time left
        self.rel = _mlp(7 + (0), width)
        self.no_rel = nn.Parameter(torch.zeros(width))
        self.pos = nn.Parameter(torch.randn(N + 2, width) * 0.02)   # prefix + N+1 frames
        mk = lambda d: nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, batch_first=True,  # noqa: E731
                                                                        norm_first=True, activation="gelu"), d, enable_nested_tensor=False)
        self.tf = mk(depth)
        self.norm = nn.LayerNorm(width)
        # per-frame block decoder
        self.dec_cond = nn.Linear(width, width)
        self.inp = nn.ModuleList([nn.Linear(2 * d, width) for d in self.dims])         # (increment, previous value)
        self.qprev = nn.ModuleList([nn.Linear(d, width) for d in self.dims])           # previous value of the queried block
        self.block_emb = nn.Parameter(torch.randn(nm, width) * 0.02)
        self.query_emb = nn.Parameter(torch.randn(nm, width) * 0.02)
        self.dec = mk(dec_depth)
        self.dnorm = nn.LayerNorm(width)
        self.heads = nn.ModuleList([MoGHead(width, d, K, min_scale) for d in self.dims])

    # ---- temporal part
    def temporal(self, feat, ctx, dt, tgt_feat, rel, has_tgt, text=None, has_text=None, budget_pre=None):
        """feat (B,n,POSE_FEAT+4) frame features; ctx (B,C) standardised; dt (B,) s; tgt_feat (B,POSE_FEAT);
        rel (B,n,7) target relation per position; has_tgt (B,) bool -> hidden (B,n,W): h[:, i]
        conditions frame i+1."""
        B, n, _ = feat.shape
        pre = self.ctx(torch.cat([ctx, dt[:, None] * 2.0, torch.log(dt[:, None] * FPS)], -1))
        pre = pre + torch.where(has_tgt[:, None], self.tgt(tgt_feat), self.no_tgt[None])
        if budget_pre is not None:
            pre = pre + self.budget_pre(budget_pre)
        x = self.frame(feat) + torch.where(has_tgt[:, None, None], self.rel(rel), self.no_rel[None, None])
        seq = torch.cat([pre[:, None], x], 1) + self.pos[None, :n + 1]
        mask = torch.triu(torch.full((n + 1, n + 1), float("-inf"), device=feat.device), 1)
        return self.norm(self.tf(seq, mask=mask))[:, 1:]

    # ---- block decoder
    def _dec_hidden(self, cond, d, prev, order):
        """cond (M,W); d, prev (M,nm,MAX_DIM) increments / previous values; order (nm,) -> (M,nm,W)."""
        c = self.dec_cond(cond)
        seq = [c]
        nm, dims = self.nm, self.dims
        for t in range(nm - 1):
            j = int(order[t]); dj = dims[j]
            seq.append(self.inp[j](torch.cat([d[:, j, :dj], prev[:, j, :dj]], -1)) + self.block_emb[j])
        q = torch.stack([self.qprev[int(j)](prev[:, int(j), :dims[int(j)]]) for j in order], 1) + self.query_emb[order][None]
        x = torch.stack(seq, 1) + q + c[:, None]
        mask = torch.triu(torch.full((nm, nm), float("-inf"), device=cond.device), 1)
        return self.dnorm(self.dec(x, mask=mask))

    def block_nll(self, cond, d, prev, order=None, temperature: float = 1.0, aug=None):
        """-> (M,nm) NLL of the standardised increments, indexed by block (temperature: that of the tempered sampler).
        aug: {block: (M,A)} extra head inputs appended to that block's hidden state."""
        if order is None:
            order = self.order
        h = self._dec_hidden(cond, d, prev, order)
        out = cond.new_zeros(cond.shape[0], self.nm)
        for t in range(self.nm):
            j = int(order[t])
            hj = h[:, t] if aug is None or j not in aug else torch.cat([h[:, t], aug[j]], -1)
            out[:, j] = self.heads[j].nll(hj, d[:, j, :self.dims[j]], temperature)
        return out

    @torch.no_grad()
    def sample_frame(self, cond, prev, temperature=1.0, fixed=None):
        """One frame's standardised increments (M,nm,MAX_DIM), block by block.  fixed: {block index: (M, d) standardised
        increments} set to the given values, not sampled (conditioning)."""
        M = cond.shape[0]
        d = cond.new_zeros(M, self.nm, MAX_DIM)
        order = self.order
        for t in range(self.nm):
            j = int(order[t])
            if fixed is not None and j in fixed:
                d[:, j, :self.dims[j]] = fixed[j]
                continue
            h = self._dec_hidden(cond, d, prev, order)
            d[:, j, :self.dims[j]] = self.heads[j].sample(h[:, t], temperature)
        return d


class DecHiddenInc:
    """MotionAR._dec_hidden(cond, d, prev, order) for one frame drawn block by block, with fewer kernel launches: the
    conditioning and the query terms are computed once, each block's input embedding only when that block of d changes
    (update(t, d) after block order[t] is written), and the decoder transformer runs as a CUDA-graph replay. __call__()
    returns exactly what _dec_hidden(cond, d, prev, order) returns for the current d (the same layers on the same values
    in the same order), without recomputing all 2 x nm embeddings and their linear layers for every one of the nm
    blocks."""

    def __init__(self, ar, cond, d, prev, order):
        self.ar, self.prev, self.order = ar, prev, order
        # a host copy of the order buffer (int() on its device elements syncs the stream once per block)
        oh = ar.__dict__.get("_order_host")
        if oh is None or oh[0] is not order:
            oh = ar.__dict__["_order_host"] = (order, [int(j) for j in order])
        self.ordl = oh[1]
        nm, dims = ar.nm, ar.dims
        self.c = ar.dec_cond(cond)
        # the input sequence kept stacked (the same values torch.stack(seq, 1) gives); updated in place
        self.X = torch.stack([self.c] + [self._emb(t, d) for t in range(nm - 1)], 1)
        self.q = torch.stack([ar.qprev[j](prev[:, j, :dims[j]]) for j in self.ordl], 1) + ar.query_emb[order][None]
        self.mask = torch.triu(torch.full((nm, nm), float("-inf"), device=cond.device), 1)
        self.core = ar.__dict__.get("_dec_core_g")
        if self.core is None:
            from fulldexart.priors.models.fastgraph import Graphed

            def core(X, q, c, mask):
                # is_causal=True: what the encoder's own detection finds for this mask in eager mode (it compares the
                # mask with the causal one on the host, which a CUDA graph cannot capture)
                return ar.dnorm(ar.dec(X + q + c[:, None], mask=mask, is_causal=True))
            self.core = ar.__dict__["_dec_core_g"] = Graphed(core, "dec_hidden")

    def _emb(self, t, d):
        j = self.ordl[t]; dj = self.ar.dims[j]
        return self.ar.inp[j](torch.cat([d[:, j, :dj], self.prev[:, j, :dj]], -1)) + self.ar.block_emb[j]

    def update(self, t, d):
        if t < self.ar.nm - 1:
            self.X[:, t + 1] = self._emb(t, d)

    def __call__(self):
        return self.core(self.X, self.q, self.c, self.mask)

    def at(self, t):
        return self()[:, t]


class _KVState:
    """Static buffers of the K / V-cached block decoder per (decoder, rows): previous values, increments, conditioning, the K / V caches, one CUDA graph per
    block position."""

    def __init__(self, ar, M, dev, dtype):
        self.ar, self.M = ar, M
        nm, W = ar.nm, ar.dec.layers[0].self_attn.embed_dim
        H = ar.dec.layers[0].self_attn.num_heads
        L = len(ar.dec.layers)
        self.H, self.dh, self.W, self.nm = H, W // H, W, nm
        self.order = ar._order_host[1]
        self.prev = torch.empty(M, nm, MAX_DIM, device=dev, dtype=dtype)
        self.values = torch.empty_like(self.prev)
        self.c = torch.zeros(M, W, device=dev, dtype=dtype)
        self.K = [torch.zeros(M, H, nm, self.dh, device=dev, dtype=dtype) for _ in range(L)]
        self.V = [torch.zeros(M, H, nm, self.dh, device=dev, dtype=dtype) for _ in range(L)]
        self.out = torch.zeros(M, W, device=dev, dtype=dtype)
        self.graphs = {}

    def compute(self, t):
        ar, M, H, dh = self.ar, self.M, self.H, self.dh
        # Capture the current query and the preceding block's embedding in
        # the position graph. Only the sampled values change between replays.
        j = self.order[t]
        query = ar.qprev[j](self.prev[:, j, :ar.dims[j]]) + ar.query_emb[j]
        token = self.c
        if t:
            i = self.order[t - 1]
            dim = ar.dims[i]
            pair = torch.cat([self.values[:, i, :dim], self.prev[:, i, :dim]], -1)
            token = ar.inp[i](pair) + ar.block_emb[i]
        x = token + query + self.c
        for l, lay in enumerate(ar.dec.layers):
            sa = lay.self_attn
            y = lay.norm1(x)
            qkv = F.linear(y, sa.in_proj_weight, sa.in_proj_bias)
            qh, kh, vh = qkv.view(M, 3, H, dh).unbind(1)
            self.K[l][:, :, t] = kh
            self.V[l][:, :, t] = vh
            Kt, Vt = self.K[l][:, :, :t + 1], self.V[l][:, :, :t + 1]
            a = torch.softmax((qh[:, :, None] @ Kt.transpose(-1, -2)) * (self.dh ** -0.5), -1) @ Vt
            x = x + F.linear(a.reshape(M, -1), sa.out_proj.weight, sa.out_proj.bias)
            y = lay.norm2(x)
            x = x + lay.linear2(F.gelu(lay.linear1(y), approximate="tanh"))   # the encoder fast path's GELU in eval / no_grad
        return ar.dnorm(x)

    def step(self, t):
        g = self.graphs.get(t, _KV_NEW)
        if g is _KV_NEW:
            try:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    self.out.copy_(self.compute(t))
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with capture(g, _kv_pool()):
                    self.out.copy_(self.compute(t))
            except RuntimeError as exc:                     # (as fastgraph.Graphed: eager for this position)
                print(f"[kv decoder] position {t}: capture failed, eager ({str(exc).splitlines()[0][:120]})", flush=True)
                g = None
            self.graphs[t] = g
        if g is None:
            self.out.copy_(self.compute(t))
        else:
            g.replay()
        return self.out


_KV_POOL = None
_KV_NEW = object()


def _kv_pool():
    """The memory pool of the decoder's graphs. One small graph of its own keeps it usable: a pool whose graphs are all gone (those of
    an earlier run's model in the same process) takes no new graph."""
    global _KV_POOL
    if _KV_POOL is None:
        pool, keep = torch.cuda.graph_pool_handle(), torch.cuda.CUDAGraph()
        with capture(keep, pool):
            torch.zeros(1, device="cuda")
        _KV_POOL = (pool, keep)
    return _KV_POOL[0]


class DecHiddenKV(DecHiddenInc):
    """DecHiddenInc with the causal decoder run one position at a time from a K / V cache (each position one CUDA-graph
    replay)."""

    def __init__(self, ar, cond, d, prev, order):
        self.ar, self.prev, self.order = ar, prev, order
        oh = ar.__dict__.get("_order_host")
        if oh is None or oh[0] is not order:
            oh = ar.__dict__["_order_host"] = (order, [int(j) for j in order])
        self.ordl = oh[1]
        M = cond.shape[0]
        states = ar.__dict__.setdefault("_kv_states", {})
        key = (M, cond.device, cond.dtype, tuple(self.ordl))
        if key not in states:
            states[key] = _KVState(ar, M, cond.device, cond.dtype)
        self.S = states[key]
        self.S.c.copy_(ar.dec_cond(cond))
        self.S.prev.copy_(prev)

    def update(self, t, d):
        if t < self.ar.nm - 1:
            j = self.ordl[t]
            self.S.values[:, j].copy_(d[:, j])

    def draw_free(self, start, end, temperature):
        """Decode an uninterrupted run directly into the KV state's value buffer."""
        from fulldexart.priors.models import fastsample
        from fulldexart.priors.models.fastgraph import Graphed

        state = self.S
        heads = [self.ar.heads[j] for j in self.ordl[start:end]]
        validate = bool(torch.distributions.Distribution._validate_args)
        key = (start, end, tuple((h.t0, h.logit_T) for h in heads), validate)
        cache = state.__dict__.setdefault("free_draws", {})
        if key not in cache:
            def sample(temp, code):
                # Causal attention reads only the previous positions. Warmups
                # can overwrite these same slots without affecting the prefix.
                for t, head in enumerate(heads, start):
                    value, code = head._draw_cuda(state.compute(t), temp, code, validate)
                    state.values[:, state.order[t], :head.d] = value
                return code
            cache[key] = Graphed(sample, "decoder free blocks", uses_rng=True)
        code = fastsample._code(temperature.device)
        code.copy_(cache[key](temperature, code))

    def draw(self, t, temperature):
        """Replay attention and its unconditional mixture draw in one launch."""
        from fulldexart.priors.models import fastsample
        from fulldexart.priors.models.fastgraph import Graphed

        state = self.S
        head = self.ar.heads[self.ordl[t]]
        validate = bool(torch.distributions.Distribution._validate_args)
        key = (t, head.t0, head.logit_T, validate)
        cache = state.__dict__.setdefault('draws', {})
        if key not in cache:
            def sample(temp, code):
                # Each invocation writes only position t in the attention
                # cache, leaving the prefix intact during capture warmups.
                hidden = state.compute(t)
                value, status = head._draw_cuda(hidden, temp, code, validate)
                return hidden, value, status
            cache[key] = Graphed(sample, 'decoder mixture', uses_rng=True)
        code = fastsample._code(temperature.device)
        hidden, value, status = cache[key](temperature, code)
        code.copy_(status)
        return hidden, value

    def at(self, t):
        return self.S.step(t).clone()


class MotionPrior(nn.Module):
    """Charts + context standardisation + increment scales + MotionAR; works on raw states."""

    def __init__(self, meta, **kw):
        super().__init__()
        self.charts = Charts(np.array(meta["ref_q"]), np.array(meta["chart_mu"]), np.array(meta["chart_sd"]))
        self.register_buffer("ctx_mu", torch.tensor(meta["ctx_mu"]))
        self.register_buffer("ctx_sd", torch.tensor(meta["ctx_sd"]))
        self.register_buffer("inc", torch.tensor(meta["inc_scale"], dtype=torch.float32))     # (L,NM,MAX_DIM)
        self.net = MotionAR(len(meta["ctx_mu"]), **kw)
        sd = self.charts.sd
        self.register_buffer("chart_logsd", torch.stack([torch.log(sd[j, :BLOCK_DIMS[j]]).sum() for j in range(NS)]))

    # ---- featurisation
    def tokens(self, root_h, root_tilt, rot):
        """(…) frames -> static tokens (…,16,MAX_DIM), log-Jacobian (…,16)."""
        sh = root_h.shape[:-1]
        tok, lj = self.charts.to_tokens(root_h.reshape(-1, 1), root_tilt.reshape(-1, 2), rot.reshape(-1, 21, 3))
        return tok.view(*sh, NS, MAX_DIM), lj.view(*sh, NS)

    @staticmethod
    def pose_feat(tok):
        return torch.cat([tok[..., j, :BLOCK_DIMS[j]] for j in range(NS)], -1)

    def motion_tokens(self, tok, mv):
        """static tokens (…,16,MAX_DIM) + root move (…,3) -> motion-block layout (…,NM,MAX_DIM)."""
        out = tok.new_zeros(*tok.shape[:-2], NM, MAX_DIM)
        for m, sj in enumerate(M_STATIC):
            if sj >= 0:
                out[..., m, :] = tok[..., sj, :]
            else:
                out[..., m, :3] = mv
        return out

    def window_inputs(self, tok, pos, head, stride, ctx, tgt=None):
        """Temporal inputs of windows.
        tok (B,n,16,MAX_DIM) static tokens, pos (B,n,2), head (B,n), stride (B,) frames, ctx (B,C) raw
        proportions; tgt None or dict(tok (B,16,MAX_DIM), pos (B,2), head (B,), steps (B,) target
        index in strides from frame 0, on (B,) bool).
        -> hidden (B,n,W) (h[:, i] conditions frame i+1), standardised increments d (B,n-1,NM,MAX_DIM),
        previous values prev (B,n-1,NM,MAX_DIM), scales (B,NM,MAX_DIM)."""
        B, n = tok.shape[:2]
        dt = stride.float() / FPS
        scale = lag_interp(self.inc, stride)                                           # (B,NM,MAX_DIM)
        smv = scale[:, None, M_MOVE, :3]
        mvs = planar_move(pos[:, :-1], head[:, :-1], pos[:, 1:], head[:, 1:]) / smv      # (B,n-1,3)
        extra = torch.zeros(B, n, 4, device=tok.device)
        extra[:, 0, 3] = 1.0
        extra[:, 1:, :3] = mvs.clamp(-20, 20)
        feat = torch.cat([self.pose_feat(tok), extra], -1)
        feat, bpre = self._budget_feats(feat, pos, head)
        c = (ctx - self.ctx_mu) / self.ctx_sd
        if tgt is None:
            has = torch.zeros(B, dtype=torch.bool, device=tok.device)
            tf, rel = tok.new_zeros(B, POSE_FEAT), tok.new_zeros(B, n, 7 + (0))
        else:
            has, tf = tgt["on"], self.pose_feat(tgt["tok"])
            rel = self.target_rel(pos, head, tgt, dt)
        h = self.net.temporal(feat, c, dt, tf, rel, has, *(None, None), bpre)
        prev_mv = torch.cat([torch.zeros_like(mvs[:, :1]), mvs[:, :-1]], 1).clamp(-20, 20)   # move into frame i
        prev = self.motion_tokens(tok[:, :-1], prev_mv)
        d = self.motion_tokens((tok[:, 1:] - tok[:, :-1]), mvs) / scale[:, None]
        d[..., M_MOVE, :3] = mvs                                   # the move itself (already an increment)
        return h, d, prev, scale

    def _budget_feats(self, feat, pos, head):
        """Frame features and window-level prefix input of a pelvis budget: none for this model (feat unchanged, None)."""
        return feat, None

    @staticmethod
    def target_rel(pos, head, tgt, dt):
        """(B,n,7): target root relative to each frame's heading frame and time left after frame i+1."""
        n = pos.shape[1]
        r = planar_move(pos, head, tgt["pos"][:, None].expand(-1, n, -1), tgt["head"][:, None].expand(-1, n))
        left = (tgt["steps"][:, None].float() - torch.arange(1, n + 1, device=pos.device)[None].float()) * dt[:, None]
        return torch.cat([r[..., :2] / 2.0, r[..., 2:] / math.pi, torch.sin(r[..., 2:]), torch.cos(r[..., 2:]),
                          left[..., None] / 2.0, torch.log(left.clamp_min(0) + 1.0 / FPS)[..., None]], -1)

    def frame_nll(self, h, d, prev, scale, lj_next):
        """h (M,W), d / prev (M,NM,MAX_DIM), scale (M,NM,MAX_DIM), lj_next (M,16) log-Jacobian of the
        next frame -> (M,NM) NLL in nats of the next frame (raw units: static-prior measure for the
        pose blocks, m / rad for root_move)."""
        n = self.net.block_nll(h, d, prev, None)
        logs = torch.stack([torch.log(scale[:, m, :M_DIMS[m]]).sum(-1) for m in range(NM)], -1)
        add = torch.zeros(NM, device=h.device)
        lj = torch.zeros_like(n)
        for m, sj in enumerate(M_STATIC):
            if sj >= 0:
                add[m] = self.chart_logsd[sj]
                lj[:, m] = lj_next[:, sj]
        return n + logs + add + lj
