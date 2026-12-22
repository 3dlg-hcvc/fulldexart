"""Any-order temporal prior: the density of a frame given any set of already-known frames of the window, before and / or
after it, so that the frames of a window can be generated in any order (supplementary "Motion prior details").

    -log p(X) = -log p(x_0) + sum_k -log p(x_{o_k} | x_{o_<k}, dt, b)       for any ordering o with o_0 = 0

An in-between can be generated endpoints-first and then by recursive midpoints (A, B -> middle -> quarters -> ...), so
every frame is drawn between two known frames: the arrival is exact and the pacing (where the body is at T/2 given both
ends) is learned from data.  The forward ordering is a special case, so the same network gives the transition density,
with an exact likelihood in the same measure as motion.MotionAR.

Frame q is predicted as a residual from the linear interpolation of its nearest known frames on the left and on the right
(the left one alone when no frame on its right is known), in the static chart, scaled by the data's increment spread at
the lag to the nearer of the two, plus the planar root move from the left frame to q in that frame's heading frame (a
residual from the interpolated move); the per-frame density is MotionAR's block-autoregressive mixture decoder.
Tokens: a context prefix, one content token per frame (pose, root in the window frame = frame 0's heading frame, time),
one query token per frame (time, gaps to its known neighbours, the left neighbour's pose, the right neighbour's pose
offset and root relative to the left one, the observations minus where the interpolated pose puts them) and one
observation token per frame.  Attention: content i sees content j with rank(j) <= rank(i); query i sees content j with
rank(j) < rank(i) (two-stream any-order attention); every token sees the prefix and the observation tokens of the frames
with observations.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from fulldexart.priors.models.motion import FPS, M_MOVE, NM, POSE_FEAT, MotionAR, MotionPrior, _mlp, lag_interp, planar_move

BIG = 10 ** 6


def dyadic_ranks(n: int, device=None) -> torch.Tensor:
    """(n,) ranks of the endpoints-first recursive-midpoint order over frames 0..n-1 (frame 0 rank 0,
    frame n-1 rank 1, then midpoints level by level, left to right)."""
    rank = torch.full((n,), -1, dtype=torch.long)
    rank[0] = 0
    k = 1
    if n > 1:
        rank[n - 1] = 1; k = 2
    segs = [(0, n - 1)]
    while segs:
        nxt = []
        for a, b in segs:
            if b - a > 1:
                m = (a + b) // 2
                rank[m] = k; k += 1
                nxt += [(a, m), (m, b)]
        segs = nxt
    return rank.to(device)


def _time_feat(t):
    """(…) seconds -> (…,8) Fourier features."""
    from fulldexart.priors.models.motion import _const                                            # the frequencies built once per device
    f = _const(("time_feat", str(t.device)), lambda: torch.tensor([0.5, 1.0, 2.0, 4.0], device=t.device)) * math.pi
    return torch.cat([torch.sin(t[..., None] * f), torch.cos(t[..., None] * f)], -1)


def _root_feat(mv):
    """(…,3) planar move (lat, fwd, dpsi) -> (…,5) features."""
    return torch.cat([mv[..., :2] / 2.0, torch.sin(mv[..., 2:]), torch.cos(mv[..., 2:]), mv[..., 2:] / math.pi], -1)


QRES_DIM = 14     # per query frame: observed minus base-pose wrists (6) + 2 flags, pelvis xy (2) + heading (2) + height (1) + flag
OBS_DIM = 14      # per frame: wrists L/R in the window frame (6) + 2 flags, pelvis xy (2) + heading sin/cos (2) + height (1) + flag


class BridgeNet(nn.Module):
    def __init__(self, ctx_dim, width=256, depth=6, dec_depth=4, heads=8, K=8, dropout=0.1, N=96, min_scale=1e-3, obs_dim=OBS_DIM, qres_dim=QRES_DIM):
        super().__init__()
        self.N, self.width, self.nheads = N, width, heads
        self.obs_dim = obs_dim
        self.obs = _mlp(obs_dim + 8, width)
        self.idx_o = nn.Parameter(torch.randn(N + 1, width) * 0.02)
        self.type_o = nn.Parameter(torch.randn(width) * 0.02)
        self.ctx = _mlp(ctx_dim + 2, width)
        self.content = _mlp(POSE_FEAT + 5 + 8, width)
        self.query = _mlp(8 + 4 + POSE_FEAT + POSE_FEAT + 5 + 1 + (qres_dim), width)
        self.idx_c = nn.Parameter(torch.randn(N + 1, width) * 0.02)
        self.idx_q = nn.Parameter(torch.randn(N + 1, width) * 0.02)
        self.type_c = nn.Parameter(torch.randn(width) * 0.02)
        self.type_q = nn.Parameter(torch.randn(width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        # per-frame block decoder and mixture heads: MotionAR's (its temporal modules are unused)
        self.frame_dec = MotionAR(ctx_dim, width=width, depth=1, dec_depth=dec_depth, heads=heads, K=K, dropout=dropout,
                                  N=1, min_scale=min_scale)
        self.register_buffer("order", self.frame_dec.order.clone(), persistent=False)

    def block_nll(self, cond, d, prev, order=None):
        return self.frame_dec.block_nll(cond, d, prev, order)

    def sample_frame(self, cond, prev, temperature=1.0, fixed=None):
        return self.frame_dec.sample_frame(cond, prev, temperature, fixed)

    def encode(self, cfeat, qfeat, ctx, dt, rank, valid, ofeat=None, ohas=None, pre_add=None, q_add=None):
        """cfeat (B,n,Fc), qfeat (B,n,Fq), ctx (B,C) standardised, dt (B,), rank (B,n) (BIG for padding),
        valid (B,n), optional observations ofeat (B,n,OBS_DIM+8) with ohas (B,n) -> query hidden (B,n,W).
        pre_add (B,W): added to the prefix token (window-level conditions of subclasses: BridgePrior.window_prefix);
        q_add (B,n,W): added to the query tokens (per-query conditions of subclasses: BridgePrior.query_extra)."""
        B, n, _ = cfeat.shape
        pre = self.ctx(torch.cat([ctx, dt[:, None] * 2.0, torch.log(dt[:, None] * FPS)], -1))
        if pre_add is not None:                   # window-level conditions of subclasses (decoder: budget, text)
            pre = pre + pre_add
        c = self.content(cfeat) + self.idx_c[None, :n] + self.type_c
        q = self.query(qfeat) + self.idx_q[None, :n] + self.type_q
        if q_add is not None:
            q = q + q_add
        parts = [pre[:, None], c, q]
        if ofeat is None:
            ofeat = cfeat.new_zeros(B, n, self.obs_dim + 8); ohas = torch.zeros(B, n, dtype=torch.bool, device=cfeat.device)
        parts.append(self.obs(ofeat) + self.idx_o[None, :n] + self.type_o)
        seq = torch.cat(parts, 1)
        L = seq.shape[1]
        allow = torch.zeros(B, L, L, dtype=torch.bool, device=cfeat.device)
        allow[:, :, 0] = True                                                     # everyone sees the prefix
        rj = torch.where(valid, rank, torch.full_like(rank, BIG))
        allow[:, 1:n + 1, 1:n + 1] = rj[:, None, :] <= rj[:, :, None]            # content i <- content j, rank j <= rank i
        allow[:, n + 1:2 * n + 1, 1:n + 1] = rj[:, None, :] < rj[:, :, None]      # query i <- content j, rank j < rank i
        allow[:, :, 2 * n + 1:] = (ohas & valid)[:, None, :]
        allow.diagonal(dim1=1, dim2=2).fill_(True)                                                 # self (keeps padded rows finite)
        mask = torch.zeros(B, L, L, device=cfeat.device).masked_fill(~allow, float("-inf"))
        mask = mask.repeat_interleave(self.nheads, 0)
        h = self.norm(self.tf(seq, mask=mask, is_causal=False))
        return h[:, n + 1:2 * n + 1]


class BridgePrior(MotionPrior):
    """Charts / context / increment scales of MotionPrior with the any-order temporal network."""

    def __init__(self, meta, **kw):
        super().__init__(meta, width=kw.get("width", 256), depth=1, dec_depth=kw.get("dec_depth", 4), heads=kw.get("heads", 8),
                         K=kw.get("K", 8), dropout=kw.get("dropout", 0.1), N=1)
        self.net = BridgeNet(len(meta["ctx_mu"]), **kw)
        from fulldexart.priors.models.fk import FK
        self.fk = FK("cpu")

    @staticmethod
    def neighbours(rank, valid):
        """For each frame i: its nearest earlier-ranked frame on the left (reference) and on the right.
        -> left (B,n) index, right (B,n) index or -1."""
        B, n = rank.shape
        rj = torch.where(valid, rank, torch.full_like(rank, BIG))
        known = rj[:, None, :] < rj[:, :, None]                                   # (B,i,j): j known before i
        ar = torch.arange(n, device=rank.device)
        lm = known & (ar[None, None, :] < ar[None, :, None])
        rm = known & (ar[None, None, :] > ar[None, :, None])
        left = torch.where(lm, ar[None, None, :], torch.full_like(ar, -1)[None, None, :]).amax(-1)
        right = torch.where(rm, ar[None, None, :], torch.full_like(ar, BIG)[None, None, :]).amin(-1)
        right = torch.where(right >= BIG, torch.full_like(right, -1), right)
        return left.clamp_min(0), right

    @staticmethod
    def obs_features(obs, pos0, head0, n, dt):
        """obs: dict with any of wrist (B,n,2,3) world wrist-joint positions + wrist_on (B,n,2) bool, pelvis_xy (B,n,2),
        pelvis_head (B,n), pelvis_h (B,n) + pelvis_on (B,n) -> features (B,n,OBS_DIM+8), has (B,n)."""
        B = pos0.shape[0]
        dev = pos0.device
        c, s_ = torch.cos(head0)[:, None], torch.sin(head0)[:, None]
        def rel(p):                                                                # world xy -> window frame (lat, fwd)
            d = p[..., :2] - pos0[:, None, :] if p.dim() == 3 else p[..., :2] - pos0[:, None, None, :]
            cc, ss = (c, s_) if p.dim() == 3 else (c[..., None], s_[..., None])
            return torch.stack([cc * d[..., 0] + ss * d[..., 1], ss * d[..., 0] - cc * d[..., 1]], -1)
        f = torch.zeros(B, n, OBS_DIM, device=dev)
        has = torch.zeros(B, n, dtype=torch.bool, device=dev)
        if obs.get("wrist") is not None:
            w, on = obs["wrist"], obs["wrist_on"].float()
            wf = torch.cat([rel(w), w[..., 2:]], -1) * on[..., None]               # (B,n,2,3)
            f[..., :6] = wf.reshape(B, n, 6) / torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device=dev)
            f[..., 6:8] = on
            has |= on.bool().any(-1)
        if obs.get("pelvis_xy") is not None:
            on = obs["pelvis_on"].float()
            dh = obs["pelvis_head"] - head0[:, None]
            f[..., 8:10] = rel(obs["pelvis_xy"]) * on[..., None] / 2.0
            f[..., 10:12] = torch.stack([torch.sin(dh), torch.cos(dh)], -1) * on[..., None]
            f[..., 12] = obs["pelvis_h"] * on
            f[..., 13] = on
            has |= on.bool()
        t = torch.arange(n, device=dev)[None].float() * dt[:, None]
        return torch.cat([f, _time_feat(t).expand(B, -1, -1)], -1), has

    def obs_residual(self, obs, base_tok, base_mv, pos_l, head_l):
        """(B,n,QRES_DIM): each frame's observation minus where its base pose (the interpolation of its known
        neighbours) puts it, in the base's heading frame; zeros where nothing is observed."""
        from fulldexart.priors.models.fk import orient
        from fulldexart.priors.models.motion import apply_move
        B, n = base_tok.shape[:2]
        out = base_tok.new_zeros(B, n, QRES_DIM)
        if obs is None:
            return out
        hb, tb, rb = self.charts.from_tokens(base_tok.reshape(B * n, *base_tok.shape[2:]))
        pb, headb = apply_move(pos_l, head_l, base_mv)
        c, s_ = torch.cos(headb), torch.sin(headb)
        def rot(d):                                                                # world xy -> base heading frame
            cc, ss = (c, s_) if d.dim() == 3 else (c[..., None], s_[..., None])
            return torch.stack([cc * d[..., 0] + ss * d[..., 1], ss * d[..., 0] - cc * d[..., 1]], -1)
        if obs.get("wrist") is not None:
            J = self.fk(orient(headb.reshape(-1), tb), rb).view(B, n, 22, 3)
            J = J + torch.cat([pb, hb.view(B, n, 1)], -1)[:, :, None]
            dw = obs["wrist"] - J[:, :, [20, 21]]                                  # (B,n,2,3)
            on = obs["wrist_on"].float()
            res = torch.cat([rot(dw[..., :2]), dw[..., 2:]], -1) * on[..., None]
            out[..., :6] = (res * 5.0).clamp(-10, 10).reshape(B, n, 6)            # 20 cm -> 1
            out[..., 6:8] = on
        if obs.get("pelvis_xy") is not None:
            on = obs["pelvis_on"].float()
            out[..., 8:10] = (rot(obs["pelvis_xy"] - pb) * 5.0).clamp(-10, 10) * on[..., None]
            dh = obs["pelvis_head"] - headb
            out[..., 10:12] = torch.stack([torch.sin(dh), 1 - torch.cos(dh)], -1) * on[..., None]
            out[..., 12] = ((obs["pelvis_h"] - hb.view(B, n)) * 5.0).clamp(-10, 10) * on
            out[..., 13] = on
        return out

    def inputs(self, tok, pos, head, stride, ctx, rank, valid, obs=None, *, neighbours=None):
        """tok (B,n,16,MAX_DIM), pos (B,n,2), head (B,n), stride (B,), ctx (B,C) raw, rank (B,n), valid (B,n)
        -> query hidden h (B,n,W), increments d (B,n,NM,MAX_DIM), prev (B,n,NM,MAX_DIM), scale (B,n,NM,MAX_DIM),
        left (B,n).  Frame q's density is conditioned on every frame of lower rank; it is predicted as a residual from
        the interpolation of its known neighbours (`left` and the nearest known frame on its right).  Rows with rank 0
        (frame 0) and padding carry garbage and must be masked."""
        B, n = tok.shape[:2]
        dev = tok.device
        dt = stride.float() / FPS
        pf = self.pose_feat(tok)                                                  # (B,n,60)
        t = torch.arange(n, device=dev)[None].float() * dt[:, None]
        rw = planar_move(pos[:, :1].expand(-1, n, -1), head[:, :1].expand(-1, n), pos, head)   # root in window frame
        cfeat = torch.cat([pf, _root_feat(rw), _time_feat(t)], -1)
        left, right = self.neighbours(rank, valid) if neighbours is None else neighbours
        has_r = right >= 0
        ri = right.clamp_min(0)
        g = lambda x, i: torch.gather(x, 1, i.view(B, n, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))  # noqa: E731
        pf_l, pf_r = g(pf, left), g(pf, ri)
        pos_l, head_l, pos_r, head_r = g(pos, left), g(head, left), g(pos, ri), g(head, ri)
        ar = torch.arange(n, device=dev)[None]
        gap_l = (ar - left).float() * dt[:, None]
        gap_r = torch.where(has_r, (ri - ar).float() * dt[:, None], torch.zeros_like(gap_l))
        rel_r = planar_move(pos_l, head_l, pos_r, head_r)
        hr = has_r.float()[..., None]
        qfeat = torch.cat([_time_feat(t), gap_l[..., None] * 2.0, torch.log(gap_l.clamp_min(1 / FPS) * FPS)[..., None] / 4.0,
                           gap_r[..., None] * 2.0, torch.log(gap_r.clamp_min(1 / FPS) * FPS)[..., None] / 4.0 * hr,
                           pf_l, ((pf_r - pf_l) * hr).clamp(-10, 10), _root_feat(rel_r) * hr, hr], -1)
        dl = (ar - left).clamp_min(1)
        # residual from the linear interpolation of the known neighbours; scale at the lag to the nearer one
        alpha = torch.where(has_r, dl.float() / (ri - left).clamp_min(1).float(), torch.zeros_like(gap_l))
        eff = torch.where(has_r, torch.minimum(dl, (ri - ar).clamp_min(1)), dl)
        lag = (eff * stride[:, None]).reshape(-1)
        scale = lag_interp(self.inc, lag).view(B, n, NM, -1)                      # (B,n,NM,MAX_DIM)
        tok_l = g(tok, left)
        self._iw = None
        base_tok = tok_l + alpha[..., None, None] * (g(tok, ri) - tok_l) * hr[..., None]
        base_mv = alpha[..., None] * rel_r * hr
        qfeat = torch.cat([qfeat, self.obs_residual(obs, base_tok, base_mv, pos_l, head_l)], -1)
        qb = self.query_budget(obs, rank, valid, pos, head, pos_l, head_l, base_mv, left, right)
        if qb is not None:
            qfeat = torch.cat([qfeat, qb], -1)
        c = (ctx - self.ctx_mu) / self.ctx_sd
        ofeat = ohas = None
        if obs is not None:
            ofeat, ohas = self.obs_features(obs, pos[:, 0], head[:, 0], n, dt)
        h = self.net.encode(cfeat, qfeat, c, dt, rank, valid, ofeat, ohas, self.window_prefix(obs, B),
                            self.query_extra(obs, base_tok, base_mv, pos_l, head_l, pos[:, 0], head[:, 0]))
        mv = planar_move(pos_l, head_l, pos, head)                                 # left -> q
        smv = scale[..., M_MOVE, :3]
        mvs = (mv - base_mv) / smv
        rlag = ((ri - left).clamp_min(1) * stride[:, None]).reshape(-1)
        srel = lag_interp(self.inc, rlag).view(B, n, NM, -1)[..., M_MOVE, :3]
        prev_mv = torch.where(has_r[..., None], rel_r / srel, torch.zeros_like(rel_r)).clamp(-20, 20)
        prev = self.motion_tokens(tok_l, prev_mv)
        d = self.motion_tokens(tok - base_tok, mvs) / scale
        d[..., M_MOVE, :3] = mvs
        self._base = (base_tok, base_mv)                                           # for sampling
        return h, d, prev, scale, left

    def sequence_nll(self, tok, lj, pos, head, stride, ctx, rank, valid, obs=None):
        """-> (B,n,NM) NLL (nats) of every frame given the frames of lower rank and the observations (rows of frame 0 /
        padding: 0)."""
        B, n = tok.shape[:2]
        h, d, prev, scale, _ = self.inputs(tok, pos, head, stride, ctx, rank, valid, obs)
        M = B * n
        nll = self.frame_nll(h.reshape(M, -1), d.reshape(M, NM, -1), prev.reshape(M, NM, -1), scale.reshape(M, NM, -1),
                             lj.reshape(M, -1)).view(B, n, NM)
        use = valid & (rank > 0)
        return nll * use[..., None].float()

    @torch.no_grad()
    def inbetween(self, A, B_, n, stride, ctx, temperature=1.0, known=None, order="dyadic", obs=None, project=False):
        """Sample the frames between A and B.  A, B_: dicts of (P,…) h (P,1) root height (trailing dim kept), tilt (P,2),
        rot (P,21,3), pos (P,2), head (P,); n frames including both ends at `stride` (P,).  known: optional dict frame
        index -> state dict of extra keyframes.
        order: "dyadic" (endpoints, then recursive midpoints), "forward", or "obs_first" (observed frames first, in
        midpoint order among themselves, then the rest; one order per window).
        obs: observations (wrist / wrist_on / optional wrist_rot (P,n,2,3,3) / pelvis_*), as in obs_features.
        project: observed pelvis values replace the sampled ones and a hinge-respecting two-bone IK (ik.project_wrists)
        puts observed wrists (and, with wrist_rot, hand orientations) on target; later frames condition on the projected
        frame.  -> dict of (P,n,…) h, tilt, rot, pos, head."""
        from fulldexart.priors.models.motion import apply_move
        P = A["h"].shape[0]
        dev = A["h"].device
        st = {k: torch.zeros(P, n, *A[k].shape[1:], device=dev) for k in A}
        fixed = {0: A, n - 1: B_}
        if known:
            fixed.update(known)
        for i, s_ in fixed.items():
            for k in st:
                st[k][:, i] = s_[k]
        base = dyadic_ranks(n, dev) if order in ("dyadic", "obs_first") else torch.arange(n, device=dev)
        pri = torch.full((P, n), 2, dtype=torch.long, device=dev)
        if order == "obs_first" and obs is not None:
            seen = torch.zeros(P, n, dtype=torch.bool, device=dev)
            if obs.get("wrist_on") is not None:
                seen |= obs["wrist_on"].any(-1)
            if obs.get("pelvis_on") is not None:
                seen |= obs["pelvis_on"]
            pri = torch.where(seen, torch.ones_like(pri), pri)
        fi = torch.tensor(sorted(fixed), device=dev)
        pri[:, fi] = 0
        key = pri * (n + 1) + base[None]
        order_rows = key.argsort(1)                                                # (P,n) frames in sampling order
        rank = order_rows.argsort(1)
        valid = torch.ones(P, n, dtype=torch.bool, device=dev)
        pr = torch.arange(P, device=dev)
        for k in range(len(fixed), n):
            q = order_rows[:, k]                                                   # (P,) the frame drawn, per window
            tok, _ = self.tokens(st["h"], st["tilt"], st["rot"])
            h, d, prev, scale, left = self.inputs(tok, st["pos"], st["head"], stride, ctx, rank, valid, obs)
            dq = self.net.sample_frame(h[pr, q], prev[pr, q], temperature)
            l = left[pr, q]
            base_tok, base_mv = self._base
            inc = dq * scale[pr, q]
            hq, tq, rq = self.charts.from_tokens(base_tok[pr, q] + self.motion_to_static(inc))
            pq, headq = apply_move(st["pos"][pr, l], st["head"][pr, l], base_mv[pr, q] + inc[:, M_MOVE, :3])
            if project and obs is not None:
                if obs.get("pelvis_on") is not None:
                    po = obs["pelvis_on"][pr, q]
                    pq = torch.where(po[:, None], obs["pelvis_xy"][pr, q], pq)
                    headq = torch.where(po, obs["pelvis_head"][pr, q], headq)
                    hq = torch.where(po[:, None], obs["pelvis_h"][pr, q, None], hq)
                if obs.get("wrist_on") is not None and bool(obs["wrist_on"][pr, q].any()):
                    from fulldexart.priors.models.ik import project_wrists
                    if getattr(self, "fk", None) is None:
                        from fulldexart.priors.models.fk import FK
                        self.fk = FK(str(dev)).to(dev)
                    tr = obs["wrist_rot"][pr, q] if obs.get("wrist_rot") is not None else None
                    rq, _ = project_wrists(self.fk, hq[:, 0], tq, rq, pq, headq, obs["wrist"][pr, q], obs["wrist_on"][pr, q], tr)
            st["h"][pr, q], st["tilt"][pr, q], st["rot"][pr, q], st["pos"][pr, q], st["head"][pr, q] = hq, tq, rq, pq, headq
        return st

    def query_budget(self, obs, rank, valid, pos, head, pos_l, head_l, base_mv, left, right):
        """Per-query budget features of subclasses (decoder.EEBridgePrior); none here."""
        return None

    def window_prefix(self, obs, B):
        """Window-level conditions added to the prefix token (none here; decoder.EEBridgePrior: budget, text)."""
        return None

    def query_extra(self, obs, base_tok, base_mv, pos_l, head_l, pos0, head0):
        """Per-query conditions added to the query tokens (B,n,W); none here."""
        return None

    @staticmethod
    def motion_to_static(m):
        """motion-block layout (P,NM,MAX_DIM) -> static tokens (P,16,MAX_DIM) (drops root_move)."""
        from fulldexart.priors.models.motion import M_STATIC
        from fulldexart.priors.models.fastgraph import dix                                         # a device index tensor, built once
        idx = dix([m_ for m_, sj in enumerate(M_STATIC) if sj >= 0], m.device)
        return m[:, idx]
