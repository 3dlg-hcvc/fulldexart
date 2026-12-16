"""Training of one plan level of the motion prior (fulldexart.priors.models.plan_model.ARLevel).

Windows of 61 frames at stride 1 (mirrored half the time). The level draws the frames at multiples of its spacing s that
the coarser level (spacing S) does not fix, left to right, each a mixture over its residual from the Hermite curve to the
next known frame. Each window prescribes quantities drawn from the decoder's training prior of tasks (pelvis, feet, wrists,
full-body key frames on random frames), which the plan keeps exactly; the loss is the exact NLL per frame of the free
channels. Body levels see noisy versions of their own history frames (hist_noise, times a typical step) and learn to
steer drifts back. The saved weights are an exponential moving average; the checkpoint with the lowest validation NLL
(fixed validation windows and tasks) is kept.
"""
import copy
import json
import math
import time
from pathlib import Path

import torch

from fulldexart.priors.models.plan_model import ARLevel, PlanFM
from fulldexart.priors.models.fk import FK
from fulldexart.priors.models.motion import mirror_world
from fulldexart.priors.models.decoder import load_ee_prior, normalize_obs
from fulldexart.priors.models.state import mirror_rot, mirror_tilt
from .motion_decoder import draw_obs
from .windows import load_split, mirror_mask, sample_windows


def windows(D, B, n, gen, clips=False):
    """B windows of n frames at stride 1 (mirrored half the time, as the decoder's) -> state dict (B,n,...), ctx (and with
    clips their clip indices, the window dict and the mirror flags)."""
    got, ctx, cl, ws, ms, tot = [], [], [], [], [], 0
    while tot < B:
        w = sample_windows(D, 2 * B, max(96, n - 1), gen, strides=(1,), n_fixed=n, target=False)
        keep = w["n"] >= n
        w = {k: v[keep] for k, v in w.items()}
        mir = mirror_mask(D, w, 0.5, gen)
        idx = w["idx"][:, :n]
        rh, tl, rot, pos, head = D["root_h"][idx], D["root_tilt"][idx], D["rot"][idx], D["pos"][idx], D["heading"][idx]
        rot = torch.where(mir[:, None, None, None], mirror_rot(rot), rot)
        tl = torch.where(mir[:, None, None], mirror_tilt(tl), tl)
        mp, mh = mirror_world(pos, head)
        pos = torch.where(mir[:, None, None], mp, pos)
        head = torch.where(mir[:, None], mh, head)
        got.append({"h": rh, "tilt": tl, "rot": rot, "pos": pos, "head": head}); ctx.append(D["ctx"][w["clip"]]); cl.append(w["clip"])
        ws.append(w); ms.append(mir)
        tot += len(idx)
    s = {k: torch.cat([g[k] for g in got])[:B] for k in got[0]}
    if not clips:
        return s, torch.cat(ctx)[:B]
    wd = {k: torch.cat([w_[k] for w_ in ws])[:B] for k in ws[0] if torch.is_tensor(ws[0][k]) and ws[0][k].dim() > 0}
    return s, torch.cat(ctx)[:B], torch.cat(cl)[:B], wd, torch.cat(ms)[:B]


def task_obs(ee, fk, D, s, clip, gen, whole_p, sparse_p):
    """The decoder's training prior of tasks on plan windows: prescribed quantities from the real motion, as a decoder
    observation dict (normalize_obs)."""
    B, n = s["pos"].shape[:2]
    tok, _ = ee.tokens(s["h"].reshape(B, n, 1), s["tilt"], s["rot"])
    o = draw_obs(ee, fk, tok, s["pos"], s["head"], torch.ones(B, n, dtype=torch.bool, device=tok.device), gen,
                         D["wrist_ok"][clip], torch.ones(B, dtype=torch.long, device=tok.device), None, whole_p=whole_p,
                         sparse_p=sparse_p)
    return normalize_obs(o, B, n, tok.device)


def ends(s, n):
    return {k: v[:, 0] for k, v in s.items()}, {k: v[:, n - 1] for k, v in s.items()}


def train(data, decoder, out, cfg, device, seed=0):
    """Train one level on the motion arrays in `data` (train.npz, val.npz) with the settings `cfg` (configs/training/
    plan_model.yaml, the shared settings and the level's); `decoder`: the decoder weights whose task prior the windows
    draw (None: the released decoder). Writes the best checkpoint to `out` (.pt) and returns its path."""
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data, out = Path(data), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tr = load_split(data / "train.npz", dev)
    va = load_split(data / "val.npz", dev)
    n, s_, S_ = cfg["n"], cfg["s"], cfg["S"] or cfg["n"] - 1
    gen = torch.Generator(dev).manual_seed(seed)
    tmp = PlanFM(n, 32, 1, 2, ctx_dim=tr["ctx"].shape[1]).to(dev)
    with torch.no_grad():                    # the scale of the residuals, per channel
        rs, rends = [], []
        for _ in range(16):
            s, c = windows(tr, 512, n, gen)
            A, B = ends(s, n)
            cnd = tmp.condition(A, B, c)
            rs.append(tmp.encode(s, cnd))                               # raw residuals of frames 1..n-2
            rends.append(cnd["r_end"] if cnd["r_end"] is not None else torch.zeros_like(rs[-1][:, 0]))
        r = torch.cat(rs)
        scale = torch.ones(n, r.shape[-1], device=dev)
        scale[1:-1] = (r.std((0, 1))[None].expand(n - 2, -1)).clamp_min(1e-4)
        Xr = torch.cat([torch.zeros_like(r[:, :1]), r, torch.cat(rends)[:, None]], 1)   # all frames, raw
        hl = ARLevel(n, s_, S_, 32, 1, 2, ctx_dim=tr["ctx"].shape[1]).to(dev)
        free_ = (~hl.known[1:]).nonzero()[:, 0] + 1
        res_ = hl._cw(Xr[:, hl.fr[free_]] - hl._hermite(Xr, free_.tolist()))
        dscale = res_.std((0, 1)).clamp_min(1e-4)                           # the residual from the Hermite curve
    print("residual scale (mid-window), per channel:", " ".join(f"{x:.4f}" for x in scale[n // 2].tolist()), flush=True)
    print("change scale:", " ".join(f"{x:.4f}" for x in dscale.tolist()), flush=True)
    model = ARLevel(n, s_, S_, cfg["width"], cfg["depth"], cfg["heads"], ctx_dim=tr["ctx"].shape[1], scale=scale, dscale=dscale,
                    K=cfg["K"]).to(dev)
    model.hist_noise = cfg["hist_noise"]                                    # training only: the average evaluates clean
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    print(f"params {sum(p_.numel() for p_ in model.parameters()) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=cfg["lr"], weight_decay=0.01, betas=(0.9, 0.99))
    steps = cfg["steps"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 1000) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, k / steps)))))
    gv = torch.Generator(dev).manual_seed(1234)                             # fixed validation windows and tasks
    ee_ = load_ee_prior(decoder, dev).eval()
    for p_ in ee_.parameters():
        p_.requires_grad_(False)
    fk_ = FK(dev).to(dev)
    sv, cv, clv, wv, mv = windows(va, 512, n, gv, clips=True)
    with torch.no_grad():
        obs_v = task_obs(ee_, fk_, va, sv, clv, gv, cfg["whole_p"], cfg["sparse_p"])
    Av, Bv = ends(sv, n)
    best, t0 = float("inf"), time.time()
    args = {**cfg, "seed": seed}

    def val_loss(m):
        """Exact NLL per frame of the validation windows (nats)."""
        with torch.no_grad():
            cond = m.condition(Av, Bv, cv)
            x1 = m.encode(sv, cond)
            cond["tobs"] = m.task_obs(obs_v, cond, x_real=x1)
            return float(m.nll_x(x1, cond).mean() / (n - 2))

    def presc_err(m, k=256):
        """Largest deviation from a prescribed value in the plans drawn for k validation windows (0: kept exactly)."""
        with torch.no_grad():
            cond = m.condition({kk: v[:k] for kk, v in Av.items()}, {kk: v[:k] for kk, v in Bv.items()}, cv[:k])
            cond["tobs"] = m.task_obs({kk: (v[:k] if torch.is_tensor(v) and v.dim() > 0 else v) for kk, v in obs_v.items()}, cond)
            X = m.fill(m.dense(m.encode({kk: v[:k] for kk, v in sv.items()}, cond), cond), cond)
            om = cond["tobs"]["om"]
            return float((X * m.scale[1] - cond["tobs"]["ov"]).abs()[om].max()) if bool(om.any()) else 0.0

    for step in range(1, steps + 1):
        model.train()
        with torch.no_grad():
            s, c, cl, wtr, mtr = windows(tr, cfg["batch"], n, gen, clips=True)
            A, B = ends(s, n)
            cond = model.condition(A, B, c)
            x1 = model.encode(s, cond)
            ob_t = task_obs(ee_, fk_, tr, s, cl, gen, cfg["whole_p"], cfg["sparse_p"])
            cond["tobs"] = model.task_obs(ob_t, cond, x_real=x1)
        loss = model.nll_x(x1, cond).mean() / (n - 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        with torch.no_grad():
            d = min(cfg["ema"], (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                if pm.requires_grad:
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} gn {gn.item():.2f} lr {sch.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        if step % cfg["val_every"] == 0 or step == steps:
            rec = {"step": step, "val": val_loss(ema), "val_raw": val_loss(model)}
            if step % cfg["eval_every"] == 0 or step == steps:
                rec["gen_presc_err"] = presc_err(ema)
            print("VAL " + json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rec.items()}), flush=True)
            if rec["val"] < best:
                best = rec["val"]
                torch.save({"args": model.args, "state_dict": model.state_dict(), "ema": ema.state_dict(), "step": step,
                            "val": rec["val"], "train_args": args}, out)
    return out
