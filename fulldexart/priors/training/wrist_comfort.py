"""Training of the wrist comfort model (fulldexart.priors.models.wrist_comfort).

Samples are frames of clips with trusted wrists, drawn by the balanced run mass: the hand of one side of the body or of its
sagittal mirror image, in the body's heading frame, with the body context and whether the feet are planted (every ankle and
foot joint moves slower than 0.15 m/s horizontally over +-0.1 s). The model with the lowest validation NLL is kept; its
calibration table holds the sorted NLL of held-out planted hands.
"""
import json
from pathlib import Path

import torch

from fulldexart.priors.models.fk import FK, orient
from fulldexart.priors.models.wrist_comfort import HandComfort, heading_frame, quat_to_rotmat, rotmat_to_quat
from fulldexart.priors.models.motion import mirror_world
from fulldexart.priors.models.state import mirror_rot, mirror_tilt, quat_to_rotvec, rotvec_to_quat
from .windows import load_split

FEET = [7, 8, 10, 11]


def sample(D, B, gen, fk, trusted_only=True, mirror_p=0.5):
    """-> heading-frame hand pose p (B,3), Rrel (B,3,3), ctx (B,8), planted (B,) bool, side (B,) (0 right, 1 left),
    plus the left hand for the mirror check."""
    dev = D["rot"].device
    mass = D["run_mass"].float() * (D["wrist_ok"][D["run_clip"]].float() if trusted_only else 1.0)
    r = torch.multinomial(mass, B, replacement=True, generator=gen)
    st, L = D["run_start"][r], D["run_len"][r]
    i = st + (torch.rand(B, device=dev, generator=gen) * L.float()).long().clamp(max=L - 1)
    im, ip = torch.maximum(i - 3, st), torch.minimum(i + 3, st + L - 1)
    idx = torch.stack([im, i, ip], 1)                                        # (B,3)
    rot, tilt, pos, head, h = D["rot"][idx], D["root_tilt"][idx], D["pos"][idx], D["heading"][idx], D["root_h"][idx][..., 0]
    m = torch.rand(B, device=dev, generator=gen) < mirror_p
    rot = torch.where(m[:, None, None, None], mirror_rot(rot), rot)
    tilt = torch.where(m[:, None, None], mirror_tilt(tilt), tilt)
    mp, mh = mirror_world(pos, head)
    pos = torch.where(m[:, None, None], mp, pos); head = torch.where(m[:, None], mh, head)
    go = orient(head.reshape(-1), tilt.reshape(-1, 2))
    J, G = fk(go, rot.reshape(-1, 21, 3), rotations=True)
    J = J.view(B, 3, 22, 3) + torch.cat([pos, h[..., None]], -1)[:, :, None]
    G = G.view(B, 3, 22, 3, 3)
    f = J[:, :, FEET]
    speed = (f[:, 2, :, :2] - f[:, 0, :, :2]).norm(dim=-1) / ((ip - im).clamp_min(1).float()[:, None] / 30.0)
    planted = (speed < 0.15).all(-1)
    side = (torch.rand(B, device=dev, generator=gen) < 0.5).long()
    ar = torch.arange(B, device=dev)
    jt = 21 - side
    p, Rrel = heading_frame(J[ar, 1, jt], G[ar, 1, jt], pos[:, 1], head[:, 1])
    pr, Rr = heading_frame(J[:, 1, 21], G[:, 1, 21], pos[:, 1], head[:, 1])
    pl, Rl = heading_frame(J[:, 1, 20], G[:, 1, 20], pos[:, 1], head[:, 1])
    return p, Rrel, D["ctx"][D["run_clip"][r]], planted, side, (pr, Rr, pl, Rl)


def train(data, out, cfg, device, seed=0):
    """Train on the motion arrays in `data` (train.npz, val.npz, meta.json) with the settings `cfg`
    (configs/training/wrist_comfort.yaml); writes the calibrated model to `out` (.pt) and returns its path."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    data, out = Path(data), Path(out)
    mmeta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    tr, va = (load_split(data / f"{s}.npz", dev) for s in ("train", "val"))
    fk = FK(dev).to(dev)
    g = torch.Generator(device=dev); g.manual_seed(1)
    with torch.no_grad():
        # mirror reflection in the heading frame: the right hand of the mirrored body vs the left hand of the original
        pR, RR = sample(va, 4096, torch.Generator(device=dev).manual_seed(7), fk, mirror_p=1.0)[-1][:2]
        pL, RL = sample(va, 4096, torch.Generator(device=dev).manual_seed(7), fk, mirror_p=0.0)[-1][2:]
        best = None
        for M in (torch.diag(torch.tensor([-1.0, 1.0, 1.0])), torch.diag(torch.tensor([1.0, -1.0, 1.0]))):
            M = M.to(dev)
            ep = (pR - pL @ M.T).norm(dim=-1)
            er = torch.rad2deg(quat_to_rotvec(rotmat_to_quat((M @ RL @ M).transpose(-1, -2) @ RR)).norm(dim=-1))
            err = float(ep.mean() * 100 + er.mean())
            print(f"reflection {M.diag().tolist()}: position residual {float(ep.mean()) * 100:.2f} cm (max {float(ep.max()) * 100:.2f}), "
                  f"rotation residual {float(er.mean()):.2f} deg (max {float(er.max()):.2f})", flush=True)
            if best is None or err < best[0]:
                best = (err, M)
        # the neutral skeleton is not exactly left/right symmetric: residuals of a few mm / a degree remain
        if best[0] >= 3.0:
            raise RuntimeError("no reflection maps the mirrored body's right hand onto the left hand")
        # feature statistics and the mean hand orientation per side
        p, Rrel, _, _, side, _ = sample(tr, 200000, g, fk)
        q = rotmat_to_quat(Rrel)
        qms = []
        for sd_ in (0, 1):
            qs = q[side == sd_]
            qs = torch.where((qs @ qs[0]) [:, None] < 0, -qs, qs)                # one hemisphere before averaging
            qm = qs.mean(0); qms.append(qm / qm.norm())
        q0 = torch.stack(qms)
        R0 = quat_to_rotmat(q0[side])
        v = quat_to_rotvec(rotmat_to_quat(R0.transpose(-1, -2) @ Rrel))
        x = torch.cat([p, v], -1)
        print(f"hand rotation from its side's mean: median {float(torch.rad2deg(v.norm(dim=-1)).median()):.1f} deg, "
              f"p99 {float(torch.quantile(torch.rad2deg(v.norm(dim=-1)), 0.99)):.1f} deg", flush=True)
    meta = {"feat_mu": x.mean(0).tolist(), "feat_sd": x.std(0).tolist(), "q0": q0.tolist(), "mirror": best[1].tolist(),
            "ctx_mu": mmeta["ctx_mu"], "ctx_sd": mmeta["ctx_sd"], "calib": []}
    model = HandComfort(meta, cfg["transforms"], tuple(cfg["hidden"]), cfg["bins"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.03)
    out.parent.mkdir(parents=True, exist_ok=True)
    gv = torch.Generator(device=dev); gv.manual_seed(2)
    with torch.no_grad():
        V = sample(va, 50000, gv, fk)[:5]
    bestv = float("inf")
    args = {**cfg, "seed": seed}
    for step in range(1, cfg["steps"] + 1):
        p, Rrel, ctx, pl, sd_, _ = sample(tr, cfg["bs"], g, fk)
        if cfg["noise_pos"] > 0:
            p = p + torch.randn_like(p) * cfg["noise_pos"]
        if cfg["noise_rot"] > 0:
            Rrel = Rrel @ quat_to_rotmat(rotvec_to_quat(torch.randn(len(p), 3, device=dev) * cfg["noise_rot"]))
        loss = model.nll_rel(p, Rrel, ctx, pl, sd_).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if step % 1000 == 0 or step == cfg["steps"]:
            with torch.no_grad():
                nv = torch.cat([model.nll_rel(*(v_[s:s + 10000] for v_ in V)) for s in range(0, 50000, 10000)])
            vp, va_ = float(nv[V[3]].mean()), float(nv.mean())
            print(f"step {step}: train {float(loss):.3f}  val planted {vp:.3f}  val all {va_:.3f}", flush=True)
            if va_ < bestv:
                bestv = va_
                torch.save({"state_dict": model.state_dict(), "meta": meta, "args": args, "step": step}, out)
    # calibration on held-out planted hands (val)
    ck = torch.load(out, map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"]); model.eval()
    with torch.no_grad():
        C = sample(va, 100000, torch.Generator(device=dev).manual_seed(3), fk)[:5]
        nc = model.nll_rel(*(c_[C[3]] for c_ in C))
        meta["calib"] = torch.sort(nc)[0][:: max(1, len(nc) // 20000)].tolist()
    ck["meta"] = meta
    torch.save(ck, out)
    return out
