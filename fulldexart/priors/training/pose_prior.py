"""Training of the pose prior (fulldexart.priors.models.prior.Prior).

Batches of poses are drawn on the GPU by the balanced sampling weights of the training data; a share of them is mirrored
left / right, and each batch is scored in a random block order (any-order training). The loss is the exact NLL in nats,
summed over the blocks, with the wrist blocks masked for clips whose wrists are not trusted. Each validation reports the
validation NLL and known-failure probes; the checkpoint with the lowest validation NLL is kept
(fulldexart.priors.training.pose_prior_export adds its calibration tables).
"""
import json
import math
from pathlib import Path

import lightning as Lg
import numpy as np
import torch

from fulldexart.priors.models.model import NB
from fulldexart.priors.models.prior import Prior
from fulldexart.priors.models.state import BLOCK_NAMES, WRIST_BLOCKS, J, mirror_rot, mirror_tilt, quat_mul, quat_to_rotvec, rotvec_to_quat

PROBES = {  # name: (joint, axis in the joint's local frame, degrees, block)
    "elbow_sidebend_60": ("l_elbow", (0, 0, 1), 60, "elbow_l"),
    "knee_hyperext_30": ("l_knee", (1, 0, 0), -30, "knee_l"),
    "shoulder_twist_120": ("l_shoulder", (1, 0, 0), 120, "girdle_l"),
    "wrist_flex_100": ("l_wrist", (0, 0, 1), 100, "wrist_l"),
}


def load_split(path, device):
    z = np.load(path)
    t = lambda k, dt=torch.float32: torch.as_tensor(z[k], dtype=dt, device=device)  # noqa: E731
    return {"root_h": t("root_h"), "root_tilt": t("root_tilt"), "rot": t("rot"), "ctx": t("ctx"),
            "wrist_ok": t("wrist_ok", torch.bool), "group": t("group", torch.long), "weight": t("weight", torch.float64)}


def masked_mean(nll, wrist_ok):
    """Per-block mean over the batch with the wrist blocks masked for untrusted clips."""
    m = torch.ones_like(nll)
    m[:, WRIST_BLOCKS] = wrist_ok[:, None].float()
    return (nll * m).sum(0) / m.sum(0).clamp_min(1)


def probes(prior, val, n=2048):
    """Known failures: one joint of n random validation poses rotated out of its range. Per probe, the median NLL increase
    of the joint's block and the share of the real poses' block NLLs below the perturbed ones."""
    idx = torch.randperm(len(val["rot"]), device=val["rot"].device)[:n]
    b = {k: v[idx] for k, v in val.items() if k != "weight"}
    base = prior.block_nll(b["root_h"], b["root_tilt"], b["rot"], b["ctx"])
    out = {}
    for name, (jn, ax, deg, blk) in PROBES.items():
        rot = b["rot"].clone()
        d = torch.tensor(ax, dtype=torch.float32, device=rot.device) * math.radians(deg)
        q = quat_mul(rotvec_to_quat(rot[:, J[jn]]), rotvec_to_quat(d.expand(len(rot), 3)))   # local perturbation
        rot[:, J[jn]] = quat_to_rotvec(q)
        p = prior.block_nll(b["root_h"], b["root_tilt"], rot, b["ctx"])
        k = BLOCK_NAMES.index(blk)
        out[f"{name}_dnll"] = float((p[:, k] - base[:, k]).median())
        out[f"{name}_pct"] = float((base[:, k][None, :] < p[:, k][:, None]).float().mean())
    return out


def train(data, out, cfg, device, seed=0):
    """Train on the pose arrays in `data` (train.npz, val.npz, meta.json) with the settings `cfg`
    (configs/training/pose_prior.yaml); writes the best checkpoint to `out` (.pt) and returns its path."""
    torch.manual_seed(seed)
    data, out = Path(data), Path(out)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    dev = torch.device(device)
    bs = cfg["bs"]
    tr, va = load_split(data / "train.npz", dev), load_split(data / "val.npz", dev)
    out.parent.mkdir(parents=True, exist_ok=True)
    args = {**cfg, "seed": seed}

    class Module(Lg.LightningModule):
        def __init__(self):
            super().__init__()
            self.prior = Prior(meta, width=cfg["width"], depth=cfg["depth"], heads=cfg["heads"], K=cfg["K"],
                               dropout=cfg["dropout"])
            self.best = float("inf")

        def train_dataloader(self):
            return torch.utils.data.DataLoader(range(cfg["steps"] * 1000), batch_size=1000)      # step counter only

        def on_train_start(self):
            torch.manual_seed(seed)                       # the batch stream starts from the seed

        def training_step(self, _, i):
            idx = torch.multinomial(tr["weight"].float(), bs, replacement=True)
            rot, tilt = tr["rot"][idx], tr["root_tilt"][idx]
            if cfg["mirror_p"] > 0:
                m = torch.rand(bs, device=dev) < cfg["mirror_p"]
                rot = torch.where(m[:, None, None], mirror_rot(rot), rot)
                tilt = torch.where(m[:, None], mirror_tilt(tilt), tilt)
            order = torch.randperm(NB, device=dev) if torch.rand(()) < cfg["any_order_p"] else None
            nll = self.prior.block_nll(tr["root_h"][idx], tilt, rot, tr["ctx"][idx], order, cfg["noise"])
            loss = masked_mean(nll, tr["wrist_ok"][idx]).sum()
            if i % 500 == 0:
                print(f"step {i}: train nll {float(loss):.3f}", flush=True)
            return loss

        def on_train_batch_end(self, outputs, batch, i):
            step = int(self.global_step)
            if step % cfg["val_every"] == 0 or step == cfg["steps"]:
                self.evaluate(step)

        @torch.no_grad()
        def evaluate(self, step):
            self.prior.eval()
            nlls = []
            for s in range(0, len(va["rot"]), 16384):
                sl = slice(s, s + 16384)
                nlls.append(self.prior.block_nll(va["root_h"][sl], va["root_tilt"][sl], va["rot"][sl], va["ctx"][sl]))
            nll = torch.cat(nlls)
            val = float(masked_mean(nll, va["wrist_ok"]).sum())
            m = torch.ones_like(nll); m[:, WRIST_BLOCKS] = va["wrist_ok"][:, None].float()
            tot = (nll * m).sum(1)
            w = va["weight"].to(tot.dtype)
            pr = ", ".join(f"{k}={v:.2f}" for k, v in probes(self.prior, va).items() if k.endswith("_dnll"))
            print(f"step {step}: val nll {val:.3f}  wnll {float((tot * w).sum() / w.sum()):.3f}  probes {pr}", flush=True)
            if val < self.best:
                self.best = val
                torch.save({"state_dict": self.prior.state_dict(), "meta": meta, "args": args, "step": step, "val_nll": val}, out)
            self.prior.train()

        def configure_optimizers(self):
            opt = torch.optim.AdamW(self.prior.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.03,
                                                      anneal_strategy="cos")
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

    trainer = Lg.Trainer(max_steps=cfg["steps"], accelerator="gpu", devices=[dev.index or 0], logger=False,
                         enable_checkpointing=False, gradient_clip_val=1.0, enable_progress_bar=False)
    trainer.fit(Module())
    return out
