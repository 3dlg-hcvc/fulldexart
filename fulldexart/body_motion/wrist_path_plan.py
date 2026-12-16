"""Waypoints of the wrist for the reach and the release that stay clear of the scene."""

from __future__ import annotations
import numpy as np


def _grad(sdf, p):
    import torch

    q = np.stack([p + 0.004 * np.eye(3)[k] for k in range(3)] + [p - 0.004 * np.eye(3)[k] for k in range(3)])
    with torch.no_grad():
        v = sdf(torch.tensor(q, dtype=torch.float32)).cpu().numpy()
    return (v[:3] - v[3:]) / 0.008


def _capsule_sdf(sdf, dirs, hand_len):
    import torch

    s_ = np.linspace(0.0, hand_len, 5)

    def f(P, idx):
        P = np.asarray(P, float)
        Q = P[:, None] + s_[None, :, None] * np.asarray(dirs, float)[np.asarray(idx)][:, None]
        with torch.no_grad():
            d = sdf(torch.tensor(Q.reshape(-1, 3), dtype=torch.float32)).cpu().numpy().reshape(len(P), -1)
        return d.min(1)

    return f


def plan(
    sdf,
    start,
    goal,
    clearance_m=0.05,
    approach_m=0.08,
    samples=24,
    iters=40,
    step=0.6,
    hand_dirs=None,
    hand_len=0.0,
    solver="band",
    init_band=None,
):
    import torch

    (start, goal) = (np.asarray(start, float), np.asarray(goal, float))
    t = np.linspace(0.0, 1.0, samples + 1)
    band = start[None] * (1 - t)[:, None] + goal[None] * t[:, None]
    if init_band is not None:
        ib = np.asarray(init_band, np.float64)
        if ib.shape == band.shape:
            band = ib.copy()
            (band[0], band[-1]) = (start, goal)
    cap = None
    if hand_dirs is not None and hand_len > 0:
        hd = np.asarray(hand_dirs, float)
        if len(hd) == 2:
            hd = hd[0][None] * (1 - t)[:, None] + hd[1][None] * t[:, None]
        hd = hd / np.linalg.norm(hd, axis=1, keepdims=True).clip(1e-09)
        cap = _capsule_sdf(sdf, hd, hand_len)
        idx_all = np.arange(samples + 1)
        sdf_band = lambda B: cap(B, idx_all)

        def grad_i(i, p, h=0.004):
            q = np.stack([p + h * np.eye(3)[k] for k in range(3)] + [p - h * np.eye(3)[k] for k in range(3)])
            v = cap(q, np.full(6, i))
            return (v[:3] - v[3:]) / (2 * h)
    else:

        def sdf_band(B):
            with torch.no_grad():
                return sdf(torch.tensor(B, dtype=torch.float32)).cpu().numpy()

        def grad_i(i, p):
            return _grad(sdf, p)

    along = np.linalg.norm(goal - start)
    need = np.clip((1 - t) * along / max(approach_m, 1e-06), 0.0, 1.0) * clearance_m
    worst0 = None
    fine = solver == "fine_band"
    n_it = int(iters) * (3 if fine else 1)
    for it in range(n_it):
        d = sdf_band(band)
        viol = np.clip(need - d, 0.0, None)
        if worst0 is None:
            worst0 = float(viol.max())
        if viol.max() <= 0.001:
            break
        for i in range(1, samples):
            if viol[i] > 0:
                g = grad_i(i, band[i])
                n = np.linalg.norm(g)
                if n > 1e-06:
                    band[i] += step * viol[i] * g / n
        if fine:
            band[1:-1] = 0.75 * band[1:-1] + 0.125 * (band[:-2] + band[2:])
        else:
            band[1:-1] = 0.5 * band[1:-1] + 0.25 * (band[:-2] + band[2:])
    bumps = 0
    if fine:
        for _ in range(12):
            d = sdf_band(band)
            viol = np.clip(need - d, 0.0, None)
            bad = np.nonzero(viol[1:-1] > 0.001)[0] + 1
            if len(bad) == 0:
                break
            gs = []
            for i in bad:
                g = grad_i(i, band[i])
                n = np.linalg.norm(g)
                if n > 1e-06:
                    gs.append(g / n)
            if not gs:
                break
            u = np.mean(gs, 0)
            u /= max(np.linalg.norm(u), 1e-09)
            (a, b) = (int(bad.min()), int(bad.max()))
            m = max(2, b - a + 1)
            w = np.zeros(samples + 1)
            for i in range(1, samples):
                if a <= i <= b:
                    w[i] = 1.0
                elif a - m <= i < a:
                    w[i] = 0.5 - 0.5 * np.cos(np.pi * (i - (a - m)) / m)
                elif b < i <= b + m:
                    w[i] = 0.5 - 0.5 * np.cos(np.pi * (b + m - i) / m)
            band = band + (1.1 * float(viol.max()) + 0.002) * w[:, None] * u[None]
            bumps += 1
    d = sdf_band(band)
    info = dict(
        hand_len_m=float(hand_len) if cap is not None else None,
        iterations=it + 1,
        worst_violation_before_mm=round(1000 * worst0, 1),
        worst_violation_after_mm=round(1000 * float(np.clip(need - d, 0, None).max()), 1),
        min_clearance_mm=round(1000 * float(d[:-2].min()) if samples > 2 else float("nan"), 1),
        length_m=round(float(np.linalg.norm(np.diff(band, axis=0), axis=1).sum()), 3),
        solver=solver,
        bumps=bumps,
        straight_m=round(float(along), 3),
    )
    return (band, info)


def eased_waypoints(band, frames):
    seg = np.linalg.norm(np.diff(band, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1]) + 1e-12
    out = []
    for f in range(6, frames, 6):
        u = f / frames
        s_ = L * (3 * u * u - 2 * u**3)
        out.append((f, np.array([np.interp(s_, cum, band[:, k]) for k in range(3)])))
    return out
