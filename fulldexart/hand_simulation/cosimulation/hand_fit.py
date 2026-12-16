"""The deformable hand placed on the body's hand: MANO parameters whose skin matches the body's hand."""

import numpy as np
import torch

from fulldexart.hand_simulation.deformable_hand import settle as ST

M_LEFT = np.array([-1.0, 1.0, 1.0])


def root_position(transl, is_rhand, J0):
    """The MANO root joint in world coordinates from the settle's translation convention (a left hand: the mirrored model)."""
    return (J0 if is_rhand else M_LEFT * J0) + np.asarray(transl, float)


def convert(V_target, go, hp, tr, pins, is_rhand, scale, steps=(60, 120), pin_weight=10.0, prior=20.0, device='cuda'):
    """MANO parameters whose skin best matches 778 target vertices (the body's hand in MANO order), the pinned vertices
    weighted: first the rigid placement, then the placement and the fingers with a pose prior. Starts from (go, hp, tr); returns
    (go, hp, tr, report)."""
    sm = ST.skin_model()
    f32 = dict(dtype=torch.float32, device=device)
    rows = torch.as_tensor(np.asarray(sm['mano_rows'], np.int64), device=device)
    X = torch.tensor(sm['X'], **f32)[rows]
    W = torch.tensor(sm['W'], **f32)[rows]
    J = torch.tensor(sm['J'], **f32)
    parents = [int(p) for p in sm['parents']]
    Mx = torch.tensor(M_LEFT, **f32)
    sgn = torch.tensor([1.0, -1.0, -1.0], **f32)

    def rod(v):
        th = torch.sqrt((v**2).sum(1, keepdim=True) + 1e-16)
        k = v / th
        z = torch.zeros_like(k[:, 0])
        K = torch.stack(
            [
                torch.stack([z, -k[:, 2], k[:, 1]], -1),
                torch.stack([k[:, 2], z, -k[:, 0]], -1),
                torch.stack([-k[:, 1], k[:, 0], z], -1),
            ],
            1,
        )
        s, c = (torch.sin(th)[..., None], torch.cos(th)[..., None])
        return torch.eye(3, **f32) + s * K + (1 - c) * (K @ K)

    def hand(g, h, t):
        g_, h_, t_ = (g.reshape(3), h.reshape(15, 3), t.reshape(3))
        if not is_rhand:
            g_, h_, t_ = (g_ * sgn, h_ * sgn, t_ * Mx)
        rel = rod(torch.cat([g_[None], h_]))
        Xr = X
        Rw, Tw = ([None] * 16, [None] * 16)
        for j in range(16):
            p = parents[j]
            if p < 0:
                Rw[j], Tw[j] = (rel[j], J[j] + t_)
            else:
                Rw[j], Tw[j] = (Rw[p] @ rel[j], Rw[p] @ (J[j] - J[p]) + Tw[p])
        Rw, Tw = (torch.stack(Rw), torch.stack(Tw))
        x = torch.einsum('pj,pja->pa', W, torch.einsum('jab,pjb->pja', Rw, Xr[:, None, :] - J[None]) + Tw[None])
        x = Tw[0] + scale * (x - Tw[0])
        return x * Mx if not is_rhand else x

    T = torch.tensor(np.asarray(V_target, float), **f32)
    P = torch.as_tensor(np.asarray(pins, np.int64), device=device)
    hp0 = torch.tensor(np.asarray(hp, float).reshape(-1), **f32)
    g = torch.tensor(np.asarray(go, float).reshape(-1), **f32).requires_grad_(True)
    h = hp0.clone().requires_grad_(True)
    t = torch.tensor(np.asarray(tr, float).reshape(-1), **f32).requires_grad_(True)
    opt = torch.optim.Adam([g, t], lr=0.02)
    for _ in range(steps[0]):
        opt.zero_grad()
        loss = ((hand(g, h, t) - T) ** 2).sum(1).mean() * 1000000.0
        loss.backward()
        opt.step()
    opt = torch.optim.Adam([g, t, h], lr=0.008)
    for _ in range(steps[1]):
        opt.zero_grad()
        d2 = ((hand(g, h, t) - T) ** 2).sum(1) * 1000000.0
        loss = d2.mean() + pin_weight * d2[P].mean() + prior * ((h - hp0) ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        e = (hand(g, h, t) - T).norm(dim=1).cpu().numpy() * 1000.0
    rep = dict(
        rmse_mm=float(np.sqrt((e**2).mean())),
        pin_rmse_mm=float(np.sqrt((e[np.asarray(pins)] ** 2).mean())),
        max_mm=float(e.max()),
    )
    return (
        g.detach().cpu().numpy().astype(float),
        h.detach().cpu().numpy().astype(float),
        t.detach().cpu().numpy().astype(float),
        rep,
    )


def _hand(go, hp, tr):
    return dict(global_orient=np.asarray(go, float), hand_pose=np.asarray(hp, float).reshape(-1), transl=np.asarray(tr, float))
