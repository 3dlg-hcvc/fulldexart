"""Task-wrench physics of an opposition chord with the pads as patches (wrench_physics.wrench_scores at a centre of pressure).

wrench_scores puts each pad's whole force at one point. A pad is a patch (chord_reach.PATCH, the radius its soft-finger
torsion uses): pressing on a flat face, its pressure can sit anywhere on the part of the patch the surface supports, so the
contact force acts at a centre of pressure within it. Thumb and index across a knob's fin, each pressing harder on the
opposite half of its pad, turn the knob by a couple of their normal forces with no load on the axle; at a point that couple
does not exist and only friction (lever: half the fin's thickness) or a push at the fin's end (loading the axle) turns it.
The search of wrench_scores (the split of the grip between the contacts, the samples of each friction cone) also runs over
each contact's centre of pressure: the pad's centre, or offsets of half and the whole patch radius along the tangent
direction that turns the part (n x axis) and across it, each kept only where the surface supports it (a surface sample
there within the pad's compliance of the tangent plane, facing the same way: the flat-seat test of
placement.patch_support). The force at a centre of pressure acts in the friction cone of the surface there (that
sample's point and normal): on a flat face the pad's pressure shifts along the face and makes a couple; on a round body (a
knob's cylinder about its own axis) every normal still points through the axis, so shifting gains nothing and only friction
turns it. The centre itself is always a candidate, so a chord never scores below wrench_scores; a prismatic joint gains
nothing (its effort does not depend on where the force acts) and is scored by wrench_scores unchanged.

price: the grip taken is the one best for the whole chord score, not the strongest raw wrench (a grip slightly stronger but
leaning on friction is charged for that friction by the task terms). With price = dict(flat=, cov=, margin=, floor=) per
chord (the pad's flat seat, its coverage or None, the grip margin S or None, the support floor) each candidate is valued as
proposal_field values the chord: score x (1 - rho (1 - 1/S)) x cov ** (1 - rho) x flat ** rho (x flat ** rho without
coverage), rho the candidate's own friction share (affordance_field.friction_share), and the best is taken. The point
contact's own best grip is among the candidates, so a chord never scores below its point contact on the whole score either.

reach: how far the centre of pressure may move from the pad's centre, as a share of the radius (offsets reach / 2 and
reach x radius; 1 = the whole patch). A tilt of the finger redistributes a pad's pressure but does not lift it: on a disk of
radius a, a linear pressure p0 + k x stays positive for k <= p0 / a, which moves the centre of pressure at most a / 4; beyond
that the pad rolls, i.e. the contact itself moves.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

from fulldexart.grasp_synthesis.wrench_physics import _cone_samples, opening_sign, point_velocity, wrench_scores

PLANE_MM = 1.0              # placement.patch_support: what a compliant pad still reaches off the tangent plane
MAX_TILT_DEG = 30.          # ... and the normals it still presses on


def cop_offsets(X, N_out, ctx, V, NV, radius, tol=None, reach=1., ok_v=None):
    """Per contact the candidate centres of pressure [n, D, 3] (the pad's centre first), the surface's outward normals
    there [n, D, 3], and [n, D] whether the surface supports each; offsets reach / 2 and reach x radius from the centre.
    ok_v (per surface sample, optional; chord_reach.EXACT_ROOM): a centre of pressure only where a pad fits along that sample's
    normal (a corner next to another part, where no pad fits, is no centre of pressure)."""
    n = -np.asarray(N_out, float); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)   # inward
    a = np.asarray(ctx['axis'], float); a = a / np.linalg.norm(a)
    u = np.cross(n, a[None])
    lu = np.linalg.norm(u, axis=1)
    alt = np.where(np.abs(n[:, :1]) < 0.9, [[1., 0, 0]], [[0., 1, 0]])
    u = np.where(lu[:, None] > 0.2, u, np.cross(n, alt))
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    w = np.cross(n, u)
    steps = [np.zeros_like(u)]
    for d in (u, w):
        for s in (0.5, 1.):
            steps += [s * reach * radius * d, -s * reach * radius * d]
    off = np.stack(steps, 1)                                                   # [n, D, 3]
    tree = cKDTree(np.asarray(V, float))
    if tol is None:
        tol = max(0.0015, 1.2 * float(np.median(tree.query(np.asarray(V, float)[:2000], k=2)[0][:, 1])))
    NV = np.asarray(NV, float); NV = NV / np.maximum(np.linalg.norm(NV, axis=1, keepdims=True), 1e-12)
    X = np.asarray(X, float); V = np.asarray(V, float)
    ok = np.zeros(off.shape[:2], bool); ok[:, 0] = True
    cop = X[:, None] + off                                                     # unsupported ones are masked out
    nrm = np.repeat(-n[:, None], off.shape[1], 1)                              # outward; the pad's own at its centre
    cos_max = np.cos(np.radians(MAX_TILT_DEG))
    for k in range(1, off.shape[1]):
        Y = X + off[:, k]
        nb = tree.query_ball_point(Y, tol)
        for i, js in enumerate(nb):
            if not js:
                continue
            js = np.asarray(js)
            h = (V[js] - X[i]) @ n[i]                                          # off the pad's plane (n inward: sign irrelevant)
            face = (NV[js] @ -n[i]) >= cos_max                                 # outward normals facing the pad's way
            good = js[(np.abs(h) <= PLANE_MM / 1000.) & face & (True if ok_v is None else np.asarray(ok_v)[js])]
            if len(good):
                j = good[np.argmin(np.linalg.norm(V[good] - Y[i], axis=1))]   # the surface there: its point and normal
                ok[i, k] = True; cop[i, k] = V[j]; nrm[i, k] = NV[j]
    return cop, nrm, ok


def wrench_scores_patch(P, Q, NP_out, NQ_out, ctx, V, NV, radius=0.006, mu=0.84, beta=1.0, mode='c', device='cpu', chunk=24,
                        return_forces=False, return_cop=False, price=None, reach=1., ok_v=None):
    """Per chord: (score, G, F_net[, f_P, f_Q][, P_cop, Q_cop, NP_cop, NQ_cop]); V, NV the part's surface samples and outward
    normals; the centres of pressure with the surface's outward normals there. price: see the module docstring (the grip
    best for the whole chord score; the raw score of that grip is returned). reach: the module docstring. ok_v: cop_offsets."""
    if ctx.get('joint_type') not in ('revolute', 'continuous'):
        res = wrench_scores(P, Q, NP_out, NQ_out, ctx, mu=mu, beta=beta, mode=mode, device=device, return_forces=return_forces)
        return res + ((np.asarray(P, float), np.asarray(Q, float), np.asarray(NP_out, float), np.asarray(NQ_out, float)) if return_cop else ())
    cP, nPd, kP = cop_offsets(P, NP_out, ctx, V, NV, radius, reach=reach, ok_v=ok_v)
    cQ, nQd, kQ = cop_offsets(Q, NQ_out, ctx, V, NV, radius, reach=reach, ok_v=ok_v)
    D = cP.shape[1]
    f32 = dict(dtype=torch.float32, device=device)
    cPt, cQt = torch.as_tensor(cP, **f32), torch.as_tensor(cQ, **f32)                       # [n, D, 3]
    nPt = -torch.nn.functional.normalize(torch.as_tensor(nPd, **f32), dim=-1)                # inward, per centre of pressure
    nQt = -torch.nn.functional.normalize(torch.as_tensor(nQd, **f32), dim=-1)
    kPt, kQt = torch.as_tensor(kP, device=device), torch.as_tensor(kQ, device=device)
    sgn = opening_sign(ctx)
    splits = torch.linspace(0., 1., 11, device=device)
    support = ctx.get('support') if mode == 'c' else None
    if support is not None:
        c_sup = torch.as_tensor(np.asarray(support[0], float), **f32)
        h_sup = max(float(support[1]), 1e-3)
        a_sup = torch.as_tensor(np.asarray(ctx['axis'], float), **f32); a_sup = a_sup / a_sup.norm()
    outs = {k: [] for k in ('s', 'g', 'f', 'fp', 'fq', 'cp', 'cq', 'np', 'nq')}
    if price is not None:
        floor = float(price.get('floor', 0.))
        fl_t = torch.as_tensor(np.maximum(np.asarray(price['flat'], float), floor), **f32)
        cv_t = None if price.get('cov') is None else torch.as_tensor(np.maximum(np.asarray(price['cov'], float), floor), **f32)
        keep = 1. - 1. / float(price['margin']) if price.get('margin') else 0.
    for s in range(0, len(cPt), chunk):
        xp, xq = cPt[s:s + chunk], cQt[s:s + chunk]                            # [c, D, 3] centres of pressure
        c = len(xp)
        up = _cone_samples(nPt[s:s + chunk].reshape(-1, 3), mu)                # [cD, K, 3]: each one's own friction cone
        K = up.shape[1]
        up = up.reshape(c, D * K, 3)                                           # [c, DK, 3] force samples, CoP-major
        uq = _cone_samples(nQt[s:s + chunk].reshape(-1, 3), mu).reshape(c, D * K, 3)
        Xp = xp[:, :, None].expand(c, D, K, 3).reshape(c, D * K, 3)
        Xq = xq[:, :, None].expand(c, D, K, 3).reshape(c, D * K, 3)
        okp = kPt[s:s + chunk][:, :, None].expand(c, D, K).reshape(c, D * K)
        okq = kQt[s:s + chunk][:, :, None].expand(c, D, K).reshape(c, D * K)
        vp = point_velocity(Xp.reshape(-1, 3), ctx, sgn).reshape(c, D * K, 3)
        vq = point_velocity(Xq.reshape(-1, 3), ctx, sgn).reshape(c, D * K, 3)
        gp = (up * vp).sum(-1); gq = (uq * vq).sum(-1)                         # [c, DK]
        w = splits[None, :, None, None]
        G = w * gp[:, None, :, None] + (1 - w) * gq[:, None, None, :]          # [c, T, DK, DK]
        Fn = w[..., None] * up[:, None, :, None, :] + (1 - w)[..., None] * uq[:, None, None, :, :]
        Fmag = Fn.norm(dim=-1)
        if support is not None:
            mp = torch.cross(Xp - c_sup, up, dim=-1); mq = torch.cross(Xq - c_sup, uq, dim=-1)
            M = w[..., None] * mp[:, None, :, None, :] + (1 - w)[..., None] * mq[:, None, None, :, :]
            Mperp = (M - (M * a_sup).sum(-1, keepdim=True) * a_sup).norm(dim=-1)
            score = G / (1. + beta * (Fmag + Mperp / h_sup))
            del M, Mperp
        else:
            score = G if mode == 'a' else G / (1. + beta * Fmag)
        # an unsupported centre of pressure is no candidate; with all the grip on the other contact its own does not matter
        valid = (okp[:, None, :, None] | (w >= 1.)) & (okq[:, None, None, :] | (w <= 0.))
        score = torch.where(valid, score, torch.full_like(score, -1e9))
        if price is not None:                                                  # each grip valued as the chord would be
            n_p = nPt[s:s + chunk][:, :, None].expand(c, D, K, 3).reshape(c, D * K, 3)   # inward normal at each sample's CoP
            n_q = nQt[s:s + chunk][:, :, None].expand(c, D, K, 3).reshape(c, D * K, 3)
            gpn = (up * n_p).sum(-1) * (n_p * vp).sum(-1); gqn = (uq * n_q).sum(-1) * (n_q * vq).sum(-1)   # normal-force effort
            Gn = w * gpn[:, None, :, None] + (1 - w) * gqn[:, None, None, :]
            rho = torch.where(G > 1e-9, ((G - Gn) / G.clamp_min(1e-9)).clamp(0., 1.), torch.ones_like(G))
            sup = fl_t[s:s + chunk].view(c, 1, 1, 1) ** rho
            if cv_t is not None:
                sup = sup * cv_t[s:s + chunk].view(c, 1, 1, 1) ** (1. - rho)
            val = torch.where(score > 0, score * (1. - rho * keep) * sup, score)
            del n_p, n_q, gpn, gqn, Gn, rho, sup
        else:
            val = score
        flat = val.reshape(c, -1)
        best = flat.argmax(1)
        flat = score.reshape(c, -1)
        outs['s'].append(flat.gather(1, best[:, None])[:, 0]); outs['g'].append(G.reshape(c, -1).gather(1, best[:, None])[:, 0])
        outs['f'].append(Fmag.reshape(c, -1).gather(1, best[:, None])[:, 0])
        DK = D * K
        ti = best // (DK * DK); ki = (best // DK) % DK; kj = best % DK
        r = torch.arange(c, device=device)
        outs['fp'].append(splits[ti][:, None] * up[r, ki]); outs['fq'].append((1 - splits[ti])[:, None] * uq[r, kj])
        outs['cp'].append(Xp[r, ki]); outs['cq'].append(Xq[r, kj])
        outs['np'].append(-nPt[s:s + chunk][r, ki // K]); outs['nq'].append(-nQt[s:s + chunk][r, kj // K])
        del G, Fn, Fmag, score, flat
    cat = lambda xs: torch.cat(xs).detach().cpu().numpy()  # noqa: E731
    res = (cat(outs['s']), cat(outs['g']), cat(outs['f']))
    if return_forces:
        res = res + (cat(outs['fp']), cat(outs['fq']))
    if return_cop:
        res = res + (cat(outs['cp']), cat(outs['cq']), cat(outs['np']), cat(outs['nq']))
    return res
