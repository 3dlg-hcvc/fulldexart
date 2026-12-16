"""Task-wrench physics of an opposition chord: what applying force at a grasp chord does to the part's articulation.

Two contacts P, Q with friction cones (mu) push on the part. Per unit total normal force (N_P + N_Q = 1), the contact
forces are searched over the split between the contacts and over each cone (axis, half and full radius, 8 azimuths), and
two quantities are read:
  G      generalized effort on the joint in the opening direction: sum f_i . v(x_i), v the point velocity per unit joint
         velocity (revolute: a x (x - o); prismatic: a). A torque per unit grip for revolute joints (metres).
  F_net  the net force the contacts put on the part, which the joint has to react (the axle of a knob, the hinge of a
         door): a squeeze along the chord cancels, a single push does not.
Scores:  'a' = G (the most effort per unit grip, a single push allowed)
         'b' = G / (1 + beta |F_net|) (effort per unit grip and joint load: on a knob the friction couple across the centre
               beats pushing the fin's end; on a door the pull from behind still wins, a couple there has little lever)
         'c' = G / (1 + beta (|F_net| + |M_perp| / h)): the joint's supports (a door's hinges, a knob's axle bearing) sit
               at the two ends of the moving part along the axis, +-h from its centre c. The contacts' moment about c
               perpendicular to the axis, M_perp, is a couple the supports react with +-|M_perp| / 2h on top of sharing
               F_net, so the larger support load is |F_net| / 2 + |M_perp| / 2h; 'c' charges twice that (= 'b' for a
               centred pull). A pull at an axial offset s carries |M_perp| = s |F|: the ends of a handle bar spanning the
               door load one hinge up to twice as hard. Revolute / continuous joints with a known support
               (ctx['support'] = (c, h)); else 'b'.
Squeezing along a chord produces no effort by itself (equal, opposite, collinear forces); the effort comes from friction
or from pushing harder on one side, which this search represents.
"""
import numpy as np
import torch

_RHO = (0., .5, 1.)
_PSI = np.linspace(0., 2 * np.pi, 8, endpoint=False)


def _tangents(n):
    a = torch.where(n[:, :1].abs() < 0.9, torch.tensor([1., 0., 0.], device=n.device).expand_as(n), torch.tensor([0., 1., 0.], device=n.device).expand_as(n))
    e1 = torch.nn.functional.normalize(torch.cross(n, a, dim=-1), dim=-1)
    return e1, torch.cross(n, e1, dim=-1)


def _cone_samples(n_in, mu):
    """[C, S, 3] unit-normal-force samples of each contact's friction cone."""
    e1, e2 = _tangents(n_in)
    out = [n_in]
    for rho in _RHO[1:]:
        for psi in _PSI:
            out.append(n_in + mu * rho * (np.cos(psi) * e1 + np.sin(psi) * e2))
    return torch.stack(out, 1)


def point_velocity(x, ctx, sign=1.):
    a = torch.as_tensor(np.asarray(ctx['axis'], float), dtype=x.dtype, device=x.device); a = a / a.norm()
    if ctx.get('joint_type') in ('revolute', 'continuous'):
        o = torch.as_tensor(np.asarray(ctx['origin'], float), dtype=x.dtype, device=x.device)
        return sign * torch.cross(a.expand_as(x), x - o, dim=-1)
    return sign * a.expand_as(x)


def opening_sign(ctx):
    d = ctx.get('delta')
    try:
        return 1. if float(np.sign(float(d))) >= 0 else -1.
    except (TypeError, ValueError):
        return 1.


def wrench_scores(P, Q, NP_out, NQ_out, ctx, mu=0.84, beta=1.0, mode='b', device='cpu', chunk=1024, return_forces=False):
    """Per chord: (score, G, F_net[, f_P, f_Q]) as numpy arrays; outward normals in, the forces push along -normal."""
    P = torch.as_tensor(np.asarray(P, float), dtype=torch.float32, device=device)
    Q = torch.as_tensor(np.asarray(Q, float), dtype=torch.float32, device=device)
    nP = -torch.nn.functional.normalize(torch.as_tensor(np.asarray(NP_out, float), dtype=torch.float32, device=device), dim=-1)
    nQ = -torch.nn.functional.normalize(torch.as_tensor(np.asarray(NQ_out, float), dtype=torch.float32, device=device), dim=-1)
    sgn = opening_sign(ctx)
    splits = torch.linspace(0., 1., 11, device=device)
    support = ctx.get('support') if mode == 'c' and ctx.get('joint_type') in ('revolute', 'continuous') else None
    if support is not None:
        c_sup = torch.as_tensor(np.asarray(support[0], float), dtype=torch.float32, device=device)
        h_sup = max(float(support[1]), 1e-3)
        a_sup = torch.as_tensor(np.asarray(ctx['axis'], float), dtype=torch.float32, device=device); a_sup = a_sup / a_sup.norm()
    out_s, out_g, out_f, out_fp, out_fq = [], [], [], [], []
    for s in range(0, len(P), chunk):
        p, q, a, b = P[s:s + chunk], Q[s:s + chunk], nP[s:s + chunk], nQ[s:s + chunk]
        up, uq = _cone_samples(a, mu), _cone_samples(b, mu)                  # [c, K, 3]
        vp, vq = point_velocity(p, ctx, sgn), point_velocity(q, ctx, sgn)    # [c, 3]
        gp = (up * vp[:, None]).sum(-1); gq = (uq * vq[:, None]).sum(-1)     # [c, K] effort of each unit sample
        w = splits[None, :, None, None]                                      # [1, T, 1, 1]
        G = w * gp[:, None, :, None] + (1 - w) * gq[:, None, None, :]        # [c, T, K, K]
        Fn = w[..., None] * up[:, None, :, None, :] + (1 - w)[..., None] * uq[:, None, None, :, :]   # [c, T, K, K, 3]
        Fmag = Fn.norm(dim=-1)
        if support is not None:                                              # 'c': the supports' couple
            mp = torch.cross((p - c_sup)[:, None].expand_as(up), up, dim=-1)  # [c, K, 3] moments of the unit samples about c
            mq = torch.cross((q - c_sup)[:, None].expand_as(uq), uq, dim=-1)
            M = w[..., None] * mp[:, None, :, None, :] + (1 - w)[..., None] * mq[:, None, None, :, :]   # [c, T, K, K, 3]
            Mperp = (M - (M * a_sup).sum(-1, keepdim=True) * a_sup).norm(dim=-1)
            score = G / (1. + beta * (Fmag + Mperp / h_sup))
        else:
            score = G if mode == 'a' else G / (1. + beta * Fmag)
        flat = score.reshape(len(p), -1)
        best = flat.argmax(1)
        out_s.append(flat.gather(1, best[:, None])[:, 0]); out_g.append(G.reshape(len(p), -1).gather(1, best[:, None])[:, 0])
        out_f.append(Fmag.reshape(len(p), -1).gather(1, best[:, None])[:, 0])
        if return_forces:
            K = up.shape[1]
            ti = best // (K * K); ki = (best // K) % K; kj = best % K
            r = torch.arange(len(p), device=device)
            out_fp.append(splits[ti][:, None] * up[r, ki]); out_fq.append((1 - splits[ti])[:, None] * uq[r, kj])
    cat = lambda xs: torch.cat(xs).detach().cpu().numpy()  # noqa: E731
    res = (cat(out_s), cat(out_g), cat(out_f))
    return res + ((cat(out_fp), cat(out_fq)) if return_forces else ())
