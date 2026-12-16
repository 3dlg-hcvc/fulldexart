"""Closed-form element energy, stress and stiffness of fem.py's tissue, for all elements at once.

The terms: the isotropic energy mu/2 x - mu (J-1) + lam/2 (J-1)^2 + mu (c2 x^2 + c3 <x>^3) + p J with x = I_C - 3, the
compression limit, the tension-only fibres along the septa and in the skin plane, and the skin's four-family network. The
Hessian rows and columns are i * 3 + j and k * 3 + l for dF_ij and dF_kl.
"""

import torch

from fulldexart.hand_simulation.deformable_hand.fem import FIBER_LOCK, SOLVER

_EPS = None


def _levi_civita(dtype, device):
    global _EPS
    if _EPS is None or _EPS.dtype != dtype or _EPS.device != device:
        e = torch.zeros(3, 3, 3, dtype=dtype, device=device)
        for (i, j, k), s in {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.items():
            e[i, j, k] = s
        _EPS = e
    return _EPS


def fiber_derivs(k1, k2, x):
    xp = torch.clamp(x, min=0.0)
    k2s = torch.clamp(k2, min=1e-09)
    xc = torch.sqrt(FIBER_LOCK / k2s)
    xe = torch.minimum(xp, xc)
    ex = torch.exp(k2s * xe * xe)
    ec = torch.exp(torch.as_tensor(FIBER_LOCK, dtype=x.dtype, device=x.device))
    slope = k1 * xc * ec
    curv = k1 * ec * (1.0 + 2.0 * FIBER_LOCK)
    d = torch.clamp(xp - xc, min=0.0)
    beyond = xp > xc
    e = k1 / (2 * k2s) * (ex - 1.0) + slope * d + 0.5 * curv * d * d
    de = torch.where(beyond, slope + curv * d, k1 * xe * ex)
    dde = torch.where(beyond, curv, k1 * ex * (1.0 + 2.0 * k2s * xe * xe))
    zero = torch.zeros_like(x)
    return (e, torch.where(x > 0, de, zero), torch.where(x >= 0, dde, zero))


def _add_fiber(P, H, k1, k2, F, f, need):
    Ff = torch.einsum('eij,ej->ei', F, f)
    x = (Ff * Ff).sum(1) - 1.0
    e, de, dde = fiber_derivs(k1, k2, x)
    if need >= 1:
        g = 2.0 * Ff[:, :, None] * f[:, None, :]
        P += de[:, None, None] * g
        if need >= 2:
            H += dde[:, None, None, None, None] * g[:, :, :, None, None] * g[:, None, None, :, :]
            eye = torch.eye(3, dtype=F.dtype, device=F.device)
            H += (
                (2.0 * de)[:, None, None, None, None]
                * eye[None, :, None, :, None]
                * (f[:, None, :, None, None] * f[:, None, None, None, :])
            )
    return e


def network_dirs(a0):
    ex = torch.tensor([1.0, 0.0, 0.0], dtype=a0.dtype, device=a0.device)
    ey = torch.tensor([0.0, 1.0, 0.0], dtype=a0.dtype, device=a0.device)
    h = torch.where((torch.abs(a0[:, 0]) < 0.9)[:, None], ex, ey)
    t1 = h - (h * a0).sum(1, keepdim=True) * a0
    t1 = t1 / torch.sqrt((t1 * t1).sum(1, keepdim=True))
    t2 = torch.linalg.cross(a0, t1)
    c = 0.7071067811865476
    return (t1, t2, c * (t1 + t2), c * (t1 - t2))


def psi_batched(F, p, pbar, need=2):
    """The energy density, the first Piola stress (need >= 1) and the stiffness (need >= 2) of every element."""
    n = p.shape[1]
    if n not in (4, 6, 11, 13, 15):
        raise ValueError(f'params layout {n} not covered (fem falls back to torch.func)')
    mu, lam, c2, c3 = (p[:, 0], p[:, 1], p[:, 2], p[:, 3])
    I = (F * F).sum((1, 2))
    C = torch.stack(
        [torch.linalg.cross(F[:, 1], F[:, 2]), torch.linalg.cross(F[:, 2], F[:, 0]), torch.linalg.cross(F[:, 0], F[:, 1])], dim=1
    )
    J = (F[:, 0] * C[:, 0]).sum(1)
    x = I - 3.0
    xp = torch.clamp(x, min=0.0)
    e = 0.5 * mu * x - mu * (J - 1.0) + 0.5 * lam * (J - 1.0) ** 2 + mu * (c2 * x * x + c3 * xp**3) + pbar * J
    aI = 0.5 * mu + mu * (2.0 * c2 * x + 3.0 * c3 * xp * xp)
    aII = mu * (2.0 * c2 + 6.0 * c3 * xp)
    bJ = -mu + lam * (J - 1.0) + pbar
    bJJ = lam
    if n in (6, 13, 15):
        j0, kl = (p[:, 4], p[:, 5]) if n == 6 else (p[:, 11], p[:, 12])
        gap = torch.clamp(j0 - J, min=0.0)
        e = e + mu * kl * gap * gap
        bJ = bJ - 2.0 * mu * kl * gap
        bJJ = bJJ + 2.0 * mu * kl * (J < j0).to(F.dtype)
    P = H = None
    if need >= 1:
        P = (2.0 * aI)[:, None, None] * F + bJ[:, None, None] * C
    if need >= 2:
        eps = _levi_civita(F.dtype, F.device)
        HJ = torch.einsum('ikm,jln,emn->eijkl', eps, eps, F)
        eye = torch.eye(3, dtype=F.dtype, device=F.device)
        Id = eye[:, None, :, None] * eye[None, :, None, :]
        H = (
            (4.0 * aII)[:, None, None, None, None] * F[:, :, :, None, None] * F[:, None, None, :, :]
            + (2.0 * aI)[:, None, None, None, None] * Id[None]
            + bJJ[:, None, None, None, None] * C[:, :, :, None, None] * C[:, None, None, :, :]
            + bJ[:, None, None, None, None] * HJ
        )
    if n >= 11:
        a0 = p[:, 8:11]
        Fa = torch.einsum('eij,ej->ei', F, a0)
        I4 = (Fa * Fa).sum(1)
        er, der, dder = fiber_derivs(p[:, 4], p[:, 5], I4 - 1.0)
        em, dem, ddem = fiber_derivs(p[:, 6], p[:, 7], I - I4 - 2.0)
        e = e + er + em
        if need >= 1:
            g4 = 2.0 * Fa[:, :, None] * a0[:, None, :]
            gT = 2.0 * F - g4
            P = P + der[:, None, None] * g4 + dem[:, None, None] * gT
            if need >= 2:
                eye = torch.eye(3, dtype=F.dtype, device=F.device)
                Id = eye[:, None, :, None] * eye[None, :, None, :]
                Daa = eye[None, :, None, :, None] * (a0[:, None, :, None, None] * a0[:, None, None, None, :])
                H = (
                    H
                    + dder[:, None, None, None, None] * g4[:, :, :, None, None] * g4[:, None, None, :, :]
                    + (2.0 * der)[:, None, None, None, None] * Daa
                    + ddem[:, None, None, None, None] * gT[:, :, :, None, None] * gT[:, None, None, :, :]
                    + dem[:, None, None, None, None] * (2.0 * Id[None] - 2.0 * Daa)
                )
        if n >= 15:
            for f in network_dirs(a0):
                e = e + _add_fiber(P if need >= 1 else None, H if need >= 2 else None, p[:, 13], p[:, 14], F, f, need)
    return (e, P, H)


def _fast_parts(F, p, pbar):
    n = p.shape[1]
    mu, lam, c2, c3 = (p[:, 0], p[:, 1], p[:, 2], p[:, 3])
    I = (F * F).sum((1, 2))
    C = torch.stack(
        [torch.linalg.cross(F[:, 1], F[:, 2]), torch.linalg.cross(F[:, 2], F[:, 0]), torch.linalg.cross(F[:, 0], F[:, 1])], dim=1
    )
    J = (F[:, 0] * C[:, 0]).sum(1)
    x = I - 3.0
    xp = torch.clamp(x, min=0.0)
    e = 0.5 * mu * x - mu * (J - 1.0) + 0.5 * lam * (J - 1.0) ** 2 + mu * (c2 * x * x + c3 * xp**3) + pbar * J
    aI = 0.5 * mu + mu * (2.0 * c2 * x + 3.0 * c3 * xp * xp)
    aII = mu * (2.0 * c2 + 6.0 * c3 * xp)
    bJ = -mu + lam * (J - 1.0) + pbar
    bJJ = lam
    if n in (6, 13, 15):
        j0, kl = (p[:, 4], p[:, 5]) if n == 6 else (p[:, 11], p[:, 12])
        gap = torch.clamp(j0 - J, min=0.0)
        e = e + mu * kl * gap * gap
        bJ = bJ - 2.0 * mu * kl * gap
        bJJ = bJJ + 2.0 * mu * kl * (J < j0).to(F.dtype)
    P = (2.0 * aI)[:, None, None] * F + bJ[:, None, None] * C
    out = dict(e=e, P=P, C=C, aI=aI, aII=aII, bJ=bJ, bJJ=bJJ)
    if n >= 11:
        a0 = p[:, 8:11]
        Fa = (F * a0[:, None, :]).sum(2)
        I4 = (Fa * Fa).sum(1)
        er, der, dder = fiber_derivs(p[:, 4], p[:, 5], I4 - 1.0)
        em, dem, ddem = fiber_derivs(p[:, 6], p[:, 7], I - I4 - 2.0)
        e = e + er + em
        g4 = 2.0 * Fa[:, :, None] * a0[:, None, :]
        gT = 2.0 * F - g4
        P = P + der[:, None, None] * g4 + dem[:, None, None] * gT
        out.update(a0=a0, g4=g4, gT=gT, der=der, dder=dder, dem=dem, ddem=ddem)
        if n >= 15:
            fams = []
            for f in network_dirs(a0):
                Ff = (F * f[:, None, :]).sum(2)
                ef, def_, ddef = fiber_derivs(p[:, 13], p[:, 14], (Ff * Ff).sum(1) - 1.0)
                g = 2.0 * Ff[:, :, None] * f[:, None, :]
                e = e + ef
                P = P + def_[:, None, None] * g
                fams.append((f, g, def_, ddef))
            out['fams'] = fams
        out.update(e=e, P=P)
    return out


_COMPILED = {}


def _fast_energy(F, p, pbar):
    return _fast_parts(F, p, pbar)['e']


def _blocks_exact(F, q, Bm, BmT, vol32):
    return torch.bmm(torch.bmm(Bm, hessian9_fast(F, q)), BmT) * vol32[:, None, None]


def _blocks_clamped(w, U, Bm, BmT, vol32, absolute: bool):
    w = torch.abs(w) if absolute else torch.clamp(w, min=0.0)
    V = torch.bmm(Bm, U)
    return torch.bmm(V * (w * vol32[:, None])[:, None, :], V.transpose(1, 2))


def compiled_kernels():
    """The element kernels compiled with torch.compile, or None where that is not available."""
    if not _COMPILED:
        try:
            dyn = None if SOLVER['dynamic'] else False
            mode = None if dyn is None else 'max-autotune-no-cudagraphs'
            _COMPILED['energy'] = torch.compile(_fast_energy, dynamic=dyn, mode=mode)
            _COMPILED['parts'] = torch.compile(_fast_parts, dynamic=dyn)
            _COMPILED['blocks_exact'] = torch.compile(_blocks_exact, dynamic=dyn)
            _COMPILED['hessian9'] = torch.compile(hessian9_fast, dynamic=dyn)
            _COMPILED['blocks_clamped'] = torch.compile(_blocks_clamped, dynamic=dyn)
        except Exception:
            _COMPILED['off'] = True
    return (
        None
        if 'off' in _COMPILED
        else (
            _COMPILED['energy'],
            _COMPILED['parts'],
            _COMPILED['blocks_exact'],
            _COMPILED['hessian9'],
            _COMPILED['blocks_clamped'],
        )
    )


_T81 = {}


def _hj_map(dtype, device):
    key = (dtype, device)
    if key not in _T81:
        eps = _levi_civita(torch.float64, torch.device('cpu'))
        T = torch.einsum('ikm,jln->mnijkl', eps, eps).reshape(9, 81)
        _T81[key] = T.to(dtype=dtype, device=device)
    return _T81[key]


def hessian9_fast(F, q, dtype=torch.float32):
    E = F.shape[0]
    cols, w = ([F.reshape(E, 9), q['C'].reshape(E, 9)], [4.0 * q['aII'], q['bJJ']])
    eye = torch.eye(3, dtype=F.dtype, device=F.device)
    M = (2.0 * q['aI'])[:, None, None] * eye
    if 'a0' in q:
        a0 = q['a0']
        aa = a0[:, :, None] * a0[:, None, :]
        cols += [q['g4'].reshape(E, 9), q['gT'].reshape(E, 9)]
        w += [q['dder'], q['ddem']]
        M = M + (2.0 * q['der'])[:, None, None] * aa + q['dem'][:, None, None] * (2.0 * eye - 2.0 * aa)
        for f, g, def_, ddef in q.get('fams', []):
            cols.append(g.reshape(E, 9))
            w.append(ddef)
            M = M + (2.0 * def_)[:, None, None] * (f[:, :, None] * f[:, None, :])
    U = torch.stack(cols, dim=2).to(dtype)
    W = torch.stack(w, dim=1).to(dtype)
    H = torch.bmm(U * W[:, None, :], U.transpose(1, 2))
    H = H + (q['bJ'].to(dtype)[:, None] * (F.reshape(E, 9).to(dtype) @ _hj_map(dtype, F.device))).reshape(E, 9, 9)
    Md = M.to(dtype)
    for b in range(3):
        H[:, 3 * b : 3 * b + 3, 3 * b : 3 * b + 3] += Md
    return H
