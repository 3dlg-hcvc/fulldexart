"""Quasi-static hyperelastic finite elements with contact for the hand tissue.

The unknowns are the free nodes' positions and the translation of one rigid body that carries the bones, nails and the cut; a
load along an axis is applied as a dead load, so equilibrium has exactly that contact force. The tissue is a nearly
incompressible hyperelastic material (average nodal pressure) with fibre families in the skin and septa and an element
compression limit; contact with a rigid object uses a barrier on the signed distance and friction with a stick memory.
configure() selects the linear solver: 'pardiso' (CPU) or 'cudss' (GPU, mixed precision), the fast path (every quantity on the
GPU, the compiled element kernels of fem_kernels.py) and dynamic kernels for many meshes.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import warnings
import warnings as _warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
from scipy.spatial.transform import Rotation

from fulldexart import paths

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DTYPE = torch.float64
_warnings.filterwarnings('ignore', message='Sparse CSR tensor support is in beta state')


def _det3(F):
    return (
        F[0, 0] * (F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1])
        - F[0, 1] * (F[1, 0] * F[2, 2] - F[1, 2] * F[2, 0])
        + F[0, 2] * (F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0])
    )


FIBER_LOCK = 8.0


def _fiber(k1, k2, x):
    xp = torch.clamp(x, min=0.0)
    k2s = torch.clamp(k2, min=1e-09)
    xc = torch.sqrt(FIBER_LOCK / k2s)
    xe = torch.minimum(xp, xc)
    ex = torch.exp(k2s * xe * xe)
    e = k1 / (2 * k2s) * (ex - 1.0)
    d = torch.clamp(xp - xc, min=0.0)
    ec = torch.exp(torch.as_tensor(FIBER_LOCK, dtype=x.dtype, device=x.device))
    slope = k1 * xc * ec
    curv = k1 * ec * (1.0 + 2.0 * FIBER_LOCK)
    return e + slope * d + 0.5 * curv * d * d


def _network(k1, k2, F, a0):
    h = torch.where(
        torch.abs(a0[0]) < 0.9,
        torch.tensor([1.0, 0.0, 0.0], dtype=F.dtype, device=F.device),
        torch.tensor([0.0, 1.0, 0.0], dtype=F.dtype, device=F.device),
    )
    t1 = h - h @ a0 * a0
    t1 = t1 / torch.sqrt((t1 * t1).sum())
    t2 = torch.linalg.cross(a0, t1)
    e = 0.0
    for f in (t1, t2, 0.7071067811865476 * (t1 + t2), 0.7071067811865476 * (t1 - t2)):
        Ff = F @ f
        e = e + _fiber(k1, k2, (Ff * Ff).sum() - 1.0)
    return e


def _psi(F, p, pbar):
    mu, lam, c2, c3 = (p[0], p[1], p[2], p[3])
    I = (F * F).sum()
    J = _det3(F)
    x = I - 3.0
    e = (
        0.5 * mu * x
        - mu * (J - 1.0)
        + 0.5 * lam * (J - 1.0) ** 2
        + mu * (c2 * x * x + c3 * torch.clamp(x, min=0.0) ** 3)
        + pbar * J
    )
    n = p.shape[0]
    if n >= 11:
        a0 = p[8:11]
        Fa = F @ a0
        I4 = (Fa * Fa).sum()
        radial = _fiber(p[4], p[5], I4 - 1.0)
        if n == 16:
            radial = radial * (p[15] <= 0)
        e = e + radial + _fiber(p[6], p[7], I - I4 - 2.0)
    if n in (6, 13, 15, 16):
        j0, kl = (p[4], p[5]) if n == 6 else (p[11], p[12])
        e = e + mu * kl * torch.clamp(j0 - J, min=0.0) ** 2
    if n >= 15:
        e = e + _network(p[13], p[14], F, p[8:11])
    if n == 16:
        e = e + _cone(p[4], p[5], F, p[8:11], p[15])
    return e


def _cone(k1, k2, F, a0, theta):
    """n unit directions inside the cone of half-angle half_rad about u, and u itself."""
    h = torch.where(
        torch.abs(a0[0]) < 0.9,
        torch.tensor([1.0, 0.0, 0.0], dtype=F.dtype, device=F.device),
        torch.tensor([0.0, 1.0, 0.0], dtype=F.dtype, device=F.device),
    )
    t1 = h - h @ a0 * a0
    t1 = t1 / torch.sqrt((t1 * t1).sum())
    t2 = torch.linalg.cross(a0, t1)
    c, s_ = (torch.cos(theta), torch.sin(theta))
    e = 0.0
    for t in (t1, -t1, t2, -t2):
        f = c * a0 + s_ * t
        Ff = F @ f
        e = e + _fiber(k1, k2, (Ff * Ff).sum() - 1.0)
    return e


_psi_val = torch.func.vmap(_psi)
_psi_grad = torch.func.vmap(torch.func.grad(_psi))
_psi_hess = torch.func.vmap(torch.func.hessian(_psi))
_det_v = torch.func.vmap(_det3)


def _det_fast(F):
    return (F[:, 0] * torch.linalg.cross(F[:, 1], F[:, 2])).sum(1)


_det_grad = torch.func.vmap(torch.func.grad(_det3))


@dataclass
class Mesh:
    """A tissue mesh: rest shapes, per-element material rows and the nodes that move with the skeleton."""

    nodes: np.ndarray
    tets: np.ndarray
    params: np.ndarray
    kappa: np.ndarray | None = None
    Dm: np.ndarray | None = None


@dataclass
class ContactSet:
    """The contact candidates against the rigid obstacle and the friction settings."""

    ids: np.ndarray
    area: np.ndarray
    dhat: float = 2e-05
    kappa: float = 1000000000.0
    plane_z: float = 0.0
    mu: float = 0.0
    eps: float = 1e-05
    law: str = 'barrier'
    k_pen: float = 20000000000.0
    memory: bool = False
    obstacle: object = None


@dataclass
class State:
    """An equilibrium: node positions, rigid translation and rotation, contact forces and stick anchors."""

    x: np.ndarray
    t: np.ndarray
    R: np.ndarray
    lam: np.ndarray | None = None
    x_prev: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    anchor: np.ndarray | None = None
    slip: np.ndarray | None = None
    ft: np.ndarray | None = None
    load: np.ndarray | None = None


def lame(E, nu):
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    return (mu, lam)


def material_params(mu, lam_target, c2=0.0, c3=0.0, volumetric='anp', beta=0.0, element_lam=None):
    kappa = lam_target + mu
    if volumetric == 'anp':
        lam_e = beta * kappa if element_lam is None else min(element_lam, kappa)
        return (np.array([mu, lam_e, c2, c3]), kappa - lam_e)
    return (np.array([mu, kappa, c2, c3]), 0.0)


class Pardiso:
    """A sparse direct solver (CPU) for systems with one sparsity pattern."""

    def __init__(self, mtype=2):
        import pypardiso

        self.s = pypardiso.PyPardisoSolver(mtype=mtype)
        self.s.set_iparm(1, 1)
        self.s.set_iparm(2, 3)
        if mtype == 2:
            self.s.set_iparm(10, 13)
            self.s.set_iparm(11, 0)
            self.s.set_iparm(13, 0)
        else:
            self.s.set_iparm(10, 8)
            self.s.set_iparm(11, 1)
            self.s.set_iparm(13, 1)
        self.indptr = None
        self.indices = None

    def solve(self, A, b, upper=False):
        U = A if upper else sp.triu(A, format='csr')
        U.sort_indices()
        same = self.indptr is not None and np.array_equal(U.indptr, self.indptr) and np.array_equal(U.indices, self.indices)
        b = np.asfortranarray(b, dtype=np.float64)
        if not same:
            self.s.set_phase(11)
            self.s._call_pardiso(U, b)
            self.indptr, self.indices = (U.indptr.copy(), U.indices.copy())
        self.s.set_phase(23)
        self._last_U = U
        return self.s._call_pardiso(U, b)

    @property
    def has_factors(self):
        return getattr(self, '_last_U', None) is not None

    def solve_stale(self, b):
        self.s.set_phase(33)
        return self.s._call_pardiso(self._last_U, np.asfortranarray(b, dtype=np.float64))


class CuDSS:
    """A sparse direct solver (GPU) for systems with one sparsity pattern: single precision factors with double precision
    refinement ('mixed'), or double precision ('double')."""

    REFINE_TOL = 1e-05
    FALLBACK_TOL = 0.0001
    FP32_NO_PIVOT = True
    REFINE_MAX = 6

    def __init__(self, mtype=-2, precision='mixed'):
        sa, self.mt = _nvmath_sparse()
        self.sa = sa
        self.kind = sa.DirectSolverMatrixType.SYMMETRIC if mtype == -2 else sa.DirectSolverMatrixType.SPD
        self.precision = precision
        self.dev = torch.device('cuda')
        self.indptr = self.indices = None
        self.slv = {}
        self.stats = dict(calls=0, refinements=0, fp64_fallbacks=0)

    def _solver(self, dtype):
        if dtype not in self.slv:
            sa = self.sa
            vals = torch.zeros(len(self.indices), dtype=dtype, device=self.dev)
            U = torch.sparse_csr_tensor(self.t_indptr, self.t_indices, vals, size=(self.n, self.n))
            b = torch.zeros((self.n, 1), dtype=dtype, device=self.dev)
            opts = sa.DirectSolverOptions(
                sparse_system_type=self.kind, sparse_system_view=sa.DirectSolverMatrixViewType.UPPER, multithreading_lib=self.mt
            )
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                s = sa.DirectSolver(U, b, options=opts, execution=sa.ExecutionCUDA())
                if dtype == torch.float32 and self.FP32_NO_PIVOT:
                    from nvmath.bindings import cudss

                    s.plan_config.pivot_type = cudss.PivotType.PIVOT_NONE
                s.plan()
            self.slv[dtype] = (s, vals, b)
        return self.slv[dtype]

    def free(self):
        for s, _, _ in self.slv.values():
            s.free()
        self.slv = {}

    def _new_pattern(self, U):
        self.free()
        n = U.shape[0]
        self.n = n
        self.indptr, self.indices = (U.indptr.copy(), U.indices.copy())
        self.t_indptr = torch.as_tensor(U.indptr, dtype=torch.int32, device=self.dev)
        self.t_indices = torch.as_tensor(U.indices, dtype=torch.int32, device=self.dev)
        r = np.repeat(np.arange(n, dtype=np.int64), np.diff(U.indptr))
        ku = r * n + U.indices
        strict = U.indices != r
        kl = U.indices[strict].astype(np.int64) * n + r[strict]
        key = np.unique(np.r_[ku, kl])
        rows = key // n
        indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
        self.t_pos_u = torch.as_tensor(np.searchsorted(key, ku), device=self.dev)
        self.t_pos_l = torch.as_tensor(np.searchsorted(key, kl), device=self.dev)
        self.t_strict = torch.as_tensor(np.flatnonzero(strict), device=self.dev)
        self.full_vals = torch.zeros(len(key), dtype=torch.float64, device=self.dev)
        self.full = torch.sparse_csr_tensor(
            torch.as_tensor(indptr, device=self.dev), torch.as_tensor(key % n, device=self.dev), self.full_vals, size=(n, n)
        )

    def _factor_solve(self, dtype, d64, b64):
        s, vals, b = self._solver(dtype)
        vals.copy_(d64.to(dtype))
        b.copy_(b64.to(dtype).reshape(-1, 1))
        s.factorize()
        return (s, b, s.solve().reshape(-1).to(torch.float64))

    def solve(self, A, b, upper=False):
        U = A if upper else sp.triu(A, format='csr')
        U.sort_indices()
        self.bind(U)
        return self.solve_device(torch.as_tensor(U.data, dtype=torch.float64, device=self.dev), b)

    def bind(self, U):
        if self.indptr is None or not (np.array_equal(U.indptr, self.indptr) and np.array_equal(U.indices, self.indices)):
            self._new_pattern(U)

    def solve_device(self, d64, b, device_out=False):
        self.stats['calls'] += 1
        out = (lambda v: v) if device_out else lambda v: v.cpu().numpy()
        b64 = (
            b.to(torch.float64)
            if torch.is_tensor(b)
            else torch.as_tensor(np.ascontiguousarray(b, dtype=np.float64), device=self.dev)
        )
        if self.precision != 'mixed':
            self._last = 'fp64'
            return out(self._factor_solve(torch.float64, d64, b64)[2])
        s, bb, x = self._factor_solve(torch.float32, d64, b64)
        self.full_vals[self.t_pos_u] = d64
        self.full_vals[self.t_pos_l] = d64[self.t_strict]
        self._last = 'fp32'
        x, res = self._refine(s, bb, x, b64)
        if res is not None and (not np.isfinite(res) or res > self.FALLBACK_TOL):
            self.stats['fp64_fallbacks'] += 1
            x = self._factor_solve(torch.float64, d64, b64)[2]
            self._last = 'fp64'
        return out(x)

    def _refine(self, s, bb, x, b64):
        bn = float(torch.linalg.norm(b64))
        if bn == 0.0:
            return (torch.zeros_like(b64), None)
        res = []
        for _ in range(self.REFINE_MAX):
            r = b64 - torch.mv(self.full, x)
            res.append(float(torch.linalg.norm(r)) / bn)
            if res[-1] <= self.REFINE_TOL or (len(res) >= 3 and res[-1] > 0.5 * res[-2]):
                break
            bb.copy_(r.to(torch.float32).reshape(-1, 1))
            x = x + s.solve().reshape(-1).to(torch.float64)
            self.stats['refinements'] += 1
        return (x, res[-1])

    @property
    def has_factors(self):
        return getattr(self, '_last', None) is not None

    def solve_stale(self, b):
        self.stats['stale'] = self.stats.get('stale', 0) + 1
        b64 = torch.as_tensor(np.ascontiguousarray(b, dtype=np.float64), device=self.dev)
        if self._last == 'fp64' or self.precision != 'mixed':
            s, _, bb = self.slv[torch.float64]
            bb.copy_(b64.reshape(-1, 1))
            return s.solve().reshape(-1).cpu().numpy()
        s, _, bb = self.slv[torch.float32]
        bb.copy_(b64.to(torch.float32).reshape(-1, 1))
        x, _ = self._refine(s, bb, s.solve().reshape(-1).to(torch.float64), b64)
        return x.cpu().numpy()


class CuDSSConstant:
    """A factorisation of a constant matrix on the GPU, reused for every right-hand side."""

    def __init__(self, A, spd=True):
        sa, mt = _nvmath_sparse()
        U = sp.triu(A, format='csr')
        U.sort_indices()
        dev = torch.device('cuda')
        n = U.shape[0]
        self.U = torch.sparse_csr_tensor(
            torch.as_tensor(U.indptr, dtype=torch.int32, device=dev),
            torch.as_tensor(U.indices, dtype=torch.int32, device=dev),
            torch.as_tensor(U.data, dtype=torch.float64, device=dev),
            size=(n, n),
        )
        self.b = torch.zeros((n, 1), dtype=torch.float64, device=dev)
        kind = sa.DirectSolverMatrixType.SPD if spd else sa.DirectSolverMatrixType.SYMMETRIC
        opts = sa.DirectSolverOptions(
            sparse_system_type=kind, sparse_system_view=sa.DirectSolverMatrixViewType.UPPER, multithreading_lib=mt
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.s = sa.DirectSolver(self.U, self.b, options=opts, execution=sa.ExecutionCUDA())
            self.s.plan()
            self.s.factorize()

    def solve(self, b):
        self.b.copy_(b.reshape(-1, 1))
        return self.s.solve().reshape(-1).clone()

    def free(self):
        if getattr(self, 's', None) is not None:
            self.s.free()
            self.s = None


_NVMATH = None
SOLVER = dict(linear='pardiso', fast=False, dynamic=False, cudss_site=None)


def configure(linear='pardiso', fast=False, dynamic=False, cudss_site=None):
    """The solver of every following solve: linear 'pardiso' (CPU), 'cudss' (GPU, mixed precision) or 'cudss64';
    fast keeps the Newton iterations on the GPU with the compiled element kernels; dynamic compiles them once for any mesh size;
    cudss_site: the site-packages folder of an environment with nvmath-python and nvidia-cudss (its libraries need a newer CUDA
    than torch's)."""
    SOLVER.update(linear=str(linear), fast=bool(fast), dynamic=bool(dynamic), cudss_site=cudss_site)


def data_solver(name):
    """The solver the training data was made with: 'cudss' (GPU, mixed precision, compiled kernels for any mesh, from
    the paths entry cudss_site), or 'pardiso' (CPU)."""
    if name == 'cudss':
        configure('cudss', fast=True, dynamic=True, cudss_site=paths.get('cudss_site'))
    else:
        configure('pardiso')


def _nvmath_sparse():
    """nvmath's sparse solver interface, with cuDSS loaded from its site-packages folder."""
    global _NVMATH
    if _NVMATH is None:
        site = SOLVER['cudss_site']
        if site:
            if site not in sys.path:
                sys.path.append(site)
            roots = [os.path.join(site, 'nvidia')]
            try:
                import backports

                bp = os.path.join(site, 'backports')
                if os.path.isdir(bp) and bp not in list(backports.__path__):
                    backports.__path__.append(bp)
            except ImportError:
                pass
        else:
            import nvidia

            roots = list(nvidia.__path__)
        for lib in sorted((p for r in roots for p in glob.glob(os.path.join(r, '*', 'lib', 'libcudss.so.*')))):
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        from nvmath.sparse import advanced as sa

        libs = [p for r in roots for p in glob.glob(os.path.join(r, '*', 'lib', 'libcudss_mtlayer_gomp.so.*'))]
        _NVMATH = (sa, libs[0] if libs else None)
    return _NVMATH


def make_linear_solver(mtype):
    """The linear solver configure() chose for systems of a type (symmetric positive definite or indefinite)."""
    kind = SOLVER['linear']
    if kind in ('cudss', 'cudss64'):
        return CuDSS(mtype, precision='mixed' if kind == 'cudss' else 'double')
    return Pardiso(mtype)


def _structure(M):
    M.sort_indices()
    return (np.repeat(np.arange(M.shape[0]), np.diff(M.indptr)), M.indices.astype(np.int64))


def _pattern(rows, cols, n_rows, n_cols):
    key = rows.astype(np.int64) * n_cols + cols
    uniq, inv = np.unique(key, return_inverse=True)
    r = uniq // n_cols
    c = uniq % n_cols
    pat = sp.csr_matrix((np.zeros(len(uniq)), (r, c)), shape=(n_rows, n_cols))
    pat.sort_indices()
    return (pat, inv, uniq)


def _contact_eval(xc, d, nrm, area, ref, lam, nl, kappa, dhat, mu, eps, penalty, k_pen, plate, fric, need):
    if penalty:
        pen = torch.clamp(-d, min=0.0)
        b, db, ddb = (0.5 * k_pen * pen * pen, -k_pen * pen, k_pen * (d < 0).to(d.dtype))
        bad = torch.zeros((), dtype=torch.bool, device=d.device)
    else:
        act = d < dhat
        bad = ((d <= 0) & act).any()
        da = torch.where(act, torch.clamp(d, min=1e-30), torch.full_like(d, dhat))
        lg = torch.log(da / dhat)
        dd = da - dhat
        z = torch.zeros_like(d)
        b = torch.where(act, -kappa * dd * dd * lg, z)
        db = torch.where(act, -kappa * (2 * dd * lg + dd * dd / da), z)
        ddb = torch.where(act, -kappa * (2 * lg + 4 * dd / da - dd * dd / (da * da)), z)
    e = (area * b).sum()
    if fric:
        if plate:
            u = xc[:, :2] - ref
        else:
            w = xc - ref
            u = w - (w * nl).sum(1, keepdim=True) * nl
        s = torch.sqrt((u * u).sum(1))
        stick = s < eps
        e = e + (mu * lam * torch.where(stick, s * s / eps - s * s * s / (3 * eps * eps) + eps / 3, s)).sum()
    e = torch.where(bad, torch.full_like(e, float('inf')), e)
    if need == 0:
        return (e, None, None)
    if plate:
        gc = torch.stack([torch.zeros_like(d), torch.zeros_like(d), area * db], 1)
    else:
        gc = (area * db)[:, None] * nrm
    if fric:
        f1s = torch.where(stick, 2 / eps - s / eps**2, 1 / torch.clamp(s, min=1e-30))
        gf = (mu * lam * f1s)[:, None] * u
        gc = gc + (torch.cat([gf, torch.zeros_like(d)[:, None]], 1) if plate else gf)
    if need == 1:
        return (e, gc, None)
    segs = []
    kb = area * torch.clamp(ddb, min=0.0)
    if plate:
        segs.append(kb)
    else:
        for a in range(3):
            for b_ in range(3):
                segs.append(kb * nrm[:, a] * nrm[:, b_])
    if fric:
        k = mu * lam * f1s
        uh = u / torch.clamp(s, min=1e-30)[:, None]
        f1p = torch.where(stick, 2 / eps - 2 * s / eps**2, torch.zeros_like(s))
        dim = 2 if plate else 3
        for a in range(dim):
            for b_ in range(dim):
                Pab = (1.0 if a == b_ else 0.0) if plate else (1.0 if a == b_ else 0.0) - nl[:, a] * nl[:, b_]
                val = k * (Pab - uh[:, a] * uh[:, b_]) + mu * lam * f1p * uh[:, a] * uh[:, b_]
                segs.append(torch.where(s < 1e-12, k * Pab, val))
    return (e, gc, torch.cat(segs))


_CONTACT_FN = {}


class Solver:
    """One tissue volume, its contacts and the Newton solve of its equilibrium."""

    def __init__(self, mesh: Mesh, prescribed: np.ndarray, contact: ContactSet, pivot=None, bp_beta=0.0):
        self.mesh = mesh
        N = len(mesh.nodes)
        self.N = N
        self.is_p = np.zeros(N, bool)
        self.is_p[prescribed] = True
        self.free = np.flatnonzero(~self.is_p)
        self.presc = np.flatnonzero(self.is_p)
        self.contact = contact
        self.pivot = np.zeros(3) if pivot is None else np.asarray(pivot, float)
        tets = np.asarray(mesh.tets, np.int64)
        X = mesh.nodes[tets]
        Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2) if mesh.Dm is None else mesh.Dm
        vol = np.linalg.det(Dm) / 6
        if np.any(vol <= 0):
            raise ValueError(f'{np.sum(vol <= 0)} rest elements with non-positive volume')
        Dinv = np.linalg.inv(Dm)
        G = np.concatenate([-Dinv.sum(1, keepdims=True), Dinv], axis=1)
        self.vol = vol
        self.tG = torch.tensor(G, dtype=DTYPE, device=DEVICE)
        self.tvol = torch.tensor(vol, dtype=DTYPE, device=DEVICE)
        self.tparams = torch.tensor(mesh.params, dtype=DTYPE, device=DEVICE)
        self.ttets = torch.tensor(tets, dtype=torch.long, device=DEVICE)
        E = len(tets)
        kappa = np.zeros(E) if mesh.kappa is None else np.asarray(mesh.kappa, float)
        self.anp = bool(np.any(kappa > 0))
        Vn = np.zeros(N)
        np.add.at(Vn, tets.ravel(), np.repeat(vol / 4, 4))
        kn = np.zeros(N)
        np.add.at(kn, tets.ravel(), np.repeat(vol * kappa / 4, 4))
        self.kn = np.divide(kn, Vn, out=np.zeros(N), where=Vn > 0)
        self.tVn = torch.tensor(Vn, dtype=DTYPE, device=DEVICE)
        self.bp_beta = bp_beta
        if self.anp:
            has = np.flatnonzero(self.kn > 0)
            pidx = -np.ones(N, np.int64)
            pidx[has] = np.arange(len(has))
            Dd = Vn[has] / self.kn[has]
            h = (6 * np.sqrt(2) * vol) ** 0.3333333333333333
            mu_e = np.maximum(mesh.params[:, 0], 1e-12)
            ce = bp_beta * h**2 / (2 * mu_e) * vol
            Ge = np.einsum('eaj,ebj->eab', G, G) * ce[:, None, None]
            li = pidx[np.repeat(tets, 4, axis=1)].reshape(-1, 4, 4)
            lj = pidx[np.tile(tets, (1, 4))].reshape(-1, 4, 4)
            ok = (li >= 0) & (lj >= 0)
            nh = len(has)
            L = sp.csr_matrix((Ge[ok], (li[ok], lj[ok])), shape=(nh, nh))
            self.A_p = (sp.diags(Dd) + L).tocsr()
            self.A_p.sum_duplicates()
            self.A_p.sort_indices()
            self._A_solve = sla.factorized(self.A_p.tocsc())
            self._has_t = torch.tensor(has, dtype=torch.long, device=DEVICE)
        dof = (3 * tets[:, :, None] + np.arange(3)[None, None]).reshape(-1, 12)
        rows = np.r_[np.repeat(dof, 12, axis=1).ravel(), np.arange(3 * N)]
        cols = np.r_[np.tile(dof, (1, 12)).ravel(), np.arange(3 * N)]
        self.pattern, inv, uniq = _pattern(rows, cols, 3 * N, 3 * N)
        self.nnz = len(uniq)
        self.scatter = inv[: -3 * N]
        self.diag_pos = inv[-3 * N :]
        lut = dict(zip(uniq.tolist(), range(len(uniq))))
        cid = contact.ids
        self.cxy = {(a, b): np.array([lut[(3 * i + a) * (3 * N) + 3 * i + b] for i in cid]) for a in range(2) for b in range(2)}
        if contact.obstacle is not None:
            self.cblk = {
                (a, b): np.array([lut[(3 * i + a) * (3 * N) + 3 * i + b] for i in cid]) for a in range(3) for b in range(3)
            }
        self._n_lag = None
        if self.anp:
            brow = np.repeat(tets, 12, axis=1).ravel()
            bcol = np.tile(dof, (1, 4)).ravel()
            self.Bpattern, self.Bscatter, _ = _pattern(brow, bcol, N, 3 * N)
        self._build_reduction()
        self._build_kkt()
        self.closed_form = mesh.params.shape[1] in (4, 6, 11, 13, 15)
        self.projection = 'auto' if self.anp else 'clamp'
        self.t_scatter = torch.as_tensor(self.scatter, dtype=torch.long, device=DEVICE)
        self.t_Bscatter = torch.as_tensor(self.Bscatter, dtype=torch.long, device=DEVICE) if self.anp else None
        self.fast = SOLVER['fast'] and DEVICE.type == 'cuda' and self.closed_form

    def _build_reduction(self):
        N = self.N
        nf = len(self.free)
        fr = (3 * self.free[:, None] + np.arange(3)).ravel()
        pr = (3 * self.presc[:, None] + np.arange(3)).ravel()
        rows = np.r_[fr, pr]
        cols = np.r_[np.arange(3 * nf), 3 * nf + np.tile(np.arange(3), len(self.presc))]
        self.P = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * N, 3 * nf + 3))
        self.nq = 3 * nf + 3

    def _build_kkt(self):
        N, nf = (self.N, len(self.free))
        dmap = np.empty(3 * N, np.int64)
        dmap[(3 * self.free[:, None] + np.arange(3)).ravel()] = np.arange(3 * nf)
        dmap[(3 * self.presc[:, None] + np.arange(3)).ravel()] = 3 * nf + np.tile(np.arange(3), len(self.presc))
        self.dmap = dmap
        nq = self.nq
        pr, pc = _structure(self.pattern)
        r, c = (dmap[pr], dmap[pc])
        up = r <= c
        rows = [r[up]]
        cols = [c[up]]
        self._h_sel = np.flatnonzero(up)
        npress = 0
        if self.anp:
            has = np.flatnonzero(self.kn > 0)
            pidx = -np.ones(N, np.int64)
            pidx[has] = np.arange(len(has))
            br, bc = _structure(self.Bpattern)
            keepb = pidx[br] >= 0
            self._b_sel = np.flatnonzero(keepb)
            rows.append(dmap[bc[keepb]])
            cols.append(nq + pidx[br[keepb]])
            npress = len(has)
            ar, ac = _structure(self.A_p)
            upA = ar <= ac
            self._a_sel = np.flatnonzero(upA)
            rows.append(nq + ar[upA])
            cols.append(nq + ac[upA])
        rows.append(np.arange(nq))
        cols.append(np.arange(nq))
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        n_tot = nq + npress
        self.kkt_pattern, inv, uniq = _pattern(rows, cols, n_tot, n_tot)
        k = 0
        nh = len(self._h_sel)
        self._kkt_h = inv[k : k + nh]
        k += nh
        if self.anp:
            nb = len(self._b_sel)
            self._kkt_b = inv[k : k + nb]
            k += nb
            na = len(self._a_sel)
            self._kkt_d = inv[k : k + na]
            k += na
        self._kkt_diag = inv[k : k + nq]
        self.n_kkt = n_tot
        kr, kc = _structure(self.kkt_pattern)
        self._t_entries = [np.flatnonzero((kr == 3 * nf + m) | (kc == 3 * nf + m)) for m in range(3)]
        self._t_diag = [np.flatnonzero((kr == 3 * nf + m) & (kc == 3 * nf + m))[0] for m in range(3)]

    def assemble_kkt(self, hdata, bdata, free_t):
        data = np.bincount(self._kkt_h, weights=hdata[self._h_sel], minlength=self.kkt_pattern.nnz)
        diag_mean = None
        if self.anp:
            Ad = self.A_p.diagonal()
            diag_mean = np.abs(data[self._kkt_diag]).mean()
            a = np.sqrt(diag_mean / max(Ad.mean(), 1e-300))
            data += np.bincount(self._kkt_b, weights=a * bdata[self._b_sel], minlength=self.kkt_pattern.nnz)
            np.add.at(data, self._kkt_d, -a * a * self.A_p.data[self._a_sel])
        else:
            a = 1.0
            diag_mean = np.abs(data[self._kkt_diag]).mean()
        data[self._kkt_diag] += 1e-10 * max(diag_mean, 1e-12)
        for m in range(3):
            if not free_t[m]:
                data[self._t_entries[m]] = 0.0
                data[self._t_diag[m]] = 1.0
        K = self.kkt_pattern.copy()
        K.data = data
        return (K, a)

    def reduce_gradient(self, g):
        return np.bincount(self.dmap, weights=g, minlength=self.nq)

    def prescribed_positions(self, R, t):
        X = self.mesh.nodes[self.presc]
        return (X - self.pivot) @ R.T + self.pivot + t

    def release(self):
        for name in ('_lin', '_Ap_dev'):
            obj = getattr(self, name, None)
            if obj is not None and hasattr(obj, 'free'):
                obj.free()
            if hasattr(self, name):
                delattr(self, name)

    def set_prescribed(self, Xp):
        """Places the bone and nail nodes (and the cut) at given positions."""
        self.mesh.nodes[self.presc] = np.asarray(Xp, float)
        if hasattr(self, '_t_Xp'):
            self._t_Xp = torch.as_tensor(self.mesh.nodes[self.presc], dtype=DTYPE, device=DEVICE)

    def set_rest(self, Dm, params=None):
        """New stress-free element shapes (and material rows) on the same mesh: the reference follows the skeleton."""
        if self.anp and self.bp_beta:
            raise NotImplementedError('set_rest: bp_beta > 0')
        Dm = np.asarray(Dm, float)
        vol = np.linalg.det(Dm) / 6
        if np.any(vol <= 0):
            raise ValueError(f'{np.sum(vol <= 0)} rest elements with non-positive volume')
        Dinv = np.linalg.inv(Dm)
        G = np.concatenate([-Dinv.sum(1, keepdims=True), Dinv], axis=1)
        self.mesh.Dm = Dm
        self.vol = vol
        self.tG = torch.tensor(G, dtype=DTYPE, device=DEVICE)
        self.tvol = torch.tensor(vol, dtype=DTYPE, device=DEVICE)
        if params is not None:
            self.mesh.params = np.asarray(params, float)
            self.tparams = torch.tensor(self.mesh.params, dtype=DTYPE, device=DEVICE)
        tets = np.asarray(self.mesh.tets, np.int64)
        kappa = np.zeros(len(tets)) if self.mesh.kappa is None else np.asarray(self.mesh.kappa, float)
        Vn = np.zeros(self.N)
        np.add.at(Vn, tets.ravel(), np.repeat(vol / 4, 4))
        kn = np.zeros(self.N)
        np.add.at(kn, tets.ravel(), np.repeat(vol * kappa / 4, 4))
        self.kn = np.divide(kn, Vn, out=np.zeros(self.N), where=Vn > 0)
        self.tVn = torch.tensor(Vn, dtype=DTYPE, device=DEVICE)
        if self.anp:
            has = self._has_t.cpu().numpy()
            Dd = Vn[has] / self.kn[has]
            self.A_p = sp.diags(Dd).tocsr()
            self.A_p.sort_indices()
            self._A_solve = lambda b, _d=Dd: b / _d
        if hasattr(self, '_Bm'):
            if self.anp:
                self._t_Ap = torch.as_tensor(self.A_p.data[self._a_sel], dtype=DTYPE, device=DEVICE)
                self._Ad_mean = float(self.A_p.diagonal().mean())
                self._Ap_diag = torch.as_tensor(self.A_p.diagonal(), dtype=DTYPE, device=DEVICE)
            eye3 = torch.eye(3, dtype=torch.float32, device=DEVICE)
            self._Bm = (self.tG.float()[:, :, None, None, :] * eye3[None, None, :, :, None]).reshape(-1, 12, 9)
            self._BmT = self._Bm.transpose(1, 2).contiguous()
            self._vol32 = self.tvol.float()

    def assemble_x(self, q_free, R, t):
        x = np.empty((self.N, 3))
        x[self.free] = q_free.reshape(-1, 3)
        x[self.presc] = self.prescribed_positions(R, t)
        return x

    def _F(self, x):
        tx = torch.as_tensor(x, dtype=DTYPE, device=DEVICE)
        return torch.einsum('eam,eaj->emj', tx[self.ttets], self.tG)

    def volumetric_nodal(self, J):
        """Nodal volume ratios, pressures and volumetric energy (average nodal pressure)."""
        vn = torch.zeros(self.N, dtype=DTYPE, device=DEVICE)
        vn.index_add_(0, self.ttets.reshape(-1), (self.tvol * J / 4).repeat_interleave(4))
        Jn = torch.where(self.tVn > 0, vn / torch.clamp(self.tVn, min=1e-30), torch.ones_like(vn))
        b = (vn - self.tVn)[self._has_t].cpu().numpy()
        p_has = self._A_solve(b)
        pn = torch.zeros(self.N, dtype=DTYPE, device=DEVICE)
        pn[self._has_t] = torch.as_tensor(p_has, dtype=DTYPE, device=DEVICE)
        e = 0.5 * float(b @ p_has)
        return (Jn, pn, e)

    def elastic(self, x, need=2, projection=None):
        """The elastic energy, its gradient and Hessian blocks."""
        F = self._F(x)
        zero = torch.zeros(len(self.vol), dtype=DTYPE, device=DEVICE)
        if self.anp:
            J = _det_v(F)
            Jn, pn, e_vol = self.volumetric_nodal(J)
            pbar = pn[self.ttets].mean(1)
        else:
            e_vol, pbar, pn = (0.0, zero, None)
        if self.closed_form:
            from fulldexart.hand_simulation.deformable_hand.fem_kernels import psi_batched

            e = (self.tvol * psi_batched(F, self.tparams, zero, need=0)[0]).sum() + e_vol
        else:
            e = (self.tvol * _psi_val(F, self.tparams, zero)).sum() + e_vol
        e = float(e)
        if need == 0:
            return (e, None, None, None)
        if self.closed_form:
            _, Pk, H = psi_batched(F, self.tparams, pbar, need=need)
        else:
            Pk, H = (_psi_grad(F, self.tparams, pbar), None)
        fe = torch.einsum('emj,eaj->eam', Pk, self.tG) * self.tvol[:, None, None]
        g = torch.zeros((self.N, 3), dtype=DTYPE, device=DEVICE)
        g.index_add_(0, self.ttets.reshape(-1), fe.reshape(-1, 3))
        g = g.cpu().numpy().ravel()
        if need == 1:
            return (e, g, None, None)
        H = (_psi_hess(F, self.tparams, pbar) if H is None else H).reshape(-1, 9, 9)
        H = self._project(H, F, zero, projection)
        He = torch.einsum('eaj,emjnl,ebl->eambn', self.tG, H, self.tG) * self.tvol[:, None, None, None, None]
        hd = torch.zeros(self.nnz, dtype=DTYPE, device=DEVICE)
        hd.index_add_(0, self.t_scatter, He.reshape(-1))
        hdata = hd.cpu().numpy()
        bdata = None
        if self.anp:
            dJ = _det_grad(F)
            gJ = torch.einsum('emj,eaj->eam', dJ, self.tG) * (self.tvol / 4)[:, None, None]
            vals = gJ.reshape(len(self.vol), 1, 12).expand(-1, 4, -1).reshape(-1)
            bd = torch.zeros(self.Bpattern.nnz, dtype=DTYPE, device=DEVICE)
            bd.index_add_(0, self.t_Bscatter, vals)
            bdata = bd.cpu().numpy()
        return (e, g, hdata, bdata)

    def gap(self, x):
        c = self.contact
        if c.obstacle is None:
            d = x[c.ids, 2] - c.plane_z
            return (d, np.broadcast_to(np.array([0.0, 0.0, 1.0]), (len(d), 3)))
        return c.obstacle.query(x[c.ids])

    def _project(self, H, F, zero, mode=None):
        sym = lambda A: 0.5 * (A + A.transpose(1, 2))

        def clamp(A, mode):
            w, U = torch.linalg.eigh(sym(A))
            w = torch.abs(w) if mode == 'abs' else torch.clamp(w, min=0.0)
            return U * w[:, None, :] @ U.transpose(1, 2)

        mode = self.projection if mode is None else mode
        if mode in ('none', 'auto'):
            out = sym(H)
        elif mode == 'dev':
            if self.closed_form:
                from fulldexart.hand_simulation.deformable_hand.fem_kernels import psi_batched

                H0 = psi_batched(F, self.tparams, zero, need=2)[2].reshape(-1, 9, 9)
            else:
                H0 = _psi_hess(F, self.tparams, zero).reshape(-1, 9, 9)
            out = clamp(H0, 'clamp') + sym(H - H0)
        else:
            out = clamp(H, mode)
        return out.reshape(-1, 3, 3, 3, 3)

    def barrier(self, z):
        return self.barrier_d(z - self.contact.plane_z)

    def barrier_d(self, d):
        c = self.contact
        if c.law == 'penalty':
            pen = np.maximum(-d, 0.0)
            return (0.5 * c.k_pen * pen**2, -c.k_pen * pen, c.k_pen * (d < 0))
        act = d < c.dhat
        b = np.zeros_like(d)
        db = np.zeros_like(d)
        ddb = np.zeros_like(d)
        if np.any(d[act] <= 0):
            return (None, None, None)
        da = d[act]
        lg = np.log(da / c.dhat)
        b[act] = -c.kappa * (da - c.dhat) ** 2 * lg
        db[act] = -c.kappa * (2 * (da - c.dhat) * lg + (da - c.dhat) ** 2 / da)
        ddb[act] = -c.kappa * (2 * lg + 4 * (da - c.dhat) / da - (da - c.dhat) ** 2 / da**2)
        return (b, db, ddb)

    def total(self, x, t, prev, load, need=2, projection=None):
        """The total energy with contact and friction, its gradient and Hessian blocks."""
        c = self.contact
        if c.obstacle is not None:
            return self._total_obstacle(x, t, prev, load, need, projection)
        e, g, hdata, bdata = self.elastic(x, need, projection)
        b, db, ddb = self.barrier(x[c.ids, 2])
        if b is None:
            return (np.inf, None, None, None)
        e += float(np.dot(c.area, b)) + float(np.dot(load, t))
        fric = c.mu > 0 and prev is not None and (prev.lam is not None)
        if fric:
            ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids, :2]
            u = x[c.ids, :2] - ref
            s = np.linalg.norm(u, axis=1)
            lam, eps = (prev.lam, c.eps)
            stick = s < eps
            e += float(np.sum(c.mu * lam * np.where(stick, s**2 / eps - s**3 / (3 * eps**2) + eps / 3, s)))
        if need == 0:
            return (e, None, None, None)
        g = g.copy()
        np.add.at(g, 3 * c.ids + 2, c.area * db)
        if fric:
            f1s = np.where(stick, 2 / eps - s / eps**2, 1 / np.maximum(s, 1e-30))
            gf = (c.mu * lam * f1s)[:, None] * u
            np.add.at(g, 3 * c.ids, gf[:, 0])
            np.add.at(g, 3 * c.ids + 1, gf[:, 1])
        if need == 1:
            return (e, g, None, None)
        hdata = hdata.copy()
        hdata[self.diag_pos[3 * c.ids + 2]] += c.area * np.maximum(ddb, 0)
        if fric:
            k = c.mu * lam * f1s
            uh = u / np.maximum(s, 1e-30)[:, None]
            f1p = np.where(stick, 2 / eps - 2 * s / eps**2, 0.0)
            for a in range(2):
                for b_ in range(2):
                    val = k * ((a == b_) - uh[:, a] * uh[:, b_]) + c.mu * lam * f1p * uh[:, a] * uh[:, b_]
                    val = np.where(s < 1e-12, k * (a == b_), val)
                    hdata[self.cxy[a, b_]] += val
        return (e, g, hdata, bdata)

    def _total_obstacle(self, x, t, prev, load, need, projection=None):
        c = self.contact
        e, g, hdata, bdata = self.elastic(x, need, projection)
        d, nrm = c.obstacle.query(x[c.ids])
        b, db, ddb = self.barrier_d(d)
        if b is None:
            return (np.inf, None, None, None)
        e += float(np.dot(c.area, b)) + float(np.dot(load, t))
        fric = c.mu > 0 and prev is not None and (prev.lam is not None)
        if fric:
            nl = self._n_lag
            ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids]
            w = x[c.ids] - ref
            u = w - (w * nl).sum(1, keepdims=True) * nl
            s = np.linalg.norm(u, axis=1)
            lam, eps = (prev.lam, c.eps)
            stick = s < eps
            e += float(np.sum(c.mu * lam * np.where(stick, s**2 / eps - s**3 / (3 * eps**2) + eps / 3, s)))
        if need == 0:
            return (e, None, None, None)
        g = g.copy()
        for k in range(3):
            np.add.at(g, 3 * c.ids + k, c.area * db * nrm[:, k])
        if fric:
            f1s = np.where(stick, 2 / eps - s / eps**2, 1 / np.maximum(s, 1e-30))
            gf = (c.mu * lam * f1s)[:, None] * u
            for k in range(3):
                np.add.at(g, 3 * c.ids + k, gf[:, k])
        if need == 1:
            return (e, g, None, None)
        hdata = hdata.copy()
        kb = c.area * np.maximum(ddb, 0)
        for a in range(3):
            for b_ in range(3):
                hdata[self.cblk[a, b_]] += kb * nrm[:, a] * nrm[:, b_]
        if fric:
            k = c.mu * lam * f1s
            uh = u / np.maximum(s, 1e-30)[:, None]
            f1p = np.where(stick, 2 / eps - 2 * s / eps**2, 0.0)
            for a in range(3):
                for b_ in range(3):
                    Pab = (a == b_) - nl[:, a] * nl[:, b_]
                    val = k * (Pab - uh[:, a] * uh[:, b_]) + c.mu * lam * f1p * uh[:, a] * uh[:, b_]
                    val = np.where(s < 1e-12, k * Pab, val)
                    hdata[self.cblk[a, b_]] += val
        return (e, g, hdata, bdata)

    def _setup_fast(self):
        dev = DEVICE
        f2k = -np.ones(self.nnz, np.int64)
        f2k[self._h_sel] = self._kkt_h
        self._f2k = f2k
        e2k = f2k[self.scatter]
        keep = np.flatnonzero(e2k >= 0)
        self._t_e_keep = torch.as_tensor(keep, device=dev)
        self._t_e2k = torch.as_tensor(e2k[keep], device=dev)
        self._t_kkt_diag = torch.as_tensor(self._kkt_diag, device=dev)
        self._t_t_entries = [torch.as_tensor(v, device=dev) for v in self._t_entries]
        if self.anp:
            b2k = -np.ones(self.Bpattern.nnz, np.int64)
            b2k[self._b_sel] = self._kkt_b
            eb2k = b2k[self.Bscatter]
            keepb = np.flatnonzero(eb2k >= 0)
            self._t_b_keep = torch.as_tensor(keepb, device=dev)
            self._t_b2k = torch.as_tensor(eb2k[keepb], device=dev)
            self._t_kkt_d = torch.as_tensor(self._kkt_d, device=dev)
            self._t_Ap = torch.as_tensor(self.A_p.data[self._a_sel], dtype=DTYPE, device=dev)
            self._Ad_mean = float(self.A_p.diagonal().mean())
            self._Ap_dev = None
            self._Ap_diag = None
            if self.A_p.nnz == self.A_p.shape[0]:
                self._Ap_diag = torch.as_tensor(self.A_p.diagonal(), dtype=DTYPE, device=dev)
            else:
                try:
                    self._Ap_dev = CuDSSConstant(self.A_p, spd=True)
                except Exception as e:
                    print(f'fast path: A_p on the CPU ({type(e).__name__}: {e})', flush=True)
        c = self.contact
        self._hpos = {'z': self.diag_pos[3 * c.ids + 2]}
        for k, v in self.cxy.items():
            self._hpos[('xy',) + k] = v
        for k, v in getattr(self, 'cblk', {}).items():
            self._hpos[('blk',) + k] = v
        self._hkkt = {}
        self._hcat = {}
        self._t_cids = torch.as_tensor(c.ids, device=dev)
        self._t_area = torch.as_tensor(c.area, dtype=DTYPE, device=dev)
        self._t_free = torch.as_tensor(self.free, device=dev)
        self._t_presc = torch.as_tensor(self.presc, device=dev)
        self._t_Xp = torch.as_tensor(self.mesh.nodes[self.presc], dtype=DTYPE, device=dev)
        cpos = np.searchsorted(self.free, c.ids)
        self._t_cpos3 = torch.as_tensor(3 * cpos[:, None] + np.arange(3), device=dev)
        self._frc_src = None
        for k, pos in self._hpos.items():
            kp = f2k[pos]
            ok = np.flatnonzero(kp >= 0)
            self._hkkt[k] = (torch.as_tensor(ok, device=dev), torch.as_tensor(kp[ok], device=dev))
        eye3 = torch.eye(3, dtype=torch.float32, device=dev)
        self._Bm = (self.tG.float()[:, :, None, None, :] * eye3[None, None, :, :, None]).reshape(-1, 12, 9)
        self._BmT = self._Bm.transpose(1, 2).contiguous()
        self._vol32 = self.tvol.float()
        self._kkt_nnz = self.kkt_pattern.nnz
        if isinstance(getattr(self, '_lin', None), CuDSS):
            self._lin.bind(self.kkt_pattern)

    def _F_fast(self, x):
        tx = torch.as_tensor(x, dtype=DTYPE, device=DEVICE)
        return (tx[self.ttets][:, :, :, None] * self.tG[:, :, None, :]).sum(1)

    def _vol_nodal_fast(self, J, dev=False):
        vn = torch.zeros(self.N, dtype=DTYPE, device=DEVICE)
        vn.index_add_(0, self.ttets.reshape(-1), (self.tvol * J / 4).repeat_interleave(4))
        b = (vn - self.tVn)[self._has_t]
        if self._Ap_diag is not None:
            p_has = b / self._Ap_diag
        elif self._Ap_dev is not None:
            p_has = self._Ap_dev.solve(b)
        else:
            p_has = torch.as_tensor(self._A_solve(b.cpu().numpy()), dtype=DTYPE, device=DEVICE)
        pn = torch.zeros(self.N, dtype=DTYPE, device=DEVICE)
        pn[self._has_t] = p_has
        e = 0.5 * (b @ p_has)
        return (pn, e if dev else float(e))

    def _elastic_fast(self, x, need, projection=None, F=None, dev=False):
        from fulldexart.hand_simulation.deformable_hand import fem_kernels as fk

        if F is None:
            F = self._F_fast(x)
        zero = torch.zeros(len(self.vol), dtype=DTYPE, device=DEVICE)
        J = _det_fast(F)
        if self.anp:
            pn, e_vol = self._vol_nodal_fast(J, dev)
            pbar = pn[self.ttets].mean(1)
        else:
            pn, e_vol, pbar = (None, 0.0, zero)
        ck = fk.compiled_kernels()
        if need == 0:
            ee = ck[0](F, self.tparams, zero) if ck else fk.psi_batched(F, self.tparams, zero, need=0)[0]
            e0 = (self.tvol * ee).sum() + e_vol
            return (e0 if dev else float(e0), None, None, None)
        if ck:
            q = ck[1](F, self.tparams, pbar)
            ep, Pk = (q['e'], q['P'])
        else:
            ep, Pk, Hk = fk.psi_batched(F, self.tparams, pbar, need=need)
        e = (self.tvol * (ep - pbar * J)).sum() + e_vol
        if not dev:
            e = float(e)
        fe = (Pk[:, None, :, :] * self.tG[:, :, None, :]).sum(-1) * self.tvol[:, None, None]
        g = torch.zeros((self.N, 3), dtype=DTYPE, device=DEVICE)
        g.index_add_(0, self.ttets.reshape(-1), fe.reshape(-1, 3))
        if not dev:
            g = g.cpu().numpy().ravel()
        if need == 1:
            return (e, g, None, None)
        mode = self.projection if projection is None else projection
        if ck and mode in ('none', 'auto'):
            blocks = ck[2](F, q, self._Bm, self._BmT, self._vol32)
        elif ck and mode in ('clamp', 'abs'):
            w, U = torch.linalg.eigh(ck[3](F, q))
            blocks = ck[4](w, U, self._Bm, self._BmT, self._vol32, mode == 'abs')
        else:
            if ck:
                Hs = fk.hessian9_fast(F, q, dtype=torch.float32)
            else:
                Hs = Hk.reshape(-1, 9, 9)
                Hs = (0.5 * (Hs + Hs.transpose(1, 2))).float()
            if mode in ('clamp', 'abs'):
                w, U = torch.linalg.eigh(Hs)
                w = torch.abs(w) if mode == 'abs' else torch.clamp(w, min=0.0)
                Hs = U * w[:, None, :] @ U.transpose(1, 2)
            elif mode == 'dev':
                HJ = (F.reshape(-1, 9).float() @ fk._hj_map(torch.float32, F.device)).reshape(-1, 9, 9)
                H0 = Hs - pbar.float()[:, None, None] * HJ
                w, U = torch.linalg.eigh(H0)
                Hs = U * torch.clamp(w, min=0.0)[:, None, :] @ U.transpose(1, 2) + pbar.float()[:, None, None] * HJ
            blocks = torch.bmm(torch.bmm(self._Bm, Hs), self._BmT) * self._vol32[:, None, None]
        kd = torch.zeros(self._kkt_nnz, dtype=DTYPE, device=DEVICE)
        kd.index_add_(0, self._t_e2k, blocks.reshape(-1)[self._t_e_keep].to(DTYPE))
        bv = None
        if self.anp:
            C = (
                q['C']
                if ck
                else torch.stack(
                    [
                        torch.linalg.cross(F[:, 1], F[:, 2]),
                        torch.linalg.cross(F[:, 2], F[:, 0]),
                        torch.linalg.cross(F[:, 0], F[:, 1]),
                    ],
                    dim=1,
                )
            )
            gJ = (C[:, None, :, :] * self.tG[:, :, None, :]).sum(-1) * (self.tvol / 4)[:, None, None]
            bv = gJ.reshape(len(self.vol), 1, 12).expand(-1, 4, -1).reshape(-1)
        return (e, g, kd, bv)

    def _contact_terms(self, x, prev, need):
        c = self.contact
        if c.obstacle is None:
            d = x[c.ids, 2] - c.plane_z
            nrm = None
        else:
            d, nrm = c.obstacle.query(x[c.ids])
        b, db, ddb = self.barrier_d(d)
        if b is None:
            return None
        e_b = float(np.dot(c.area, b))
        fric = c.mu > 0 and prev is not None and (prev.lam is not None)
        e_f = 0.0
        if fric:
            if c.obstacle is None:
                ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids, :2]
                u = x[c.ids, :2] - ref
            else:
                nl = self._n_lag
                ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids]
                w = x[c.ids] - ref
                u = w - (w * nl).sum(1, keepdims=True) * nl
            s = np.linalg.norm(u, axis=1)
            lam, eps = (prev.lam, c.eps)
            stick = s < eps
            e_f = float(np.sum(c.mu * lam * np.where(stick, s**2 / eps - s**3 / (3 * eps**2) + eps / 3, s)))
        if need == 0:
            return ((e_b, e_f), None, None)
        grads, hess = ([], [])
        if c.obstacle is None:
            grads.append((3 * c.ids + 2, c.area * db))
        else:
            for k in range(3):
                grads.append((3 * c.ids + k, c.area * db * nrm[:, k]))
        if fric:
            f1s = np.where(stick, 2 / eps - s / eps**2, 1 / np.maximum(s, 1e-30))
            gf = (c.mu * lam * f1s)[:, None] * u
            for k in range(u.shape[1]):
                grads.append((3 * c.ids + k, gf[:, k]))
        if need == 1:
            return ((e_b, e_f), grads, None)
        if c.obstacle is None:
            hess.append(('z', c.area * np.maximum(ddb, 0)))
        else:
            kb = c.area * np.maximum(ddb, 0)
            for a in range(3):
                for b_ in range(3):
                    hess.append((('blk', a, b_), kb * nrm[:, a] * nrm[:, b_]))
        if fric:
            k = c.mu * lam * f1s
            uh = u / np.maximum(s, 1e-30)[:, None]
            f1p = np.where(stick, 2 / eps - 2 * s / eps**2, 0.0)
            dim = u.shape[1]
            for a in range(dim):
                for b_ in range(dim):
                    Pab = float(a == b_) if c.obstacle is None else (a == b_) - nl[:, a] * nl[:, b_]
                    val = k * (Pab - uh[:, a] * uh[:, b_]) + c.mu * lam * f1p * uh[:, a] * uh[:, b_]
                    val = np.where(s < 1e-12, k * Pab, val)
                    hess.append(((('xy',) if c.obstacle is None else ('blk',)) + (a, b_), val))
        return ((e_b, e_f), grads, hess)

    def _tangent_guess(self, state, R, load, free_t, t, prev):
        if not getattr(getattr(self, '_lin', None), 'has_factors', False):
            return None
        nf = len(self.free)
        q0 = state.x[self.free].ravel().copy()
        x0 = self.assemble_x(q0, R, t)
        e, g, _, _ = (self._total_fast if self.fast else self.total)(x0, t, prev, load, need=1)
        if g is None:
            return None
        gq = self.reduce_gradient(g)
        gq[3 * nf :] += load
        fixed_idx = 3 * nf + np.flatnonzero(~free_t)
        gq[fixed_idx] = 0.0
        dq = self._lin.solve_stale(np.r_[-gq, np.zeros(self.n_kkt - self.nq)])[: self.nq]
        dq[fixed_idx] = 0.0
        x = self.assemble_x(q0 + dq[: 3 * nf], R, t + dq[3 * nf :])
        if float(_det_v(self._F_fast(x) if self.fast else self._F(x)).min()) <= 0:
            return None
        return (x, t + dq[3 * nf :])

    def _push_out(self, pts, target=None, iters=8):
        c = self.contact
        tg = np.broadcast_to(np.asarray(self.LIFT_GAP if target is None else target, float) * c.dhat, (len(pts),))
        for _ in range(iters):
            d, g = c.obstacle.query(pts)
            bad = d < tg
            if not bad.any():
                break
            gn2 = np.maximum((g[bad] ** 2).sum(1), 1e-12)
            pts[bad] += ((tg[bad] - d[bad]) / gn2 + 1e-09)[:, None] * g[bad]
        return pts

    def _feasible_start(self, q, state):
        c = self.contact
        if c.law != 'barrier' or not len(c.ids):
            return (q, 0.0)
        cpos = np.searchsorted(self.free, c.ids)
        qq = q.reshape(-1, 3).copy()
        pts = qq[cpos].copy()
        lo, hi = (self.LIFT_MIN * c.dhat, self.LIFT_GAP * c.dhat)
        d = pts[:, 2] - c.plane_z if c.obstacle is None else c.obstacle.query(pts)[0]
        bad = d < lo
        if not bad.any():
            return (q, 0.0)
        tgt = np.clip(self.gap(state.x)[0], lo, hi)
        if c.obstacle is None:
            pts[bad, 2] = c.plane_z + tgt[bad]
        else:
            pts[bad] = self._push_out(pts[bad], target=tgt[bad] / c.dhat)
        lift = float(np.linalg.norm(pts - qq[cpos], axis=1).max())
        qq[cpos] = pts
        return (qq.ravel(), lift)

    def _total_fast(self, x, t, prev, load, need=2, projection=None, F=None):
        e, g, kd, bv = self._elastic_fast(x, need, projection, F)
        ct = self._contact_terms(x, prev, need)
        if ct is None:
            return (np.inf, None, None, None)
        (e_b, e_f), grads, hess = ct
        e += e_b + float(np.dot(load, t))
        e += e_f
        if need == 0:
            return (e, None, None, None)
        for idx, v in grads:
            g[idx] += v
        if need == 1:
            return (e, g, None, None)
        keys = tuple((k for k, _ in hess))
        cat = self._hcat.get(keys)
        if cat is None:
            oks, kps, off = ([], [], 0)
            for k in keys:
                ok, kp = self._hkkt[k]
                oks.append(ok + off)
                kps.append(kp)
                off += len(self._hpos[k])
            cat = self._hcat[keys] = (torch.cat(oks), torch.cat(kps))
        V = torch.as_tensor(np.concatenate([v for _, v in hess]), dtype=DTYPE, device=DEVICE)
        kd.index_add_(0, cat[1], V[cat[0]])
        return (e, g, kd, bv)

    def _solve_fast(self, kd, bv, free_t, rhs):
        diag_mean = float(kd[self._t_kkt_diag].abs().mean())
        if self.anp:
            a = float(np.sqrt(diag_mean / max(self._Ad_mean, 1e-300)))
            kd.index_add_(0, self._t_b2k, a * bv[self._t_b_keep])
            kd.index_add_(0, self._t_kkt_d, -a * a * self._t_Ap)
        kd[self._t_kkt_diag] += 1e-10 * max(diag_mean, 1e-12)
        for m in range(3):
            if not free_t[m]:
                kd[self._t_t_entries[m]] = 0.0
                kd[int(self._t_diag[m])] = 1.0
        hdiag = float(kd[self._t_kkt_diag].abs().mean())
        if isinstance(self._lin, CuDSS):
            x = self._lin.solve_device(kd, rhs)
        else:
            K = self.kkt_pattern.copy()
            K.data = kd.cpu().numpy()
            x = self._lin.solve(K, rhs, upper=True)
        return (x[: self.nq], hdiag)

    def _friction_data_t(self, prev):
        c = self.contact
        if not (c.mu > 0 and prev is not None and (prev.lam is not None)):
            return None
        src = self._frc_src
        if (
            src is None
            or src[0] is not prev
            or src[1] is not prev.lam
            or (src[2] is not prev.anchor)
            or (src[3] is not self._n_lag)
        ):
            if c.obstacle is None:
                ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids, :2]
                nl = None
            else:
                ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids]
                nl = torch.as_tensor(self._n_lag, dtype=DTYPE, device=DEVICE)
            self._frc = (
                torch.as_tensor(np.ascontiguousarray(ref), dtype=DTYPE, device=DEVICE),
                torch.as_tensor(prev.lam, dtype=DTYPE, device=DEVICE),
                nl,
            )
            self._frc_src = (prev, prev.lam, prev.anchor, self._n_lag)
        return self._frc

    def _contact_keys(self, fric):
        if self.contact.obstacle is None:
            return ('z',) + ((('xy', 0, 0), ('xy', 0, 1), ('xy', 1, 0), ('xy', 1, 1)) if fric else ())
        blk = tuple((('blk', a, b) for a in range(3) for b in range(3)))
        return blk + (blk if fric else ())

    def _gap_dev(self, xc):
        c = self.contact
        if c.obstacle is None:
            return (xc[:, 2] - c.plane_z, None)
        if hasattr(c.obstacle, 'query_t'):
            return c.obstacle.query_t(xc)
        dn, nn = c.obstacle.query(xc.cpu().numpy())
        return (torch.as_tensor(dn, dtype=DTYPE, device=DEVICE), torch.as_tensor(nn, dtype=DTYPE, device=DEVICE))

    def _contact_dev(self, xc, prev, need):
        c = self.contact
        d, nrm = self._gap_dev(xc)
        d = d.contiguous()
        nrm = None if nrm is None else nrm.contiguous()
        fr = self._friction_data_t(prev)
        ref, lam, nl = fr if fr is not None else (None, None, None)
        key = (c.obstacle is None, c.law == 'penalty', fr is not None, need)
        fn = _CONTACT_FN.get(key)
        if fn is None:
            fn = _contact_eval
            try:
                torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
                fn = torch.compile(_contact_eval, dynamic=None if SOLVER['dynamic'] else False)
            except Exception:
                fn = _contact_eval
            _CONTACT_FN[key] = fn
        e, gc, segs = fn(
            xc,
            d,
            nrm,
            self._t_area,
            ref,
            lam,
            nl,
            float(c.kappa),
            float(c.dhat),
            float(c.mu),
            float(c.eps),
            c.law == 'penalty',
            float(c.k_pen),
            c.obstacle is None,
            fr is not None,
            need,
        )
        return (e, gc, segs, self._contact_keys(fr is not None), d, nrm)

    def _F_dev(self, x):
        return (x[self.ttets][:, :, :, None] * self.tG[:, :, None, :]).sum(1)

    def _eval_dev(self, x, tvec, prev, loadt, need, projection=None, F=None):
        e_c, gc, segs, keys, d, nrm = self._contact_dev(x[self._t_cids], prev, need)
        F = self._F_dev(x) if F is None else F
        e_el, g, kd, bv = self._elastic_fast(None, need, projection, F, dev=True)
        e = e_el + e_c + (loadt * tvec).sum()
        if need == 0:
            return (e, None, None, None)
        g.index_add_(0, self._t_cids, gc)
        if need >= 2:
            cat = self._hcat.get(keys)
            if cat is None:
                oks, kps, off = ([], [], 0)
                for k in keys:
                    ok, kp = self._hkkt[k]
                    oks.append(ok + off)
                    kps.append(kp)
                    off += len(self._hpos[k])
                cat = self._hcat[keys] = (torch.cat(oks), torch.cat(kps))
            kd.index_add_(0, cat[1], segs[cat[0]])
        return (e, g, kd, bv)

    def _kkt_solve_dev(self, kd, bv, free_t, rhs_q):
        Dt = self._t_kkt_diag
        diag_mean = kd[Dt].abs().mean()
        if self.anp:
            a = torch.sqrt(diag_mean / max(self._Ad_mean, 1e-300))
            kd.index_add_(0, self._t_b2k, a * bv[self._t_b_keep])
            kd.index_add_(0, self._t_kkt_d, -(a * a) * self._t_Ap)
        kd[Dt] += 1e-10 * torch.clamp(diag_mean, min=1e-12)
        for m in range(3):
            if not free_t[m]:
                kd[self._t_t_entries[m]] = 0.0
                kd[int(self._t_diag[m])] = 1.0
        hdiag = kd[Dt].abs().mean()
        rhs = torch.zeros(self.n_kkt, dtype=DTYPE, device=DEVICE)
        rhs[: self.nq] = rhs_q
        return (self._lin.solve_device(kd, rhs, device_out=True)[: self.nq], hdiag)

    def _newton_dev(self, q, t, R, prev, load, free_t, fixed_idx, max_iter, tol, verbose, stats, exact_ok, J0):
        c = self.contact
        nf = len(self.free)
        dev = DEVICE
        keep = torch.ones(self.nq, dtype=DTYPE, device=dev)
        keep[torch.as_tensor(fixed_idx, device=dev, dtype=torch.long)] = 0.0
        Rt = torch.as_tensor(R, dtype=DTYPE, device=dev)
        piv = torch.as_tensor(self.pivot, dtype=DTYPE, device=dev)
        xp_rot = (self._t_Xp - piv) @ Rt.T + piv
        loadt = torch.as_tensor(np.asarray(load, float), dtype=DTYPE, device=dev)
        qt = torch.as_tensor(np.r_[q, t], dtype=DTYPE, device=dev)
        barrier = c.law == 'barrier'

        def xof(v):
            x = torch.empty((self.N, 3), dtype=DTYPE, device=dev)
            x[self._t_free] = v[: 3 * nf].view(-1, 3)
            x[self._t_presc] = xp_rot + v[3 * nf :]
            return x

        def reduce(g):
            gq = torch.empty(self.nq, dtype=DTYPE, device=dev)
            gq[: 3 * nf] = g[self._t_free].reshape(-1)
            gq[3 * nf :] = g[self._t_presc].sum(0) + loadt
            return gq * keep

        def gap_alpha(d, nrm, dq):
            dxc = dq[self._t_cpos3]
            dz = dxc[:, 2] if nrm is None else (dxc * nrm).sum(1)
            neg = dz < 0
            return (torch.where(neg, d / torch.clamp(-dz, min=1e-300), torch.full_like(d, float('inf'))).min(), neg, dz)

        x = xof(qt)
        converged = False
        prev_quad, full_prev = (False, np.inf)
        stall = 0
        carry = None
        for it in range(max_iter):
            proj = ('none' if exact_ok else 'clamp') if self.projection == 'auto' else None
            it_exact = proj == 'none' or (proj is None and self.projection == 'none')
            if carry is not None and carry[0] == proj:
                _, e_t, g, kd, bv = carry
            else:
                e_t, g, kd, bv = self._eval_dev(x, qt[3 * nf :], prev, loadt, 2, proj)
            carry = None
            gq = reduce(g)
            dq, hdiag = self._kkt_solve_dev(kd, bv, free_t, -gq)
            dq = dq * keep
            d, nrm = self._gap_dev(x[self._t_cids])
            amin, neg, dz = gap_alpha(d, nrm, dq)
            amin_v, dec, e = torch.stack([amin, (gq * dq).sum(), e_t]).tolist()
            if not np.isfinite(e):
                raise RuntimeError('solve_step: a contact node starts inside the plate / obstacle (push-out failed)')
            alpha = min(1.0, 0.9 * amin_v) if barrier and np.isfinite(amin_v) else 1.0
            if it == 0 and alpha < 1.0:
                ratio = torch.where(neg, d / torch.clamp(-dz, min=1e-300), torch.full_like(d, float('inf')))
                kmin = int(torch.argmin(ratio))
                stats['ccd_first'] = dict(
                    node=kmin,
                    gap_um=float(d[kmin]) * 1000000.0,
                    dz_um=float(dz[kmin]) * 1000000.0,
                    n_limiting=int((ratio < 1.1111111111111112).sum()),
                    active=bool(float(d[kmin]) < c.dhat),
                )
            if dec > 0 and self.projection == 'auto' and (proj == 'none'):
                stats['projected'] = stats.get('projected', 0) + 1
                it_exact = False
                _, _, kd, bv = self._eval_dev(x, qt[3 * nf :], prev, loadt, 2, 'clamp')
                dq, hdiag = self._kkt_solve_dev(kd, bv, free_t, -gq)
                dq = dq * keep
                amin, _, _ = gap_alpha(d, nrm, dq)
                amin_v, dec = torch.stack([amin, (gq * dq).sum()]).tolist()
                alpha = min(1.0, 0.9 * amin_v) if barrier and np.isfinite(amin_v) else 1.0
            if dec > 0:
                stats['fallback'] += 1
                it_exact = False
                dq = -gq / torch.clamp(hdiag, min=1e-12)
                amin, _, _ = gap_alpha(d, nrm, dq)
                amin_v, dec = torch.stack([amin, (gq * dq).sum()]).tolist()
                alpha = min(1.0, 0.9 * amin_v) if barrier and np.isfinite(amin_v) else 1.0
            stats['alpha_gap'].append(float(alpha))
            qt0 = qt
            ok = False
            full_pre = float(dq[: 3 * nf].abs().max()) if nf else 0.0
            ends = full_pre < tol or (
                alpha == 1.0
                and it_exact
                and prev_quad
                and self.PREDICTED_STOP
                and (full_pre <= 0.1 * full_prev)
                and (full_pre**3 < tol * full_prev**2)
            )
            spec = self.SPECULATE and (not ends)
            for trial in range(40):
                qn = qt0 + alpha * dq
                xn = xof(qn)
                Fn = self._F_dev(xn)
                if spec and trial == 0:
                    pn = (
                        ('none' if alpha == 1.0 and alpha * full_pre < self.AUTO_EXACT_BELOW else 'clamp')
                        if self.projection == 'auto'
                        else None
                    )
                    e_new_t, g_n, kd_n, bv_n = self._eval_dev(xn, qn[3 * nf :], prev, loadt, 2, pn, F=Fn)
                else:
                    e_new_t = self._eval_dev(xn, qn[3 * nf :], prev, loadt, 0, F=Fn)[0]
                jmin, e_new = torch.stack([_det_fast(Fn).min(), e_new_t]).tolist()
                if J0 > 0 and jmin <= 0:
                    alpha *= 0.5
                    continue
                if e_new <= e + 0.0001 * alpha * dec + 1e-14 * abs(e):
                    ok = True
                    qt, x = (qn, xn)
                    if spec and trial == 0:
                        carry = (pn, e_new_t, g_n, kd_n, bv_n)
                        stats['speculated'] = stats.get('speculated', 0) + 1
                    break
                alpha *= 0.5
            if not ok:
                stats['line_search_fail'] += 1
            stats['iterations'] += 1
            full = float(dq[: 3 * nf].abs().max()) if nf else 0.0
            step = alpha * full if ok else 0.0
            stats['alpha'].append(float(alpha))
            stats['step_um'].append(float(step * 1000000.0))
            stats['full_um'].append(float(full * 1000000.0))
            exact_ok = ok and alpha == 1.0 and (step < self.AUTO_EXACT_BELOW)
            if verbose:
                gfree = float(gq[: 3 * nf].abs().max()) if nf else 0.0
                print(f'  it {it:2d} E {e:.8e} |g| {gfree:.3e} alpha {alpha:.3g} step {step * 1000000.0:.4f} um')
            pinned = ok and full < tol and nf and (float(gq[: 3 * nf].abs().max()) > self.GTOL)
            if pinned:
                stats['pinned'] = stats.get('pinned', 0) + 1
            elif ok and full < tol or not ok:
                converged = ok
                break
            quad = ok and alpha == 1.0 and it_exact
            if (
                quad
                and prev_quad
                and self.PREDICTED_STOP
                and (full <= 0.1 * full_prev)
                and (full**3 < tol * full_prev**2)
                and (not pinned)
            ):
                g_new = carry[2] if carry is not None else self._eval_dev(x, qt[3 * nf :], prev, loadt, 1)[1]
                if not nf or float(reduce(g_new)[: 3 * nf].abs().max()) <= self.GTOL:
                    converged = True
                    stats['predicted_stop'] = True
                    break
                stats['pinned'] = stats.get('pinned', 0) + 1
                quad = False
            prev_quad, full_prev = (quad, full)
            stall = stall + 1 if step < tol and (not pinned) else 0
            if stall >= self.STALL_ITERS:
                stats['stalled'] = True
                break
        qh = qt.cpu().numpy()
        return (qh[: 3 * nf], qh[3 * nf :], x.cpu().numpy(), converged, exact_ok)

    AUTO_EXACT_BELOW = 1e-05
    SUBSTEP_DEPTH = 2
    LIFT_GAP = 0.5
    LIFT_MIN = 0.1
    PREDICTED_STOP = True
    EXACT_WARM = False
    GPU_LOOP = True
    SPECULATE = True
    CHORD = False
    CHORD_BELOW = 1e-06
    CHORD_RATE = 0.25
    STALL_ITERS = 3
    GTOL = 0.0001

    def solve_step(
        self,
        state: State,
        R,
        load,
        fixed_t_mask,
        t_target=None,
        max_iter=80,
        tol=1e-08,
        verbose=False,
        lagging=1,
        guess=None,
        substeps=None,
    ):
        """The equilibrium at a rotation R of the rigid body under a load; a failed Newton solve halves the step."""
        res = self._solve_step(state, R, load, fixed_t_mask, t_target, max_iter, tol, verbose, lagging, guess)
        depth = self.SUBSTEP_DEPTH if substeps is None else substeps
        if res.info['converged'] or depth <= 0:
            return res
        free_t = ~np.asarray(fixed_t_mask, bool)
        dR = Rotation.from_matrix(R @ state.R.T).as_rotvec()
        R_mid = Rotation.from_rotvec(0.5 * dR).as_matrix() @ state.R
        load = np.asarray(load, float)
        load_mid = load if state.load is None else 0.5 * (np.asarray(state.load, float) + load)
        t_mid = None
        if t_target is not None:
            t_mid = np.where(free_t, np.asarray(t_target, float), 0.5 * (state.t + np.asarray(t_target, float)))
        g_mid = guess if isinstance(guess, str) else None
        if guess is not None and (not isinstance(guess, str)):
            g_mid = (0.5 * (state.x + guess[0]), 0.5 * (state.t + guess[1]))
        mid = self.solve_step(state, R_mid, load_mid, fixed_t_mask, t_mid, max_iter, tol, verbose, lagging, g_mid, depth - 1)
        spent = res.info['iterations'] + mid.info['iterations']
        if not mid.info['converged']:
            mid.info.update(iterations=spent, substeps=mid.info.get('substeps', 1), failed_attempt=res.info)
            return mid
        g_end = guess if isinstance(guess, str) else (2 * mid.x - state.x, 2 * mid.t - state.t)
        end = self.solve_step(mid, R, load, fixed_t_mask, t_target, max_iter, tol, verbose, lagging, g_end, depth - 1)
        end.info.update(
            iterations=spent + end.info['iterations'], substeps=mid.info.get('substeps', 1) + end.info.get('substeps', 1)
        )
        return end

    def _solve_step(
        self, state: State, R, load, fixed_t_mask, t_target=None, max_iter=80, tol=1e-08, verbose=False, lagging=1, guess=None
    ):
        if not hasattr(self, '_lin'):
            self._lin = make_linear_solver(-2 if self.anp else 2)
        fast = self.fast
        if fast and (not hasattr(self, '_f2k')):
            self._setup_fast()
        c = self.contact
        nf = len(self.free)
        free_t = ~np.asarray(fixed_t_mask, bool)
        t = state.t.copy()
        if t_target is not None:
            t[~free_t] = np.asarray(t_target)[~free_t]
        prev = State(
            x=state.x.copy(),
            t=state.t.copy(),
            R=state.R.copy(),
            lam=None if state.lam is None else state.lam.copy(),
            anchor=None if state.anchor is None else state.anchor.copy(),
        )
        if c.obstacle is not None:
            gl = c.obstacle.query(state.x[c.ids])[1]
            self._n_lag = gl / np.maximum(np.linalg.norm(gl, axis=1, keepdims=True), 1e-300)
        if isinstance(guess, str) and guess == 'tangent':
            guess = self._tangent_guess(state, R, load, free_t, t, prev)
        if guess is not None:
            gx, gt = guess
            t = np.where(free_t, gt, t)
            q = gx[self.free].copy().ravel()
        else:
            dR = R @ state.R.T
            q = ((state.x[self.free] - self.pivot - state.t) @ dR.T + self.pivot + t).ravel()
        q, lift = self._feasible_start(q, state)
        x = self.assemble_x(q, R, t)
        fixed_idx = 3 * nf + np.flatnonzero(~free_t)
        keep = np.ones(self.nq)
        keep[fixed_idx] = 0.0
        stats = dict(
            iterations=0, lift=lift, line_search_fail=0, fallback=0, alpha_gap=[], alpha=[], step_um=[], full_um=[], stalled=False
        )
        stall = 0
        converged = False
        exact_ok = bool(self.EXACT_WARM and guess is not None)
        J0 = float((_det_fast(self._F_fast(x)) if fast else _det_v(self._F(x))).min())
        gpu_loop = fast and self.GPU_LOOP and (not self.CHORD) and isinstance(self._lin, CuDSS)
        for lag in range(lagging + 1):
            converged = False
            prev_quad, full_prev = (False, np.inf)
            chord_ok = False
            if gpu_loop:
                q, t, x, converged, exact_ok = self._newton_dev(
                    q, t, R, prev, load, free_t, fixed_idx, max_iter, tol, verbose, stats, exact_ok, J0
                )
            for it in range(0 if gpu_loop else max_iter):
                proj = ('none' if exact_ok else 'clamp') if self.projection == 'auto' else None
                it_exact = proj == 'none' or (proj is None and self.projection == 'none')
                chord = chord_ok and self.CHORD and getattr(self._lin, 'has_factors', False)
                if chord:
                    it_exact = False
                    e, g, _, _ = (self._total_fast if fast else self.total)(x, t, prev, load, need=1)
                elif fast:
                    e, g, kd, bv = self._total_fast(x, t, prev, load, need=2, projection=proj)
                else:
                    e, g, hdata, bdata = self.total(x, t, prev, load, need=2, projection=proj)
                if g is None:
                    raise RuntimeError('solve_step: a contact node starts inside the plate / obstacle (push-out failed)')
                gq = self.reduce_gradient(g)
                gq[3 * nf :] += load
                gq[fixed_idx] = 0.0
                rhs = np.r_[-gq, np.zeros(self.n_kkt - self.nq)]
                if chord:
                    dq = self._lin.solve_stale(rhs)[: self.nq]
                elif fast:
                    dq, hdiag = self._solve_fast(kd, bv, free_t, rhs)
                else:
                    K, a_s = self.assemble_kkt(hdata, bdata, free_t)
                    dq = self._lin.solve(K, rhs, upper=True)[: self.nq]
                dq[fixed_idx] = 0.0
                if chord and float(gq @ dq) >= 0:
                    chord_ok = False
                    stats['chord_rejected'] = stats.get('chord_rejected', 0) + 1
                    continue
                dx = (self.P @ dq).reshape(-1, 3)
                if c.obstacle is None:
                    dz = dx[c.ids, 2]
                    zc = x[c.ids, 2] - c.plane_z
                else:
                    zc, nn = c.obstacle.query(x[c.ids])
                    dz = (dx[c.ids] * nn).sum(1)
                neg = dz < 0
                alpha = 1.0
                if np.any(neg) and c.law == 'barrier':
                    alpha = min(1.0, 0.9 * np.min(zc[neg] / -dz[neg]))
                    if it == 0 and alpha < 1.0:
                        ratio = np.full(len(zc), np.inf)
                        ratio[neg] = zc[neg] / -dz[neg]
                        kmin = int(np.argmin(ratio))
                        stats['ccd_first'] = dict(
                            node=kmin,
                            gap_um=float(zc[kmin] * 1000000.0),
                            dz_um=float(dz[kmin] * 1000000.0),
                            n_limiting=int((ratio < 1.1111111111111112).sum()),
                            active=bool(zc[kmin] < c.dhat),
                        )
                dec = float(gq @ dq)
                if dec > 0 and self.projection == 'auto' and (proj == 'none'):
                    stats['projected'] = stats.get('projected', 0) + 1
                    it_exact = False
                    if fast:
                        _, _, kd, bv = self._total_fast(x, t, prev, load, need=2, projection='clamp')
                        dq, hdiag = self._solve_fast(kd, bv, free_t, rhs)
                    else:
                        _, _, hdata, bdata = self.total(x, t, prev, load, need=2, projection='clamp')
                        K, a_s = self.assemble_kkt(hdata, bdata, free_t)
                        dq = self._lin.solve(K, rhs, upper=True)[: self.nq]
                    dq[fixed_idx] = 0.0
                    dx = (self.P @ dq).reshape(-1, 3)
                    if c.obstacle is None:
                        dz = dx[c.ids, 2]
                    else:
                        dz = (dx[c.ids] * nn).sum(1)
                    neg = dz < 0
                    alpha = min(1.0, 0.9 * np.min(zc[neg] / -dz[neg])) if np.any(neg) and c.law == 'barrier' else 1.0
                    dec = float(gq @ dq)
                if dec > 0:
                    stats['fallback'] += 1
                    it_exact = False
                    if not fast:
                        hdiag = np.abs(K.data[self._kkt_diag]).mean()
                    dq = -gq / max(hdiag, 1e-12)
                    dec = float(gq @ dq)
                    dx = (self.P @ dq).reshape(-1, 3)
                    dz = dx[c.ids, 2] if c.obstacle is None else (dx[c.ids] * nn).sum(1)
                    neg = dz < 0
                    alpha = min(1.0, 0.9 * np.min(zc[neg] / -dz[neg])) if np.any(neg) and c.law == 'barrier' else 1.0
                stats['alpha_gap'].append(float(alpha))
                q0, t0 = (q.copy(), t.copy())
                ok = False
                for _ in range(40):
                    q = q0 + alpha * dq[: 3 * nf]
                    t = t0 + alpha * dq[3 * nf :]
                    x = self.assemble_x(q, R, t)
                    Fx = self._F_fast(x) if fast else self._F(x)
                    if J0 > 0 and float((_det_fast(Fx) if fast else _det_v(Fx)).min()) <= 0:
                        alpha *= 0.5
                        continue
                    if fast:
                        e_new = self._total_fast(x, t, prev, load, need=0, F=Fx)[0]
                    else:
                        e_new, _, _, _ = self.total(x, t, prev, load, need=0)
                    if e_new <= e + 0.0001 * alpha * dec + 1e-14 * abs(e):
                        ok = True
                        break
                    alpha *= 0.5
                if not ok:
                    stats['line_search_fail'] += 1
                    q, t = (q0, t0)
                    x = self.assemble_x(q, R, t)
                stats['iterations'] += 1
                step = np.abs(alpha * dq[: 3 * nf]).max() if nf and ok else 0.0
                full = np.abs(dq[: 3 * nf]).max() if nf else 0.0
                stats['alpha'].append(float(alpha))
                stats['step_um'].append(float(step * 1000000.0))
                stats['full_um'].append(float(full * 1000000.0))
                if chord:
                    stats['chord'] = stats.get('chord', 0) + 1
                    chord_ok = ok and alpha == 1.0 and (full <= self.CHORD_RATE * full_prev)
                else:
                    chord_ok = ok and alpha == 1.0 and it_exact and (full < self.CHORD_BELOW)
                exact_ok = ok and alpha == 1.0 and (step < self.AUTO_EXACT_BELOW)
                gfree = np.abs(gq[: 3 * nf]).max() if nf else 0.0
                if verbose:
                    print(f'  it {it:2d} E {e:.8e} |g| {gfree:.3e} alpha {alpha:.3g} step {step * 1000000.0:.4f} um')
                pinned = ok and full < tol and nf and (float(np.abs(gq[: 3 * nf]).max()) > self.GTOL)
                if pinned:
                    stats['pinned'] = stats.get('pinned', 0) + 1
                elif ok and full < tol or not ok:
                    converged = ok
                    break
                quad = ok and alpha == 1.0 and it_exact
                if (
                    quad
                    and prev_quad
                    and self.PREDICTED_STOP
                    and (full <= 0.1 * full_prev)
                    and (full**3 < tol * full_prev**2)
                    and (not pinned)
                ):
                    g_new = (self._total_fast if fast else self.total)(x, t, prev, load, need=1)[1]
                    if not nf or float(np.abs(self.reduce_gradient(g_new)[: 3 * nf]).max()) <= self.GTOL:
                        converged = True
                        stats['predicted_stop'] = True
                        break
                    stats['pinned'] = stats.get('pinned', 0) + 1
                    quad = False
                if chord and ok and (alpha == 1.0) and self.PREDICTED_STOP and (full <= self.CHORD_RATE * full_prev):
                    rho = full / full_prev
                    if 2.0 * full * rho / (1.0 - rho) < tol:
                        converged = True
                        stats['predicted_stop'] = True
                        break
                prev_quad, full_prev = (quad, full)
                stall = stall + 1 if step < tol and (not pinned) else 0
                if stall >= self.STALL_ITERS:
                    stats['stalled'] = True
                    break
            stats['lagging'] = lag
            _, db, _ = self.barrier_d(self.gap(x)[0])
            if c.mu <= 0 or lag == lagging or stats['stalled']:
                break
            prev.lam = -c.area * db
        stats['converged'] = converged
        return self.finish_step(x, t, R, state, prev, load, stats)

    def finish_step(self, x, t, R, state, prev, load, stats):
        """The state of a solved step: contact forces, friction states and stick anchors."""
        c = self.contact
        d = self.gap(x)[0]
        if c.law != 'penalty':
            d = np.maximum(d, 0.001 * c.dhat)
        _, db, _ = self.barrier_d(d)
        lam_new = -c.area * db
        anchor = slip = ft = None
        if c.mu > 0 and prev.lam is not None and (c.obstacle is not None):
            nl = self._n_lag
            ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids]
            xyz = x[c.ids]
            w = xyz - ref
            u = w - (w * nl).sum(1, keepdims=True) * nl
            s = np.linalg.norm(u, axis=1)
            eps = c.eps
            f1s = np.where(s < eps, 2 / eps - s / eps**2, 1 / np.maximum(s, 1e-30))
            ft = -(c.mu * prev.lam * f1s)[:, None] * u
            touching = lam_new > 0
            sliding = touching & (s > eps)
            slip = np.where(touching, np.where(sliding, 2, 1), 0).astype(np.int8)
            if c.memory:
                anchor = ref.copy()
                anchor[sliding] = xyz[sliding] - eps * u[sliding] / s[sliding, None]
                anchor[~touching] = xyz[~touching]
        elif c.mu > 0 and prev.lam is not None:
            ref = prev.anchor if c.memory and prev.anchor is not None else prev.x[c.ids, :2]
            xy = x[c.ids, :2]
            u = xy - ref
            s = np.linalg.norm(u, axis=1)
            eps = c.eps
            f1s = np.where(s < eps, 2 / eps - s / eps**2, 1 / np.maximum(s, 1e-30))
            ft = -(c.mu * prev.lam * f1s)[:, None] * u
            touching = lam_new > 0
            sliding = touching & (s > eps)
            slip = np.where(touching, np.where(sliding, 2, 1), 0).astype(np.int8)
            if c.memory:
                anchor = ref.copy()
                anchor[sliding] = xy[sliding] - eps * u[sliding] / s[sliding, None]
                anchor[~touching] = xy[~touching]
        elif c.memory:
            anchor = x[c.ids, :2].copy() if c.obstacle is None else x[c.ids].copy()
        return State(
            x=x,
            t=t,
            R=R.copy(),
            lam=lam_new,
            x_prev=state.x.copy(),
            info=stats,
            anchor=anchor,
            slip=slip,
            ft=ft,
            load=np.asarray(load, float).copy(),
        )

    def contact_force_vectors(self, state):
        """The contact force on every contact node."""
        c = self.contact
        d, nrm = self.gap(state.x)
        _, db, _ = self.barrier_d(d)
        return (-c.area * db)[:, None] * nrm

    def element_J(self, x):
        return _det_v(self._F(x)).cpu().numpy()
