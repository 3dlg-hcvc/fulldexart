"""Direction of the reach and of the release: the open hand is swept along candidate directions through the distance field
of the object, and the clear direction closest to the natural one is kept.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np

(REACH_M, N_STEPS, N_LEVELS, N_DIRS) = (0.18, 37, 5, 200)
S_CLOSE = 0.04
(N_REFINE, REFINE_DEG) = (8, 14.0)
FORE_M = (0.02, 0.24, 12)
(W_FORE, NAT_FREE_DEG, W_NAT_HINGE, W_NAT_LIN) = (0.5, 60.0, 0.2, 0.02)
_CACHE = {}
BODY_OBSTACLE = False
_BODY_BONES = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (1, 4), (4, 7), (7, 10), (2, 5), (5, 8), (8, 11)]
_ARM_BONES = {"left": [(9, 13), (13, 16), (16, 18), (18, 20)], "right": [(9, 14), (14, 17), (17, 19), (19, 21)]}


def _body_capsules(e, K, side):
    J = np.asarray(K["smplx_joints"], np.float64)
    V = np.asarray(K["smplx_vertices"], np.float64)
    W = e.model.lbs_weights.detach().cpu().numpy()
    dom = W.argmax(1)
    other = "right" if side == "left" else "left"
    bones = _BODY_BONES + _ARM_BONES[other][1:]
    (A, B, r) = ([], [], [])
    for j0, j1 in bones:
        (a_, b_) = (J[j0], J[j1])
        vs = V[dom == j0]
        if len(vs) < 8:
            continue
        ab = b_ - a_
        L2 = max(float(ab @ ab), 1e-12)
        u = np.clip((vs - a_) @ ab / L2, 0.0, 1.0)
        dist = np.linalg.norm(vs - (a_[None] + u[:, None] * ab[None]), axis=1)
        A.append(a_)
        B.append(b_)
        r.append(float(np.percentile(dist, 40)))
    return (np.asarray(A), np.asarray(B), np.asarray(r))


def _caps_sdf(caps, X):
    (A, B, r) = caps
    if len(A) == 0:
        return np.full(len(X), np.inf)
    X = np.asarray(X, np.float64)
    ab = B - A
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    u = np.clip(np.einsum("mnk,nk->mn", X[:, None] - A[None], ab) / L2[None], 0.0, 1.0)
    P = A[None] + u[..., None] * ab[None]
    return (np.linalg.norm(X[:, None] - P, axis=2) - r[None]).min(1)


def _fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def _object_meshes(E):
    from fulldexart.scene.episode_frame import world_to_solver
    import fulldexart.scene.episode_object as EO

    obj = EO.load_object(Path(E) / "stage3")
    W = np.asarray(world_to_solver(Path(E)), np.float64)
    art = json.loads((Path(E) / "stage3/articulation_state.json").read_text(encoding="utf-8"))
    aff = {int(p) for p in art.get("affected_pids") or [art.get("actuated_pid")] if p is not None}
    (mv, st) = ([], [])
    for pid, (v, f) in obj["part_world"].items():
        if int(pid) >= 10000:
            continue
        v = np.asarray(v, np.float64) @ W[:3, :3].T + W[:3, 3]
        (mv if int(pid) in aff else st).append((v, np.asarray(f, np.int64)))
    return (mv, st)


def _field(meshes, spacing, pad=0.02, around=None, n_moving_faces=0):
    if not meshes:
        return None
    import open3d as o3d
    from scipy import ndimage

    V = np.concatenate([m[0] for m in meshes])
    (F, n0) = ([], 0)
    for v, f in meshes:
        F.append(f + n0)
        n0 += len(v)
    F = np.concatenate(F)
    (lo, hi) = (V.min(0) - pad, V.max(0) + pad)
    sp = float(spacing)
    while np.prod(np.ceil((hi - lo) / sp) + 1) > 15000000.0:
        sp *= 1.2
    n = np.ceil((hi - lo) / sp).astype(int) + 1
    c = 0.5 * (lo + hi)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    ax = [lo[i] + sp * np.arange(n[i]) for i in range(3)]
    udf = np.empty(n, np.float32)
    for i in range(n[0]):
        P = np.stack(np.meshgrid([ax[0][i]], ax[1], ax[2], indexing="ij"), -1).reshape(-1, 3)
        udf[i] = sc.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().reshape(n[1], n[2])
    band = udf < 0.6 * sp
    (lab, _) = ndimage.label(~band)
    edge = np.unique(
        np.concatenate(
            [
                lab[0].ravel(),
                lab[-1].ravel(),
                lab[:, 0].ravel(),
                lab[:, -1].ravel(),
                lab[:, :, 0].ravel(),
                lab[:, :, -1].ravel(),
            ]
        )
    )
    inside = ~band & ~np.isin(lab, edge[edge > 0])
    idx = ndimage.distance_transform_edt(band, return_distances=False, return_indices=True)
    vals = np.where(inside[idx[0], idx[1], idx[2]], -udf, udf).astype(np.float32)
    return (lo, sp, vals)


def _q(fd, X):
    from scipy.ndimage import map_coordinates

    if isinstance(fd, tuple) and len(fd) == 3 and isinstance(fd[0], str) and (fd[0] == "body"):
        return np.minimum(_q(fd[1], X), _caps_sdf(fd[2], X))
    if fd is None:
        return np.full(len(X), np.inf)
    (lo, sp, v) = fd
    u = (np.asarray(X) - lo) / sp
    out = ((u < 0) | (u > np.array(v.shape) - 1)).any(1)
    d = map_coordinates(v, u.T, order=1, mode="nearest")
    d[out] = np.maximum(d[out], 0.02)
    return d


def _kabsch(P, Q):
    (cp, cq) = (P.mean(0), Q.mean(0))
    H = (P - cp).T @ (Q - cq)
    (U, _, Vt) = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return (R, cq - R @ cp)


def _open_hand(e, K, Hg, side, palm):
    st = dict(K)
    k_ = "left_hand_pose" if side == "left" else "right_hand_pose"
    st[k_] = np.zeros_like(np.asarray(K[k_], np.float32))
    for k in ("smplx_vertices", "smplx_joints"):
        st.pop(k, None)
    (V, _) = e.fk([st])
    Ho = np.asarray(V[0], np.float64)[np.asarray(e.rid, int)]
    (R, t) = _kabsch(Ho[palm], Hg[palm])
    return Ho @ R.T + t


def _hand_penalties(fld, H, S, D, device):
    """Third-deepest vertex per hand pose. Match SciPy's linear interpolation
    weights and accumulation order, including the final cast to field precision.
    Outside samples have positive distance, so zero gives the same penetration.
    """
    import torch

    lo, sp, v = fld
    grid = torch.as_tensor(v, device=device).contiguous().view(-1)
    origin = torch.as_tensor(lo, dtype=torch.float64, device=device)
    hands = torch.as_tensor(H, dtype=torch.float64, device=device)
    size = torch.tensor(v.shape, device=device)
    offsets = torch.as_tensor(D[:, None, :] * S[None, :, None], device=device)
    results = []
    # Limit temporary double-precision coordinates to about one million points.
    batch = max(1, 1_000_000 // (len(S) * H.shape[0] * H.shape[1]))
    for shift in offsets.split(batch):
        u = (hands + shift[:, :, None, None, :] - origin) / sp
        valid = ((u >= 0) & (u <= size - 1)).all(-1)
        ijk = u.floor().long().clamp_min_(0).minimum(size - 2)
        i, j, k = ijk.unbind(-1)
        base = (i * v.shape[1] + j) * v.shape[2] + k
        lower = 1.0 - (u - ijk)
        weights = lower.unbind(-1), (1.0 - lower).unbind(-1)
        dist = torch.zeros_like(u[..., 0])
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    index = base + (a * v.shape[1] + b) * v.shape[2] + c
                    dist += grid[index] * weights[a][0] * weights[b][1] * weights[c][2]
        dist = dist.to(grid.dtype).masked_fill_(~valid, 0.)
        results.append(dist.topk(3, largest=False).values[..., 2])
    return np.maximum(0., -torch.cat(results).cpu().numpy()) * 1000


def _sweep(fld, Hg, Ho, fore, D, nat, fixed_open=False, device="cpu"):
    S = np.linspace(0.0, REACH_M, N_STEPS)
    LV = np.linspace(0.0, 1.0, N_LEVELS)
    top = (
        np.floor(np.clip(S / S_CLOSE, 0.0, 1.0) * (N_LEVELS - 1) + 1e-06).astype(int)
        if S_CLOSE > 0
        else np.full(len(S), N_LEVELS - 1)
    )
    if fixed_open:
        top = np.full(len(S), N_LEVELS - 1)
        top[0] = 0
    H = (1 - LV)[:, None, None] * Hg[None] + LV[:, None, None] * Ho[None]
    out = np.zeros((len(D), 4))
    penalties = None
    if (str(device).startswith("cuda") and len(D) and fld is not None
            and not isinstance(fld[0], str) and min(fld[2].shape) >= 2):
        penalties = _hand_penalties(fld, H, S, D, device)
    for k, d in enumerate(D):
        if penalties is None:
            X = H[None] + S[:, None, None, None] * d
            dist = _q(fld, X.reshape(-1, 3)).reshape(len(S), len(LV), -1)
            pen = np.maximum(0.0, -np.partition(dist, 2, axis=2)[:, :, 2]) * 1000
        else:
            pen = penalties[k]
        Ff = (fore[None] + S[:, None, None] * d).reshape(-1, 3)
        df = _q(fld, Ff).reshape(len(S), -1)
        pf = np.maximum(0.0, -df.min(1)) * 1000
        (a_prev, ch, worst) = (N_LEVELS - 1, 0.0, 0.0)
        for s in range(len(S) - 1, 0, -1):
            if fixed_open:
                i_ = N_LEVELS - 1
            else:
                p_ = pen[s, : min(a_prev, top[s]) + 1]
                i_ = int(np.flatnonzero(p_ <= p_.min() + 0.5).max())
            a_prev = i_
            ch += pen[s, i_]
            worst = max(worst, pen[s, i_])
        ang = float(np.degrees(np.arccos(np.clip(d @ nat, -1.0, 1.0))))
        out[k] = (
            ch + W_FORE * pf.sum() + W_NAT_HINGE * max(0.0, ang - NAT_FREE_DEG) ** 2 + W_NAT_LIN * ang,
            ch,
            worst,
            ang,
        )
    return out


def _arm(K, side):
    J = np.asarray(K["smplx_joints"], np.float64)
    (sh, el, wr) = (16, 18, 20) if side == "left" else (17, 19, 21)
    fd_ = J[el] - J[wr]
    fd_ /= np.linalg.norm(fd_)
    return (J[sh], J[wr][None] + np.linspace(*FORE_M)[:, None] * fd_[None])


M_LEFT = np.array([-1.0, 1.0, 1.0])


def plan_approach_axis(e, tg0, side, n_dirs=N_DIRS, tg_end=None, cache=True, nat_point=None):
    import fulldexart.body_motion.episode_motion as PM

    t0 = time.time()
    tg0 = np.asarray(tg0, np.float64)
    if tg_end is None:
        tg_end = (
            np.asarray(e.ik_targets, np.float64)[-1]
            if getattr(e, "ik_targets", None) is not None
            else tg0 @ (np.asarray(e.M[-1]) @ np.linalg.inv(np.asarray(e.M[0])))[:3, :3].T
            + (np.asarray(e.M[-1]) @ np.linalg.inv(np.asarray(e.M[0])))[:3, 3]
        )
    tg_end = np.asarray(tg_end, np.float64)
    key = (
        str(getattr(e, "key", id(e))),
        side,
        tuple(np.round(tg0.mean(0), 3)),
        tuple(np.round(tg_end.mean(0), 3)),
        tuple(np.round(np.asarray(e.K[0]["smplx_joints"], np.float64)[16 if side == "left" else 17], 2)),
        None if nat_point is None else tuple(np.round(np.asarray(nat_point, np.float64), 3)),
    )
    cache = cache and True
    key = key + () + (("body",) if BODY_OBSTACLE else ())
    if cache and key in _CACHE:
        return _CACHE[key]
    (mv, st) = _object_meshes(e.E)
    t_field = 0.0
    Wl = e.model.lbs_weights.detach().cpu().numpy()
    palm = Wl[np.asarray(e.rid, int)][:, PM.WRIST_JOINT[side]] > 0.9
    D0 = _fib(int(n_dirs))
    cap = _fib(1200)
    cap = cap[cap[:, 2] > np.cos(np.radians(REFINE_DEG))]
    device = getattr(e, "dev", "cpu")
    res = {}
    for nm, K, Hg, M, Ho_ in (
        ("reach", e.K[0], tg0, np.eye(4), None),
        ("release", e.K[-1], tg_end, np.asarray(e.M[-1]) @ np.linalg.inv(np.asarray(e.M[0])), None),
    ):
        Hg = np.asarray(Hg, np.float64)
        Ho = None if Ho_ is None or callable(Ho_) else np.asarray(Ho_, np.float64)
        (sh, fore) = _arm(K, side)
        nat_sh = sh - Hg.mean(0)
        nat_sh /= np.linalg.norm(nat_sh)
        if nat_point is not None:
            nat = np.asarray(nat_point, np.float64) - Hg.mean(0)
            nat /= max(np.linalg.norm(nat), 1e-09)
        else:
            nat = nat_sh
        tf_ = time.time()
        fld = _field(
            [(v @ M[:3, :3].T + M[:3, 3], f) for (v, f) in mv] + st,
            0.002,
            around=Hg.mean(0),
            n_moving_faces=int(sum((len(f) for (_, f) in mv))),
        )
        fld_sw = ("body", fld, _body_capsules(e, K, side)) if BODY_OBSTACLE else fld
        t_field += time.time() - tf_
        info_ = None
        if callable(Ho_):
            (Ho, fixed_, info_) = Ho_(fld, Hg, nm, M, u0=None)
            Ho = None if Ho is None else np.asarray(Ho, np.float64)
        else:
            fixed_ = Ho is not None
        if Ho is None:
            (Ho, fixed_) = (_open_hand(e, K, Hg, side, palm), False)
        C0 = _sweep(fld_sw, Hg, Ho, fore, D0, nat, fixed_open=fixed_, device=device)
        D1 = [D0]
        for b in np.argsort(C0[:, 0])[:N_REFINE]:
            z_ = D0[b]
            x_ = np.cross(z_, [0.0, 0.0, 1.0] if abs(z_[2]) < 0.9 else [1.0, 0.0, 0.0])
            x_ /= np.linalg.norm(x_)
            y_ = np.cross(z_, x_)
            D1.append(cap @ np.stack([x_, y_, z_]))
        D = np.concatenate(D1)
        C = np.concatenate([C0, _sweep(fld_sw, Hg, Ho, fore, D[len(D0) :], nat, fixed_open=fixed_, device=device)])
        b = int(np.argmin(C[:, 0]))
        first_ = None
        if callable(Ho_) and nm == "reach":
            (Ho2, fixed2, info2) = Ho_(fld, Hg, nm, M, u0=D[b])
            if info2 is not None:
                info_ = info2
            if Ho2 is not None:
                first_ = dict(
                    u=[round(float(x), 3) for x in D[b]],
                    cost=round(float(C[b, 0]), 2),
                    swept_hand_mm=round(float(C[b, 1]), 1),
                    worst_mm=round(float(C[b, 2]), 1),
                    angle_to_nat_deg=round(float(C[b, 3]), 1),
                    clear_share=round(float(np.mean(C0[:, 1] < 1.0)), 3),
                    swept="adaptive",
                )
                (Ho, fixed_) = (np.asarray(Ho2, np.float64), bool(fixed2))
                C0 = _sweep(fld_sw, Hg, Ho, fore, D0, nat, fixed_open=fixed_, device=device)
                D1 = [D0]
                for b2 in np.argsort(C0[:, 0])[:N_REFINE]:
                    z_ = D0[b2]
                    x_ = np.cross(z_, [0.0, 0.0, 1.0] if abs(z_[2]) < 0.9 else [1.0, 0.0, 0.0])
                    x_ /= np.linalg.norm(x_)
                    y_ = np.cross(z_, x_)
                    D1.append(cap @ np.stack([x_, y_, z_]))
                D = np.concatenate(D1)
                C = np.concatenate([C0, _sweep(fld_sw, Hg, Ho, fore, D[len(D0) :], nat, fixed_open=fixed_, device=device)])
                b = int(np.argmin(C[:, 0]))
        res[nm] = dict(
            u=D[b],
            cost=round(float(C[b, 0]), 2),
            swept_hand_mm=round(float(C[b, 1]), 1),
            worst_mm=round(float(C[b, 2]), 1),
            angle_to_shoulder_deg=round(float(np.degrees(np.arccos(np.clip(D[b] @ nat_sh, -1.0, 1.0)))), 1),
            angle_to_nat_deg=round(float(C[b, 3]), 1),
            nat="rest" if nat_point is not None else "shoulder",
            nat_elev_deg=round(float(np.degrees(np.arcsin(np.clip(nat[1], -1.0, 1.0)))), 1),
            clear_share=round(float(np.mean(C0[:, 1] < 1.0)), 3),
            n_dirs=int(len(D)),
            swept="held pre-shape" if fixed_ else "adaptive",
            **{"preshape": info_} if info_ is not None else {},
            **{"production_first": first_} if first_ is not None else {},
        )
    out = dict(
        u=res["reach"]["u"],
        u_end=res["release"]["u"],
        from_="planned (swept pre-grasp hand, whole object" + (", rest line)" if nat_point is not None else ")"),
        plan=dict(
            reach={k: v for (k, v) in res["reach"].items() if k != "u"},
            release={k: v for (k, v) in res["release"].items() if k != "u"},
            n_dirs=int(n_dirs),
            field_s=round(t_field, 1),
            total_s=round(time.time() - t0, 1),
        ),
    )
    if cache:
        _CACHE[key] = out
    return out
