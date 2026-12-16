"""The path of a carried part (a lid taken off or put back): lifted clear, carried over the object to a free spot that
supports it and set down, with the hand holding it all the way. The spot and the way are drawn at random; a draw is
kept when the part and the hand stay clear of everything and the wrist stays comfortable.
"""

from __future__ import annotations
import json
from functools import lru_cache
from fulldexart import paths
from fulldexart.hand_simulation.deformable_hand.mano_surface import read_mano
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

COMFORT_SLACK = 2.5
HOLD_MIN = 1.3
R_MAX = 0.65
SPOT_SUPPORT = 0.9
STANCE_FREE_DEG = 25.0
STANCE_FREE_M = 0.25
SUPPORT_FRAC = 0.6
TRIES = 60
WAY_OUT_TRIES = 4


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def rounded_polyline(W, frac, n=400):
    W = np.asarray(W, float)
    pts = [W[0]]
    for i in range(1, len(W) - 1):
        (a, b, c) = (W[i - 1], W[i], W[i + 1])
        (la, lc) = (np.linalg.norm(b - a), np.linalg.norm(c - b))
        if la < 1e-09 or lc < 1e-09:
            pts.append(b)
            continue
        r = float(frac[i - 1]) * 0.5 * min(la, lc)
        (p_in, p_out) = (b - r * (b - a) / la, b + r * (c - b) / lc)
        u = np.linspace(0.0, 1.0, 48)[:, None]
        pts.extend((1 - u) ** 2 * p_in + 2 * (1 - u) * u * b + u**2 * p_out)
    pts.append(W[-1])
    P = np.array(pts)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-09]
    P = P[keep]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, j]) for j in range(3)], 1)


def carry_arc(P1, P1d, P3, z_t, bulge_v, slide, h_early=0.45):
    (Q0, Q3) = (np.asarray(P1d, float), np.asarray(P3, float))
    hv = np.r_[Q3[:2] - Q0[:2], 0.0]
    up = np.array([0.0, 0.0, 1.0])
    (m0, m3) = (max(z_t - Q0[2], 0.0), max(z_t - Q3[2], 0.0))
    u = np.linspace(0.0, 1.0, 401)[:, None]

    def curve(k):
        C1 = Q0 + h_early * hv + up * (k * m0 + 0.03 + 0.02 * k) + 4 / 3 * np.asarray(bulge_v, float)
        C2 = Q3 - 0.05 * hv + up * (k * m3 + 0.02 * k) + 4 / 3 * np.asarray(bulge_v, float)
        return (1 - u) ** 3 * Q0 + 3 * (1 - u) ** 2 * u * C1 + 3 * (1 - u) * u * u * C2 + u**3 * Q3

    (lo, hi) = (0.0, 4.0)
    if curve(0.0)[:, 2].max() < z_t:
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if curve(mid)[:, 2].max() < z_t:
                lo = mid
            else:
                hi = mid
        Pc = curve(hi)
    else:
        Pc = curve(0.0)
    P = np.r_[[np.asarray(P1, float)], Pc] if slide else Pc
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-09]
    P = P[keep]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0.0, s[-1], 400)
    return np.stack([np.interp(t, s, P[:, j]) for j in range(3)], 1)


def smooth_from(P, u, s_from):
    from scipy.ndimage import gaussian_filter1d

    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-09]
    (P, u, s) = (P[keep], np.asarray(u, float)[keep], s[keep])
    t = np.arange(0.0, s[-1], 0.001)
    t = np.r_[t, s[-1]] if t[-1] < s[-1] else t
    Q = np.stack([np.interp(t, s, P[:, j]) for j in range(3)], 1)
    F = gaussian_filter1d(Q, 12.0, axis=0, mode="nearest")
    w = smoothstep((t - s_from) / 0.03) * smoothstep((s[-1] - t) / (3.0 * 0.012))
    return (Q + w[:, None] * (F - Q), np.interp(t, s, u))


class Scene:
    def __init__(self, E, centre_w, half=1.0, z_lo=0.0, z_hi=2.0, pitch=0.02):
        import fulldexart.scene.scene_occupancy as SO
        from fulldexart.scene.episode_frame import world_to_solver

        self.W = np.asarray(world_to_solver(E), float)
        c = np.asarray(centre_w, float)
        corners = np.array(
            [[c[0] + sx * half, c[1] + sy * half, zz] for sx in (-1, 1) for sy in (-1, 1) for zz in (z_lo, z_hi)]
        )
        cs = self.to_s(corners)
        self.room = [s for (s, kind) in SO.room_solids(E, cs.min(0), cs.max(0), pitch=pitch)]
        self.obj = []

    def to_s(self, X):
        X = np.asarray(X, float).reshape(-1, 3)
        return X @ self.W[:3, :3].T + self.W[:3, 3]

    def add_object_parts(self, parts, pitch=0.01):
        import fulldexart.scene.scene_occupancy as SO

        for pid, (v, f) in parts.items():
            self.obj.append(SO.Columns(self.to_s(v), f, f"object:{pid}", pitch=pitch))

    def depth(self, Xw, which="all"):
        Xs = self.to_s(Xw)
        sols = (self.room if which in ("all", "room") else []) + (self.obj if which in ("all", "obj") else [])
        d = np.zeros(len(Xs))
        for s in sols:
            d = np.maximum(d, s.depth(Xs))
        return d

    def columns_at(self, xy, solids):
        Xw = np.c_[np.asarray(xy, float), np.zeros(len(xy))]
        Xs = self.to_s(Xw)
        out = [[] for _ in range(len(Xs))]
        for s in solids:
            ij = np.floor((Xs - s.lo) / s.pitch).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < s.occ.shape[0]) & (ij[:, 2] >= 0) & (ij[:, 2] < s.occ.shape[1])
            for n in np.flatnonzero(ok):
                (i, k) = (ij[n, 0], ij[n, 2])
                if s.occ[i, k]:
                    out[n].append((float(s.ymin[i, k]), float(s.ymax[i, k])))
        return out


def world_motion_frames(E, art):
    from fulldexart.scene.episode_object import object_world_matrix

    (Mo, _) = object_world_matrix(E)
    Mo = np.asarray(Mo, float)
    Moi = np.linalg.inv(Mo)
    L = [np.asarray(f["transform_local_yup"], float) for f in art["frames"]]
    L0i = np.linalg.inv(L[0])
    return (np.array([Mo @ Lk @ L0i @ Moi for Lk in L]), Mo, L[0])


@lru_cache(maxsize=1)
def _right_hand():
    """The MANO right hand (mano_models in configs/paths.yaml): its faces and skinning weights."""
    return read_mano(Path(paths.get("mano_models")) / "MANO_RIGHT.pkl")


def hold_estimate(E, lid_ids, lid_parts, z, T_seat, caps=None, fixed_parts=None):
    import trimesh
    from scipy.optimize import linprog
    import fulldexart.scene.part_mass as PMS_

    caps = caps or dict(thumb=25.0, index=12.0, middle=12.0, ring=12.0, little=12.0, palm=25.0)
    V_ = [np.asarray(v, float) for (v, f) in lid_parts.values()]
    (F_, off_) = ([], 0)
    for v, f in lid_parts.values():
        F_.append(np.asarray(f) + off_)
        off_ += len(v)
    lm = trimesh.Trimesh(np.concatenate(V_), np.concatenate(F_), process=False)
    (m_, info_) = PMS_.moving_part_mass(E, sorted(lid_ids), V=lm.vertices)
    if m_ is None:
        return dict(alpha=None, note="no asset mass", mass_info=info_)
    H = np.asarray(z["deformed"][0], float) @ T_seat[:3, :3].T + T_seat[:3, 3]
    Pz = np.asarray(z["pressure"][0], float) if "pressure" in z else None
    if Pz is None or not (Pz > 0).any():
        return dict(alpha=None, note="no seated pressure", mass_kg=round(float(m_), 3))
    jw = np.asarray(_right_hand()["weights"]).argmax(1)
    grp = np.select(
        [jw == 0, jw <= 3, jw <= 6, jw <= 9, jw <= 12], ["palm", "index", "middle", "little", "ring"], "thumb"
    )
    sel = np.flatnonzero(Pz > 0)
    (cp, dist, tri) = trimesh.proximity.closest_point(lm, H[sel])
    n = lm.face_normals[tri]
    keep = dist < 0.004
    if fixed_parts:
        (FV_, FF_, o_) = ([], [], 0)
        for v_, f_ in fixed_parts.values():
            FV_.append(np.asarray(v_, float))
            FF_.append(np.asarray(f_) + o_)
            o_ += len(v_)
        H0_ = np.asarray(z["deformed"][0], float)
        (_, dfix_, _) = trimesh.proximity.closest_point(
            trimesh.Trimesh(np.concatenate(FV_), np.concatenate(FF_), process=False), H0_[sel]
        )
        keep = keep & (dist <= dfix_)
    (sel, cp, n) = (sel[keep], cp[keep], n[keep])
    sd_ = np.einsum("ij,ij->i", H[sel] - cp, n)
    sg = np.sign(sd_)
    sg[sg == 0] = 1.0
    near_ = np.abs(sd_) < 0.0005
    if near_.any():
        g0_ = grp[sel]
        glob_ = 1.0 if (~near_).sum() == 0 or sg[~near_].sum() >= 0 else -1.0
        for gg_ in set(g0_[near_]):
            kf_ = (g0_ == gg_) & ~near_
            sg[(g0_ == gg_) & near_] = (1.0 if sg[kf_].sum() >= 0 else -1.0) if kf_.any() else glob_
    n = n * sg[:, None]
    if not len(sel):
        return dict(alpha=0.0, mass_kg=round(float(m_), 3), contacts=0)
    c = lm.vertices.mean(0)
    a_ = -n
    t1 = np.cross(a_, [1.0, 0.0, 0.0])
    bad = np.linalg.norm(t1, axis=1) < 1e-06
    t1[bad] = np.cross(a_[bad], [0.0, 1.0, 0.0])
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(a_, t1)
    g_ = grp[sel]
    groups = sorted(set(g_))
    G = len(groups)
    N = len(sel)
    w = Pz[sel].copy()
    for g in groups:
        k_ = g_ == g
        w[k_] = w[k_] / max(w[k_].sum(), 1e-12)
    th = 2 * np.pi * np.arange(8) / 8
    D = np.cos(th)[None, :, None] * t1[:, None, :] + np.sin(th)[None, :, None] * t2[:, None, :]
    nv = G + N * 8 + 1
    cost = np.zeros(nv)
    cost[-1] = -1.0
    Aeq = np.zeros((6, nv))
    gi_ = np.array([groups.index(g) for g in g_])
    for i in range(N):
        Aeq[:3, gi_[i]] += w[i] * a_[i]
        Aeq[3:, gi_[i]] += w[i] * np.cross(cp[i] - c, a_[i])
        Aeq[:3, G + i * 8 : G + (i + 1) * 8] = D[i].T
        Aeq[3:, G + i * 8 : G + (i + 1) * 8] = np.cross(cp[i] - c, D[i]).T
    Aeq[:3, -1] = -np.array([0.0, 0.0, 9.81 * float(m_)])
    Aub = np.zeros((N, nv))
    for i in range(N):
        Aub[i, G + i * 8 : G + (i + 1) * 8] = 1.0
        Aub[i, gi_[i]] = -1.0 * w[i]
    res = linprog(
        cost,
        A_ub=Aub,
        b_ub=np.zeros(N),
        A_eq=Aeq,
        b_eq=np.zeros(6),
        bounds=[(0, caps.get(g, 12.0)) for g in groups] + [(0, None)] * (N * 8) + [(0, 50)],
        method="highs",
    )
    al = float(res.x[-1]) if res.status == 0 else 0.0
    return dict(
        alpha=round(al, 2),
        mass_kg=round(float(m_), 3),
        contacts=int(N),
        groups={g: int((g_ == g).sum()) for g in groups},
        expect="held" if al >= 1.3 else "marginal" if al >= 1.0 else "drop at lift-off",
    )


def run(episode_dir, cid, path, out, seed=0, reverse=False):
    """Writes to `out` the carry of candidate `cid` (path: its hand path, whose first sample is the seated grasp; reverse:
    the part is put back). Returns {'status': 'ok', 'articulation_state', 'grasp_path'}, 'no_hold' when the grasp
    cannot hold the part's weight, or 'refused' when no draw is clear and comfortable (reason: no_spot, no_window,
    hand_enters or no_carry; refusal: its record, when written).
    """
    Fm_ = np.asarray(_right_hand()["f"], np.int64)
    import fulldexart.scene.episode_object as EO
    import fulldexart.scene.hand_comfort_gate as HC
    import fulldexart.scene.native_smplx_hand as NH
    import torch

    E = Path(episode_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    art = json.loads((E / "stage3/articulation_state.json").read_text(encoding="utf-8"))
    lid_ids = set((int(p) for p in art.get("affected_pids") or [art["actuated_pid"]]))
    pw = EO.load_object(E / "stage3")["part_world"]
    lid = {int(p): (np.asarray(v, float), np.asarray(f)) for (p, (v, f)) in pw.items() if int(p) in lid_ids}
    fixed = {
        int(p): (np.asarray(v, float), np.asarray(f))
        for (p, (v, f)) in pw.items()
        if int(p) not in lid_ids and int(p) < 10000
    }
    (Tw_auth, Mo, L0) = world_motion_frames(E, art)
    vals_ = np.array([float(f_.get("value", 0.0)) for f_ in art["frames"]])
    (k_seat, k_open) = (int(np.argmin(vals_)), int(np.argmax(vals_)))
    T_seat = np.asarray(Tw_auth[k_seat], float)
    lid = {p_: (v_ @ T_seat[:3, :3].T + T_seat[:3, 3], f_) for (p_, (v_, f_)) in lid.items()}
    LV = np.concatenate([v for (v, f) in lid.values()])
    CV = np.concatenate([v for (v, f) in fixed.values()])
    c0 = LV.mean(0)
    zb = LV[:, 2].min()
    h_lid = LV[:, 2].max() - zb
    r_lid = float(np.linalg.norm(LV[:, :2] - c0[:2], axis=1).max())
    r_cont = float(np.linalg.norm(CV[:, :2] - c0[:2], axis=1).max())
    near = np.linalg.norm(CV[:, :2] - c0[:2], axis=1) <= r_lid + 0.03
    z_rim = float(CV[near, 2].max()) if near.any() else zb
    z_base = float(CV[:, 2].min())
    ax = Tw_auth[k_open][:3, 3] - Tw_auth[k_seat][:3, 3]
    ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-06 else np.array([0.0, 0.0, 1.0])
    lift_s3 = float((Tw_auth[0][:3, 3] - T_seat[:3, 3]) @ ax)
    z = dict(np.load(path, allow_pickle=True))
    side = "right" if bool(z["is_rhand"]) else "left"
    (stance_xy, heading) = (np.asarray(z["stance_xy"][0], float), float(z["stance_heading"][0]))
    ctx = NH.episode_context(E)
    params = dict(
        native_smplx_hand=ctx,
        is_rhand=side == "right",
        scale=float(z.get("scale", 1.0)),
        hand_pose=np.asarray(z["hand_pose"][0], np.float32),
        global_orient=np.asarray(z["global_orient"][0], np.float32),
        transl=np.asarray(z["transl"][0], np.float32),
    )
    with torch.no_grad():
        (_v, J0) = NH.forward(params, "cpu")
    J0 = J0.numpy().astype(np.float64)
    J0 = J0 @ T_seat[:3, :3].T + T_seat[:3, 3]
    hc = HC.HandComfort(E)
    try:
        hold_ = hold_estimate(E, lid_ids, lid, z, T_seat, fixed_parts=fixed)
    except Exception as exc_:
        hold_ = dict(alpha=None, note=f"{type(exc_).__name__}: {str(exc_)[:120]}")
    if hold_.get("alpha") is not None and hold_["alpha"] < HOLD_MIN:
        (out / "carry_refused.json").write_text(
            json.dumps(dict(reason="hold", hold=hold_, hold_min=HOLD_MIN), default=str), encoding="utf-8"
        )
        return dict(status="no_hold", reason="hold", refusal=str(out / "carry_refused.json"))
    floor_z = float(HC.episode_floor_z(E))
    sc = Scene(E, c0, half=R_MAX + r_lid + 0.25, z_lo=floor_z - 0.05, z_hi=c0[2] + 0.8 + 0.6)
    sc.add_object_parts(fixed)
    g = np.arange(-0.65, 0.650000001, 0.02)
    (GX, GY) = np.meshgrid(g, g, indexing="ij")
    d = np.hypot(GX, GY)
    sel = (d >= 2 * r_lid + 0.02) & (d <= R_MAX)
    xy = np.c_[GX[sel], GY[sel]] + c0[:2]
    ring = np.array([[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
    foot = np.r_[[[0.0, 0.0]], ring * (r_lid + 0.01), ring * (0.55 * (r_lid + 0.01))]
    z_cap = np.inf
    cands = []
    sup_of = {}
    for p in xy:
        P = p + foot
        cols = sc.columns_at(P, sc.room)
        allc = sc.columns_at(P, sc.room + sc.obj)
        levels = sorted({hi for (lo, hi) in cols[0] if floor_z + 0.005 < hi <= z_cap + 0.02} | {floor_z})
        for h0 in levels:
            if h0 == floor_z:
                sup = np.ones(len(P), bool)
                h = floor_z
            else:
                tops = np.array([max([hi for (lo, hi) in iv if abs(hi - h0) <= 0.01] or [-np.inf]) for iv in cols])
                sup = np.isfinite(tops)
                if not sup[0] or sup.mean() < SUPPORT_FRAC:
                    continue
                h = float(tops[sup].max())
            if any((any((lo < h + h_lid + 0.03 and hi > h + 0.003 for (lo, hi) in iv)) for iv in allc)):
                continue
            cands.append((p, h))
            sup_of[float(p[0]), float(p[1]), float(h)] = float(sup.mean())
    if not cands:
        return dict(status="refused", reason="no_spot", refusal=None)
    cands_all = list(cands)
    lvl_c = None
    hs_ = np.array([h for (_, h) in cands])
    lvl_c = float(hs_[np.argmin(np.abs(hs_ - z_base))])
    if abs(lvl_c - z_base) <= 0.05:
        cands = [(p, h) for (p, h) in cands if abs(h - lvl_c) <= 0.02]
    else:
        lvl_c = None
    hand_off = float(c0[2] - zb)

    def lid_pose(p, h, yaw):
        T = np.eye(4)
        Rz = R.from_euler("z", yaw).as_matrix()
        tgt = np.array([p[0], p[1], h + (c0[2] - zb)])
        T[:3, :3] = Rz
        T[:3, 3] = tgt - Rz @ c0
        return T

    def comfort(T):
        Jt = J0 @ T[:3, :3].T + T[:3, 3]
        return hc.score(Jt, side, stance_xy, heading)

    fwd_ = J0[0, :2] - stance_xy
    fwd_ = fwd_ / max(np.linalg.norm(fwd_), 1e-09)
    lat_ = np.array([-fwd_[1], fwd_[0]])
    offs_ = [
        (s_, d_)
        for s_ in np.linspace(-0.25, STANCE_FREE_M, 5)
        for d_ in np.radians(np.linspace(-25.0, STANCE_FREE_DEG, 5))
    ]

    def ctx_n(n_):
        c_ = hc.ctx
        if isinstance(c_, dict):
            return {
                k: v.expand(n_, *v.shape[1:]) if hasattr(v, "expand") and v.ndim >= 1 and (v.shape[0] == 1) else v
                for (k, v) in c_.items()
            }
        return c_.expand(n_, *c_.shape[1:]) if c_.shape[0] == 1 else c_

    def comfort_free(T):
        if len(offs_) == 1:
            out_ = comfort(T)
            out_["step_m"] = 0.0
            out_["turn_deg"] = 0.0
            return out_
        Jt = J0 @ T[:3, :3].T + T[:3, 3]
        (pos, rot) = hc.wrist(Jt, side)
        pos = pos - np.array([0.0, 0.0, hc.floor_z])
        n_ = len(offs_)
        pel = np.array([stance_xy + s_ * lat_ for (s_, _) in offs_], np.float32)
        hd = np.array([heading + d_ for (_, d_) in offs_], np.float32)
        with torch.no_grad():
            cost = hc.model.score(
                torch.tensor(np.repeat(pos[None], n_, 0), dtype=torch.float32),
                torch.tensor(np.repeat(np.asarray(rot)[None], n_, 0), dtype=torch.float32),
                torch.tensor(pel),
                torch.tensor(hd),
                ctx_n(n_),
                side=side,
                planted=True,
            )
            k_ = int(torch.argmin(cost))
            pct = hc.model.percentile(cost[k_ : k_ + 1])
        return dict(
            nats=round(float(cost[k_]), 2),
            percentile=round(float(pct[0]), 1),
            step_m=round(float(offs_[k_][0]), 3),
            turn_deg=round(float(np.degrees(offs_[k_][1])), 1),
        )

    sub = LV[np.linspace(0, len(LV) - 1, min(len(LV), 500)).astype(int)]
    obj_tree = None
    import trimesh
    from scipy.spatial import cKDTree

    (FX, FN) = ([], [])
    for pid_, (v_, f_) in fixed.items():
        m_ = trimesh.Trimesh(v_, f_, process=False)
        if m_.area <= 0:
            continue
        n_ = int(np.clip(m_.area / 2.5e-06, 200, 60000))
        (P_, fi_) = trimesh.sample.sample_surface(m_, n_, seed=12345)
        FX.append(np.asarray(P_))
        FN.append(np.asarray(m_.face_normals)[fi_])
    FX = np.concatenate(FX)
    FN = np.concatenate(FN)
    obj_tree = cKDTree(FX)
    LM = []
    for pid_, (v_, f_) in lid.items():
        m_ = trimesh.Trimesh(v_, f_, process=False)
        LM.append(
            np.asarray(trimesh.sample.sample_surface(m_, int(np.clip(m_.area / 1e-05, 200, 6000)), seed=12345)[0])
            if m_.area > 0
            else v_
        )
        LM.append(v_[:: max(1, len(v_) // 400)])
    LMV = np.concatenate(LM)
    HV0 = np.asarray(z["deformed"][0], float)
    HV = HV0
    try:
        if len(HV0) == 778:
            mh_ = trimesh.Trimesh(HV0, Fm_, process=False)
            HV = np.concatenate(
                [
                    HV0,
                    np.asarray(
                        trimesh.sample.sample_surface(mh_, int(np.clip(mh_.area / 4e-06, 500, 8000)), seed=12345)[0]
                    ),
                ]
            )
    except Exception as exc_:
        print(f"not computed: the samples on the hand surface ({type(exc_).__name__}: {exc_})", flush=True)
    HV = HV @ T_seat[:3, :3].T + T_seat[:3, 3]

    def obj_gaps(T):
        XL = LMV @ T[:3, :3].T + T[:3, 3]
        XH = HV @ T[:3, :3].T + T[:3, 3]
        dl = float(obj_tree.query(XL, k=1, distance_upper_bound=0.05)[0].min())
        (dh_, ih_) = obj_tree.query(XH, k=1, distance_upper_bound=0.003)
        ok_ = np.isfinite(dh_)
        pen = 0.0
        if ok_.any():
            sd_ = np.einsum("ij,ij->i", XH[ok_] - FX[ih_[ok_]], FN[ih_[ok_]])
            pen = float(max(0.0, -sd_.min()))
        return (dl, pen)

    def hand_hits(pen_seq):
        base_ = pen_seq[0] if len(pen_seq) else 0.0
        for i_, p_ in enumerate(pen_seq):
            if p_ > base_ + 0.001:
                return i_
        return -1

    LID_CLR = 0.004

    def over_part():
        from scipy.ndimage import binary_closing, binary_erosion, distance_transform_edt, maximum_filter

        Lm_ = trimesh.util.concatenate([trimesh.Trimesh(v_, f_, process=False) for (v_, f_) in lid.values()])
        L_ = np.r_[np.asarray(trimesh.sample.sample_surface(Lm_, 30000, seed=12345)[0]), Lm_.vertices]
        e1_ = np.cross(ax, [1.0, 0.0, 0.0])
        e1_ = e1_ if np.linalg.norm(e1_) > 1e-06 else np.cross(ax, [0.0, 1.0, 0.0])
        e1_ = e1_ / np.linalg.norm(e1_)
        B_ = np.c_[e1_, np.cross(ax, e1_)]
        lo_ = (L_ @ B_).min(0) - 0.008
        ij_ = np.floor((L_ @ B_ - lo_) / 0.004).astype(int)
        shp_ = ij_.max(0) + 3
        top_ = np.full(shp_, -np.inf)
        np.maximum.at(top_, (ij_[:, 0], ij_[:, 1]), L_ @ ax)
        hit_ = np.isfinite(top_)
        (_, (ia_, ib_)) = distance_transform_edt(~hit_, return_indices=True)
        top_ = maximum_filter(top_[ia_, ib_], size=3)
        core_ = binary_erosion(binary_closing(hit_, iterations=2), iterations=2)
        c_ = np.floor((FX @ B_ - lo_) / 0.004).astype(int)
        k_ = np.flatnonzero((c_ >= 0).all(1) & (c_ < shp_).all(1))
        k_ = k_[core_[c_[k_, 0], c_[k_, 1]]]
        z_ = FX[k_] @ ax
        d_ = z_ - top_[c_[k_, 0], c_[k_, 1]]
        over_ = (d_ > LID_CLR) & (z_ > 0.5 * ((L_ @ ax).min() + (L_ @ ax).max()))
        return float(d_[over_].min()) if over_.any() else None

    (h_clear, h_top, h_over) = (None, None, None)
    if obj_tree is not None:
        hs_ = np.arange(0.0, 0.3, 0.005)
        G_ = np.array([obj_gaps(np.r_[np.c_[np.eye(3), h_ * ax], [[0, 0, 0, 1]]]) for h_ in hs_])
        h_over = over_part()
        okh_ = np.flatnonzero((G_[:, 0] >= LID_CLR) & (hs_ < (h_over if h_over is not None else np.inf)))
        if h_over is not None and (not len(okh_)):
            LMV = np.r_[
                np.asarray(
                    trimesh.sample.sample_surface(
                        trimesh.util.concatenate([trimesh.Trimesh(v_, f_, process=False) for (v_, f_) in lid.values()]),
                        20000,
                        seed=12345,
                    )[0]
                ),
                LV,
            ]
            hs_ = np.arange(0.0, h_over, 0.001)
            G_ = np.array([obj_gaps(np.r_[np.c_[np.eye(3), h_ * ax], [[0, 0, 0, 1]]]) for h_ in hs_])
            g_best = float(G_[:, 0].max())
            if g_best < 0.001:
                (out / "carry_refused.json").write_text(
                    json.dumps(
                        dict(reason="no_window", gap_mm=round(g_best * 1000.0, 2), over_cm=round(h_over * 100, 2)),
                        default=str,
                    ), encoding="utf-8"
                )
                return dict(status="refused", reason="no_window", refusal=str(out / "carry_refused.json"))
            LID_CLR = min(LID_CLR, max(0.001, g_best - 0.0005))
            okh_ = np.flatnonzero(G_[:, 0] >= LID_CLR)
        if len(okh_):
            h_clear = float(hs_[okh_[0]])
            k_hit = hand_hits(G_[:, 1])
            bad_ = np.flatnonzero((hs_ > h_clear) & (G_[:, 0] < 0.002))
            cands_top = ([float(hs_[bad_[0]])] if len(bad_) else []) + (
                [float(hs_[k_hit])] if k_hit >= 0 and hs_[k_hit] > h_clear else []
            )
            h_top = min(cands_top) if cands_top else None
            if k_hit >= 0 and hs_[k_hit] <= h_clear:
                return dict(status="refused", reason="hand_enters", refusal=None)
    (HS_, HAND_ROOM) = (None, 0.0)
    if obj_tree is not None:
        HS_ = HV[np.linspace(0, len(HV) - 1, 400).astype(int)]
        HAND_ROOM = max(float(zb - HV[:, 2].min()), float(sc.depth(HS_, "room").max()), 0.0) + 0.003
    SEAT_ROOM = {}

    def seat_room(sol):
        k_ = id(sol)
        if k_ not in SEAT_ROOM:
            SEAT_ROOM[k_] = float(sol.depth(sc.to_s(sub)).max())
        return SEAT_ROOM[k_]

    UP_ = float(max(LV[:, 2].max(), HV[:, 2].max() if obj_tree is not None else -np.inf) - c0[2])
    DEPS = {}

    def departures():
        if "list" in DEPS:
            return DEPS["list"]
        from scipy.ndimage import maximum_filter

        DEPS["list"] = []
        if obj_tree is None or h_clear is None:
            return DEPS["list"]
        lo_ = FX[:, :2].min(0) - 0.004
        ij_ = np.floor((FX[:, :2] - lo_) / 0.004).astype(int)
        top_ = np.full(ij_.max(0) + 1, -np.inf)
        np.maximum.at(top_, (ij_[:, 0], ij_[:, 1]), FX[:, 2])
        top_ = maximum_filter(top_, size=2 * int(np.ceil(LID_CLR / 0.004)) + 1)
        XS_ = np.r_[LMV, HV]

        def nothing_above(T):
            X_ = XS_ @ T[:3, :3].T + T[:3, 3]
            c_ = np.floor((X_[:, :2] - lo_) / 0.004).astype(int)
            in_ = (c_ >= 0).all(1) & (c_ < np.array(top_.shape)).all(1)
            return not (top_[c_[in_, 0], c_[in_, 1]] > X_[in_, 2]).any()

        def pose(h_, u_=(0.0, 0.0), d_=0.0):
            T = np.eye(4)
            T[:3, 3] = h_ * ax + np.r_[np.asarray(u_, float) * d_, 0.0]
            return T

        pen0_ = G_[0, 1]
        k0_ = int(np.flatnonzero(hs_ >= h_clear - 1e-09)[0])
        k1_ = k0_
        while (
            k1_ + 1 < len(hs_)
            and G_[k1_ + 1, 0] >= LID_CLR
            and (G_[k1_ + 1, 1] <= pen0_ + 0.001)
            and (h_over is None or hs_[k1_ + 1] < h_over)
        ):
            k1_ += 1
        h_up = None
        for k_ in range(k0_, k1_ + 1):
            if nothing_above(pose(float(hs_[k_]))):
                h_up = float(hs_[k_])
                break
        out_ = []
        if h_up is not None and h_up + 0.01 <= float(hs_[k1_]) + 1e-09:
            out_.append((np.zeros(2), 0.0, h_up + 0.01, float(G_[k0_ : k1_ + 1, 0].min())))
        h_hi = h_up if h_up is not None else float(hs_[k1_])
        d_max = float(r_lid + r_cont + 0.15)
        by_dir = {}
        for h_ in np.unique(np.round(np.linspace(h_clear, h_hi, 4), 4)):
            for j_ in range(24):
                t_ = 2 * np.pi * j_ / 24
                u_ = np.array([np.cos(t_), np.sin(t_)])
                (gmin_, d_) = (np.inf, 0.0)
                while d_ < d_max:
                    d_ += 0.01
                    (gl_, gh_) = obj_gaps(pose(h_, u_, d_))
                    if gl_ < LID_CLR or gh_ > pen0_ + 0.001:
                        d_ = None
                        break
                    gmin_ = min(gmin_, gl_)
                    if nothing_above(pose(h_, u_, d_)):
                        break
                else:
                    d_ = None
                if d_ is not None and (j_ not in by_dir or gmin_ > by_dir[j_][3]):
                    by_dir[j_] = (u_, round(d_ + 0.02, 3), float(h_), float(gmin_))
        out_ += sorted(by_dir.values(), key=lambda e_: -e_[3])
        DEPS["list"] = out_
        return out_

    cf0 = comfort(np.eye(4))
    cmax = cf0["nats"] + COMFORT_SLACK
    best = None
    (tally, refused0) = ({}, {})
    pools = [cands] + ([cands_all] if lvl_c is not None else [])
    for pool_i, cands in enumerate(pools):
        if best is not None:
            break
        sup_need = (
            SPOT_SUPPORT
            if any((sup_of[float(p_[0]), float(p_[1]), float(h_)] >= SPOT_SUPPORT for (p_, h_) in cands))
            else 0.0
        )
        (hang, n_hang) = (None, 0)
        for tr in range(TRIES):
            pool_ = np.arange(len(cands))
            U_ = np.array([e_[0] for e_ in DEPS.get("list") or [] if e_[1] > 0.0])
            if len(U_) and (not any((e_[1] == 0.0 for e_ in DEPS["list"]))):
                V_ = np.array([p_ - c0[:2] for (p_, _) in cands])
                V_ = V_ / np.maximum(np.linalg.norm(V_, axis=1, keepdims=True), 1e-09)
                side_ = np.flatnonzero((V_ @ U_.T).max(1) >= 0.5)
                pool_ = side_ if len(side_) else pool_
            idx = pool_[rng.permutation(len(pool_))[:40]]
            sc_ = []
            for i in idx:
                (p, h) = cands[i]
                yaw = rng.uniform(-np.radians(25), np.radians(25))
                cf = comfort_free(lid_pose(p, h, yaw))
                if cf["nats"] > cmax:
                    continue
                sc_.append((i, yaw, cf, float(np.linalg.norm(p - c0[:2]))))
            if not sc_:
                tally["no comfortable spot"] = tally.get("no comfortable spot", 0) + 1
                continue
            nat = np.array([s[2]["nats"] for s in sc_])
            dist = np.array([s[3] for s in sc_])
            w = np.exp(-(nat - nat.min()) / 0.7) * np.exp(-dist / 0.3)
            drop_ = np.array([max(0.0, float(c0[2]) - (cands[s_[0]][1] + hand_off)) for s_ in sc_])
            clr_ = dist - (float(r_lid) + float(r_cont))
            w = w * np.exp(-np.maximum(0.0, 0.5 * drop_ - clr_) / 0.05)
            k = int(rng.choice(len(sc_), p=w / w.sum()))
            (i, yaw, cf, dist_k) = sc_[k]
            (p, h) = cands[i]
            T_d = lid_pose(p, h, yaw)
            if obj_tree is not None and h_clear is not None:
                h_u = h_clear + rng.uniform(0.015, 0.035)
                if h_top is not None:
                    h_u = max(h_clear, min(h_u, h_clear + 0.5 * (h_top - h_clear)))
            else:
                h_u = max(0.0, z_rim - zb) + rng.uniform(0.025, 0.045)
            h_u = max(h_u, lift_s3 + 0.005)
            P0 = c0.copy()
            P1 = c0 + h_u * ax
            P3 = T_d[:3, :3] @ c0 + T_d[:3, 3]
            bulge = rng.uniform(-0.05, 0.05)
            tilt = rng.uniform(-np.radians(6), np.radians(6))
            lift_t = rng.uniform(0.03, 0.08)
            rf = rng.uniform(0.35, 1.0, 4)
            arc_h = float(rng.uniform(0.35, 0.6))

            def build(dep, under=False, early=None):
                (u_, d_) = (dep[0], dep[1])
                way_out = len(dep) > 2
                P1_ = c0 + dep[2] * ax if way_out else P1
                P1d = P1_ + np.r_[np.asarray(u_, float) * d_, 0.0]
                corr = np.linspace(P1d[:2], P3[:2], 25)
                obst = -np.inf
                z_pass = max(P1d[2], P3[2]) + lift_t + UP_ + 0.01
                for iv in sc.columns_at(corr, sc.room + sc.obj):
                    iv = [c_ for c_ in iv if c_[0] < z_pass] if under else iv
                    if iv:
                        obst = max(
                            obst,
                            max((hi for (lo, hi) in iv if hi <= c0[2] + 0.4))
                            if any((hi <= c0[2] + 0.4 for (lo, hi) in iv))
                            else -np.inf,
                        )
                z_t = max(P1d[2], P3[2]) + lift_t
                if np.isfinite(obst):
                    z_t = max(z_t, obst + 0.015 + hand_off)
                hdir = P3[:2] - P1d[:2]
                hdir = hdir / max(np.linalg.norm(hdir), 1e-09)
                perp = np.array([-hdir[1], hdir[0], 0.0])
                seg_b = carry_arc(
                    P1_, P1d, P3, z_t, perp * bulge, d_ > 1e-06, h_early=arc_h if early is None else early
                )
                seg_a = P0 + np.outer(np.linspace(0, 1, 60), P1_ - P0)
                cpath = np.r_[seg_a, seg_b[1:]]
                lb = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg_b, axis=0), axis=1))]
                ub = np.r_[np.zeros(len(seg_a)), (lb / max(lb[-1], 1e-09))[1:]]
                if way_out:
                    ub = np.clip((ub * lb[-1] - d_) / max(lb[-1] - d_, 1e-09), 0.0, 1.0)
                    (cpath, ub) = smooth_from(cpath, ub, min(float(h_clear), float(dep[2])))
                sl = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cpath, axis=0), axis=1))]
                L = float(sl[-1])
                N = max(45, int(round(L / 0.007)))
                s_k = L * smoothstep(np.linspace(0, 1, N))
                ck = np.stack([np.interp(s_k, sl, cpath[:, j]) for j in range(3)], 1)
                uk = np.interp(s_k, sl, ub)
                tilt_ax = np.cross([0.0, 0.0, 1.0], np.r_[hdir, 0.0] if np.linalg.norm(hdir) > 0 else [1.0, 0.0, 0.0])
                Tw = np.tile(np.eye(4), (N, 1, 1))
                for kk in range(N):
                    r = R.from_rotvec([0, 0, yaw * smoothstep(uk[kk])]) * R.from_rotvec(
                        np.asarray(tilt_ax) * tilt * np.sin(np.pi * uk[kk])
                    )
                    Tw[kk, :3, :3] = r.as_matrix()
                    Tw[kk, :3, 3] = ck[kk] - Tw[kk, :3, :3] @ c0
                (bad, where) = (0.0, "")
                lift_k = (ck - c0) @ ax
                inner = [kk for kk in range(N) if 0.012 <= s_k[kk] <= L - 0.012]
                inner_set = set(inner)
                if obj_tree is not None:
                    (seq_, idx_) = ([], [])
                    for kk in range(N):
                        if s_k[kk] > L - 0.012:
                            break
                        (gl_, gh_) = obj_gaps(Tw[kk])
                        seq_.append(gh_)
                        idx_.append(kk)
                        if (
                            kk in inner_set
                            and (uk[kk] > 0.0 or (h_clear is not None and lift_k[kk] >= h_clear))
                            and (gl_ < LID_CLR)
                        ):
                            return (
                                Tw,
                                s_k,
                                N,
                                L,
                                z_t,
                                ck,
                                uk,
                                hdir,
                                LID_CLR - gl_,
                                f"object (3-D: lid gap {gl_ * 1000.0:.1f} mm) at {s_k[kk] / L:.2f} of the path",
                            )
                    kh_ = hand_hits(seq_)
                    if kh_ >= 0:
                        kk = idx_[kh_]
                        return (
                            Tw,
                            s_k,
                            N,
                            L,
                            z_t,
                            ck,
                            uk,
                            hdir,
                            seq_[kh_],
                            f"object (3-D: the hand {seq_[kh_] * 1000.0:.1f} mm into it) at {s_k[kk] / L:.2f} of the path",
                        )
                for kk in inner:
                    Xs = sc.to_s(sub @ Tw[kk, :3, :3].T + Tw[kk, :3, 3])
                    sols = sc.room if uk[kk] <= 0.0 or obj_tree is not None else sc.room + sc.obj
                    for sol in sols:
                        dd = float(sol.depth(Xs).max())
                        s0_ = seat_room(sol)
                        dd = max(0.0, dd - s0_ - 0.001) if s0_ > 0.0 else dd
                        if dd > bad:
                            (bad, where) = (dd, f"{sol.name[:40]} at {s_k[kk] / L:.2f} of the path")
                    if bad > 0.0 and obj_tree is not None:
                        break
                if bad <= 0.0 and HS_ is not None:
                    Xh_ = np.einsum("kij,vj->kvi", Tw[:, :3, :3], HS_) + Tw[:, None, :3, 3]
                    dh_ = sc.depth(Xh_.reshape(-1, 3), "room").reshape(N, -1).max(1)
                    if dh_.max() > HAND_ROOM:
                        kk = int(dh_.argmax())
                        (bad, where) = (
                            float(dh_.max() - HAND_ROOM),
                            f"room (the hand {dh_.max() * 1000.0:.1f} mm in it, allowed {HAND_ROOM * 1000.0:.1f}) at {s_k[kk] / L:.2f} of the path",
                        )
                return (Tw, s_k, N, L, z_t, ck, uk, hdir, bad, where)

            deps = [(np.zeros(2), 0.0)]
            res = None
            for dep in deps:
                res = build(dep)
                if res[8] <= 0.0:
                    break
            if res[8] > 0.0 and res[9].startswith("object"):
                v_ = P3[:2] - c0[:2]
                v_ = v_ / max(np.linalg.norm(v_), 1e-09)
                if not refused0:
                    refused0.update(path=np.round(res[5][::3], 4).tolist(), where=res[9])
                tried_ = []
                for dep_ in sorted(
                    departures(), key=lambda e_: 2.0 if e_[1] == 0.0 else float(e_[0] @ v_), reverse=True
                ):
                    if len(tried_) >= WAY_OUT_TRIES or any((float(dep_[0] @ t_[0]) > 0.77 for t_ in tried_)):
                        continue
                    tried_.append(dep_)
                    res_ = build(dep_)
                    if res_[8] <= 0.0:
                        (res, dep) = (res_, dep_)
                        break
                if res[8] > 0.0 and res[9].startswith("object"):
                    res_ = build(dep, early=0.9)
                    if res_[8] <= 0.0:
                        res = res_
            if res[8] > 0.0 and (not res[9].startswith("object")) and (not res[9].startswith("room (the hand")):
                res_ = build(dep, under=True)
                if res_[8] <= 0.0:
                    res = res_
            (Tw, s_k, N, L, z_t, ck, uk, hdir, bad, where) = res
            slide = dict(dir=np.round(dep[0], 3).tolist(), m=round(dep[1], 3))
            if len(dep) > 2:
                h_u = float(dep[2])
                slide["way_out"] = True
                slide["gap_mm"] = round(dep[3] * 1000.0, 1)
            cf_mid = comfort_free(Tw[int(np.argmax(ck[:, 2]))])
            if len(dep) > 2 and dep[1] > 0.0:
                cf_x = comfort_free(
                    Tw[int(np.argmin(np.linalg.norm(ck - (c0 + dep[2] * ax + np.r_[dep[0] * dep[1], 0.0]), axis=1)))]
                )
                cf_mid = cf_x if cf_x["nats"] > cf_mid["nats"] else cf_mid
            sup_k = sup_of[float(p[0]), float(p[1]), float(h)]
            ok = bad <= 0.0 and cf_mid["nats"] <= cmax and (sup_k >= sup_need)
            if not ok:
                why_ = (
                    ("comfort" if cf_mid["nats"] > cmax else "overhang")
                    if bad <= 0.0
                    else where.split(" at ")[0].split(":")[0].split(" (")[0]
                )
                tally[why_] = tally.get(why_, 0) + 1
            rec_ = dict(
                T=Tw,
                s=s_k,
                N=N,
                L=L,
                spot=p,
                h=h,
                yaw=yaw,
                h_u=h_u,
                z_t=z_t,
                bulge=bulge,
                rf=rf,
                tilt=tilt,
                comfort=cf,
                comfort_mid=cf_mid,
                draw=tr,
                dist=dist_k,
                slide=slide,
            )
            if ok:
                best = rec_
                break
            if bad <= 0.0 and cf_mid["nats"] <= cmax:
                n_hang += 1
                if hang is None or sup_k > hang[0]:
                    hang = (sup_k, rec_)
                if n_hang >= 12:
                    break
        if best is None and hang is not None:
            best = hang[1]
    if best is None:
        (out / "carry_refused.json").write_text(
            json.dumps(
                dict(reason="no_carry", draws=tally, ways_out=len(DEPS.get("list") or []), first_refused=refused0),
                default=str,
            ), encoding="utf-8"
        )
        return dict(status="refused", reason="no_carry", refusal=str(out / "carry_refused.json"))
    (Tw, s_k, N) = (best["T"], best["s"], best["N"])
    if reverse:
        Tw = Tw[::-1].copy()
        s_k = (best["L"] - s_k[::-1]).copy()
    Moi = np.linalg.inv(Mo)
    art2 = dict(art)
    art2["joint_type"] = "path"
    Tw = np.einsum("kij,jl->kil", Tw, T_seat)
    art2["frames"] = [
        dict(frame=k, value=float(s_k[k]), transform_local_yup=(Moi @ Tw[k] @ Mo @ L0).tolist()) for k in range(N)
    ]
    art2["reference_local_yup"] = np.asarray(L0, float).tolist()
    art2.pop("reference_frame", None)
    k_ref = int(np.argmin([np.linalg.norm(T_ - np.eye(4)) for T_ in Tw]))
    if np.linalg.norm(Tw[k_ref] - np.eye(4)) < 1e-06 and k_ref in (0, N - 1):
        if k_ref == N - 1:
            art2["reference_frame"] = -1
    art2["carry"] = dict(
        mode="replace" if reverse else "place",
        seed=seed,
        draw=best["draw"],
        put_down_xy=[round(float(x), 4) for x in best["spot"]],
        put_down_height=round(best["h"], 4),
        yaw_deg=round(float(np.degrees(best["yaw"])), 1),
        unseat_m=round(best["h_u"], 4),
        transit_z=round(best["z_t"], 4),
        bulge_m=round(best["bulge"], 4),
        corner_frac=[round(float(x), 3) for x in best["rf"]],
        tilt_deg=round(float(np.degrees(best["tilt"])), 1),
        path_m=round(best["L"], 4),
        frames=N,
        unseat_end_value=round(float(best["h_u"] * 1.0), 4),
        comfort_put_down=best["comfort"],
        comfort_mid=best["comfort_mid"],
        source_episode_articulation=str(E / "stage3/articulation_state.json"),
        support_rule="container",
        container_base_z=round(float(z_base), 4),
        on_container_level=bool(lvl_c is not None and abs(best["h"] - lvl_c) <= 0.02),
        stance_free=dict(m=STANCE_FREE_M, deg=STANCE_FREE_DEG),
        slide=best.get("slide"),
        check3d="on",
        unseat_clear_m=h_clear,
        seat_frame=k_seat,
        stage3_lift_m=round(lift_s3, 4),
    )
    (out / "articulation_state.carry.json").write_text(json.dumps(art2), encoding="utf-8")
    D0 = np.asarray(z["deformed"][0], np.float64)
    go0 = R.from_rotvec(np.asarray(z["global_orient"][0], float))
    t0 = np.asarray(z["transl"][0], float)
    gp = {}
    for k_, v_ in z.items():
        if not hasattr(v_, "shape") or v_.ndim == 0 or len(v_) != len(z["G"]):
            gp[k_] = v_
    gp.update(
        G=Tw.copy(),
        part_motion=Tw.copy(),
        global_orient=np.stack([(R.from_matrix(Tw[k, :3, :3]) * go0).as_rotvec() for k in range(N)]),
        hand_pose=np.repeat(np.asarray(z["hand_pose"][0], float)[None], N, 0),
        transl=np.einsum("kij,j->ki", Tw[:, :3, :3], t0) + Tw[:, :3, 3],
        deformed=(np.einsum("kij,vj->kvi", Tw[:, :3, :3], D0) + Tw[:, None, :3, 3]).astype(np.float32),
        pressure=np.repeat(np.asarray(z["pressure"][0], np.float32)[None], N, 0),
        comfort_nats=np.full(N, np.nan),
        comfort_pct=np.full(N, np.nan),
        stance_xy=np.repeat(stance_xy[None], N, 0),
        stance_heading=np.full(N, heading),
        part_value=s_k.astype(np.float64),
        axis_point=c0,
        axis_dir=ax,
    )
    for k_ in ("roll_deg",):
        gp.pop(k_, None)
    gp_path = out / cid / ("replace" if reverse else "carry") / "grasp_path.npz"
    gp_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(gp_path, **gp)
    rep = dict(
        episode=str(E),
        cid=cid,
        base_path=str(path),
        grasp_path=str(gp_path),
        seed=seed,
        hold_estimate=hold_,
        comfort_seated=cf0,
        comfort_max_nats=round(cmax, 2),
        lid_pids=sorted(lid_ids),
        lid_centre=np.round(c0, 4).tolist(),
        lid_radius_m=round(r_lid, 4),
        lid_height_m=round(h_lid, 4),
        rim_z=round(z_rim, 4),
        container_base_z=round(z_base, 4),
        candidates=len(cands),
        carry=art2["carry"],
        frames=N,
        draws_refused=tally,
        first_refused=refused0,
    )
    (out / "carry_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return dict(
        status="ok",
        articulation_state=str(out / "articulation_state.carry.json"),
        grasp_path=str(gp_path),
        report=str(out / "carry_report.json"),
    )
