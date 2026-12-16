"""Walk-in path on the room's free floor: start and path keep a body's width from every surface above the floor."""

from __future__ import annotations
import heapq
import math
import numpy as np


def occupancy_points(e, center_xz: np.ndarray, half: float = 3.0) -> np.ndarray:
    import trimesh
    import fulldexart.scene.episode_object as EO
    import fulldexart.body_motion.solver_case as FS
    import fulldexart.body_motion.stance_atlas as SFG
    from fulldexart.scene.scene_environment_collision import load_environment_geometry

    lo = np.array([center_xz[0] - half, e.floor + 0.05, center_xz[1] - half])
    hi = np.array([center_xz[0] + half, e.floor + 1.7, center_xz[1] + half])
    pts = []

    def flat(v, f):
        (v, f) = (np.asarray(v, float), np.asarray(f, np.int64))
        if not len(f):
            return
        yr = v[f][:, :, 1]
        keep = (yr.max(1) >= e.floor + 0.05) & (yr.min(1) <= e.floor + 1.7)
        if not keep.any():
            return
        m = trimesh.Trimesh(v, f[keep], process=False)
        (p, _) = trimesh.sample.sample_surface(m, max(500, int(m.area * 2500)), seed=0)
        p = p[(p[:, 1] >= e.floor + 0.05) & (p[:, 1] <= e.floor + 1.7)]
        pts.append(p[:, [0, 2]])

    (vs, ts, _) = load_environment_geometry(e.E, (lo, hi))
    flat(vs, ts)
    if not hasattr(e, "_case"):
        (_, e._case, _) = FS._episode_case_bundle(e.E)
    for pid, (v, f) in EO.load_object(e.E / "stage3")["part_world"].items():
        if int(pid) >= 10000:
            continue
        flat(SFG._to_solver(e._case, np.asarray(v, float)), f)
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def plan(
    e,
    stance_xz,
    back_xz,
    walk_m: float = 1.5,
    cell: float = 0.05,
    half: float = 3.0,
    body_r: float = 0.25,
    near_r: float = 0.1,
    near_m: float = 0.45,
    start_clear: float = 0.35,
    end_tangent_m: float = 0.0,
    end_curve: str = "bezier",
    r_min: float = 1.0,
):
    from scipy import ndimage

    stance = np.asarray(stance_xz, float)
    back = np.asarray(back_xz, float) / (np.linalg.norm(back_xz) + 1e-09)
    P = occupancy_points(e, stance, half)
    n = int(round(2 * half / cell)) + 1
    origin = stance - half
    occ = np.zeros((n, n), bool)
    ij = np.floor((P - origin) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    occ[ij[ok, 0], ij[ok, 1]] = True
    clear = ndimage.distance_transform_edt(~occ) * cell
    to_cell = lambda p: tuple(np.clip(np.floor((np.asarray(p) - origin) / cell).astype(int), 0, n - 1))
    to_xz = lambda c: origin + (np.asarray(c, float) + 0.5) * cell
    g = to_cell(stance)
    (ii, jj) = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    near_goal = lambda c: np.hypot(c[0] - g[0], c[1] - g[1]) * cell <= near_m

    def passable(c):
        return clear[c] >= body_r or (near_goal(c) and clear[c] >= near_r)

    def passable_mask():
        return (clear >= body_r) | (np.hypot(ii - g[0], jj - g[1]) * cell <= near_m) & (clear >= near_r)

    goal_snapped = None
    if not passable(g):
        rr = np.hypot(ii - g[0], jj - g[1]) * cell
        okc = passable_mask() & (rr <= 0.6)
        if okc.any():
            goal_snapped = tuple((int(x) for x in np.unravel_index(np.argmin(np.where(okc, rr, np.inf)), rr.shape)))
            g = goal_snapped
    (lab, _) = ndimage.label(passable_mask(), structure=np.ones((3, 3), bool))
    reach = lab == lab[g] if lab[g] > 0 else np.zeros_like(occ)
    xz = origin + (np.stack([ii, jj], -1) + 0.5) * cell
    d = xz - stance
    r = np.linalg.norm(d, axis=-1)
    cosang = d @ back / np.maximum(r, 1e-09)
    cand = (clear >= start_clear) & (r >= float(r_min)) & (r <= 2.2) & reach
    if not cand.any():
        cand = (clear >= body_r + 0.05) & (r >= 0.8) & (r <= 2.5) & reach
    if not cand.any():
        cand = (clear >= body_r) & (r >= 0.6) & (r <= 2.5) & reach
    score = np.where(cand, (1 - cosang) * 2.0 + np.abs(r - walk_m) - 0.5 * np.minimum(clear, 0.8), np.inf)
    order = np.argsort(score, axis=None)

    def astar(s):
        openq = [(0.0, 0.0, s)]
        (came, cost) = ({s: None}, {s: 0.0})
        while openq:
            (_, c0, c) = heapq.heappop(openq)
            if c == g:
                path = [c]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                return path[::-1]
            if c0 > cost.get(c, np.inf):
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == dj == 0:
                        continue
                    nb = (c[0] + di, c[1] + dj)
                    if not (0 <= nb[0] < n and 0 <= nb[1] < n) or not passable(nb):
                        continue
                    step = math.hypot(di, dj) * cell * (1.0 + 0.05 / max(clear[nb], 0.05))
                    nc = c0 + step
                    if nc < cost.get(nb, np.inf):
                        cost[nb] = nc
                        came[nb] = c
                        heapq.heappush(openq, (nc + math.hypot(nb[0] - g[0], nb[1] - g[1]) * cell, nc, nb))
        return None

    (path_c, start_c, tries) = (None, None, 0)
    for flat_i in order[:400]:
        if not np.isfinite(score.flat[flat_i]):
            break
        tries += 1
        s = tuple(np.unravel_index(flat_i, score.shape))
        path_c = astar(s)
        if path_c is not None:
            start_c = s
            break
    if path_c is None:
        return (
            None,
            dict(
                ok=False,
                reason="no connected open floor 1-2.5 m from the stance",
                tries=tries,
                goal_clearance_m=round(float(clear[g]), 3),
                goal_snapped=goal_snapped is not None,
            ),
        )
    pts = np.array([to_xz(c) for c in path_c])
    pts[-1] = stance

    def line_ok(a, b):
        L = np.linalg.norm(b - a)
        for u in np.linspace(0, 1, max(2, int(L / (cell / 2)))):
            c = to_cell(a + u * (b - a))
            if not passable(c):
                return False
        return True

    sc = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and (not line_ok(pts[i], pts[j])):
            j -= 1
        sc.append(pts[j])
        i = j
    sc = np.array(sc)
    for _ in range(2):
        if len(sc) < 3:
            break
        q = [sc[0]]
        for a, b in zip(sc[:-1], sc[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(sc[-1])
        sc = np.array(q)
    tangent_info = None
    if end_curve == "hermite" and len(sc) >= 2:
        (p0_, p1_) = (sc[0], sc[-1])
        ch_ = p1_ - p0_
        L_ = float(np.linalg.norm(ch_))
        if L_ > 1e-06:
            us_ = np.linspace(0.0, 1.0, max(16, int(2 * L_ / cell)))[:, None]
            (h00, h10, h01, h11) = (
                2 * us_**3 - 3 * us_**2 + 1,
                us_**3 - 2 * us_**2 + us_,
                -2 * us_**3 + 3 * us_**2,
                us_**3 - us_**2,
            )
            q_ = h00 * p0_ + h10 * ch_ + h01 * p1_ + h11 * (-back * L_)
            if all((passable(to_cell(p_)) for p_ in q_[1:-1])):
                keep_ = np.linspace(0, len(q_) - 1, max(4, int(L_ / 0.05) + 1)).round().astype(int)
                sc = q_[np.unique(keep_)]
                tangent_info = dict(
                    curve="hermite", turn_deg=round(float(np.degrees(np.arccos(np.clip(-back @ ch_ / L_, -1, 1)))), 1)
                )
    if tangent_info is None and end_tangent_m > 0 and (len(sc) >= 2):
        (a_, b_) = (sc[-2], sc[-1])
        seg_ = float(np.linalg.norm(b_ - a_))
        for frac_ in (1.0, 0.6, 0.35):
            k_ = min(end_tangent_m * frac_, 0.6 * seg_)
            c_ = b_ + back * k_
            us_ = np.linspace(0.0, 1.0, max(8, int(seg_ / (cell / 2))))
            q_ = ((1 - us_) ** 2)[:, None] * a_ + (2 * us_ * (1 - us_))[:, None] * c_ + (us_**2)[:, None] * b_
            if all((passable(to_cell(p_)) for p_ in q_[1:-1])):
                keep_ = np.linspace(0, len(q_) - 1, max(4, int(seg_ / 0.05) + 1)).round().astype(int)
                sc = np.concatenate([sc[:-2], q_[np.unique(keep_)]])
                tan_in = b_ - a_
                tangent_info = dict(
                    control_m=round(float(k_), 3),
                    turn_left_deg=round(
                        float(
                            np.degrees(np.arccos(np.clip(-back @ tan_in / max(np.linalg.norm(tan_in), 1e-09), -1, 1)))
                        ),
                        1,
                    ),
                )
                break
        if tangent_info is None:
            tangent_info = dict(control_m=0.0, blocked=True)
    length = float(np.sum(np.linalg.norm(np.diff(sc, axis=0), axis=1)))
    info = dict(
        ok=True,
        end_tangent=tangent_info,
        goal_snapped=goal_snapped is not None,
        start_xz=sc[0].round(3).tolist(),
        start_clearance_m=round(float(clear[start_c]), 3),
        start_from_back_deg=round(float(np.degrees(np.arccos(np.clip(cosang[start_c], -1, 1)))), 1),
        path_m=round(length, 3),
        straight_m=round(float(np.linalg.norm(sc[-1] - sc[0])), 3),
        waypoints=int(len(sc)),
        min_clearance_m=round(float(min((clear[to_cell(p)] for p in sc[:-1]))), 3),
        tries=tries,
    )
    return (sc, info)
