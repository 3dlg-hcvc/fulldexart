"""Stance planning for the grasp placement's seed selection: each scored hand at the stance a grasp there would get.

RingStances: per scored hand, the stance of the stance search for a grasp at that hand. Ring: N_AZ roots at the atlas
radius around the hand centre (the pivot), at the atlas root height; x1.25 then x1.5 when no root is clear. Clear: less
than STANCE_CLEAR_AREA_M2 of room / object / moving-part sweep surface inside the standing body (the atlas body's interior
on a VOXEL_M grid, the body facing the pivot), the shoulder -> part access and the chest -> wrist path clear of the room
(walls, other furniture; the object itself blocks only where the body stands), inside the room. Rank: the approach angle
(root - pivot vs the object's front, floor plane, to 0.1 deg), then the mean horizontal distance to the coarse parts.
Heading: facing the pivot.

The wrist term at that stance: the hand-comfort model's cost (the pose prior) above the best of 2000 orientations at the
same wrist position (the excess), averaged over the start state and the goal state -- the hand glued to the moving part and
carried rigidly to the episode's goal state, its cost above the same start reference -- and returned as the percentile
100 (1 - exp(-WRIST_EXCESS_W x term)), carrying every term (_Pct).

The placement's collision measure (validation_collision.measure with the same output, faster): surface_tree samples on the GPU
with the same seed-0 random stream and builds an unbalanced KD-tree (exact nearest answers), clip_to_box is vectorised over
faces with the same float64 operations and output order, and measure caches repeated hands on full-content keys.
"""
import copy
import hashlib
import json
import time
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch

ACCESS_GAP_M = 0.04      # the shoulder -> part segment may pass no room geometry closer than this
ACCESS_NEAR_M = 0.12     # ... except within this of the part itself (frames, rims around the grasped part)
ARM_GAP_M = 0.04         # the chest -> wrist segment may pass no room geometry closer than this
ARM_NEAR_M = 0.10        # ... except within this of the wrist (where the hand meets the part)
SHOULDER_M = 0.45        # pelvis -> shoulder height, for the access test
N_AZ = 16                # ring roots, as the stance atlas
STANCE_CLEAR_AREA_M2 = 0.10           # the stance search's clear-area limit
AREA_DENSITY = 2500.                  # surface samples per m^2 for the area test (1 per 4 cm^2)
VOXEL_M = 0.02                        # the body-interior grid; nearest-voxel lookup
RING_MULTIPLIERS = (1.0, 1.25, 1.5)   # the atlas radius (full arm length), then the stance search's clear-radius multipliers
WRIST_EXCESS_W = 0.78                 # the wrist term's weight (nats -> the seat energy's surprisal scale)
COARSE_PID_LIMIT = 10000              # the stance search: pids >= 10000 are fine sub-meshes of the coarse parts


def _surface(v, f, n, rng):
    v, f = np.asarray(v, float), np.asarray(f, np.int64)
    if not len(f):
        return np.zeros((0, 3))
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    if area.sum() <= 0:
        return v
    idx = rng.choice(len(f), int(n), p=area / area.sum())
    uv = rng.random((int(n), 2))
    flip = uv.sum(1) > 1
    uv[flip] = 1 - uv[flip]
    t = tri[idx]
    return np.concatenate([t[:, 0] + uv[:, :1] * (t[:, 1] - t[:, 0]) + uv[:, 1:] * (t[:, 2] - t[:, 0]), v])


class _Pct(float):
    """A percentile carrying the excess terms (placement.wrist_fields copies them onto rows)."""
    def __new__(cls, value, **raw):
        o = float.__new__(cls, value)
        o.__dict__.update(raw)
        return o


class RingStances:
    """Per scored hand, the stance search's stance for a grasp at that hand (see the module docstring)."""

    def __init__(self, ep_dir: Path, device):
        """ep_dir: the episode folder (a closed twin: its original's stance and body); device: the comfort model's."""
        from fulldexart.scene.episode_scene import EpisodeScene
        from fulldexart.scene import hand_comfort_gate as HCG
        from fulldexart.scene import episode_object as EO
        from fulldexart.scene import moving_part_barrier as MPB
        from fulldexart.scene.scene_environment_collision import load_environment_geometry
        from fulldexart.priors.models.motion_api import heading_tilt_torch
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation as Rot
        self.torch, self.Rot, self.heading_tilt = torch, Rot, heading_tilt_torch
        cpf = Path(ep_dir) / 'stage3' / 'closed_plan.json'        # a closed-state twin: its original's stance and body
        if cpf.exists():
            ep_dir = Path(ep_dir).parent / json.loads(cpf.read_text(encoding='utf-8'))['original']
        self.scene = scene = EpisodeScene(ep_dir)
        self.S, self.case = S, case = scene.S, scene.case
        seeds = scene.atlas['seeds']
        tr = np.asarray([s['root_yup_m'] for s in seeds], float)
        pel = np.asarray([np.asarray(scene.body_joints[int(s['index'])], float).reshape(-1, 3)[0] for s in seeds], float)
        self.j0 = np.median(pel - tr, axis=0)
        self.root_y = float(tr[0, 1])
        self.radius = float(seeds[0]['radius_m']) / float(seeds[0].get('radius_multiplier') or 1.0)
        self.bounds = (seeds[0].get('scene_bounds') or {}).get('bounds_world_xy_m')
        rng = np.random.default_rng(0)
        self.floor = floor = float(np.min(np.asarray(scene.body_vertices)[..., 1]))
        allv = np.concatenate([np.asarray(v, float) for v, _f in scene.parts.values()])
        reach = self.radius * max(RING_MULTIPLIERS) + 0.8
        lo, hi = allv.min(0) - reach, allv.max(0) + reach
        lo[1], hi[1] = floor - 0.05, floor + 2.0
        V, F = load_environment_geometry(scene.episode, (lo, hi), floor_exclude_m=0.0)[:2]
        room = _surface(V, F, 150000, rng)
        parts = {pid: _surface(v, f, 6000, rng) for pid, (v, f) in scene.parts.items()}
        sweep = []
        self.goal_T = None
        try:
            d = MPB.articulated_part_samples(case, 6)
            sweep = [_surface(sv, d['faces'], 4000, rng) for sv in d['sampled_vertices']]
            self.goal_T = np.asarray(d['relative_transforms'][-1], float)          # start -> goal, solver frame
            self.goal_part = (np.asarray(d['sampled_vertices'][-1], float), np.asarray(d['faces'], np.int64))
            self.travel = (float(d['sampled_values'][0]), float(d['sampled_values'][-1]))
            pv = scene.parts.get(scene.actuated)
            if pv is not None and len(pv[0]):              # frame check: the grasped part moved by goal_T lies in the goal sweep
                mv = np.asarray(pv[0], float) @ self.goal_T[:3, :3].T + self.goal_T[:3, 3]
                g_lo, g_hi = self.goal_part[0].min(0), self.goal_part[0].max(0)
                self.frame_check_m = float(max(np.maximum(g_lo - mv.min(0), 0.).max(), np.maximum(mv.max(0) - g_hi, 0.).max()))
                if True:
                    print(f'   stance planning goal state: travel {self.travel[0]:.3f} -> {self.travel[1]:.3f}; grasped part moved by the goal '
                          f'transform sticks out of the goal geometry by {self.frame_check_m * 1000:.1f} mm', flush=True)
        except Exception as exc:  # noqa: BLE001
            print('   stance planning: no part sweep:', type(exc).__name__, str(exc)[:100], flush=True)
        self._init_area_test(scene, V, F, sweep, floor, rng)
        self.static_tree = cKDTree(room)                               # access: the room only
        part = scene.parts.get(scene.actuated)
        self.part_v = np.asarray(part[0], float) if part is not None and len(part[0]) else allv[:1]
        self.part_tree = cKDTree(self.part_v)
        self.arm_tree = cKDTree(room[room[:, 1] > floor + 0.05])        # the arm path: the room only; never the floor
        # rank_stances' inputs: the object's recorded front on the floor plane, each coarse part's planar points
        f = np.asarray(S._vector_to_solver(case, np.asarray(EO.object_front(ep_dir)['front_zup'], float)), float).reshape(-1)
        self.front = f[[0, 2]] / np.linalg.norm(f[[0, 2]])
        self.square_yaw = float(np.arctan2(-self.front[0], -self.front[1]))
        self.planar = [cKDTree(p[:, [0, 2]]) for pid, p in parts.items() if int(pid) < COARSE_PID_LIMIT and len(p)]
        self.hc = HCG.HandComfort(ep_dir, 'cpu')
        to_world = lambda p: np.asarray(S._from_solver(case, np.asarray(p, float).reshape(-1, 3)))  # noqa: E731
        self._world = to_world
        origin = to_world(np.zeros(3))[0]
        self.rot_sw = np.stack([to_world(e)[0] - origin for e in np.eye(3)], 1)
        self.RR = torch.tensor(Rot.random(2000, random_state=0).as_matrix(), dtype=torch.float32)
        self.hdev = device
        self.hc.model.to(self.hdev)
        self.ctx_d = self.hc.ctx.to(self.hdev)
        self.RR = self.RR.to(self.hdev)
        from fulldexart.priors.models.fastgraph import Graphed

        self._scores = {side: Graphed(partial(self.hc.model.score, side=side, planted=True),
                                      'placement wrist ' + side) for side in ('left', 'right')}
        self._best = {}
        self.stats = dict(calls=0, stance_s=0., excess_s=0., best_evals=0)      # where the scorer's time goes (logging)

    @staticmethod
    def _seg_clear(a, b, tree, near, gap):
        n = max(2, int(np.linalg.norm(b - a) / 0.02))
        seg = a[None] + np.linspace(0., 1., n)[:, None] * (b - a)[None]
        seg = seg[np.linalg.norm(seg - b, axis=1) > near]
        return not len(seg) or bool((tree.query(seg)[0] > gap).all())

    def _init_area_test(self, scene, V, F, sweep, floor, rng):
        """Surface samples at AREA_DENSITY (room above the 5 cm floor band, the object's coarse parts, the moving part's
        sweep states) and the atlas body's outline per height slice in its own frame (+Z forward)."""
        from scipy.spatial import cKDTree

        def area_samples(v, f):
            v, f = np.asarray(v, float), np.asarray(f, np.int64)
            if not len(f):
                return np.zeros((0, 3))
            tri = v[f]
            keep = tri[..., 1].max(1) > floor + 0.05
            tri = tri[keep]
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
            n = int(area.sum() * AREA_DENSITY)
            if n <= 0:
                return np.zeros((0, 3))
            idx = rng.choice(len(tri), n, p=area / area.sum())
            uv = rng.random((n, 2))
            flip = uv.sum(1) > 1
            uv[flip] = 1 - uv[flip]
            t = tri[idx]
            pts = t[:, 0] + uv[:, :1] * (t[:, 1] - t[:, 0]) + uv[:, 1:] * (t[:, 2] - t[:, 0])
            return pts[pts[:, 1] > floor + 0.05]
        chunks = [area_samples(V, F)] + [area_samples(v, f) for pid, (v, f) in scene.parts.items() if int(pid) < COARSE_PID_LIMIT]
        from fulldexart.scene import moving_part_barrier as MPB
        try:
            d = MPB.articulated_part_samples(self.case, 6)
            chunks += [area_samples(sv, d['faces']) for sv in d['sampled_vertices']]
        except Exception:  # noqa: BLE001
            pass
        A = np.concatenate([c for c in chunks if len(c)])
        self.area_pts, self.area_tree = A, cKDTree(A[:, [0, 2]])
        s0 = scene.atlas['seeds'][0]
        bv = np.asarray(scene.body_vertices[int(s0['index'])], float).reshape(-1, 3)
        root0 = np.asarray(s0['root_yup_m'], float)
        yaw0 = float(np.asarray(s0['global_orient_axis_angle'], float)[1])
        c, s_ = np.cos(yaw0), np.sin(yaw0)
        d0 = bv - root0
        bx, bz = c * d0[:, 0] - s_ * d0[:, 2], s_ * d0[:, 0] + c * d0[:, 2]      # R_y(yaw0)^T: world -> body frame
        hb = bv[:, 1] - floor
        # the body's interior as a voxel grid in its own frame (x lateral, h above the floor, z forward): production's
        # ray-parity containment (the SMPL-X surface is closed but for the eye sockets), evaluated once per episode
        import trimesh
        body = trimesh.Trimesh(np.stack([bx, hb, bz], 1), np.asarray(scene.body_faces, np.int64), process=False)
        lo_b, hi_b = body.bounds[0] - 0.02, body.bounds[1] + 0.02
        n_v = np.ceil((hi_b - lo_b) / VOXEL_M).astype(int) + 1
        g = np.stack(np.meshgrid(*[lo_b[a] + VOXEL_M * np.arange(n_v[a]) for a in range(3)], indexing='ij'), -1).reshape(-1, 3)
        self.vox = body.contains(g).reshape(tuple(n_v))
        self.vox_lo = lo_b
        self.body_r = float(np.max(np.hypot(bx, bz))) + 0.02

    def area_inside(self, roots, pivot):
        """Surface area (m^2) inside the standing body at each root, the body facing the pivot. Vectorised over the roots
        per 2 cm x 3 deg cell the first root computed stands for the cell."""
        roots = np.asarray(roots, float)
        out = np.zeros(len(roots))
        cache = self.__dict__.setdefault('_area_cache', {})
        yaws = np.arctan2(pivot[0] - roots[:, 0], pivot[2] - roots[:, 2])
        keys = [(int(round(r[0] / 0.02)), int(round(r[2] / 0.02)), int(round(y / 0.05))) for r, y in zip(roots, yaws)]
        first = {}
        for i, k in enumerate(keys):
            if k not in cache and k not in first:
                first[k] = i
        unseen = list(first.values())
        if unseen:
            lists = self.area_tree.query_ball_point(roots[unseen][:, [0, 2]], self.body_r, return_sorted=False)
            owner = np.repeat(np.arange(len(unseen)), [len(l) for l in lists])
            idx = np.concatenate([np.asarray(l, np.int64) for l in lists])
            counts = np.zeros(len(unseen))
            if len(idx):
                q = self.area_pts[idx]
                r = roots[unseen][owner]
                y = yaws[unseen]
                c, s_ = np.cos(y)[owner], np.sin(y)[owner]
                d = q - r
                x, z = c * d[:, 0] - s_ * d[:, 2], s_ * d[:, 0] + c * d[:, 2]
                h = q[:, 1] - self.floor
                ijk = np.round((np.stack([x, h, z], 1) - self.vox_lo) / VOXEL_M).astype(int)
                okb = np.all((ijk >= 0) & (ijk < np.asarray(self.vox.shape)), axis=1)
                inside = np.zeros(len(q), bool)
                inside[okb] = self.vox[ijk[okb, 0], ijk[okb, 1], ijk[okb, 2]]
                counts = np.bincount(owner, weights=inside.astype(float), minlength=len(unseen))
            for j, i in enumerate(unseen):
                cache[keys[i]] = counts[j] / AREA_DENSITY
        for i, k in enumerate(keys):
            out[i] = cache[k]
        return out

    @staticmethod
    def _seg_clear_many(A, B, tree, near, gap):
        """Per segment A[i] -> B[i] sampled every 2 cm: clear of `tree` by `gap` except within `near` of B[i]; one tree query."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        n = np.maximum(2, (np.linalg.norm(B - A, axis=1) / 0.02).astype(int))
        if not len(A):
            return np.ones(0, bool)
        # Construct the same inclusive linspaces for every segment at once.
        owner = np.repeat(np.arange(len(n)), n)
        step = np.arange(len(owner)) - np.repeat(n.cumsum() - n, n)
        t = step * (1. / (n[owner] - 1))
        t[step == n[owner] - 1] = 1.
        pts = A[owner] + t[:, None] * (B - A)[owner]
        keep = np.linalg.norm(pts - B[owner], axis=1) > near
        # cKDTree's distance bound is exclusive. Include exact gap ties.
        dist = tree.query(pts[keep], distance_upper_bound=np.nextafter(gap, np.inf))[0]
        bad = owner[keep][dist <= gap]
        return np.bincount(bad, minlength=len(A)) == 0

    def clear(self, roots, wrist, pivot):
        pelvis = roots + self.j0
        ok = np.ones(len(roots), bool)
        self._last_area = self.area_inside(roots, pivot)
        ok &= self._last_area < STANCE_CLEAR_AREA_M2
        if self.bounds:
            w, b = self._world(pelvis), self.bounds
            ok &= (w[:, 0] >= b['min_x']) & (w[:, 0] <= b['max_x']) & (w[:, 1] >= b['min_y']) & (w[:, 1] <= b['max_y'])
        idx = np.nonzero(ok)[0]
        if len(idx):
            sh = pelvis[idx] + np.array([0., SHOULDER_M, 0.])
            tgt = self.part_v[self.part_tree.query(sh)[1]]
            ok[idx] = (self._seg_clear_many(sh, tgt, self.static_tree, ACCESS_NEAR_M, ACCESS_GAP_M)
                       & self._seg_clear_many(sh, np.repeat(np.asarray(wrist, float)[None], len(idx), 0), self.arm_tree,
                                              ARM_NEAR_M, ARM_GAP_M))
        return ok

    def stance(self, joints_zup, side):
        """The stance for this hand: root, yaw (facing the pivot), approach angle, mean part distance, ring multiplier,
        whether any ring root was clear."""
        Jz = np.asarray(joints_zup, float).reshape(-1, 3)
        pivot = np.asarray(self.S._to_solver(self.case, Jz.mean(0)[None]), float)[0]
        pos, _rot = self.hc.wrist(Jz, side)
        wrist = np.asarray(self.S._to_solver(self.case, np.asarray(pos, float)[None]), float)[0]
        th = 2 * np.pi * np.arange(N_AZ) / N_AZ
        tried = None
        for m in RING_MULTIPLIERS:
            r = self.radius * m
            roots = np.stack([pivot[0] + r * np.sin(th), np.full(N_AZ, self.root_y), pivot[2] + r * np.cos(th)], 1)
            ok = self.clear(roots, wrist, pivot)
            if tried is None:
                tried = (roots, ok, m)
            if ok.any():
                tried = (roots, ok, m)
                break
        roots, ok, m = tried                                # none clear anywhere: the first ring
        d = roots[:, [0, 2]] - pivot[[0, 2]]
        app = np.degrees(np.arccos(np.clip(d @ self.front / np.maximum(np.linalg.norm(d, axis=1), 1e-9), -1., 1.)))
        mpd = np.mean([t.query(roots[:, [0, 2]])[0] for t in self.planar], axis=0) if self.planar else np.zeros(len(roots))
        cand = np.nonzero(ok)[0] if ok.any() else np.arange(len(roots))
        j = int(min(cand, key=lambda i: (round(float(app[i]), 1), float(mpd[i]), int(i))))
        root = roots[j]
        yaw = float(np.arctan2(pivot[0] - root[0], pivot[2] - root[2]))
        return dict(root=root, yaw=yaw, approach_deg=float(app[j]), mean_part_m=float(mpd[j]), multiplier=m, clear=bool(ok.any()),
                    n_clear=int(ok.sum()), azimuth=j, id=f'ring{m:g}_{j:02d}', pivot=pivot, wrist=wrist)

    def frame(self, root, yaw):
        """(pelvis xy, heading) in the z-up world of the body standing at root facing yaw (hand_comfort_gate.stance_frame)."""
        pel = self._world((np.asarray(root, float) + self.j0)[None])[0]
        go = (self.Rot.from_matrix(self.rot_sw) * self.Rot.from_rotvec(np.array([0., yaw, 0.]))).as_rotvec()
        head, _ = self.heading_tilt(self.torch.tensor(go[None], dtype=self.torch.float32))
        return pel[:2], float(head.reshape(-1)[0])

    def excess_at(self, joints_zup, side, root, yaw):
        """(comfort cost, best of the 2000 orientations at the same wrist position, excess) in nats, body at (root, yaw)."""
        return self.excess_many([joints_zup], side, root, yaw)[0]

    def excess_many(self, joints_list, side, root, yaw):
        """excess_at for several hands against one stance: their own orientations and the 2000 orientations at every wrist
        position not seen before, in ONE batch on self.hdev (the same per-sample computation as one call per hand)."""
        torch = self.torch
        dev = self.hdev
        xy, head = self.frame(root, yaw)
        wr = [self.hc.wrist(np.asarray(J, float).reshape(-1, 3), side) for J in joints_list]
        m = len(wr)
        P = torch.tensor(np.asarray([w[0] for w in wr], np.float32), device=dev)
        Rm = torch.tensor(np.asarray([w[1] for w in wr], np.float32), device=dev)
        rk = tuple(np.round(np.asarray(root, float) * 1000.).astype(int).tolist())
        keys = [(side, tuple(np.round(np.asarray(w[0], float) * 1000.).astype(int).tolist()), rk, round(yaw, 4)) for w in wr]
        need = []
        for i, k in enumerate(keys):
            if k not in self._best and keys.index(k) == i:
                need.append(i)
        n = len(self.RR)
        with torch.no_grad():
            Pb = torch.cat([P] + [P[i:i + 1].expand(n, -1) for i in need])
            Rb = torch.cat([Rm] + [self.RR for _ in need])
            B = len(Pb)
            cb = self._scores[side](Pb, Rb, torch.tensor(np.asarray(xy, np.float32)[None], device=dev).expand(B, -1),
                                     torch.full((B,), float(head), device=dev), self.ctx_d.expand(B, -1))
            cb = cb.float().cpu().numpy()
        for j, i in enumerate(need):
            self._best[keys[i]] = float(cb[m + j * n:m + (j + 1) * n].min())
            self.stats['best_evals'] += 1
        out = []
        for i in range(m):
            c = float(cb[i])
            best = min(self._best[keys[i]], c)
            out.append((c, best, max(0., c - best)))
        return out

    def goal_joints(self, joints_zup):
        """The hand glued to the moving part, carried rigidly to the episode's goal state (world z-up joints)."""
        Jz = np.asarray(joints_zup, float).reshape(-1, 3)
        Jy = np.asarray(self.S._to_solver(self.case, Jz), float)
        return np.asarray(self.S._from_solver(self.case, Jy @ self.goal_T[:3, :3].T + self.goal_T[:3, 3]), float)

    def score(self, joints_zup, side):
        """The placement's comfort percentile: 100 (1 - exp(-W x term)) at this hand's own stance (see the module docstring)."""
        import math
        t0 = time.perf_counter()
        st = self.stance(joints_zup, side)
        t1 = time.perf_counter()
        if self.goal_T is not None:
            (c, best, ex), (cg, bg, exg) = self.excess_many([joints_zup, self.goal_joints(joints_zup)], side, st['root'], st['yaw'])
            s_goal = max(0., cg - best)                  # the goal pose's cost above the start position's best
            tot = 0.5 * (ex + s_goal)
        else:
            c, best, ex = self.excess_at(joints_zup, side, st['root'], st['yaw'])
            cg = exg = None
            tot = ex
        self.stats['calls'] += 1
        self.stats['stance_s'] += t1 - t0
        self.stats['excess_s'] += time.perf_counter() - t1
        return _Pct(100. * (1. - math.exp(-WRIST_EXCESS_W * tot)), cost_nats=c, best_nats=best, excess_nats=tot, w=WRIST_EXCESS_W,
                    excess_start=ex, excess_goal=exg, cost_goal=cg,
                    goal_rel=(s_goal if self.goal_T is not None else None),          # every term kept apart
                    stance=dict(id=st['id'], approach_deg=round(st['approach_deg'], 2), clear=st['clear'], n_clear=st['n_clear'],
                                multiplier=st['multiplier'], root=[round(float(v), 4) for v in st['root']],
                                yaw=round(st['yaw'], 4)))


@lru_cache(maxsize=2)
def _surface_draws(device, capacity):
    """All sample counts consume prefixes of the same seed-0 stream."""
    return torch.as_tensor(np.random.default_rng(0).random(3 * capacity), device=device)


def _sample_surface_gpu(mesh, count, device):
    """Match trimesh.sample.sample_surface(mesh, count, seed=0) in float64."""
    V = torch.as_tensor(np.asarray(mesh.vertices, float), device=device)
    draws = _surface_draws(V.device, max(count, 600000))
    r1 = draws[:count]
    r2 = draws[count:3 * count].reshape(count, 2, 1)
    r2 = torch.where(r2.sum(dim=1, keepdim=True) > 1., 1. - r2, r2)
    F = torch.as_tensor(np.asarray(mesh.faces, np.int64), device=device)
    wc = torch.as_tensor(np.cumsum(mesh.area_faces), device=device)
    fi = torch.searchsorted(wc, r1 * wc[-1])
    o = V[F[:, 0]]
    vec = V[F[:, 1:]] - o[:, None, :]
    return (vec[fi] * r2).sum(dim=1) + o[fi]


def _surface_count(mesh, spacing=0.0004):
    return int(np.clip(mesh.area / spacing ** 2, 5000, 600000))


def surface_tree(mesh, device, spacing=0.0004):
    """validation_collision.surface_tree with a tree that is cheaper to build AND to query -- unbalanced, non-compact nodes, 32-point
    leaves; a KD-tree's nearest-neighbour answer is exact whatever its shape. The samples come from the GPU on a CUDA
    device (_sample_surface_gpu), from trimesh otherwise."""
    import trimesh
    from scipy.spatial import cKDTree
    n = _surface_count(mesh, spacing)
    if str(device).startswith('cuda'):
        P = _sample_surface_gpu(mesh, n, device).cpu().numpy()
    else:
        P, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    return cKDTree(np.concatenate([P, mesh.vertices]), balanced_tree=False, compact_nodes=False, leafsize=32)


def clip_to_box(V, F, lo, hi):
    """validation_collision.clip_to_box vectorised over faces: the same Sutherland-Hodgman clip against the box's six planes, the
    same float64 operations per edge, the same output order."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    T0 = V[F]
    lower, upper = T0.min(1), T0.max(1)
    inside = np.all((lower >= lo) & (upper <= hi), axis=1)
    whole = T0[inside]
    C = T0[~inside & np.all((upper >= lo) & (lower <= hi), axis=1)]
    m = len(C)
    T = whole
    if m:
        poly = C
        cnt = np.full(m, 3, np.int64)
        for ax in range(3):
            for sgn, lim in ((1., lo[ax]), (-1., hi[ax])):
                valid = np.arange(poly.shape[1]) < cnt[:, None]
                da = sgn * (poly[..., ax] - lim)
                keep = valid & (da >= 0)
                if np.array_equal(valid, keep):
                    continue
                # Only intersect edges that cross the plane. Scatter retained
                # endpoints and crossings in their original traversal order.
                nxt = (np.arange(poly.shape[1]) + 1) % np.maximum(cnt, 1)[:, None]
                cross = valid & (keep != keep[np.arange(m)[:, None], nxt])
                offsets = (keep.astype(int) + cross).cumsum(1)
                cnt = offsets[:, -1]
                width = cnt.max()
                if not width:
                    break
                clipped = np.zeros((m, width, 3))
                r, k = np.nonzero(keep)
                clipped[r, offsets[r, k] - 1 - cross[r, k]] = poly[r, k]
                r, k = np.nonzero(cross)
                l = nxt[r, k]
                a, b = poly[r, k], poly[r, l]
                ratio = da[r, k] / (da[r, k] - da[r, l])
                clipped[r, offsets[r, k] - 1] = a + (b - a) * ratio[:, None]
                poly = clipped
        nf = np.maximum(cnt - 2, 0)
        if nf.sum():
            rows = np.repeat(np.arange(m), nf)
            ks = np.concatenate([np.arange(1, c - 1) for c in cnt if c > 2])
            fan = np.stack([poly[rows, 0], poly[rows, ks], poly[rows, ks + 1]], axis=1)
            T = np.concatenate([whole, fan])
    if not len(T):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    T = np.asarray(T, float)
    return T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3)


def measure(hand_V, hand_F, obj_V, obj_F, part=None, spacing=0.0008, part_tol=0.001, device='cpu', part_tree=None):
    """validation_collision.measure (the hand-first collision measures) with the same output; a hand measured again against the
    same object, part (and registered rigid group) and options returns the stored answer (full-content keys)."""
    from fulldexart.grasp_synthesis import validation_collision as BC

    def fp(a):
        a = np.ascontiguousarray(np.asarray(a))
        return hashlib.sha1(a.data).hexdigest() + str(a.shape) + a.dtype.str
    grp_on = None
    if part is not None:                                # the registered rigid group changes measure's answer for that part
        _g = BC._GROUPS.get(id(part))
        grp_on = _g is not None and _g[0] is part
    ck = (fp(np.asarray(hand_V, float)), fp(hand_F), fp(obj_V), fp(obj_F),
          (fp(part.vertices), fp(part.faces), grp_on) if part is not None else None, part_tree is not None, str(device), spacing,
          part_tol)
    if ck in _MEASURED:
        return copy.deepcopy(_MEASURED[ck])
    out = _measure(hand_V, hand_F, obj_V, obj_F, part, spacing, part_tol, device, part_tree)
    if len(_MEASURED) > 4000:
        _MEASURED.clear()
    _MEASURED[ck] = copy.deepcopy(out)
    return out


_MEASURED = {}


def _max_depth(tree, points):
    """Exact maximum distance to the sampled hand, in mm."""
    if len(points) < 512:
        return float(tree.query(points)[0].max()) * 1000
    # Any returned sample gives an upper bound on the true nearest distance.
    # Resolve the largest bounds first, stopping only when no remaining
    # point can increase the maximum. Approximate distances never enter scores.
    upper = tree.query(points, eps=9.)[0]
    order = np.argsort(-upper)
    best = 0.
    for i in range(0, len(order), 32):
        if upper[order[i]] <= best:
            break
        best = max(best, float(tree.query(points[order[i:i + 32]])[0].max()))
    return best * 1000


def _hand_depths(hand, points, is_part, device):
    groups = (points[is_part], points[~is_part])
    if str(device).startswith('cuda'):
        from fulldexart.grasp_synthesis.hand_depth import maximum_depths
        n = _surface_count(hand)
        samples = _sample_surface_gpu(hand, n, device)
        vertices = torch.as_tensor(np.asarray(hand.vertices), dtype=samples.dtype, device=device)
        depths = maximum_depths(torch.cat([samples, vertices]), groups)
        if depths is not None:
            return depths
    tree = surface_tree(hand, device)
    return [_max_depth(tree, p) if len(p) else 0. for p in groups]


def _measure(hand_V, hand_F, obj_V, obj_F, part, spacing, part_tol, device, part_tree):
    import trimesh
    from fulldexart.grasp_synthesis import validation_collision as BC
    from fulldexart.grasp_synthesis.validation_geometry import gwn
    grp = BC._GROUPS.get(id(part)) if part is not None else None
    if grp is not None and grp[0] is not part:
        grp = None
    hand_V = np.asarray(hand_V, float)
    Fn = BC.object_near(np.asarray(obj_V, float), np.asarray(obj_F, np.int64), hand_V)
    out = dict(in_part_mm=0., in_other_mm=0., in_part_n=0, in_other_n=0, cuts_part=0, cuts_other=0, near_faces=int(len(Fn)))
    if not len(Fn):
        return out
    lo, hi = hand_V.min(0) - 0.002, hand_V.max(0) + 0.002
    Vd, Fd = clip_to_box(obj_V, Fn, lo, hi)
    if not len(Fd):
        return out
    obj = trimesh.Trimesh(Vd, Fd, process=False)
    area = float(obj.area)
    n = int(np.clip(area / spacing ** 2, 2000, 400000))
    if str(device).startswith('cuda'):
        S = _sample_surface_gpu(obj, n, device).cpu().numpy()
    else:
        S, _ = trimesh.sample.sample_surface(obj, n, seed=0)
    S = np.concatenate([S, obj.vertices[np.unique(Fd)]])
    S = S[np.all((S >= lo) & (S <= hi), axis=1)]
    Vc, Fc = BC.cap_hand(hand_V, hand_F)
    if grp is None and part is not None and part_tree is None:
        part_tree = surface_tree(part, device)
    if len(S):
        w = gwn(S, Vc, Fc, device=device)
        ins = w > 0.5
        if ins.any():
            hand = trimesh.Trimesh(Vc, Fc, process=False)
            inside = S[ins]
            # Only penetrating points contribute to either depth or count.
            if grp is not None:
                ip = BC._on_group(grp, inside, part_tol)
            elif part_tree is not None:
                ip = part_tree.query(inside, distance_upper_bound=part_tol * 1.01)[0] <= part_tol
            else:
                ip = np.zeros(len(inside), bool)
            part_depth, other_depth = _hand_depths(hand, inside, ip, device)
            if ip.any():
                out.update(in_part_mm=round(part_depth, 2), in_part_n=int(ip.sum()))
            if (~ip).any():
                out.update(in_other_mm=round(other_depth, 2), in_other_n=int((~ip).sum()))
            out['inside_points'] = inside
            out['inside_is_part'] = ip
    E = np.unique(np.sort(np.concatenate([hand_F[:, [0, 1]], hand_F[:, [1, 2]], hand_F[:, [2, 0]]]), axis=1), axis=0)
    a, b = hand_V[E[:, 0]], hand_V[E[:, 1]]
    d = b - a; L = np.linalg.norm(d, axis=1); d = d / np.maximum(L, 1e-12)[:, None]
    try:
        loc, ray, tri = obj.ray.intersects_location(a, d, multiple_hits=True)
        hit = np.linalg.norm(loc - a[ray], axis=1) <= L[ray]
        ray, loc = ray[hit], loc[hit]
        if len(ray):
            on_part = (BC._on_group(grp, loc, part_tol) if grp is not None else
                       (part_tree.query(loc, distance_upper_bound=part_tol * 1.01)[0] <= part_tol) if part_tree is not None else np.zeros(len(ray), bool))
            out['cuts_part'] = int(len(np.unique(ray[on_part])))
            out['cuts_other'] = int(len(np.unique(ray[~on_part])))
    except Exception as exc:  # noqa: BLE001
        out['cuts_error'] = f'{type(exc).__name__}: {str(exc)[:80]}'
    return out
