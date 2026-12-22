"""Chord terms by fingertip reach: the essentials of an opposition chord of the articulation-aware grasp affordance field.

A chord is an opposition across the part. Its essentials, each a margin in [0 good, 1 violated]:
  cone     both contact normals inside the friction cone of the squeeze (the surface's smooth normal at the exit)
  span     the chord fits the hand's opening
  room     a fingertip can touch each end: the largest ball, flood-filled from outside the closed asset, that touches the
           contact (8 mm: a whole pad, room 0; 2.5 mm: nothing usable, room 1), checked against the mesh itself as well as
           the voxel grids. Graded, because a pad gives: a knob's short fin is gripped although a whole pad does not fit
           beside it
  through  the squeeze goes through the object: the ray enters material at the start and every air gap it crosses is one
           no pad can get into (an enclosed hollow, a narrow slot)
  edge     (hand=True) the squeeze lies within the thumb's reach past the web of a free edge (edge_terms): a lid or a seat
           is squeezed at its rim, a bar or a knob round its own section, never in the middle of a plate
The partner is where the ray comes back out into air a pad can reach (across enclosed hollows, not into them). A chord is
usable unless one essential is violated, and as good as its weakest one (gate = 1 - max); the task physics and the pads'
support rank the usable chords: quality = gate x physics x support. Physics is the part-relative task wrench of an
articulated part (wrench_physics 'c') or, for a part lifted free, the grip it takes to hold it against gravity
(hold_scores). Usability never depends on physics or support.

With hand=True the fingertip is on a hand: room only counts air a fingertip reaches from where the hand fits (a finger's
length through air a finger fits, then a tip's squeeze into narrower air; Reach); with arm=True the hand is on a forearm.
"""
import numpy as np
from scipy import ndimage

R_PAD = 0.008                     # a whole fingertip pad (ball radius): full room
R_MIN = 0.0025                    # room is violated where not even this fits
RADII = (0.003, 0.0035, 0.004, 0.0045, 0.005, 0.006, 0.007, 0.008)
MU = 0.84                         # wrench_physics' friction (40 deg cone)
PATCH = 0.006                     # a pad's contact radius: soft-finger torsion gamma = 2/3 mu a
AREA_MIN = 0.05                   # placement.AREA_MIN
Q_REL = 0.35                      # seeds: chords at least this share of the part's best quality
# hand=True: a fingertip is the end of a finger on a hand, not a ball that wanders anywhere air is wide enough
R_PALM = 0.015                    # the hand stays where a ball this size fits (the palm is about 3 cm thick at the knuckles)
L_FINGER = 0.075                  # a finger reaches this far (path length) from there, through air a finger fits (an R_PAD ball)
L_TIP = 0.010                     # a fingertip squeezes this far into a gap narrower than a finger, not further
# arm=True: the hand is on a forearm, so a palm-sized ball cannot travel through a narrow opening (a spout) deep into a hollow
R_ARM = 0.030                     # the forearm goes where a ball this size fits (about 6 cm across)
L_HAND = 0.100                    # the palm goes at most this far (path length, through air it fits) beyond where the forearm fits
EDGE = (0.02, 0.05)               # a squeeze within 2 cm of a free edge is easy; at 5 cm the thumb does not reach past the web
# the room's balls are checked against the mesh itself as well as the voxel grids: a ball of radius r whose centre the grids
# reach (they keep a voxel of slack) must also clear every triangle, part and context, to within EXACT_ROOM metres. The same
# rule holds for the pads' centres of pressure (affordance_field.proposal_field -> wrench_patch ok_v: chord_field's room_v)
EXACT_ROOM = 0.0003
_S6 = ndimage.generate_binary_structure(3, 1)
_S18 = ndimage.generate_binary_structure(3, 2)


def _offset_slices(structure):
    """Pairs of matching source and destination slices, with no wrap at grid boundaries."""
    cuts = {0: slice(None), 1: slice(1, None), -1: slice(None, -1)}
    return [(tuple(cuts[d] for d in delta), tuple(cuts[-d] for d in delta))
            for delta in np.argwhere(structure) - 1 if np.any(delta)]


_NEIGHBOURS = (_offset_slices(_S6), _offset_slices(_S18))


def _propagate_cuda(seed, free, steps, device, pitch=None):
    """Masked dilation. With a pitch, seed contains starting distances instead of a binary mask."""
    import torch

    mask = torch.as_tensor(free, device=device)
    initial = torch.as_tensor(seed, device=device)
    if pitch is None:
        cur = initial & mask
    else:
        dist = initial.masked_fill(~mask, float('inf'))
        cur = dist <= 0.
    for k in range(steps):
        nxt = cur.clone()
        for dst, src in _NEIGHBOURS[k % 2]:
            nxt[dst].logical_or_(cur[src])
        nxt &= mask
        if pitch is not None:
            t = (k + 1) * pitch
            nxt |= dist <= t
            # Existing reachable distances are already <= t.
            dist = torch.where(nxt, dist.clamp_max(t), dist)
        cur = nxt
    if pitch is None:
        return cur.cpu().numpy()
    return dist.masked_fill_(~cur, float('inf')).cpu().numpy()


def _grow(seed, free, length, pitch, device="cpu"):
    """The voxels of `free` within `length` (path length through `free`) of `seed`: one voxel per step, face and edge
    neighbours in turn (within about 13 % of the Euclidean path length)."""
    if str(device).startswith("cuda"):
        import torch
        try:
            return _propagate_cuda(seed, free, int(round(length / pitch)), device)
        except torch.cuda.OutOfMemoryError:
            pass  # Large grids can exceed the worker's GPU budget.
    out = seed & free
    for k in range(int(round(length / pitch))):
        out = ndimage.binary_dilation(out, structure=_S18 if k % 2 else _S6, mask=free)
    return out


def _path_length(free, start, length, pitch, device="cpu"):
    """Path length through `free` from the seeds (start: each voxel's path length so far, inf where it is no seed), up to
    `length`; inf beyond. One voxel per step, face and edge neighbours in turn; a seed joins once the front reaches its own
    path length (the fine grid continues the coarse grid's paths)."""
    dist = np.where(free, start, np.inf).astype(np.float32)
    if str(device).startswith("cuda"):
        import torch
        try:
            return _propagate_cuda(dist, free, int(np.ceil(length / pitch)), device, pitch)
        except torch.cuda.OutOfMemoryError:
            pass
    cur = dist <= 0.
    for k in range(1, int(np.ceil(length / pitch)) + 1):
        t = k * pitch
        nxt = ndimage.binary_dilation(cur, structure=_S18 if k % 2 == 0 else _S6, mask=free) | (dist <= t)
        new = nxt & ~cur
        dist[new] = np.minimum(dist[new], t)
        cur = nxt
    dist[~cur] = np.inf
    return dist


def _border_ids(lab):
    return np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                     lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))


def _tri_area(t):
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def _clip_subdivide(tri, lo, hi, max_edge):
    """Triangles overlapping the box [lo, hi], split until no edge is longer than max_edge."""
    out = []
    while len(tri):
        keep = (tri.max(1) >= lo).all(1) & (tri.min(1) <= hi).all(1)
        tri = tri[keep]
        edge = np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2).max(1)
        small = edge <= max_edge
        out.append(tri[small])
        big = tri[~small]
        if not len(big):
            break
        a, b, c = big[:, 0], big[:, 1], big[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        tri = np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _samples(tri, spacing, rng):
    area = _tri_area(tri)
    n = int(np.clip(area.sum() / spacing ** 2, 1000, 6_000_000))
    idx = rng.choice(len(tri), n, p=area / area.sum()) if area.sum() > 0 else np.zeros(0, int)
    u, v = rng.random((2, len(idx))); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    t = tri[idx]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return np.concatenate([pts, tri.reshape(-1, 3)])            # the corners too: no gaps at thin edges


class Reach:
    """Where a fingertip can be, from outside the closed asset.

    Coarse, over the whole asset: which air a pad (R_PAD ball) reaches from the asset's bounding box at all (the inside of a
    closed pot or a door's cavity is not reached). Fine, round the grasped part: balls of each radius in RADII flood-filled
    from that air (a slot a pad cannot pass, a fingertip may).

    hand=True: the fingertip is on a finger on a hand. The hand stays in air an R_PALM ball reaches from outside; a finger
    (an R_PAD ball) goes at most L_FINGER from there, along a path through air it fits; a fingertip smaller than a pad goes
    at most L_TIP beyond where the finger fits. A thin gap under a lid lets the tip in at the rim only, not 20 cm under it.

    arm=True (with hand=True): the hand is on a forearm. The palm stays within L_HAND (path length through air an R_PALM
    ball fits) of air an R_ARM ball reaches from outside, so a hand goes into a narrow opening by its own length, not
    through a spout and a kettle's whole body. The box and its pitch stay as without it."""

    def __init__(self, V, F, PV, seed=0, hand=False, arm=False, device="cpu"):
        V = np.asarray(V, float); F = np.asarray(F, np.int64); PV = np.asarray(PV, float)
        rng = np.random.default_rng(seed)
        tri = V[F]
        self.exact = EXACT_ROOM                        # the exact room's tolerance
        self._xmesh = (V, self._exact_faces(V, F, PV), PV.mean(0))
        self._xscene = None
        self.hand = hand
        self.arm = bool(arm and hand)
        # coarse, the whole asset
        self.pc = float(np.clip(np.max(np.ptp(V, 0)) / 300, 0.0015, 0.004))
        pts = _samples(tri, self.pc / 2, rng)
        pad_c = (max(R_PAD, R_PALM) if hand else R_PAD) + 4 * self.pc     # the box's border is open air (the hand's)
        lo_c = pts.min(0) - pad_c
        self.lo_c = lo_c
        shape = tuple(np.ceil((pts.max(0) + pad_c - lo_c) / self.pc).astype(int) + 1)
        occ = np.zeros(shape, bool); occ[tuple(np.floor((pts - lo_c) / self.pc).astype(int).T)] = True
        clear = ndimage.distance_transform_edt(~occ) * self.pc
        lab, _ = ndimage.label(clear >= R_PAD)
        border = _border_ids(lab)
        reach_c = np.isin(lab, border[border > 0])
        if hand:                                       # within a finger's length of where the hand fits
            labp, _ = ndimage.label(clear >= R_PALM)
            bp = _border_ids(labp)
            palm = np.isin(labp, bp[bp > 0])
            if self.arm:                               # the palm within a hand's length of where the forearm fits
                laba, _ = ndimage.label(clear >= R_ARM)
                ba = _border_ids(laba)
                palm = np.isfinite(_path_length(palm, np.where(np.isin(laba, ba[ba > 0]), 0., np.inf), L_HAND, self.pc, device))
                del laba
            self.gc = _path_length(reach_c, np.where(palm, 0., np.inf), L_FINGER, self.pc, device)
            reach_c = np.isfinite(self.gc)
            del labp, palm
        self.dc = (ndimage.distance_transform_edt(~reach_c) * self.pc).astype(np.float32)
        del clear, lab, occ
        # fine, round the part
        ext = float(np.max(np.ptp(PV, 0)))
        self.pf = float(np.clip(ext / 160, 0.0005, 0.0015))
        margin = 2 * R_PAD + 8 * self.pf
        lo, hi = PV.min(0) - margin, PV.max(0) + margin
        sub = _clip_subdivide(tri, lo - self.pf, hi + self.pf, 4 * self.pf)
        pts = _samples(sub, self.pf / 2, rng)
        pts = pts[((pts >= lo) & (pts <= hi)).all(1)]
        self.lo = lo
        shape = tuple(np.ceil((hi - lo) / self.pf).astype(int) + 1)
        occ = np.zeros(shape, bool); occ[tuple(np.floor((pts - lo) / self.pf).astype(int).T)] = True
        clear = (ndimage.distance_transform_edt(~occ) * self.pf).astype(np.float32)
        centres = lo + (np.indices(shape).reshape(3, -1).T + 0.5) * self.pf
        seed_ = (self._coarse(centres) <= 0.).reshape(shape)              # air a pad reaches from outside
        self.level = np.zeros(shape, np.int8)                             # 1 + index of the largest radius reaching here
        if hand:                                       # the finger at the fine pitch, going on with the coarse paths' length
            i = np.floor((centres - self.lo_c) / self.pc).astype(int)
            ok = np.all((i >= 0) & (i < np.array(self.gc.shape)), axis=1)
            g0 = np.zeros(len(centres), np.float32)                       # beyond the coarse box: open air, the hand's
            g0[ok] = self.gc[tuple(i[ok].T)]
            finger = np.isfinite(_path_length(clear >= R_PAD, g0.reshape(shape), L_FINGER, self.pf, device))
            finger = ndimage.binary_dilation(finger, iterations=1)         # one voxel of slack (the EDT's quantisation)
        for k, r in enumerate(RADII):
            free = clear >= r
            if hand:                                   # a tip narrower than a pad: at most L_TIP beyond the finger
                reach = finger if r >= R_PAD else ndimage.binary_dilation(_grow(finger, free, L_TIP, self.pf, device), iterations=1)
            else:
                lab, _ = ndimage.label(free)
                ids = np.unique(lab[seed_ & free]); ids = ids[ids > 0]
                reach = np.isin(lab, ids)
                reach = ndimage.binary_dilation(reach, iterations=1)       # one voxel of slack (the EDT's quantisation)
            self.level[reach] = k + 1
            if r == R_PAD:
                self.df = (ndimage.distance_transform_edt(~reach) * self.pf).astype(np.float32)
        self.shape = shape

    def _coarse(self, X):
        i = np.floor((np.asarray(X) - self.lo_c) / self.pc).astype(int)
        ok = np.all((i >= 0) & (i < np.array(self.dc.shape)), axis=1)
        d = np.zeros(len(X), np.float32)                                   # outside the asset's box: open air
        d[ok] = self.dc[tuple(i[ok].T)]
        return d

    def _fine(self, X, grid, fill):
        i = np.floor((np.asarray(X) - self.lo) / self.pf).astype(int)
        ok = np.all((i >= 0) & (i < np.array(self.shape)), axis=1)
        out = np.full(len(X), fill, grid.dtype)
        out[ok] = grid[tuple(i[ok].T)]
        return out, ok

    def pad_reachable(self, X):
        """X lies inside a pad-sized ball that came in from outside (a fingertip can be there)."""
        X = np.asarray(X, float)
        d, ok = self._fine(X, self.df, np.float32(np.inf))
        out = d <= R_PAD + 0.5 * self.pf
        if (~ok).any():
            out[~ok] = self._coarse(X[~ok]) <= R_PAD + 0.5 * self.pc
        return out

    @staticmethod
    def _exact_faces(V, F, PV, copy_m=0.001):
        """The exact room's triangles: the part's own mesh and every other part, without the context's copy of the part.
        proposal_field appends the part (PV) last to the whole object's collision mesh, which holds its own, coarser copy
        of the part: that copy can bulge outside the part's surface in its concave places and block pads that touch the
        part itself. Context triangles whose three vertices lie within copy_m of the part's own
        triangles are that copy (another part flush against it stays: its vertices are off the part)."""
        n = len(PV)
        if n == 0 or n >= len(V) or not np.allclose(V[-n:], PV):
            return F                                   # not ctx + part: every triangle counts
        part = (F >= len(V) - n).all(1)
        if not part.any() or part.all():
            return F
        import open3d as o3d
        o = PV.mean(0)
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.core.Tensor((V - o).astype(np.float32)), o3d.core.Tensor(F[part].astype(np.uint32)))
        on_part = s.compute_distance(o3d.core.Tensor((V - o).astype(np.float32))).numpy() <= copy_m
        return F[part | ~on_part[F].all(1)]

    def _exact_clear(self, C, r):
        """Balls of radius r centred at C clear every triangle (part and context) to within EXACT_ROOM. Distances from a local
        origin (float32 at world coordinates loses millimetres)."""
        import open3d as o3d
        import torch
        V, F, o = self._xmesh
        if self._xscene is None:
            self._xscene = o3d.t.geometry.RaycastingScene()
            self._xscene.add_triangles(o3d.core.Tensor((V - o).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        C = np.asarray(C, float)
        d = self._xscene.compute_distance(o3d.core.Tensor((C - o).astype(np.float32)),
                                          nthreads=torch.get_num_threads()).numpy()
        return d >= r - self.exact

    def access_radius(self, P, N):
        """The largest ball in RADII that touches P (centre P + r N), came in from outside and clears the mesh itself
        (_exact_clear); 0 if none."""
        P = np.asarray(P, float); N = np.asarray(N, float)
        r_acc = np.zeros(len(P))
        for k, r in enumerate(RADII):
            lv, ok = self._fine(P + r * N, self.level, np.int8(0))
            if (~ok).any():                                                # beyond the fine box: the coarse pad air
                lv[~ok] = np.where(self._coarse(P[~ok] + r * N[~ok]) <= self.pc, len(RADII), 0)
            hit = lv >= k + 1
            if hit.any():
                hit[hit] = self._exact_clear(P[hit] + r * N[hit], r)
            r_acc = np.where(hit, r, r_acc)
        return r_acc

    def room_margin(self, P, N):
        """0 where a whole pad touches P, 1 where not even R_MIN does."""
        r = self.access_radius(P, N)
        return np.where(r > 0, np.clip((R_PAD - r) / (R_PAD - R_MIN), 0., 1.), 1.)


class Tracer:
    """Rays through the part's surface (its smooth normals orient the facets), stopping where they leave material into air
    a pad can reach."""

    def __init__(self, V, F, N, reach):
        import open3d as o3d
        V = np.asarray(V, float); F = np.asarray(F, np.int64); N = np.asarray(N, float)
        tri = V[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        self.fn = fn * np.sign((fn * N[F].mean(1)).sum(1, keepdims=True) + 1e-12)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        self.reach = reach

    def cast(self, o, d):
        import open3d as o3d
        h = self.scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32)))
        return h['t_hit'].numpy().astype(float), h['primitive_ids'].numpy().astype(np.int64), h['primitive_uvs'].numpy()

    def exits(self, org, dirs, span_max=0.1, look=2 * R_PAD, step=0.001, max_cross=16, first_solid=False):
        """Distance along each ray to the first wall it leaves into pad-reachable air (within `look` beyond the wall or
        before the next one), its face and barycentrics; with first_solid, also whether the first stretch is material."""
        org = np.asarray(org, float).copy(); dirs = np.asarray(dirs, float)
        n = len(org)
        travelled = np.zeros(n); t_exit = np.full(n, np.inf); prim_exit = np.full(n, -1); uv_exit = np.zeros((n, 2))
        solid = np.ones(n, bool)
        active = np.arange(n)
        th, pr, uv = self.cast(org, dirs)
        first = first_solid
        for _ in range(max_cross):
            if not len(active):
                break
            th_a, pr_a, uv_a = th[active], pr[active], uv[active]
            hit = np.isfinite(th_a) & (travelled[active] + np.nan_to_num(th_a, posinf=0.) <= span_max)
            if first:                                 # the first stretch: material (not open air) at its middle
                mid = org[active] + dirs[active] * (0.5 * np.where(np.isfinite(th_a), th_a, 0.))[:, None]
                solid[active] = ~(np.isfinite(th_a) & self.reach.pad_reachable(mid) & (th_a > 2 * self.reach.pf))
                first = False
            active, th_a, pr_a, uv_a = active[hit], th_a[hit], pr_a[hit], uv_a[hit]
            if not len(active):
                break
            pos = org[active] + dirs[active] * th_a[:, None]
            leaving = (self.fn[pr_a] * dirs[active]).sum(1) > 0                # out of material into air
            o2 = pos + dirs[active] * 1e-4                                     # the stretch beyond, up to the next wall
            th2, pr2, uv2 = self.cast(o2, dirs[active])
            seg = np.minimum(np.where(np.isfinite(th2), th2 - 2e-4, np.inf), look)
            out = np.zeros(len(active), bool)
            for s in np.arange(step, look + 1e-9, step):
                m = leaving & ~out & (s <= seg)
                if not m.any():
                    break
                out[m] = self.reach.pad_reachable(o2[m] + dirs[active[m]] * s)
            tot = travelled[active] + th_a
            t_exit[active[out]] = tot[out]; prim_exit[active[out]] = pr_a[out]; uv_exit[active[out]] = uv_a[out]
            cont = ~out
            active = active[cont]
            org[active] = o2[cont]; travelled[active] = tot[cont] + 1e-4
            th[active], pr[active], uv[active] = th2[cont], pr2[cont], uv2[cont]
        return t_exit, prim_exit, uv_exit, solid


def reach_exits(V, F, N, reach, span_max=0.1, tracer=None):
    """Each surface point's friction-cone rays (part_surface._cone_directions) followed through the part: the partner is
    the first place the ray leaves material into air a pad can reach. Returns t [nV, K] (inf: none within span_max), the
    exit face and its barycentrics, the directions, the start points and whether the first stretch is material (False:
    the ray started in open air, a misoriented normal)."""
    from fulldexart.grasp_synthesis.part_surface import _cone_directions
    V = np.asarray(V, float); N = np.asarray(N, float)
    tracer = tracer or Tracer(V, F, N, reach)
    D = _cone_directions(N)
    nV, K = D.shape[:2]
    P = np.repeat(V[:, None], K, 1) - 1e-4 * np.repeat(N[:, None], K, 1)
    t, prim, uv, solid = tracer.exits(P.reshape(-1, 3), D.reshape(-1, 3), span_max=span_max, first_solid=True)
    return t.reshape(nV, K), prim.reshape(nV, K), uv.reshape(nV, K, 2), D, P, solid.reshape(nV, K)


HAND = 0.08                       # fingers spread along a part over at most a hand's width
WRAP_R = 0.035                    # fingers close round a cross-section within this of the chord's middle


def cross_section(P, Q, which, V, tracer, n_dir=12, r_wrap=WRAP_R):
    """Per chord: the part's local axis b (across the chord), how far the same opposition runs along it (spread: the
    usable chords within 25 deg of its direction whose middles lie on the chord's axis line, up to a hand's width), and
    the enclosure: the share of directions round the chord, in the cross-section through its middle, along which the part
    gives way to air a pad can reach within r_wrap (1 where fingers can close round the part, a bar clear of its posts;
    about a half on a fin standing on a base or a spout along a body; the chord's own two directions count as open)."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    n = len(P)
    wrap = np.zeros(n); spread = np.zeros(n); axis = np.zeros((n, 3))
    idx = np.flatnonzero(which)
    if not len(idx):
        return wrap, spread, axis
    m = 0.5 * (P[idx] + Q[idx]); u = Q[idx] - P[idx]; L = np.linalg.norm(u, axis=1); u = u / np.maximum(L, 1e-9)[:, None]
    tree = cKDTree(V)
    rho = np.clip(1.5 * L, 0.01, 0.04)
    b = np.zeros_like(u)
    for k, (c, r) in enumerate(zip(m, rho)):
        js = tree.query_ball_point(c, r)
        X = V[js] - c if len(js) >= 4 else np.eye(3)
        X = X - (X @ u[k])[:, None] * u[k]                                    # across the chord
        b[k] = np.linalg.eigh(X.T @ X)[1][:, -1]
    axis[idx] = b
    # spread: the same opposition shifted along b
    mt = cKDTree(m)
    cos25 = np.cos(np.radians(25.))
    for k, js in enumerate(mt.query_ball_point(m, HAND / 2)):
        js = np.asarray(js)
        d = m[js] - m[k]
        along = d @ b[k]
        off = np.linalg.norm(d - along[:, None] * b[k], axis=1)
        same = (np.abs(u[js] @ u[k]) > cos25) & (off <= np.maximum(0.005, 0.5 * L[k]))
        a_ = along[same]
        spread[idx[k]] = min(HAND, float(np.ptp(a_))) if len(a_) > 1 else 0.
    # enclosure
    w = np.cross(b, u); w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
    th = 2 * np.pi * np.arange(1, n_dir) / n_dir
    th = th[np.abs(np.sin(th)) > 1e-6]                                         # not the chord's own two directions
    dirs = (np.cos(th)[None, :, None] * u[:, None] + np.sin(th)[None, :, None] * w[:, None]).reshape(-1, 3)
    t, _, _, _ = tracer.exits(np.repeat(m, len(th), 0), dirs, span_max=r_wrap)
    open_ = np.isfinite(t).reshape(len(idx), len(th))
    wrap[idx] = (2 + open_.sum(1)) / (2 + len(th))
    return wrap, spread, axis


def edge_terms(P, Q, n_p, n_q, which, tracer, n_dir=16, edge=EDGE):
    """The edge essential (hand=True): the thumb and the finger meet round the part, so the material between them must give
    way to air a finger reaches within the thumb's reach past the web. e = how far the material runs on round the chord: the
    shortest distance from its middle, along the directions square to the squeeze axis s (the mean of the two contact
    normals: a lid's or a seat's own plane), to where it leaves material into pad-reachable air (a plate: its nearest free
    edge; a bar, a knob or a jar: about its radius; a fin: its depth below its free edge). Margin 0 within edge[0], 1 (violated)
    from edge[1]: a lid is squeezed at its rim, not in its middle."""
    n = len(P)
    margin, e = np.ones(n), np.full(n, np.inf)
    idx = np.flatnonzero(which)
    if not len(idx):
        return margin, e
    u = Q[idx] - P[idx]; u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    s = n_q[idx] - n_p[idx]; sl = np.linalg.norm(s, axis=1, keepdims=True)
    s = np.where(sl > 0.5, s / np.maximum(sl, 1e-12), u)          # within the cone the two normals are at most 80 deg apart
    a = np.cross(s, np.where(np.abs(s[:, :1]) < 0.9, [[1., 0, 0]], [[0., 1, 0]])); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(s, a)
    th = 2 * np.pi * np.arange(n_dir) / n_dir
    dirs = (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None]).reshape(-1, 3)
    m = np.repeat(0.5 * (P[idx] + Q[idx]), n_dir, 0)
    t, _, _, _ = tracer.exits(m, dirs, span_max=edge[1] + 0.005)
    e[idx] = t.reshape(len(idx), n_dir).min(1)
    margin[idx] = np.where(np.isfinite(e[idx]), np.clip((e[idx] - edge[0]) / (edge[1] - edge[0]), 0., 1.), 1.)
    return margin, e


def chord_field(V, F, N, reach, friction_deg=40., span_ok_mm=(0.5, 70.), span_bad_mm=(0., 100.), min_chord_mm=0.5):
    """Every surface point's best chord (lowest weakest essential over its friction-cone rays) and the terms."""
    V = np.asarray(V, np.float64); N = np.asarray(N, np.float64); F = np.asarray(F, np.int64)
    nl = np.linalg.norm(N, axis=1)
    valid = np.isfinite(nl) & (nl > 1e-9)                                    # degenerate vertices have no normal
    N = np.where(valid[:, None], N / np.where(valid, nl, 1.)[:, None], np.array([0., 0., 1.]))
    tracer = Tracer(V, F, N, reach)
    t, prim, uv, D, P, solid = reach_exits(V, F, N, reach, tracer=tracer)
    nV, K = t.shape
    ok = np.isfinite(t) & (t > min_chord_mm * 1e-3) & valid[:, None]
    t_ = np.where(ok, t, 0.)
    Q = P + D * t_[..., None]
    fi = F[np.clip(prim, 0, len(F) - 1)]
    w = np.stack([1 - uv[..., 0] - uv[..., 1], uv[..., 0], uv[..., 1]], -1)
    nq = (N[fi] * w[..., None]).sum(-2)
    nq = nq / np.maximum(np.linalg.norm(nq, axis=-1, keepdims=True), 1e-12)
    nq = nq * np.sign((nq * D).sum(-1, keepdims=True) + 1e-12)               # outward at the exit = along the ray
    cone_p = np.degrees(np.arccos(np.clip((D * -N[:, None]).sum(-1), -1, 1)))
    cone_q = np.degrees(np.arccos(np.clip((D * nq).sum(-1), -1, 1)))
    e_cone = np.clip(np.maximum(cone_p, cone_q) / friction_deg, 0., 1.)
    L = t_ * 1000.
    (lo_ok, hi_ok), (lo_bad, hi_bad) = span_ok_mm, span_bad_mm
    e_span = np.clip(np.maximum((lo_ok - L) / (lo_ok - lo_bad), (L - hi_ok) / (hi_bad - hi_ok)), 0., 1.)
    room_p = reach.room_margin(V, N)                                         # the start's room is the vertex's own
    e_room = np.where(ok, 0., 1.)
    if ok.any():
        rq = np.ones((nV, K))
        rq[ok] = reach.room_margin(Q[ok], nq[ok])
        e_room = np.maximum(room_p[:, None], rq)
    e_through = np.where(ok & solid, 0., 1.)
    weakest = np.maximum.reduce([e_cone, e_span, e_room, e_through])
    weakest[~ok] = 1.
    best = weakest.argmin(1)
    rows = np.arange(nV)
    good = ok[rows, best]
    pick = lambda x: x[rows, best]  # noqa: E731
    terms = dict(cone=pick(e_cone), span=pick(e_span), room=pick(e_room), through=pick(e_through))
    return dict(P=pick(P), Q=pick(Q), ok=good, n_p=N.copy(), n_q=pick(nq), length_mm=pick(L), tracer=tracer, room_v=room_p,
                terms=terms, stats=dict(rays=int(nV * K), with_partner=int(ok.any(1).sum())))


HOLD_S0 = 4.                      # a hold's quality halves where the squeeze is this many times the weight
ESSENTIALS = ('cone', 'span', 'room', 'through', 'edge')  # edge: only with hand=True


def hold_scores(P, Q, com, up, axis=None, spread=None, mu=MU, patch=PATCH, s0=HOLD_S0):
    """Holding a part lifted free with an opposition: the squeeze S (per unit weight) at which the contacts carry the
    weight and its moment, and the quality 1 / (1 + S / s0). The moment is taken in the chord's frame: about the squeeze
    axis u by the pads' torsion (2/3 mu a) or, with the fingers spread along the part's axis b over `spread`, by friction
    over that lever; about w = u x b by the friction couple across the chord or by pushing harder at one end of the
    spread (no friction needed); about b by the friction couple across the chord only. The weight along u by squeezing
    one side harder, across u by friction. A side pinch far from the centre of mass needs tens of times the weight, a
    squeeze in its plane a few, a bar the fingers spread along less."""
    P = np.asarray(P, float); Q = np.asarray(Q, float); up = np.asarray(up, float) / np.linalg.norm(up)
    u = Q - P; L = np.linalg.norm(u, axis=1); u = u / np.maximum(L, 1e-9)[:, None]; L = np.maximum(L, 1e-4)
    m = 0.5 * (P + Q)
    th = np.cross(np.asarray(com, float)[None] - m, up[None])                # what the hand must supply about m (W = 1)
    if axis is None:
        axis = np.cross(u, np.where(np.abs(u[:, :1]) < 0.9, [[1., 0, 0]], [[0., 1, 0]]))
    b = axis - (axis * u).sum(1, keepdims=True) * u; b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    w = np.cross(u, b)
    ell = np.zeros(len(P)) if spread is None else np.asarray(spread, float)
    t_u, t_b, t_w = np.abs((th * u).sum(1)), np.abs((th * b).sum(1)), np.abs((th * w).sum(1))
    c_u = np.maximum(2. / 3. * mu * patch, 0.5 * mu * ell)
    c_w = np.maximum(0.5 * mu * L, 0.5 * ell)
    c_b = 0.5 * mu * L
    F_u = np.abs(u @ up); F_x = np.sqrt(np.maximum(1. - F_u ** 2, 0.))
    S = t_u / c_u + t_w / c_w + t_b / c_b + F_u + F_x / mu
    return 1. / (1. + S / s0), S


def score(cf, physics, support, spacing, n_keep=24, wrap=None, wrap_floor=1., bias=None):
    """Usable: no essential violated. quality = gate x physics x support (physics part-relative). Seeds go round the chord
    families, best family first, chords of at least Q_REL of the part's best quality. Energies: 0.7 x (1 - ...) for usable
    chords, 1 for the rest.
    bias (affordance_field.proposal_field ego, the body term): per chord, a preference in [0, 1] that multiplies the
    quality and the physics-gate total (term 'body' = 1 - bias); usability is unchanged."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    t = cf['terms']
    P, Q, ok = cf['P'], cf['Q'], cf['ok']
    weakest = np.maximum.reduce([t[k] for k in ESSENTIALS if k in t])
    usable = ok & (weakest < 0.99)
    gate = np.where(usable, 1. - weakest, 0.)
    ref = float(physics[usable].max()) if usable.any() and physics[usable].max() > 0 else 1.
    phys = np.clip(physics / ref, 0., 1.)
    sup = np.maximum(support, AREA_MIN)
    quality = gate * phys * sup
    if wrap is not None:                              # fingers closing round the part make the opposition secure
        quality = quality * (wrap_floor + (1. - wrap_floor) * wrap)
    b_ = np.ones(len(P)) if bias is None else np.clip(np.asarray(bias, float), 0., 1.)
    quality = quality * b_                            # the body term (bias; 1 without it)
    total = np.where(usable, 0.7 * (1. - gate * phys * b_), 1.)
    rank = np.where(usable, 0.7 * (1. - quality), 1.)
    terms = dict(t, physics=np.where(usable, 1. - phys, 1.), contact=np.clip(1. - support, 0., 1.), gate=1. - gate)
    if wrap is not None:
        terms['wrap'] = np.where(usable, 1. - wrap, 1.)
    if bias is not None:
        terms['body'] = np.where(usable, 1. - b_, 1.)
    mids = 0.5 * (P + Q); U = (Q - P) / np.maximum(np.linalg.norm(Q - P, axis=1, keepdims=True), 1e-12)
    qbest = float(quality[usable].max()) if usable.any() else 0.
    cand = np.flatnonzero(usable & (quality >= Q_REL * qbest))
    cand = cand[np.argsort(-quality[cand], kind='stable')]
    cos_dup = np.cos(np.radians(25.)); picked, families, why = [], [], {}
    if len(cand):
        k_ = min(len(cand), 24)
        dist, nb = cKDTree(mids[cand]).query(mids[cand], k=k_, distance_upper_bound=2. * spacing)
        dist, nb = dist.reshape(len(cand), -1), nb.reshape(len(cand), -1)    # k = 1 (one candidate) returns 1-D arrays
        src_, dst_ = np.nonzero(np.isfinite(dist)); nbj = nb[src_, dst_]
        keep_ = np.abs((U[cand[src_]] * U[cand[nbj]]).sum(1)) > cos_dup
        n_fam, lab = connected_components(coo_matrix((np.ones(int(keep_.sum())), (src_[keep_], nbj[keep_])), shape=(len(cand),) * 2), directed=False)
        families = sorted([[int(i) for i in cand[lab == f]] for f in range(n_fam)], key=lambda m: rank[m[0]])
        nxt = [0] * len(families)

        def dup(i):
            return bool(picked) and bool(((np.linalg.norm(mids[picked] - mids[i], axis=1) < spacing) & (np.abs(U[picked] @ U[i]) > cos_dup)).any())
        while len(picked) < n_keep:
            moved = False
            for fi, fam in enumerate(families):
                while nxt[fi] < len(fam) and dup(fam[nxt[fi]]):
                    nxt[fi] += 1
                if nxt[fi] < len(fam):
                    why[fam[nxt[fi]]] = dict(step='family', family=fi, family_size=len(fam))
                    picked.append(fam[nxt[fi]]); nxt[fi] += 1; moved = True
                    if len(picked) >= n_keep:
                        break
            if not moved:
                break
    picked.sort(key=lambda i: rank[i])
    return dict(P=P, Q=Q, total=total, rank=rank, terms=terms, picked=picked, ok_v=usable.astype(float), contact_area=support,
                n_usable=int(usable.sum()), n_families=len(families), pick_why=why, quality=quality)
