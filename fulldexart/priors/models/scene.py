"""Scene geometry for the motion prior's collision tests: signed-distance grids of the scene's parts (GridSDF; a moving
part with a pose per frame), their union (Scene), a floor keep-out map for the plan (FloorMap), box colliders (boxes_sdf,
nearest_boxes; boxes for training data: sample_boxes, blocking_boxes) and the body as spheres on the skeleton
(body_spheres, penetration).  The decoder's sampler keeps a candidate frame whose body spheres are at most a margin
inside the scene and the boxes (decoder.EEBridgePrior.inbetween, collide; generation.generate_prefill(collide=...)),
and a plan that enters the floor keep-out is drawn again (generation.generate_prefill(keepout=...)).

    from fulldexart.priors.models.scene import FloorMap, GridSDF, Scene
    room = GridSDF(sdf, origin=(x0, y0, z0), spacing=0.02)            # (X,Y,Z) metres, < 0 inside, world frame (z up)
    door = GridSDF(door_sdf, origin=o, spacing=0.02, pose=T)          # T: (F,4,4) world <- door per frame of the segment
    scene = Scene([room, door])                                       # + any callable (points (...,3), frames (...)) -> (...)
    d = scene(points, frames)                                         # signed distances (m), differentiable in the points

    keep = FloorMap(occ, origin=(x0, y0), spacing=0.02)                # (X,Y) bool, True = no pelvis / feet (the plan's keep-out)

The body is a set of spheres on the skeleton (body_spheres): along every bone, plus the head, hands and toes; a sphere
penetrates by max(0, radius - sdf(centre)).  The radii are the neutral SMPL-X body's, roughly (a penalty, not a
measurement: judge collisions on the mesh)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# (joint a, joint b, position along a -> b, radius m, group): SMPL-X 22-joint skeleton (z up)
SPHERES = [
    (0, 0, 0.0, 0.12, "trunk"), (0, 3, 0.5, 0.12, "trunk"), (3, 6, 0.5, 0.12, "trunk"), (6, 9, 0.0, 0.13, "trunk"),
    (6, 9, 0.5, 0.13, "trunk"), (9, 9, 0.0, 0.13, "trunk"), (9, 12, 0.6, 0.07, "trunk"),
    (0, 1, 0.6, 0.09, "legs"), (0, 2, 0.6, 0.09, "legs"),
    (1, 4, 0.0, 0.08, "legs"), (1, 4, 0.33, 0.075, "legs"), (1, 4, 0.66, 0.065, "legs"), (2, 5, 0.0, 0.08, "legs"),
    (2, 5, 0.33, 0.075, "legs"), (2, 5, 0.66, 0.065, "legs"),
    (4, 7, 0.0, 0.055, "legs"), (4, 7, 0.5, 0.05, "legs"), (5, 8, 0.0, 0.055, "legs"), (5, 8, 0.5, 0.05, "legs"),
    (7, 7, 0.0, 0.045, "feet"), (7, 10, 0.6, 0.04, "feet"), (8, 8, 0.0, 0.045, "feet"), (8, 11, 0.6, 0.04, "feet"),
    (9, 13, 0.6, 0.06, "trunk"), (9, 14, 0.6, 0.06, "trunk"), (13, 16, 1.0, 0.06, "arms"), (14, 17, 1.0, 0.06, "arms"),
    (16, 18, 0.5, 0.05, "arms"), (17, 19, 0.5, 0.05, "arms"), (18, 18, 0.0, 0.045, "arms"), (19, 19, 0.0, 0.045, "arms"),
    (18, 20, 0.5, 0.04, "forearms"), (19, 21, 0.5, 0.04, "forearms"),
    (20, 20, 0.0, 0.04, "hands"), (21, 21, 0.0, 0.04, "hands"),
]
HEAD = (12, 15, 0.11)                                                       # neck -> head joint, the skull's centre above it
HAND_EXT = 0.08                                                             # the hand's centre beyond the wrist (m)


def body_spheres(J, exclude=("hands",)):
    """Joints (...,22,3) -> sphere centres (...,K,3) and radii (K,) (groups in `exclude` left out: hands by default,
    whose targets touch objects)."""
    cs, rs = [], []
    for a, b, t, r, g in SPHERES:
        if g in exclude:
            continue
        cs.append(J[..., a, :] + t * (J[..., b, :] - J[..., a, :]))
        rs.append(r)
    n_, h_, r_ = HEAD
    d = J[..., h_, :] - J[..., n_, :]
    cs.append(J[..., h_, :] + 0.6 * d)                                       # the skull above the head joint
    rs.append(r_)
    if "hands" not in exclude:                                              # the palm, beyond the wrist along the forearm
        for e, w in ((18, 20), (19, 21)):
            v = J[..., w, :] - J[..., e, :]
            cs.append(J[..., w, :] + HAND_EXT * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            rs.append(0.045)
    from fulldexart.priors.models.motion import _const                                            # (the radii built once per key; cloned)
    return torch.stack(cs, -2), _const(("spheres", tuple(exclude), str(J.device), J.dtype),
                                       lambda: torch.tensor(rs, device=J.device, dtype=J.dtype)).clone()


class GridSDF:
    """A signed-distance grid (metres, < 0 inside) on an axis-aligned lattice in its object's frame: sdf (X,Y,Z),
    origin (3,) of voxel (0,0,0), spacing (float or 3); pose None (the world frame), (4,4) or (F,4,4) world <- object per
    frame of the segment (a moving part).  Outside the lattice: `outside` (free space by default)."""

    def __init__(self, sdf, origin, spacing, pose=None, outside=1.0, device="cpu"):
        self.g = torch.as_tensor(sdf, dtype=torch.float32, device=device)[None, None]   # (1,1,X,Y,Z)
        self.o = torch.as_tensor(origin, dtype=torch.float32, device=device)
        sp = torch.as_tensor(spacing, dtype=torch.float32, device=device)
        self.sp = sp.expand(3) if sp.dim() == 0 else sp
        self.size = torch.tensor(self.g.shape[2:], dtype=torch.float32, device=device)
        self.pose = None if pose is None else torch.as_tensor(pose, dtype=torch.float32, device=device)
        self.outside = outside

    def to(self, device):
        for k in ("g", "o", "sp", "size", "pose"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, v.to(device))
        return self

    def __call__(self, pts, frames=None):
        """pts (...,3) world, frames (...) long (segment frame of each point; needed with a per-frame pose) -> (...)."""
        p = pts
        if self.pose is not None:
            T = self.pose if self.pose.dim() == 2 else self.pose[frames.clamp(0, self.pose.shape[0] - 1)]   # (...,4,4)
            R, t = T[..., :3, :3], T[..., :3, 3]
            p = ((p - t)[..., None, :] @ R)[..., 0, :]                            # object <- world: R^T (p - t)
        u = (p - self.o) / self.sp                                                # voxel coordinates
        inside = ((u >= 0) & (u <= self.size - 1)).all(-1)
        g = 2 * u / (self.size - 1) - 1                                           # [-1, 1], grid_sample order (z, y, x)
        sh = g.shape[:-1]
        v = F.grid_sample(self.g, g.reshape(1, -1, 1, 1, 3).flip(-1), mode="bilinear", padding_mode="border", align_corners=True)
        v = v.reshape(sh)
        return torch.where(inside, v, torch.full_like(v, self.outside))


class Scene:
    """Several parts (GridSDF or callables (points, frames) -> distances): the scene's signed distance is their minimum."""

    def __init__(self, parts):
        self.parts = list(parts)

    def to(self, device):
        for p in self.parts:
            if hasattr(p, "to"):
                p.to(device)
        return self

    def __call__(self, pts, frames=None):
        return torch.stack([p(pts, frames) for p in self.parts], 0).amin(0)


def penetration(scene, J, frames, margin=0.0, exclude=("hands",)):
    """Joints (P,n,22,3), segment frames (n,) long -> each sphere's penetration (P,n,K) metres (> 0: inside)."""
    c, r = body_spheres(J, exclude)
    P, n, K = c.shape[:3]
    fr = frames.view(1, n, 1).expand(P, n, K)
    return (r + margin - scene(c, fr)).clamp_min(0)


class FloorMap:
    """A floor keep-out map for the plan (generation.generate_prefill(keepout=...)): occ (X,Y) bool on a lattice in the
    world's (x, y) (origin (2,) of cell (0,0), spacing m); True = prohibited (cabinets, an oven door's sweep).  A point
    with a radius violates it when the nearest prohibited cell is closer than the radius (exact for discs, via the
    distance transform; outside the lattice: free)."""

    def __init__(self, occ, origin, spacing, device="cpu"):
        from scipy.ndimage import distance_transform_edt
        occ = np.asarray(occ, bool)
        d = distance_transform_edt(~occ) * float(spacing)                   # distance to the nearest prohibited cell (m)
        d[occ] = 0.0
        self.d = torch.as_tensor(d, dtype=torch.float32, device=device)[None, None]   # (1,1,X,Y)
        self.o = torch.as_tensor(origin, dtype=torch.float32, device=device)
        self.sp = float(spacing)
        self.size = torch.tensor(occ.shape, dtype=torch.float32, device=device)

    def to(self, device):
        self.d, self.o, self.size = self.d.to(device), self.o.to(device), self.size.to(device)
        return self

    def distance(self, xy):
        """xy (...,2) world -> (...) distance to the nearest prohibited cell (m; large off the lattice)."""
        if self.d.device != xy.device:                                        # follow the points' device
            self.to(xy.device)
        u = (xy - self.o) / self.sp
        inside = ((u >= 0) & (u <= self.size - 1)).all(-1)
        g = 2 * u / (self.size - 1) - 1
        v = F.grid_sample(self.d, g.reshape(1, -1, 1, 2).flip(-1), mode="bilinear", padding_mode="border", align_corners=True)
        return torch.where(inside, v.reshape(xy.shape[:-1]), torch.full(xy.shape[:-1], 1e3, device=xy.device))

    def __call__(self, xy, radius=0.0):
        """xy (...,2) -> (...) bool: closer than `radius` to a prohibited cell."""
        return self.distance(xy) < radius


# ------------------------------------------------------------------ box colliders
# A box: centre (3), half-sizes (3), yaw about z (the box's local x axis at angle yaw), valid flag -> (...,8).  Boxes stand
# upright (counters, cabinets, walls, furniture).  The decoder's collision test takes them in the world frame
# (obs["boxes"], decoder.EEBridgePrior.inbetween).

def boxes_sdf(p, boxes):
    """Points p (...,3) and boxes (...,M,8) (broadcast over the leading dims) -> signed distances (...,M) (m; invalid boxes
    +1e3)."""
    c, h, yaw, ok = boxes[..., 0:3], boxes[..., 3:6], boxes[..., 6], boxes[..., 7] > 0.5
    d = p[..., None, :] - c                                                     # (...,M,3)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    q = torch.stack([cy * d[..., 0] + sy * d[..., 1], -sy * d[..., 0] + cy * d[..., 1], d[..., 2]], -1).abs() - h
    out = q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)
    return torch.where(ok, out, torch.full_like(out, 1e3))


BOX_KINDS = {                     # half-size ranges (depth along the approach direction, width, height); z from the floor
    "counter": ((0.22, 0.35), (0.4, 1.25), (0.37, 0.52), 0.0),
    "cabinet": ((0.15, 0.22), (0.3, 1.0), (0.2, 0.4), None),                    # bottom at 1.45-1.9 m (above the head path)
    "obstacle": ((0.15, 0.45), (0.15, 0.45), (0.17, 0.4), 0.0),
    "wall": ((0.05, 0.08), (0.75, 2.0), (1.2, 1.2), 0.0),
}


@torch.no_grad()
def sample_boxes(J, heading, gen):
    """Box colliders tight against a motion that does not enter them (training data with box colliders): J (P,n,22,3)
    joints in a frame (z up), heading (P,n) the pelvis heading there.  Each box: a kind (counter in front of the body
    where the hands pass over, cabinet above the head path, floor obstacle, wall; probabilities 0.4, 0.2, 0.25, 0.15),
    random sizes (BOX_KINDS), a frame t and a direction (with probability 0.5 the body's facing at t, within 0.2 rad, else
    random), then pushed out from the pelvis along it until every body sphere (hands included) clears it by 3 cm - so the
    motion grazes it.  -> (P,M,8) (invalid where no clear placement within 50 steps of 4 cm).  Here M = 0: the result
    is (P,0,8)."""
    P, n = J.shape[:2]
    dev = J.device
    c_, r_ = body_spheres(J, exclude=())                                        # (P,n,K,3), (K,): the spheres of every
                                                                                  # frame
    sph = c_.reshape(P, -1, 3)
    rad = r_.repeat(c_.shape[1])
    kinds = list(BOX_KINDS)
    u = lambda *sh: torch.rand(*sh, device=dev, generator=gen)  # noqa: E731
    kind = torch.multinomial(torch.tensor((0.4, 0.2, 0.25, 0.15), device=dev).expand(P * 0, -1), 1, generator=gen).view(P, 0)
    out = torch.zeros(P, 0, 8, device=dev)
    for ki, kn in enumerate(kinds):
        (d0, d1), (w0, w1), (h0, h1), zb = BOX_KINDS[kn]
        hd = d0 + (d1 - d0) * u(P, 0); hw = w0 + (w1 - w0) * u(P, 0); hh = h0 + (h1 - h0) * u(P, 0)
        cz = (zb + hh) if zb is not None else (1.45 + 0.45 * u(P, 0) + hh)      # centre height
        t = torch.randint(0, n, (P, 0), device=dev, generator=gen)
        pel = J[torch.arange(P, device=dev)[:, None], t, 0]                     # (P,M,3)
        face = heading[torch.arange(P, device=dev)[:, None], t]
        phi = torch.where(u(P, 0) < 0.5, face + 0.4 * (u(P, 0) - 0.5), 2 * torch.pi * u(P, 0))
        dirv = torch.stack([torch.cos(phi), torch.sin(phi)], -1)               # (P,M,2)
        offs = torch.arange(50, device=dev) * 0.04                           # distance of the near face from the pelvis
        ctr = pel[..., None, :2] + dirv[..., None, :] * (offs[None, None, :, None] + hd[..., None, None])   # (P,M,S,2)
        cand = torch.cat([ctr, cz[..., None, None].expand(-1, -1, 50, 1), torch.stack([hd, hw, hh], -1)[..., None, :].expand(-1, -1, 50, 3),
                          phi[..., None, None].expand(-1, -1, 50, 1), torch.ones(P, 0, 50, 1, device=dev)], -1)   # (P,M,S,8)
        clear = torch.empty(P, 0, 50, device=dev)
        for m in range(0):                                                      # clearance of every candidate (min over spheres)
            sd = boxes_sdf(sph, cand[:, m][:, None])                            # (P,N,S)
            clear[:, m] = (sd - rad[None, :, None]).amin(1)
        okc = clear >= 0.03
        first = torch.where(okc.any(-1), okc.float().argmax(-1), torch.full_like(t, -1))
        pick = cand[torch.arange(P, device=dev)[:, None], torch.arange(0, device=dev)[None], first.clamp_min(0)]
        pick[..., 7] = (first >= 0).float()
        sel = kind == ki
        out[sel] = pick[sel]
    return out


@torch.no_grad()
def blocking_boxes(cb, cq, ca, ra, gen):
    """Boxes that block where the decoder's residuals start from and the real motion avoids (training data with box
    colliders): cb (P,3) a body sphere's centre in the base pose (the interpolation of the known frames the decoder's
    residuals start from), cq (P,3) the same sphere in the real frame, ca (P,N,3) / ra (N,) every real sphere of the window.
    An upright box (random footprint and yaw; floor-standing up to above the sphere if it is below 1.1 m, else hanging
    from 2.3 m down to below it - a counter or a wall cabinet) is moved from the base sphere horizontally away from the
    real one, in up to 12 steps of 3 cm, until every real sphere clears it by 2 cm; kept while the base sphere's centre is
    still at least 1 cm inside -> (P,8) (invalid where none).  The real motion never enters it, the base pose does: the
    box says where the residual must go."""
    P, dev = cb.shape[0], cb.device
    u = lambda *sh: torch.rand(*sh, device=dev, generator=gen)  # noqa: E731
    d = cb[:, :2] - cq[:, :2]
    dn = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    hx, hy, yaw = 0.15 + 0.35 * u(P), 0.15 + 0.35 * u(P), 2 * torch.pi * u(P)
    low = cb[:, 2] < 1.1
    top = torch.where(low, cb[:, 2] + 0.05 + 0.3 * u(P), torch.full_like(cb[:, 2], 2.3))
    bot = torch.where(low, torch.zeros_like(top), cb[:, 2] - 0.05 - 0.3 * u(P))
    t = torch.arange(12, device=dev) * 0.03                                  # the centre moves from the base sphere
    ctr = cb[:, None, :2] + dn[:, None] * t[None, :, None]                        # (P,S,2)
    cand = torch.cat([ctr, ((top + bot) / 2)[:, None, None].expand(-1, 12, 1), hx[:, None, None].expand(-1, 12, 1),
                      hy[:, None, None].expand(-1, 12, 1), ((top - bot) / 2)[:, None, None].expand(-1, 12, 1),
                      yaw[:, None, None].expand(-1, 12, 1), torch.ones(P, 12, 1, device=dev)], -1)   # (P,S,8)
    clear = (boxes_sdf(ca, cand[:, None]) - ra[None, :, None]).amin(1)          # (P,S) every real sphere
    inside = boxes_sdf(cb[:, None], cand[:, None])[:, 0] < -0.01                 # (P,S) the base sphere's centre inside
    ok = (clear >= 0.02) & inside
    first = torch.where(ok.any(-1), ok.float().argmax(-1), torch.full((P,), -1, device=dev, dtype=torch.long))
    out = cand[torch.arange(P, device=dev), first.clamp_min(0)]
    out[:, 7] = (first >= 0).float()
    return out


def nearest_boxes(boxes, xy, K=6):
    """Box colliders (M,8) or (W,M,8) world and paths xy (W,T,2) -> each path's K nearest valid boxes (W,K,8) (by the
    horizontal distance of their footprints to the path; padded with invalid boxes)."""
    W = xy.shape[0]
    b = torch.as_tensor(boxes, dtype=torch.float32, device=xy.device)
    b = b.reshape(-1, 8)[None].expand(W, -1, -1) if b.dim() <= 2 else b
    if b.shape[1] < K:
        b = torch.cat([b, b.new_zeros(W, K - b.shape[1], 8)], 1)
    d = xy[:, :, None, :] - b[:, None, :, :2]                                   # (W,T,M,2)
    cy, sy = torch.cos(b[:, None, :, 6]), torch.sin(b[:, None, :, 6])
    q = torch.stack([cy * d[..., 0] + sy * d[..., 1], -sy * d[..., 0] + cy * d[..., 1]], -1).abs() - b[:, None, :, 3:5]
    dist = (q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)).amin(1)      # (W,M)
    dist = torch.where(b[..., 7] > 0.5, dist, torch.full_like(dist, 1e6))
    idx = dist.topk(K, dim=1, largest=False).indices
    return torch.gather(b, 1, idx[..., None].expand(-1, -1, 8))
