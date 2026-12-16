"""Hand-first collision measures of the grasp validation.

The object meshes are open shells, so neither the object's signed field (a 4 mm grid away from the grasped part, where thin
panels vanish) nor the object's winding number can say what is inside the object. The hand is the reliable closed surface: MANO
is closed except at the wrist, which is capped here. So:
  - object-in-hand depth: the object's surface sampled near the hand, kept where the capped hand's winding number says inside,
    the depth being the distance to the hand surface; split into the grasped part (samples within 1 mm of the repaired part)
    and everything else;
  - edge cuts: hand edges whose segment crosses an object triangle (the hand's mesh graph cut through), the same split.
"""
import numpy as np


def cap_hand(V, F):
    """Close MANO's wrist opening with a fan around the opening's centroid, oriented like the hand's faces."""
    F = np.asarray(F, np.int64)
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(directed, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[cnt[inv] == 1]                     # each boundary edge once, in its face's direction
    if not len(boundary):
        return np.asarray(V, float), F
    c = len(V)
    Vc = np.concatenate([np.asarray(V, float), np.asarray(V, float)[np.unique(boundary)].mean(0, keepdims=True)])
    fan = np.stack([boundary[:, 1], boundary[:, 0], np.full(len(boundary), c)], axis=1)
    return Vc, np.concatenate([F, fan])


def object_near(obj_V, obj_F, hand_V, margin=0.02):
    """The object's faces whose bounding box overlaps the hand's box grown by `margin` (a large panel triangle can cross the
    hand with all three corners far away: selecting by vertex or centroid drops exactly those)."""
    lo, hi = hand_V.min(0) - margin, hand_V.max(0) + margin
    T = obj_V[obj_F]
    keep = np.all(T.min(1) <= hi, axis=1) & np.all(T.max(1) >= lo, axis=1)
    return obj_F[keep]


def clip_to_box(V, F, lo, hi):
    """Each face clipped to the box [lo, hi] (Sutherland-Hodgman against the six planes) and fanned back into triangles: dense
    local samples of large faces without subdividing their whole area."""
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    T0 = V[F]
    inside = np.all((T0.min(1) >= lo) & (T0.max(1) <= hi), axis=1)       # whole faces need no clipping
    tris = [tuple(t) for t in T0[inside]]
    for f in F[~inside]:
        poly = [V[i] for i in f]
        for ax in range(3):
            for sgn, lim in ((1., lo[ax]), (-1., hi[ax])):        # keep sgn * (x[ax] - lim) >= 0
                if not poly:
                    break
                out = []
                for k in range(len(poly)):
                    a, b = poly[k], poly[(k + 1) % len(poly)]
                    da, db = sgn * (a[ax] - lim), sgn * (b[ax] - lim)
                    if da >= 0:
                        out.append(a)
                    if (da >= 0) != (db >= 0):
                        out.append(a + (b - a) * (da / (da - db)))
                poly = out
        for k in range(1, len(poly) - 1):
            tris.append((poly[0], poly[k], poly[k + 1]))
    if not tris:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    T = np.asarray(tris, float)
    return T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3)


def surface_tree(mesh, spacing=0.0004):
    """A KD-tree over dense samples of a mesh's surface (and its vertices): nearest-sample distances stand in for exact
    point-to-surface distances (error under `spacing`), a hundred times faster than exact closest points."""
    import trimesh
    from scipy.spatial import cKDTree
    n = int(np.clip(mesh.area / spacing ** 2, 5000, 600000))
    P, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    return cKDTree(np.concatenate([P, mesh.vertices]))


# The grasped part is the feature part's rigid group (a handle with its door and mounts). Whoever holds the feature part
# registers its group once; measure(part=that part) then splits what is inside the hand by the feature part (as the
# pipeline repaired it) together with the group's parts, by exact distance: a sample tree over a whole door is about 1 mm
# coarse (its sample cap), too coarse for part_tol.
_GROUPS = {}


def register_group(part, group):
    """Make measure(part=part) split by `part` + `group` (a trimesh of the rigid group); group None: nothing registered."""
    if group is None:
        return
    import trimesh
    import open3d as o3d
    U = trimesh.util.concatenate([part, group])
    c = np.asarray(U.vertices, float).mean(0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((np.asarray(U.vertices, float) - c).astype(np.float32)),
                        o3d.core.Tensor(np.asarray(U.faces).astype(np.uint32)))
    _GROUPS[id(part)] = (part, U, scene, c)


def grasped_mesh(part):
    """The grasped part as registered: the feature part + its rigid group, else the part itself."""
    g = _GROUPS.get(id(part))
    return g[1] if g is not None and g[0] is part else part


def _on_group(g, P, tol):
    import open3d as o3d
    if not len(P):
        return np.zeros(0, bool)
    d = g[2].compute_distance(o3d.core.Tensor((np.asarray(P, float) - g[3]).astype(np.float32))).numpy()
    return d <= tol


def measure(hand_V, hand_F, obj_V, obj_F, part=None, spacing=0.0008, part_tol=0.001, device='cpu', part_tree=None):
    """Hand-first measures of one hand against the object (world metres; depths and counts reported in mm / counts)."""
    import trimesh
    from fulldexart.grasp_synthesis.validation_geometry import gwn
    grp = _GROUPS.get(id(part)) if part is not None else None
    if grp is not None and grp[0] is not part:
        grp = None
    hand_V = np.asarray(hand_V, float)
    Fn = object_near(np.asarray(obj_V, float), np.asarray(obj_F, np.int64), hand_V)
    out = dict(in_part_mm=0., in_other_mm=0., in_part_n=0, in_other_n=0, cuts_part=0, cuts_other=0, near_faces=int(len(Fn)))
    if not len(Fn):
        return out
    lo, hi = hand_V.min(0) - 0.002, hand_V.max(0) + 0.002
    Vd, Fd = clip_to_box(obj_V, Fn, lo, hi)                # every face cut down to the hand's neighbourhood
    if not len(Fd):
        return out
    obj = trimesh.Trimesh(Vd, Fd, process=False)
    area = float(obj.area)
    n = int(np.clip(area / spacing ** 2, 2000, 400000))
    S, fi = trimesh.sample.sample_surface(obj, n, seed=0)
    S = np.concatenate([S, obj.vertices[np.unique(Fd)]])     # the vertices too: thin features between samples
    S = S[np.all((S >= lo) & (S <= hi), axis=1)]
    Vc, Fc = cap_hand(hand_V, hand_F)
    is_part = None
    if grp is not None:                              # the feature part + its rigid group, exact distances
        is_part = _on_group(grp, S, part_tol)
    elif part is not None and part_tree is None:
        part_tree = surface_tree(part)
    if grp is None and part_tree is not None and len(S):
        # only 'within part_tol' matters: the bounded query prunes the samples far from the part rather than walking most
        # of the part's dense tree for each of them
        is_part = part_tree.query(S, distance_upper_bound=part_tol * 1.01)[0] <= part_tol
    if len(S):
        w = gwn(S, Vc, Fc, device=device)
        ins = w > 0.5
        if ins.any():
            hand = trimesh.Trimesh(Vc, Fc, process=False)
            depth = surface_tree(hand).query(S[ins])[0] * 1000
            ip = is_part[ins] if is_part is not None else np.zeros(int(ins.sum()), bool)
            if ip.any():
                out.update(in_part_mm=round(float(depth[ip].max()), 2), in_part_n=int(ip.sum()))
            if (~ip).any():
                out.update(in_other_mm=round(float(depth[~ip].max()), 2), in_other_n=int((~ip).sum()))
            out['inside_points'] = S[ins]
            out['inside_is_part'] = ip
    # edge cuts: hand edges crossing object triangles
    E = np.unique(np.sort(np.concatenate([hand_F[:, [0, 1]], hand_F[:, [1, 2]], hand_F[:, [2, 0]]]), axis=1), axis=0)
    a, b = hand_V[E[:, 0]], hand_V[E[:, 1]]
    d = b - a; L = np.linalg.norm(d, axis=1); d = d / np.maximum(L, 1e-12)[:, None]
    try:
        loc, ray, tri = obj.ray.intersects_location(a, d, multiple_hits=True)
        hit = np.linalg.norm(loc - a[ray], axis=1) <= L[ray]
        ray, loc = ray[hit], loc[hit]
        if len(ray):
            on_part = (_on_group(grp, loc, part_tol) if grp is not None else
                       (part_tree.query(loc, distance_upper_bound=part_tol * 1.01)[0] <= part_tol) if part_tree is not None else np.zeros(len(ray), bool))
            out['cuts_part'] = int(len(np.unique(ray[on_part])))
            out['cuts_other'] = int(len(np.unique(ray[~on_part])))
    except Exception as exc:  # noqa: BLE001
        out['cuts_error'] = f'{type(exc).__name__}: {str(exc)[:80]}'
    return out
