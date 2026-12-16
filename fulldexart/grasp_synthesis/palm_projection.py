"""The grasp's palm projected onto the part: the placement's palm coverage.

The palm = the hand surface the grasp's own annotation puts on its primitive: the template hand (grasp['params'], the
annotation's canonical frame) against its annotated primitive (grasp['prims'], primitive_sdf.sdf, the annotation's own
contact test): the vertices within TOUCH_PRIM_MM (world) whose outward normal faces the primitive. The five fingertip pads
of a duck wrap, the finger pads and the palm of a hook, the thumb and the index's side of a lateral pinch. Each palm vertex
belongs to the virtual finger whose regions hold it (vertices outside every virtual finger are left out: the annotation
names the grasping parts).

Projection (on a placed hand): from each palm vertex along its outward normal, or tilted from it by up to CONE_DEG (a pad
rolls onto a rod or an edge as it closes), the nearest part face that faces back (normals at least 120 deg apart) within
REACH_MM; the gap t, negative down to BEHIND_MM behind the skin (a pad pressed into the part). A vertex lands with weight 1
up to LAND_MM (a pad's compliance), exp(-((t - LAND_MM) / SIGMA_MM)^2) beyond (6 mm: 0.78, 10: 0.37, 15: 0.07; a pad the
closing or the grasp optimization can still bring in counts some), 0 without a facing hit: off the part's end, past its
edge, or facing away. A virtual finger's coverage is the area-weighted mean over its palm vertices; the placement's
coverage the geometric mean over the virtual fingers (each must land: a thumb alone is not a pinch). The coverage is a
share of the grasp's own palm, not an area: a palm or an unused finger on the part earns nothing.
"""
import numpy as np
import torch

TOUCH_PRIM_MM = 3.          # the template's palm: within this of its primitive (world mm)
LAND_MM = 2.
SIGMA_MM = 8.
REACH_MM = 20.
CONE_DEG = 20.            # the projection's tilt from the normal (6 rays around it, and the normal)
BEHIND_MM = 3.
FACE_COS = -0.5
COV_MIN = 0.05              # the coverage floor in -log(coverage) (a 3.0 energy at most)


def vertex_normals(V, F):
    """Area-weighted outward vertex normals of a closed-ish hand mesh (a mirrored hand's faces wind inward: flipped)."""
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    # signed volume (x 6) about the hand's own centroid: the hand is open at the wrist, so about the world origin (scenes
    # sit ~19 m from it) the missing cap's share swamps the sign
    if np.einsum('ij,ij->', V[F[:, 0]] - V.mean(0), fn) < 0:   # < 0: inward winding (a mirrored hand)
        fn = -fn
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def vertex_areas(V, F):
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    out = np.zeros(len(V))
    for k in range(3):
        np.add.at(out, F[:, k], a / 3.)
    return out


def template_palm(grasp, J, device):
    """dict(ids, vf, w, regions, names): the grasp's palm on the template (see the module docstring)."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as PS
    prm = grasp['params']
    h = dict(betas=np.asarray(prm['betas'], np.float32), global_orient=np.asarray(prm['global_orient'], np.float32),
             hand_pose=np.asarray(prm['hand_pose'], np.float32), transl=np.asarray(prm['transl'], np.float32),
             scale=float(prm.get('scale', 1.) or 1.), is_rhand=bool(prm.get('is_rhand', True)))
    with torch.no_grad():
        V = J.K.mano_forward(h, device)[0].detach().cpu().numpy().astype(float)
    F = np.asarray(J.K.mano_faces(h, device), np.int64)
    vn = vertex_normals(V, F)
    s = h['scale']
    best_d, best_g = None, None
    for prim in grasp.get('prims') or []:
        P = torch.tensor(V, dtype=torch.float32, device=device, requires_grad=True)
        d = PS.sdf(P, prim)
        g, = torch.autograd.grad(d.sum(), P)
        d = d.detach().cpu().numpy() / s * 1000.
        g = g.cpu().numpy()
        if best_d is None:
            best_d, best_g = d, g
        else:
            closer = np.abs(d) < np.abs(best_d)
            best_d = np.where(closer, d, best_d); best_g = np.where(closer[:, None], g, best_g)
    if best_d is None:
        raise ValueError('the grasp has no annotated primitive')
    palm = (np.abs(best_d) <= TOUCH_PRIM_MM) & ((vn * best_g).sum(1) < -0.3)
    rov = np.asarray(J.HR.region_of_vertex())
    vfs = grasp.get('virtual_fingers') or []
    vf_of_region = {}
    for i, vf in enumerate(vfs):
        for r in vf.get('regions') or []:
            vf_of_region.setdefault(int(r), i)
    ids = np.flatnonzero(palm)
    vf = np.array([vf_of_region.get(int(rov[i]), -1) for i in ids], int)
    keep = vf >= 0
    ids, vf = ids[keep], vf[keep]
    if not len(ids):
        raise ValueError('no palm vertex inside a virtual finger')
    names = {int(m['id']): str(m.get('name') or '') for m in J.HR.regions()}
    return dict(ids=ids, vf=vf, w=vertex_areas(V, F)[ids], regions=[names.get(int(rov[i]), '') for i in ids],
                vf_names=[str(v.get('name') or i) for i, v in enumerate(vfs)], opp=opposition_partners(grasp))


def opposition_partners(grasp):
    """{virtual finger: [the virtual fingers it is opposed to]} from the annotation's oppositions (each naming >= 2 of the
    current virtual fingers, as oppositions.normalize keeps them)."""
    n = len(grasp.get('virtual_fingers') or [])
    out = {}
    for o in grasp.get('oppositions') or []:
        vs = sorted({int(v) for v in (o.get('vfs') or []) if 0 <= int(v) < n})
        if len(vs) < 2:
            continue
        for v in vs:
            out.setdefault(v, set()).update(u for u in vs if u != v)
    return {k: sorted(v) for k, v in out.items()}


class Projector:
    """Rays from a placed hand's palm onto one part (embree when trimesh has it)."""

    def __init__(self, part):
        import trimesh
        self.part = part
        self.fn = np.asarray(part.face_normals, float)
        # rays in the part's own frame: embree works in float32, and scenes sit ~19 m from the world origin
        self.c = np.asarray(part.vertices, float).mean(0)
        local = trimesh.Trimesh(np.asarray(part.vertices, float) - self.c, np.asarray(part.faces, np.int64), process=False)
        try:
            from trimesh.ray.ray_pyembree import RayMeshIntersector
            self.ray = RayMeshIntersector(local)
        except Exception:  # noqa: BLE001
            self.ray = trimesh.ray.ray_triangle.RayMeshIntersector(local)

    def gaps_mm(self, X, N, return_points=False, return_normals=False):
        """Per point, the gap (mm) to the nearest part face facing back along N or tilted from it by up to CONE_DEG
        (inf: none within REACH_MM); with return_points also where it lands (world; nan without a hit); return_normals
        adds the landed face's outward normal."""
        X = np.asarray(X, float) - self.c; N = np.asarray(N, float)
        gap = np.full(len(X), np.inf)
        hit = np.full((len(X), 3), np.nan)
        hnrm = np.full((len(X), 3), np.nan)
        if not len(X):
            return ((gap, hit, hnrm) if return_normals else (gap, hit)) if return_points else gap
        # the cone's rays: the normal and 6 directions tilted by CONE_DEG around it
        a = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1., 0., 0.]]), np.array([[0., 1., 0.]]))
        e1 = np.cross(N, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(N, e1)
        ct, st = np.cos(np.radians(CONE_DEG)), np.sin(np.radians(CONE_DEG))
        D = [N] + [ct * N + st * (np.cos(phi) * e1 + np.sin(phi) * e2) for phi in np.radians(np.arange(0., 360., 60.))]
        D = np.concatenate(D); idx = np.tile(np.arange(len(X)), len(D) // len(X))
        O = X[idx] - BEHIND_MM * 1e-3 * D
        loc, ri, tri = self.ray.intersects_location(O, D, multiple_hits=True)
        if len(ri):
            t = ((loc - O[ri]) * D[ri]).sum(1) * 1000. - BEHIND_MM
            ok = ((self.fn[tri] * D[ri]).sum(1) <= FACE_COS) & (t <= REACH_MM) & (t >= -BEHIND_MM)
            np.minimum.at(gap, idx[ri[ok]], t[ok])
            if return_points and ok.any():
                o = np.argsort(t[ok])[::-1]                      # nearest last: it wins the assignment
                hit[idx[ri[ok]][o]] = loc[ok][o] + self.c
                hnrm[idx[ri[ok]][o]] = self.fn[tri[ok]][o]
        return ((gap, hit, hnrm) if return_normals else (gap, hit)) if return_points else gap


def landing(gap_mm):
    g = np.asarray(gap_mm, float)
    w = np.exp(-(np.maximum(g - LAND_MM, 0.) / SIGMA_MM) ** 2)
    return np.where(np.isfinite(g), w, 0.)


def coverage(palm, V, F, projector):
    """dict(coverage, per_vf, gap_mm per palm vertex, landing per palm vertex, ...) of a placed hand (world V): each virtual
    finger's landed share of its palm area, the coverage their geometric mean."""
    V = np.asarray(V, float)
    vn = vertex_normals(V, F)
    ids = palm['ids']
    gap, hit, hnrm = projector.gaps_mm(V[ids], vn[ids], return_points=True, return_normals=True)
    w = landing(gap)
    per = {}
    for k in np.unique(palm['vf']):
        m = palm['vf'] == k
        per[int(k)] = float((w[m] * palm['w'][m]).sum() / max(palm['w'][m].sum(), 1e-12))
    cov = float(np.exp(np.mean(np.log(np.maximum(list(per.values()), COV_MIN))))) if per else 0.
    return dict(coverage=cov, per_vf=per, gap_mm=gap, landing=w, hit=hit, normals=vn[ids], hit_normal=hnrm, squeeze=None)


def energy(cov, weight=1.):
    """The seat energy's projection term: -weight x log(coverage), floored at COV_MIN."""
    return float(weight) * -float(np.log(max(float(cov), COV_MIN)))
