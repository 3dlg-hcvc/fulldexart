"""Analytic signed-distance functions for the parametric primitives (torch,
differentiable). Convention: SDF < 0 inside, > 0 outside, 0 on the surface.

Used by the editor to (a) detect hand<->primitive contact, (b) forbid
penetration, and (c) limit hand motion by contact (project the hand back onto /
out of the surface after every edit).
"""
import numpy as np
import torch


def _t(x, device, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=device)


def _axis_frame(axis, device):
    a = _t(axis, device)
    a = a / a.norm()
    z = _t([0.0, 0.0, 1.0], device)
    e1 = torch.cross(a, z, dim=0)
    if e1.norm() < 1e-6:
        e1 = torch.cross(a, _t([0.0, 1.0, 0.0], device), dim=0)
    e1 = e1 / e1.norm()
    e2 = torch.cross(a, e1, dim=0)
    return a, e1, e2


def sdf_sphere(P, prim, device=None):
    device = device or P.device
    c = _t(prim["center"], device)
    r = float(prim["radius"])
    return (P - c).norm(dim=-1) - r


def _capped_cylinder(P, center, axis, radius, height, device, frame=None):
    a, e1, e2 = _axis_frame(axis, device) if frame is None else frame
    c = _t(center, device)
    d = P - c
    z = d @ a
    x = torch.sqrt((d @ e1) ** 2 + (d @ e2) ** 2 + 1e-12)
    dr = x - radius
    dz = z.abs() - 0.5 * height
    outside = torch.sqrt(torch.clamp(dr, min=0) ** 2 + torch.clamp(dz, min=0) ** 2 + 1e-12)
    inside = torch.clamp(torch.maximum(dr, dz), max=0.0)
    return outside + inside


def sdf_cylinder(P, prim, device=None):
    device = device or P.device
    return _capped_cylinder(P, prim["center"], prim["axis"],
                            float(prim["radius"]), float(prim["height"]), device, prim.get("_frame"))


def sdf_disk(P, prim, device=None):
    return sdf_cylinder(P, prim, device)  # disk is a flat capped cylinder


def sdf_box(P, prim, device=None):
    device = device or P.device
    c = _t(prim["center"], device)
    R = _t(prim["rotation"], device)          # rows = principal axes
    half = _t(prim["half_extents"], device)
    local = (P - c) @ R.t()                   # world -> local (matches fit_box)
    q = local.abs() - half
    outside = torch.clamp(q, min=0).norm(dim=-1)
    if prim.get("_prepared"):
        # Match max's first-axis tie rule without a scatter in backward.
        inside = torch.clamp(q[torch.arange(len(q), device=device), q.argmax(-1)], max=0.0)
    else:
        inside = torch.clamp(q.max(dim=-1).values, max=0.0)
    return outside + inside


def sdf_cone(P, prim, device=None):
    """Capped cone / frustum (Inigo Quilez), base radius rb at base_center,
    top radius rt at base_center + axis*height."""
    device = device or P.device
    a = _t(prim["base_center"], device)
    axis = _t(prim["axis"], device); axis = axis / axis.norm()
    h = float(prim["height"])
    b = a + axis * h
    ra, rb = float(prim["radius_base"]), float(prim["radius_top"])
    ba = b - a
    baba = (ba * ba).sum()
    pa = P - a
    paba = (pa @ ba) / baba
    x = torch.sqrt(torch.clamp((pa * pa).sum(-1) - paba * paba * baba, min=1e-12))
    cax = torch.clamp(x - torch.where(paba < 0.5, _t(ra, device), _t(rb, device)), min=0)
    cay = (paba - 0.5).abs() - 0.5
    rba = rb - ra
    k = rba * rba + baba
    f = torch.clamp((rba * (x - ra) + paba * baba) / k, 0, 1)
    cbx = x - ra - f * rba
    cby = paba - f
    s = torch.where((cbx < 0) & (cay < 0), _t(-1.0, device), _t(1.0, device))
    return s * torch.sqrt(torch.minimum(cax * cax + cay * cay * baba,
                                        cbx * cbx + cby * cby * baba) + 1e-12)


def sdf_plane(P, prim, device=None):
    """Finite flat sheet: a rectangle at `center`, with `normal`, in-plane
    `u_axis` and half-sizes [hu, hv]; a small fixed thickness makes it a thin
    two-sided slab so contact works from either side."""
    device = device or P.device
    c = _t(prim["center"], device)
    n = _t(prim["normal"], device); n = n / (n.norm() + 1e-9)
    u = _t(prim["u_axis"], device)
    u = u - (u @ n) * n
    u = u / (u.norm() + 1e-9)
    v = torch.cross(n, u, dim=0)
    hu, hv = float(prim["half_sizes"][0]), float(prim["half_sizes"][1])
    th = float(prim.get("thickness", 0.004))
    d = P - c
    local = torch.stack([d @ u, d @ v, d @ n], dim=-1)
    q = local.abs() - torch.tensor([hu, hv, th], dtype=torch.float32, device=device)
    outside = torch.clamp(q, min=0).norm(dim=-1)
    inside = torch.clamp(q.max(dim=-1).values, max=0.0)
    return outside + inside


def _closest_point_on_tris(P, tris):
    """Closest point on each triangle for each point (Ericson region tests).

    P: (N,3)  tris: (T,3,3)  ->  (N,T,3) closest points (torch, no further
    dependencies), for an in-process mesh SDF.
    """
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]      # (T,3)
    ab, ac = b - a, c - a
    Pp = P[:, None, :]                                # (N,1,3)
    ap = Pp - a[None]                                 # (N,T,3)
    d1 = (ab[None] * ap).sum(-1); d2 = (ac[None] * ap).sum(-1)
    bp = Pp - b[None]
    d3 = (ab[None] * bp).sum(-1); d4 = (ac[None] * bp).sum(-1)
    cp_ = Pp - c[None]
    d5 = (ab[None] * cp_).sum(-1); d6 = (ac[None] * cp_).sum(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    denom = torch.where(denom.abs() < 1e-12, torch.full_like(denom, 1e-12), denom)
    v = vb / denom; w = vc / denom
    closest = a[None] + v[..., None] * ab[None] + w[..., None] * ac[None]

    def _sel(mask, cp_region, base):
        return torch.where(mask[..., None], cp_region, base)

    denom_ab = torch.where((d1 - d3).abs() < 1e-12, torch.full_like(d1, 1e-12), d1 - d3)
    t_ab = (d1 / denom_ab).clamp(0, 1)
    closest = _sel((vc <= 0) & (d1 >= 0) & (d3 <= 0),
                   a[None] + t_ab[..., None] * ab[None], closest)
    denom_ac = torch.where((d2 - d6).abs() < 1e-12, torch.full_like(d2, 1e-12), d2 - d6)
    t_ac = (d2 / denom_ac).clamp(0, 1)
    closest = _sel((vb <= 0) & (d2 >= 0) & (d6 <= 0),
                   a[None] + t_ac[..., None] * ac[None], closest)
    denom_bc = (d4 - d3) + (d5 - d6)
    denom_bc = torch.where(denom_bc.abs() < 1e-12, torch.full_like(denom_bc, 1e-12), denom_bc)
    t_bc = ((d4 - d3) / denom_bc).clamp(0, 1)
    closest = _sel((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
                   b[None] + t_bc[..., None] * (c - b)[None], closest)
    closest = _sel((d1 <= 0) & (d2 <= 0), a[None].expand_as(closest), closest)
    closest = _sel((d3 >= 0) & (d4 <= d3), b[None].expand_as(closest), closest)
    closest = _sel((d6 >= 0) & (d5 <= d6), c[None].expand_as(closest), closest)
    return closest


def mesh_tris(verts, faces, device=None):
    """Precompute (tris (T,3,3), tri_normals (T,3)) once for repeated SDF eval."""
    device = device or (verts.device if torch.is_tensor(verts) else "cpu")
    V = _t(verts, device); F = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=device)
    tris = V[F]                                        # (T,3,3)
    n = torch.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0], dim=-1)
    n = n / (n.norm(dim=-1, keepdim=True) + 1e-12)
    return tris, n


def nearest_surface_mesh(P, tris, tri_normals, chunk=4096, return_face_indices=False):
    """For each point in P return (closest_point, face_normal, signed_dist).

    signed_dist = dot(P - closest, face_normal); negative => inside. The
    triangle argmin is detached (selection), gradients flow through P only.
    Face-chunked to bound the (N,T) memory for large meshes.
    """
    if P.dtype != torch.float32:
        P = P.float()
    best_cp, best_idx = closest_mesh_points(P, tris, chunk)
    n = tri_normals[best_idx]                                     # (N,3)
    signed = ((P - best_cp) * n).sum(-1)                          # (N,)
    if return_face_indices:
        return best_cp, n, signed, best_idx
    return best_cp, n, signed


def closest_mesh_points(P, tris, chunk=4096):
    """Closest points and face IDs, without normal and signed-distance calculations."""
    T = tris.shape[0]
    best_d2 = None; best_cp = None; best_idx = None
    for s in range(0, T, chunk):
        tb = tris[s:s + chunk]
        cps = _closest_point_on_tris(P, tb)                       # (N,t,3)
        d2 = ((P[:, None, :] - cps) ** 2).sum(-1)                 # (N,t)
        j = torch.argmin(d2, dim=1)                               # (N,)
        ar = torch.arange(P.shape[0], device=P.device)
        d2j = d2[ar, j]; cpj = cps[ar, j]
        if best_d2 is None:
            best_d2, best_cp, best_idx = d2j, cpj, j + s
        else:
            take = d2j < best_d2
            best_d2 = torch.where(take, d2j, best_d2)
            best_cp = torch.where(take[:, None], cpj, best_cp)
            best_idx = torch.where(take, j + s, best_idx)
    return best_cp, best_idx


def mesh_winding_inside(P, tris, chunk=512):
    """Classify points against a closed triangle mesh by generalized winding.

    The classification is intentionally detached: closest-surface distance supplies
    the optimization gradient, while winding supplies a robust sign for nonconvex
    molded proxies. A nearest-face normal is not a valid global inside test and can
    label an exterior point as deeply penetrating whenever the surface bends.
    """
    points = P.detach()
    winding = torch.zeros(len(points), dtype=points.dtype, device=points.device)
    for start in range(0, len(tris), chunk):
        triangle = tris[start:start + chunk].detach()
        a = triangle[None, :, 0] - points[:, None]
        b = triangle[None, :, 1] - points[:, None]
        c = triangle[None, :, 2] - points[:, None]
        la = a.norm(dim=-1).clamp_min(1e-12)
        lb = b.norm(dim=-1).clamp_min(1e-12)
        lc = c.norm(dim=-1).clamp_min(1e-12)
        numerator = (a * torch.cross(b, c, dim=-1)).sum(-1)
        denominator = (
            la * lb * lc
            + (a * b).sum(-1) * lc
            + (b * c).sum(-1) * la
            + (c * a).sum(-1) * lb
        )
        winding += (2.0 * torch.atan2(numerator, denominator)).sum(dim=1)
    return winding.abs() > (2.0 * np.pi)


def nearest_surface_mesh_closed(P, tris, tri_normals, chunk=4096):
    """Closest surface data with a winding-number sign for a closed mesh."""
    closest, normal, local_signed = nearest_surface_mesh(
        P, tris, tri_normals, chunk=chunk)
    distance = (P - closest).norm(dim=-1)
    # An actual interior point of a consistently wound closed mesh normally has a
    # negative nearest-face sign. Winding is only needed to reject false negatives
    # caused by nonconvex folds, which avoids evaluating solid angles for the large
    # majority of clearly exterior hand vertices.
    candidate = local_signed.detach() < 0
    inside = torch.zeros(len(P), dtype=torch.bool, device=P.device)
    if bool(candidate.any()):
        inside[candidate] = mesh_winding_inside(P[candidate], tris)
    signed = torch.where(inside, -distance, distance)
    return closest, normal, signed


SDF = {"sphere": sdf_sphere, "cylinder": sdf_cylinder, "disk": sdf_disk,
       "box": sdf_box, "cone": sdf_cone, "plane": sdf_plane}


def sdf(P, prim, device=None):
    """Signed distance of points P (...,3) to the primitive (dict with 'type')."""
    if P.dtype != torch.float32:
        P = P.float()
    return SDF[prim["type"]](P, prim, device)

def prepare_primitive(prim, device):
    """Move fixed geometry to the solver device once, including cylinder axes."""
    p = dict(prim, _prepared=True)
    for key in ("center", "rotation", "half_extents"):
        if key in p and p[key] is not None:
            p[key] = _t(p[key], device)
    if p["type"] in ("cylinder", "disk"):
        p["_frame"] = _axis_frame(p["axis"], device)
    return p
