"""Do a hand's annotated oppositions hold on the geometry?

For every opposition of the annotated grasp (its virtual fingers' painted patches), and every pair of its members: the
segment between the two patch centroids (area-weighted, on the placed hand) must pass through the grasped part, i.e. the
part lies between the opposing patches. Per pair the audit also records whether each patch centroid lies inside the part
(penetrating), its distance to the part and the friction-cone angles at the closest surface points.

Inside test: a watertight part's own containment; an open part's material (material_inside): its generalized winding
number and the whole object's field agree, within a pad's touch of the part.
"""
import numpy as np
import torch
import trimesh

from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
from fulldexart.grasp_synthesis.grasp_taxonomy import oppositions as OPP

ANTIPODAL_DEG, TOUCH_MM = 40.0, 3.0         # friction cone half-angle (mu ~ 0.84); a pad touching


def patch_centroids(V, F, faces):
    tri = V[F[faces]]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    w = area / max(area.sum(), 1e-12)
    return (tri.mean(1) * w[:, None]).sum(0)


def crossings(part, a, b):
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return 0
    loc, _ray, _tri = part.ray.intersects_location([a], [d / L], multiple_hits=True)
    if not len(loc):
        return 0
    t = (loc - a) @ (d / L)
    return int(((t > 1e-5) & (t < L - 1e-5)).sum())


def material_inside(part, X, dist, field, device):
    """Inside the part's material: its own winding number (open shells read high too) and the object's field agree, and
    the point is within a pad's touch of the part."""
    from fulldexart.grasp_synthesis.placement import part_winding
    w = part_winding(X, np.asarray(part.vertices, float), np.asarray(part.faces, np.int64), device)
    ins = (w > 0.5) & (np.asarray(dist) <= TOUCH_MM / 1000.)
    if field is not None:
        with torch.no_grad():
            sd = field.signed_distance(torch.tensor(np.asarray(X, float), dtype=torch.float32, device=device)).cpu().numpy()
        ins &= sd < 0.
    return ins


def opposition_chip(part, V, F, grasp, labelled, field, device):
    """'k/n between, m/n antipodal' over the annotated oppositions' member pairs, or None when none are annotated.
    field: the whole object's field (the inside test on an open part, material_inside)."""
    pairs = audit(part, V, F, grasp, labelled, field, device)
    if not pairs:
        vfs = list(grasp.get('virtual_fingers') or [])
        opps = OPP.normalize(grasp.get('oppositions'), len(vfs))
        if not opps:
            return None
        # annotated, but a member virtual finger has no painted contact triangle on this hand: nothing to measure
        region = np.asarray(HR.region_of_vertex())
        bare = sorted({vfs[k].get('name', f'VF {k + 1}') for o in opps for k in o['vfs']
                       if not len(OPP.faces_of_vf(vfs[k], F, region, labelled))})
        return dict(n=0, between=0, antipodal=0, unpainted=bare)
    return dict(n=len(pairs), between=sum(p['between'] for p in pairs), antipodal=sum(p['antipodal'] for p in pairs))


def audit(part, V, F, grasp, labelled, field, device):
    """Each annotated opposition's member pairs on the placed hand (V, F): crossings of the part, inside, gaps, cone angles
    and whether the pair is antipodal."""
    region = np.asarray(HR.region_of_vertex())
    vfs = list(grasp.get('virtual_fingers') or [])
    out = []
    for opp in OPP.normalize(grasp.get('oppositions'), len(vfs)):
        patches = {k: OPP.faces_of_vf(vfs[k], F, region, labelled) for k in opp['vfs']}
        members = [k for k in opp['vfs'] if len(patches[k]) >= 1]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = (patch_centroids(V, F, patches[k]) for k in (members[i], members[j]))
                cp, dist, tri = trimesh.proximity.closest_point(part, np.stack([a, b]))
                inside = part.contains(np.stack([a, b])) if part.is_watertight else material_inside(part, np.stack([a, b]), dist,
                                                                                                    field, device)
                gap = dist * 1000
                n = crossings(part, a, b)
                normal = part.face_normals[tri]
                u = cp[1] - cp[0]
                u = u / (np.linalg.norm(u) + 1e-12)
                # |cos|: part meshes can be triangle soups with inconsistent winding, so a face normal's sign is arbitrary;
                # when the segment crosses the part ("between"), the inward side at each end is the one facing the other
                # contact, so the unsigned angle is the friction-cone test
                ang = [float(np.degrees(np.arccos(np.clip(abs(u @ normal[0]), 0, 1)))),
                       float(np.degrees(np.arccos(np.clip(abs(u @ normal[1]), 0, 1))))]
                out.append(dict(opposition=opp['name'], pair=[vfs[members[i]].get('name', str(members[i])),
                                                                vfs[members[j]].get('name', str(members[j]))],
                                crossings=n, between=bool(n >= 1 or inside.any()), inside=np.asarray(inside).tolist(),
                                gap_mm=gap.round(1).tolist(), separation_mm=round(float(np.linalg.norm(b - a) * 1000), 1),
                                cone_deg=[round(x, 1) for x in ang], inside_test='material' if not part.is_watertight else 'contains',
                                antipodal=bool((n >= 1 or inside.any()) and max(ang) <= ANTIPODAL_DEG and gap.max() <= TOUCH_MM)))
    return out
