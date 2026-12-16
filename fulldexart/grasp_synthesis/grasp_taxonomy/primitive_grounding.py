"""Ground an annotated (canonical-frame) grasp onto a real object.

A grasp template authors a MANO hand + parametric primitive(s) in an arbitrary
canonical frame (`scale`~5, primitive radius in canonical units). To apply that
grasp to a real Artiverse part we must:

  1. place the annotated grasp on the seed hand in WORLD (`similarity_from_seat`: a similarity S with the palms'
     orientation and scale, and the fingertips on the seed's fingertips),
  2. carry the annotated primitive(s) into world with S (`transform_primitive`),
  3. cut the local geometry the fingers actually wrap — a cube VOI around the hand
     — out of the object mesh (`extract_voi`), and
  4. mimic that geometry with a primitive of the SAME family: `fit_assembly_pose`
     robustly fits the family's pose+size to the VOI (gated so a bad fit can never
     do worse than the placement), the whole hand+primitive assembly moves rigidly onto
     the fitted pose, and the sizes are clamped to the grasp's annotated
     config-space range before the contact-preserving resize and molding.

Everything here is frame/geometry bookkeeping only; the contact re-solve lives in
`contact.solve_config_state` / `contact.solve_molded_proxy`.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K


# ---------------------------------------------------------------- root frames

_REST_ROOT = {}


def _rest_root(device="cpu", is_rhand=True):
    """MANO rest root-joint position (global_orient pivots about this point, not
    the origin), needed to transform params exactly under an external similarity."""
    key = (str(device), bool(is_rhand))
    if key not in _REST_ROOT:
        z = np.zeros(3, np.float32)
        _, J = K.mano_forward(dict(betas=np.zeros(10, np.float32), global_orient=z,
                                   hand_pose=np.zeros(45, np.float32), transl=z,
                                   scale=1.0, is_rhand=bool(is_rhand)), device)
        _REST_ROOT[key] = J[0].detach().cpu().numpy().astype(float)
    return _REST_ROOT[key]


def _umeyama(src, dst):
    """Similarity (s,R,t) with dst ~= s*R@src + t (Umeyama 1991)."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    Sig = Dc.T @ Sc / len(src)
    U, D, Vt = np.linalg.svd(Sig)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (Sc ** 2).sum() / len(src)
    s = float((D * np.diag(S)).sum() / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _palm_mask(device="cpu"):
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    reg = HR.region_of_vertex()
    palm_ids = [r["id"] for r in HR.regions() if r.get("kind") == "palm"]
    m = np.isin(reg, palm_ids)
    return m if m.any() else np.ones(len(reg), bool)


def similarity_from_palms(annot_params, world_hand_verts, device="cpu"):
    """Canonical->world similarity (s,R,t) that puts the annotated hand's PALM on the seed
    hand's, aligning the (rigid) palm vertices. Param-free on the world side: the world hand
    is given as vertices, and the palm is pose-independent so finger articulation does not
    matter."""
    Va, _ = K.mano_forward(annot_params, device)
    Va = Va.detach().cpu().numpy()
    Vw = np.asarray(world_hand_verts, float)
    m = _palm_mask(device)
    return _umeyama(Va[m], Vw[m])


def _align_axis_R(a, b):
    """Minimal rotation matrix taking unit vector a onto unit vector b."""
    a = a / (np.linalg.norm(a) + 1e-12); b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def similarity_from_seat(annot_params, world_hand_verts, device="cpu"):
    """Canonical->world placement of the template grasp on the seed hand: the orientation and scale align the palms
    (similarity_from_palms), and the translation puts the template's fingertips on the seed's (centroid of the five
    fingertip vertices; the best translation at that orientation). -> (s, R, t) with x_world = s * R @ x_canon + t."""
    s, R, _ = similarity_from_palms(annot_params, world_hand_verts, device)
    Va, _ = K.mano_forward(annot_params, device)
    Va = Va.detach().cpu().numpy()
    tips = list(K.TIP_VIDS.values())                            # the five MANO fingertip vertices
    Vw = np.asarray(world_hand_verts, float)
    tip_a = Va[tips].mean(0); tip_w = Vw[tips].mean(0)
    return s, R, tip_w - s * (R @ tip_a)


def apply_sim(P, s, R, t):
    P = np.asarray(P, float)
    return s * (P @ R.T) + t


def inverse_sim(P, s, R, t):
    P = np.asarray(P, float)
    return ((P - t) @ R) / s


def transform_params(params, s, R, t, device="cpu"):
    """Express MANO params so the hand's WORLD vertices become s*R@V + t exactly.
    hand_pose (relative joint rotations) is frame-invariant; scale'=s*scale and
    go'=R@go. transl carries the external translation PLUS a pivot correction,
    because MANO's global_orient rotates about the rest root joint j0r rather than
    the origin:  transl' = s*scale*(R@j0r - j0r) + s*R@transl + t."""
    if params.get('native_smplx_hand') is not None:
        if abs(float(s)-1.)>1e-8:raise ValueError('Cannot rescale the selected native SMPL-X hand')
        out=dict(params)
        rotation=Rotation.from_rotvec(np.asarray(params['global_orient']).reshape(3)).as_matrix()
        out['global_orient']=Rotation.from_matrix(R@rotation).as_rotvec().astype(np.float32)
        out['transl']=(R@np.asarray(params['transl'])+t).astype(np.float32)
        return out
    go = Rotation.from_rotvec(np.asarray(params["global_orient"], float).reshape(3))
    j0r = _rest_root(device, is_rhand=bool(params.get("is_rhand", True)))
    sc = float(params["scale"])
    out = dict(params)
    out["scale"] = s * sc
    out["global_orient"] = Rotation.from_matrix(R @ go.as_matrix()).as_rotvec().astype(np.float32)
    transl = np.asarray(params["transl"], float)
    out["transl"] = (s * sc * (R @ j0r - j0r) + s * (R @ transl) + t).astype(np.float32)
    out["hand_pose"] = np.asarray(params["hand_pose"], np.float32)
    out["betas"] = np.asarray(params["betas"], np.float32)
    return out


def transform_primitive(prim, s, R, t):
    """Carry a parametric primitive through similarity (s,R,t)."""
    p = dict(prim)
    if "center" in prim:
        p["center"] = apply_sim(np.asarray(prim["center"], float)[None], s, R, t)[0].tolist()
    if "base_center" in prim:  # cone
        p["base_center"] = apply_sim(np.asarray(prim["base_center"], float)[None], s, R, t)[0].tolist()
    if "axis" in prim:
        p["axis"] = (R @ np.asarray(prim["axis"], float)).tolist()
    for k in ("radius", "height", "radius_base", "radius_top", "thickness"):
        if k in prim:
            p[k] = float(prim[k]) * s
    if "half_extents" in prim:
        p["half_extents"] = (np.asarray(prim["half_extents"], float) * s).tolist()
    if "half_sizes" in prim:
        p["half_sizes"] = (np.asarray(prim["half_sizes"], float) * s).tolist()
    if "rotation" in prim:                       # rows = principal axes -> rotate each
        p["rotation"] = (np.asarray(prim["rotation"], float) @ R.T).tolist()
    if "normal" in prim:
        p["normal"] = (R @ np.asarray(prim["normal"], float)).tolist()
    if "u_axis" in prim:
        p["u_axis"] = (R @ np.asarray(prim["u_axis"], float)).tolist()
    return p


def reflect_primitive_about_plane(prim, point, normal):
    """Reflect a supported parametric primitive across an arbitrary plane.

    Handedness retargeting is an improper rigid transform, so it cannot be passed to
    :func:`transform_primitive`, whose rotation argument must be proper.  Primitive
    geometry is nevertheless closed under reflection.  Centres are reflected as
    points and axes as vectors.  A stored local frame becomes improper after the
    reflection; flipping one sign-symmetric local axis restores a proper frame while
    representing exactly the same cylinder, box, cone, disk, or plane geometry.
    This operation is category-independent and changes no dimensions.
    """
    point = np.asarray(point, float).reshape(3)
    normal = np.asarray(normal, float).reshape(3)
    normal /= np.linalg.norm(normal) + 1e-12
    reflection = np.eye(3) - 2.0 * np.outer(normal, normal)
    shift = point - reflection @ point
    output = dict(prim)
    for key in ("center", "base_center"):
        if key in prim:
            output[key] = (
                reflection @ np.asarray(prim[key], float) + shift).tolist()
    for key in ("axis", "normal", "u_axis"):
        if key in prim:
            output[key] = (reflection @ np.asarray(prim[key], float)).tolist()
    if "rotation" in prim:
        frame = np.asarray(prim["rotation"], float) @ reflection.T
        # All supported framed primitives are sign-symmetric in local axis zero.
        # Reversing that row restores det=+1 without changing their surface.
        frame[0] *= -1.0
        output["rotation"] = frame.tolist()
    return output


# ---------------------------------------------------------------- VOI

def _sample_surface(verts, faces, n=4000, seed=0):
    """Area-weighted surface samples of a triangle mesh (for size fitting)."""
    V = np.asarray(verts, float); F = np.asarray(faces)
    if len(F) == 0:
        return V.copy()
    tris = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    tot = area.sum()
    if tot <= 0:
        return V.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), size=n, p=area / tot)
    u = rng.random(n); v = rng.random(n)
    over = u + v > 1
    u[over] = 1 - u[over]; v[over] = 1 - v[over]
    a, b, c = tris[idx, 0], tris[idx, 1], tris[idx, 2]
    return a + u[:, None] * (b - a) + v[:, None] * (c - a)


def _sample_surface_with_normals(verts, faces, n=3000, seed=0):
    """Area-weighted surface samples + the (unit) face normal at each sample."""
    V = np.asarray(verts, float); F = np.asarray(faces)
    if len(F) == 0:
        return V.copy(), np.zeros_like(V)
    tris = V[F]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    fa = np.linalg.norm(fn, axis=1)
    area = 0.5 * fa
    tot = area.sum()
    if tot <= 0:
        return V.copy(), np.zeros_like(V)
    unit_fn = fn / np.maximum(fa[:, None], 1e-12)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), size=n, p=area / tot)
    u = rng.random(n); v = rng.random(n)
    over = u + v > 1
    u[over] = 1 - u[over]; v[over] = 1 - v[over]
    a, b, c = tris[idx, 0], tris[idx, 1], tris[idx, 2]
    P = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    return P, unit_fn[idx]


def _clip_poly_plane(poly, axis, bound, keep_ge):
    """Sutherland-Hodgman clip of a convex polygon (list of 3-vectors) against one
    axis-aligned half-space: keep coord[axis] >= bound (keep_ge) or <= bound."""
    out = []
    n = len(poly)
    for i in range(n):
        a = poly[i]; b = poly[(i + 1) % n]
        da = a[axis] - bound; db = b[axis] - bound
        ina = (da >= 0) if keep_ge else (da <= 0)
        inb = (db >= 0) if keep_ge else (db <= 0)
        if ina:
            out.append(a)
        if ina != inb:                                   # edge crosses the plane
            tt = da / (da - db)
            out.append(a + tt * (b - a))
    return out


def _clip_triangle_to_box(v0, v1, v2, lo, hi):
    """Clip one triangle to the axis-aligned box [lo,hi] via Sutherland-Hodgman
    against all 6 faces, then fan-triangulate the resulting (coplanar, convex)
    polygon. Returns a list of (3,3) triangles that lie exactly on the original
    triangle's plane — no re-triangulation artifacts, faithful to the surface."""
    poly = [np.asarray(v0, float), np.asarray(v1, float), np.asarray(v2, float)]
    for ax in range(3):
        poly = _clip_poly_plane(poly, ax, lo[ax], True)
        if len(poly) < 3:
            return []
        poly = _clip_poly_plane(poly, ax, hi[ax], False)
        if len(poly) < 3:
            return []
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def _primitive_observation_half_extent(prim, dim_ranges=None, margin=0.02,
                                       hand_span=None):
    """Primitive-local observation bounds using only geometric configuration."""
    ranges = dim_ranges or {}

    def upper(key, fallback):
        value = ranges.get(key)
        if value is None:
            return float(fallback)
        array = np.asarray(value, float)
        return float(array[-1] if array.ndim == 1 else np.max(array[..., -1]))

    typ = prim.get("type")
    if typ in ("cylinder", "disk"):
        current = np.array([prim["radius"], prim["radius"], 0.5 * prim["height"]])
        radius = upper("radius", prim["radius"])
        maximum = np.array([radius, radius, 0.5 * upper("height", prim["height"])])
    elif typ == "cone":
        current_radius = max(float(prim["radius_base"]), float(prim["radius_top"]))
        current = np.array([current_radius, current_radius, 0.5 * prim["height"]])
        radius = max(
            upper("radius_base", prim["radius_base"]),
            upper("radius_top", prim["radius_top"]))
        maximum = np.array([radius, radius, 0.5 * upper("height", prim["height"])])
    elif typ == "sphere":
        current = np.repeat(float(prim["radius"]), 3)
        radius = upper("radius", prim["radius"])
        maximum = np.repeat(radius, 3)
    elif typ == "box":
        current = np.asarray(prim["half_extents"], float)
        value = ranges.get("half_extents", prim["half_extents"])
        array = np.asarray(value, float)
        maximum = array[:, -1] if array.ndim == 2 else array
    elif typ == "plane":
        current = np.array([
            prim["half_sizes"][0], prim["half_sizes"][1],
            prim.get("thickness", 0.004)])
        value = ranges.get("half_sizes", prim["half_sizes"])
        array = np.asarray(value, float)
        in_plane = array[:, -1] if array.ndim == 2 else array
        thickness = upper("thickness", prim.get("thickness", 0.004))
        maximum = np.array([in_plane[0], in_plane[1], thickness])
    else:
        current = maximum = np.repeat(max(float(margin), 0.05), 3)
    contact_half = (0.5 * np.asarray(hand_span, float) + margin
                    if hand_span is not None else np.zeros(3))
    desired = np.maximum(1.25 * np.asarray(current, float), contact_half)
    desired = np.minimum(desired, np.asarray(maximum, float) + margin)
    return np.maximum(desired + float(margin), float(margin))


def extract_voi(object_verts, object_faces, hand_verts, pad_frac=0.35, min_pad=0.02,
                prim=None, dim_ranges=None):
    """Extract a connected local surface in a geometry-derived coordinate frame.

    When a grasp primitive is available, its frame and maximum configuration-space
    dimensions define the observation volume. Unlike a hand-centered world AABB,
    this keeps the complete observable cross-section around the latent part center
    while limiting unrelated geometry along the primitive axes. Original mesh
    connected components must also contain a face near the supplied hand/contact
    points. Without a primitive, the volume is the hand-centered world AABB.
    """
    V = np.asarray(object_verts, float); F = np.asarray(object_faces)
    H = np.asarray(hand_verts, float)
    if len(F) == 0:
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64),
                np.zeros((0, 3), np.float32))

    if prim is not None:
        anchor, frame = _primitive_frame(prim)
        center = (anchor + 0.5 * float(prim["height"]) * frame[2]
                  if prim.get("type") == "cone" else anchor)
        hand_diag = float(np.linalg.norm(np.ptp(H, axis=0))) if len(H) else 0.0
        margin = max(float(min_pad), float(pad_frac) * hand_diag * 0.25)
        hand_local = (H - center) @ frame.T if len(H) else np.zeros((0, 3))
        hand_span = np.ptp(hand_local, axis=0) if len(hand_local) else None
        half = _primitive_observation_half_extent(
            prim, dim_ranges, margin, hand_span=hand_span)
        local_vertices = (V - center) @ frame.T
        local_triangles = local_vertices[F]
        lo, hi = -half, half
    else:
        lo_world, hi_world = H.min(0), H.max(0)
        diag = float(np.linalg.norm(hi_world - lo_world))
        pad = max(pad_frac * diag, min_pad)
        lo, hi = lo_world - pad, hi_world + pad
        center = np.zeros(3)
        frame = np.eye(3)
        local_triangles = V[F]

    # Reject disconnected surfaces that have no face near a supplied contact point.
    # This is semantic-free: connectivity and Euclidean proximity are the only cues.
    allowed_faces = np.ones(len(F), dtype=bool)
    if len(H):
        try:
            import trimesh
            source = trimesh.Trimesh(V.copy(), F.copy(), process=False)
            source.merge_vertices()
            _, _, seed_faces = trimesh.proximity.ProximityQuery(source).on_surface(H)
            adjacency = [[] for _ in range(len(F))]
            for left, right in np.asarray(source.face_adjacency, int):
                adjacency[left].append(right); adjacency[right].append(left)
            allowed_faces[:] = False
            stack = list(set(np.asarray(seed_faces, int).tolist()))
            while stack:
                face_id = stack.pop()
                if allowed_faces[face_id]:
                    continue
                allowed_faces[face_id] = True
                stack.extend(adjacency[face_id])
        except Exception:
            allowed_faces[:] = True

    tmin = local_triangles.min(axis=1); tmax = local_triangles.max(axis=1)
    overlap = np.all((tmax >= lo) & (tmin <= hi), axis=1)
    cand = local_triangles[overlap & allowed_faces]
    clipped = []
    for tr in cand:
        clipped.extend(_clip_triangle_to_box(tr[0], tr[1], tr[2], lo, hi))
    if clipped:
        local_verts = np.asarray(clipped, float).reshape(-1, 3)
        vv = local_verts @ frame + center
        voi_faces = np.arange(len(vv), dtype=np.int64).reshape(-1, 3)
        voi_verts = vv
    else:
        # Nothing intersects the cube — the hand is not on the geometry (bad placement).
        # Return an EMPTY VOI rather than the whole object: all faces of a large object
        # would make the size fit + mold slow. An empty VOI keeps the annotated
        # primitive size and lets the caller detect the miss.
        voi_verts = np.zeros((0, 3), float); voi_faces = np.zeros((0, 3), np.int64)
    voi_points = _sample_surface(voi_verts, voi_faces)
    return voi_verts.astype(np.float32), voi_faces.astype(np.int64), voi_points.astype(np.float32)


def _three_cylinder_topology(radial=40, hseg=1):
    """Vertices+faces of a UNIT cylinder in the EXACT order THREE.CylinderGeometry
    emits (torso quads first -> top cap -> bottom cap), then rotateX(pi/2) so the axis
    is +Z. The template viewer builds primitive cylinders/cones this way,
    so `forbidden_faces` (face indices marked on the template) only map correctly onto a
    mesh with THIS ordering — NOT trimesh.creation.cylinder's. Unit: radius 1, height 1."""
    V = []; idx = 0; rows = []
    hh = 0.5
    for y in range(hseg + 1):
        row = []; v = y / hseg
        for x in range(radial + 1):
            th = (x / radial) * 2 * np.pi
            V.append((np.sin(th), -v + hh, np.cos(th))); row.append(idx); idx += 1
        rows.append(row)
    F = []
    for x in range(radial):
        for y in range(hseg):
            a, b = rows[y][x], rows[y + 1][x]; c, d = rows[y + 1][x + 1], rows[y][x + 1]
            F.append((a, b, d)); F.append((b, c, d))
    for top in (True, False):
        sign = 1 if top else -1; cstart = idx
        for _ in range(radial):
            V.append((0, hh * sign, 0)); idx += 1
        cend = idx
        for x in range(radial + 1):
            th = (x / radial) * 2 * np.pi
            V.append((np.sin(th), hh * sign, np.cos(th))); idx += 1
        for x in range(radial):
            c = cstart + x; i = cend + x
            F.append((i, i + 1, c) if top else (i + 1, i, c))
    V = np.asarray(V, float)
    V = np.column_stack([V[:, 0], -V[:, 2], V[:, 1]])            # rotateX(pi/2): axis Y -> Z
    return V, np.asarray(F, np.int64)


def studio_primitive_mesh(prim):
    """Trimesh whose FACE ORDER matches the template viewer's three.js geometry, so
    `forbidden_faces` index the correct triangles. Cylinders/cones use the replicated
    THREE.CylinderGeometry topology (radialSegments=40); other families fall back to
    convert_grasp.primitive_mesh (their template geometry is less index-sensitive)."""
    import trimesh
    typ = prim.get("type")
    if typ in ("cylinder", "disk", "cone"):
        V, F = _three_cylinder_topology(40)
        if typ == "cone":
            rb = float(prim.get("radius_base", prim.get("radius", 1.0)))
            rt = float(prim.get("radius_top", rb))
            # three.js cone uses CylinderGeometry(radius_top/radius_base,1,1,...): top scaled.
            scale_top = (rt / rb) if rb > 1e-9 else 1.0
            top = V[:, 2] > 0
            V = V.copy(); V[top, 0] *= scale_top; V[top, 1] *= scale_top
            radius = rb; height = float(prim.get("height", 1.0))
            center = np.asarray(prim.get("base_center", prim.get("center", [0, 0, 0])), float)
            axis = np.asarray(prim["axis"], float)
            # base_center is the base; three cyl is centred, so shift +axis*h/2 handled below
            V[:, 0] *= radius; V[:, 1] *= radius; V[:, 2] *= height
        else:
            radius = float(prim["radius"]); height = float(prim["height"])
            center = np.asarray(prim["center"], float); axis = np.asarray(prim["axis"], float)
            V = V.copy(); V[:, 0] *= radius; V[:, 1] *= radius; V[:, 2] *= height
        # A circular primitive is geometrically roll-invariant, but the placed hand
        # is not.  Instrumented optimizers may therefore serialize a complete frame;
        # preserve it when available rather than reconstructing an arbitrary radial
        # basis from the axis on every call.
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        if "rotation" in prim:
            Rm = np.asarray(prim["rotation"], float).T
        else:
            z = np.array([0, 0, 1.0]); vx = np.cross(z, axis); sN = np.linalg.norm(vx); cN = z @ axis
            Rm = np.eye(3)
            if sN > 1e-8:
                K_ = np.array([[0, -vx[2], vx[1]], [vx[2], 0, -vx[0]], [-vx[1], vx[0], 0]])
                Rm = np.eye(3) + K_ + K_ @ K_ * ((1 - cN) / sN ** 2)
            elif cN < 0:
                Rm = np.diag([1.0, -1.0, -1.0])
        if typ == "cone":
            center = center + axis * (0.5 * height)             # base_center -> centre
        Vw = V @ Rm.T + center
        return trimesh.Trimesh(Vw, F, process=False)
    from fulldexart.grasp_synthesis.grasp_taxonomy import convert_grasp as C
    return C.primitive_mesh({k: (np.asarray(v).tolist() if hasattr(v, "tolist") else v)
                             for k, v in prim.items()})


def crop_mesh_to_primitive_support(target_verts, target_faces, prim,
                                   padding_fraction=0.15):
    """Clip a surface mesh to a padded fitted-primitive support volume.

    The support is the primitive's oriented bounding box expanded independently
    along each local axis.  Clipping triangles, rather than merely selecting faces
    by centroid or vertex membership, prevents a single coarse triangle from
    carrying the bounds of an entire semantic part into the molding volume.

    This operation is deliberately family-independent: the fitted primitive only
    supplies a local frame and finite spatial support.  The returned surface may be
    open because it represents observed geometry, not a replacement solid.
    """
    import trimesh

    vertices = np.asarray(target_verts, float)
    faces = np.asarray(target_faces, np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("target_verts must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError("target_faces must have shape (M, 3) with M > 0")
    padding = np.asarray(padding_fraction, float)
    if padding.ndim == 0:
        padding = np.repeat(padding.reshape(1), 3)
    padding = np.broadcast_to(padding.reshape(-1), (3,)).astype(float)
    if np.any(padding < 0.0):
        raise ValueError("padding_fraction must be non-negative")

    anchor, frame = _primitive_frame(prim)
    source = studio_primitive_mesh(prim)
    source_local = (np.asarray(source.vertices, float) - anchor) @ frame.T
    local_lo = source_local.min(axis=0)
    local_hi = source_local.max(axis=0)
    local_center = 0.5 * (local_lo + local_hi)
    local_half = 0.5 * (local_hi - local_lo)
    # Keep the region slightly larger than the fitted primitive along every axis,
    # without tying radial padding to the length of an elongated primitive.
    local_half *= 1.0 + padding
    clip_lo = local_center - local_half
    clip_hi = local_center + local_half

    triangles = (vertices[faces] - anchor) @ frame.T
    output_vertices = []
    output_faces = []
    tolerance = 1e-10 * max(float(np.max(local_half)), 1.0)

    def clip_plane(polygon, axis, bound, keep_below):
        if len(polygon) == 0:
            return polygon
        clipped = []
        previous = polygon[-1]
        previous_value = previous[axis] - bound
        previous_inside = (previous_value <= tolerance if keep_below
                           else previous_value >= -tolerance)
        for current in polygon:
            current_value = current[axis] - bound
            current_inside = (current_value <= tolerance if keep_below
                              else current_value >= -tolerance)
            if current_inside != previous_inside:
                denominator = current[axis] - previous[axis]
                if abs(float(denominator)) > 1e-15:
                    fraction = (bound - previous[axis]) / denominator
                    clipped.append(previous + fraction * (current - previous))
            if current_inside:
                clipped.append(current)
            previous = current
            previous_inside = current_inside
        return clipped

    for triangle in triangles:
        polygon = [point.copy() for point in triangle]
        for axis in range(3):
            polygon = clip_plane(polygon, axis, clip_lo[axis], keep_below=False)
            polygon = clip_plane(polygon, axis, clip_hi[axis], keep_below=True)
            if len(polygon) < 3:
                break
        if len(polygon) < 3:
            continue
        world_polygon = [anchor + point @ frame for point in polygon]
        base_index = len(output_vertices)
        output_vertices.extend(world_polygon)
        for index in range(1, len(world_polygon) - 1):
            output_faces.append([base_index, base_index + index,
                                 base_index + index + 1])

    if not output_faces:
        raise ValueError("semantic surface does not intersect padded primitive support")
    clipped = trimesh.Trimesh(
        np.asarray(output_vertices, float), np.asarray(output_faces, np.int64),
        process=True)
    area_epsilon = max(float(np.prod(np.maximum(local_half, 1e-12))) ** (2.0 / 3.0),
                       1e-12) * 1e-12
    area_mask = np.asarray(clipped.area_faces) > area_epsilon
    if not np.all(area_mask):
        clipped.update_faces(area_mask)
        clipped.remove_unreferenced_vertices()
    if len(clipped.faces) == 0:
        raise ValueError("primitive-support crop contains only degenerate triangles")

    info = {
        "support_padding_fraction": (
            float(padding[0]) if np.allclose(padding, padding[0])
            else padding.astype(float).tolist()),
        "support_bounds_local_min": clip_lo.astype(float).tolist(),
        "support_bounds_local_max": clip_hi.astype(float).tolist(),
        "support_input_vertices": int(len(vertices)),
        "support_input_faces": int(len(faces)),
        "support_output_vertices": int(len(clipped.vertices)),
        "support_output_faces": int(len(clipped.faces)),
        "support_surface_area_fraction": float(
            clipped.area / max(float(trimesh.Trimesh(
                vertices, faces, process=False).area), 1e-12)),
    }
    return (np.asarray(clipped.vertices, np.float32),
            np.asarray(clipped.faces, np.int64), info)


def _closest_surface_points_tensors(query, triangles, point_chunk, face_chunk):
    import torch
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as psdf

    closest_chunks = []
    distance_chunks = []
    face_id_chunks = []
    with torch.no_grad():
        for point_start in range(0, len(query), int(point_chunk)):
            query_chunk = query[point_start:point_start + int(point_chunk)]
            best_distance_squared = None
            best_closest = None
            best_face = None
            for face_start in range(0, len(triangles), int(face_chunk)):
                triangle_chunk = triangles[face_start:face_start + int(face_chunk)]
                closest = psdf._closest_point_on_tris(query_chunk, triangle_chunk)
                distance_squared = (
                    query_chunk[:, None, :] - closest).square().sum(dim=-1)
                local_distance, local_face = distance_squared.min(dim=1)
                row = torch.arange(len(query_chunk), device=query.device)
                local_closest = closest[row, local_face]
                local_face = local_face + face_start
                if best_distance_squared is None:
                    best_distance_squared = local_distance
                    best_closest = local_closest
                    best_face = local_face
                else:
                    replace = local_distance < best_distance_squared
                    best_distance_squared = torch.where(
                        replace, local_distance, best_distance_squared)
                    best_closest = torch.where(
                        replace[:, None], local_closest, best_closest)
                    best_face = torch.where(replace, local_face, best_face)
            closest_chunks.append(best_closest.cpu())
            distance_chunks.append(best_distance_squared.clamp_min(0).sqrt().cpu())
            face_id_chunks.append(best_face.cpu())
    return (torch.cat(closest_chunks).numpy().astype(float),
            torch.cat(distance_chunks).numpy().astype(float),
            torch.cat(face_id_chunks).numpy().astype(np.int64))


class _SurfaceProximity:
    """Cached exact surface query with CUDA acceleration and CPU fallback."""

    def __init__(self, vertices, faces, device="cpu"):
        import torch
        import trimesh

        self.vertices = np.asarray(vertices, np.float32)
        self.faces = np.asarray(faces, np.int64)
        requested = str(device)
        self.use_torch = requested.startswith("cuda") and torch.cuda.is_available()
        self.device = requested if self.use_torch else "cpu"
        self.backend = "torch_cuda" if self.use_torch else "trimesh_cpu"
        self.query = None
        self.triangles = None
        if not self.use_torch:
            mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
            self.query = trimesh.proximity.ProximityQuery(mesh)
        else:
            vertices_t = torch.as_tensor(
                self.vertices, dtype=torch.float32, device=self.device)
            faces_t = torch.as_tensor(
                self.faces, dtype=torch.long, device=self.device)
            self.triangles = vertices_t[faces_t]

    def on_surface(self, points):
        if len(points) == 0:
            return (np.zeros((0, 3), float), np.zeros(0, float),
                    np.zeros(0, np.int64))
        if self.use_torch:
            import torch
            query = torch.as_tensor(
                np.asarray(points, np.float32), dtype=torch.float32,
                device=self.device)
            return _closest_surface_points_tensors(
                query, self.triangles, point_chunk=2048, face_chunk=2048)
        return self.query.on_surface(np.asarray(points, float))


def _select_mold_surface_candidate(metrics, target_scale):
    """Choose a closed proxy without mistaking its artificial closure for data.

    ``target -> candidate`` measures the only surface that was actually observed.
    ``candidate -> target`` necessarily includes an unobserved closure whenever the
    local object crop is open, so it is a compactness *guard*, not an equally strong
    fitting objective.  Candidates with a reverse-distance tail or mean far beyond
    the most compact available closure are rejected using fractions of the target's
    geometric scale.  Among the remaining candidates, observed-surface fidelity is
    primary and reverse distances have only a small tie-breaking cost.

    This policy is purely geometric: it has no primitive-family, object-category,
    contact-patch, or episode-specific cases.
    """
    if not metrics:
        raise ValueError("no molded-surface candidates")
    scale = max(float(target_scale), 1e-8)
    finite = [
        index for index, item in enumerate(metrics)
        if all(np.isfinite(float(item[key])) for key in (
            "target_to_candidate_mean", "target_to_candidate_p95",
            "candidate_to_target_mean", "candidate_to_target_p95"))
    ]
    if not finite:
        raise ValueError("all molded-surface candidate metrics are non-finite")

    compact_mean = min(
        float(metrics[index]["candidate_to_target_mean"]) for index in finite)
    compact_tail = min(
        float(metrics[index]["candidate_to_target_p95"]) for index in finite)
    mean_limit = compact_mean + 0.10 * scale
    tail_limit = compact_tail + 0.20 * scale
    eligible = []
    for index in finite:
        item = metrics[index]
        item["closure_mean_limit"] = float(mean_limit)
        item["closure_p95_limit"] = float(tail_limit)
        item["closure_compactness_pass"] = bool(
            float(item["candidate_to_target_mean"]) <= mean_limit
            and float(item["candidate_to_target_p95"]) <= tail_limit)
        item["observed_surface_score"] = float(
            float(item["target_to_candidate_mean"])
            + 0.35 * float(item["target_to_candidate_p95"])
            + 0.10 * float(item["candidate_to_target_mean"])
            + 0.05 * float(item["candidate_to_target_p95"]))
        if item["closure_compactness_pass"]:
            eligible.append(index)
    # At least the candidate(s) defining both compactness floors normally pass.
    # Retain a deterministic finite fallback for unusual crossed minima.
    pool = eligible or finite
    return min(pool, key=lambda index: (
        metrics[index]["observed_surface_score"],
        metrics[index]["target_to_candidate_p95"],
        metrics[index]["method"]))


def mold_proxy_to_geometry(prim, target_verts, target_faces, subdivisions=1,
                           smooth_iters=2, support_fraction=0.35,
                           collision_verts=None, collision_faces=None,
                           crop_target_to_support=True,
                           support_padding_fraction=0.15, device="cpu",
                           base_mesh_override=None):
    """Deform a fitted primitive into a closed, geometry-conditioned proxy.

    By default, TARGET is first clipped to a 15%-padded fitted-primitive support
    volume. The complete semantic mesh may still be supplied as collision geometry.
    The primitive mesh is then welded and subdivided. Dense local TARGET samples are
    associated barycentrically with the base proxy, producing constraints on a
    scalar normal-displacement field. A sparse global solve combines those data
    constraints with edge smoothness and a confidence-weighted zero-deformation
    prior. Thus observed target geometry pulls the corresponding proxy coordinates;
    unobserved proxy regions retain the primitive rather than snapping to an arbitrary
    visible target surface.

    The returned base and molded meshes share topology. This correspondence is the
    important contract for hand molding: a contact on the fitted primitive has an
    unambiguous destination on the deformed proxy.
    """
    import trimesh
    from scipy import sparse
    from scipy.sparse.linalg import lsmr

    target_verts = np.asarray(target_verts, float)
    target_faces = np.asarray(target_faces, np.int64)
    if len(target_faces) == 0:
        raise ValueError("cannot mold a proxy without target triangles")
    if collision_verts is None or collision_faces is None:
        collision_verts = target_verts
        collision_faces = target_faces
    collision_verts = np.asarray(collision_verts, float)
    collision_faces = np.asarray(collision_faces, np.int64)
    padding_value = np.asarray(support_padding_fraction, float)
    support_info = {
        "support_padding_fraction": (
            float(padding_value) if padding_value.ndim == 0
            else padding_value.reshape(-1).astype(float).tolist()),
        "support_input_vertices": int(len(target_verts)),
        "support_input_faces": int(len(target_faces)),
        "support_output_vertices": int(len(target_verts)),
        "support_output_faces": int(len(target_faces)),
        "support_surface_area_fraction": 1.0,
    }
    if crop_target_to_support:
        target_verts, target_faces, support_info = crop_mesh_to_primitive_support(
            target_verts, target_faces, prim,
            padding_fraction=support_padding_fraction)

    source = (studio_primitive_mesh(prim) if base_mesh_override is None
              else base_mesh_override.copy())
    source = trimesh.Trimesh(source.vertices.copy(), source.faces.copy(), process=True)
    source.fix_normals()
    vertices, faces = source.vertices.copy(), source.faces.copy()
    for _ in range(max(0, int(subdivisions))):
        vertices, faces = trimesh.remesh.subdivide(vertices, faces)
    base = trimesh.Trimesh(vertices, faces, process=False)
    base.fix_normals()
    target = trimesh.Trimesh(target_verts, target_faces, process=False)
    base_query = _SurfaceProximity(vertices, faces, device=device)
    target_query = _SurfaceProximity(target_verts, target_faces, device=device)

    normals = np.asarray(base.vertex_normals, float)
    scale = max(float(np.linalg.norm(np.ptp(target_verts, axis=0))), 1e-4)
    samples = _sample_surface(target_verts, target_faces, n=4000, seed=31)
    if len(target_verts):
        vertex_count = min(1500, len(target_verts))
        vertex_ids = np.linspace(0, len(target_verts) - 1, vertex_count, dtype=int)
        samples = np.concatenate([samples, target_verts[vertex_ids]], axis=0)

    closest, base_distance, face_ids = base_query.on_surface(samples)
    triangles = vertices[faces[face_ids]]
    barycentric = trimesh.triangles.points_to_barycentric(triangles, closest)
    interpolated_normal = np.einsum(
        "ni,nij->nj", barycentric, normals[faces[face_ids]])
    interpolated_normal /= np.linalg.norm(
        interpolated_normal, axis=1, keepdims=True) + 1e-12
    target_delta = closest - samples
    observed_depth = np.einsum("ij,ij->i", target_delta, interpolated_normal)
    tangential = np.linalg.norm(
        target_delta - observed_depth[:, None] * interpolated_normal, axis=1)
    valid = (
        (np.abs(observed_depth) <= support_fraction * scale)
        & (tangential <= 0.08 * scale)
        & np.isfinite(observed_depth)
    )
    if valid.sum() < 12:
        raise ValueError("fewer than twelve target-to-proxy deformation constraints")

    face_ids = face_ids[valid]
    barycentric = barycentric[valid]
    observed_depth = observed_depth[valid]
    tangential = tangential[valid]
    # Robust confidence suppresses target points whose nearest proxy coordinate
    # cannot explain them primarily by a normal displacement.
    data_weight = np.exp(-np.square(tangential / (0.025 * scale + 1e-12)))
    data_weight = np.clip(data_weight, 0.05, 1.0)
    row = np.repeat(np.arange(len(face_ids)), 3)
    col = faces[face_ids].reshape(-1)
    value = (barycentric * np.sqrt(data_weight)[:, None]).reshape(-1)
    data_matrix = sparse.coo_matrix(
        (value, (row, col)), shape=(len(face_ids), len(vertices))).tocsr()
    data_rhs = observed_depth * np.sqrt(data_weight)

    support_mass = np.zeros(len(vertices), float)
    np.add.at(support_mass, col, (barycentric * data_weight[:, None]).reshape(-1))
    positive_mass = support_mass[support_mass > 0]
    mass_scale = (float(np.percentile(positive_mass, 70))
                  if len(positive_mass) else 1.0)
    confidence = np.clip(support_mass / max(mass_scale, 1e-12), 0.0, 1.0)

    edges = np.asarray(base.edges_unique, int)
    edge_rows = np.repeat(np.arange(len(edges)), 2)
    edge_cols = edges.reshape(-1)
    edge_values = np.tile([1.0, -1.0], len(edges))
    smooth_matrix = sparse.coo_matrix(
        (edge_values, (edge_rows, edge_cols)),
        shape=(len(edges), len(vertices))).tocsr()
    smooth_weight = np.sqrt(0.12 * len(face_ids) / max(len(edges), 1))
    prior_weight = np.sqrt(
        0.10 * len(face_ids) / max(len(vertices), 1)) * (1.0 - confidence)
    prior_matrix = sparse.diags(prior_weight)
    system = sparse.vstack([
        data_matrix,
        smooth_weight * smooth_matrix,
        prior_matrix,
    ], format="csr")
    rhs = np.concatenate([
        data_rhs,
        np.zeros(len(edges), float),
        np.zeros(len(vertices), float),
    ])
    depth = lsmr(system, rhs, atol=1e-7, btol=1e-7, maxiter=500)[0]

    # Two robust reweighting rounds reduce the influence of correspondence outliers
    # without changing associations or inventing semantic cases.
    for _ in range(max(0, int(smooth_iters))):
        residual = data_matrix @ depth - data_rhs
        robust_scale = max(float(np.median(np.abs(residual))) * 2.5, 1e-5 * scale)
        robust = 1.0 / np.sqrt(1.0 + np.square(residual / robust_scale))
        weighted_data = sparse.diags(np.sqrt(robust)) @ data_matrix
        system = sparse.vstack([
            weighted_data,
            smooth_weight * smooth_matrix,
            prior_matrix,
        ], format="csr")
        rhs = np.concatenate([
            np.sqrt(robust) * data_rhs,
            np.zeros(len(edges), float),
            np.zeros(len(vertices), float),
        ])
        depth = lsmr(system, rhs, atol=1e-7, btol=1e-7, maxiter=500)[0]
    depth = np.clip(depth, -support_fraction * scale, support_fraction * scale)

    # A closed mesh can remain watertight while neighboring displacement values
    # create arbitrarily stretched triangles. Project the scalar field onto a
    # family-independent Lipschitz bound in the base-surface metric.
    base_edge_length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    for _ in range(20):
        difference = depth[edges[:, 0]] - depth[edges[:, 1]]
        excess = np.maximum(np.abs(difference) - base_edge_length, 0.0)
        if float(excess.max()) < 1e-7:
            break
        correction = 0.5 * np.sign(difference) * excess
        update = np.zeros(len(vertices), float)
        count = np.zeros(len(vertices), float)
        np.add.at(update, edges[:, 0], -correction)
        np.add.at(update, edges[:, 1], correction)
        np.add.at(count, edges[:, 0], 1.0)
        np.add.at(count, edges[:, 1], 1.0)
        depth += update / np.maximum(count, 1.0)

    parameterized_vertices = vertices - depth[:, None] * normals
    parameterized = trimesh.Trimesh(parameterized_vertices, faces, process=False)
    parameterized.fix_normals()

    # Extract the actual molded surface from a residual implicit field. Close to
    # observed geometry the field is its oriented tangent-plane distance; confidence
    # decays with distance and the closed primitive SDF takes over. This avoids
    # requiring the primitive topology to reproduce a geometrically different part.
    bounds_lo = np.minimum(base.bounds[0], target.bounds[0]) - 0.06 * scale
    bounds_hi = np.maximum(base.bounds[1], target.bounds[1]) + 0.06 * scale
    max_span = max(float(np.max(bounds_hi - bounds_lo)), 1e-4)
    spacing = max_span / 55.0
    shape = np.clip(np.ceil((bounds_hi - bounds_lo) / spacing).astype(int) + 1, 24, 72)
    axes = [np.linspace(bounds_lo[i], bounds_hi[i], int(shape[i])) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    grid_points = grid.reshape(-1, 3)
    field = np.empty(len(grid_points), np.float32)
    confidence_grid = np.empty(len(grid_points), np.float32)
    band = max(0.07 * scale, 2.5 * spacing)
    epsilon = max(0.001 * scale, 1e-5)
    for start in range(0, len(grid_points), 20000):
        stop = min(start + 20000, len(grid_points))
        query_points = grid_points[start:stop]
        closest_target, target_distance, target_face = target_query.on_surface(query_points)
        target_normal = np.asarray(target.face_normals, float)[target_face]
        # Mesh orientation is not assumed reliable. Align each observed normal with
        # increasing primitive SDF so the local and prior fields share an outside sign.
        plus = _sdf_points(closest_target + epsilon * target_normal, prim, device)
        minus = _sdf_points(closest_target - epsilon * target_normal, prim, device)
        flip = plus < minus
        target_normal[flip] *= -1.0
        observed_field = np.einsum(
            "ij,ij->i", query_points - closest_target, target_normal)
        primitive_field = _sdf_points(query_points, prim, device)
        confidence_value = np.exp(-np.square(target_distance / band))
        field[start:stop] = (
            confidence_value * observed_field
            + (1.0 - confidence_value) * primitive_field)
        confidence_grid[start:stop] = confidence_value
    field = field.reshape(tuple(shape))
    # The volume boundary must be exterior so the zero set is closed inside the grid.
    boundary_value = max(float(np.max(np.abs(field))), spacing)
    for axis_id in range(3):
        index = [slice(None)] * 3
        index[axis_id] = 0; field[tuple(index)] = boundary_value
        index[axis_id] = -1; field[tuple(index)] = boundary_value

    try:
        from skimage.measure import marching_cubes
        voxel = np.array([
            axes[i][1] - axes[i][0] if len(axes[i]) > 1 else spacing
            for i in range(3)])
        implicit_vertices, implicit_faces, _, _ = marching_cubes(
            field, level=0.0, spacing=tuple(voxel))
        implicit_vertices += bounds_lo
        implicit = trimesh.Trimesh(
            implicit_vertices, implicit_faces.astype(np.int64), process=True)
        components = implicit.split(only_watertight=False)
        if components:
            evaluation_samples = samples[::max(1, len(samples) // 800)]
            closed = [item for item in components if item.is_watertight]
            pool = closed or list(components)
            implicit = min(
                pool,
                key=lambda item: float(trimesh.proximity.closest_point(
                    item, evaluation_samples)[1].mean()))
        implicit.fix_normals()
        if len(implicit.faces) > 1200:
            try:
                simplified = implicit.simplify_quadric_decimation(face_count=1200)
                if len(simplified.faces) and simplified.is_watertight:
                    implicit = simplified
                    implicit.fix_normals()
            except Exception:
                try:
                    import open3d as o3d
                    o3d_mesh = o3d.geometry.TriangleMesh(
                        o3d.utility.Vector3dVector(np.asarray(implicit.vertices)),
                        o3d.utility.Vector3iVector(np.asarray(implicit.faces)))
                    o3d_mesh = o3d_mesh.simplify_quadric_decimation(1200)
                    simplified = trimesh.Trimesh(
                        np.asarray(o3d_mesh.vertices), np.asarray(o3d_mesh.triangles),
                        process=True)
                    if len(simplified.faces) and simplified.is_watertight:
                        implicit = simplified
                        implicit.fix_normals()
                except Exception:
                    pass
        if len(implicit.faces) and implicit.is_watertight:
            molded = implicit
            surface_method = "residual_implicit"
        else:
            molded = parameterized
            surface_method = "normal_displacement"
    except Exception:
        molded = parameterized
        surface_method = "normal_displacement"

    # Reconstruct a true target-conditioned SDF candidate from the oriented local
    # surface samples. Unlike the residual blend above, screened Poisson does not
    # retain unmatched primitive lobes merely to close an open observation. The
    # primitive supplies only a normal-orientation prior. Selection is explicitly
    # bidirectional, so neither target->proxy coverage nor proxy->target compactness
    # can hide the other's failure.
    surface_candidates = [(surface_method, molded)]
    if parameterized.is_watertight and surface_method != "normal_displacement":
        surface_candidates.append(("normal_displacement", parameterized))
    # Cropped observations are commonly open at attachment seams.  Their convex
    # closure is a useful geometry-only candidate: it cannot retain an unrelated
    # primitive lobe, while the bidirectional tail score below rejects it whenever
    # it bridges a genuinely important concavity.
    try:
        target_closure = target.convex_hull
        if len(target_closure.faces) and target_closure.is_watertight:
            target_closure.fix_normals()
            surface_candidates.append(("target_convex_closure", target_closure))
    except Exception:
        pass
    try:
        import open3d as o3d

        poisson_points, poisson_normals = _sample_surface_with_normals(
            target_verts, target_faces, n=6000, seed=43)
        _, _, prior_face = base_query.on_surface(poisson_points)
        prior_normals = np.asarray(base.face_normals, float)[prior_face]
        flip = np.einsum("ij,ij->i", poisson_normals, prior_normals) < 0.0
        poisson_normals[flip] *= -1.0
        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(poisson_points))
        cloud.normals = o3d.utility.Vector3dVector(poisson_normals)
        poisson_o3d, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            cloud, depth=7, scale=1.05, linear_fit=False, n_threads=1)
        poisson = trimesh.Trimesh(
            np.asarray(poisson_o3d.vertices), np.asarray(poisson_o3d.triangles),
            process=True)
        poisson_components = poisson.split(only_watertight=False)
        if poisson_components:
            evaluation = poisson_points[::max(1, len(poisson_points) // 800)]
            poisson = min(
                poisson_components,
                key=lambda item: float(trimesh.proximity.closest_point(
                    item, evaluation)[1].mean()))
        poisson.fix_normals()

        # Numerical non-manifold seams occasionally remain in an otherwise closed
        # Poisson component. A fine filled voxelization supplies a guaranteed closed
        # zero set without falling back to the geometrically wrong primitive shell.
        if not poisson.is_watertight:
            pitch = max(float(np.max(poisson.extents)) / 96.0, 1e-5 * scale)
            voxel = poisson.voxelized(pitch).fill()
            closed = voxel.marching_cubes
            closed.apply_transform(voxel.transform)
            if len(closed.faces) and closed.is_watertight:
                poisson = closed
                poisson.fix_normals()

        if len(poisson.faces) > 1200 and poisson.is_watertight:
            simplified_o3d = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(np.asarray(poisson.vertices)),
                o3d.utility.Vector3iVector(np.asarray(poisson.faces)))
            simplified_o3d = simplified_o3d.simplify_quadric_decimation(1200)
            simplified = trimesh.Trimesh(
                np.asarray(simplified_o3d.vertices),
                np.asarray(simplified_o3d.triangles), process=True)
            if len(simplified.faces) and simplified.is_watertight:
                poisson = simplified
                poisson.fix_normals()

        if len(poisson.faces) and poisson.is_watertight:
            surface_candidates.append(("poisson_sdf", poisson))
    except Exception:
        pass

    # A mean-only bidirectional distance lets a small but very distant primitive
    # lobe survive: most vertices hug the handle, while the tail appears near
    # the fingers. Evaluate area samples in both directions. Target->candidate is
    # the observed-surface fit; candidate->target guards against unsupported lobes
    # but cannot be an equal objective because every closed proxy for an open local
    # crop necessarily contains an artificial, unobserved closure.
    evaluation = samples[::max(1, len(samples) // 1200)]
    surface_candidate_metrics = []
    for method, candidate in surface_candidates:
        candidate_query = _SurfaceProximity(
            np.asarray(candidate.vertices, float),
            np.asarray(candidate.faces, np.int64), device=device)
        target_to_candidate = candidate_query.on_surface(evaluation)[1]
        candidate_samples = _sample_surface(
            np.asarray(candidate.vertices, float),
            np.asarray(candidate.faces, np.int64), n=2400, seed=59)
        candidate_to_target = target_query.on_surface(candidate_samples)[1]
        metrics = {
            "method": method,
            "target_to_candidate_mean": float(target_to_candidate.mean()),
            "target_to_candidate_p95": float(
                np.percentile(target_to_candidate, 95)),
            "candidate_to_target_mean": float(candidate_to_target.mean()),
            "candidate_to_target_p95": float(
                np.percentile(candidate_to_target, 95)),
        }
        surface_candidate_metrics.append(metrics)
    selected_index = _select_mold_surface_candidate(
        surface_candidate_metrics, target_scale=scale)
    for index, item in enumerate(surface_candidate_metrics):
        item["selected"] = bool(index == selected_index)
    surface_method, molded = surface_candidates[selected_index]

    molded_vertices = np.asarray(molded.vertices, float)
    molded_faces = np.asarray(molded.faces, np.int64)
    # Base-surface coordinates still provide the hand-contact map, but their
    # destinations are projected to the extracted implicit surface.
    # Preserve the material path primitive -> parameterized deformation -> final
    # implicit surface.  Projecting the *original* primitive vertices here loses
    # the displacement field and makes contacts jump to an unrelated nearest side
    # of the molded surface rather than being dragged along with it.
    molded_query = _SurfaceProximity(molded_vertices, molded_faces, device=device)
    mapped_base_vertices, _, mapped_face = molded_query.on_surface(parameterized_vertices)
    mapped_base_normals = np.asarray(molded.face_normals, float)[mapped_face]
    target_residual = molded_query.on_surface(samples)[1]
    molded_target_distance = target_query.on_surface(molded_vertices)[1]
    supported = molded_target_distance <= band
    base_edge = np.asarray(base.edges_unique_length, float)
    parameterized_edge = np.asarray(parameterized.edges_unique_length, float)
    edge_ratio = parameterized_edge / np.maximum(base_edge, 1e-12)
    base_face_normal = np.asarray(base.face_normals, float)
    parameterized_face_normal = np.asarray(parameterized.face_normals, float)
    face_orientation = np.einsum("ij,ij->i", base_face_normal, parameterized_face_normal)
    info = {
        "support_fraction": float(supported.mean()),
        "mean_displacement": float(depth.mean()),
        "mean_absolute_displacement": float(np.abs(depth).mean()),
        "max_displacement": float(depth.max()),
        "max_expansion": float(np.maximum(-depth, 0.0).max()),
        "surface_residual_mean": float(target_residual.mean()),
        "surface_residual_p95": float(np.percentile(target_residual, 95)),
        "base_surface_residual_mean": float(base_distance.mean()),
        "n_deformation_constraints": int(valid.sum()),
        "edge_stretch_p95": float(np.percentile(edge_ratio, 95)),
        "edge_stretch_max": float(edge_ratio.max()),
        "flipped_face_fraction": float((face_orientation <= 0.0).mean()),
        "implicit_vertices": int(len(molded_vertices)),
        "implicit_faces": int(len(molded_faces)),
        "surface_method": surface_method,
        "surface_selection_policy": "observed_fidelity_with_closure_compactness_guard",
        "surface_candidates": surface_candidate_metrics,
        "target_to_proxy_mean": float(target_residual.mean()),
        "proxy_to_target_mean": float(molded_target_distance.mean()),
        "proxy_to_target_p95": float(np.percentile(molded_target_distance, 95)),
        "watertight": bool(molded.is_watertight),
        "winding_consistent": bool(molded.is_winding_consistent),
        "surface_query_backend": target_query.backend,
        **support_info,
    }
    return {
        "base_vertices": np.asarray(vertices, np.float32),
        "base_faces": np.asarray(faces, np.int64),
        "mapped_base_vertices": np.asarray(mapped_base_vertices, np.float32),
        "mapped_base_normals": np.asarray(mapped_base_normals, np.float32),
        "target_vertices": np.asarray(target_verts, np.float32),
        "target_faces": np.asarray(target_faces, np.int64),
        "collision_vertices": np.asarray(collision_verts, np.float32),
        "collision_faces": np.asarray(collision_faces, np.int64),
        "display_vertices": np.asarray(target_verts, np.float32),
        "display_faces": np.asarray(target_faces, np.int64),
        "display_supported": np.ones(len(target_verts), bool),
        "vertices": np.asarray(molded_vertices, np.float32),
        "faces": np.asarray(molded_faces, np.int64),
        "supported": supported,
        "base_supported": confidence >= 0.10,
        "displacement": np.asarray(depth, np.float32),
        "info": info,
    }


def forbidden_zone_mask(points, prim, forbidden_faces):
    """Boolean mask over `points`: True where a point's NEAREST face on the annotated
    primitive is one the annotator marked FORBIDDEN (excluded zone, red on the grasp
    template). Such points sit against the non-graspable side of the feature (e.g. the
    panel behind the handle) and must not drive the primitive fit."""
    points = np.asarray(points, float)
    if forbidden_faces is None or len(forbidden_faces) == 0 or len(points) == 0:
        return np.zeros(len(points), bool)
    try:
        import trimesh
        m = studio_primitive_mesh(prim)                          # face order matches the template
        _, _, fid = trimesh.proximity.ProximityQuery(m).on_surface(points)
        forb = np.zeros(len(m.faces), bool)
        valid = np.asarray([f for f in forbidden_faces if 0 <= int(f) < len(m.faces)], int)
        forb[valid] = True
        return forb[fid]
    except Exception:
        return np.zeros(len(points), bool)


def fit_assembly_to_geometry(prim, voi_verts, voi_faces, dim_ranges=None,
                             iters=8, device="cpu"):
    """STAGE 2 — fit a cylinder to the local geometry, ROBUST to the flat door-panel
    distractor, using the SURFACE NORMALS as the discriminator (no outlier deletion, no
    hardcoded center — everything is estimated from the surface + normals):

      * axis  = the direction most perpendicular to all surface normals (every cylinder
                surface normal is ⊥ its axis) = the smallest eigenvector of the
                (IRLS-reweighted) normal scatter Σ w·nnᵀ. The flat panel's normals are ⊥
                the handle axis too, so they REINFORCE rather than corrupt the estimate.
      * center + radius = a robust (IRLS) least-squares CIRCLE fit in the cross-section
                plane ⊥ axis; the panel projects to a LINE there, so it's a natural outlier
                the circle fit down-weights.
      * height = extent of the inliers along the axis.

    Iterated reweighting (Cauchy) makes it robust to the panel WITHOUT explicit removal.
    Radius/height are clamped to the annotated config-space `dim_ranges`. Returns the fitted
    cylinder (axis 3, center 3, radius, height, info) in the SAME frame as `voi_verts`."""
    import trimesh
    typ = prim.get("type")
    axis0 = np.asarray(prim["axis"], float); axis0 = axis0 / (np.linalg.norm(axis0) + 1e-9)
    if typ not in ("cylinder", "disk"):
        return axis0, np.asarray(prim.get("center", [0, 0, 0]), float), \
            float(prim.get("radius", 0.05)), float(prim.get("height", 0.1)), {}
    m = trimesh.Trimesh(np.asarray(voi_verts, float), np.asarray(voi_faces), process=False)
    if len(m.faces) < 4:
        return axis0, np.asarray(prim["center"], float), float(prim["radius"]), float(prim["height"]), {}
    P, fid = trimesh.sample.sample_surface(m, 20000, seed=0)   # deterministic
    N = np.asarray(m.face_normals)[fid]
    w = np.ones(len(P))
    axis = axis0.copy(); center = np.asarray(prim["center"], float); r = float(prim["radius"])
    for _ in range(int(iters)):
        M = (N * w[:, None]).T @ N                              # weighted normal scatter
        _, evec = np.linalg.eigh(M)
        a = evec[:, 0]; a = a / (np.linalg.norm(a) + 1e-9)      # least-covered dir = cyl axis
        if a @ axis0 < 0:
            a = -a
        c = (P * w[:, None]).sum(0) / w.sum()
        dv = P - c; along = dv @ a; perp = dv - np.outer(along, a)
        e1 = np.cross(a, [0, 0, 1.0]); e1 = e1 if np.linalg.norm(e1) > 1e-6 else np.cross(a, [0, 1.0, 0])
        e1 = e1 / np.linalg.norm(e1); e2 = np.cross(a, e1)
        x = perp @ e1; y = perp @ e2
        A = np.c_[2 * x, 2 * y, np.ones_like(x)]; b = x * x + y * y
        Wm = np.sqrt(w)
        sol, *_ = np.linalg.lstsq(A * Wm[:, None], b * Wm, rcond=None)
        cx, cy = float(sol[0]), float(sol[1]); r = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9)))
        center = c + cx * e1 + cy * e2
        pd = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        res = np.abs(pd - r) / max(r, 1e-3) + 2.0 * np.abs(N @ a)   # circle-fit + normal-⊥-axis
        sc = np.median(res) + 1e-6
        w = 1.0 / (1.0 + (res / sc) ** 2)                      # Cauchy reweight (soft outlier reject)
        axis = a
    inl = w > 0.5
    along = (P[inl] - center) @ axis if inl.any() else (P - center) @ axis
    h = float(along.max() - along.min())
    # clamp size to the annotated config space
    rr = (dim_ranges or {}).get("radius"); hr = (dim_ranges or {}).get("height")
    if rr:
        r = float(np.clip(r, float(rr[0]), float(rr[1])))
    if hr:
        h = float(np.clip(h, float(hr[0]), float(hr[1])))
    ang = float(np.degrees(np.arccos(np.clip(abs(axis @ axis0), -1, 1))))
    info = {"assembly_rotation_deg": ang, "inlier_frac": float(inl.mean()),
            "fitted": {"radius": round(r, 5), "height": round(h, 5)}}
    return axis, center, r, h, info


# ------------------------------------------------- general assembly fit (stage 2)

def _cauchy_weights(res, floor=0.0, cut=3.0):
    """Robust IRLS weights (Tukey biweight). The scale comes from the 25th
    percentile of the residuals — the same "the primitive owns at least a
    quarter of the local surface" assumption the fit-quality gate makes. A
    median scale fails when the distractor is the MAJORITY of the VOI (a big
    panel behind a knob): the scale then adapts to the outliers and stops
    rejecting them. The biweight's HARD zero beyond `cut`*scale matters for the
    same reason — with a heavy-tailed weight (Cauchy) a 75% distractor keeps
    enough total mass at w~0.15 to outvote the 25% feature at w~0.8. `floor`
    bounds the scale from below: when most samples fit exactly (residual -> 0)
    an unfloored scale annihilates every other sample and the fit collapses
    onto the already-perfect subset."""
    sc = max(float(np.percentile(res, 25)), floor) + 1e-9
    z = np.clip(res / (cut * sc), 0.0, 1.0)
    return (1.0 - z ** 2) ** 2


def _sdf_points(points, prim, device="cpu"):
    import torch
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as psdf
    if not len(points):
        return np.zeros(0)
    with torch.no_grad():
        P = torch.tensor(np.asarray(points, np.float32), device=device)
        return psdf.sdf(P, prim, device).cpu().numpy().astype(float)


def _wpct(X, w, q):
    """Per-column weighted percentile of X (N,K) with weights w (N,)."""
    X = np.atleast_2d(np.asarray(X, float).T).T
    out = np.empty(X.shape[1])
    for k in range(X.shape[1]):
        o = np.argsort(X[:, k])
        cw = np.cumsum(w[o])
        out[k] = np.interp(q / 100.0 * cw[-1], cw, X[o, k])
    return out


def _rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(R, float)) - 1) / 2, -1, 1))))


def _fit_sphere_irls(P, N, c0, r0, iters=8):
    """Robust sphere fit, placement-anchored and NORMAL-DRIVEN (the sphere sibling of
    the cylinder's normal-scatter fit): every point on a sphere has its surface
    normal's LINE passing through the center, so the center is the IRLS
    least-squares intersection of the sampled normal lines — a radius-free
    estimate (immune to the annotated radius being wrong at init), and
    self-immunizing against flat distractors: a plane's parallel normals only
    constrain the center PERPENDICULAR to themselves ((I - N N^T) removes
    exactly their direction), so they cannot pull the center along the normal.
    The radius is the weighted MEDIAN distance of the surviving inliers.
    Residual = c-to-normal-line distance + radius disagreement (both relative)."""
    c = np.asarray(c0, float).copy(); r = max(float(r0), 1e-4)
    have_n = N is not None and len(N)
    for _ in range(int(iters)):
        u = P - c
        d = np.linalg.norm(u, axis=1)
        res = np.abs(d - r) / max(r, 1e-3)
        if have_n:
            perp = u - (u * N).sum(1)[:, None] * N       # c offset from each normal line
            res = res + 2.0 * np.linalg.norm(perp, axis=1) / max(r, 1e-3)
        w = _cauchy_weights(res, floor=0.05)
        if have_n:
            # weighted least-squares point nearest all normal lines:
            #   sum_i w_i (I - N_i N_i^T) c = sum_i w_i (I - N_i N_i^T) P_i
            A = (w[:, None, None] * (np.eye(3)[None] - N[:, :, None] * N[:, None, :])).sum(0)
            b = (w[:, None] * (P - (P * N).sum(1)[:, None] * N)).sum(0)
            c = np.linalg.solve(A + 1e-9 * np.eye(3), b)
        else:
            uh = u / np.clip(d, 1e-9, None)[:, None]
            ws = w.sum() + 1e-12
            c = ((w[:, None] * (P - r * uh)).sum(0) / ws)
        d = np.linalg.norm(P - c, axis=1)
        r = float(_wpct(d[:, None], w, 50)[0])           # weighted median radius
    return c, r


def _box_resid(P, c, R, half):
    g = np.abs((P - c) @ R.T) - half
    return np.abs(np.linalg.norm(np.maximum(g, 0), axis=1) + np.minimum(g.max(1), 0.0))


def _fit_box_irls(P, N, R0, iters=6):
    """Robust box fit. A continuous rotation optimisation is fragile on partial
    coverage, so a small set of PRINCIPLED candidate axis frames is tried:
    the annotated (placed) frame, point-PCA, and the normal-scatter eigenframe
    (box face normals cluster along the box axes, robust to seeing only 1-2
    faces). Center/extents are refined per candidate with IRLS on the box-SDF
    residual, and the lowest robust residual is kept. Returns (R rows-axes, center,
    half_extents)."""
    cands = [np.asarray(R0, float)]
    cm = P.mean(0)
    _, _, Vt = np.linalg.svd(P - cm, full_matrices=False)
    Rp = Vt.copy()
    if np.linalg.det(Rp) < 0:
        Rp[2] = -Rp[2]
    cands.append(Rp)
    if N is not None and len(N):
        _, ev = np.linalg.eigh(N.T @ N)
        Rn = ev.T[::-1].copy()                      # rows, by descending eigenvalue
        if np.linalg.det(Rn) < 0:
            Rn[2] = -Rn[2]
        cands.append(Rn)
    best = None
    for R in cands:
        w = np.ones(len(P))
        c = cm; half = np.ones(3)
        for _ in range(int(iters)):
            local = P @ R.T
            lo = _wpct(local, w, 1); hi = _wpct(local, w, 99)
            cl = 0.5 * (lo + hi)
            half = np.maximum(0.5 * (hi - lo), 1e-4)
            c = cl @ R
            # RIM-NEUTRAL residual: distance to the nearest face PLANE of the current
            # box — a point anywhere on the box's own surface scores ~0, so the IRLS
            # cannot collapse the extents by outlier-rejecting the rim (the full box
            # SDF would). Normal agreement with the axis frame rejects oblique
            # distractor geometry.
            q = np.abs(np.abs(local - cl) - half)
            res = q.min(1) / max(float(half.max()), 1e-6)
            if N is not None and len(N):
                res = res + 2.0 * (1.0 - np.abs(N @ R.T).max(1))
            w = _cauchy_weights(res, floor=0.05)
        score = float(np.median(_box_resid(P, c, R, half)))
        if best is None or score < best[0]:
            best = (score, R, c, half)
    return best[1], best[2], best[3]


def _match_box_frame(R_fit, half_fit, R0):
    """Relabel the fitted box axes (the 24 proper signed permutations) so the
    rigid rotation carrying the annotated frame R0 onto the fitted frame is
    MINIMAL, permuting the half-extents to match. Rows are axes."""
    import itertools
    R_fit = np.asarray(R_fit, float); R0 = np.asarray(R0, float)
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            Rc = np.diag(signs) @ R_fit[list(perm)]
            if np.linalg.det(Rc) < 0.5:
                continue
            ang = _rot_angle_deg(Rc.T @ R0)          # angle of the assembly rotation
            if best is None or ang < best[0]:
                best = (ang, Rc, np.asarray(half_fit, float)[list(perm)])
    return best[1], best[2]


def _fit_plane_irls(P, N, prim, iters=8):
    """Robust plane fit: normal from the IRLS normal scatter (dominant direction;
    sign kept nearest the annotated normal), center from the weighted mean,
    thickness from the robust normal spread. Returns (normal, center, thickness)."""
    n0 = np.asarray(prim["normal"], float); n0 /= (np.linalg.norm(n0) + 1e-12)
    w = np.ones(len(P))
    n = n0.copy(); c = P.mean(0)
    for _ in range(int(iters)):
        if N is not None and len(N):
            _, ev = np.linalg.eigh((N * w[:, None]).T @ N)
            n = ev[:, -1]
        else:
            cw = (P * w[:, None]).sum(0) / w.sum()
            _, _, Vt = np.linalg.svd((P - cw) * np.sqrt(w)[:, None], full_matrices=False)
            n = Vt[2]
        n = n / (np.linalg.norm(n) + 1e-12)
        if n @ n0 < 0:
            n = -n
        c = (P * w[:, None]).sum(0) / w.sum()
        w = _cauchy_weights(np.abs((P - c) @ n), floor=1e-3)
    pn = (P - c) @ n
    th = float(max(_wpct(np.abs(pn)[:, None], w, 90)[0] * 2.0, 3e-3))
    return n, c, th


def _fit_cone_irls(P, N, prim, iters=8):
    """Robust cone (frustum) fit, same skeleton as the cylinder IRLS: axis from the
    reweighted normal scatter (for mild tapers the axis is still the least-covered
    normal direction), in-plane center from the robust circle fit, taper from a
    weighted per-slice LINEAR radius fit along the axis. Returns
    (axis, base_center, radius_base, radius_top, height, inlier_frac)."""
    axis0 = np.asarray(prim["axis"], float); axis0 /= (np.linalg.norm(axis0) + 1e-9)
    w = np.ones(len(P))
    a = axis0.copy(); center = P.mean(0)
    A_lin, B_lin = 0.05, 0.0
    for _ in range(int(iters)):
        _, evec = np.linalg.eigh((N * w[:, None]).T @ N)
        a = evec[:, 0]; a = a / (np.linalg.norm(a) + 1e-9)
        if a @ axis0 < 0:
            a = -a
        c = (P * w[:, None]).sum(0) / w.sum()
        dv = P - c; along = dv @ a; perp = dv - np.outer(along, a)
        e1 = np.cross(a, [0, 0, 1.0])
        e1 = e1 if np.linalg.norm(e1) > 1e-6 else np.cross(a, [0, 1.0, 0])
        e1 = e1 / np.linalg.norm(e1); e2 = np.cross(a, e1)
        x = perp @ e1; y = perp @ e2
        Am = np.c_[2 * x, 2 * y, np.ones_like(x)]; b = x * x + y * y
        Wm = np.sqrt(w)
        sol, *_ = np.linalg.lstsq(Am * Wm[:, None], b * Wm, rcond=None)
        center = c + float(sol[0]) * e1 + float(sol[1]) * e2
        t = (P - center) @ a
        rho = np.linalg.norm((P - center) - np.outer(t, a), axis=1)
        sol2, *_ = np.linalg.lstsq(np.c_[np.ones_like(t), t] * Wm[:, None], rho * Wm, rcond=None)
        A_lin, B_lin = float(sol2[0]), float(sol2[1])
        res = np.abs(rho - (A_lin + B_lin * t)) / max(abs(A_lin), 1e-3) + 2.0 * np.abs(N @ a)
        w = _cauchy_weights(res, floor=0.05)
    inl = w > 0.5
    tt = ((P[inl] if inl.any() else P) - center) @ a
    t0, t1 = float(tt.min()), float(tt.max())
    rb = max(A_lin + B_lin * t0, 1e-4); rt = max(A_lin + B_lin * t1, 1e-4)
    return a, center + a * t0, rb, rt, max(t1 - t0, 1e-4), float(inl.mean())


def _primitive_frame(prim):
    """Return (anchor, local-frame rows) for a primitive.

    The anchor is the primitive center except for a cone, where it is the authored
    base center. Applying an assembly transform to this frame therefore produces
    exactly the transform consumed by :func:`transform_primitive`.
    """
    typ = prim["type"]
    if typ == "box":
        return np.asarray(prim["center"], float), np.asarray(prim["rotation"], float)
    if typ == "plane":
        n = np.asarray(prim["normal"], float)
        n /= np.linalg.norm(n) + 1e-12
        u = np.asarray(prim["u_axis"], float)
        u -= (u @ n) * n
        u /= np.linalg.norm(u) + 1e-12
        v = np.cross(n, u)
        return np.asarray(prim["center"], float), np.stack([u, v, n])
    if typ in ("cylinder", "disk", "cone"):
        if "rotation" in prim:
            frame = np.asarray(prim["rotation"], float)
            # Project numerical optimizer drift back to the nearest proper frame.
            u, _, vh = np.linalg.svd(frame)
            frame = u @ vh
            if np.linalg.det(frame) < 0.0:
                u[:, -1] *= -1.0
                frame = u @ vh
            key = "base_center" if typ == "cone" else "center"
            return np.asarray(prim[key], float), frame
        axis = np.asarray(prim["axis"], float)
        axis /= np.linalg.norm(axis) + 1e-12
        ref = np.array([0.0, 0.0, 1.0])
        e1 = np.cross(axis, ref)
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(axis, np.array([0.0, 1.0, 0.0]))
        e1 /= np.linalg.norm(e1) + 1e-12
        e2 = np.cross(axis, e1)
        key = "base_center" if typ == "cone" else "center"
        return np.asarray(prim[key], float), np.stack([e1, e2, axis])
    return np.asarray(prim["center"], float), np.eye(3)


def _config_space_bounds(prim, dim_ranges):
    """Config-space limits keyed the way this primitive's own fields are named.

    The annotator's ranges arrive under the template's slider ids, which for the vector
    shapes are per-COMPONENT and do not match the primitive's key: a box carries
    `half_extents` but its ranges arrive as `h0`, `h1`, `h2`. The lookup maps the
    primitive's key to its component ids, so the box resizes inside the annotated
    config space.

    `contact._DIM_ALIAS` is the same table the template resizes through, so it is
    reused and the two paths share one convention.
    """
    from fulldexart.grasp_synthesis.grasp_taxonomy.contact import _DIM_ALIAS

    resolved = {}
    for name, bounds in (dim_ranges or {}).items():
        if bounds is None:
            continue
        key, index = _DIM_ALIAS.get(prim.get("type"), {}).get(name, (name, None))
        resolved[(key, index)] = np.asarray(bounds, float).reshape(-1)
    return resolved


def _primitive_size_specs(prim, dim_ranges):
    bounds_by_field = _config_space_bounds(prim, dim_ranges)
    scalar = ("radius", "height", "radius_base", "radius_top", "thickness")
    specs = []
    for key in scalar:
        if key in prim:
            bounds = bounds_by_field.get((key, None))
            specs.append((key, None, float(prim[key]),
                          None if bounds is None else bounds[:2]))
    for key in ("half_extents", "half_sizes"):
        if key not in prim:
            continue
        values = np.asarray(prim[key], float)
        whole = bounds_by_field.get((key, None))
        for index, value in enumerate(values):
            limit = bounds_by_field.get((key, index))
            if limit is None and whole is not None:
                limit = np.asarray(whole, float).reshape(-1, 2)[index]
            specs.append((key, index, float(value),
                          None if limit is None else np.asarray(limit)[:2]))
    return specs


def _primitive_volume_torch(typ, sizes):
    import torch
    pi = torch.as_tensor(np.pi, dtype=next(iter(sizes.values())).dtype,
                         device=next(iter(sizes.values())).device)
    if typ == "sphere":
        return (4.0 / 3.0) * pi * sizes["radius"] ** 3
    if typ in ("cylinder", "disk"):
        return pi * sizes["radius"] ** 2 * sizes["height"]
    if typ == "box":
        return 8.0 * torch.prod(sizes["half_extents"])
    if typ == "plane":
        return 8.0 * torch.prod(sizes["half_sizes"]) * sizes["thickness"]
    if typ == "cone":
        rb, rt, height = sizes["radius_base"], sizes["radius_top"], sizes["height"]
        return pi * height * (rb * rb + rb * rt + rt * rt) / 3.0
    raise ValueError(f"unsupported primitive family {typ!r}")


def _primitive_covariance_torch(typ, sizes, frame):
    """Normalized second moment implied by a primitive in world coordinates.

    Only eigenstructure matters, so constant factors from choosing a solid rather
    than surface measure are immaterial. Isotropic shapes provide no rotational
    preference; elongated and planar shapes provide one continuously.
    """
    import torch

    if typ == "sphere":
        diagonal = torch.stack([sizes["radius"] ** 2] * 3)
    elif typ in ("cylinder", "disk"):
        radial = sizes["radius"] ** 2 / 4.0
        axial = sizes["height"] ** 2 / 12.0
        diagonal = torch.stack([radial, radial, axial])
    elif typ == "box":
        diagonal = sizes["half_extents"] ** 2 / 3.0
    elif typ == "plane":
        half = sizes["half_sizes"]
        diagonal = torch.stack([
            half[0] ** 2 / 3.0,
            half[1] ** 2 / 3.0,
            sizes["thickness"] ** 2 / 12.0,
        ])
    elif typ == "cone":
        radial = (sizes["radius_base"] ** 2
                  + sizes["radius_top"] ** 2) / 8.0
        axial = sizes["height"] ** 2 / 18.0
        diagonal = torch.stack([radial, radial, axial])
    else:
        raise ValueError(f"unsupported primitive family {typ!r}")
    covariance = frame.t() @ torch.diag(diagonal) @ frame
    return covariance / (torch.trace(covariance) + 1e-9)


def _primitive_surface_samples_torch(typ, anchor, frame, sizes, device):
    """Small differentiable, family-generic surface quadrature."""
    import torch

    dtype = anchor.dtype
    lin = torch.linspace(-1.0, 1.0, 7, dtype=dtype, device=device)
    angle = torch.arange(24, dtype=dtype, device=device) * (2.0 * np.pi / 24.0)
    circle = torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)

    if typ == "sphere":
        index = torch.arange(160, dtype=dtype, device=device) + 0.5
        z = 1.0 - 2.0 * index / 160.0
        phi = index * (np.pi * (3.0 - np.sqrt(5.0)))
        radius_xy = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
        local = torch.stack([
            radius_xy * torch.cos(phi), radius_xy * torch.sin(phi), z], dim=1)
        local = local * sizes["radius"]
    elif typ in ("cylinder", "disk"):
        side_xy = circle[:, None, :].expand(-1, len(lin), -1)
        side_z = lin[None, :, None].expand(len(circle), -1, -1)
        side = torch.cat([
            side_xy * sizes["radius"],
            side_z * (0.5 * sizes["height"])], dim=2).reshape(-1, 3)
        radial = torch.tensor([0.0, 0.45, 0.8], dtype=dtype, device=device)
        cap_xy = (circle[:, None, :] * radial[None, :, None]
                  * sizes["radius"]).reshape(-1, 2)
        caps = []
        for sign in (-1.0, 1.0):
            caps.append(torch.cat([
                cap_xy,
                torch.full((len(cap_xy), 1), sign, dtype=dtype, device=device)
                * (0.5 * sizes["height"])], dim=1))
        local = torch.cat([side] + caps, dim=0)
    elif typ == "cone":
        fraction = torch.linspace(0.0, 1.0, 8, dtype=dtype, device=device)
        radius = (sizes["radius_base"] * (1.0 - fraction)
                  + sizes["radius_top"] * fraction)
        xy = circle[:, None, :] * radius[None, :, None]
        z = (fraction[None, :, None] * sizes["height"]).expand(
            len(circle), -1, -1)
        local = torch.cat([xy, z], dim=2).reshape(-1, 3)
    elif typ in ("box", "plane"):
        if typ == "box":
            half = sizes["half_extents"]
        else:
            half = torch.stack([
                sizes["half_sizes"][0], sizes["half_sizes"][1],
                0.5 * sizes["thickness"]])
        uu, vv = torch.meshgrid(lin, lin, indexing="ij")
        samples = []
        for normal_axis in range(3):
            tangent = [axis for axis in range(3) if axis != normal_axis]
            for sign in (-1.0, 1.0):
                local_face = torch.zeros(
                    (len(lin), len(lin), 3), dtype=dtype, device=device)
                local_face[..., normal_axis] = sign * half[normal_axis]
                local_face[..., tangent[0]] = uu * half[tangent[0]]
                local_face[..., tangent[1]] = vv * half[tangent[1]]
                samples.append(local_face.reshape(-1, 3))
        local = torch.cat(samples, dim=0)
    else:
        raise ValueError(f"unsupported primitive family {typ!r}")

    # Frame rows are local axes in world coordinates.
    return anchor + local @ frame


def _primitive_sdf_torch(points, typ, anchor, frame, sizes):
    """Differentiable SDF with differentiable pose and dimensions.

    `frame` contains world-space primitive axes as rows. Cone coordinates are
    centered for numerical stability even though `anchor` remains its base center.
    """
    import torch
    if typ == "cone":
        center = anchor + 0.5 * sizes["height"] * frame[2]
    else:
        center = anchor
    local = (points - center) @ frame.t()
    if typ == "sphere":
        return local.norm(dim=-1) - sizes["radius"]
    if typ in ("cylinder", "disk"):
        radial = torch.sqrt((local[:, :2] ** 2).sum(-1) + 1e-12) - sizes["radius"]
        axial = local[:, 2].abs() - 0.5 * sizes["height"]
        outside = torch.sqrt(torch.clamp(radial, min=0) ** 2
                             + torch.clamp(axial, min=0) ** 2 + 1e-12)
        return outside + torch.clamp(torch.maximum(radial, axial), max=0.0)
    if typ in ("box", "plane"):
        half = (sizes["half_extents"] if typ == "box"
                else torch.cat([sizes["half_sizes"], sizes["thickness"].reshape(1)]))
        q = local.abs() - half
        return (torch.clamp(q, min=0).norm(dim=-1)
                + torch.clamp(q.max(dim=-1).values, max=0.0))
    if typ == "cone":
        height = sizes["height"]
        rb, rt = sizes["radius_base"], sizes["radius_top"]
        z = local[:, 2] + 0.5 * height
        paba = z / (height + 1e-12)
        radial = torch.sqrt((local[:, :2] ** 2).sum(-1) + 1e-12)
        cax = torch.clamp(
            radial - torch.where(paba < 0.5, rb, rt), min=0.0)
        cay = (paba - 0.5).abs() - 0.5
        rba = rt - rb
        baba = height * height
        k = rba * rba + baba
        f = torch.clamp((rba * (radial - rb) + paba * baba) / (k + 1e-12), 0, 1)
        cbx = radial - rb - f * rba
        cby = paba - f
        sign = torch.where((cbx < 0) & (cay < 0), -torch.ones_like(cbx),
                           torch.ones_like(cbx))
        return sign * torch.sqrt(torch.minimum(
            cax * cax + cay * cay * baba,
            cbx * cbx + cby * cby * baba) + 1e-12)
    raise ValueError(f"unsupported primitive family {typ!r}")


def _optimize_enclosing_primitive(prim, points, normals, dim_ranges, initializations,
                                  max_rot_deg=75.0, iters=300, device="cpu",
                                  best_effort=False, orientation_points=None):
    """Fit a compact enclosing primitive using one family-independent energy.

    Positive SDF is outside. The loss first enforces containment, then reduces
    interior clearance and volume. Surface-normal evidence decides which local
    translation axes admit a support-balance constraint; the remaining axes use
    the placed primitive as a prior.
    """
    import torch

    typ = prim["type"]
    anchor0_np, frame0_np = _primitive_frame(prim)
    specs = _primitive_size_specs(prim, dim_ranges)
    if not specs:
        raise ValueError(f"primitive {typ!r} has no optimizable dimensions")
    P_np = np.asarray(points, np.float32)
    N_np = np.asarray(normals, np.float32)
    lo = np.percentile(P_np, 2, axis=0)
    hi = np.percentile(P_np, 98, axis=0)
    geom_scale = max(float(np.linalg.norm(hi - lo)), 1e-3)
    geom_center_np = P_np.mean(0)
    P_base = torch.tensor(P_np, dtype=torch.float32, device=device)
    N = torch.tensor(N_np, dtype=torch.float32, device=device)
    N = N / (N.norm(dim=-1, keepdim=True) + 1e-9)
    anchor0 = torch.tensor(anchor0_np, dtype=torch.float32, device=device)
    frame0 = torch.tensor(frame0_np, dtype=torch.float32, device=device)
    geom_center = torch.tensor(geom_center_np, dtype=torch.float32, device=device)
    orientation_np = (np.asarray(orientation_points, np.float32)
                      if orientation_points is not None and len(orientation_points)
                      else P_np)
    orientation_tensor = torch.tensor(
        orientation_np, dtype=torch.float32, device=device)
    centered_points = orientation_tensor - orientation_tensor.mean(0)
    target_covariance = centered_points.t() @ centered_points / max(len(orientation_np), 1)
    target_covariance = target_covariance / (torch.trace(target_covariance) + 1e-9)
    reverse_ids = np.linspace(0, len(P_np) - 1, min(600, len(P_np)), dtype=int)
    reverse_target = P_base[torch.as_tensor(
        reverse_ids, dtype=torch.long, device=device)]
    max_rot = np.radians(max_rot_deg)

    def make_sizes(raw):
        grouped = {}
        for index, (key, component, _value, bounds) in enumerate(specs):
            if bounds is None:
                value = torch.exp(raw[index])
            else:
                lower, upper = float(bounds[0]), float(bounds[1])
                value = lower + (upper - lower) * torch.sigmoid(raw[index])
            if component is None:
                grouped[key] = value
            else:
                grouped.setdefault(key, {})[component] = value
        for key in ("half_extents", "half_sizes"):
            if key in grouped:
                grouped[key] = torch.stack(
                    [grouped[key][i] for i in sorted(grouped[key])])
        return grouped

    def raw_sizes(values):
        raw = []
        for key, component, default, bounds in specs:
            if key in values:
                value = values[key]
                if component is not None:
                    value = np.asarray(value, float)[component]
            elif component is not None:
                value = np.asarray(prim[key], float)[component]
            else:
                value = default
            value = max(float(value), 1e-6)
            if bounds is None:
                raw.append(np.log(value))
            else:
                lower, upper = float(bounds[0]), float(bounds[1])
                fraction = np.clip((value - lower) / max(upper - lower, 1e-9), 0.002, 0.998)
                raw.append(np.log(fraction / (1.0 - fraction)))
        return raw

    initial_sizes = make_sizes(torch.tensor(raw_sizes(prim), device=device))
    volume_ref = max(float(_primitive_volume_torch(typ, initial_sizes)), 1e-9)
    seed_center = (anchor0 + 0.5 * initial_sizes["height"] * frame0[2]
                   if typ == "cone" else anchor0)
    support_count = max(1, len(P_np) // 50)

    candidates = []
    for init_R, init_t, init_sizes, init_name in initializations:
        rot0 = Rotation.from_matrix(np.asarray(init_R, float)).as_rotvec()
        rotation = torch.tensor(rot0, dtype=torch.float32, device=device, requires_grad=True)
        translation = torch.tensor(np.asarray(init_t, float) / geom_scale,
                                   dtype=torch.float32, device=device, requires_grad=True)
        size_raw = torch.tensor(raw_sizes(init_sizes), dtype=torch.float32,
                                device=device, requires_grad=True)
        optimizer = torch.optim.Adam([rotation, translation, size_raw], lr=0.012)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(iters), 1), eta_min=0.0005)
        # Keep the per-initialization best entirely on the device.  Reading the
        # scalar loss (and all diagnostic terms on an improvement) into Python on
        # every Adam step would serialize the otherwise asynchronous GPU loop.
        # A scalar tensor mask applies the strict `<` update
        # rule without a device-to-host synchronization.
        best_loss = torch.full((), float("inf"), device=device)
        best_rotation = rotation.detach().clone()
        best_translation = translation.detach().clone()
        best_size_raw = size_raw.detach().clone()
        best_terms_t = torch.zeros(9, dtype=torch.float32, device=device)
        best_observability_t = torch.zeros(3, dtype=torch.float32, device=device)
        for _ in range(int(iters)):
            optimizer.zero_grad()
            skew = torch.stack([
                torch.stack([rotation[0] * 0, -rotation[2], rotation[1]]),
                torch.stack([rotation[2], rotation[0] * 0, -rotation[0]]),
                torch.stack([-rotation[1], rotation[0], rotation[0] * 0]),
            ])
            assembly = torch.matrix_exp(skew)
            frame = frame0 @ assembly.t()
            sizes = make_sizes(size_raw)
            query = P_base.detach().clone().requires_grad_(True)
            anchor = assembly @ anchor0 + translation * geom_scale
            primitive_center = (anchor + 0.5 * sizes["height"] * frame[2]
                                if typ == "cone" else anchor)
            signed = _primitive_sdf_torch(query, typ, anchor, frame, sizes)
            primitive_normal, = torch.autograd.grad(
                signed.sum(), query, create_graph=True)
            primitive_normal = primitive_normal / (
                primitive_normal.norm(dim=-1, keepdim=True) + 1e-9)
            normalized = signed / geom_scale
            outside = torch.relu(normalized)
            inside = torch.relu(-normalized)
            worst_count = max(1, len(P_np) // 20)
            worst = torch.topk(outside, worst_count, sorted=False).values
            # L1 distances retain a non-vanishing gradient at the boundary. A
            # squared clearance term is ineffective once the fit is close and
            # leaves oversized primitives around thin geometry.
            containment = outside.mean() + 4.0 * worst.mean()
            clearance = inside.mean()
            cosine = (primitive_normal * N).sum(-1).clamp(-1.0, 1.0)
            near_weight = torch.exp(-signed.abs().detach() / (0.2 * geom_scale)).clamp(0.1, 1.0)
            normal = (near_weight * (1.0 - cosine.abs())).sum() / near_weight.sum()
            center = ((primitive_center - geom_center) / geom_scale).square().sum()
            # A midpoint is evidence for the latent center only when surface normals
            # support BOTH sides of that primitive-frame axis. With one-sided data the
            # same midpoint is arbitrary, so that axis stays near its initialization.
            local_normals = N @ frame.t()
            positive_evidence = torch.relu(local_normals - 0.25).mean(0)
            negative_evidence = torch.relu(-local_normals - 0.25).mean(0)
            observability = (
                2.0 * torch.minimum(positive_evidence, negative_evidence)
                / (positive_evidence + negative_evidence + 1e-9)).detach()
            local_geometry = ((query - primitive_center) @ frame.t()) / geom_scale
            support_positive = torch.topk(
                local_geometry, support_count, dim=0, sorted=False).values.mean(0)
            support_negative = torch.topk(
                -local_geometry, support_count, dim=0, sorted=False).values.mean(0)
            balance_axis = (support_positive - support_negative).square()
            balance = ((observability * balance_axis).sum()
                       / (observability.sum() + 1e-6))
            seed_delta = ((primitive_center - seed_center) @ frame.t()) / geom_scale
            seed_prior = (((1.0 - observability) * seed_delta.square()).sum()
                          / ((1.0 - observability).sum() + 1e-6))
            compactness = _primitive_volume_torch(typ, sizes) / volume_ref
            # Surface-sample and solid-primitive second moments have different
            # eigenvalue magnitudes. They agree on axes, not on the dimensions that
            # produced those eigenvalues, so this term may steer rotation only.
            orientation_sizes = {
                key: value.detach() for key, value in sizes.items()}
            moment_alignment = (
                _primitive_covariance_torch(typ, orientation_sizes, frame)
                - target_covariance).square().sum()
            proxy_samples = _primitive_surface_samples_torch(
                typ, anchor, frame.detach(), sizes, device)
            reverse_distance = torch.cdist(proxy_samples, reverse_target).min(1).values
            # Ignore the furthest quarter: clipped/local observations need not
            # contain evidence for artificial proxy caps or every closure patch.
            reverse_keep = max(1, 3 * len(reverse_distance) // 4)
            reverse_surface = torch.topk(
                -reverse_distance, reverse_keep, sorted=False).values.neg().mean()
            reverse_surface = reverse_surface / geom_scale
            # Translation should bisect opposing observed supports whenever both
            # sides are actually visible.  The observability factor makes this a
            # no-op for one-sided scans, while the larger coefficient prevents the
            # clearance/volume terms from parking an otherwise valid enclosure
            # against only one side of a thin feature.
            balance_weight = 4.0 + 32.0 * observability.mean()
            if best_effort:
                # If the family/ranges cannot enclose everything, minimize the
                # physical violation first. A low containment weight would
                # sacrifice most of a part for a balanced-looking
                # proxy, which is not a valid grasping surrogate.
                loss = (40.0 * containment + 0.5 * clearance + 0.12 * normal
                        + balance_weight * balance + 0.20 * seed_prior
                        + 0.02 * compactness + 50.0 * moment_alignment
                        + 1.5 * reverse_surface)
            else:
                loss = (40.0 * containment + 2.0 * clearance + 0.12 * normal
                        + balance_weight * balance + 0.20 * seed_prior
                        + 0.08 * compactness + 50.0 * moment_alignment
                        + 1.5 * reverse_surface)
            detached_loss = loss.detach()
            detached_terms = torch.stack([
                term.detach() for term in (
                    containment, clearance, normal, center, balance, compactness,
                    seed_prior, moment_alignment, reverse_surface)
            ])
            improved = detached_loss < best_loss
            best_loss = torch.where(improved, detached_loss, best_loss)
            best_rotation = torch.where(
                improved, rotation.detach(), best_rotation)
            best_translation = torch.where(
                improved, translation.detach(), best_translation)
            best_size_raw = torch.where(
                improved, size_raw.detach(), best_size_raw)
            best_terms_t = torch.where(
                improved, detached_terms, best_terms_t)
            best_observability_t = torch.where(
                improved, observability.detach(), best_observability_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([rotation, translation, size_raw], 10.0)
            optimizer.step()
            with torch.no_grad():
                angle = rotation.norm()
                rotation.mul_(torch.where(
                    angle > max_rot, max_rot / angle,
                    torch.ones_like(angle)))
            scheduler.step()

        with torch.no_grad():
            best_state = (
                float(best_loss), best_rotation, best_translation,
                best_size_raw,
                tuple(float(term) for term in best_terms_t),
                best_observability_t.cpu().numpy())
            _, rotation_best, translation_best, size_best, best_terms, best_observability = best_state
            rotation.copy_(rotation_best)
            translation.copy_(translation_best)
            size_raw.copy_(size_best)
            skew = torch.stack([
                torch.stack([rotation[0] * 0, -rotation[2], rotation[1]]),
                torch.stack([rotation[2], rotation[0] * 0, -rotation[0]]),
                torch.stack([-rotation[1], rotation[0], rotation[0] * 0]),
            ])
            assembly = torch.matrix_exp(skew)
            frame = frame0 @ assembly.t()
            sizes = make_sizes(size_raw)
            anchor = assembly @ anchor0 + translation * geom_scale
            primitive_center = (anchor + 0.5 * sizes["height"] * frame[2]
                                if typ == "cone" else anchor)
            signed = _primitive_sdf_torch(P_base, typ, anchor, frame, sizes)
            result_sizes = {}
            for key, value in sizes.items():
                result_sizes[key] = (value.detach().cpu().numpy().tolist()
                                     if value.ndim else float(value))
            candidates.append({
                "name": init_name,
                "loss": best_state[0],
                "R": assembly.cpu().numpy(),
                "t": (translation * geom_scale).cpu().numpy(),
                "sizes": result_sizes,
                "sdf": signed.cpu().numpy(),
                "center_offset": float((primitive_center - geom_center).norm()),
                "normal_loss": best_terms[2],
                "clearance_loss": best_terms[1],
                "containment_loss": best_terms[0],
                "center_loss": best_terms[3],
                "balance_loss": best_terms[4],
                "volume_ratio": best_terms[5],
                "seed_prior_loss": best_terms[6],
                "moment_alignment_loss": best_terms[7],
                "reverse_surface_loss": best_terms[8],
                "axis_observability": best_observability.tolist(),
            })

    best = min(candidates, key=lambda item: item["loss"])
    signed = best.pop("sdf")
    outside = np.maximum(signed, 0.0)
    inside = np.maximum(-signed, 0.0)
    tolerance = 0.005 * geom_scale
    diagnostics = {
        "objective": round(best["loss"], 6),
        "objective_mode": "balanced_best_effort" if best_effort else "enclosure",
        "initialization": best["name"],
        "geometry_scale": round(geom_scale, 6),
        "outside_fraction": round(float((outside > tolerance).mean()), 4),
        "outside_p95": round(float(np.percentile(outside, 95)), 6),
        "outside_max": round(float(outside.max()), 6),
        "mean_inside_clearance": round(float(inside.mean()), 6),
        "normal_cosine": round(1.0 - best["normal_loss"], 4),
        "center_offset": round(best["center_offset"], 6),
        "support_balance": round(float(np.sqrt(best["balance_loss"])), 6),
        "volume_ratio": round(best["volume_ratio"], 4),
        "axis_observability": [round(float(value), 4)
                               for value in best["axis_observability"]],
        "energy": {
            "containment": round(best["containment_loss"], 6),
            "clearance": round(best["clearance_loss"], 6),
            "normal": round(best["normal_loss"], 6),
            "center": round(best["center_loss"], 6),
            "support_balance": round(best["balance_loss"], 6),
            "unobserved_seed_prior": round(best["seed_prior_loss"], 6),
            "moment_alignment": round(best["moment_alignment_loss"], 6),
            "proxy_to_target": round(best["reverse_surface_loss"], 6),
        },
    }
    return best["R"], best["t"], best["sizes"], diagnostics


def fit_assembly_pose(prim, voi_verts, voi_faces, dim_ranges=None, forbidden_faces=None,
                      device="cpu", max_rot_deg=170.0, objective_iters=300,
                      orientation_verts=None, orientation_faces=None):
    """STAGE 2: fit a compact enclosing primitive to the local VOI geometry.

    A family-independent differentiable SDF objective optimizes pose and size:

      * positive SDF, with extra weight on the worst 5%, enforces containment;
      * negative SDF measures interior clearance and pulls the boundary inward;
      * primitive volume weakly prefers the tightest feasible enclosure;
      * SDF gradients provide closest-surface normals for normal agreement;
      * opposing robust support distances constrain translation only along axes
        with two-sided surface-normal evidence;
      * axes lacking two-sided evidence retain the placed primitive center rather
        than inventing a center from a one-sided surface patch;
      * a small pose prior resolves rotations unsupported by geometry.

    Family-specific analytic fits are used only as alternative initializations.
    They do not define the result and do not gate it by contact-band coverage.
    The return value is the rigid move carrying the annotated hand+primitive
    assembly onto the fit:

        (R_a, t, size_updates, info)   with   x_fitted = R_a @ x_annot + t

    Rotation is bounded by `max_rot_deg`; sizes remain inside the annotated
    config-space `dim_ranges`. `forbidden_faces` is intentionally not applied to
    target geometry: it constrains where fingers may touch, not which object
    surface must be enclosed."""
    Iden = np.eye(3); zero = np.zeros(3)
    typ = prim.get("type")
    info = {"family": typ}
    if voi_faces is None or len(voi_faces) == 0:
        info["pose_fit"] = "no_geometry"
        return Iden, zero, {}, info
    P, N = _sample_surface_with_normals(voi_verts, voi_faces, n=3000, seed=0)
    # A convex primitive contains every triangle when it contains its vertices.
    # Add a deterministic vertex subset to the area samples so thin extrema are
    # represented even when their faces occupy little area.
    import trimesh
    mesh = trimesh.Trimesh(np.asarray(voi_verts, float), np.asarray(voi_faces),
                           process=False)
    if len(mesh.vertices):
        count = min(2000, len(mesh.vertices))
        vertex_ids = np.linspace(0, len(mesh.vertices) - 1, count, dtype=int)
        P = np.concatenate([P, np.asarray(mesh.vertices)[vertex_ids]], axis=0)
        N = np.concatenate([N, np.asarray(mesh.vertex_normals)[vertex_ids]], axis=0)
    if len(P) < 50:
        info["pose_fit"] = "no_geometry"
        return Iden, zero, {}, info

    ranges = dim_ranges or {}

    def _clamp_sizes(sizes):
        clamped = {}
        for k, v in list(sizes.items()):
            if k == "half_extents":
                r = ranges.get("half_extents")
                if r is not None:
                    arr = np.asarray(r, float)
                    sizes[k] = np.clip(np.asarray(v, float), arr[:, 0], arr[:, 1]).tolist()
            else:
                rr = ranges.get(k)
                if rr is not None:
                    nv = float(np.clip(v, float(rr[0]), float(rr[1])))
                    if nv != float(v):
                        clamped[k] = round(float(v), 5)
                    sizes[k] = nv
                else:
                    sizes[k] = float(v)
        if clamped:
            info["clamped"] = clamped
        return sizes

    # ---- per-family robust pose+size fit
    if typ in ("cylinder", "disk"):
        axis0 = np.asarray(prim["axis"], float); axis0 /= (np.linalg.norm(axis0) + 1e-9)
        center0 = np.asarray(prim["center"], float)
        fit_axis, fit_center, r_fit, h_fit, fi = fit_assembly_to_geometry(
            prim, voi_verts, voi_faces, dim_ranges, device=device)
        R_a = _align_axis_R(axis0, fit_axis)
        t = fit_center - R_a @ center0
        sizes = {k: float(v) for k, v in (("radius", r_fit), ("height", h_fit)) if k in prim}
        info.update(fi)
    elif typ == "sphere":
        c_fit, r_fit = _fit_sphere_irls(P, N, prim["center"], prim["radius"])
        R_a = Iden; t = c_fit - np.asarray(prim["center"], float)
        sizes = _clamp_sizes({"radius": r_fit})
        info["fitted"] = {"radius": round(sizes["radius"], 5)}
    elif typ == "box":
        R_f, c_fit, half_f = _fit_box_irls(P, N, prim["rotation"])
        Rc, half_c = _match_box_frame(R_f, half_f, prim["rotation"])
        R_a = Rc.T @ np.asarray(prim["rotation"], float)   # rows: R0 @ R_a.T == Rc
        t = c_fit - R_a @ np.asarray(prim["center"], float)
        sizes = _clamp_sizes({"half_extents": half_c.tolist()})
        info["fitted"] = {"half_extents": [round(x, 5) for x in sizes["half_extents"]]}
    elif typ == "cone":
        a_fit, base_fit, rb, rt, h_fit, inl = _fit_cone_irls(P, N, prim)
        axis0 = np.asarray(prim["axis"], float); axis0 /= (np.linalg.norm(axis0) + 1e-9)
        R_a = _align_axis_R(axis0, a_fit)
        t = base_fit - R_a @ np.asarray(prim["base_center"], float)
        sizes = _clamp_sizes({"radius_base": rb, "radius_top": rt, "height": h_fit})
        info["fitted"] = {k: round(v, 5) for k, v in sizes.items()}
        info["inlier_frac"] = inl
    elif typ == "plane":
        n_fit, c_fit, th = _fit_plane_irls(P, N, prim)
        n0 = np.asarray(prim["normal"], float); n0 /= (np.linalg.norm(n0) + 1e-12)
        R_a = _align_axis_R(n0, n_fit)
        c0r = R_a @ np.asarray(prim["center"], float)
        t = float((c_fit - c0r) @ n_fit) * n_fit           # normal-only translation
        sizes = _clamp_sizes({"thickness": th})
        info["fitted"] = {"thickness": round(sizes["thickness"], 5)}
    else:
        info["pose_fit"] = "unsupported_family"
        return Iden, zero, {}, info

    analytic_info = dict(info)
    try:
        orientation_points = None
        if orientation_verts is not None and orientation_faces is not None \
                and len(orientation_faces):
            orientation_points, _ = _sample_surface_with_normals(
                orientation_verts, orientation_faces, n=3000, seed=71)
        opt_R, opt_t, opt_sizes, objective_info = _optimize_enclosing_primitive(
            prim, P, N, dim_ranges,
            [(Iden, zero, prim, "seat"), (R_a, t, sizes, "analytic")],
            max_rot_deg=max_rot_deg, iters=objective_iters, device=device,
            orientation_points=orientation_points)
        # For very dense meshes, the first solve sees area samples plus 2k
        # vertices. Add the worst missed full-mesh vertices as active constraints
        # and refine. This turns sampled containment into whole-triangle
        # containment for convex primitive families without making every Adam
        # iteration scale with the complete mesh.
        constraint_rounds = 0
        if len(mesh.vertices) > 2000:
            for _ in range(2):
                fitted_for_check = transform_primitive(prim, 1.0, opt_R, opt_t)
                fitted_for_check.update(opt_sizes)
                mesh_signed = _sdf_points(mesh.vertices, fitted_for_check, device)
                tolerance = 0.005 * objective_info["geometry_scale"]
                violated = np.where(mesh_signed > tolerance)[0]
                if not len(violated):
                    break
                order = violated[np.argsort(mesh_signed[violated])[-min(1000, len(violated)):]]
                P = np.concatenate([P, np.asarray(mesh.vertices)[order]], axis=0)
                N = np.concatenate([N, np.asarray(mesh.vertex_normals)[order]], axis=0)
                opt_R, opt_t, opt_sizes, objective_info = _optimize_enclosing_primitive(
                    prim, P, N, dim_ranges,
                    [(opt_R, opt_t, opt_sizes, "active_constraint_refine")],
                    max_rot_deg=max_rot_deg,
                    iters=max(120, objective_iters // 2), device=device,
                    orientation_points=orientation_points)
                constraint_rounds += 1
    except Exception as error:
        info["pose_fit"] = "objective_failed_analytic_fallback"
        info["objective_error"] = f"{type(error).__name__}: {error}"
        info["assembly_rotation_deg"] = round(_rot_angle_deg(R_a), 3)
        info["assembly_translation"] = round(float(np.linalg.norm(t)), 5)
        return R_a, t, sizes, info

    fitted_for_check = transform_primitive(prim, 1.0, opt_R, opt_t)
    fitted_for_check.update(opt_sizes)
    mesh_signed = _sdf_points(mesh.vertices, fitted_for_check, device)
    mesh_tolerance = 0.005 * objective_info["geometry_scale"]
    if float((mesh_signed > mesh_tolerance).mean()) > 0.02:
        opt_R, opt_t, opt_sizes, objective_info = _optimize_enclosing_primitive(
            prim, P, N, dim_ranges,
            [(opt_R, opt_t, opt_sizes, "infeasible_balance_refine")],
            max_rot_deg=max_rot_deg, iters=max(220, objective_iters // 2),
            device=device, best_effort=True,
            orientation_points=orientation_points)
        fitted_for_check = transform_primitive(prim, 1.0, opt_R, opt_t)
        fitted_for_check.update(opt_sizes)
        mesh_signed = _sdf_points(mesh.vertices, fitted_for_check, device)
        mesh_tolerance = 0.005 * objective_info["geometry_scale"]
    objective_info["mesh_outside_fraction"] = round(
        float((mesh_signed > mesh_tolerance).mean()), 4)
    objective_info["mesh_outside_max"] = round(
        float(np.maximum(mesh_signed, 0.0).max()), 6)
    objective_info["constraint_rounds"] = constraint_rounds

    info = {
        "family": typ,
        "analytic_initialization": analytic_info,
        **objective_info,
        "assembly_rotation_deg": round(_rot_angle_deg(opt_R), 3),
        "assembly_translation": round(float(np.linalg.norm(opt_t)), 5),
        "fitted": {
            key: ([round(float(item), 5) for item in value]
                  if isinstance(value, list) else round(float(value), 5))
            for key, value in opt_sizes.items()
        },
    }
    info["pose_fit"] = (
        "optimized_enclosure" if info["mesh_outside_fraction"] <= 0.02
        else "balanced_best_effort_not_enclosed"
    )
    return opt_R, opt_t, opt_sizes, info
