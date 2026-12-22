"""Hand<->primitive contact model + contact-constrained pose solver.

Contact keeps hand edits anchored: after an edit the MANO hand is projected so that (a) it never
penetrates the primitive and (b) the vertices that were touching stay on the surface. Hand motion is
therefore *limited by contact*: the hand cannot be pushed through the object; it slides along or rests on the surface.
"""
import numpy as np
import torch
import smplx
from scipy.spatial.transform import Rotation

from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as psdf
from fulldexart.grasp_synthesis.grasp_taxonomy import mano_prior as MP
from fulldexart.grasp_synthesis.grasp_taxonomy import oppositions as OPP

_MODEL = {}


def get_model(device="cpu", is_rhand=True):
    """The MANO hand model of one side (right by default) on `device`: no PCA, flat hand mean."""
    key = (str(device), bool(is_rhand))
    if key not in _MODEL:
        from fulldexart.scene.grasp import pin_kinematic_tree_to_host
        _MODEL[key] = pin_kinematic_tree_to_host(
            smplx.create(model_path=MP.mano_file(bool(is_rhand)), model_type="mano",
                         use_pca=False, is_rhand=bool(is_rhand),
                         flat_hand_mean=True).to(device))
    return _MODEL[key]


def mano_faces(params=None, device="cpu"):
    """Topology for the side declared by a MANO parameter dictionary."""
    is_rhand = True if params is None else bool(params.get("is_rhand", True))
    return np.asarray(get_model(device, is_rhand=is_rhand).faces, np.int64)


def mano_forward(params, device="cpu"):
    """params: dict with betas(10) global_orient(3) hand_pose(45) transl(3) scale.
    Returns world vertices (778,3) and joints (16,3) as tensors (differentiable
    wrt any leaf tensors passed in params)."""
    if params.get('native_smplx_hand') is not None:
        from fulldexart.scene.native_smplx_hand import forward
        return forward(params,device)
    m = get_model(device, is_rhand=bool(params.get("is_rhand", True)))
    def col(x, n):
        t = x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        return t.reshape(1, n)
    o = m(betas=col(params["betas"], 10), global_orient=col(params["global_orient"], 3),
          hand_pose=col(params["hand_pose"], 45), transl=torch.zeros(1, 3, device=device))
    s = params["scale"] if torch.is_tensor(params["scale"]) else float(params["scale"])
    transl = params["transl"] if torch.is_tensor(params["transl"]) else \
        torch.as_tensor(np.asarray(params["transl"]), dtype=torch.float32, device=device)
    V = s * o.vertices[0] + transl
    J = s * o.joints[0] + transl
    return V, J


# ---- side-correct contact preservation (anti-tunneling) ----------------------
# On a THIN primitive the signed-distance surface (|sdf|->0) and the penetration
# barrier (its max depth is the primitive's OWN thinness) are both too weak to hold a
# contact on the side it started on: the optimizer finds a cheaper path THROUGH the
# object (for example the thumb crossing a thin rod onto the fingers' side). Two
# ingredients prevent it independently of the primitive thickness, and are shared by the contact
# solvers (reshape / snap / resolve):
#   * per-finger balancing  — a small patch (thumb ~9 verts) is not drowned out by a
#     large one (four wrapped fingers, hundreds) in the averaged anchor loss, and
#   * a base-normal side-lock — a wall at the primitive's medial axis placed along each
#     contact's OWN base outward normal, so crossing to the far side costs a full inward
#     chord no matter how thin the object is.
_FINGER_OF_V = None


def _finger_of_vertex():
    """(778,) array: which finger ('Thumb'/'Index'/… or 'palm') each MANO vertex
    belongs to, from the fixed hand-region segmentation."""
    global _FINGER_OF_V
    if _FINGER_OF_V is None:
        from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
        fin = {r["id"]: (r.get("default_finger") or "palm") for r in HR.regions()}
        rov = HR.region_of_vertex()
        _FINGER_OF_V = np.array([fin.get(int(r), "palm") for r in rov])
    return _FINGER_OF_V


def _perfinger_weights(anchor_np, device):
    """Weight per anchor vertex so each finger's contact patch contributes EQUALLY to
    the anchor loss (normalized to mean 1, so overall loss magnitude is unchanged).
    Without this a small thumb pad is averaged away by a big multi-finger wrap."""
    fa = _finger_of_vertex()[np.asarray(anchor_np)]
    w = np.ones(len(fa), np.float32)
    for f in set(fa.tolist()):
        m = fa == f
        w[m] = 1.0 / max(int(m.sum()), 1)
    w = w / (w.mean() + 1e-9)
    return torch.tensor(w.astype(np.float32), device=device)


def _base_normals(V0, prim, anchor_t, device):
    """Outward unit SDF normal at each base-contact vertex (grad of the base sdf).

    `enable_grad` because callers legitimately compute targets inside `torch.no_grad()`,
    where `requires_grad_(True)` is a no-op and the backward pass then fails."""
    with torch.enable_grad():
        Vg = V0.detach().clone().requires_grad_(True)
        psdf.sdf(Vg, prim, device).sum().backward()
        n0 = Vg.grad[anchor_t]
        return (n0 / (n0.norm(dim=1, keepdim=True) + 1e-9)).detach()


def _thin_half(prim):
    """Half-thickness at the primitive's THINNEST — surface to medial axis. Tells a
    plate (2 mm) from a log (60 mm), which is what decides whether a hand can cross the
    object without the penetration barrier ever charging much."""
    t = prim.get("type")
    if t == "sphere":
        return float(prim["radius"])
    if t in ("cylinder", "disk"):
        return min(float(prim["radius"]), 0.5 * float(prim["height"]))
    if t == "box":
        return float(np.abs(np.asarray(prim["half_extents"], float)).min())
    if t == "cone":
        return min(float(prim["radius_base"]), float(prim["radius_top"]),
                   0.5 * float(prim["height"]))
    if t == "plane":
        return 0.0
    return float("inf")


def _prim_span(prim):
    """Largest half-dimension — how far inward a normal may have to travel to reach the
    medial axis (a contact on a plate's EDGE is half the plate away from it)."""
    t = prim.get("type")
    if t == "sphere":
        return float(prim["radius"])
    if t in ("cylinder", "disk"):
        return max(float(prim["radius"]), 0.5 * float(prim["height"]))
    if t == "box":
        return float(np.abs(np.asarray(prim["half_extents"], float)).max())
    if t == "cone":
        return max(float(prim["radius_base"]), float(prim["radius_top"]),
                   0.5 * float(prim["height"]))
    if t == "plane":
        return float(np.abs(np.asarray(prim["half_sizes"], float)).max())
    return 1.0


def _inward_allow(V0, prim, anchor_t, n0, device, steps=None, span=None):
    """Per-anchor inward travel (along -n0) to the primitive's MEDIAL axis: the depth
    past which the vertex would begin EXITING the far side. Legitimate grow/shrink stays
    well short of it; a through-object jump exceeds it. Thickness-independent, analytic.

    The march is sized from the PRIMITIVE, not from the point cloud: it has to reach
    across the object's longest half-dimension (a contact on a card's edge is a whole
    card-width from the medial plane) while resolving its shortest (a 2 mm card needs a
    step well below its thickness)."""
    Va = V0[anchor_t].detach()
    if span is None:
        span = 2.2 * _prim_span(prim)
    if steps is None:
        res = max(0.25 * _thin_half(prim), 1e-4)
        steps = int(min(max(span / res, 24), 512))
    best_t = torch.zeros(len(anchor_t), device=device)
    best_d = torch.full((len(anchor_t),), 1e9, device=device)
    for t in torch.linspace(0.0, float(span), steps, device=device):
        dd = psdf.sdf(Va - t * n0, prim, device)
        take = dd < best_d
        best_t = torch.where(take, torch.full_like(best_t, float(t)), best_t)
        best_d = torch.where(take, dd, best_d)
    return best_t.detach()


def _surface_project(P, prim, device="cpu"):
    """Nearest point on the primitive's surface (P - sdf*n). Exact for the convex
    primitives away from their medial axis, which is where contacts live."""
    # enable_grad because the callers build targets inside `with torch.no_grad()`, where
    # requires_grad_ is a no-op and the sdf comes back without a graph
    with torch.enable_grad():
        Q = torch.as_tensor(np.asarray(P, np.float32), device=device).clone().requires_grad_(True)
        d = psdf.sdf(Q, prim, device)
        g, = torch.autograd.grad(d.sum(), Q)
        n = g / (g.norm(dim=1, keepdim=True) + 1e-9)
        return (Q - d[:, None] * n).detach().cpu().numpy()


def resize_targets(P, old_prim, new_prim, device="cpu"):
    """Where contacts `P` should sit after the object changes SHAPE: whichever of
    (a) following the surface feature they were attached to, or
    (b) re-placing on the nearest point of the resized surface,
    asks them to travel less.

    Feature-following is what a reshape means when the surface moves *under* a
    contact: grow a cylinder's radius and every contact rides outward with the wall, and
    both rules agree. They disagree when the feature itself travels along the object: a
    finger curled over the flat END of a handle would chase the receding end face as the
    rod lengthens, which no pinned wrist can follow. A real hand does the other thing: the
    handle grows past the finger and it ends up on the shaft, which is the least-travel
    answer.

    Least-travel also handles disks: a palm on a disk FACE is millimetres from the face and
    a rim's width from the rim, so it stays on the face whichever way the classifier leans."""
    Q = np.asarray(P, np.float32)
    T = np.asarray(PR_remap(Q, old_prim, new_prim, to_surface=True), np.float32)
    S = np.asarray(_surface_project(Q, new_prim, device), np.float32)
    take = np.linalg.norm(S - Q, axis=1) < np.linalg.norm(T - Q, axis=1)
    T[take] = S[take]
    return T


def PR_remap(P, old, new, to_surface=False):
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_remap as PR
    return PR.remap_points(P, old, new, to_surface=to_surface)


def _contact_band(prims, eps, band_mult=1.0):
    """How far off the surface a vertex may sit and still be treated as TOUCHING for the
    purpose of surface adherence. `band_mult*eps` normally, but never more than the
    object's own half-thickness: a 12 mm band on a 4.3 mm card sweeps in the whole thumb
    pad, and adherence then drags it through the plate."""
    thin = min(_thin_half(p) for p in prims) if prims else float("inf")
    return float(min(band_mult * eps, max(thin, 0.5 * eps)))


# Above this local half-thickness a side wall is unnecessary AND unwanted: crossing such
# an object costs the penetration barrier a full deep chord, while a contact wrapping
# around a fat cylinder is legitimate and would trip a normal-direction wall. 2 cm is
# above the thin primitives of the grasp templates and below the fat ones.
SIDE_THIN_GATE = 0.02

# The non-detachment floor is held off for the first `KEEP_WARM` iterations and faded in
# over the next `KEEP_RAMP`, so the opening steps are governed by the terms that decide
# where the grasp goes and the floor only shapes what it converges to. See `_ContactKeep`.
KEEP_WARM = 60
KEEP_RAMP = 100

# Preview solves only (see `_solve_regrip(preview=True)`). A sweep frame runs a reduced
# iteration budget, and at that budget the absolute schedule above is most of the solve:
# the floor would never finish ramping in, so a preview would not be a coarse version of
# the full solve but a differently-shaped one. Expressed as a fraction of the budget the
# preview gets the same shape, scaled.
#
# Not applied to full-quality solves: as a plain replacement it would also rescale any
# short non-preview budget, including every stage of `solve_molded_proxy`, which runs
# `optimize()` at 180/80/60/80 steps and relies on the absolute counts (its three short
# stages never ramp the floor in at all).
KEEP_WARM_FRAC = 0.20
KEEP_RAMP_FRAC = 0.33


def _keep_schedule(iters, resolve_iters, preview):
    """(warm, ramp) in iterations for a `_solve_regrip` budget.

    `min` rather than a straight fraction so a preview can only ever bring the floor in
    SOONER than the absolute schedule, never later: a preview budget large enough that
    the fractions exceed 60/100 is just a full-quality solve and should behave as one.
    """
    if not preview:
        return float(KEEP_WARM), float(KEEP_RAMP)
    total = float(iters + resolve_iters)
    return (min(float(KEEP_WARM), KEEP_WARM_FRAC * total),
            min(float(KEEP_RAMP), KEEP_RAMP_FRAC * total))

# The slip wrist allowance is not restricted to the contact NORMAL: the wrist needs its
# tangential freedom to follow a surface it is sliding on; what stops it riding
# along is the absence of a material-point target, not a directional cage.


class _SideLock:
    """Precomputed outward-normal wall for a contact set. `loss(V)` penalizes any anchor
    vertex traveling inward past the medial axis — zero for all normal grow/shrink,
    unbounded for a jump through the object. Empty-safe.

    The wall is anchored at each vertex's *reference placement*: by default its own base
    position, or the placement the config-space motion commands it to (`ref=`, so a contact that rides a slide
    or a rotation is measured against where it was told to go, not where it started).

    `thin_gate` arms it only where the object is thin (see SIDE_THIN_GATE); on a fat
    primitive the wall is dropped, because there the barrier already forbids crossing and
    a contact travelling around the object must stay free to do so."""
    def __init__(self, V0, prim, anchor_t, device, w_side=300.0, ref=None,
                 thin_gate=None):
        self.w = w_side
        self.idx = anchor_t
        self.on = len(anchor_t) > 0 and w_side > 0
        if not self.on:
            return
        self.Va = (V0[anchor_t] if ref is None else ref).detach()
        n_at = torch.arange(len(self.Va), device=device)
        self.n0 = _base_normals(self.Va, prim, n_at, device)
        self.allow = _inward_allow(self.Va, prim, n_at, self.n0, device)
        if thin_gate is not None:                 # wall only where the object is thin
            keep = torch.where(self.allow <= float(thin_gate))[0]
            self.on = len(keep) > 0
            if not self.on:
                return
            self.idx = self.idx[keep]
            self.Va, self.n0, self.allow = self.Va[keep], self.n0[keep], self.allow[keep]

    def loss(self, V):
        if not self.on:
            return 0.0
        along = ((V[self.idx] - self.Va) * self.n0).sum(1)     # + outward, - inward
        return self.w * torch.clamp(-along - self.allow, min=0).pow(2).sum()


_SHAPE_KEYS = ["center", "axis", "radius", "height", "half_extents", "rotation",
               "base_center", "radius_base", "radius_top"]


def _same_shape(a, b):
    """True if two primitives have identical shape+pose params (a no-op reshape)."""
    va, vb = [], []
    for k in _SHAPE_KEYS:
        if k in a: va += np.asarray(a[k], float).ravel().tolist()
        if k in b: vb += np.asarray(b[k], float).ravel().tolist()
    return len(va) == len(vb) and np.allclose(va, vb, atol=1e-7)


def _base_copy(base_params):
    result = {"betas": np.asarray(base_params["betas"], np.float32),
              "global_orient": np.asarray(base_params["global_orient"], np.float32),
              "hand_pose": np.asarray(base_params["hand_pose"], np.float32),
              "transl": np.asarray(base_params["transl"], np.float32),
              "scale": float(base_params["scale"])}
    # The side flag is required: without it every solved left-hand state would be forwarded
    # through MANO_RIGHT, which mirrors the grasp and makes contact diagnostics wrong
    # even when an identity state is requested.
    if "is_rhand" in base_params:
        result["is_rhand"] = bool(base_params["is_rhand"])
    return result


def _hand_faces(device):
    m = get_model(device)
    return torch.as_tensor(np.asarray(m.faces, dtype=np.int64), device=device)


def _vertex_normals(V, faces):
    """Area-weighted outward vertex normals of a mesh (differentiable wrt V)."""
    return OPP.vertex_normals(V, faces)


class _SelfCollisionTerm:
    """Differentiable inter-finger dense-surface clearance proxy.

    MANO finger segments are open at their palm boundary, so a per-segment signed
    volume test is not well-defined. Vertices alone can miss two triangles crossing
    between their corners; each finger therefore contributes all semantic vertices
    plus centroids of faces wholly inside that finger. Pairwise clearances are
    calibrated from the supplied approved/seed pose, capped by a hand-scale nominal
    clearance, so naturally adjacent fingers are not forced apart while a pair cannot
    collapse substantially further during optimization.
    """

    def __init__(self, base_vertices, device="cpu", max_vertices=None):
        labels = _finger_of_vertex()
        self.device = device
        span = float((base_vertices.max(0).values - base_vertices.min(0).values).norm())
        self.clearance = max(0.006 * span, 1e-4)
        self.parts = {}
        self.face_parts = {}
        faces = _hand_faces(device).detach().cpu().numpy().astype(
            np.int64, copy=False)
        for finger in ("Thumb", "Index", "Mid", "Ring", "Pinky"):
            vertices = np.where(labels == finger)[0]
            if max_vertices is not None and len(vertices) > max_vertices:
                vertices = vertices[np.linspace(
                    0, len(vertices) - 1, max_vertices).astype(int)]
            self.parts[finger] = torch.as_tensor(
                vertices, dtype=torch.long, device=device)
            inside = np.all(labels[faces] == finger, axis=1)
            self.face_parts[finger] = torch.as_tensor(
                faces[inside], dtype=torch.long, device=device)
        self.pair_clearance = {}
        with torch.no_grad():
            local = base_vertices - base_vertices.mean(dim=0, keepdim=True)
            points = {name: self._surface_points(local, name)
                      for name in self.parts}
            names = tuple(self.parts)
            for left_index, left in enumerate(names):
                for right in names[left_index + 1:]:
                    base_min = float(torch.cdist(
                        points[left], points[right]).min())
                    # Stay just inside the annotated separation so the seed has no
                    # artificial force. A small floor still repairs a genuinely
                    # coincident/intersecting seed rather than accepting zero clearance.
                    self.pair_clearance[(left, right)] = max(
                        0.25 * self.clearance,
                        min(self.clearance, 0.95 * base_min))

    def _surface_points(self, vertices, finger):
        triangles = vertices[self.face_parts[finger]]
        return torch.cat((
            vertices[self.parts[finger]], triangles.mean(dim=1)), dim=0)

    def loss(self, vertices, *, static=False):
        terms = []
        names = tuple(self.parts)
        # ``torch.cdist`` evaluates a quadratic expansion. In float32, applying it
        # directly to a millimetre-scale hand translated several metres into a scene
        # catastrophically cancels and can return exactly zero for distinct points.
        # A shared local origin preserves distances and gradients mathematically while
        # keeping the numerical dynamic range at hand scale.
        local_vertices = vertices - vertices.mean(dim=0, keepdim=True)
        points = {name: self._surface_points(local_vertices, name)
                  for name in self.parts}
        for left_index, left in enumerate(names):
            for right in names[left_index + 1:]:
                distance = torch.cdist(
                    points[left], points[right])
                deficit = torch.relu(
                    self.pair_clearance[(left, right)] - distance)
                if static or bool((deficit > 0).any()):
                    terms.append(deficit.pow(2).sum())
        return (torch.stack(terms).sum() if terms
                else vertices.sum() * 0.0)

    def report(self, vertices, max_segments=32):
        records = []
        observed_minima = []
        names = tuple(self.parts)
        with torch.no_grad():
            local_vertices = vertices - vertices.mean(dim=0, keepdim=True)
            local_points = {
                name: self._surface_points(local_vertices, name)
                for name in self.parts}
            world_points = {
                name: self._surface_points(vertices, name)
                for name in self.parts}
            for left_index, left in enumerate(names):
                for right in names[left_index + 1:]:
                    distance = torch.cdist(
                        local_points[left], local_points[right])
                    observed_minima.append(float(distance.min()))
                    clearance = self.pair_clearance[(left, right)]
                    hit = torch.nonzero(distance < clearance, as_tuple=False)
                    for left_local, right_local in hit.tolist():
                        records.append((
                            float(clearance - distance[left_local, right_local]),
                            left, right,
                            world_points[left][left_local].cpu().numpy(),
                            world_points[right][right_local].cpu().numpy(),
                            float(distance[left_local, right_local]),
                        ))
        records.sort(key=lambda item: item[0], reverse=True)
        selected = records[:max_segments]
        return {
            "self_collision_count": int(len(records)),
            "self_collision_clearance": float(self.clearance),
            "self_collision_max_deficit": float(records[0][0]) if records else 0.0,
            "self_collision_min_distance": (
                float(min(observed_minima)) if observed_minima
                else float(self.clearance)),
            "self_collision_pair_clearances": {
                f"{left}-{right}": float(value)
                for (left, right), value in self.pair_clearance.items()},
            "self_collision_pairs": sorted({
                f"{source}-{target}" for _, source, target, _, _, _ in records}),
            "self_collision_segments": [
                {"depth": depth, "start": start.tolist(), "end": end.tolist()}
                for depth, _source, _target, start, end, _distance in selected
            ],
        }


def solve_molded_proxy(base_params, prims, molded_proxy, eps=0.006,
                       band_mult=2.0, snap_band=5.0, iters=180,
                       resolve_iters=80, w_anchor=700.0, w_pin=20000.0,
                       w_pen=800.0, w_snap=70.0, w_normal=5.0,
                       w_reg=2.0, w_offaxis=40.0,
                       pins=None, forbidden_points=None,
                       forbid_band=0.02, w_forbid=400.0,
                       virtual_fingers=None, oppositions=None,
                       contact_groups=None, wrist_give_deg=3.0,
                       wrist_give_tr=0.02, w_wrist=25.0,
                       w_self=15000.0, w_prior=0.01,
                       w_keep=1.0, keep_tol=0.003, w_kp_scale=3.0,
                       mold_penetration_tol=0.0015, keep_transport_tol=0.020,
                       w_side=6000.0,
                       scene_collision=None, w_scene=8000.0, scene_margin=0.002,
                       device="cpu", stage_trace=None,
                       surface_backend="warp", trace_every=0):
    """Make the hand follow a closed primitive-to-surface deformation.

    ``molded_proxy`` contains a fitted primitive surface, its coordinate-wise map
    onto a geometry-conditioned implicit surface, and the extracted closed surface.
    A hand contact is located barycentrically on the primitive and transported by
    the coordinate map. Finger pose plus a tightly bounded wrist correction are
    optimized while hand scale remains fixed.

    The correspondence is the deformation's own: no hand vertex is re-associated with
    the nearest point of the target, so every contact keeps its surface point.
    """
    import trimesh

    pins = [int(index) for index in (pins or []) if 0 <= int(index) < 778]
    plist = list(prims if isinstance(prims, (list, tuple)) else [prims])
    base_vertices = np.asarray(molded_proxy["base_vertices"], np.float32)
    base_faces = np.asarray(molded_proxy.get("base_faces", molded_proxy["faces"]), np.int64)
    mapped_base_vertices = np.asarray(
        molded_proxy.get("mapped_base_vertices", molded_proxy["vertices"]), np.float32)
    molded_vertices = np.asarray(molded_proxy["vertices"], np.float32)
    mesh_faces = np.asarray(molded_proxy["faces"], np.int64)
    base_mesh = trimesh.Trimesh(base_vertices, base_faces, process=False)
    molded_mesh = trimesh.Trimesh(molded_vertices, mesh_faces, process=False)
    molded_query = trimesh.proximity.ProximityQuery(molded_mesh)
    target_vertices = np.asarray(molded_proxy.get("target_vertices", []), np.float32)
    target_faces = np.asarray(molded_proxy.get("target_faces", []), np.int64)
    target_mesh = (trimesh.Trimesh(target_vertices, target_faces, process=False)
                   if len(target_faces) else None)
    target_query = (trimesh.proximity.ProximityQuery(target_mesh)
                    if target_mesh is not None else None)
    collision_vertices = np.asarray(
        molded_proxy.get("collision_vertices", molded_vertices), np.float32)
    collision_faces = np.asarray(
        molded_proxy.get("collision_faces", mesh_faces), np.int64)
    collision_mesh = trimesh.Trimesh(
        collision_vertices, collision_faces, process=False)
    # Imported GLBs commonly duplicate vertices across material/normal seams. Weld
    # those representation seams before deciding whether the measured semantic mesh
    # is a valid closed SDF; otherwise a geometrically closed box is misclassified as
    # open and needlessly replaced by the reconstructed surrogate.
    collision_mesh.merge_vertices()
    collision_mesh.remove_unreferenced_vertices()
    use_measured_collision = bool(len(collision_faces) and collision_mesh.is_watertight)
    if use_measured_collision:
        collision_mesh.fix_normals()
        if len(collision_mesh.faces) > 1200:
            try:
                simplified = collision_mesh.simplify_quadric_decimation(
                    face_count=1200)
                if len(simplified.faces) and simplified.is_watertight:
                    collision_mesh = simplified
                    collision_mesh.fix_normals()
            except Exception:
                try:
                    import open3d as o3d
                    source = o3d.geometry.TriangleMesh(
                        o3d.utility.Vector3dVector(np.asarray(collision_mesh.vertices)),
                        o3d.utility.Vector3iVector(np.asarray(collision_mesh.faces)))
                    source = source.simplify_quadric_decimation(1200)
                    simplified = trimesh.Trimesh(
                        np.asarray(source.vertices), np.asarray(source.triangles),
                        process=True)
                    if len(simplified.faces) and simplified.is_watertight:
                        collision_mesh = simplified
                        collision_mesh.fix_normals()
                except Exception:
                    pass
        collision_vertices = np.asarray(collision_mesh.vertices, np.float32)
        collision_faces = np.asarray(collision_mesh.faces, np.int64)
    elif not molded_proxy.get('force_actual_collision',False):
        collision_vertices = molded_vertices
        collision_faces = mesh_faces
    tris, tri_normals = psdf.mesh_tris(
        collision_vertices, collision_faces, device)
    requested_surface_backend = str(surface_backend).lower()
    if requested_surface_backend not in {"torch", "warp"}:
        raise ValueError(
            f"Unknown molded-proxy surface backend {requested_surface_backend!r}; "
            "expected 'torch' or 'warp'.")
    # Warp's mesh BVH is the CUDA implementation.  CPU callers remain
    # useful for tests, annotation utilities, and machines without a GPU; they use
    # the exact Torch winding implementation.
    device_type = torch.device(device).type
    surface_backend = (
        "torch" if requested_surface_backend == "warp" and device_type != "cuda"
        else requested_surface_backend)
    warp_surface = None
    if surface_backend == "warp":
        # Deliberately lazy so CPU-only utilities do not need to initialise Warp.
        # This only swaps the implementation of the static mesh query; all
        # objectives, contacts, schedules, and exact final diagnostics below remain
        # the same formulation.
        from fulldexart.grasp_synthesis.grasp_taxonomy.warp_surface import WarpClosedMeshSDF
        warp_surface = WarpClosedMeshSDF(
            collision_vertices, collision_faces, device)

    def surface_signed(points):
        if warp_surface is not None:
            return warp_surface.signed_distance(points)
        return psdf.nearest_surface_mesh_closed(
            points, tris, tri_normals)[2]

    faces_h = _hand_faces(device)

    base_field = None
    if molded_proxy.get('use_base_mesh_sdf',False):
        from fulldexart.grasp_synthesis.grasp_taxonomy.warp_surface import WarpClosedMeshSDF
        base_field=WarpClosedMeshSDF(base_vertices,base_faces,device)

    def old_sdf(points):
        if base_field is not None: return base_field.signed_distance(points)
        return torch.stack([psdf.sdf(points, item, device) for item in plist], 0).min(0).values

    with torch.no_grad():
        V0, _ = mano_forward(base_params, device)
        d0 = old_sdf(V0)
        anchor = torch.where(d0.abs() < band_mult * eps)[0]
        grip = torch.where(d0.abs() < snap_band * eps)[0]
        hand_normals0 = _vertex_normals(V0, faces_h)
    self_collision = _SelfCollisionTerm(V0, device) if w_self > 0 else None
    if len(anchor) == 0 and not pins:
        return _base_copy(base_params), {"status": "no_proxy_contacts"}

    def mapped_targets(indices):
        if len(indices) == 0:
            return None, None, None
        ids = np.asarray(indices, int)
        points = V0[ids].detach().cpu().numpy()
        closest, _, face_ids = trimesh.proximity.ProximityQuery(base_mesh).on_surface(points)
        if molded_proxy.get('preserve_contact_side', False):
            from fulldexart.scene.superquadric_material import oriented_projection
            closest, face_ids = oriented_projection(
                base_mesh, points, hand_normals0[ids].detach().cpu().numpy())
        base_triangles = base_vertices[base_faces[face_ids]]
        barycentric = trimesh.triangles.points_to_barycentric(base_triangles, closest)
        target_triangles = mapped_base_vertices[base_faces[face_ids]]
        target = np.einsum("ni,nij->nj", barycentric, target_triangles)
        old_face_normals = np.asarray(base_mesh.face_normals, float)[face_ids]
        gap = np.einsum("ij,ij->i", points - closest, old_face_normals)
        # Barycentric interpolation of mapped vertices need not lie exactly on
        # the nonlinear implicit surface. Finish the material path by projecting
        # that interpolated destination, rather than the original hand point.
        target, _, target_face = molded_query.on_surface(target)
        target_normal_np = np.asarray(molded_mesh.face_normals, float)[target_face]
        # The closed proxy is an optimization/collision surrogate. Material
        # contacts terminate on the measured target surface itself, so residual
        # reconstruction error cannot leave a visible air gap to the geometry.
        if target_query is not None:
            target, _, actual_face = target_query.on_surface(target)
            actual_normal = np.asarray(target_mesh.face_normals, float)[actual_face]
            actual_normal[np.einsum(
                "ij,ij->i", actual_normal, target_normal_np) < 0.0] *= -1.0
            target_normal_np = actual_normal
        target_normals = torch.as_tensor(
            target_normal_np, dtype=torch.float32, device=device)
        target_t = torch.as_tensor(target, dtype=torch.float32, device=device)
        # Preserve a small exterior clearance, but do not preserve penetration from
        # the pre-mold proxy state.
        gap_t = torch.as_tensor(np.clip(gap, 0.0, eps), dtype=torch.float32, device=device)
        target_t = target_t + gap_t[:, None] * target_normals
        old_normals_t = torch.as_tensor(old_face_normals, dtype=torch.float32, device=device)
        return target_t, old_normals_t, target_normals

    anchor_target, old_surface_normal, new_surface_normal = mapped_targets(
        anchor.detach().cpu().numpy())
    pin_idx = torch.as_tensor(pins, dtype=torch.long, device=device)
    pin_target, _, _ = mapped_targets(pins)
    incidence0 = ((hand_normals0[anchor] * old_surface_normal).sum(-1).detach()
                  if len(anchor) else None)
    # Did the material map carry a contact to the OTHER side of the surface?
    # The map takes a nearest point on a CLOSED proxy, and a bar standing proud of a
    # panel presents both its outer face and its door-facing one, so a contact can be
    # transported straight through the bar and land mirrored - reachable side to
    # unreachable side. Opposed pre-mold and molded surface normals are the signature, and it is
    # measured because it decides whether a large transport
    # distance is a genuine mold or a flip.
    normal_flip = None
    if len(anchor):
        with torch.no_grad():
            agreement = (old_surface_normal * new_surface_normal).sum(-1)
        normal_flip = {
            "flipped_fraction": float((agreement < 0).float().mean()),
            "flipped_anchors": int((agreement < 0).sum()),
            "mean_normal_agreement": float(agreement.mean()),
        }

    forbidden = None
    if forbidden_points is not None and len(forbidden_points):
        forbidden = torch.as_tensor(
            np.asarray(forbidden_points, np.float32), device=device)

    def forbid_loss(vertices):
        if forbidden is None:
            return vertices.sum() * 0.0
        distance = torch.cdist(vertices, forbidden).min(dim=1).values
        return w_forbid * torch.clamp(forbid_band - distance, min=0).pow(2).sum()

    opposition = build_opposition_term(
        base_params, plist, virtual_fingers, oppositions,
        contact_groups=contact_groups,
        sdf_fn=surface_signed,
        base_prims=plist, device=device)

    # Non-detachment floor, as the config-space re-grip uses it.
    #
    # Surface adherence here is a MEAN over every anchored vertex, so it prices one
    # finger's contact against everything else in the loss and sells a finger to
    # buy a smaller pose change elsewhere: one finger lifts off the surface while its
    # neighbours press into it.
    # `_ContactKeep` is per GROUP and is exactly zero while a group still touches, so
    # it cannot distort a healthy solve; it only forbids letting go. Molding is the
    # same kind of move as resizing -- the
    # object's surface changes under a grasp that has to keep holding it.
    def _molded_sdf(points):
        return surface_signed(points)

    # A group is only held to a target the transport can be trusted to have placed.
    # The material map can carry a contact a long way when the molded surface departs
    # from the pre-mold proxy, and forcing a finger onto a target it cannot reach is
    # worse than letting that contact go: the solver spends the pose dragging fingers
    # at an unreachable point rather than finding the best available compromise.
    # Groups whose targets moved further than `keep_transport_tol` are left
    # free, and how many were dropped is reported.
    keep_groups, dropped = [], 0
    if w_keep > 0:
        held = np.asarray(anchor.detach().cpu().numpy(), int)
        moved = np.linalg.norm(
            (anchor_target - V0[anchor]).detach().cpu().numpy(), axis=1)

        def _trustworthy(group_positions):
            """Whether the transport moved this group a believable distance."""
            if not len(group_positions):
                return False
            return float(np.median(moved[group_positions])) <= keep_transport_tol

        if len(held):
            finger_of = _finger_of_vertex()[held]
            for finger in sorted(set(finger_of.tolist())):
                if finger == "palm":     # carried by the wrist, which is bounded here
                    continue
                where = np.where(finger_of == finger)[0]
                if len(where) < 3:
                    continue
                if _trustworthy(where):
                    keep_groups.append((held[where], 1.0))
                else:
                    dropped += 1
        painted_ids = np.asarray(contact_group_vertices(contact_groups), int)
        where = np.where(np.isin(held, painted_ids))[0]
        if len(where):
            if _trustworthy(where):
                keep_groups.append((held[where], w_kp_scale))
            else:
                dropped += 1
    keep = _ContactKeep(keep_groups, _molded_sdf, device,
                        w=w_keep, tol=keep_tol, scale=eps)

    # Anti-tunneling wall, as in the config-space re-grip: a `_SideLock` beside the
    # anchor term. The anchor term is a squared pull toward a transported target,
    # which is symmetric: reaching that target from the far side of a thin bar costs the
    # same as reaching it from the near side, so on a thin handle the hand could place
    # itself THROUGH the object and its contacts land on the unreachable side.
    #
    # Anchored on `ref=anchor_target`: a contact that the mold commands to move is
    # measured against where it was told to go, not where it started, as the
    # config-space solve does for a slide or rotation. `thin_gate` arms the wall only
    # where the object is thin; on a fat primitive the barrier already forbids crossing.
    lock = (_SideLock(V0, plist[0], anchor, device, w_side=w_side,
                      ref=anchor_target, thin_gate=SIDE_THIN_GATE)
            if len(anchor) else _SideLock(V0, plist[0], anchor, device, w_side=0.0))

    scale = float(base_params["scale"])
    go = torch.tensor(np.asarray(base_params["global_orient"], np.float32),
                      device=device, requires_grad=True)
    tr = torch.tensor(np.asarray(base_params["transl"], np.float32),
                      device=device, requires_grad=True)
    betas = torch.as_tensor(np.asarray(base_params["betas"], np.float32), device=device)
    go0, tr0 = go.detach().clone(), tr.detach().clone()
    hp0 = torch.as_tensor(np.asarray(base_params["hand_pose"], np.float32), device=device)
    hp = hp0.detach().clone().requires_grad_(True)
    flex_axes = _flex_axis_rows(device)

    def record_stage(name, objective=None):
        if stage_trace is None:
            return
        snapshot = _base_copy(base_params)
        snapshot["global_orient"] = go.detach().cpu().numpy().copy()
        snapshot["transl"] = tr.detach().cpu().numpy().copy()
        snapshot["hand_pose"] = hp.detach().cpu().numpy().copy()
        if objective is not None: snapshot['_objective_before_update']=float(objective)
        stage_trace[name] = snapshot

    def clamp_wrist():
        with torch.no_grad():
            rotation_delta = go - go0
            rotation_limit = np.radians(float(wrist_give_deg))
            if rotation_limit > 0:
                rotation_norm = rotation_delta.norm()
                rotation_scale = torch.where(
                    rotation_norm > rotation_limit,
                    rotation_limit / rotation_norm,
                    torch.ones_like(rotation_norm))
                go.copy_(go0 + rotation_delta * rotation_scale)
            else:
                go.copy_(go0)
            translation_delta = tr - tr0
            if wrist_give_tr > 0:
                translation_norm = translation_delta.norm()
                translation_scale = torch.where(
                    translation_norm > wrist_give_tr,
                    wrist_give_tr / translation_norm,
                    torch.ones_like(translation_norm))
                tr.copy_(tr0 + translation_delta * translation_scale)
            else:
                tr.copy_(tr0)

    def optimize(steps, learning_rate, penetration_weight, stay=None,
                 contact_scale=1.0, pin_proxy_surface=True,
                 pin_weight_scale=1.0, self_scale=1.0):
        optimizer = torch.optim.Adam([hp, go, tr], lr=learning_rate)
        for iteration in range(int(steps)):
            # Held off, then faded in: Adam's opening steps are ~lr in every
            # coordinate however small the gradient, so a contact that is
            # transiently a centimetre off would take this term's full constant
            # pull while the pose is still flying. It is meant to shape a converged
            # pose, not to steer the search.
            keep.ramp = min(1.0, max(
                0.0, (iteration - KEEP_WARM) / float(KEEP_RAMP)))
            optimizer.zero_grad()
            vertices, _ = mano_forward(dict(
                betas=betas, global_orient=go, hand_pose=hp,
                transl=tr, scale=scale,
                is_rhand=bool(base_params.get("is_rhand", True))), device)
            signed = surface_signed(vertices)
            loss = penetration_weight * torch.clamp(-signed, min=0).pow(2).sum()
            if self_collision is not None:
                loss = loss + self_scale * w_self * self_collision.loss(vertices)
            loss = loss + forbid_loss(vertices)
            if scene_collision is not None:
                # The molded proxy only describes the grasped part. Without the rest
                # of the object the wrist is free to resolve a collision by sinking
                # into the door panel behind the handle.
                loss = loss + scene_collision.loss(
                    vertices, w_scene, scene_margin)
            if len(anchor):
                loss = loss + contact_scale * w_anchor * (
                    vertices[anchor] - anchor_target).pow(2).sum(dim=1).mean()
                loss = loss + contact_scale * w_snap * torch.clamp(
                    signed[grip] - eps, min=0).pow(2).mean()
                hand_normals = _vertex_normals(vertices, faces_h)
                incidence = (hand_normals[anchor] * new_surface_normal).sum(-1)
                loss = loss + contact_scale * w_normal * (
                    incidence - incidence0).pow(2).mean()
            if len(pins):
                # Painted material contacts do not become soft during the
                # collision-resolution phase. They are constrained both to the
                # transported material point and to the actual zero surface; the
                # latter absorbs discretization error in the implicit mesh/map.
                loss = loss + pin_weight_scale * w_pin * (
                    vertices[pin_idx] - pin_target).pow(2).sum(dim=1).mean()
                if pin_proxy_surface:
                    loss = loss + pin_weight_scale * w_pin * signed[pin_idx].pow(2).mean()
            if opposition is not None:
                loss = loss + opposition.loss(vertices)
            reference = hp0 if stay is None else stay
            loss = loss + w_reg * (hp - reference).pow(2).mean()
            loss = loss + w_wrist * (
                (go - go0).pow(2).sum() + (tr - tr0).pow(2).sum())
            loss = loss + w_prior * MP.pose_prior(hp)
            if w_offaxis > 0:
                pose_delta = (hp - hp0).reshape(15, 3)
                flex_delta = ((pose_delta * flex_axes).sum(-1, keepdim=True)
                              * flex_axes)
                loss = loss + contact_scale * keep.loss(
                    vertices,
                    # Warp path: the full-hand field was just
                    # evaluated above, so re-running the same static-mesh query once
                    # per held contact group is a pure common-subexpression cost.
                    # The explicit Torch path evaluates the query itself.
                    signed=(signed if surface_backend == "warp" else None))
            loss = loss + contact_scale * lock.loss(vertices)   # no tunneling
            loss = loss + w_offaxis * (
                    pose_delta - flex_delta).pow(2).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([hp, go, tr], 10.0)
            optimizer.step()
            clamp_wrist()
            if trace_every and stage_trace is not None and (iteration+1)%trace_every==0:
                record_stage('update_%05d'%len(stage_trace),float(loss.detach().cpu()))

    record_stage("rotated_pre_mold")
    optimize(iters, 0.006, w_pen)
    record_stage("transported_contact_fit")
    if resolve_iters > 0:
        optimize(resolve_iters, 0.003, max(w_pen, 5000.0), hp.detach().clone(),
                 contact_scale=0.30, self_scale=3.0)
    record_stage("collision_resolved")

    # The material map establishes which target neighborhood each painted contact
    # belongs to. MANO may not be able to hit every transported 3-D point exactly,
    # so finish with two short local ICP updates on the measured target surface.
    # This permits tangential slip but never a jump to a remote nearest surface.
    if len(pins) and target_query is not None:
        for _ in range(3):
            with torch.no_grad():
                current_vertices, _ = mano_forward(dict(
                    betas=betas, global_orient=go, hand_pose=hp,
                    transl=tr, scale=scale,
                    is_rhand=bool(base_params.get("is_rhand", True))), device)
                reassociated = target_query.on_surface(
                    current_vertices[pin_idx].cpu().numpy())[0]
                pin_target = torch.as_tensor(
                    reassociated, dtype=torch.float32, device=device)
            optimize(60, 0.0012, max(w_pen, 5000.0), hp.detach().clone(),
                     contact_scale=0.20, pin_proxy_surface=False,
                     pin_weight_scale=4.0, self_scale=3.0)
    record_stage("measured_surface_refined")

    # Drive the remaining penetration under a stated tolerance, rather than running a
    # fixed weight for a fixed number of steps. A fixed weight can leave the thumb pad
    # inside a thin handle (read as fingertips passing through the bar) because nothing
    # escalates when the weight proves insufficient for a particular case. The criterion
    # is physical, so the loop is driven by the measurement and stops as soon as it is
    # met; the escalation is bounded, and if it still cannot be met that is reported.
    penetration_rounds = 0
    with torch.no_grad():
        vertices, _ = mano_forward(dict(
            betas=betas, global_orient=go, hand_pose=hp,
            transl=tr, scale=scale,
            is_rhand=bool(base_params.get("is_rhand", True))), device)
        deepest = float(torch.clamp(
            -surface_signed(vertices),
            min=0).max())
    weight = max(w_pen, 5000.0)
    while deepest > mold_penetration_tol and penetration_rounds < 4:
        weight *= 4.0
        penetration_rounds += 1
        optimize(80, 0.0012, weight, hp.detach().clone(),
                 contact_scale=0.20, pin_weight_scale=2.0, self_scale=3.0)
        with torch.no_grad():
            vertices, _ = mano_forward(dict(
                betas=betas, global_orient=go, hand_pose=hp,
                transl=tr, scale=scale,
                is_rhand=bool(base_params.get("is_rhand", True))), device)
            deepest = float(torch.clamp(
                -surface_signed(vertices),
                min=0).max())
    if penetration_rounds:
        record_stage("penetration_resolved")

    out = _base_copy(base_params)
    out["global_orient"] = go.detach().cpu().numpy()
    out["transl"] = tr.detach().cpu().numpy()
    out["hand_pose"] = hp.detach().cpu().numpy()
    with torch.no_grad():
        vertices, _ = mano_forward(out, device)
        _, _, signed = psdf.nearest_surface_mesh_closed(vertices, tris, tri_normals)
        anchor_rmse = (float((vertices[anchor] - anchor_target).pow(2).sum(-1).mean().sqrt())
                       if len(anchor) else 0.0)
        pin_rmse = (float((vertices[pin_idx] - pin_target).pow(2).sum(-1).mean().sqrt())
                    if len(pins) else 0.0)
        pin_surface_mean = (float(signed[pin_idx].abs().mean()) if len(pins) else 0.0)
        pin_surface_max = (float(signed[pin_idx].abs().max()) if len(pins) else 0.0)
        if len(pins) and target_query is not None:
            pin_actual_distance = target_query.on_surface(
                vertices[pin_idx].detach().cpu().numpy())[1]
            pin_actual_mean = float(pin_actual_distance.mean())
            pin_actual_max = float(pin_actual_distance.max())
        else:
            pin_actual_mean = pin_actual_max = 0.0
    info = {
        "status": ("measured_semantic_sdf"
                   if use_measured_collision else "molded_closed_proxy"),
        "collision_surface": ("measured_semantic_mesh"
                              if use_measured_collision else "closed_surrogate"),
        "collision_faces": int(len(collision_faces)),
        "optimization_surface_backend_requested": requested_surface_backend,
        "optimization_surface_backend": surface_backend,
        "optimization_surface_backend_fallback": (
            "warp is CUDA-only; used exact Torch winding"
            if requested_surface_backend == "warp" and surface_backend == "torch"
            else None),
        "optimization_surface_build_seconds": (
            float(warp_surface.build_seconds) if warp_surface is not None else 0.0),
        "optimization_surface_reuses_full_vertex_query": bool(
            surface_backend == "warp"),
        # Quality/safety numbers in this report are always evaluated with the
        # current exact Torch query, even when Warp drove the solve.
        "validation_surface_backend": "torch_exact_winding",
        "n_anchor": int(len(anchor)),
        "n_pin": int(len(pins)),
        # Which contacts survived the mold. A hand whose finger has let go is not
        # this grasp on the molded surface, however good its surface distances look
        # averaged over the rest, so a detached finger has to be visible here.
        "n_keep_groups": len(keep.groups),
        "keep_groups_dropped_untrustworthy": dropped,
        "contact_normal_flip": normal_flip,
        "side_lock_active": bool(len(anchor)) and w_side > 0,
        "penetration_rounds": penetration_rounds,
        "penetration_tolerance": float(mold_penetration_tol),
        "anchor_rmse": anchor_rmse,
        "pin_rmse": pin_rmse,
        "pin_surface_distance_mean": pin_surface_mean,
        "pin_surface_distance_max": pin_surface_max,
        "pin_actual_surface_distance_mean": pin_actual_mean,
        "pin_actual_surface_distance_max": pin_actual_max,
        "pin_targets": (pin_target.detach().cpu().numpy().tolist()
                        if len(pins) else []),
        "max_penetration": float(torch.clamp(-signed, min=0).max()),
        "mean_surface_distance": float(signed.abs().mean()),
        "wrist_rotation_delta_deg": float(
            np.degrees((go.detach() - go0).norm().cpu())),
        "wrist_translation_delta": float((tr.detach() - tr0).norm().cpu()),
        "mano_pose_prior": float(MP.pose_prior(hp.detach()).cpu()),
    }
    pose_delta = (hp.detach() - hp0).reshape(5, 3, 3).norm(dim=-1)
    pose_delta_axes = (hp.detach() - hp0).reshape(15, 3)
    flex_delta = ((pose_delta_axes * flex_axes).sum(-1, keepdim=True)
                  * flex_axes)
    offaxis_delta = (pose_delta_axes - flex_delta).reshape(5, 3, 3).norm(dim=-1)
    mano_order = ("Index", "Mid", "Pinky", "Ring", "Thumb")
    info["finger_pose_delta_deg"] = {
        name: {
            "mean": float(torch.rad2deg(pose_delta[index]).mean().cpu()),
            "max": float(torch.rad2deg(pose_delta[index]).max().cpu()),
        }
        for index, name in enumerate(mano_order)
    }
    info["finger_offaxis_delta_deg"] = {
        name: {
            "mean": float(torch.rad2deg(offaxis_delta[index]).mean().cpu()),
            "max": float(torch.rad2deg(offaxis_delta[index]).max().cpu()),
        }
        for index, name in enumerate(mano_order)
    }
    if self_collision is not None:
        info.update(self_collision.report(vertices))
    if keep.on:
        gaps = keep.report(vertices)
        info["contact_gaps"] = gaps
        info["detached"] = int(sum(1 for gap in gaps if gap > keep_tol))
        info["max_contact_gap"] = float(max(gaps))
    return out, info


def _translate_prim(prim, off):
    p = dict(prim)
    key = "base_center" if prim["type"] == "cone" else "center"
    p[key] = (np.asarray(prim[key], float) + np.asarray(off, float)).tolist()
    return p


# ============================================================ config-space core
# Every config-space move (slide along a motion line, in-hand rotation, resize, or any
# COMBINATION of them) is the same problem: the object goes somewhere else and the hand
# must re-grip it *without the wrist moving*. Only the fingers may act, because a
# config-space point is a different state of the SAME grasp — if the wrist were free the
# solver would simply carry the object along and nothing would be learned about whether
# the hand can actually accommodate the motion.
#
# Within that, virtual fingers do not all play the same part, and the distinction is
# what makes the result look like a real re-grip:
#
#   driven   — VFs whose contact patch rides WITH the object (a rigid target). These are
#              the fingers the annotator says track this particular motion.
#   partner  — VFs that share a force-closure opposition with a driven VF. They do NOT
#              track the object, but they must stay in contact AND keep opposing, which
#              is precisely what makes distal phalanges wrap around a rotating cylinder
#              rather than just holding on where they were. Unlocked, softly constrained.
#   frozen   — everyone else. Pose DOFs masked out entirely.
#
# All three joints of a participating finger are unlocked, never just the MCP: the
# within-VF freedom (PIP/DIP curling) is the whole mechanism by which a VF absorbs
# object motion while the knuckles stay put.

# How much the wrist may give. Small on purpose: enough for the arm to help, far too
# little for the hand to carry the object and mask an infeasible configuration.
WRIST_GIVE_DEG = 4.0        # max global-orient deviation, degrees
WRIST_GIVE_TR = 0.006       # max translation, as a fraction of the hand's bbox diagonal


def _region_of_vertex():
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    return HR.region_of_vertex()


def _regions_meta():
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    return HR.regions()


def vf_fingers(vf):
    """Finger names a virtual finger spans (palm regions contribute none)."""
    return OPP.vf_fingers(vf, _regions_meta())


_FLEXAX = {}


def _flex_axis_rows(device):
    """(15,3) per-joint flexion axis, one row per hand_pose joint. Pose change ALONG
    this axis is bending (what a grasp does); change across it is splay/twist."""
    if device not in _FLEXAX:
        A = np.zeros((15, 3), np.float32)
        for f in MANO_FINGER_ORDER:
            a = default_flex_axis(f); fi = MANO_FINGER_ORDER.index(f)
            for j in range(3):
                A[fi * 3 + j] = a
        _FLEXAX[device] = torch.tensor(A, device=device)
    return _FLEXAX[device]


def vf_pose_mask(virtual_fingers, vf_indices, device="cpu"):
    """(45,) 0/1 gradient mask over hand_pose: every DOF of every finger spanned by the
    selected VFs. All 3 joints per finger — see the note on within-VF freedom above."""
    m = np.zeros(45, np.float32)
    for i in vf_indices:
        vf = virtual_fingers[i] if 0 <= i < len(virtual_fingers) else None
        if not vf:
            continue
        for f in vf_fingers(vf):
            for k in _finger_pose_slice(f):
                m[k] = 1.0
    return torch.tensor(m, device=device)


def vf_vertex_indices(virtual_fingers, vf_indices):
    """MANO vertex ids covered by the given virtual fingers."""
    rov = _region_of_vertex()
    m = np.zeros(len(rov), bool)
    for i in vf_indices:
        vf = virtual_fingers[i] if 0 <= i < len(virtual_fingers) else None
        if vf:
            m |= OPP.vf_vertex_mask(vf, rov)
    return np.where(m)[0]


def closure_partners(virtual_fingers, oppositions, driven_vfs):
    """VF indices that share a force-closure opposition with any driven VF, minus the
    driven ones themselves. These are the VFs that have to move to KEEP the closure
    while the object moves — the thumb rotates, so the fingers opposing it must wrap."""
    driven = set(int(d) for d in (driven_vfs or []))
    out = set()
    for o in OPP.normalize(oppositions, len(virtual_fingers or [])):
        vfs = set(o["vfs"])
        if vfs & driven:
            out |= (vfs - driven)
    return sorted(out)


def all_vf_indices(virtual_fingers):
    return list(range(len(virtual_fingers or [])))


def contact_faces_of(contact_groups):
    """Flatten annotated contact groups (or a bare face list) to MANO face ids."""
    if not contact_groups:
        return []
    out = []
    for g in contact_groups:
        if isinstance(g, dict):
            out.extend(int(f) for f in (g.get("faces") or []))
        else:
            out.append(int(g))
    return out


def contact_faces_for_hand(contact_groups, is_rhand=True, device="cpu"):
    """Contact face ids on the requested MANO topology.

    Taxonomy annotations are authored on MANO-right.  MANO-left preserves vertex
    semantics but does not preserve every face's numeric index (the same triangle
    can move by one slot).  Reusing a right face id on the left model therefore
    paints and measures a neighbouring, incorrect patch.  Map by the annotated
    triangle's vertex set, which is the shared semantic topology.
    """
    source_ids = contact_faces_of(contact_groups)
    if bool(is_rhand) or not source_ids:
        return source_ids
    right_faces = np.asarray(mano_faces({"is_rhand": True}, device), int)
    target_faces = np.asarray(mano_faces({"is_rhand": False}, device), int)
    target_lookup = {
        tuple(sorted(face.tolist())): index
        for index, face in enumerate(target_faces)
    }
    mapped = []
    for face_id in source_ids:
        if not 0 <= int(face_id) < len(right_faces):
            continue
        key = tuple(sorted(right_faces[int(face_id)].tolist()))
        if key not in target_lookup:
            raise ValueError(
                f"MANO-left has no semantic triangle matching right face {face_id}")
        mapped.append(int(target_lookup[key]))
    return mapped


def contact_group_vertices(contact_groups, device=None):
    """MANO vertex ids of every annotated contact-keypoint face. These are the points the
    annotator explicitly marked as touching, so config-space motion has to keep them
    touching — they are a statement about the grasp, not a hint."""
    faces = contact_faces_of(contact_groups)
    if not faces:
        return np.array([], int)
    F = np.asarray(get_model().faces, int)
    ok = [f for f in faces if 0 <= f < len(F)]
    return np.unique(F[ok].ravel()) if ok else np.array([], int)


class _ContactKeep:
    """Per-group 'this patch must not leave the object'.

    Surface adherence alone is a MEAN over every held vertex, so it prices a finger's
    contact against everything else in the loss and will sell one finger to buy a
    smaller pose change elsewhere. This term is per GROUP -- one per finger that was
    touching, one per annotated contact-keypoint group -- and it is exactly zero while
    that group still touches, so it cannot distort a healthy solve; it only forbids
    letting go.

    The group's distance to the object is a soft-min over its vertices (`tau`), which
    keeps the gradient on the few vertices actually closest rather than on one hard argmin.

    The penalty is a HUBER in units of `scale` (the contact eps), not a plain square in
    metres. A square needs a very large weight to pull a finger back across a centimetre,
    and at that stiffness Adam's step blows up and the pose lands in a different
    basin every run. Beyond one eps the
    Huber's pull is constant and strong rather than explosive, which is what a "come back
    to the object" force should be."""
    def __init__(self, groups, sdf_fn, device, w=1.0, tol=0.003, tau=0.002, scale=0.006):
        self.sdf_fn = sdf_fn
        self.tau = float(tau)
        self.tol = float(tol)
        self.scale = max(float(scale), 1e-6)
        self.groups = [(torch.as_tensor(np.asarray(idx, int), dtype=torch.long, device=device),
                        float(w) * float(sc))
                       for idx, sc in groups if len(idx)]
        self.on = len(self.groups) > 0
        # Weight multiplier, ramped in by the caller (see KEEP_WARM/KEEP_RAMP). This term
        # must not steer the OPENING iterations: Adam's first steps are ~lr in every
        # coordinate no matter how small the gradient, so a contact that is transiently a
        # centimetre off gets the Huber's full constant pull while the pose is still
        # flying, and those early kicks can leave a finger inside the object for the
        # rest of the solve with the term silent. A converged
        # pose is what it is meant to shape.
        self.ramp = 1.0

    def _gap(self, V, idx, signed=None):
        """How far this group is from the object: a SOFT-ARGMIN -- its distances averaged
        under a softmax that concentrates on the closest ones.

        Both logsumexp forms of a smooth minimum are biased, in opposite and equally
        damaging directions, and since this term is a gate its bias decides whether it
        fires at all. `-tau*logsumexp(-d/tau)` is biased LOW by up to `tau*log(N)`, which
        reads a detached finger as still touching (it never fires). Adding `tau*log(N)`
        back overcorrects for a SPREAD pad (one vertex ON the surface, the rest of the
        band trailing out): the pad reads as farther than it is, over the tolerance, so
        the term keeps hauling in a pad that is already in contact and buries it. The
        soft-argmin reads a spread pad that touches as near zero, a genuinely detached
        one as detached, and a fully placed one as 0, with a gradient spread over the
        closest few vertices rather than jumping between argmins."""
        d = signed[idx] if signed is not None else self.sdf_fn(V[idx])
        return (torch.softmax(-d / self.tau, dim=0) * d).sum()

    def loss(self, V, signed=None, *, ramp=None):
        if not self.on or (ramp is None and self.ramp <= 0):
            return 0.0
        out = 0.0
        for idx, w in self.groups:
            x = torch.clamp(
                self._gap(V, idx, signed=signed) - self.tol,
                min=0) / self.scale
            out = out + w * torch.where(x < 1.0, x.pow(2), 2.0 * x - 1.0)
        return (self.ramp if ramp is None else ramp) * out

    def report(self, V):
        """TRUE min gap per group, not the soft-min the loss uses. The loss's equilibrium
        sits exactly at `tol` (that is where its force vanishes), and the soft-min also
        reads high for a spread-out pad, so reporting it would label every healthy state
        as one contact short by ~tol."""
        return [float(self.sdf_fn(V[idx]).min()) for idx, _ in self.groups]


def build_opposition_term(base_params, prims, virtual_fingers, oppositions,
                          contact_groups=None, sdf_fn=None, base_prims=None,
                          enforce=None, by_contact_region=None, device="cpu"):
    """Force-closure term for a base pose, or None when there is nothing to measure.

    Needs the annotated CONTACT LABELS: the opposition is defined on the triangles the
    annotator marked, and the contact normals are read from the object's SDF gradient
    there. Without labels there is no opposition — by design, not as a fallback gap.

    `sdf_fn` overrides the object field (used when grounding onto a real mesh); by
    default it is the min over `prims`. `base_prims` supplies the field the hinge
    BASELINE is measured against — the object as annotated, when `prims` holds the
    moved object."""
    if enforce is None:
        enforce = OPP.ENFORCE_IN_SOLVER      # solvers opt out by default -- see oppositions.py
    if not enforce or not oppositions or not virtual_fingers:
        return None
    faces = contact_faces_of(contact_groups)
    if not faces:
        return None
    def _field(pl):
        pl = pl if isinstance(pl, (list, tuple)) else [pl]
        return lambda P: torch.stack([psdf.sdf(P, p, device) for p in pl], 0).min(0).values
    if sdf_fn is None:
        sdf_fn = _field(prims)
    sdf_fn0 = _field(base_prims) if base_prims is not None else None
    with torch.no_grad():
        V0, _ = mano_forward(base_params, device)
        cverts = None
        if OPP.BY_CONTACT_REGION if by_contact_region is None else by_contact_region:
            base_field = sdf_fn0 if sdf_fn0 is not None else sdf_fn
            cverts = torch.where(base_field(V0).abs() < 0.012)[0].cpu().numpy()
    return OPP.OppositionTerm.build(V0, sdf_fn, virtual_fingers, oppositions, faces,
                                    _region_of_vertex(), _faces_tensor(device),
                                    sdf_fn0=sdf_fn0, contact_verts=cverts, device=device)


def _fixed_mano(model, betas, scale):
    """MANO skinning for one shape. Prepare rest joints and parent indices before capture."""
    from smplx.lbs import batch_rodrigues, blend_shapes, transform_mat, vertices2joints
    from torch.nn.functional import pad

    with torch.no_grad():
        shaped = model.v_template + blend_shapes(betas.reshape(1, -1), model.shapedirs)
        joints = vertices2joints(model.J_regressor, shaped).unsqueeze(-1)
        parents = model.parents.tolist()
        relative = joints.clone()
        relative[:, 1:] -= joints[:, model.parents[1:]]
        rest = pad(joints, [0, 0, 0, 1])
        eye = torch.eye(3, device=betas.device, dtype=betas.dtype)
        weights = model.lbs_weights.unsqueeze(0)

    def vertices(hp, go, tr):
        pose = torch.cat([go.reshape(1, 3), hp.reshape(1, 45)], 1) + model.pose_mean
        rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(1, -1, 3, 3)
        offsets = (rotations[:, 1:] - eye).reshape(1, -1) @ model.posedirs
        posed = shaped + offsets.reshape(1, -1, 3)
        local = transform_mat(rotations.reshape(-1, 3, 3), relative.reshape(-1, 3, 1)).reshape(1, -1, 4, 4)
        # Match the library's joint order, including accumulation in backward.
        chain = [local[:, 0]]
        for i, parent in enumerate(parents[1:], 1):
            chain.append(chain[parent] @ local[:, i])
        transforms = torch.stack(chain, dim=1)
        transforms = transforms - pad(transforms @ rest, [3, 0, 0, 0, 0, 0, 0, 0])
        skin = (weights @ transforms.reshape(1, -1, 16)).reshape(1, -1, 4, 4)
        homogeneous = torch.cat([posed, torch.ones_like(posed[:, :, :1])], dim=2)
        return scale * (skin @ homogeneous.unsqueeze(-1))[0, :, :3, 0] + tr

    return vertices


def _solve_regrip(base_params, prims_old, prims_new, driven_specs,
                  virtual_fingers=None, oppositions=None, eps=0.006, band_mult=2.0,
                  iters=300, resolve_iters=50, w_anchor=60.0, w_pen=400.0,
                  w_surf=45.0, w_reg=4.0, w_pin=60.0, pins=None, w_opp_scale=1.0,
                  soft_specs=None, w_soft=14.0, free_wrist=False, contact_groups=None,
                  wrist_give_deg=WRIST_GIVE_DEG, wrist_give_tr=WRIST_GIVE_TR,
                  w_prior=0.01, w_surf_drv=400.0, w_offaxis=40.0, w_side=6000.0,
                  w_keep=1.0, keep_tol=0.003, w_kp_scale=3.0,
                  forbidden_points=None, forbid_band=0.02, w_forbid=400.0,
                  w_self=15000.0, scene_collision=None, w_scene=8000.0,
                  scene_margin=0.002, pose_delta_limit_deg=None,
                  w_opp_normal=0.0, w_opp_arrangement=0.0,
                  slip=False, w_follow=60.0, preview=False,
                  device="cpu", trace_every=0):
    """Shared config-space re-grip. Wrist frozen (unless `free_wrist`), fingers of the
    driven + closure-partner VFs free, everything else masked out.

    `driven_specs` is a list of `(vf_indices, tgt_map)` or `(vf_indices, tgt_map, weight)`
    entries, where `tgt_map(P)->P'`
    sends base-pose points on/near the original object to their location on the moved one.
    It is a *list* rather than one map because different VFs can be driven by different
    parts of a combined motion: in a state that both slides and rotates, every VF
    follows the slide but only the annotated rotation-followers also follow the
    rotation. A VF appearing in several specs takes the LAST one (so the composite
    slide+rotate map wins over the slide-only map for a rotation follower).

    `w_offaxis` keeps the motion looking like a grasp. A plain `w_reg` on the pose delta
    treats every direction of joint rotation as equally cheap, so fingers reach their
    targets by splaying and twisting sideways rather than bending. Splitting the
    per-joint delta about that joint's flexion axis and charging the perpendicular part
    heavily keeps the off-axis part small while the bending absorbs the motion, at almost
    no cost in reach and no change in closure. The opposition term does not limit splay:
    the isotropic regulariser does.

    On weights. `w_anchor` pulls contacts onto their commanded targets; `w_reg` holds the
    pose near the annotated one. Their RATIO decides whether a move looks like a grasp
    adjusting or like fingers being dragged: a high anchor weight reaches the targets by
    twisting the fingers sideways, which reads as unnatural. Tracking error is not the
    quantity to minimise -- a grasp only has to stay on the object with its closure
    intact, and some sliding of the contacts (regripping) is what real hands do. The
    defaults `w_anchor=60, w_reg=4.0` hold closure at a small peak deviation from the
    annotated pose. In-hand ROTATION overrides this
    because there the follower is explicitly annotated to travel around the object, so a
    larger deviation is the intent rather than an artefact.

    `w_reg` keeps a pose near the pose the annotator approved. The MANO PCA prior (`w_prior`)
    pulls toward a generically natural hand, which is far from this particular annotated grasp.

    `soft_specs` has the same shape but binds its VFs only *weakly* (`w_soft`), which is
    how a closure partner is asked to CO-ROTATE with the object without being commanded
    to. The physical content is non-slip: if the object turns and a contact patch stays
    put, that contact is slipping. Force closure alone cannot express this — a cylinder
    spun about its own axis is geometrically invariant, so the closure never degrades
    and the opposition term stays silent no matter how heavily it is weighted. The
    wrapping of the distal phalanges around a rotating object is a non-slip effect, and
    it needs its own (soft, yielding) term.

    All of it is solved as one optimisation, not a chain of solves per axis, so a
    combined state accumulates no drift at every hop.

    On THIN objects (a card, a plate, a thin rod) two of these terms are dangerous and
    are bounded here. `w_surf_drv`/`w_surf` say "be ON the surface" via a squared signed
    distance, which is sign-blind — the far face satisfies it exactly as well as the
    near one — and the contact band is an absolute `band_mult*eps`, which on a thin card
    calls a vertex several mm away a contact and then orders it onto the surface, a trip
    that goes straight through the object. So adherence is applied only to vertices
    genuinely at the surface (`_contact_band`), and every held contact gets a
    medial-axis wall (`_SideLock`, `w_side`) anchored at the placement its own motion
    commands — armed only where the object is thin, so a contact wrapping around a fat
    cylinder is left free.

    The opposite failure — a finger LETTING GO — has the same origin: adherence is a mean
    over all held vertices, so a finger whose contact is expensive to keep is traded
    away for a smaller pose change elsewhere. `_ContactKeep` (`w_keep`) makes
    non-detachment a per-finger and per-annotated-contact-group floor: zero while the
    group still touches, quadratic once it lifts more than `keep_tol` off the object.
    Annotated contact keypoints carry `w_kp_scale` times the weight — a labelled contact
    is the annotator saying *this* point touches, so config space has to honour it.

    `w_pen` (400, the value the resolve phase uses) is the counterpart: asking a finger
    to come back to the object trades against every other finger's barrier, and a low
    penetration price lets re-placing one finger bury another in the object.

    Returns (params, info)."""
    vfs = list(virtual_fingers or [])
    plist_old = prims_old if isinstance(prims_old, (list, tuple)) else [prims_old]
    plist_new = prims_new if isinstance(prims_new, (list, tuple)) else [prims_new]

    # resolve per-VF target maps (last spec wins)
    vf_map, vf_w = {}, {}
    for spec in driven_specs:
        vf_list, fn = spec[0], spec[1]
        w = float(spec[2]) if len(spec) > 2 else 1.0
        for i in (vf_list if vf_list is not None else all_vf_indices(vfs)):
            if 0 <= int(i) < len(vfs):
                vf_map[int(i)] = fn; vf_w[int(i)] = w
    driven = sorted(vf_map)
    partners = closure_partners(vfs, oppositions, driven)
    moving = driven + partners

    scale = float(base_params["scale"])
    with torch.no_grad():
        V0, _ = mano_forward(base_params, device)
        d0 = torch.stack([psdf.sdf(V0, p, device) for p in plist_old], 0).min(0).values
        touch = (d0 < band_mult * eps).cpu().numpy()
        # ... and the narrower set that is really AT the surface. Riding the object with
        # a rigid target is harmless for a vertex hovering a centimetre off it; being
        # ordered onto the surface is not (see the docstring).
        at_surf = (d0 < _contact_band(plist_old, eps, band_mult)).cpu().numpy()

    # Reuse the grasp fitter's annotated opposition-preservation objective.
    # It is not the idealized force-cancellation term:
    # the annotation is the reference, and the signed arrangement is expressed
    # in the primitive frame so a complete rigid grasp motion costs exactly
    # zero.  Manipulation-time regripping obeys the same grasp semantics as
    # the grasp optimization stage rather than selecting an angle using wrist
    # comfort alone.
    from fulldexart.grasp_synthesis.grasp_taxonomy.primitive_grounding import _primitive_frame
    _base_origin, base_primitive_frame = _primitive_frame(plist_old[0])
    _live_origin, live_primitive_frame = _primitive_frame(plist_new[0])
    opposition_preservation = (OPP.OppositionPreservationTerm.build(
        V0, vfs, oppositions, contact_faces_of(contact_groups),
        _region_of_vertex(), mano_faces({"is_rhand": True}, device),
        base_primitive_frame, device=device)
        if w_opp_normal > 0.0 or w_opp_arrangement > 0.0 else None)
    live_primitive_frame = torch.as_tensor(
        live_primitive_frame, dtype=V0.dtype, device=device)

    # Which vertices are held how.
    drv_v = vf_vertex_indices(vfs, driven) if vfs else np.array([], int)
    prt_v = vf_vertex_indices(vfs, partners) if vfs else np.array([], int)
    fallback_map = None
    if not vfs:                     # no VF annotation at all -> every contact is driven
        drv_v = np.arange(len(touch))
        fallback_map = driven_specs[0][1] if driven_specs else (lambda P: np.asarray(P))
    anchor = np.intersect1d(drv_v, np.where(touch)[0])
    surf = np.intersect1d(prt_v, np.where(touch)[0])
    # `slip`: the contacts may TRAVEL ACROSS the object rather than being glued to the
    # material point they started on. This is the whole content of a non-prehensile grasp
    # — a hook/push/platform does not clamp, so it "affords
    # motion-at-contact even without an articulation": the object slides past a hand that
    # stays where it is, and the contact patch migrates over the object's surface.
    # Driving such a contact with a rigid target would say the opposite — no slip, the contact
    # is welded to its material point — and the object's whole motion would have to be
    # produced by the hand: pinned, the fingers tear apart; free, the entire hand rides
    # along and the "configuration space" becomes one rigid transform of an unchanging
    # grasp. Adhering to the surface without a
    # material target is the constraint that means "sliding contact".
    if slip and len(anchor):
        surf = np.union1d(surf, anchor)
        anchor = np.array([], int)
    if slip and len(surf):
        # A hand resting against a sliding surface must be free to ride that surface's
        # NORMAL. An annotated motion line is rarely purely tangential, and a pinned wrist
        # is simply impaled by the normal component. The allowance granted is precisely the
        # inward motion the contacts are asked to absorb: enough to stay on the surface,
        # and far short of the tangential travel, so the hand still cannot just ride along
        # with the object. It is a hard projection after every step (see `_clamp_wrist`),
        # not a penalty, so no weight can leak past it.
        surf_t0 = torch.as_tensor(surf, dtype=torch.long, device=device)
        base_map = driven_specs[0][1] if driven_specs else (lambda P: np.asarray(P))
        with torch.no_grad():
            Ps = V0[surf_t0]
            n_s = _base_normals(V0, plist_old[0], surf_t0, device)
            disp = torch.as_tensor(np.asarray(base_map(Ps.cpu().numpy()), np.float32),
                                   device=device) - Ps
        # Surface adherence alone leaves the TANGENTIAL position undetermined — a contact
        # free to sit anywhere on the surface has a whole family of equally good solutions,
        # and because every sweep frame is solved independently from the base pose, adjacent
        # frames land in different members of it and the animation jumps.
        #
        # So the tangential position needs a target. Pinning it to where the contact STARTED
        # is too passive: nothing then asks the fingers to do anything, and they freeze while
        # the object goes past. A slipping finger does not ignore the object; it follows as
        # far as it comfortably reaches and gives up the rest.
        # So the target FOLLOWS the object (`base_map`), applied only tangentially — the
        # normal direction belongs to adherence and the barrier — and weakly, so that it
        # yields rather than tearing the hand apart the way a rigid no-slip anchor would.
        stay_idx = surf_t0
        stay_P0 = torch.as_tensor(np.asarray(base_map(Ps.cpu().numpy()), np.float32),
                                  device=device)
        stay_n = n_s
        with torch.no_grad():
            # +normal component = the object's surface advancing TOWARD the hand
            need = float(torch.clamp((disp * n_s).sum(1), min=0).max())
        diag = float((V0.max(0).values - V0.min(0).values).norm())
        wrist_give_tr = min(max(float(wrist_give_tr), 1.15 * need / max(diag, 1e-6)), 0.25)
        _slip_give = wrist_give_tr * diag
    else:
        _slip_give = None
        stay_idx = stay_P0 = stay_n = None

    # Soft (non-slip) targets, resolved per VF like the hard ones — but measured only
    # along a DIRECTION when the spec supplies one. For an in-hand rotation that
    # direction is the local tangent, and restricting the term to it matters: the
    # full 3-D target also encodes the slide, which the partner fingers often cannot
    # reach, and a strong pull toward an unreachable point spends itself on the radial
    # error rather than turning the contact. Measured tangentially, "don't slip" says
    # only *travel around the object by this much* and leaves how far in/out it sits to
    # the surface and closure terms, which own that question.
    soft_idx = soft_tgt = soft_dir = None
    if soft_specs and vfs:
        rov_s = np.asarray(_region_of_vertex())
        parts = []
        for spec in soft_specs:
            vf_list, fn = spec[0], spec[1]
            dfn = spec[2] if len(spec) > 2 else None
            for i in (vf_list or []):
                if not (0 <= int(i) < len(vfs)):
                    continue
                sel = np.intersect1d(np.where(OPP.vf_vertex_mask(vfs[int(i)], rov_s))[0],
                                     np.where(touch)[0])
                if len(sel):
                    parts.append((sel, fn, dfn))
        if parts:
            with torch.no_grad():
                si, st, sd = [], [], []
                for s, fn, dfn in parts:
                    P = V0[torch.as_tensor(s, dtype=torch.long, device=device)].cpu().numpy()
                    si.append(s)
                    st.append(np.asarray(fn(P), np.float32))
                    d = np.asarray(dfn(P), np.float32) if dfn is not None else np.zeros_like(P)
                    sd.append(d)
                si, st, sd = np.concatenate(si), np.concatenate(st), np.concatenate(sd)
            soft_idx = torch.as_tensor(si, dtype=torch.long, device=device)
            soft_tgt = torch.as_tensor(st, device=device)
            if np.abs(sd).sum() > 0:
                soft_dir = torch.as_tensor(sd, device=device)

    info = {"n_driven_vf": len(driven), "n_partner_vf": len(partners),
            "n_anchor": int(len(anchor)), "n_surface": int(len(surf)),
            "n_nonslip": int(len(soft_idx)) if soft_idx is not None else 0,
            "slip": bool(slip)}
    if _slip_give is not None:
        info["wrist_give_m"] = round(float(_slip_give), 5)
    if len(anchor) == 0 and len(surf) == 0 and not pins:
        return _base_copy(base_params), info        # nothing in contact -> hold the pose
    self_collision = _SelfCollisionTerm(V0, device) if w_self > 0 else None

    anchor_t = torch.as_tensor(anchor, dtype=torch.long, device=device)
    surf_t = torch.as_tensor(surf, dtype=torch.long, device=device)
    with torch.no_grad():
        if len(anchor):
            P0 = V0[anchor_t].cpu().numpy()
            # Balance each finger's contribution. The loss is a MEAN over anchor
            # vertices, so a finger with a small patch (the thumb) is averaged away by the
            # larger ones and is the first to be let go. Weighting each finger's patch to
            # contribute equally is what `_perfinger_weights` computes.
            wbal = _perfinger_weights(anchor, device)
            wvec = None
            if fallback_map is not None:
                T = np.asarray(fallback_map(P0), np.float32)
            else:                    # per-VF: each anchor uses ITS OWN driving map/weight
                rov = np.asarray(_region_of_vertex())
                T = np.asarray(P0, np.float32).copy()
                W = np.ones(len(anchor), np.float32)
                for i in driven:
                    m = OPP.vf_vertex_mask(vfs[i], rov)[anchor]
                    if m.any():
                        T[m] = np.asarray(vf_map[i](P0[m]), np.float32)
                        W[m] = vf_w.get(i, 1.0)
                wvec = torch.as_tensor(W, device=device)
            wvec = wbal if wvec is None else wvec * wbal
            tgt = torch.as_tensor(T, device=device)
        else:
            tgt = None

    # Surface adherence acts on the at-the-surface subset only; `adh_*` index into the
    # anchor / surf arrays so the per-finger balance stays aligned with them.
    adh_a = torch.as_tensor(np.where(at_surf[anchor])[0], dtype=torch.long, device=device) \
        if len(anchor) else torch.zeros(0, dtype=torch.long, device=device)
    adh_s = torch.as_tensor(np.where(at_surf[surf])[0], dtype=torch.long, device=device) \
        if len(surf) else torch.zeros(0, dtype=torch.long, device=device)

    # Medial-axis walls. A driven contact is walled at the placement its own map commands (so
    # riding a slide or a rotation is free and only crossing the object is not); a
    # partner is walled at where the object's bodily motion puts its patch — except the
    # non-slip set, which is explicitly asked to travel around the object and must not be
    # measured against a fixed normal.
    lock_a = lock_s = None
    # A resize must not turn OFF side protection merely by growing past the
    # thickness gate: fingers still start at the thin object's contacts.
    # The wall follows the commanded placement, so rigid rotations/slides remain free.
    side_gate = (None if _thin_half(plist_old[0]) <= SIDE_THIN_GATE
                 else SIDE_THIN_GATE)
    if len(anchor) and w_side > 0:
        lock_a = _SideLock(V0, plist_new[0], anchor_t, device, w_side=w_side,
                           ref=tgt, thin_gate=side_gate)
    if len(surf) and w_side > 0:
        soft_set = set(soft_idx.cpu().numpy().tolist()) if soft_idx is not None else set()
        sfree = np.array([i for i, v in enumerate(surf) if int(v) not in soft_set], int)
        if len(sfree):
            base_map = driven_specs[0][1] if driven_specs else (lambda P: np.asarray(P))
            sfree_t = torch.as_tensor(surf[sfree], dtype=torch.long, device=device)
            with torch.no_grad():
                sref = torch.as_tensor(np.asarray(base_map(V0[sfree_t].cpu().numpy()),
                                                  np.float32), device=device)
            lock_s = _SideLock(V0, plist_new[0], sfree_t, device, w_side=w_side,
                               ref=sref, thin_gate=side_gate)

    pins = [int(i) for i in (pins or []) if 0 <= int(i) < 778]
    if pins:
        pin_idx = torch.as_tensor(pins, dtype=torch.long, device=device)
        # pins are hand-wide "must stay in contact" points with no VF of their own, so
        # they ride the FIRST (base) motion — the slide, not a follower-only rotation.
        pin_map = driven_specs[0][1] if driven_specs else (lambda P: np.asarray(P))
        with torch.no_grad():
            pin_tgt = torch.as_tensor(np.asarray(pin_map(V0[pin_idx].cpu().numpy()), np.float32),
                                      device=device)
            info["pin_target_motion"] = float(
                (pin_tgt - V0[pin_idx]).norm(dim=1).max())

    # moving vertices — penetration is only enforced where the hand is allowed to react
    mov_v = np.union1d(drv_v, prt_v) if vfs else np.arange(len(touch))
    if slip:
        # ...but under slip the WRIST rides the surface, and the wrist moves every vertex,
        # so every vertex can react and none may be dragged through the object: a frozen
        # finger outside the VF would otherwise be carried into the plate while the
        # contacting fingers stay clean, because nothing in the loss objects.
        mov_v = np.arange(len(touch))
    mov_t = torch.as_tensor(mov_v, dtype=torch.long, device=device)

    betas = torch.tensor(np.asarray(base_params["betas"], np.float32), device=device)
    hp = torch.tensor(np.asarray(base_params["hand_pose"], np.float32), device=device, requires_grad=True)
    hp0 = hp.detach().clone()
    give = (not free_wrist) and (wrist_give_deg > 0 or wrist_give_tr > 0)
    if free_wrist or give:
        go = torch.tensor(np.asarray(base_params["global_orient"], np.float32), device=device, requires_grad=True)
        tr = torch.tensor(np.asarray(base_params["transl"], np.float32), device=device, requires_grad=True)
        opt_vars = [hp, go, tr]
    else:                                            # wrist pinned: a config state is the
        go = torch.tensor(np.asarray(base_params["global_orient"], np.float32), device=device)
        tr = torch.tensor(np.asarray(base_params["transl"], np.float32), device=device)
        opt_vars = [hp]                              # same grasp, only differently posed
    go0, tr0 = go.detach().clone(), tr.detach().clone()
    # A real wrist is not welded. Allowing it a few degrees and a fraction of a percent of
    # translation lets the arm contribute what it would in life, without the hand simply
    # carrying the object along (which is what an unbounded wrist does, and which hides
    # whether the fingers can do the job). Enforced as a hard projection after each step
    # rather than a penalty, so the bound is a bound: no weight tuning can leak past it.
    lim_rot = np.radians(float(wrist_give_deg))
    lim_tr = float(wrist_give_tr) * float(np.linalg.norm(
        (V0.max(0).values - V0.min(0).values).cpu().numpy()))

    def _clamp_wrist():
        with torch.no_grad():
            d = go - go0; n = float(d.norm())
            if lim_rot > 0 and n > lim_rot:
                go.copy_(go0 + d * (lim_rot / n))
            elif lim_rot <= 0:
                go.copy_(go0)
            d = tr - tr0; n = float(d.norm())
            if lim_tr > 0 and n > lim_tr:
                tr.copy_(tr0 + d * (lim_tr / n))
            elif lim_tr <= 0:
                tr.copy_(tr0)

    pose_delta_limit = (None if pose_delta_limit_deg is None else
                        np.radians(float(pose_delta_limit_deg)))

    def _clamp_pose_delta():
        if pose_delta_limit is None:
            return
        with torch.no_grad():
            delta = (hp - hp0).reshape(15, 3)
            magnitude = delta.norm(dim=-1, keepdim=True)
            delta.mul_((pose_delta_limit /
                        magnitude.clamp(min=1e-9)).clamp(max=1.0))
            hp.copy_(hp0 + delta.reshape(-1))

    pmask = vf_pose_mask(vfs, moving, device) if vfs else torch.ones(45, device=device)
    flexax = _flex_axis_rows(device)
    # closure is measured against the moved object pose/shape -- that is where the fingers
    # press, and the point is to check the closure survives the move
    opp = build_opposition_term(base_params, plist_new, vfs, oppositions,
                                contact_groups=contact_groups, base_prims=plist_old,
                                by_contact_region=OPP.BY_CONTACT_REGION, device=device)

    fields = [psdf.prepare_primitive(p, device) for p in plist_new]

    def _sdf_new(P):
        if len(fields) == 1:
            return psdf.sdf(P, fields[0], device)
        values = torch.stack([psdf.sdf(P, p, device) for p in fields], 0)
        # Explicit indices preserve the first minimum on ties. The deterministic
        # min backward otherwise copies scatter indices during CUDA capture.
        return values[values.argmin(0), torch.arange(len(P), device=P.device)]

    # Non-detachment floor: one group per finger that was touching, plus one per annotated
    # contact-keypoint group (heavier). Only vertices the hand is free to move can be
    # asked to hold on, so every group is intersected with the moving set.
    keep_groups = []
    if w_keep > 0:
        held_all = np.intersect1d(mov_v, np.where(at_surf)[0])
        if len(held_all):
            fov = _finger_of_vertex()[held_all]
            for f in sorted(set(fov.tolist())):
                if f == "palm":          # the palm is carried by the wrist, which is pinned
                    continue
                g = held_all[fov == f]
                if len(g) >= 3:
                    keep_groups.append((g, 1.0))
        # Annotated contact keypoints are held extra firmly — but only for a grasp that
        # CLAMPS. Under slip the contact patch migrates across the object by definition, so
        # the particular triangles the annotator marked stop being the ones in contact and
        # insisting on them is meaningless (an annotation imprecision would also make them
        # a constant pull with nothing to gain).
        if not slip:
            kp = np.intersect1d(contact_group_vertices(contact_groups),
                                np.intersect1d(mov_v, np.where(touch)[0]))
            if len(kp):
                keep_groups.append((kp, w_kp_scale))
    keep = _ContactKeep(keep_groups, _sdf_new, device, w=w_keep, tol=keep_tol, scale=eps)
    info["n_keep_groups"] = len(keep.groups)
    _keep_warm, _keep_ramp = _keep_schedule(iters, resolve_iters, preview)
    if preview:
        info["preview"] = True
        info["keep_schedule"] = [round(_keep_warm, 2), round(_keep_ramp, 2)]

    # Prohibited zones. A region the annotator painted as no-contact is a statement about
    # the grasp that every configuration has to respect, so every config-space axis keeps
    # fingers out of a forbidden zone. The points arrive already mapped onto the CURRENT
    # object (the caller applies the same resize/slide/rotation the contacts ride), because
    # a zone is painted on the object's surface and travels with it.
    Fz = None
    if forbidden_points is not None and len(forbidden_points):
        Fz = torch.as_tensor(np.asarray(forbidden_points, np.float32), device=device)
    info["n_forbidden"] = 0 if Fz is None else int(len(Fz))

    # Save the real optimizer path only when a diagnostic caller asks for it.
    # Production/config-space solves therefore keep a small memory and
    # runtime footprint.
    optimization_trace = []

    def _record_trace(stage, step, objective=None):
        if not trace_every:
            return
        with torch.no_grad():
            Vt, _ = mano_forward(dict(
                betas=betas, global_orient=go, hand_pose=hp, transl=tr,
                scale=scale,
                is_rhand=bool(base_params.get("is_rhand", True))), device)
            metrics = {
                "objective_before_update": (None if objective is None else
                                             float(objective)),
                "anchor_rmse_mm": (0.0 if not len(anchor) else 1000.0 * float(
                    (Vt[anchor_t] - tgt).norm(dim=1).pow(2).mean().sqrt())),
                "pin_rmse_mm": (0.0 if not pins else 1000.0 * float(
                    (Vt[pin_idx] - pin_tgt).norm(dim=1).pow(2).mean().sqrt())),
                "max_penetration_mm": 1000.0 * float(
                    torch.clamp(-_sdf_new(Vt[mov_t]), min=0).max()),
                "mano_pose_prior": float(MP.pose_prior(hp)),
                "phalanx_delta_deg_max": float(torch.rad2deg(
                    (hp - hp0).reshape(15, 3).norm(dim=-1)).max()),
                "wrist_rotation_delta_deg": float(torch.rad2deg(
                    (go - go0).norm())),
                "wrist_translation_delta_mm": 1000.0 * float((tr - tr0).norm()),
            }
            if keep.on:
                gaps = keep.report(Vt)
                metrics["max_contact_gap_mm"] = 1000.0 * max(
                    0.0, float(max(gaps)))
                metrics["detached_contact_groups"] = int(
                    sum(1 for gap in gaps if gap > keep_tol))
            else:
                metrics["max_contact_gap_mm"] = 0.0
                metrics["detached_contact_groups"] = 0
            if self_collision is not None:
                collision = self_collision.report(Vt)
                metrics["self_collision_count"] = int(
                    collision.get("self_collision_count", 0))
                metrics["self_collision_max_deficit_mm"] = 1000.0 * float(
                    collision.get("self_collision_max_deficit", 0.0))
            if opposition_preservation is not None:
                report = opposition_preservation.report(Vt, live_primitive_frame)
                pairs = [pair for group in report for pair in group["pairs"]]
                metrics["opposition_normal_angle_error_deg_max"] = max(
                    (pair["normal_angle_error_deg"] for pair in pairs), default=0.0)
                metrics["opposition_directional_arrangement_error_mm_max"] = max(
                    (pair["directional_arrangement_error_mm"] for pair in pairs),
                    default=0.0)
            optimization_trace.append({
                "stage": str(stage), "step": int(step),
                "vertices": Vt.detach().cpu().numpy().astype(np.float32),
                "hand_pose": hp.detach().cpu().numpy().astype(np.float32),
                "global_orient": go.detach().cpu().numpy().astype(np.float32),
                "transl": tr.detach().cpu().numpy().astype(np.float32),
                "metrics": metrics,
            })

    opt = torch.optim.Adam(opt_vars, lr=0.02)
    # Decay the step. A constant Adam step does not settle: it orbits
    # the optimum at roughly its own step size, which moves the hand even on a config state
    # that asks for nothing and, on a stiff loss, decides which
    # basin the pose ends in. Annealing makes a slider frame
    # reproducible.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(iters + resolve_iters, 1), eta_min=0.002)
    _record_trace("contact_refit_initial", 0)
    final_objective = None
    # Geometry and tensor shapes stay fixed while penalties change with the schedule.
    # Keep optimizer updates and the diagnostic trajectory outside capture.
    replay = (hp.is_cuda and iters + resolve_iters >= 80 and scene_collision is None
              and Fz is None and opp is None and all(p["type"] in ("box", "sphere", "cylinder", "disk") for p in fields)
              and not torch.cuda.is_current_stream_capturing())

    right = bool(base_params.get("is_rhand", True))

    def original_hand(hp, go, tr):
        return mano_forward(dict(betas=betas, global_orient=go, hand_pose=hp, transl=tr,
                                 scale=scale, is_rhand=right), device)[0]

    hand = original_hand
    if replay:
        prepared = _fixed_mano(get_model(device, right), betas, scale)
        with torch.no_grad():
            if torch.equal(prepared(hp, go, tr), original_hand(hp, go, tr)):
                hand = prepared
            else:
                replay = False

    def objective(hp, go, tr, weights):
        V = hand(hp, go, tr)
        wp, self_weight, ramp = weights
        loss = wp * torch.clamp(-_sdf_new(V[mov_t]), min=0).pow(2).sum()
        if self_collision is not None:
            loss = loss + self_weight * self_collision.loss(V, static=replay)
        if len(anchor):
            # Plain squared error, deliberately. A Huber/capped anchor lets unreachable
            # contacts "give up", but the cheap-to-move thumb then overshoots its target
            # while the fingers stop following at all. Keeping every contact equally
            # insistent is what keeps the hand moving as one grasp.
            e2 = (V[anchor_t] - tgt).pow(2).sum(dim=1)
            loss = loss + w_anchor * (e2 if wvec is None else wvec * e2).mean()
            _wb = wbal if wvec is None else wbal
            if w_surf_drv > 0 and len(adh_a):
                # Driven contacts may SLIDE along the object, but must not leave it. The
                # rigid target alone does not say "stay in contact": when it is out of
                # reach the finger settles somewhere between its original position and the
                # target, which is off the surface entirely, and the grasp lets go
                # mid-slider. Adding surface adherence for the driven set keeps every
                # finger touching at every position, at the cost of a little more penetration.
                loss = loss + w_surf_drv * (_wb[adh_a] * _sdf_new(V[anchor_t[adh_a]]).pow(2)).mean()
        if len(surf) and len(adh_s):        # partners: stay ON the surface, free to slide
            loss = loss + w_surf * _sdf_new(V[surf_t[adh_s]]).pow(2).mean()
        if lock_a is not None:              # ... but never by crossing to the far side
            loss = loss + lock_a.loss(V)
        if lock_s is not None:
            loss = loss + lock_s.loss(V)
        if keep.on and (replay or ramp > 0):
            loss = loss + keep.loss(V, ramp=ramp)
        if stay_idx is not None and w_follow > 0:  # slip: follow the object, tangentially
            dsp = V[stay_idx] - stay_P0
            tan = dsp - (dsp * stay_n).sum(1, keepdim=True) * stay_n
            loss = loss + w_follow * tan.pow(2).sum(1).mean()
        # A slipping hand pressed flat on one face has no object between its fingers to
        # keep them apart, so it needs a finger<->finger barrier that a clamping grasp
        # gets for free. That is `_SelfCollisionTerm` above (`w_self`, on by default):
        # dense-surface, with pairwise clearances calibrated from the seed pose rather
        # than an `argmin` partner lookup whose discrete choice flips between
        # independently-solved sweep frames.
        if scene_collision is not None:     # ... and none may enter the rest of the object
            loss = loss + scene_collision.loss(V, w_scene, scene_margin)
        if Fz is not None:                  # ... and none may sit in a no-contact zone
            dmin = torch.cdist(V[mov_t], Fz).min(dim=1).values
            loss = loss + w_forbid * torch.clamp(forbid_band - dmin, min=0).pow(2).sum()
        if soft_idx is not None:            # partners: co-rotate if you can (non-slip)
            e = V[soft_idx] - soft_tgt
            e = (e * soft_dir).sum(dim=1) if soft_dir is not None else e.norm(dim=1)
            loss = loss + w_soft * e.pow(2).mean()
        if pins:
            loss = loss + w_pin * (V[pin_idx] - pin_tgt).pow(2).sum(dim=1).sum()
        if opp is not None:
            loss = loss + w_opp_scale * opp.loss(V)
        if opposition_preservation is not None:
            opposition_normal, opposition_arrangement = (
                opposition_preservation.losses(V, live_primitive_frame))
            loss = (
                loss
                + float(w_opp_normal) * opposition_normal
                + float(w_opp_arrangement) * opposition_arrangement)
        loss = loss + w_reg * (hp - hp0).pow(2).mean() + w_prior * MP.pose_prior(hp)
        if w_offaxis > 0:      # splay/twist is far more expensive than bending
            dlt = (hp - hp0).reshape(15, 3)
            par = (dlt * flexax).sum(-1, keepdim=True) * flexax
            loss = loss + w_offaxis * (dlt - par).pow(2).sum(-1).mean()
        if free_wrist:
            loss = loss + w_reg * ((go - go0).pow(2).sum() + (tr - tr0).pow(2).sum())
        return loss

    schedule = [(w_pen if it < iters else max(w_pen, 400.0),
                 (1.0 if it < iters else 3.0) * w_self,
                 min(1.0, max(0.0, (it - _keep_warm) / max(_keep_ramp, 1.0))))
                for it in range(iters + resolve_iters)]
    evaluate = objective
    if replay:
        weights = hp.new_tensor(schedule)
        try:
            with torch.cuda.device(hp.device):
                sample = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in (hp, go, tr, weights[0]))
                evaluate = torch.cuda.make_graphed_callables(objective, sample, num_warmup_iters=2)
        except RuntimeError as exc:
            replay = False
            print(f"Re-grip running eagerly ({str(exc).splitlines()[0]})", flush=True)
    for it in range(iters + resolve_iters):
        opt.zero_grad()
        loss = evaluate(hp, go, tr, weights[it] if replay else schedule[it])
        loss.backward()
        if it + 1 == iters + resolve_iters:
            final_objective = float(loss.detach())
        if hp.grad is not None:
            hp.grad.mul_(pmask)                      # only participating fingers move
        opt.step()
        sched.step()
        _clamp_pose_delta()
        if give:
            _clamp_wrist()                           # keep the wrist inside its allowance
        if trace_every and ((it + 1) % max(int(trace_every), 1) == 0
                            or it + 1 == iters + resolve_iters):
            _record_trace(
                "contact_refit_adam" if it < iters else
                "contact_refit_collision_resolve",
                it + 1, float(loss.detach()))

    out = _base_copy(base_params)
    out["hand_pose"] = hp.detach().cpu().numpy()
    if free_wrist or give:
        out["global_orient"] = go.detach().cpu().numpy()
        out["transl"] = tr.detach().cpu().numpy()

    with torch.no_grad():                            # residuals: did the fingers cope?
        Vf, _ = mano_forward(out, device)
        if len(anchor):
            info["anchor_rmse"] = float((Vf[anchor_t] - tgt).norm(dim=1).pow(2).mean().sqrt())
        if len(surf):
            info["surface_rmse"] = float(_sdf_new(Vf[surf_t]).abs().mean())
        if pins:
            info["pin_rmse"] = float(
                (Vf[pin_idx] - pin_tgt).norm(dim=1).pow(2).mean().sqrt())
            pin_signed = _sdf_new(Vf[pin_idx]).abs()
            info["pin_surface_distance_mean"] = float(pin_signed.mean())
            info["pin_surface_distance_max"] = float(pin_signed.max())
        info["max_penetration"] = float(torch.clamp(-_sdf_new(Vf[mov_t]), min=0).max())
        if opp is not None:
            info["oppositions"] = opp.report(Vf)
        if opposition_preservation is not None:
            preservation = opposition_preservation.report(
                Vf, live_primitive_frame)
            pairs = [pair for group in preservation for pair in group["pairs"]]
            info.update({
                "opposition_preservation": preservation,
                "opposition_normal_angle_error_deg_max": float(max(
                    (pair["normal_angle_error_deg"] for pair in pairs),
                    default=0.0)),
                "opposition_directional_arrangement_error_mm_max": float(max(
                    (pair["directional_arrangement_error_mm"] for pair in pairs),
                    default=0.0)),
            })
        # Which contacts survived the move. `detached` is what a reviewer of a config
        # state actually needs to see: a state whose fingers have let go is not a state
        # of this grasp, however good its reach numbers look.
        if keep.on:
            gaps = keep.report(Vf)
            info["contact_gaps"] = gaps
            info["detached"] = int(sum(1 for g in gaps if g > keep_tol))
            info["max_contact_gap"] = float(max(gaps))
        info["mano_pose_prior"] = float(MP.pose_prior(
            torch.as_tensor(out["hand_pose"], dtype=torch.float32, device=device)))
        info["pose_delta_deg_max"] = float(torch.rad2deg(
            (hp - hp0).reshape(15, 3).norm(dim=-1)).max())
        info["wrist_rotation_parameter_delta_deg"] = float(torch.rad2deg(
            (go - go0).norm()))
        info["wrist_translation_delta"] = float((tr - tr0).norm())
        if self_collision is not None:
            info.update(self_collision.report(Vf))
    info.update({
        "objective_final": (0.0 if final_objective is None
                            else float(final_objective)),
        "opposition_relative_normal_weight": float(w_opp_normal),
        "opposition_directional_arrangement_weight": float(
            w_opp_arrangement),
    })
    if trace_every:
        info["optimization_trace"] = optimization_trace
    return out, info


def _unit_rows(A):
    A = np.asarray(A, np.float32)
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def _rotate_prim(prim, R, origin):
    """Rotate a primitive's pose by matrix R about `origin`."""
    p = dict(prim)
    o = np.asarray(origin, float)
    rp = lambda x: (R @ (np.asarray(x, float) - o) + o).tolist()
    rv = lambda x: (R @ np.asarray(x, float)).tolist()
    if prim["type"] == "cone":
        p["base_center"] = rp(prim["base_center"]); p["axis"] = rv(prim["axis"])
    elif prim["type"] == "box":
        p["center"] = rp(prim["center"])
        p["rotation"] = (R @ np.asarray(prim["rotation"], float).T).T.tolist()   # rows = axes
    elif prim["type"] == "plane":
        p["center"] = rp(prim["center"]); p["normal"] = rv(prim["normal"]); p["u_axis"] = rv(prim["u_axis"])
    else:                                              # sphere / cylinder / disk
        p["center"] = rp(prim["center"])
        if "axis" in prim:
            p["axis"] = rv(prim["axis"])
    return p


# Config-space size sliders are keyed by the template's shape-parameter ids (reshapeDescs() in
# the template viewer), which for the vector-valued shapes are per-COMPONENT and do not match
# the primitive's own key. This table lets `_resize_prim` apply the box, cone and plane
# size sliders.
_DIM_ALIAS = {
    "box":   {"h0": ("half_extents", 0), "h1": ("half_extents", 1), "h2": ("half_extents", 2)},
    "cone":  {"rb": ("radius_base", None), "rt": ("radius_top", None), "h": ("height", None)},
    "plane": {"s0": ("half_sizes", 0), "s1": ("half_sizes", 1)},
}


def _resize_prim(prim, dims):
    """Apply config-space dimension overrides (radius/height/half_extents/...) to a
    primitive, leaving its pose untouched. Accepts both the primitive's own keys and the
    per-component slider ids (see `_DIM_ALIAS`)."""
    p = dict(prim)
    alias = _DIM_ALIAS.get(p.get("type"), {})
    for k, v in (dims or {}).items():
        if k in alias:
            key, i = alias[k]
            if i is None:
                p[key] = float(v)
            else:
                vec = list(np.asarray(p[key], float))
                vec[i] = float(v)
                p[key] = vec
        elif k in p:
            p[k] = (list(v) if isinstance(v, (list, tuple)) else float(v))
    return p


# How much firmer a rotation follower is pulled than a slide driver. See the `weight`
# note in `_solve_regrip`: the two axes want different firmness and one global w_anchor
# cannot serve both.
ROT_ANCHOR_BOOST = 8.0
# ... reached SMOOTHLY over this much rotation. Switching the boost on at the first
# non-zero angle would make the slider jump, because the anchor weight would step under
# the hand. Ramping it makes an infinitesimal rotation an infinitesimal change, which is
# what a slider has to be.
ROT_BOOST_RAMP_DEG = 20.0


def rot_anchor_boost(angle_rad):
    """Anchor-weight multiplier for a rotation follower, ramped from 1 at zero rotation
    to ROT_ANCHOR_BOOST once the rotation is large enough to need the firmer pull."""
    f = min(1.0, abs(float(angle_rad)) / np.radians(ROT_BOOST_RAMP_DEG))
    return 1.0 + (ROT_ANCHOR_BOOST - 1.0) * f


def _rigid_of_rotation(rot, off):
    """(R, t) of one in-hand rotation, with its pivot carried along by the slide `off`
    so the axis stays fixed TO THE OBJECT rather than to the world."""
    a = np.asarray(rot["axis"], float); a = a / (np.linalg.norm(a) + 1e-9)
    o = np.asarray(rot["origin"], float) + off
    R = Rotation.from_rotvec(a * float(rot.get("angle", 0.0))).as_matrix()
    return R, (o - R @ o), a, o


def solve_config_state(base_params, prims, dims=None, slides=None, rotations=None,
                       virtual_fingers=None, oppositions=None, contact_groups=None,
                       follower_vfs=None,
                       eps=0.006, band_mult=2.0, iters=300, resolve_iters=60, pins=None,
                       free_wrist=None, w_soft_override=None, w_offaxis=None,
                       w_surf_drv=None, w_keep=None, keep_tol=None, w_reg=None,
                       w_pen=None, w_side=None, w_kp_scale=None,
                       forbidden_points=None, scene_collision=None,
                       scene_margin=0.002, pose_delta_limit_deg=None,
                       prehensile=True, w_follow=None, preview=False,
                       device="cpu"):
    """Solve ONE point of the full configuration space: the size, EVERY motion line's
    position, and EVERY in-hand rotation's angle, all applied together.

    This is the aggregate state — the grasp is not only its annotated pose but any
    reachable point of its config space, and the axes compose. Sliding a cylinder deeper
    into the palm is what creates the room the fingers need before an in-hand rotation is
    possible at all, so the combination reaches poses no single axis reaches alone.
    Solving it in one optimisation also avoids the drift that chaining a solve per axis
    would accumulate, since each hop would re-anchor on the previous hop's output.

    `slides`   : list of world offset vectors — summed (translations commute).
    `rotations`: list of {axis, origin, angle, follower_vfs} — composed in order.

    Order of composition: resize (contacts remapped onto the resized surface) -> slides ->
    rotations.

    **The wrist is pinned for every axis, size included** (`free_wrist=False` default).
    A configuration state is the same grasp held differently, so all of it has to be
    absorbed by the fingers; if they cannot, `info["anchor_rmse"]` says so, which is a
    more useful answer than silently re-placing the hand. Freeing the wrist for the size
    axis would make the wrist's behaviour depend on whether some *other* slider happens to
    be off its base value, so an ordinary slide would start dragging the whole hand once
    the size had been touched. Pass `free_wrist=True` to free the wrist.

    A **non-prehensile** grasp (`prehensile=False`) keeps the pinned wrist but changes what
    its contacts are asked to do: they SLIP (see `_solve_regrip`'s `slip`). A hook or a
    push does not clamp, so the object slides past a hand that stays put and the contact
    patch migrates across the object's surface. Driving those contacts to material points
    instead — the prehensile no-slip rule — makes the object's whole motion something the
    HAND has to produce, and freeing the wrist would only translate the entire hand with
    the object, i.e. make every state of the config space the same grasp rigidly
    transformed. Slip is the constraint that means sliding contact.

    Returns (params, new_prims, info)."""
    plist = prims if isinstance(prims, (list, tuple)) else [prims]

    # A resize that resizes nothing is not a resize. Callers routinely pass the full dim
    # set (every size slider at its annotated value), and treating that as an active
    # size axis would free the wrist for a state whose object never changed size, making
    # a pure slide drag look like the hand chasing the object rather than the fingers
    # accommodating it.
    if dims and _same_shape(_resize_prim(plist[0], dims), plist[0]):
        dims = None

    off = np.zeros(3, np.float32)
    for sl in (slides or []):
        off = off + np.asarray(sl, np.float32)

    rots = [r for r in (rotations or []) if abs(float(r.get("angle", 0.0))) > 1e-9]

    resized = ([_resize_prim(plist[0], dims)] + list(plist[1:])) if dims else list(plist)

    # Compose every rotation into ONE net rigid transform (R_net, t_net), applied after
    # the slide. Keeping it as a single affine means N rotations cost exactly what one
    # costs, and the contact target map stays a single closed-form expression.
    R_net = np.eye(3); t_net = off.astype(float).copy()
    axis_net, origin_net = None, None
    for r in rots:
        R_i, t_i, a_i, o_i = _rigid_of_rotation(r, off)
        R_net = R_i @ R_net
        t_net = R_i @ t_net + t_i
        if axis_net is None:
            axis_net, origin_net = a_i, o_i     # tangent reference: the first rotation
    if axis_net is None:
        axis_net, origin_net = np.array([0.0, 1.0, 0.0]), np.zeros(3)

    new_prims = [_translate_prim(_rotate_prim(p, R_net, np.zeros(3)), t_net) for p in resized]

    Rf = R_net.astype(np.float32); tf = np.asarray(t_net, np.float32)
    af = np.asarray(axis_net, np.float32); of = np.asarray(origin_net, np.float32)

    def _resize_map(P):                # shape change only: ride the resized surface
        Q = np.asarray(P, np.float32)
        if dims:
            Q = resize_targets(Q, plist[0], resized[0], device)   # least-travel re-place
        return Q

    def _base_map(P):                  # resize + slide: every VF follows these
        return _resize_map(P) + off

    def _full_map(P):                  # ... plus the rotations, for their followers only
        return _resize_map(P) @ Rf.T + tf

    # The axes do not drive the same VFs. A resize or a slide moves the object bodily, so
    # the whole grasp accommodates it; an in-hand rotation is driven only by the VFs the
    # annotator marked as followers. Applying the rotation to every VF would command the
    # non-follower fingers to chase a rotation they were explicitly excluded from.
    rot_foll = sorted({int(i) for r in rots for i in (r.get("follower_vfs") or [])})
    # A VF opposing a rotation follower must be free to WRAP, so it is demoted out of the
    # rigidly-driven set even when the slide would otherwise drive it: a hard slide target
    # would pin its contact patch in place and the wrap could never happen. It still stays
    # on the surface and still has to hold its opposition — which is what moves it.
    rot_partners = set(closure_partners(virtual_fingers, oppositions, rot_foll)) if rot_foll else set()

    specs = []
    if dims is not None or float(np.linalg.norm(off)) > 1e-9:
        base_vfs = all_vf_indices(virtual_fingers) if follower_vfs is None else list(follower_vfs)
        base_vfs = [i for i in base_vfs if i not in rot_partners]
        if base_vfs:
            specs.append((base_vfs, _base_map))
    if rot_foll:
        rot_mag = max(abs(float(r.get("angle", 0.0))) for r in rots)
        specs.append((rot_foll, _full_map, rot_anchor_boost(rot_mag)))
    if not specs:                      # degenerate state == the annotated pose
        specs = [(all_vf_indices(virtual_fingers), _base_map)]

    _tangent = lambda P: _unit_rows(np.cross(af, _base_map(P) - of))
    soft = [(sorted(rot_partners), _full_map, _tangent)] if rot_partners else None

    # A no-contact zone is painted on the object's surface, so it rides the object through
    # the whole state — resize, slide and rotation alike. Callers pass the zone points as
    # they sit on the ANNOTATED primitive; `_full_map` puts them where this state does.
    fz = None
    if forbidden_points is not None and len(forbidden_points):
        fz = np.asarray(_full_map(np.asarray(forbidden_points, np.float32)), np.float32)

    if free_wrist is None:
        free_wrist = False           # config space never moves the wrist — see docstring
    kw = {} if w_soft_override is None else {"w_soft": float(w_soft_override)}
    if w_offaxis is not None:
        kw["w_offaxis"] = float(w_offaxis)
    for k, v in (("w_surf_drv", w_surf_drv), ("w_keep", w_keep),
                 ("keep_tol", keep_tol), ("w_reg", w_reg), ("w_pen", w_pen),
                 ("w_side", w_side), ("w_kp_scale", w_kp_scale),
                 ("w_follow", w_follow)):
        if v is not None:
            kw[k] = float(v)
    # w_anchor is not boosted when a rotation is present. The weights apply to the whole
    # solve, so a boost for the rotation's followers would also drag the slide's drivers and
    # twist the fingers on a combined slide+rotate. The aggregate path therefore stays
    # conservative and the rotation travels less; pass `w_anchor`/`w_reg` explicitly if you
    # want a specific state to track harder.
    out, info = _solve_regrip(base_params, plist, new_prims, specs, soft_specs=soft,
                              virtual_fingers=virtual_fingers, oppositions=oppositions,
                              contact_groups=contact_groups,
                              eps=eps, band_mult=band_mult, iters=iters,
                              resolve_iters=resolve_iters, pins=pins,
                              free_wrist=free_wrist, forbidden_points=fz,
                              scene_collision=scene_collision,
                              scene_margin=scene_margin,
                              pose_delta_limit_deg=pose_delta_limit_deg,
                              slip=not prehensile, preview=preview,
                              device=device, **kw)
    info["free_wrist"] = bool(free_wrist)
    info["n_rotations"] = len(rots)
    info["resized"] = bool(dims)
    info["slip"] = bool(not prehensile)
    return out, new_prims, info
MANO_FINGER_ORDER = ["Index", "Mid", "Pinky", "Ring", "Thumb"]
TIP_VIDS = {"Index": 320, "Mid": 444, "Pinky": 672, "Ring": 555, "Thumb": 744}


def _finger_pose_slice(finger):
    """Indices into the 45-vec hand_pose for a finger's 3 joints (9 dofs).
    MANO orders hand_pose by joint 1..15 = MANO_FINGER_ORDER x [prox,mid,dist]."""
    fi = MANO_FINGER_ORDER.index(finger)
    return list(range(fi * 9, fi * 9 + 9))


# ---- virtual-finger articulation ---------------------------------------------
# A virtual finger groups hand regions; its revolute articulation actuates the
# most-proximal (MCP) joint of EACH finger present in the group, all driven by one
# scalar angle, so a multi-finger VF flexes together. The default flex axis per
# joint is the natural curl axis (perpendicular to the bone and the palm normal),
# computed in the joint's local frame at rest.
def _rest_joints():
    m = get_model()
    with torch.no_grad():
        o = m(betas=torch.zeros(1, 10), global_orient=torch.zeros(1, 3),
              hand_pose=torch.zeros(1, 45), transl=torch.zeros(1, 3))
        return o.joints[0].cpu().numpy()


def default_flex_axis(finger_name):
    """Natural flexion axis (local frame ≈ world at rest) of `finger_name`'s
    proximal joint: perpendicular to the bone direction and the palm normal."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    J = _rest_joints()
    jp = HR.proximal_joint_index(finger_name)        # MCP joint index 1..15
    bone = J[jp + 1] - J[jp] if jp + 1 < 16 else J[jp] - J[0]
    bone = bone / (np.linalg.norm(bone) + 1e-9)
    wrist = J[0]
    palm_n = np.cross(J[HR.proximal_joint_index("Index")] - wrist,
                      J[HR.proximal_joint_index("Pinky")] - wrist)
    palm_n = palm_n / (np.linalg.norm(palm_n) + 1e-9)
    ax = np.cross(bone, palm_n)
    return (ax / (np.linalg.norm(ax) + 1e-9)).astype(np.float32)


_FACES_T = {}


def _faces_tensor(device):
    if device not in _FACES_T:
        _FACES_T[device] = torch.as_tensor(get_model().faces.astype(np.int64), device=device)
    return _FACES_T[device]
