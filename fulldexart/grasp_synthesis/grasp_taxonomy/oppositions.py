"""Force-closure **oppositions** between virtual fingers.

A *virtual finger* (VF) groups hand regions that act as one effector. The grouping alone does not say why the fingers
are grouped, and two grasp-mechanically distinct roles hide behind it:

  * **force closure** — two or more VFs squeeze the object *between* them. Their contact forces must very nearly
    cancel, or the object accelerates out of the hand.
  * **support** — a VF that only resists a secondary load (gravity, manipulation torque, an inertial transient). It
    carries force but is not part of the closure.

An **opposition** names a set of >=2 VFs that together provide closure. The relation is many-to-many: one VF may sit in
several oppositions (a thumb opposing both the index pad and the middle phalanx is two oppositions sharing the thumb).

Purpose
-------
During a configuration-space sweep (the object slides along a motion line, rotates in-hand, or is resized) the
solvers' geometric objective is "keep the annotated contacts on the surface". Poses exist that keep contact and
destroy closure: both patches can slide onto the **same side** of the object and still touch, and the grasp cannot
hold it. Contact is a necessary but insufficient proxy for a grasp.

The opposition term supplies the missing physics. Keeping the member normals opposed makes the distal phalanges wrap
around as the object moves, so the hand does not trail behind it in a contact that is valid but useless.

What defines a contact
----------------------
An opposition is measured on the **triangles the annotator labelled as contact**. Contact labels are a prerequisite:
without them there is no opposition to compute.

The contact normal comes from the **object**, not the hand. For each labelled triangle the term takes the gradient of
the object's signed-distance field at the triangle centroid (the outward surface normal of the local geometry that
triangle touches) and negates it. That is the direction the virtual finger presses into the object.

The object's SDF gradient is preferred to the hand's mesh normal because the hand's normals are noisy on a curved
patch: on a power wrap the per-vertex normals inside a single patch spread by tens of degrees, so their mean is a
poorly conditioned summary of the push direction, and it degenerates further as the patch wraps around the object.
The SDF gradient is analytic, smooth, and describes the surface the force is transmitted through.

Formulation
-----------
Per opposition, over its member VFs ``k``:

  ``n_k``  unit mean **inward object normal** over VF ``k``'s labelled contact triangles
           — the direction in which that virtual finger presses.
  ``c_k``  centroid of those triangles.

  ``cancel = ||sum_k n_k||`` — net contact-force direction; 0 = perfectly opposed.
           For two VFs this is exactly ``sqrt(2 + 2 n_1.n_2)``, minimised iff the
           normals are antiparallel; the general form covers 3+ VFs (tripod closure) without a special case.

  ``aim   = mean_k (1 - n_k . d_k)``, with ``d_k = unit(C - c_k)`` and ``C`` the mean
           centroid. Penalises the closure *line* drifting off the patch centroids.
           Normals can be antiparallel yet laterally offset; that is a force couple, which spins the object out of
           the hand rather than holding it. ``cancel`` cannot see this; ``aim`` pins the closure axis through the
           contacts.

Both are **hinged against their value in the annotated base pose**: the penalty is zero while the grasp stays at least
as well-opposed as annotated, and grows quadratically once it degrades past a small tolerance. The term maintains the
annotator's closure and does not impose an idealised one, since many real grasps are deliberately imperfectly opposed.
"""
import numpy as np
import torch

# Fewer labelled triangles than this cannot give a stable mean direction; the VF is
# treated as not-in-contact rather than contributing noise.
MIN_PATCH = 1

# Whether the closure term participates in the optimization. Off by default: a single labelled triangle is one normal
# sample, so the closure direction it implies is too poorly conditioned to steer a whole hand, and at an infeasible
# object offset the only way to hold opposed normals is to swing the one cheap-to-move finger (the thumb), which
# consumes the budget the other fingers need to follow the object. The annotation and the readout stay on regardless,
# as measurements. Set True (or pass enforce=True) to put the term in the objective, preferably once several
# triangles per virtual finger are labelled.
ENFORCE_IN_SOLVER = False

# Measure the closure over each VF's whole contact region rather than only its labelled triangles (see
# OppositionTerm._measure). False: the readout reports the labelled triangles.
BY_CONTACT_REGION = False

W_CANCEL = 40.0     # weight on net-force cancellation
W_AIM = 15.0        # weight on closure-line alignment (secondary — see module docstring)
TOL = 0.02          # free degradation before the hinge engages (numerical wobble)


def vertex_normals(V, faces):
    """Area-weighted outward unit vertex normals (differentiable wrt V).

    Local copy rather than importing from `contact` — `contact` imports this module,
    and the dependency must stay one-directional."""
    tris = V[faces]
    fn = torch.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0], dim=-1)
    vn = torch.zeros_like(V)
    for k in range(3):
        vn = vn.index_add(0, faces[:, k], fn)
    return vn / (vn.norm(dim=-1, keepdim=True) + 1e-9)


def _unit(v, dim=-1):
    return v / (v.norm(dim=dim, keepdim=True) + 1e-9)


def face_centroids(V, faces, face_idx):
    """Centroids of the given MANO triangles — differentiable wrt the vertices."""
    return V[faces[face_idx]].mean(dim=1)


def object_contact_normals(P, sdf_fn):
    """Inward object normals at points `P`: -grad(sdf) of the nearest object surface,
    normalised. Differentiable wrt P (so wrt the hand pose), because the SDF gradient is
    itself a differentiable function of position — no nearest-point search required, and
    for a true SDF the gradient is constant along the surface normal, so evaluating it at
    the contact point rather than at its surface projection costs nothing.

    Reading a normal is itself an autograd call, so this enables grad locally: callers
    legitimately invoke it under `torch.no_grad()` (the reporting path), where the
    forward would otherwise build no graph and the gradient call would fail. When the
    input IS connected to the pose we keep the graph so the loss stays differentiable;
    when it is not, the normal comes back detached, which is all a readout needs."""
    connected = P.requires_grad
    with torch.enable_grad():
        Pg = P if connected else P.detach().requires_grad_(True)
        g, = torch.autograd.grad(sdf_fn(Pg).sum(), Pg, create_graph=connected)
    return -_unit(g)


def faces_of_vf(vf, faces_np, region_of_vertex, labelled):
    """Which labelled triangles belong to a virtual finger: a triangle counts for the VF
    when the majority of its vertices lie in the VF's regions."""
    if len(labelled) == 0:
        return np.array([], int)
    m = vf_vertex_mask(vf, region_of_vertex)
    tri = faces_np[labelled]                       # (n,3)
    return np.asarray(labelled)[m[tri].sum(axis=1) >= 2]


# ----------------------------------------------------------------- spec handling

def normalize(spec, n_vf):
    """Sanitize a saved opposition list against the current virtual fingers: drop
    members that do not exist, de-duplicate, and keep only oppositions that
    name >=2 distinct VFs. Deleting a VF in the UI shrinks an opposition and
    leaves no dangling index."""
    out = []
    for i, o in enumerate(spec or []):
        vfs = sorted({int(v) for v in (o.get("vfs") or []) if 0 <= int(v) < n_vf})
        if len(vfs) < 2:
            continue
        out.append({"name": o.get("name") or ("Opposition %d" % (i + 1)), "vfs": vfs})
    return out


def vf_vertex_mask(vf, region_of_vertex):
    """(778,) bool: MANO vertices belonging to a virtual finger."""
    rid = [int(r) for r in (vf.get("regions") or [])]
    if not rid:
        return np.zeros(len(region_of_vertex), bool)
    return np.isin(region_of_vertex, rid)


def vf_fingers(vf, regions_meta):
    """Finger names ('Thumb'/'Index'/...) a virtual finger spans, in first-seen order.
    Palm regions map to no finger and are skipped (the palm has no pose DOFs)."""
    fin = {r["id"]: r.get("default_finger") for r in regions_meta}
    out = []
    for r in (vf.get("regions") or []):
        f = fin.get(int(r))
        if f and f not in out:
            out.append(f)
    return out


# ------------------------------------------------------------------- the term

class _Group:
    __slots__ = ("name", "vfs", "faces", "cancel0", "aim0")


class OppositionTerm:
    """Precomputed force-closure maintenance term for one base pose.

    The labelled contact triangles are frozen as index sets from the annotated pose; the
    normals and centroids are recomputed from the live vertices every iteration, so the
    term is differentiable wrt the pose while "which triangles are the contact" is
    answered once, by the annotator."""

    def __init__(self, groups, faces, sdf_fn, w_cancel=W_CANCEL, w_aim=W_AIM, tol=TOL,
                 by_verts=False):
        self.by_verts = by_verts
        self.groups = groups
        self.faces = faces
        self.sdf_fn = sdf_fn
        self.w_cancel = float(w_cancel)
        self.w_aim = float(w_aim)
        self.tol = float(tol)

    # -- construction ---------------------------------------------------------
    @classmethod
    def build(cls, V0, sdf_fn, virtual_fingers, oppositions, contact_faces,
              region_of_vertex, faces, sdf_fn0=None, w_cancel=None, w_aim=None,
              tol=None, contact_verts=None, device="cpu"):
        """Returns an OppositionTerm, or **None** when there is nothing to measure —
        no oppositions annotated, no contact triangles labelled, or fewer than two
        members of an opposition actually carrying labelled contact.

        `sdf_fn(P)` is the object's signed distance (min over all primitives, or a mesh
        SDF when grounding onto real geometry): the contact normals are read from its
        gradient, so the same term works for a parametric primitive and a scanned part.

        `sdf_fn0` is the object field **as annotated**, used only for the hinge baseline.
        It matters whenever the object moves: the baseline must be the closure of the
        annotated hand against the annotated object, not the annotated hand measured
        against an object that has slid or been resized — that hybrid is not a
        configuration the grasp was ever in, and hinging against it would let real
        degradation slip under the threshold.

        Weights default to the module globals resolved at call time (not bound into the
        signature), so they stay tunable from the UI/api without re-importing."""
        w_cancel = W_CANCEL if w_cancel is None else w_cancel
        w_aim = W_AIM if w_aim is None else w_aim
        tol = TOL if tol is None else tol
        vfs = list(virtual_fingers or [])
        opps = normalize(oppositions, len(vfs))
        labelled = np.asarray(sorted({int(f) for f in (contact_faces or [])}), dtype=int)
        if not opps or len(labelled) == 0:
            return None                    # contact labels are a hard prerequisite
        faces_np = faces.detach().cpu().numpy() if torch.is_tensor(faces) else np.asarray(faces)
        rov = np.asarray(region_of_vertex)

        by_verts = contact_verts is not None
        patches = {}
        for k, vf in enumerate(vfs):
            if by_verts:      # whole contact region of this VF
                fi = np.intersect1d(np.where(vf_vertex_mask(vf, rov))[0],
                                    np.asarray(contact_verts))
            else:             # only the labelled triangles
                fi = faces_of_vf(vf, faces_np, rov, labelled)
            if len(fi) >= MIN_PATCH:
                patches[k] = torch.as_tensor(fi, dtype=torch.long, device=device)

        groups = []
        for o in opps:
            members = [k for k in o["vfs"] if k in patches]
            if len(members) < 2:
                continue          # fewer than two members labelled -> no closure to hold
            g = _Group()
            g.name, g.vfs = o["name"], members
            g.faces = [patches[k] for k in members]
            cancel, aim, _, _ = cls._measure(V0, faces, sdf_fn0 or sdf_fn, g.faces, by_verts)
            g.cancel0, g.aim0 = float(cancel.detach()), float(aim.detach())
            groups.append(g)
        if not groups:
            return None
        return cls(groups, faces, sdf_fn, w_cancel, w_aim, tol, by_verts)

    # -- geometry -------------------------------------------------------------
    @staticmethod
    def _measure(V, faces, sdf_fn, face_lists, by_verts=False):
        """(cancel, aim, n, c) for one opposition.

        `by_verts` measures over the VF's whole contact region (vertices in contact)
        rather than only its labelled triangle centroids. The labelled set can be very
        sparse (one triangle for a virtual finger is a single normal sample, too
        little to steer a hand with), so the dense contact region gives the mean normal
        more to average over."""
        ns, cs = [], []
        for fi in face_lists:
            C = V[fi] if by_verts else face_centroids(V, faces, fi)
            N = object_contact_normals(C, sdf_fn)         # inward object normals
            ns.append(_unit(N.mean(0)))
            cs.append(C.mean(0))
        n = torch.stack(ns)                               # (K,3)
        c = torch.stack(cs)                               # (K,3)
        cancel = n.sum(0).norm()
        d = _unit(c.mean(0).unsqueeze(0) - c)             # each -> common centre
        aim = (1.0 - (n * d).sum(-1)).mean()
        return cancel, aim, n, c

    def loss(self, V):
        """Hinged force-closure maintenance loss for the live vertices `V`."""
        tot = None
        for g in self.groups:
            cancel, aim, _, _ = self._measure(V, self.faces, self.sdf_fn, g.faces, self.by_verts)
            l = (self.w_cancel * torch.clamp(cancel - g.cancel0 - self.tol, min=0).pow(2)
                 + self.w_aim * torch.clamp(aim - g.aim0 - self.tol, min=0).pow(2))
            tot = l if tot is None else tot + l
        return tot if tot is not None else 0.0

    # -- reporting (UI) -------------------------------------------------------
    def report(self, V):
        """Per-opposition quality readout for the inspector. `angle_deg` is the angle
        between the two member contact normals for a 2-VF opposition (180 = perfectly
        opposed) and is omitted for 3+, where `cancel` is the meaningful scalar."""
        out = []
        for g in self.groups:
            cancel, aim, n, _ = self._measure(V, self.faces, self.sdf_fn, g.faces, self.by_verts)
            cancel, aim, n = float(cancel.detach()), float(aim.detach()), n.detach()
            r = {"name": g.name, "vfs": list(g.vfs),
                 "cancel": cancel, "cancel_base": g.cancel0,
                 "aim": aim, "aim_base": g.aim0,
                 "n_patch": [int(len(f)) for f in g.faces],
                 "degraded": bool(cancel > g.cancel0 + self.tol
                                  or aim > g.aim0 + self.tol)}
            if len(g.faces) == 2:
                cos = float(torch.clamp((n[0] * n[1]).sum(), -1.0, 1.0))
                r["cos"] = cos
                r["angle_deg"] = float(np.degrees(np.arccos(cos)))
            out.append(r)
        return out


# ------------------------------------------------ annotated-shape preservation

class _PreservationGroup:
    __slots__ = (
        "name", "vfs", "faces", "pairs", "normal_dot0", "delta_local0",
        "separation0",
    )


class OppositionPreservationTerm:
    """Preserve the annotated *shape* of each force-closure opposition.

    This is deliberately separate from :class:`OppositionTerm`.  The force-cancellation/aim
    loss of that class asks whether the live object normals form an ideal
    wrench.  Here the annotation itself is the authority:

    1. pairwise contact-patch normal dot products preserve the annotated relative
       normal directions (including deliberately imperfect opposition);
    2. ordered patch-centroid displacement vectors, expressed in the moving proxy
       frame, preserve the signed spatial arrangement and not merely separation.

    The first quantity is rigid-motion invariant.  The second is covariant with the
    proxy frame, so translating or rotating the complete grasp costs nothing while
    swapping sides, sliding tangentially, or spreading the patches does.  Its loss is
    normalized by annotated pair separation; the caller controls how moderately it
    participates relative to geometry adaptation.
    """

    def __init__(self, groups, faces):
        self.groups = groups
        self.faces = faces

    @staticmethod
    def _patch_geometry(V, faces, face_lists):
        normals, centroids = [], []
        for face_ids in face_lists:
            triangles = V[faces[face_ids]]
            area_vectors = torch.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0], dim=-1)
            areas = area_vectors.norm(dim=-1)
            normal = area_vectors.sum(dim=0)
            normals.append(normal / normal.norm().clamp_min(1e-12))
            # Normalize weights, not world coordinates with an additive epsilon:
            # the latter pulls tiny painted patches toward the world origin and
            # changes their apparent separation under rigid motion.
            total = areas.sum()
            weights = areas / total.clamp_min(torch.finfo(areas.dtype).tiny)
            weights = torch.where(total > 0, weights, torch.ones_like(areas) / len(areas))
            origin = triangles[0, 0]
            centroids.append(origin + ((triangles - origin).mean(dim=1) * weights[:, None]).sum(dim=0))
        return torch.stack(normals), torch.stack(centroids)

    @classmethod
    def build(cls, V0, virtual_fingers, oppositions, contact_faces,
              region_of_vertex, faces, reference_frame, device="cpu"):
        """Build from the explicitly painted taxonomy triangles, or return None."""
        vfs = list(virtual_fingers or [])
        opps = normalize(oppositions, len(vfs))
        labelled = np.asarray(
            sorted({int(face) for face in (contact_faces or [])}), dtype=int)
        if not opps or len(labelled) == 0:
            return None
        faces_tensor = (faces.to(device=device, dtype=torch.long)
                        if torch.is_tensor(faces) else
                        torch.as_tensor(faces, dtype=torch.long, device=device))
        faces_np = faces_tensor.detach().cpu().numpy()
        regions = np.asarray(region_of_vertex)
        patches = {}
        for index, vf in enumerate(vfs):
            patch = faces_of_vf(vf, faces_np, regions, labelled)
            if len(patch) >= MIN_PATCH:
                patches[index] = torch.as_tensor(
                    patch, dtype=torch.long, device=device)

        frame0 = torch.as_tensor(
            reference_frame, dtype=V0.dtype, device=V0.device)
        groups = []
        for opposition in opps:
            members = [index for index in opposition["vfs"] if index in patches]
            if len(members) < 2:
                continue
            group = _PreservationGroup()
            group.name = opposition["name"]
            group.vfs = members
            group.faces = [patches[index] for index in members]
            group.pairs = [
                (left, right)
                for left in range(len(members))
                for right in range(left + 1, len(members))
            ]
            with torch.no_grad():
                normals0, centroids0 = cls._patch_geometry(
                    V0, faces_tensor, group.faces)
                group.normal_dot0 = torch.stack([
                    (normals0[left] * normals0[right]).sum()
                    for left, right in group.pairs
                ]).detach()
                group.delta_local0 = torch.stack([
                    (centroids0[right] - centroids0[left]) @ frame0.t()
                    for left, right in group.pairs
                ]).detach()
                group.separation0 = group.delta_local0.norm(
                    dim=-1).clamp(min=0.015).detach()
            groups.append(group)
        return cls(groups, faces_tensor) if groups else None

    def losses(self, V, reference_frame):
        """Return ``(relative_normal_loss, directional_arrangement_loss)``."""
        frame = torch.as_tensor(
            reference_frame, dtype=V.dtype, device=V.device)
        normal_losses, arrangement_losses = [], []
        for group in self.groups:
            normals, centroids = self._patch_geometry(
                V, self.faces, group.faces)
            normal_dots = torch.stack([
                (normals[left] * normals[right]).sum()
                for left, right in group.pairs
            ])
            delta_local = torch.stack([
                (centroids[right] - centroids[left]) @ frame.t()
                for left, right in group.pairs
            ])
            normal_losses.append((normal_dots - group.normal_dot0).pow(2).mean())
            normalized_delta = (
                (delta_local - group.delta_local0)
                / group.separation0[:, None])
            arrangement_losses.append(normalized_delta.pow(2).mean())
        zero = V.sum() * 0.0
        normal = (torch.stack(normal_losses).mean()
                  if normal_losses else zero)
        arrangement = (torch.stack(arrangement_losses).mean()
                       if arrangement_losses else zero)
        return normal, arrangement

    def report(self, V, reference_frame):
        """Human-scale errors for optimizer traces and endpoint ranking."""
        frame = torch.as_tensor(
            reference_frame, dtype=V.dtype, device=V.device)
        output = []
        for group in self.groups:
            normals, centroids = self._patch_geometry(
                V, self.faces, group.faces)
            rows = []
            for pair_index, (left, right) in enumerate(group.pairs):
                dot = torch.clamp(
                    (normals[left] * normals[right]).sum(), -1.0, 1.0)
                dot0 = torch.clamp(group.normal_dot0[pair_index], -1.0, 1.0)
                angle = torch.rad2deg(torch.acos(dot))
                angle0 = torch.rad2deg(torch.acos(dot0))
                delta = ((centroids[right] - centroids[left]) @ frame.t())
                directional_error = (delta - group.delta_local0[pair_index]).norm()
                rows.append({
                    "vfs": [group.vfs[left], group.vfs[right]],
                    "normal_angle_deg": float(angle.detach()),
                    "normal_angle_base_deg": float(angle0.detach()),
                    "normal_angle_error_deg": float((angle - angle0).abs().detach()),
                    "directional_arrangement_error_mm": float(
                        1000.0 * directional_error.detach()),
                    "directional_displacement_mm": [
                        float(value) for value in
                        (1000.0 * delta.detach()).cpu()],
                    "directional_displacement_base_mm": [
                        float(value) for value in
                        (1000.0 * group.delta_local0[pair_index]).cpu()],
                    "separation_mm": float(1000.0 * delta.norm().detach()),
                    "separation_base_mm": float(
                        1000.0 * group.delta_local0[pair_index].norm().detach()),
                })
            output.append({
                "name": group.name,
                "vfs": list(group.vfs),
                "n_patch": [int(len(patch)) for patch in group.faces],
                "pairs": rows,
            })
        return output
