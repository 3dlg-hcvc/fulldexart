"""Transfer a grasp template onto a target part, posed from a demonstration.

The grasp geometry is always the canonical template grasp (grasp_episode.load_grasp). This module only computes
where and how to place it (the placement) from a hand orientation (grasp_orientation_source.resolve), and emits a
`world_hand_verts` seed for the `grasp_episode.ground_grasp` molder.

Placement is decomposed:
  * ORIENTATION: body-referenced (`R_rel`: hand frame vs gravity + approach). It transfers across participants and
    instances for wrap grasps, so it is re-applied in the TARGET scene's facing frame. Handedness is normalized to
    right (the templates are right-handed) by REFLECTING a left hand's landmarks: the palm normal is a cross-product
    pseudovector, so flipping the derived vector's components is wrong.
  * POSITION: the target part's graspable point (Level 1) or an on-part fraction from the demo (Level 2); here
    Level 1 (the caller supplies `part_point`).

`place_seed` produces the seed; `ground_grasp` then sizes and molds it (resolving the residual roll via
contact/oppositions, where the orientation copy is weakest).
"""
from __future__ import annotations

import numpy as np

# MANO joint indices matching Aria's (wrist, middle_mcp, index_mcp, pinky_mcp) used by the
# anatomical frame: MANO order is 0 wrist, 1-3 index, 4-6 middle, 7-9 pinky, ...
MANO_WRIST, MANO_MID_MCP, MANO_IDX_MCP, MANO_PINKY_MCP = 0, 4, 1, 7


# ----------------------------------------------------------------- frames

def facing_frame(gravity, approach):
    """PROPER right-handed rotation (det +1; columns right, up, forward) from gravity + facing.

    Must be a proper rotation: a left-handed basis (det -1) as the facing frame would mirror the right-hand grasp into a
    left hand. Building `right = up × forward` keeps the chirality."""
    up = -np.asarray(gravity, float); up /= (np.linalg.norm(up) + 1e-12)
    f = np.asarray(approach, float); f = f - up * float(f @ up); f /= (np.linalg.norm(f) + 1e-12)
    right = np.cross(up, f); right /= (np.linalg.norm(right) + 1e-12)
    return np.stack([right, up, f], axis=1)                # det +1


def _orthonormal(forward, up):
    """Orthonormal basis with columns (forward x up, up, forward), `up` taken as authoritative."""
    f = np.asarray(forward, float); u = np.asarray(up, float)
    u /= (np.linalg.norm(u) + 1e-12)
    f = f - u * float(f @ u)                       # forward made perpendicular to up
    f /= (np.linalg.norm(f) + 1e-12)
    r = np.cross(f, u)
    r /= (np.linalg.norm(r) + 1e-12)
    return np.stack([r, u, f], axis=1)


def mano_anatomical_frame(J):
    """The hand's anatomical frame from its MANO joints (the construction of the annotated keyframes' hand
    orientation). Columns: (lateral, palm_normal, finger_dir); wrist origin. Lets a demonstrated orientation be
    re-applied to the canonical MANO hand without any frame-convention calibration."""
    J = np.asarray(J, float)
    wrist = J[MANO_WRIST]
    finger = J[MANO_MID_MCP] - wrist
    lateral = J[MANO_PINKY_MCP] - J[MANO_IDX_MCP]
    normal = np.cross(finger, lateral)
    return _orthonormal(finger, normal), wrist


# ----------------------------------------------------------------- standalone part-feature fit

def _rot_between(u, v):
    """Minimal rotation mapping unit u -> unit v (keeps everything else, i.e. the roll)."""
    u = u / (np.linalg.norm(u) + 1e-12); v = v / (np.linalg.norm(v) + 1e-12); c = float(u @ v)
    if c > 0.9999:
        return np.eye(3)
    if c < -0.9999:
        a = np.cross(u, [1, 0, 0.]); a = a if np.linalg.norm(a) > 1e-6 else np.cross(u, [0, 1, 0.])
        a /= np.linalg.norm(a); return 2 * np.outer(a, a) - np.eye(3)
    ax = np.cross(u, v); s = np.linalg.norm(ax); ax /= s
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    # unit-axis Rodrigues: R = I + sin(theta) K + (1-cos(theta)) K^2  (s = sin, c = cos).
    return np.eye(3) + s * Kx + (1 - c) * (Kx @ Kx)


def grasp_feature_for_pid(parts_npz_path, pid, world_matrix, family):
    """Build the grounding feature for one already selected semantic part.

    Unlike :func:`find_grasp_feature`, this function performs no candidate search.  It is the
    entry point for an interaction-schema annotation that has already resolved the target part:
    the primitive family may refine that part's local fitting geometry, but it never replaces
    the annotated part with a similarly shaped control elsewhere on the object.

    ``pid`` may be a coarse pid or the ``10000 + fine_pid`` key used by
    ``articulated_object_parts.npz``.  The returned feature keeps that key so the same
    semantic mask is used by correspondence, grounding diagnostics, and body planning.
    """
    d = np.load(parts_npz_path, allow_pickle=True)
    pids = [int(p) for p in d["pids"]]
    pid = int(pid)
    if pid not in pids:
        return None
    verts = d["vertices"]
    W = np.asarray(world_matrix, float)
    tw = lambda V: (W[:3, :3] @ np.asarray(V, float).T).T + W[:3, 3]
    diag = [np.linalg.norm(tw(v).max(0) - tw(v).min(0)) for v in verts]
    body = pids[int(np.argmax(diag))]
    Vw = tw(verts[pids.index(pid)])
    e = np.sort(Vw.max(0) - Vw.min(0))
    return _finish_feature(d, pids, verts, tw, body, pid, Vw, e, family)


def _finish_feature(d, pids, verts, tw, body, pid, Vw, e, family):
    """Build a feature directly from the already selected semantic part.

    The feature is the complete annotated part: on a broad carrier such as a door, a heuristic that picked a
    sub-region (the bezel / perimeter) would contaminate correspondence, hand initialization, and molding.
    The semantic resolver selects an authored handle when one exists; otherwise correspondence localizes on the
    complete annotated carrier. Local geometry is derived around that selected contact, not guessed globally here.
    """
    c = Vw.mean(0); _, _, Vt = np.linalg.svd(Vw - c, full_matrices=False); axis = Vt[0] / np.linalg.norm(Vt[0])
    radial = (Vw - c) - np.outer((Vw - c) @ axis, axis)
    feat = {"verts": Vw, "faces": np.asarray(d["faces"][pids.index(pid)]),
            "center": c, "axis": axis,
            "radius": float(np.median(np.linalg.norm(radial, axis=1))),
            "extent": e, "pid": int(pid), "family": family}
    return feat


def sample_surface(verts, faces, n=20000, seed=0):
    """`n` points spread uniformly over a mesh's AREA (not over its vertices).

    Vertex clouds inherit the tessellation: an artist-modelled handle is a few extruded rings,
    so its vertices cluster in bands with metres of nothing between them, and any statistic
    computed on them describes the modelling, not the shape.
    """
    V = np.asarray(verts, float)
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    if len(F) == 0:
        return V
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    tot = area.sum()
    if not np.isfinite(tot) or tot <= 0:
        return V
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), size=int(n), p=area / tot)
    u, v = rng.random((2, int(n), 1))
    flip = (u + v > 1).ravel()
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return A[idx] + u * (B[idx] - A[idx]) + v * (C[idx] - A[idx])


def local_contact_frame(points, center, radius=0.10, faces=None, support=None):
    """Principal direction of the object surface AROUND a contact point, with its anisotropy.

    What a hand must line up with is the local elongation of the geometry it is closing on, and that is
    measurable for ANY shape. A rail gives a strongly anisotropic patch (align fully), a door plate a moderately
    anisotropic one (align to its long edge), a round knob an isotropic one (nothing to align to, so the
    demonstrated orientation is kept). No primitive family appears anywhere in the rule.

    Measured on SURFACE samples when `faces` are supplied: raw vertices inherit the tessellation. A rail modelled as
    a few rings of vertices gives a ball around its centre that catches one ring (a disc whose principal direction is
    a diameter, across the rail rather than along it), and a small radius catches nothing, so the weight would not
    be monotonic in the radius. Area-uniform surface samples do not depend on the tessellation.

    `support` optionally restricts the samples to the graspable slice of the part (a vertex
    subset), which cannot be passed as `points` when faces are needed because the face
    indices do not address a subset.

    Returns (axis, anisotropy in [0,1]); anisotropy is (l1-l2)/l1 of the local scatter, i.e.
    how much better the first principal direction explains the patch than the second.
    """
    P = np.asarray(points, float)
    c = np.asarray(center, float)
    if faces is not None and len(np.asarray(faces).reshape(-1, 3)):
        P = sample_surface(P, faces)
        if support is not None and len(support):
            S = np.asarray(support, float)
            if len(S) >= 3:
                # The graspable slice is used as a REGION (the tube it spans), not as a point set to measure
                # distance to: its vertices are as coarsely tessellated as the mesh they come from, so a proximity
                # test against them would keep a few thin discs whose principal direction is a diameter ACROSS the
                # rail. The tube is dense whatever the vertices do.
                u = np.linalg.svd(S - S.mean(0), full_matrices=False)[2][0]
                o = S.mean(0)
                sa = (S - o) @ u
                sr = np.linalg.norm((S - o) - np.outer(sa, u), axis=1)
                pa = (P - o) @ u
                pr = np.linalg.norm((P - o) - np.outer(pa, u), axis=1)
                keep = (pa >= sa.min()) & (pa <= sa.max()) & (pr <= sr.max() * 1.05 + 1e-4)
                if keep.sum() >= 32:
                    P = P[keep]
    near = P[np.linalg.norm(P - c, axis=1) <= float(radius)]
    if len(near) < 8:
        near = P
    if len(near) < 3:
        return np.array([0.0, 0.0, 1.0]), 0.0
    X = near - near.mean(0)
    lam = np.linalg.svd(X, compute_uv=False) ** 2
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    ax = Vt[0] / (np.linalg.norm(Vt[0]) + 1e-9)
    aniso = float((lam[0] - lam[1]) / (lam[0] + 1e-12)) if len(lam) > 1 else 0.0
    return ax, float(np.clip(aniso, 0.0, 1.0))


def _slerp_rotation(R_delta, w):
    """Scale a rotation toward identity by w in [0,1] (axis-angle interpolation)."""
    from scipy.spatial.transform import Rotation as _R
    rv = _R.from_matrix(R_delta).as_rotvec()
    return _R.from_rotvec(rv * float(np.clip(w, 0.0, 1.0))).as_matrix()


def place_on_axis(grasp, hand_frame_rel, center, axis, gravity, approach,
                  offset=0.0, hand_diag=0.19, device="cpu", snap_axis=True,
                  local_points=None, local_faces=None, local_support=None,
                  align_weight=1.0, hand_bone_reference_m=None):
    """Place the template grasp with the grip AXIS from the target part and the ROLL from the demo: apply the full demo
    orientation, then snap the grasp's primitive axis onto `axis` by the MINIMAL rotation (preserving the
    demonstrated roll). `offset` pushes the seed outward along -approach to clear the object slab. For
    non-cylinder primitives (sphere/box) only the center is placed (no axis snap). Returns (world_hand_verts,
    placement)."""
    import torch
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    with torch.no_grad():
        V, J = K.mano_forward(grasp["params"], device)
    Vn = V.cpu().numpy(); Jn = J.cpu().numpy()
    B_can, _ = mano_anatomical_frame(Jn)
    R = facing_frame(gravity, approach) @ np.asarray(hand_frame_rel, float) @ B_can.T
    U, _, Vt = np.linalg.svd(R); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    fam = (grasp["prims"][0].get("type", "") if grasp["prims"] else "")
    # `snap_axis` applies a per-family rule: the primitive axis is aligned to the part axis. With snap_axis=False the
    # grasp is resized to the local feature and PG.fit_assembly_pose settles the pose, with the primitive free to grow
    # inside its config-space bounds (works for box/plate too).
    a_can = np.asarray(grasp["prims"][0].get("axis", [0, 0, 1.]), float) if grasp["prims"] \
        else np.array([0, 0, 1.0])
    a_can /= np.linalg.norm(a_can) + 1e-9
    if snap_axis and fam in ("cylinder", "cone"):
        # per-family rule: align the primitive axis to the part axis
        a_now = R @ a_can; ha = np.asarray(axis, float); ha = ha if a_now @ ha >= 0 else -ha
        R = _rot_between(a_now, ha) @ R
    elif local_points is not None:
        # GENERAL alignment: line the grasp's grip axis up with the local elongation of the surface it is closing on,
        # by an amount equal to how elongated that surface is. Isotropic geometry (a knob) leaves the demonstrated
        # orientation untouched, so there is no family switch and no shape the rule cannot express.
        la, aniso = local_contact_frame(local_points, center, faces=local_faces,
                                        support=local_support)
        a_now = R @ a_can
        la = la if a_now @ la >= 0 else -la
        R = _slerp_rotation(_rot_between(a_now, la), aniso * float(align_weight)) @ R
    if hand_bone_reference_m is not None:
        from fulldexart.grasp_synthesis.grasp_episode import mano_bone_length_sum
        reference = float(hand_bone_reference_m)
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError('Hand bone reference must be finite and positive')
        s = reference / mano_bone_length_sum(grasp['params'], device)
    else:
        s = float(hand_diag) / (np.linalg.norm(Vn.max(0) - Vn.min(0)) + 1e-9)
    pc = np.asarray(grasp["prims"][0].get("center", [0, 0, 0]), float) if grasp["prims"] else np.zeros(3)
    ap = np.asarray(approach, float); ap = ap / (np.linalg.norm(ap) + 1e-9)
    t = np.asarray(center, float) - s * (R @ pc) - float(offset) * ap
    Vw = ((s * (R @ Vn.T)).T + t).astype(np.float32)
    return Vw, {"scale": s, "R": R, "t": t, "family": fam}


def penetration_depth(seed_verts, local_mesh, near=0.06):
    """Max depth (m) the hand pokes into the object.

    Uses a NEAR-SURFACE BEHIND-NORMAL test, not `trimesh.signed_distance`: the local crop is OPEN (feature removed,
    crop boundaries cut), so a winding-number sign is meaningless there. A vertex counts as penetrating only when it
    lies within `near` of the surface AND behind its nearest face's outward normal; points in free space beyond the
    crop are ignored.
    """
    import trimesh
    V = np.asarray(seed_verts, float)
    if len(local_mesh.faces) == 0:
        # nothing of the object but the feature near the placement (an opened door / lid swung clear of the body):
        # no slab to poke into
        return 0.0
    cp, dist, tri = trimesh.proximity.closest_point(local_mesh, V)
    nrm = np.asarray(local_mesh.face_normals)[np.asarray(tri)]
    depth = -((V - cp) * nrm).sum(1)                     # >0 = behind the surface
    depth = np.where(np.asarray(dist) < float(near), depth, 0.0)
    return float(np.clip(depth, 0.0, None).max()) if len(depth) else 0.0


def self_calibrated_offset(grasp, hand_frame_rel, center, axis, gravity, approach,
                           object_v, object_f, feature_verts, margin=0.005, device="cpu",
                           feature=None, max_frac=0.5, hand_bone_reference_m=None):
    """The standoff offset that clears the object SLAB: general and part-precise. Measure the seed's penetration into
    the object with the FITTED FEATURE PART removed (the handle/knob the grasp is meant to sit ON). Finger overshoot
    into the feature (which the molder resolves) is then not counted, only palm/hand into the surrounding slab is,
    so a deep wrap gets about its palm depth and a shallow precision grip gets about 0, on any object, with no
    per-case tuning.

    A feature flagged `refined` already has its centre moved onto the OUTERMOST graspable
    slice, which places the grasp outside the door; a further standoff would displace the
    hand off the object, so only `margin` is added.

    `max_frac` caps the offset at a fraction of the hand's own depth on an unrefined feature,
    so a bad slab measurement cannot push the hand off the part it is meant to grasp.
    """
    if feature is not None and feature.get("refined"):
        return float(margin)
    slab = local_object_mesh(object_v, object_f, center, exclude_points=feature_verts)
    seed0, _ = place_on_axis(grasp, hand_frame_rel, center, axis, gravity, approach,
                             offset=0.0, device=device, hand_bone_reference_m=hand_bone_reference_m)
    off = penetration_depth(seed0, slab) + float(margin)
    ap = np.asarray(approach, float); ap /= np.linalg.norm(ap) + 1e-9
    depth = float(np.ptp(np.asarray(seed0, float) @ ap))          # hand extent along approach
    return float(min(off, max_frac * depth))


def local_object_mesh(object_v, object_f, center, half=(0.25, 0.18, 0.25),
                      exclude_points=None, exclude_tol=0.006):
    """Crop the object to a box around a feature -> small trimesh for fast proximity. `exclude_
    points` (the fitted feature part's verts) drops object verts within `exclude_tol` of them, so
    the remaining mesh is the surrounding SLAB only (the feature the grasp sits on is removed)."""
    import trimesh
    object_v = np.asarray(object_v, float); object_f = np.asarray(object_f)
    keep = (np.abs(object_v - np.asarray(center, float)) < np.asarray(half, float)).all(1)
    if exclude_points is not None and len(exclude_points):
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(np.asarray(exclude_points, float)).query(object_v)
        keep = keep & (dd > float(exclude_tol))                  # drop the feature part
    keepf = keep[object_f].all(1)
    vid = np.where(keep)[0]; remap = -np.ones(len(object_v), int); remap[vid] = np.arange(len(vid))
    return trimesh.Trimesh(object_v[vid], remap[object_f[keepf]], process=False)


def grasp_quality(res, object_v, object_f, feat=None, band=0.008, device="cpu",
                  whole_object_collision=None, collision_allowance_m=0.005):
    """Final-grasp quality measured AGAINST THE OBJECT (not against the seed). The molder's
    `normal_cos_mean` only measures how little the hand changed from seed to mold, so it rewards not
    adapting (a floating grasp scores ~1.0; a grasp that wraps onto the bar scores low). The measures below
    ask: is the annotated contact ON the surface, opposing it, without jamming the slab?

      contact_frac  fraction of the grasp's annotated contact verts within `band` of the object
      opp_normal    mean of -cos(hand normal, object normal) at those contacts (1 = opposed = good)
      slab_pen      max penetration into the object with the grasped feature removed (true jam)
      axis_err_deg  molded primitive axis vs the fitted feature axis (primitive-on-part alignment)
    """
    import torch
    import trimesh
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    with torch.no_grad():
        V_tensor, _ = K.mano_forward(res["mano_world"], device)
        V0, _ = K.mano_forward(res["placed_params"], device)
    V = V_tensor.cpu().numpy()
    V0 = V0.cpu().numpy()
    # MESH INTEGRITY: check the hand is still a hand before using any contact number.
    # `contact_frac` and `opp_normal` are computed over vertex positions, so a mesh whose skinning has been torn
    # apart by an over-driven solver can score well when its scattered vertices land near the surface.
    # The edge-length ratio against the PLACED hand detects this and is scale-free.
    faces = K.mano_faces(res["mano_world"], device)
    e_now = np.linalg.norm(V[faces[:, 0]] - V[faces[:, 1]], axis=1)
    e_ref = np.linalg.norm(V0[faces[:, 0]] - V0[faces[:, 1]], axis=1)
    stretch = e_now / np.maximum(e_ref, 1e-9)
    out_integrity = {"edge_stretch_max": float(stretch.max()),
                     "edge_stretch_p99": float(np.percentile(stretch, 99)),
                     "mesh_ok": bool(np.percentile(stretch, 99) < 2.0 and stretch.max() < 5.0)}

    mesh = trimesh.Trimesh(np.asarray(object_v, float), np.asarray(object_f), process=False)
    pins = res.get("pins") or list(range(len(V)))
    P = V[np.asarray(pins, int)]
    closest, dist, tri = trimesh.proximity.closest_point(mesh, P)
    on = dist < band
    out = {"contact_frac": float(on.mean()), "n_contact_on": int(on.sum()),
           **out_integrity}
    if whole_object_collision is not None:
        # Report only occupancy deeper than the intentional contact allowance.
        # A signed full-object field is essential here: proximity to a local/open
        # surface cannot tell which side of an appliance wall the hand occupies.
        collision = whole_object_collision.to(device).report(
            V_tensor, margin=-float(collision_allowance_m))
        collision["contact_allowance_mm"] = 1000.0 * float(collision_allowance_m)
        collision["deep_collision_fraction"] = (
            float(collision["colliding_vertices"]) / max(len(V), 1))
        collision["max_residual_penetration_mm"] = float(
            collision.pop("max_penetration_mm"))
        collision["mean_residual_penetration_mm"] = float(
            collision.pop("mean_penetration_mm"))
        out["object_collision"] = collision
    if on.any():
        hand = trimesh.Trimesh(V, faces, process=False)
        hn = np.asarray(hand.vertex_normals)[np.asarray(pins, int)][on]
        onrm = np.asarray(mesh.face_normals)[np.asarray(tri)[on]]
        out["opp_normal"] = float(np.mean(-(hn * onrm).sum(-1)))
    else:
        out["opp_normal"] = 0.0
    if feat is not None:
        slab = local_object_mesh(object_v, object_f, feat["center"], exclude_points=feat["verts"])
        out["slab_pen"] = penetration_depth(V, slab)
        try:
            s, Rl, t = res["similarity"]; Rw = np.asarray(Rl, float)
            pax = Rw @ np.asarray(res["prims_sized"][0].get("axis", [0, 0, 1.0]), float)
            pax /= np.linalg.norm(pax) + 1e-9
            fax = np.asarray(feat["axis"], float) / (np.linalg.norm(feat["axis"]) + 1e-9)
            out["axis_err_deg"] = float(np.degrees(np.arccos(np.clip(abs(pax @ fax), -1, 1))))
            pc = s * (Rw @ np.asarray(res["prims_sized"][0].get("center", [0, 0, 0]), float)) + np.asarray(t, float)
            out["center_err"] = float(np.linalg.norm(pc - np.asarray(feat["center"], float)))
        except Exception:
            pass
    return out
