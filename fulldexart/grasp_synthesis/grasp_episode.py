"""Grounded grasp: an annotated grasp template on a real object, through a coupled primitive / config-space hand fit.

An interaction category's annotated episodes (list_episodes) and the grasp templates (load_grasp) are read here. Grounding
(ground_grasp) places the template on the caller's seed hand, sizes the primitive to the object geometry inside the
template's annotated range while the fingers re-grip (contact.solve_config_state), and deforms the resized primitive onto
the real surface, the contacts following it with the wrist fixed (contact.solve_molded_proxy). The seed hand comes as
world vertices and the object as a world triangle mesh; write_grounded_artifacts writes the result with its viewer GLBs.
"""
import json
from pathlib import Path

import numpy as np

from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG
from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf as psdf
from fulldexart.grasp_synthesis.grasp_taxonomy import oppositions as OPPX
from fulldexart.grasp_synthesis.grasp_taxonomy import paths as _paths
from fulldexart.representation import schemas, templates

GRASP_ROOT = Path(_paths.GRASP_ROOT)
INT_ROOT = Path(_paths.INT_ROOT)


# ------------------------------------------------------------------ loading

def load_grasp(name):
    """Grasp template `name` (a folder under GRASP_ROOT) in the layout the grasp synthesis reads: folder, meta, params,
    prims, config_space, virtual_fingers, vf_primitive, forbidden_faces, oppositions, contact_groups
    (representation.templates.load_template)."""
    return templates.load_template(name, GRASP_ROOT)


def list_episodes(category):
    """The interaction schemas of one object category (or category group) file; [] when there is none."""
    return schemas.load_schemas(category, INT_ROOT) if (INT_ROOT / f"{category}.json").exists() else []


def pins_from_contact_groups(contact_groups):
    """Explicit contact vertices painted on the grasp template.

    Virtual-finger regions describe which anatomical parts participate in a
    grasp; they are not hard point constraints.  The template's optional contact
    anchors are exactly the vertices of its painted contact triangles, so the
    grounding pipeline uses the same set when transporting material contact.
    """
    return [int(index) for index in K.contact_group_vertices(contact_groups)]


# ------------------------------------------------------------------ grounding (steps 4-6)

def _forbidden_world_points(prim, forbidden_faces):
    """Centroids of the primitive's FORBIDDEN faces (annotator excluded regions) in the
    primitive's current frame — passed to the solvers as points the fingers must not
    contact. Uses the template face order so the indices map to the right faces."""
    if not forbidden_faces:
        return None
    m = PG.studio_primitive_mesh({k: (np.asarray(v).tolist() if hasattr(v, "tolist") else v)
                                  for k, v in prim.items()})
    idx = np.asarray([f for f in forbidden_faces if 0 <= int(f) < len(m.faces)], int)
    if not len(idx):
        return None
    return np.asarray(m.triangles_center, float)[idx]


def _contact_metrics(params, target_v, target_f, anchor_ref_prims, device="cpu"):
    import torch
    with torch.no_grad():
        V, _ = K.mano_forward(params, device)
        tris, tn = psdf.mesh_tris(target_v, target_f, device)
        _, _, d = psdf.nearest_surface_mesh(V, tris, tn)
        contact = (d.abs() < 0.01)
        return {"max_penetration": float(torch.clamp(-d, min=0).max()),
                "n_contact": int(contact.sum()),
                "min_gap": float(d.min())}


# How far the hand may sink into the geometry it is grasping.
#
# This is the allowance used *inside the grasp solve*, whose job is to establish
# contact; it is looser than the value the reporting gate uses. A tight allowance
# fights the contact objective and pushes the hand off the surface. What it has
# to prevent is gross burial - fingers closing straight through the handle into
# the door behind it - not incidental surface contact.
GRASP_CONTACT_ALLOWANCE_M = 0.005


def _apply_sim_like(points, s, R, t):
    """`PG.apply_sim` that preserves torch tensors.

    The clearance grid is sampled by mapping query points back into the frame it was
    built in. `PG.apply_sim` casts through numpy, which both breaks the dtype the
    sampler expects and severs the gradient the contact solvers optimise through.
    """
    import torch

    if torch.is_tensor(points):
        rotation = torch.as_tensor(np.asarray(R), dtype=points.dtype,
                                   device=points.device)
        shift = torch.as_tensor(np.asarray(t), dtype=points.dtype,
                                device=points.device)
        return float(s) * (points @ rotation.T) + shift
    return PG.apply_sim(points, s, R, t)


# MANO's 16-joint kinematic tree: wrist, then three joints per finger.
_MANO_PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14)


def mano_bone_length_sum(params, device="cpu"):
    """Total skeletal length of a MANO hand, in metres.

    A size measure that does not move with the grasp: bone lengths are rigid, while
    any bounding box shrinks as the fingers close, so a closed grip and an open wrap
    of the *same* hand differ by nearly a factor of two in extent. Extent cannot distinguish a smaller hand from a
    tighter one.
    """
    _vertices, joints = K.mano_forward(params, device)
    joints = np.asarray(joints.detach().cpu(), float)
    return float(sum(np.linalg.norm(joints[i] - joints[_MANO_PARENTS[i]])
                     for i in range(1, 16)))


def _reflect_points_about_plane(points, point, normal):
    points = np.asarray(points, np.float64)
    point = np.asarray(point, np.float64).reshape(3)
    normal = np.asarray(normal, np.float64).reshape(3)
    normal /= np.linalg.norm(normal) + 1e-12
    return points - 2.0 * ((points - point) @ normal)[:, None] * normal[None]


def _right_params_to_left_world(params, plane_point, plane_normal, pins,
                                device="cpu"):
    """Make a genuine MANO-left hand at the reflected right-hand surface.

    MANO's two templates share vertex semantics but are not exact numerical
    mirrors.  The joint rotations are mirrored analytically, the remaining
    proper rigid transform is fit by indexed Kabsch, and the annotated contact
    patch is anchored exactly.  No object/category direction is assumed: the reflection
    plane comes from the fitted hand's own knuckle axis and contact.
    """
    import torch
    from scipy.spatial.transform import Rotation

    right = dict(params)
    right["is_rhand"] = True
    with torch.no_grad():
        right_vertices, _ = K.mano_forward(right, device)
    target = _reflect_points_about_plane(
        right_vertices.detach().cpu().numpy(), plane_point, plane_normal)

    hand_pose = np.asarray(params["hand_pose"], np.float32).reshape(-1, 3).copy()
    hand_pose[:, 1:] *= -1.0
    left = {
        "betas": np.asarray(params["betas"], np.float32),
        "global_orient": np.zeros(3, np.float32),
        "hand_pose": hand_pose.reshape(-1),
        "transl": np.zeros(3, np.float32),
        "scale": float(params["scale"]),
        "is_rhand": False,
    }
    with torch.no_grad():
        source, _ = K.mano_forward(left, device)
    source = source.detach().cpu().numpy().astype(np.float64)
    source_mean, target_mean = source.mean(0), target.mean(0)
    u, _singular, vt = np.linalg.svd(
        (source - source_mean).T @ (target - target_mean))
    row_rotation = u @ vt
    if np.linalg.det(row_rotation) < 0.0:
        u[:, -1] *= -1.0
        row_rotation = u @ vt
    left["global_orient"] = Rotation.from_matrix(
        row_rotation.T).as_rotvec().astype(np.float32)
    with torch.no_grad():
        rotated, _ = K.mano_forward(left, device)
    rotated = rotated.detach().cpu().numpy().astype(np.float64)
    anchor = np.asarray(pins, np.int64)
    if not len(anchor):
        anchor = np.arange(len(rotated), dtype=np.int64)
    left["transl"] = (target[anchor].mean(0) - rotated[anchor].mean(0)).astype(
        np.float32)
    with torch.no_grad():
        fitted, _ = K.mano_forward(left, device)
    error = np.linalg.norm(fitted.detach().cpu().numpy() - target, axis=-1)
    return left, {
        "surface_rms_mm": float(1000.0 * np.sqrt(np.mean(error ** 2))),
        "surface_max_mm": float(1000.0 * error.max()),
        "contact_anchor_error_mm": float(1000.0 * np.linalg.norm(
            fitted.detach().cpu().numpy()[anchor].mean(0)
            - target[anchor].mean(0))),
    }


def retarget_grounded_result_hand(result, side, contact_world_zup, device="cpu"):
    """Convert a completed right taxonomy fit into its requested anatomical hand."""
    side = str(side).lower()
    if side not in ("left", "right"):
        raise ValueError(f"unsupported grasp side {side!r}")
    result["hand_side"] = side
    if side == "right":
        result["mano_world"]["is_rhand"] = True
        return result

    import torch

    original_world = dict(result["mano_world"])
    original_world["is_rhand"] = True
    with torch.no_grad():
        _vertices, joints = K.mano_forward(original_world, device)
    joints = joints.detach().cpu().numpy()
    plane_normal = joints[7] - joints[1]
    plane_normal /= np.linalg.norm(plane_normal) + 1e-12
    plane_point = np.asarray(contact_world_zup, np.float64).reshape(3)
    pins = result.get("pins") or []

    similarity_scale, rotation_list, translation = result["similarity"]
    rotation = np.asarray(rotation_list, np.float64)
    init_right = PG.transform_params(
        result["placed_params"], similarity_scale, rotation, translation, device)
    stage2_right = PG.transform_params(
        result["sized_params"], similarity_scale, rotation, translation, device)
    left_final, report = _right_params_to_left_world(
        original_world, plane_point, plane_normal, pins, device)
    left_init, _ = _right_params_to_left_world(
        init_right, plane_point, plane_normal, pins, device)
    left_stage2, _ = _right_params_to_left_world(
        stage2_right, plane_point, plane_normal, pins, device)
    result["mano_world"] = left_final
    result["viewer_init_world"] = left_init
    result["viewer_stage2_world"] = left_stage2
    result["handedness_retarget"] = {
        "kind": "contact_anchored_mano_right_to_left_reflection_v1",
        "source_side": "right",
        "target_side": "left",
        "plane_point_world_zup": plane_point.tolist(),
        "plane_normal_world_zup": plane_normal.tolist(),
        **report,
    }
    abc = result.get("abc_hand")
    if abc is not None:
        result["abc_hand"] = (
            _reflect_points_about_plane(abc[0], plane_point, plane_normal).astype(
                np.float32),
            K.mano_faces(left_final, device))
    with torch.no_grad():
        _vertices, left_joints = K.mano_forward(left_final, device)
    result["wrist_world"] = left_joints[0].detach().cpu().numpy().tolist()
    return result


def write_grounded_artifacts(result, grasp_template, out_dir, device="cpu"):
    """Write the side-correct MANO artifact, its record and the viewer GLBs of every grasp stage."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = result["mano_world"]
    is_rhand = bool(params.get("is_rhand", result.get("hand_side", "right") == "right"))
    with torch.no_grad():
        _vertices, joints = K.mano_forward(params, device)
    joints_world = joints.detach().cpu().numpy().astype(np.float32)
    wrist_world = joints_world[0]
    palm_forward_world = joints_world[4] - joints_world[0]
    palm_forward_world /= np.linalg.norm(palm_forward_world) + 1e-12
    across_knuckles_world = joints_world[7] - joints_world[1]
    across_knuckles_world /= np.linalg.norm(across_knuckles_world) + 1e-12
    serial_params = {key: value for key, value in params.items()
                     if key != "is_rhand"}
    np.savez(
        out_dir / "mano_world.npz", is_rhand=is_rhand, flat_hand_mean=True,
        model="MANO_RIGHT" if is_rhand else "MANO_LEFT",
        convention="world = scale*MANO(beta,go,pose)+transl",
        grasp_template=grasp_template, wrist_world=wrist_world,
        mano_joints_world=joints_world,
        palm_forward_world_zup=palm_forward_world,
        across_knuckles_world_zup=across_knuckles_world,
        **serial_params)
    result["wrist_world"] = wrist_world.tolist()
    json.dump({
        "grasp_template": grasp_template,
        "hand_side": "right" if is_rhand else "left",
        "size_info": result.get("size_info"),
        "metrics": result.get("metrics"),
        "similarity_scale": result["similarity"][0],
        "n_pins": len(result.get("pins") or []),
        "handedness_retarget": result.get("handedness_retarget"),
    }, open(out_dir / "grounded_grasp.json", "w", encoding="utf-8"), indent=2, default=float)
    voi_v, voi_f = result["voi"][:2]
    exporters = (
        ("grounded_glb", export_grounded_glb, "grounded_grasp.glb", (voi_v, voi_f)),
        ("grounded_context_glb", export_grounded_context_glb,
         "grounded_grasp_context.glb", (voi_v, voi_f)),
        ("grounded_init_glb", export_grounded_init_glb,
         "grounded_grasp_init.glb", ()),
        ("grounded_stage2_glb", export_grounded_stage2_glb,
         "grounded_grasp_stage2.glb", (voi_v, voi_f)),
    )
    for key, exporter, filename, extra in exporters:
        try:
            result[key] = exporter(result, *extra, out_dir / filename, device)
        except Exception as exc:
            result[f"{key}_error"] = str(exc)
    return result


def _seat_anchor_canonical(params, prim, device):
    """The canonical point held fixed when the placement's scale is replaced.

    Not the wrist: rescaling about the wrist swings the fingertips through an arc
    proportional to the hand's length and lifts them off the handle. What has to stay put is
    where the hand meets the object, so the anchor is the centroid of the annotated
    contact patch -- the vertices already touching the primitive -- and the hand
    scales around its own contact.
    """
    import torch

    vertices, _ = K.mano_forward(params, device)
    with torch.no_grad():
        distance = psdf.sdf(vertices, prim, device).abs()
        touching = (distance < 0.02 * float(params.get("scale", 1.0))).cpu().numpy()
    points = np.asarray(vertices.detach().cpu(), float)
    if touching.any():
        return points[touching].mean(0)
    return points[list(K.TIP_VIDS.values())].mean(0)


SCENE_CROP_M = 0.35     # the whole-object barrier covers the faces within this distance of the grasped part (m)
VOI_PAD_FRAC = 0.1      # padding of the local volume around the contacts: this fraction of its extent ...
VOI_MIN_PAD = 0.01      # ... and at least this much (canonical units)


def ground_grasp(grasp, world_hand_verts, object_world_verts, object_world_faces, *, reshape_iters, mold_iters,
                 device="cpu", whole_object_collision=None, hand_bone_reference_m=None, viewer_object_world=None,
                 viewer_object_scene=None, seating_context=None, seating_reference_contact=None):
    """Place and jointly fit `grasp` onto the real object. -> dict with the final world MANO params (`mano_world`),
    the hand and primitives of every step (placed, fitted, resized, molded) with their contact metrics, the local object
    geometry and the placement similarity.

    The config-space solve runs in the grasp's CANONICAL frame (where eps / bands / learning rates / dim_ranges are all
    tuned): the real object is pulled into canonical via the inverse of the placement similarity, solved, and only the
    final hand is pushed back out to world. This keeps the solvers scale-consistent regardless of the real object's
    metric size. `object_world_verts` / `object_world_faces`: the grasped semantic part. `whole_object_collision`: the
    whole object as a collision barrier of the molding. `hand_bone_reference_m`: the body's hand bone length, which sets
    the placement's scale."""
    from fulldexart.grasp_synthesis.grasp_execution_policy import require_prehensile_fitting
    require_prehensile_fitting(grasp)
    import torch
    params = grasp["params"]                       # annotated, canonical frame
    prims = grasp["prims"]
    if not prims:
        raise ValueError("grasp has no primitives")
    dim_ranges = (grasp.get("config_space", {}) or {}).get("dim_ranges")

    # placement similarity canonical->world (the palms' orientation and scale, fingertips on fingertips), and its inverse
    s, R, t = PG.similarity_from_seat(params, world_hand_verts, device=device)
    # The placement's scale comes from a Procrustes fit onto the SEED hand, which is a
    # per-episode reconstruction, not a measurement. Carrying it would make the grasp's
    # hand as large as that estimate, which varies across episodes relative to the SMPL-X
    # body's own hand and forces the exact-hand step to deform the real hand to reach it.
    # The hand that performs the grasp is the body's, and it is metric, so
    # the mapping is fixed once from bone lengths and only orientation and position
    # are taken from the placement. Hand and primitive are scaled together, so the grasp
    # itself is untouched: the config-space resize absorbs the feature size.
    scale_info = {"seat_scale": float(s), "source": "seat_palm_procrustes"}
    if hand_bone_reference_m:
        annotated = mano_bone_length_sum(params, device)
        if annotated > 1e-9:
            anchor = _seat_anchor_canonical(params, prims[0], device)
            anchor_world = _apply_sim_like(anchor[None], s, R, t)[0]
            s = float(hand_bone_reference_m) / float(annotated)
            t = anchor_world - s * (R @ anchor)
            scale_info.update(
                source="hand_bone_reference", annotated_bone_sum_m=annotated,
                reference_bone_sum_m=float(hand_bone_reference_m),
                scale=float(s),
                seat_scale_error=float(s / scale_info["seat_scale"]))
    if seating_context is not None:
        from fulldexart.scene.articulation_seating import slide_along_part
        placed = PG.transform_params(params, s, R, t, device)
        with torch.no_grad():
            pv, _ = K.mano_forward(placed, device)
        whole_v, whole_f = (viewer_object_world if viewer_object_world is not None
                            else (object_world_verts, object_world_faces))
        cf = [f for group in grasp.get('contact_groups', []) for f in group.get('faces', [])]
        if cf:
            faces = K.mano_faces(placed, device)
            vertices = pv.detach().cpu().numpy()
            anchor = vertices[np.unique(np.asarray(faces)[cf])].mean(0)
            if seating_reference_contact is not None:
                anchor = np.asarray(seating_reference_contact, float)
            shift = slide_along_part(vertices, faces, cf, object_vertices=whole_v, object_faces=whole_f,
                                     reference_contact=anchor, **seating_context)
            if shift is not None:
                t = t + shift
    obj_canon = PG.inverse_sim(np.asarray(object_world_verts, float), s, R, t)

    # The rest of the object -- door panel, appliance body, neighbouring parts -- is a
    # barrier for the whole hand, not evidence for the fit. It is solved in canonical
    # like everything else, and cropped to the interaction so the per-step closest-point
    # cost stays bounded.
    # The grasp is optimised against the molded proxy, which is a fitted primitive
    # deformed towards the surface and can be coarser than a thin handle, so a hand that
    # grips the proxy correctly can close through the real handle. The true geometry
    # is therefore a barrier in its own right, with a contact allowance so the surface
    # can still be reached.
    barrier, burial_margin = None, 0.0
    if whole_object_collision is not None:
        barrier = whole_object_collision.transformed(
            lambda points: PG.inverse_sim(np.asarray(points, float), s, R, t),
            inverse=lambda points: _apply_sim_like(points, s, R, t),
            scale=1.0 / max(float(s), 1e-9),
        ).cropped(np.asarray(obj_canon, float).mean(0),
                  SCENE_CROP_M / max(float(s), 1e-9)).to(device)
        burial_margin = -GRASP_CONTACT_ALLOWANCE_M / max(float(s), 1e-9)      # the allowance in canonical units

    # -- the local volume around the annotated hand, in canonical
    with torch.no_grad():
        Vh0, _ = K.mano_forward(params, device)
    Vh0np = Vh0.cpu().numpy()

    # Only explicitly painted contact triangles are material pins.  Virtual-finger
    # regions still control which finger DOFs may re-grip; they are not hard point targets.
    pins = pins_from_contact_groups(grasp.get("contact_groups"))
    # Force-closure oppositions ride along into both solvers (their annotated normals are
    # frame-invariant, so they survive the rigid assembly move); build_opposition_term
    # no-ops when a grasp has none annotated. Grounding changes the object twice (size,
    # then real geometry) and each step can trade the closure away without this objective.
    vfs, opps = grasp.get("virtual_fingers"), grasp.get("oppositions")
    cgroups = grasp.get("contact_groups")

    # Seed the VOI cube on the CONTACT region (the mano verts that actually touch the
    # grasp primitives), not the whole hand+arm span, and pad it tightly. This keeps the
    # cube a small local volume around the grasped FEATURE so the primitive is sized to
    # the handle/knob rather than the surrounding panel. Falls back to the full hand when
    # the grasp annotated no contacts. Combined with the triangle-clipping in extract_voi,
    # this gives a feature-local VOI. The padding is in CANONICAL units: too small a pad gives
    # a cube that contains only the flat panel behind the handle, so the "cylinder" is fitted
    # to a plate; too large a pad gives a cube dominated by the door panel, and the coverage
    # gate rejects the fit. The seed hand sits a few cm behind the handle surface, so a box
    # centred on its contacts has to be able to reach the feature the fingers are near.
    box_seed = Vh0np[np.asarray(pins, int)] if len(pins) else Vh0np
    object_faces = np.asarray(object_world_faces, np.int64)
    voi_v, voi_f, voi_pts = PG.extract_voi(obj_canon, object_faces, box_seed,
                                           pad_frac=VOI_PAD_FRAC, min_pad=VOI_MIN_PAD,
                                           prim=prims[0], dim_ranges=dim_ranges)
    # The caller supplies the selected semantic part. Its mesh may contain several
    # disconnected shells (bar, end caps, mounts), so topology alone must not drop
    # valid orientation or molding evidence.
    orientation_v = np.asarray(obj_canon, np.float32)
    orientation_f = np.asarray(object_faces, np.int64)

    forbidden_faces = grasp.get("forbidden_faces") or []

    if not len(voi_f):
        raise ValueError("empty VOI: the seated grasp does not overlap the object "
                         "geometry — check the placement's seed hand")

    # -- fit the primitive to the local geometry (the primitive family's robust fit: cylinder / disk / sphere / box /
    #    cone / plane, coverage-gated so a bad fit never does worse than the placement), then RIGIDLY move the whole
    #    hand+primitive assembly onto the fitted pose, preserving the grasp, and re-grip the fingers for the size
    #    change; the secondary primitives ride the rigid move and act as static holds / barriers in the re-grip;
    #    forbidden zones repel the fingers.
    R_a, t_rot, size_updates, size_info = PG.fit_assembly_pose(
        prims[0], voi_v, voi_f, dim_ranges=dim_ranges,
        forbidden_faces=forbidden_faces, device=device,
        orientation_verts=orientation_v, orientation_faces=orientation_f)
    params_rot = PG.transform_params(params, 1.0, R_a, t_rot, device)   # move the whole assembly rigidly
    prim_rot = PG.transform_primitive(prims[0], 1.0, R_a, t_rot)
    prims_rot_tail = [PG.transform_primitive(p, 1.0, R_a, t_rot) for p in prims[1:]]
    # Use the SAME aggregate config-space protocol as the grasp annotation UI.
    # The primitive dimensions and hand are one state: contacts are remapped from
    # prim_rot to the resized primitive and all VFs re-grip from params_rot.
    forbid_base_pts = _forbidden_world_points(prim_rot, forbidden_faces)
    step5, prims_sized, config_info = K.solve_config_state(
        params_rot, [prim_rot] + prims_rot_tail, dims=size_updates,
        virtual_fingers=vfs, oppositions=opps, contact_groups=cgroups,
        # Grounding enables the template's optional contact-anchor control,
        # using exactly the painted triangle vertices. Virtual-finger regions
        # still select movable DOFs but are never promoted to hard point pins.
        pins=pins, forbidden_points=forbid_base_pts,
        # NO object collision here, deliberately. This step reproduces the annotation
        # interface: `solve_config_state` runs on a primitive floating in free space, which
        # is what makes "resize within the annotated range and the grasp is preserved" a
        # guarantee this pipeline inherits. Feeding it the surrounding geometry solves a
        # different problem: the barrier pushes the hand off the door panel into the bar
        # and away from the annotated grasp at the same size.
        #
        # The object still constrains the result, later, where it belongs: the molding
        # carries the whole object's barrier, the final body IK has collision terms, and
        # the orientation sweep rejects candidates that intersect.
        # The wrist stays pinned, as for a template slider. Re-gripping through
        # config space preserves the grasp across the annotated size range because
        # the fingers absorb the resize; freeing the wrist lets the hand
        # re-approach, so the resize is absorbed by moving the whole hand and the
        # delivered grasp differs from the annotated one.
        #
        # When the fingers cannot absorb it, `info["anchor_rmse"]`
        # reports that, which is the honest answer; silently re-placing the
        # hand is not.
        free_wrist=False, iters=reshape_iters, resolve_iters=60,
        device=device)
    sized = prims_sized[0]
    forbid_pts = _forbidden_world_points(sized, forbidden_faces)

    # The contact map is local. `mold_proxy_to_geometry` clips the whole-part target to the
    # padded fitted-primitive support before building its SDF/Poisson proxy. Collision
    # remains global over the supplied semantic part, so the hand cannot pass through
    # geometry outside that local patch.
    mold_proxy = PG.mold_proxy_to_geometry(
        sized, orientation_v, orientation_f,
        collision_verts=orientation_v, collision_faces=orientation_f,
        device=device)
    molded, hand_mold_info = K.solve_molded_proxy(
        step5, prims_sized, mold_proxy, pins=pins, iters=mold_iters,
        forbidden_points=forbid_pts, virtual_fingers=vfs,
        oppositions=opps, contact_groups=cgroups,
        scene_collision=barrier, scene_margin=burial_margin,
        device=device)
    mold_info = dict(mold_proxy["info"], **hand_mold_info)

    metrics = {
        "placed": _contact_metrics(params, voi_v, voi_f, prims, device),
        "sized": _contact_metrics(step5, voi_v, voi_f, prims_sized, device),
        "final": _contact_metrics(molded, voi_v, voi_f, prims_sized, device),
        "n_pins": len(pins),
        "n_oppositions": len(OPPX.normalize(opps, len(vfs or []))),
    }
    with torch.no_grad():                          # normal preservation, placed -> molded
        faces_h = K._hand_faces(device)
        Vp, _ = K.mano_forward(params, device)
        Vm, _ = K.mano_forward(molded, device)
        d0 = torch.stack([psdf.sdf(Vp, p, device) for p in prims], 0).min(0).values
        anchor = torch.where(d0 < 2.0 * 0.006)[0]
        if len(anchor):
            cos = (K._vertex_normals(Vp, faces_h)[anchor]
                   * K._vertex_normals(Vm, faces_h)[anchor]).sum(-1)
            span = float((Vp.max(0).values - Vp.min(0).values).norm())
            metrics["normal_cos_mean"] = float(cos.mean())
            metrics["normal_cos_min"] = float(cos.min())
            metrics["contact_drift_pct"] = float(
                (Vm[anchor] - Vp[anchor]).norm(dim=-1).mean()
                / max(span, 1e-9) * 100)

    mano_world = PG.transform_params(molded, s, R, t, device)     # final hand -> world
    viewer_world = (viewer_object_world if viewer_object_world is not None else
                    (np.asarray(object_world_verts, np.float32),
                     np.asarray(object_world_faces, np.int64)))
    result = {"mano_world": mano_world, "mano_canon": molded, "placed_params": params,
              "fit_params": params_rot, "fit_primitive": sized,
              "sized_params": step5, "prims": prims, "prims_sized": prims_sized,
              "voi": (voi_v, voi_f), "similarity": (s, R.tolist(), t.tolist()),
              "size_info": size_info, "config_info": config_info,
              "scale_info": scale_info,
              "mold_proxy": mold_proxy, "mold_info": mold_info, "metrics": metrics, "pins": pins,
              "forbidden_faces": forbidden_faces,
              # Optimization sees only the annotation-selected semantic part.  Viewers may show
              # the complete object, supplied separately, so visual context never
              # becomes fitting evidence.
              "object_world": (np.asarray(viewer_world[0], np.float32),
                               np.asarray(viewer_world[1], np.int64)),
              # Authored materials are viewer-only and remain entirely separate
              # from the triangle arrays used by fit/collision optimization.
              "viewer_object_scene": viewer_object_scene,
              "fit_object_world": (np.asarray(object_world_verts, np.float32),
                                   np.asarray(object_world_faces, np.int64)),
              "abc_hand": (np.asarray(world_hand_verts, np.float32),
                           K.mano_faces(params, device)),
              "hand_side": "right"}

    with torch.no_grad():                          # the world wrist joint
        _, Jw = K.mano_forward(mano_world, device)
    result["wrist_world"] = Jw.cpu().numpy().astype(np.float32)[0].tolist()
    return result


# ------------------------------------------------------------------ visualization

def _world_hand_mesh(result, device="cpu"):
    import trimesh
    import torch
    with torch.no_grad():
        Vw, _ = K.mano_forward(result["mano_world"], device)
    Vw = Vw.cpu().numpy()
    hand = trimesh.Trimesh(Vw, K.mano_faces(result["mano_world"], device),
                           process=False)
    vc = np.tile([90, 200, 120, 255], (len(Vw), 1)).astype(np.uint8)
    if result.get("pins"):
        vc[np.asarray(result["pins"], int)] = [235, 140, 60, 255]      # contact region
    hand.visual.vertex_colors = vc
    return hand


def _world_voi_mesh(result, voi_v, voi_f, alpha=230):
    """VOI mesh mapped canonical->world, per-face coloured: RED where the face sits in
    an annotator EXCLUDED (forbidden) zone (these points are NOT used for fitting),
    gray elsewhere — matching the red forbidden regions of the grasp template."""
    import trimesh
    s, Rl, t = result["similarity"]; R = np.asarray(Rl, float)
    voi_world = PG.apply_sim(np.asarray(voi_v, float), s, R, t)
    if not len(voi_f):
        return None
    obj = trimesh.Trimesh(voi_world, np.asarray(voi_f), process=False)
    fc = np.tile([165, 165, 170, alpha], (len(voi_f), 1)).astype(np.uint8)
    forb = result.get("forbidden_faces") or []
    if len(forb):
        cents = np.asarray(voi_v, float)[np.asarray(voi_f)].mean(axis=1)   # canonical centroids
        excl = PG.forbidden_zone_mask(cents, result["prims_sized"][0], forb)
        fc[excl] = [220, 55, 55, alpha]                                    # excluded -> red
    obj.visual.face_colors = fc
    return obj


def _world_molded_proxy_mesh(result, alpha=185):
    """Actual target-conditioned implicit SDF surface in world coordinates."""
    import trimesh
    proxy = result.get("mold_proxy")
    if not proxy:
        return None
    vertices = np.asarray(proxy.get("vertices", []), float)
    faces = np.asarray(proxy.get("faces", []), np.int64)
    if not len(vertices) or not len(faces):
        return None
    s, Rl, t = result["similarity"]
    world = PG.apply_sim(vertices, s, np.asarray(Rl, float), t)
    mesh = trimesh.Trimesh(world, faces, process=False)
    supported = np.asarray(proxy.get("supported", []), bool)
    colors = np.tile([35, 190, 205, alpha], (len(vertices), 1)).astype(np.uint8)
    if len(supported) == len(colors):
        colors[~supported] = [235, 165, 45, max(100, alpha - 35)]
    mesh.visual.vertex_colors = colors
    return mesh


def _add_viewer_object(scene, result):
    """Add the textured object when available, otherwise an opaque fallback."""
    textured = result.get("viewer_object_scene")
    if textured is not None:
        added = 0
        for index, node in enumerate(textured.graph.nodes_geometry):
            transform, geometry_name = textured.graph.get(node)
            mesh = textured.geometry[geometry_name].copy()
            if not np.allclose(transform, np.eye(4)):
                mesh.apply_transform(transform)
            name = f"textured_object__{index:03d}"
            scene.add_geometry(mesh, node_name=name, geom_name=name)
            added += 1
        if added:
            return "textured"
    ow = result.get("object_world")
    if ow is not None and len(ow[1]):
        import trimesh
        full = trimesh.Trimesh(
            np.asarray(ow[0], float), np.asarray(ow[1]), process=False)
        full.visual.vertex_colors = [190, 195, 198, 255]
        scene.add_geometry(_to_viewer_frame(full), geom_name="whole_object_fallback")
        return "fallback"
    return "missing"


def _to_viewer_frame(mesh):
    """Blender/world Z-up -> glTF/gradio Model3D Y-up: (x,y,z)->(x,z,-y). SAME transform
    the other stage viewers apply, so the grounded GLB
    lands in the identical viewer frame and its hand position matches the seed hand."""
    if mesh is None:
        return None
    V = np.asarray(mesh.vertices, float)
    mesh.vertices = np.stack([V[:, 0], V[:, 2], -V[:, 1]], axis=1)
    return mesh


def export_grounded_glb(result, voi_v, voi_f, out_glb, device="cpu"):
    """Close-up viewer GLB (Y-up, matching the stage viewers) of the final
    retargeted grasp: molded MANO hand (green, contacts orange) + the LOCAL real
    geometry it was grounded onto + the actual target-conditioned SDF surface.
    The authored, textured object remains opaque behind these diagnostics."""
    import trimesh
    scene = trimesh.Scene()
    _add_viewer_object(scene, result)
    scene.add_geometry(_to_viewer_frame(_world_hand_mesh(result, device)), geom_name="grounded_hand")
    obj = _world_voi_mesh(result, voi_v, voi_f)
    if obj is not None:
        scene.add_geometry(_to_viewer_frame(obj), geom_name="local_object_geometry")
    molded = _world_molded_proxy_mesh(result)
    if molded is not None:
        scene.add_geometry(_to_viewer_frame(molded), geom_name="deformed_sdf_surface")
    out_glb = Path(out_glb); scene.export(out_glb)
    return str(out_glb)


def export_grounded_context_glb(result, voi_v, voi_f, out_glb, device="cpu"):
    """Final hand and deformed SDF with the complete authored textured object.

    The primitive is intentionally absent after molding: it is only an annotated
    latent carrier, whereas this stage must show the surface the hand was actually
    optimized against.
    """
    import trimesh
    scene = trimesh.Scene()
    _add_viewer_object(scene, result)
    scene.add_geometry(_to_viewer_frame(_world_hand_mesh(result, device)), geom_name="grounded_hand")
    obj = _world_voi_mesh(result, voi_v, voi_f, alpha=255)
    if obj is not None:
        scene.add_geometry(_to_viewer_frame(obj), geom_name="local_object_geometry")
    molded = _world_molded_proxy_mesh(result, alpha=205)
    if molded is not None:
        scene.add_geometry(_to_viewer_frame(molded), geom_name="deformed_sdf_surface")
    # seed reference hand (translucent blue) in the SAME frame, to check that the
    # grounded hand sits where the seed grasp did (grasps differ, position should match).
    abc = result.get("abc_hand")
    if abc is not None:
        ref = trimesh.Trimesh(np.asarray(abc[0], float), np.asarray(abc[1]), process=False)
        ref.visual.vertex_colors = [70, 120, 235, 120]
        scene.add_geometry(_to_viewer_frame(ref), geom_name="abc_reference_hand")
    out_glb = Path(out_glb); scene.export(out_glb)
    return str(out_glb)


def export_grounded_init_glb(result, out_glb, device="cpu"):
    """INITIALIZATION viewer GLB (shown BEFORE the final result): the annotated grasp
    PLACED onto the world by wrist-position matching — hand (green) + primitive (blue,
    forbidden caps RED), placed but BEFORE reshape/mold — against the WHOLE object
    (translucent) and the seed reference hand (blue). Lets you judge the starting point."""
    import trimesh
    import torch
    s, Rl, t = result["similarity"]; R = np.asarray(Rl, float)
    scene = trimesh.Scene()
    _add_viewer_object(scene, result)
    # placed hand = annotated grasp mapped to world by the placement (pre reshape/mold)
    seated = result.get("viewer_init_world")
    if seated is None:
        seated = PG.transform_params(result["placed_params"], s, R, t, device)
    with torch.no_grad():
        Vs, _ = K.mano_forward(seated, device)
    hand = trimesh.Trimesh(Vs.cpu().numpy(), K.mano_faces(seated, device),
                           process=False)
    hand.visual.vertex_colors = [90, 200, 120, 255]
    scene.add_geometry(_to_viewer_frame(hand), geom_name="seated_hand")
    # placed primitive (annotated primitive carried to world, forbidden caps red)
    try:
        sp = PG.transform_primitive(result["prims"][0], s, R, t)
        pm = PG.studio_primitive_mesh({k: (np.asarray(v).tolist() if hasattr(v, "tolist") else v)
                                       for k, v in sp.items()})
        fc = np.tile([90, 140, 220, 170], (len(pm.faces), 1)).astype(np.uint8)
        forb = result.get("forbidden_faces") or []
        idx = np.asarray([f for f in forb if 0 <= int(f) < len(pm.faces)], int)
        if len(idx):
            fc[idx] = [220, 55, 55, 170]
        pm.visual.face_colors = fc
        scene.add_geometry(_to_viewer_frame(pm), geom_name="seated_primitive")
    except Exception:
        pass
    abc = result.get("abc_hand")
    if abc is not None:
        ref = trimesh.Trimesh(np.asarray(abc[0], float), np.asarray(abc[1]), process=False)
        ref.visual.vertex_colors = [70, 120, 235, 120]
        scene.add_geometry(_to_viewer_frame(ref), geom_name="abc_reference_hand")
    out_glb = Path(out_glb); scene.export(out_glb)
    return str(out_glb)


def export_grounded_stage2_glb(result, voi_v, voi_f, out_glb, device="cpu"):
    """STAGE 2 viewer GLB (between init and final): the ASSEMBLY after the size+reorient
    fit and contact-preserving reshape (`sized_params` hand + `prims_sized` primitive),
    BEFORE the SDF morph. Shows how the hand+primitive rotated/resized onto the local
    geometry. Green = reshaped hand · orange contacts · blue primitive (RED = forbidden
    caps) · gray local geometry · blue seed reference hand. Viewer (Y-up) frame."""
    import trimesh
    import torch
    s, Rl, t = result["similarity"]; R = np.asarray(Rl, float)
    scene = trimesh.Scene()
    # Every grasp-optimization stage is inspectable in target-object context: with the
    # object shown only at the start and the end, an intermediate optimization could look
    # plausible while sitting on the wrong repeated part.
    _add_viewer_object(scene, result)
    # sized_params (step5) is in the CANONICAL solve frame — map it to world like init/final.
    sized_world = result.get("viewer_stage2_world")
    if sized_world is None:
        sized_world = PG.transform_params(result["sized_params"], s, R, t, device)
    with torch.no_grad():
        Vs, _ = K.mano_forward(sized_world, device)
    hand = trimesh.Trimesh(Vs.cpu().numpy(), K.mano_faces(sized_world, device),
                           process=False)
    vc = np.tile([90, 200, 120, 255], (len(hand.vertices), 1)).astype(np.uint8)
    if result.get("pins"):
        vc[np.asarray(result["pins"], int)] = [235, 140, 60, 255]
    hand.visual.vertex_colors = vc
    scene.add_geometry(_to_viewer_frame(hand), geom_name="stage2_hand")
    obj = _world_voi_mesh(result, voi_v, voi_f)              # local geometry (no red — object)
    if obj is not None:
        obj.visual.face_colors = np.tile([165, 165, 170, 230], (len(obj.faces), 1)).astype(np.uint8)
        scene.add_geometry(_to_viewer_frame(obj), geom_name="local_object_geometry")
    try:                                                     # resized+reoriented primitive
        pm = PG.studio_primitive_mesh({k: (np.asarray(v).tolist() if hasattr(v, "tolist") else v)
                                       for k, v in result["prims_sized"][0].items()})
        pm.vertices = PG.apply_sim(np.asarray(pm.vertices, float), s, R, t)
        fc = np.tile([90, 140, 220, 150], (len(pm.faces), 1)).astype(np.uint8)
        forb = result.get("forbidden_faces") or []
        idx = np.asarray([f for f in forb if 0 <= int(f) < len(pm.faces)], int)
        if len(idx):
            fc[idx] = [220, 55, 55, 150]
        pm.visual.face_colors = fc
        scene.add_geometry(_to_viewer_frame(pm), geom_name="sized_primitive")
    except Exception:
        pass
    abc = result.get("abc_hand")
    if abc is not None:
        ref = trimesh.Trimesh(np.asarray(abc[0], float), np.asarray(abc[1]), process=False)
        ref.visual.vertex_colors = [70, 120, 235, 120]
        scene.add_geometry(_to_viewer_frame(ref), geom_name="abc_reference_hand")
    out_glb = Path(out_glb); scene.export(out_glb)
    return str(out_glb)
