"""Alignment of a grasp's starting pose to the grasped surface, before grasp optimization. Coordinates are native object metres.

The placement is turned so that the template's primitive follows the principal axes of the grasped surface: the reviewed handle
region of a faucet lever (region_aligned_lever) or the whole part (part_aligned, the holding grasp of a bottle). Of the symmetric
alignments, the one whose hand enters the object least outside the contact patch is kept. A lever's grasp is then seated along
the handle where the surface supports the whole finger patch.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


LABELS = ('round_stem_lever', 'flat_paddle_lever')
MIN_SAMPLES = 30                  # surface samples the grasped region needs


def _atomic_write(path, write):
    """Write next to `path` and rename it into place: concurrent fitting sources of one episode read these files (a reader of a
    half-written surface.ply fails)."""
    path = Path(path)
    tmp = path.with_name(f'.{path.stem}.{os.getpid()}.tmp{path.suffix}')
    write(tmp)
    os.replace(tmp, path)


def region_mask(points, region):
    p = np.asarray(points, float)
    kind = region.get('kind')
    if kind == 'whole_control':
        return np.ones(len(p), bool)
    if kind not in ('radial_mount', 'plane_mount'):
        raise ValueError('Missing or unsupported grasp-region segmentation')
    axis = np.asarray(region['axis'], float)
    if np.linalg.norm(axis) < 1e-8:
        raise ValueError('Degenerate region axis')
    axis = axis / np.linalg.norm(axis)
    delta = p - region['origin']
    along = delta @ axis
    radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
    if kind == 'radial_mount':
        return radial > region['radius']
    return (along > region['threshold']) & (radial < region.get('handle_radius', np.inf))


def sample(mesh, count=6000):
    from fulldexart.scene.faucet_handle_shape import surface_points
    return surface_points(dict(vertices=mesh.vertices, faces=mesh.faces), count)


def grasped_surface(part, region):
    """The part's faces whose centres lie in the region -> (the surface or None, report)."""
    mask = region_mask(part.triangles_center, region)
    samples = int(region_mask(sample(part), region).sum())
    surface = part.submesh([np.flatnonzero(mask)], append=True) if mask.any() else None
    report = dict(region=region, region_faces=int(mask.sum()), region_samples=samples,
                  accepted=bool(surface is not None and samples >= MIN_SAMPLES))
    return surface, report


def _write(output, part, surface, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_write(output / 'alignment.json', lambda t: t.write_text(json.dumps(report, indent=2), encoding='utf-8'))
    _atomic_write(output / 'part.ply', part.export)
    if surface is not None:
        _atomic_write(output / 'surface.ply', surface.export)


def prepare_asset(source, model, pid, output, *, assets):
    """The grasped surface of a faucet lever: the part's faces in the handle region of its shape label (reviewed corrections
    included), in the asset frame. assets: the episode's object collection (fulldexart.scene.config.asset_collection)."""
    import trimesh

    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene.asset_split import require_allowed_asset
    row = next(r for r in H.catalog(assets) if r['source'] == source and r['model'] == model and r['pid'] == pid)
    require_allowed_asset(row.get('category', 'faucet'), source, model, assets=assets)     # a faucet, or a sink cabinet's
    review = H.reviewed('faucet_handle_shape', row)
    label = review['effective']['label']
    if label not in LABELS:
        raise ValueError(f'the lever alignment does not apply to {label}')
    region = review['prediction'].get('evidence', {}).get('region', {})
    part_data = next(p for p in H.geometry(source, model, row.get('category', 'faucet'), assets=assets) if p['pid'] == pid)
    part = trimesh.Trimesh(part_data['vertices'], part_data['faces'], process=False)
    surface, report = grasped_surface(part, region)
    report.update(policy='region_aligned_lever', asset_id=row['id'], asset_revision=row['asset_revision'], effective_label=label,
                  prediction=review['prediction'], manual_override=review['override'])
    _write(output, part, surface, report)
    scene = trimesh.Scene()
    part.visual.face_colors = np.where(region_mask(part.triangles_center, region)[:, None],
                                       [245, 153, 45, 255], [75, 140, 210, 255])
    scene.add_geometry(part, node_name='segmented_part')
    _atomic_write(Path(output) / 'segmentation.glb', scene.export)
    return report


def prepare_part_asset(source, model, pid, output, *, category, assets):
    """The grasped surface of a whole part (no joint): the part itself. assets: the episode's object collection
    (fulldexart.scene.config.asset_collection)."""
    import trimesh

    from fulldexart.scene import interaction_heuristics as H
    data = next(p for p in H.geometry(source, model, category=category, assets=assets) if p['pid'] == pid)
    part = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    surface, report = grasped_surface(part, {'kind': 'whole_control'})
    report.update(policy='part_aligned', asset_id=f'{source}/{model}/{pid}')
    _write(output, part, surface, report)
    return report


def lever_seat(contact_points, region_points, handle_axis, joint_axis, joint_origin):
    """Choose an interior seat with surface support, then maximize its lever.

    A contact at the end of the observed surface can have an excellent moment
    arm while leaving part of the finger patch unsupported.  Evaluate the
    painted footprint against the actual handle surface at many axial seats.
    A seat is eligible only if its gaps are near the best attainable gap and
    its patch has clearance from both ends.  Lever breaks ties among eligible
    seats, rather than overriding contact quality.
    """
    c = np.asarray(contact_points, float)
    p = np.asarray(region_points, float)
    h = np.asarray(handle_axis, float)
    h /= np.linalg.norm(h)
    a = np.asarray(joint_axis, float)
    a /= np.linalg.norm(a)
    origin = np.asarray(joint_origin, float)
    center = p.mean(0)
    u = (p - center) @ h
    v = (c - center) @ h
    low, high = np.quantile(u, [.01, .99])
    lower = float(low - v.min())
    upper = float(high - v.max())
    oversized = lower > upper
    if oversized:
        # A painted MANO contact patch can be longer than a short physical
        # handle.  It still has a well-defined best supported seat; rejecting
        # it here would fail every orientation before the optimization can score
        # the unavoidable overhang.  Search all centroid seats and let the
        # surface-gap terms decide, while recording the short-support case.
        lower = float(low - v.mean())
        upper = float(high - v.mean())
    tree = cKDTree(p)
    choices = []
    smoothness_cache = {}

    def local_roughness(index):
        index = int(index)
        if index not in smoothness_cache:
            nearby = p[tree.query_ball_point(p[index], r=.004)]
            if len(nearby) < 5:
                smoothness_cache[index] = .01
            else:
                # RMS distance to a fitted local tangent plane.  This is a
                # surface continuity measure; sharp caps and tiny decorations
                # have worse residuals than a usable cylindrical side.
                singular = np.linalg.svd(nearby - nearby.mean(0), compute_uv=False)
                smoothness_cache[index] = float(singular[-1] / np.sqrt(len(nearby)))
        return smoothness_cache[index]
    span = float(np.ptp(v))
    # Clearance scales with the painted footprint, not the object's size.
    # A short footprint still needs a small finite margin for finger pads.
    desired_clearance = max(.003, .5 * span)
    for shift in np.linspace(lower, upper, 31):
        trial = c + shift * h
        dist, ids = tree.query(trial)
        radius = np.linalg.norm(np.cross(p[ids] - origin, a), axis=1).mean()
        axial = trial @ h - center @ h
        clearance = float(min(axial.min() - low, high - axial.max()))
        # The tail catches a partly floating finger even when most vertices
        # have close support.  Local density detects a narrow isolated nub.
        neighbors = tree.query_ball_point(p[ids], r=.004)
        density = float(np.quantile([len(n) for n in neighbors], .2))
        roughness = float(np.quantile([local_roughness(i) for i in ids], .9))
        choices.append(dict(shift_m=float(shift), lever_m=float(radius),
                            seed_gap_mean_m=float(dist.mean()), seed_gap_p90_m=float(np.quantile(dist, .9)),
                            edge_clearance_m=clearance, local_support_p20_count=density,
                            local_roughness_p90_m=roughness))
    interior = choices if oversized else [x for x in choices if x['edge_clearance_m'] >= desired_clearance]
    if not interior:
        raise ValueError('No axially seated painted contact has adequate edge clearance')
    best_gap = min(x['seed_gap_p90_m'] for x in interior)
    best_roughness = min(x['local_roughness_p90_m'] for x in interior)
    best_density = max(x['local_support_p20_count'] for x in interior)
    eligible = [x for x in interior if x['seed_gap_p90_m'] <= best_gap + .001
                and x['local_roughness_p90_m'] <= best_roughness + .0005
                and x['local_support_p20_count'] >= .5 * best_density]
    if not eligible:
        raise ValueError('No painted contact has continuous, sufficiently broad surface support')
    chosen = max(eligible, key=lambda x: (x['lever_m'], -x['seed_gap_p90_m']))
    return chosen['shift_m'] * h, dict(candidates=choices, selected=chosen,
                                       support_interval_m=[float(low), float(high)], footprint_span_m=span,
                                       footprint_exceeds_support=bool(oversized),
                                       required_edge_clearance_m=desired_clearance, best_gap_p90_m=best_gap,
                                       best_local_roughness_p90_m=best_roughness, best_local_support_p20_count=best_density,
                                       eligible_count=len(eligible),
                                       target_lever_m=chosen['lever_m'], slack_m=.002, axis=a.tolist(), origin=origin.tolist())


def align(episode, source, asset_dir, device, lever=False, axial_roll_deg=None):
    """The optimizer source turned along the grasped surface, preserving hand scale and axial seat.

    PCA supplies a geometry frame, not a grid of arbitrary hand rolls. Resolve
    symmetry using the smallest rotation from the existing pipeline hypothesis.
    The optimization's result is still checked for registration and physical validity.
    """
    import itertools

    import trimesh
    from scipy.spatial.transform import Rotation

    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene.joint_grasp_optimizer import _scaled_dimension_ranges
    asset_dir = Path(asset_dir)
    report = json.loads((asset_dir / 'alignment.json').read_text(encoding='utf-8'))
    if not report['accepted']:
        raise ValueError('the grasped region has too little surface')
    scenario = json.loads((Path(episode) / 'scenario.json').read_text(encoding='utf-8'))
    pid = int(source['row']['feature_pid'])
    # Never silently borrow a component set from another object or part.
    expected = f"{scenario['asset_source']}/{scenario['model_id']}/{pid}"
    if report['asset_id'] != expected:
        raise ValueError(f'alignment of another asset: {report["asset_id"]} != {expected}')
    M, _ = EO.object_world_matrix(Path(episode))
    initial = np.asarray(scenario.get('initial_part_transforms', {}).get(str(pid), np.eye(4)))
    surface = trimesh.load(asset_dir / 'surface.ply', force='mesh', process=False)
    surface.apply_transform(np.asarray(M) @ initial)
    q = sample(surface)
    center = q.mean(0)
    _, _, axes = np.linalg.svd(q - center, full_matrices=False)
    primitive = source['primitive']
    anchor, frame = PG._primitive_frame(primitive)
    kind = primitive['type']
    if kind in ('cylinder', 'cone'):
        axis = axes[0]
        if axis @ frame[2] < 0:
            axis = -axis
        aligned, _ = Rotation.align_vectors(axis[None], frame[2][None])
        aligned = aligned.as_matrix()
        # Axial alignment has two grasp-side cosets. A contact-normal roll
        # sweep cannot move the wrist between them, so preserve both here.
        axial_flip = Rotation.from_rotvec(np.pi * axis).as_matrix()
        candidates = [aligned, axial_flip @ aligned]
        # Preserve the lever-selected axial coordinate; remove transverse offset.
        new_anchor = center + axis * ((anchor - center) @ axis)
    elif kind in ('box', 'plane', 'disk'):
        if kind == 'box':
            order = np.argsort(primitive['half_extents'])[::-1]
        elif kind == 'plane':
            order = np.r_[np.argsort(primitive['half_sizes'])[::-1], 2]
        else:
            order = np.array([0, 1, 2])
        candidates = []
        for signs in itertools.product((-1, 1), repeat=3):
            target = np.empty((3, 3))
            target[order] = axes * np.asarray(signs)[:, None]
            r = target.T @ frame
            if np.linalg.det(r) > .99:
                candidates.append(r)
        new_anchor = center + axes[0] * ((anchor - center) @ axes[0])
    else:
        raise ValueError(f'no alignment for the primitive {kind}')
    # Rank the symmetric alignments by collisions outside the annotated contact
    # patch. Intended contact therefore cannot bias the choice, while a palm or
    # wrist threaded through the object decisively loses. The inherited pose is
    # only a final tie-breaker.
    original_vertices, _ = K.mano_forward(source['hand'], device)
    original_np = original_vertices.detach().cpu().numpy()
    noncontact = np.ones(len(original_np), bool)
    noncontact[np.asarray(source['pins'], int)] = False
    symmetry = []
    for candidate_R in candidates:
        candidate_t = new_anchor - candidate_R @ anchor
        candidate_hand = PG.transform_params(source['hand'], 1., candidate_R, candidate_t, device)
        candidate_vertices, _ = K.mano_forward(candidate_hand, device)
        candidate_np = candidate_vertices.detach().cpu().numpy()
        expected = original_np @ candidate_R.T + candidate_t
        correction = (expected - candidate_np).mean(0)
        candidate_hand['transl'] = np.asarray(candidate_hand['transl']) + correction
        candidate_vertices, _ = K.mano_forward(candidate_hand, device)
        collision = source['whole_collision'].report(candidate_vertices[noncontact])
        rank = (collision['max_penetration_mm'], collision['colliding_vertices'],
                collision['mean_penetration_mm'],
                float(Rotation.from_matrix(candidate_R).magnitude()))
        symmetry.append((rank, candidate_R, candidate_t, collision))
    _, R, t, selected_collision = min(symmetry, key=lambda item: item[0])
    orbit = None
    if axial_roll_deg is not None:
        # The roll ORBITS the hand about the grasped region's long axis through the seat: for a segmented lever
        # region, the lever's own axis, so the rolls approach the lever from above, the front, below and behind.
        # Every primitive kind orbits from one fixed base attitude (the cylinder's unflipped alignment, or the
        # box/plane/disk symmetry nearest the placed hypothesis): a box rolled before this alignment would be undone by
        # the re-alignment, every roll collapsing onto one collision-ranked symmetry. The collision ranking above is the
        # choice of an un-rolled fit only.
        base = candidates[0] if kind in ('cylinder', 'cone') else min(candidates, key=lambda r: Rotation.from_matrix(r).magnitude())
        orbit_axis = np.asarray(axes[0], float)
        context = source.get('articulation_context') or source.get('lever_audit_context')
        if context is not None and (center - np.asarray(context['origin'], float)) @ orbit_axis < 0:
            orbit_axis = -orbit_axis                   # outward along the lever, from its joint: a fixed roll sense
        R = Rotation.from_rotvec(np.radians(axial_roll_deg) * orbit_axis).as_matrix() @ base
        t = new_anchor - R @ anchor
        orbit = dict(axis=orbit_axis, pivot=np.asarray(new_anchor, float),
                     rule=f"surface_long_axis:{report.get('effective_label') or report.get('policy')}")
    result = dict(source)
    result['hand'] = PG.transform_params(source['hand'], 1., R, t, device)
    result['primitive'] = PG.transform_primitive(primitive, 1., R, t)
    vertices, _ = K.mano_forward(result['hand'], device)
    lever_report = None
    if lever:
        context = source.get('articulation_context') or source.get('lever_audit_context')
        if context is None:
            raise ValueError('Lever strategy needs the resolved action joint')
        if context['joint_type'] not in ('revolute', 'continuous'):
            raise ValueError('Lever strategy requires a rotational joint')
        actual = sample(trimesh.Trimesh(source['collision_vertices'], source['collision_faces'], process=False))
        inverse = np.linalg.inv(np.asarray(M) @ initial)
        native = actual @ inverse[:3, :3].T + inverse[:3, 3]
        actual = actual[region_mask(native, report['region'])]
        if len(actual) < 30:
            raise ValueError('No usable real handle-region surface')
        shift, lever_report = lever_seat(vertices.detach().cpu().numpy()[source['pins']], actual, axes[0], context['axis'], context['origin'])
        t = t + shift
        result['hand']['transl'] = np.asarray(result['hand']['transl']) + shift
        result['primitive'] = PG.transform_primitive(result['primitive'], 1., np.eye(3), shift)
        vertices, _ = K.mano_forward(result['hand'], device)
    expected_vertices = original_vertices.detach().cpu().numpy() @ R.T + t
    # MANO rotates around its shaped wrist root, not a fixed global origin.
    result['hand']['transl'] = np.asarray(result['hand']['transl']) + (expected_vertices - vertices.detach().cpu().numpy()).mean(0)
    vertices, _ = K.mano_forward(result['hand'], device)
    carry_error = float(np.abs(expected_vertices - vertices.detach().cpu().numpy()).max())
    if carry_error > 2e-5:
        raise ValueError('Rigid alignment changed the hand geometry')
    ranges = _scaled_dimension_ranges(source['grasp'].get('config_space', {}).get('dim_ranges') or {}, source['scale'])
    fitting_mesh = trimesh.Trimesh(source['collision_vertices'], source['collision_faces'], process=False)
    if lever:
        native_centers = fitting_mesh.triangles_center @ inverse[:3, :3].T + inverse[:3, 3]
        fitting_mesh = fitting_mesh.submesh([np.flatnonzero(region_mask(native_centers, report['region']))], append=True)
    # Re-crop at the aligned seed, rather than keeping the old misplaced VOI.
    v, f, _ = PG.extract_voi(fitting_mesh.vertices, fitting_mesh.faces,
                             vertices.detach().cpu().numpy(), prim=result['primitive'],
                             dim_ranges=ranges)
    result.update(fit_vertices=v, fit_faces=f)
    # A finite grasp need not span the entire handle: the grasped surface is cropped to the primitive's volume as the part is.
    _, gf, _ = PG.extract_voi(surface.vertices, surface.faces, vertices.detach().cpu().numpy(),
                              prim=result['primitive'], dim_ranges=ranges)
    if not len(f) or not len(gf):
        raise ValueError('the aligned seed has an empty observation volume')
    if lever_report is not None:
        result.update(lever_constraint=lever_report, lever_audit_context=None,
                      contact_location_proposal=None, lever_fraction=0.)
    if axial_roll_deg is not None:
        result['alignment_proposal'] = dict(axial_roll_deg=float(axial_roll_deg),
                                            rotation=R.tolist(), post_seat_collision=source['whole_collision'].report(vertices))
        result.update(orientation_axis_world=orbit['axis'].astype(np.float32),
                      orientation_pivot_world=orbit['pivot'].astype(np.float32),
                      orientation_axis_source=orbit['rule'])
    return result
