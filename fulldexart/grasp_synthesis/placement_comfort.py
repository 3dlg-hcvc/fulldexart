"""Grasp placement on an opposition chord: the placed hand's measures and the hand-comfort scorer.

The grasp says which hand surfaces squeeze: its annotated opposition (virtual finger A vs virtual finger B, each pooled over
its painted contacts, hand_opposition). The placement puts the hand's opposition axis along the chord and its approach
(wrist -> contacts) along the part's freest direction (free_direction: the direction normal to the axis with the most
clearance in the object's distance field). Two hands are placed per chord: the annotated hand at its annotated aperture
('seated') and the hand re-gripped at the part's cross-section at the chord ('regrip', regrip_source: the annotation's
sizing step through the grasp optimization's re-grip hook, so the fingers already close to the part's thickness).

Every placement is measured before any grasp optimization (evaluate): penetration, painted-pad gaps, opposition across the
part (opposition_audit), every painted pad facing the part, clearance from the other parts. comfort_scorer: the wrist's
hand-comfort percentile at the episode's first-ranked stance (the pose prior's data of real wrist poses).
"""
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from fulldexart.scene import joint_grasp_optimizer as J
from fulldexart.scene.native_smplx_hand import placement_forward
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG  # noqa: F401  (the placement's hand transform)
from fulldexart.grasp_synthesis import opposition_audit as OA

APPROACH_SAMPLES = 36
MU = 0.84                                  # tan(40 deg): the friction cone used everywhere else
NON_TARGET_TOL_MM = 1.                     # the other parts' field resolution: 'no penetration' means clearance >= -1 mm


def first_stance(episode_dir):
    """The seed id of the episode's first-ranked stance (stage3/on_demand/stance_ranking.json)."""
    ranking = json.loads((Path(episode_dir) / 'stage3/on_demand/stance_ranking.json').read_text(encoding='utf-8'))['stances']
    return min(ranking, key=lambda r: r['rank'])['seed_id']


def comfort_scorer(episode_dir):
    """The wrist's hand-comfort percentile (the pose prior) at the episode's first-ranked stance: a callable
    (joints_zup, side) -> percentile; None when unavailable. A closed twin takes its original episode's stance and body."""
    try:
        from fulldexart.scene.episode_scene import EpisodeScene
        from fulldexart.scene import hand_comfort_gate as HCG
        orig = Path(episode_dir)
        cpf = orig / 'stage3' / 'closed_plan.json'
        if cpf.exists():
            orig = orig.parent / json.loads(cpf.read_text(encoding='utf-8'))['original']
        scene = EpisodeScene(orig)
        first = first_stance(orig)
        seed = scene.seed_by_id[first]
        xy, head = HCG.stance_frame(scene.S, scene.case, scene.body_joints[int(seed['index'])][0], seed['global_orient_axis_angle'])
        hc = HCG.HandComfort(orig, 'cpu')
        return lambda joints_zup, side: float(hc.score(joints_zup, side, xy, head)['percentile'])
    except Exception as exc:  # noqa: BLE001
        print('   comfort unavailable:', type(exc).__name__, str(exc)[:120], flush=True)
        return None


def effort(ph, lever_max_mm):
    """Manipulation effort of a family, 0 (best) .. ~2: a friction grip rather than a normal push, a short lever, off-centre."""
    e = 0.
    e += 0. if ph.get('normal_drive') else (1. / MU - 1.)                 # the extra squeeze a friction pull needs
    if ph.get('lever_mm') is not None and lever_max_mm:
        e += 0.5 * (1. - min(ph['lever_mm'], lever_max_mm) / lever_max_mm)
    if ph.get('axial_offset_mm') is not None and ph.get('span_mm'):
        e += 0.5 * min(1., ph['axial_offset_mm'] / max(0.5 * ph['span_mm'], 1.))
    return e


def hand_opposition(src, device):
    """(V, faces, cA, cB, wrist) of the seeded hand: the centroids of the painted contacts pooled per member VF of the
    first annotated opposition, from the annotation's own opposition builder."""
    with torch.no_grad():
        V, Jn = placement_forward(src['hand'], device)
    faces = J.K.mano_faces(src['hand'], device)
    g = src['grasp']
    rh = bool(src['hand']['is_rhand'])
    labelled = J.K.contact_faces_for_hand(g.get('contact_groups'), is_rhand=rh, device=device)
    opp = J.OPPX.OppositionPreservationTerm.build(V, g.get('virtual_fingers'), g.get('oppositions'), labelled,
                                                   J.HR.region_of_vertex(), J.K.mano_faces({'is_rhand': True}, device) if rh else J.K.mano_faces({'is_rhand': True}, device)[:, [0, 2, 1]],
                                                   np.eye(3), device=device)
    Vn = V.detach().cpu().numpy().astype(np.float64)
    if opp is None or not opp.groups:
        # a closure grasp without annotated oppositions (everything is opposed to everything): the squeeze runs from the
        # painted finger pads to the palm, so that pair stands in for the opposition
        F = np.asarray(faces)
        region = np.asarray(HR.region_of_vertex())
        pads = np.unique(F[np.asarray(labelled, int)])
        palm = np.flatnonzero(np.isin(region, (15, 16)))
        cA, cB = Vn[pads].mean(0), Vn[palm].mean(0)
        if np.linalg.norm(cB - cA) < 0.01:
            raise ValueError('no usable annotated opposition and no closure axis')
        return Vn, F, cA, cB, Jn[0].detach().cpu().numpy().astype(np.float64)
    group = opp.groups[0]
    normals, centres = opp._patch_geometry(V, opp.faces, group.faces)
    ia, ib = group.pairs[0]
    return Vn, np.asarray(faces), centres[ia].detach().cpu().numpy().astype(np.float64), centres[ib].detach().cpu().numpy().astype(np.float64), Jn[0].detach().cpu().numpy().astype(np.float64)


def free_direction(field, centre, axis, depth=0.12, step=0.005):
    """The direction normal to the axis along which the object's distance field stays clear the furthest (where the
    hand's palm and wrist can be); (direction, clearance over the first `depth` metres)."""
    axis = axis / np.linalg.norm(axis)
    e1 = np.cross(axis, [0., 0., 1.]) if abs(axis[2]) < 0.9 else np.cross(axis, [1., 0., 0.])
    e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    best = None
    ts = np.arange(step, depth + 1e-9, step)
    for k in range(APPROACH_SAMPLES):
        th = 2 * np.pi * k / APPROACH_SAMPLES
        d = np.cos(th) * e1 + np.sin(th) * e2
        # the field's own device (it moves its grid to the first query's device)
        dev = field._grid_tensor.device if getattr(field, '_grid_tensor', None) is not None else getattr(field, 'device', None) or 'cuda:0'
        pts = torch.tensor(centre[None] + ts[:, None] * d[None], dtype=torch.float32, device=dev)
        with torch.no_grad():
            sd = field.signed_distance(pts).cpu().numpy()
        score = float(np.minimum.accumulate(sd).sum())             # clearance that keeps growing along the ray
        if best is None or score > best[1]:
            best = (d, score, float(sd.min()))
    return best[0], best[2]


def regrip_source(episode_dir, grasp, side, src, contact, axis, device, cache, thickness=None):
    """The placement source re-gripped at the part's cross-section at `contact` (slab normal `axis`): the same pool seed
    through the grasp optimization's re-grip hook, so the hand comes back sized, mirrored and bound exactly as a seed grasp.
    Cached per 2 mm bin of the cross-section (one handle, one re-grip)."""
    import tempfile
    from fulldexart.scene.regrip import cross_section
    cs = cross_section(np.asarray(src['collision_vertices']), contact, axis)
    key = (int(round(cs['extent_minor'] * 500)), int(round(cs['extent_major'] * 500)), None if thickness is None else int(round(thickness * 500)))
    if key not in cache:
        with tempfile.TemporaryDirectory() as scratch:     # the placement source's working folder (guide assets)
            s2 = J.fitting_source(Path(episode_dir), grasp, Path(scratch), device, hand_side=side,
                                  regrip=dict(contact=np.asarray(contact, float), axis=np.asarray(axis, float), thickness=thickness))
        info = s2.get('regrip') or {}
        cache[key] = (s2, dict(anchor_rmse_mm=round(float((info.get('config') or {}).get('anchor_rmse', float('nan'))) * 1000, 2)
                                if (info.get('config') or {}).get('anchor_rmse') is not None else None,
                                clamped=info.get('clamped'), cross_section_mm=info.get('cross_section_mm'),
                                wanted_size=info.get('wanted_size'), sized_primitive=info.get('sized_primitive'),
                                annotated_size=info.get('annotated_size'), pose_delta_deg=(info.get('config') or {}).get('pose_delta_deg')), cs)
    return cache[key]


def evaluate(src, params, part, exclusion, device):
    with torch.no_grad():
        V, _ = placement_forward(params, device)
    V = V.cpu().numpy().astype(np.float64)
    F = np.asarray(J.K.mano_faces(params, device))
    pen = src['whole_collision'].penetration(torch.tensor(V, dtype=torch.float32, device=device), 0.).cpu().numpy() * 1000
    pins = np.asarray(src['pins'], int)
    gap = trimesh.proximity.closest_point(part, V[pins])[1] * 1000
    g = src['grasp']
    labelled = np.asarray(J.K.contact_faces_for_hand(g['contact_groups'], is_rhand=bool(params['is_rhand']), device=device), np.int64)
    chip = OA.opposition_chip(part, V, F, g, labelled, src['whole_collision'], device)   # an open part: its material
    # every painted pin must face the part: the direct fitter projects each pin along its own normal and raises
    # ("No opposing surface for contact") when a pad looks away from the part
    closest, dist, tri = trimesh.proximity.closest_point(part, V[pins])
    hand = trimesh.Trimesh(V, F, process=False)
    if hand.volume < 0:                                                   # a mirrored (left) hand: faces wound inward
        hand = trimesh.Trimesh(V, F[:, [0, 2, 1]], process=False)
    vn = hand.vertex_normals[pins]
    # a touching pad (< 2 mm) faces the part whatever its angle; a hovering pad must point at the part (its outward
    # normal towards the closest surface point) -- what the direct fitter's oriented projection needs ("No opposing
    # surface for contact" otherwise). No alignment test: on a thin bar the closest point is often an edge whose
    # normal is perpendicular to a perfectly placed pad.
    to_surface = (closest - V[pins]) * vn
    towards = (dist < 0.002) | (to_surface.sum(1) > 0)
    out = dict(penetration_max_mm=round(float(pen.max()), 1), penetrating_vertices=int((pen > 0.75).sum()),
               pads_gap_mean_mm=round(float(gap.mean()), 1), pads_gap_max_mm=round(float(gap.max()), 1), opposition=chip,
               pins_facing=round(float(towards.mean()), 2))
    if exclusion is not None and exclusion.field is not None:
        with torch.no_grad():
            clear = exclusion.field.signed_distance(torch.tensor(V, dtype=torch.float32, device=device)).cpu().numpy() * 1000
        out['non_target_clearance_min_mm'] = round(float(clear.min()), 1)
    return out, V, F


def size_range_violation(ev):
    """How far the family's squeeze lies outside the grasp's annotated configuration space: the re-grip clamps the
    primitive's size to the annotation's dim_ranges, and the relative clamp (|wanted - bound| / wanted) says whether the
    grasp applies to this part at all (a cylinder grasp whose annotated diameter bottoms at 19 mm is in range on a 19 mm
    bar, not on an 8 mm bar, where no grasp optimization can close the pads)."""
    worst = 0.
    for c in ((ev.get('regrip') or {}).get('clamped') or []):
        wanted = abs(float(c.get('wanted', 0.)))
        lo, hi = (float(x) for x in c.get('bounds', (wanted, wanted)))
        bound = lo if wanted < lo else hi
        worst = max(worst, abs(wanted - bound) / max(wanted, 1e-9))
    return worst


def score(ev):
    """Order of candidate placements: the geometric gates (no penetration, the opposition across the part, the painted pads
    facing the part, no penetration of any non-target part), then the physics (manipulation effort of the family + wrist
    strain at the stance + the relative violation of the grasp's annotated size range), then the painted pads' gap."""
    opp_ok = (ev['opposition'] or {}).get('between', 0) == (ev['opposition'] or {}).get('n', 0)
    clear = ev.get('non_target_clearance_min_mm', 99.)
    phys = ev.get('effort', 0.) + 0.5 * (ev.get('comfort_pct') or 50.) / 100.
    # the annotated size range is a soft preference, not a gate: 16_lateral is annotated on a 1 mm plate and pinches a
    # 20 mm bar perfectly well; a seat outside the range pays its relative violation (0..1) in the physics term and
    # the fit's pads decide (04_adductedThumb on an 8 mm bar: in range by nothing, pads never close)
    phys += size_range_violation(ev)
    # gates: no penetration of the part, the opposition across it, the pads facing it, no penetration of any
    # non-target part (a 4 mm margin is a soft preference: a handle 26 mm off its door leaves 15 mm-thick fingers
    # no 4 mm on both sides, and that is the handle's physics, not a bad seat)
    return (ev['penetration_max_mm'] > 2., not opp_ok, ev.get('pins_facing', 1.) < 0.5, clear < -NON_TARGET_TOL_MM,
            round(phys, 3) + 0.02 * ev['pads_gap_mean_mm'] + 0.05 * ev['penetration_max_mm'] + 0.05 * max(0., 4. - clear))
