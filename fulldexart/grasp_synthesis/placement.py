"""Grasp placement on the grasp chords of the articulation-aware grasp affordance field: the library of the placement stage.

A seed grasp's hand is placed on a part chord a -> b (place_on_vector): its opposition onto the chord, its approach along
the part's freest direction, rolled about the chord. Each placement is first scored by the quick pass (quick_metrics,
quick_key: penetration after a short slide-out, the painted pads' gap, the wrist term), the best ones are measured in full
(the seat row) and refined greedily on the part's surface (refine_seat). Lower seat energy is better; its gates come first
(placement_energy; `gate` says how the other parts are judged, placement_energy.GATES). part_winding is the inside test of open
part surfaces.
"""
import json

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot

from fulldexart.scene import joint_grasp_optimizer as J
from fulldexart.scene.native_smplx_hand import placement_forward
from fulldexart.grasp_synthesis import placement_comfort as SF
from fulldexart.grasp_synthesis.placement_energy import seat_energy, seat_energy_terms, wrist_surprisal

PG = SF.PG
ROLLS = tuple(range(0, 360, 30))
FRICTION_DEG = 40.
ADHERE_FREE_MM = 2.
CLOSE_STEPS = 80
FACING_REACH_M = 0.010                                     # an oriented match within a finger's reach (oriented_facing)
SLIDES_MM = (0., 1.5, 3.)                                  # the quick slide-out, within the placement's 3 mm adaptation


def part_winding(P, V, F, device, budget=2e7):
    """|generalized winding number| of points w.r.t. the part's own triangles (Jacobson et al. 2013; solid angles), on the
    GPU. Inside an open shell it still reads high (about 5/6 in a box missing one side), where the object's flood-filled
    field reads outside (an open box's handle has no chord through material by the field)."""
    T = torch.tensor(np.asarray(V, float)[np.asarray(F, np.int64)], dtype=torch.float32, device=device)
    chunk = max(64, int(budget // max(len(F), 1)))
    out = []
    for s in range(0, len(P), chunk):
        p = torch.tensor(np.asarray(P[s:s + chunk], float), dtype=torch.float32, device=device)[:, None]
        a, b, c = T[None, :, 0] - p, T[None, :, 1] - p, T[None, :, 2] - p
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out.append(((2 * torch.atan2(num, den)).sum(-1) / (4 * np.pi)).abs().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def patch_support(V, F, N, radius=0.007, plane_mm=1.0, max_tilt_deg=30.):
    """Per surface vertex, the share of a fingertip pad's footprint (a disk of `radius`, about 1.5 cm^2) that the surface
    around it can support (a fin emerges from maximizing the contact area, no shape-specific rule): neighbours within `radius`, each weighted by its vertex area, by how close it stays to the
    vertex's tangent plane (Gaussian, `plane_mm`: what a compliant pad can still reach) and by whether its normal faces
    the same way (within `max_tilt_deg`). A flat face supports the whole pad (1); a convex rim, an edge or a ridged
    surface less. No shape-specific rule."""
    import trimesh
    from scipy.spatial import cKDTree
    V = np.asarray(V, float); F = np.asarray(F, np.int64); N = np.asarray(N, float)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    A = np.zeros(len(V)); np.add.at(A, F.ravel(), np.repeat(trimesh.triangles.area(V[F]) / 3., 3))
    tree = cKDTree(V)
    nb = tree.query_ball_point(V, radius)
    cos_max = np.cos(np.radians(max_tilt_deg)); sig = plane_mm / 1000.
    out = np.zeros(len(V))
    for i, js in enumerate(nb):
        js = np.asarray(js)
        h = (V[js] - V[i]) @ N[i]
        w = A[js] * np.exp(-(h / sig) ** 2) * ((N[js] @ N[i]) >= cos_max)
        out[i] = w.sum()
    return np.clip(out / (np.pi * radius ** 2), 0., 1.)


def moving_part_support(episode, ctx):
    """(centre, half span) of the actuated part along the joint axis, where the joint's supports sit (a door's two
    hinges, a knob's axle bearing): wrench_physics mode 'c' charges the couple an off-centre pull puts on them. None when
    the moving part or the axis is unknown."""
    from fulldexart.scene import episode_object as EO
    try:
        state = json.loads((episode / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
        pids = [int(p_) for p_ in (state.get('affected_pids') or [])]
        data = EO.load_object(episode / 'stage3')
        pw = data.get('part_world') or data.get('per_pid') or {}
        pts = [np.asarray(pw[p_][0] if isinstance(pw[p_], (tuple, list)) else pw[p_], float).reshape(-1, 3) for p_ in pids if p_ in pw]
        if not pts or ctx is None:
            return None
        X = np.concatenate(pts)
        a = np.asarray(ctx['axis'], float); a = a / np.linalg.norm(a); o = np.asarray(ctx['origin'], float)
        t = (X - o) @ a
        return (o + 0.5 * (t.min() + t.max()) * a).tolist(), float(0.5 * (t.max() - t.min()))
    except Exception as exc:  # noqa: BLE001
        print('   moving part support unavailable:', type(exc).__name__, str(exc)[:120], flush=True)
        return None


def opposition_patches_of(src, device):
    """(term, group, ia, ib) of the hand's first annotated opposition (placement_comfort.hand_opposition's patches), or
    None for a grasp without one; term._patch_geometry(V, term.faces, group.faces) gives the patch normals and centres
    of any hand vertices, differentiably."""
    with torch.no_grad():
        V, _ = placement_forward(src['hand'], device)
    g = src['grasp']; rh = bool(src['hand']['is_rhand'])
    labelled = J.K.contact_faces_for_hand(g.get('contact_groups'), is_rhand=rh, device=device)
    fr = J.K.mano_faces({'is_rhand': True}, device)
    opp = J.OPPX.OppositionPreservationTerm.build(V, g.get('virtual_fingers'), g.get('oppositions'), labelled, J.HR.region_of_vertex(),
                                                  fr if rh else fr[:, [0, 2, 1]], np.eye(3), device=device)
    if opp is None or not opp.groups:
        return None
    group = opp.groups[0]
    ia, ib = group.pairs[0]
    return opp, group, int(ia), int(ib)


def patch_depths(V, faces, group, ia, ib):
    """How far each opposition patch's most protruding triangle sits above its centre along the patch normal: the
    skin's offset from the centre where the patch touches a surface (0 for a flat patch, 1-3 mm for a fingertip)."""
    n, c = J.OPPX.OppositionPreservationTerm._patch_geometry(V, faces, group.faces)
    out = []
    for k in (ia, ib):
        tri = V[faces[group.faces[k]]].mean(1)
        out.append(float(((tri - c[k]) @ n[k]).max().clamp_min(0.)))
    return out


def close_on_chord(src, length, device, steps=CLOSE_STEPS):
    """The hand's fingers re-posed so the first opposition's two patches span the chord, their centres `length` + their skin
    depths apart, each patch keeping its annotated facing relative to the opposition axis, the pose as close to the given one
    as that allows (the wrist is placed rigidly afterwards). Without it the placement centres whatever aperture the hand has
    on the chord, and each contact hovers off its chord end before any slide-out. Returns (src with the closed hand, info) or None."""
    pt = opposition_patches_of(src, device)
    if pt is None:
        return None
    opp, group, ia, ib = pt
    faces = opp.faces
    hand = src['hand']
    th0 = torch.as_tensor(np.asarray(hand['hand_pose'], np.float32).reshape(45), device=device)
    th = th0.clone().requires_grad_(True)

    from fulldexart.scene.native_smplx_hand import finger_vertices
    vertices = finger_vertices(hand, device, J.K.mano_forward)

    def geo(theta):
        V = vertices(theta)
        n, c = J.OPPX.OppositionPreservationTerm._patch_geometry(V, faces, group.faces)
        return V, n, c
    with torch.no_grad():
        V0, n0, c0 = geo(th0)
        dA, dB = patch_depths(V0, faces, group, ia, ib)
        u0 = (c0[ib] - c0[ia]) / (c0[ib] - c0[ia]).norm()
        fa0, fb0 = float(n0[ia] @ u0), float(n0[ib] @ u0)
        ap0 = float((c0[ib] - c0[ia]).norm())
    target = float(length) + dA + dB
    opt = torch.optim.Adam([th], lr=0.02)
    for it in range(int(steps)):
        _V, n, c = geo(th)
        d = c[ib] - c[ia]; L_ = d.norm(); u = d / L_
        if it >= 20 and abs(float(L_) - target) < 2e-4:   # within 0.2 mm of the span: done
            break
        loss = ((L_ - target) / 0.001) ** 2 + 400. * ((n[ia] @ u - fa0) ** 2 + (n[ib] @ u - fb0) ** 2) + 50. * ((th - th0) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _V, n, c = geo(th)
        ap = float((c[ib] - c[ia]).norm())
    hp = th.detach().cpu().numpy().astype(np.float32)
    info = dict(aperture_mm=round(ap0 * 1000, 1), closed_mm=round(ap * 1000, 1), target_mm=round(target * 1000, 1),
                depth_mm=[round(dA * 1000, 1), round(dB * 1000, 1)], pose_change_rad=round(float(np.linalg.norm(hp - th0.cpu().numpy())), 3))
    return dict(src, hand=dict(hand, hand_pose=hp)), info


def squeeze_clamps(info):
    """The re-grip's size clamps on the dimension the opposition closes on only (a radius, or the box's thinnest annotated
    half-extent): a pinch holds a rod narrower than the annotated plate fine; the width is not what the closing spans."""
    out = []
    he = ((info or {}).get('annotated_size') or {}).get('half_extents')
    thin = int(np.argmin(np.asarray(he, float))) if he is not None else None
    for c in (info or {}).get('clamped') or []:
        if c.get('key') == 'radius' or (c.get('key') == 'half_extents' and thin is not None and int(c.get('component', -1)) == thin):
            out.append(c)
    return out


def adherence_mm(R, t, shift, ca, cb, a, b, sense):
    """Mean distance (mm) of the placed opposition's patch centres from the chord ends they were placed on, after the
    slide-out: what the seat's chord energy is credited for vs where the hand actually is."""
    a_, b_ = (a, b) if sense > 0 else (b, a)
    A = R @ ca + t + shift; B = R @ cb + t + shift
    return float(0.5 * (np.linalg.norm(A - a_) + np.linalg.norm(B - b_)) * 1000)


def oriented_facing(part, V, F, pins, reach=FACING_REACH_M):
    """The fraction of painted pins the grasp optimization can match nearby. It pairs a pin with the nearest point among the
    part's faces that oppose the pin's normal (superquadric_material.oriented_projection) and fails only when none opposes
    it; a pad hovering over a thin fin's face whose closest point is on an edge still faces the part. A pin faces the part
    when it touches (< 2 mm) or its oriented match is within `reach`."""
    hand = trimesh.Trimesh(V, F, process=False)
    if hand.volume < 0:
        hand = trimesh.Trimesh(V, F[:, [0, 2, 1]], process=False)
    vn = hand.vertex_normals[pins]
    _c, dist, _t = trimesh.proximity.closest_point(part, V[pins])
    ok = dist < 0.002
    fn, tris = part.face_normals, part.triangles
    for i in np.flatnonzero(~ok):
        ids = np.flatnonzero(fn @ vn[i] < 0)
        if len(ids):
            q = trimesh.triangles.closest_point(tris[ids], np.broadcast_to(V[pins[i]], (len(ids), 3)))
            ok[i] = float(np.linalg.norm(q - V[pins[i]], axis=1).min()) <= reach
    return round(float(ok.mean()), 2)


def place_on_vector(src, V, cA, cB, wrist, a, b, sense, d_ref, roll_deg, device, return_rt=False):
    """The hand's opposition (cA -> cB) onto the chord a -> b (sense +1) or b -> a (sense -1), the approach (pads' midpoint
    -> wrist) onto d_ref rotated by roll_deg about the chord, the pads' midpoint onto the chord's midpoint."""
    u_h = cB - cA; u_h = u_h / np.linalg.norm(u_h)
    axis = (b - a) * sense; axis = axis / np.linalg.norm(axis)
    R1 = Rot.align_vectors(axis[None], u_h[None])[0].as_matrix()
    approach = R1 @ (wrist - 0.5 * (cA + cB))
    approach = approach - (approach @ axis) * axis
    target = d_ref - (d_ref @ axis) * axis
    ang = 0.
    if np.linalg.norm(approach) > 1e-9 and np.linalg.norm(target) > 1e-9:
        a_, t_ = approach / np.linalg.norm(approach), target / np.linalg.norm(target)
        ang = np.arctan2(np.cross(a_, t_) @ axis, a_ @ t_)
    R = Rot.from_rotvec(axis * (ang + np.radians(roll_deg))).as_matrix() @ R1
    t = 0.5 * (a + b) - R @ (0.5 * (cA + cB))
    params = PG.transform_params(src['hand'], 1., R, t, device)
    return (params, R, t) if return_rt else params           # the placed hand's vertices are exactly R @ V + t


def quick_metrics(params, d_free, part, field, exclusion, comfort, side, pins, device, close_fn=None, gate='hand_first', *, return_vertices=False):
    """The cheap pass over every placement (GPU field queries on the hand's vertices): part penetration and non-target
    clearance after the same slide-out along the free direction finish_row uses, the painted pads' mean gap to the part,
    and the wrist's comfort percentile at the stance (the hand's pose and orientation relative to the body). The slide-out
    clears part penetration; under gate 'field' also the field's penetration of the other parts."""
    with torch.no_grad():
        Vt, Jt = placement_forward(params, device)
        if close_fn is not None:                         # penetration / clearance of the closed hand
            Vt = placement_forward(close_fn(params), device)[0]
        d = torch.tensor(np.asarray(d_free, float), dtype=torch.float32, device=device)
        best = None
        for mm in SLIDES_MM:
            Vs = Vt + mm * 1e-3 * d
            pen = float(torch.relu(-field.signed_distance(Vs)).max()) * 1000
            nt = 99.
            if gate == 'field' and exclusion.field is not None:
                nt = float(exclusion.field.signed_distance(Vs).min()) * 1000
            viol = max(0., pen - 2.)                     # the other parts: the hand-first measure (quick_key)
            if gate == 'field':
                viol += max(0., -SF.NON_TARGET_TOL_MM - nt)
            if best is None or viol < best[0] - 1e-9:
                best = (viol, mm, pen, nt)
            if pen <= 2. and (gate != 'field' or nt >= -SF.NON_TARGET_TOL_MM):
                break
        _viol, mm, pen, nt = best
        # The hand-first rule uses only penetration to choose the slide.
        if gate != 'field' and exclusion.field is not None:
            nt = float(exclusion.field.signed_distance(Vt + mm * 1e-3 * d).min()) * 1000
    shift = mm * 1e-3 * np.asarray(d_free, float)
    V = Vt.detach().cpu().numpy().astype(float) + shift
    gap = trimesh.proximity.closest_point(part, V[pins])[1] * 1000
    c = comfort(Jt.detach().cpu().numpy().reshape(-1, 3) + shift, side) if comfort is not None else None
    metrics = dict(penetration_max_mm=round(pen, 2), non_target_clearance_min_mm=round(nt, 2), pads_gap_mean_mm=round(float(gap.mean()), 2),
                slide_mm=mm, comfort_pct=c)
    return (metrics, V) if return_vertices else metrics


def quick_key(q, chord_e, gate='hand_first'):
    """The quick pass's ranking key: (penetration gate, other-parts gate, energy) with the wrist as surprisal."""
    if gate == 'hand_first' and q.get('hf_other_mm') is not None:      # the hand-first reading replaces the field's
        q = dict(q, non_target_clearance_min_mm=99.)
    return (q['penetration_max_mm'] > 2., q['non_target_clearance_min_mm'] < -SF.NON_TARGET_TOL_MM,
            chord_e + wrist_surprisal(q['comfort_pct']) + 0.05 * max(0., q['penetration_max_mm'] - 0.75)
            + 0.1 * max(0., -q['non_target_clearance_min_mm']) + 0.02 * q['pads_gap_mean_mm'])


def gated_prior(comfort_pct):
    """The wrist prior in the seat energy: mild below the 95th percentile, steep above (it steers the orientation once
    discomfort is large enough to matter for plausibility)."""
    if comfort_pct is None:
        return 0.
    c = float(comfort_pct) / 100.
    return 0.25 * c + 6. * max(0., c - 0.95)


def wrist_fields(d, key='comfort_pct'):
    """The wrist scorer's raw terms as fields of a row or placement: stance planning returns a percentile carrying them
    (cost / best / excess in nats, the weight w, the start and goal terms, the stance used); a plain percentile adds nothing."""
    c = d.get(key)
    if c is not None and hasattr(c, 'excess_nats'):
        d.update(wrist_cost_nats=round(c.cost_nats, 4), wrist_best_nats=round(c.best_nats, 4), wrist_excess_nats=round(c.excess_nats, 4),
                 wrist_excess_w=c.w)
    if c is not None and hasattr(c, 'excess_start'):
        r = lambda v: None if v is None else round(float(v), 4)  # noqa: E731
        d.update(wrist_v7_start_excess_nats=r(c.excess_start), wrist_v7_goal_rel_nats=r(getattr(c, 'goal_rel', None)),
                 wrist_v7_goal_cost_nats=r(c.cost_goal), wrist_v7_goal_excess_nats=r(c.excess_goal),
                 wrist_v7_stance=getattr(c, 'stance', None))
    return d


def refine_seat(row, quick_fn, full_fn, surface, Vf, tree, steps=10, radii=(0.003, 0.006), rolls=(-15., 15.), topk=1, log=None,
                qinfo=None, gate='hand_first'):
    """Greedy refinement of a placement on the geometry: candidate moves = the anchor to nearby surface points (rings of
    `radii`; the partner re-found through the new anchor's cone, i.e. its best chord) or the roll by `rolls`; every move
    ranked by the quick pass, the `topk` best fully evaluated, the best one kept when it lowers the seat energy.
    `log` receives the search for the trace: every step's candidate moves with their quick keys (and, via `qinfo`, the
    placed hand), the full evaluations, the accepted move and why the search ended."""
    cur = row
    step = lambda r: dict(anchor=r['anchor'], roll=r['roll'], sense=r.get('axis_sign'), seat_energy=r.get('seat_energy'),  # noqa: E731
                          hand=r.get('hand'), chord=dict(p=r['chord']['p'], q=r['chord']['q']) if r.get('chord') else None)
    trace = [dict(step(cur), start=True)]                  # how the placement moves, step by step
    steps_log, stop = [], f'step cap ({steps}) reached'
    for _ in range(steps):
        a = np.asarray(cur['chord']['p'])
        cand, moves = [], []
        for r in radii:
            idx = [i for i in tree.query_ball_point(a, r) if surface['ok_v'][i]]
            if idx:
                d = np.abs(np.linalg.norm(Vf[idx] - a, axis=1) - r)
                sel = np.asarray(idx)[np.argsort(d)[:8]]
                cand += [(int(i), cur['roll'], None) for i in sel]
                moves += [dict(move=f'anchor ring {r * 1000:.0f} mm') for _i in sel]
        cand += [(cur['anchor'], (cur['roll'] + dr) % 360., None) for dr in rolls]
        moves += [dict(move=f'roll {dr:+.0f} deg') for dr in rolls]
        desc = None
        scored = []
        for (v, roll, sense), mv in zip(cand, moves):
            k = quick_fn(cur, v, roll, sense)
            if k is not None:
                scored.append((k, v, roll, sense, mv))
        if not scored:
            stop = 'no candidate move could be placed'
            if log is not None:
                steps_log.append(dict(cur=_row_summary(cur, gate), candidates=[], evaluated=[], accepted=None, descent=desc))
            break
        scored.sort(key=lambda t: t[0])
        e_cur = seat_energy(cur, cur['chord_energy'], gate)
        best_r = None
        evals = []
        for _k, v, roll, sense, _mv in scored[:max(1, topk)]:
            r2 = full_fn(cur, v, roll, sense)
            if r2 is not None and seat_energy(r2, r2['chord_energy'], gate) < e_cur and \
                    (best_r is None or seat_energy(r2, r2['chord_energy'], gate) < seat_energy(best_r, best_r['chord_energy'], gate)):
                best_r = r2
            evals.append((v, roll, sense, r2))
        if log is not None:
            cs = []
            for rank_, (k_, v, roll, sense, mv) in enumerate(scored):
                se = cur.get('axis_sign') if sense is None else sense
                c_ = dict(mv, v=int(v), roll=round(float(roll) % 360., 2), sense=float(se or 1.), quick_rank=rank_,
                          quick_key=[bool(x) for x in k_[:-1]] + [round(float(k_[-1]), 4)], chord_energy=round(float(surface['total'][v]), 4),
                          evaluated=rank_ < max(1, topk))
                if qinfo is not None:
                    c_['placed'] = qinfo(cur, v, roll, sense)
                cs.append(c_)
            ev = [dict(v=int(v), roll=round(float(roll) % 360., 2), row=_row_summary(r2, gate) if r2 is not None else None)
                  for v, roll, sense, r2 in evals]
            steps_log.append(dict(cur=_row_summary(cur, gate), e_cur=[bool(x) for x in e_cur[:-1]] + [round(float(e_cur[-1]), 4)],
                                  candidates=cs, evaluated=ev, accepted=None if best_r is None else _row_summary(best_r, gate),
                                  descent=desc))
        if best_r is None:
            stop = 'no fully evaluated candidate lowers the seat energy'
            break
        trace.append(step(best_r))
        cur = best_r
    if log is not None:
        log.append(dict(start=_row_summary(row, gate), steps=steps_log, stop=stop, end=_row_summary(cur, gate), moved=len(trace) - 1))
    return dict(cur, refined_steps=len(trace) - 1, refine_trace=trace)


def _jsonable(x):
    """Hand parameter dicts etc. for the trace JSON."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _row_summary(r, gate='hand_first'):
    """A placement row for the trace: its chord, placement, hand, energy term by term and gates."""
    if r is None:
        return None
    terms, gates = seat_energy_terms(r, r.get('chord_energy', 0.), gate)
    keep = ('kind', 'family', 'hand_key', 'anchor', 'roll', 'axis_sign', 'seat_energy', 'chord_energy', 'penetration_max_mm',
            'pads_gap_mean_mm', 'comfort_pct', 'non_target_clearance_min_mm', 'hf_other_mm', 'hf_part_mm', 'contact_area',
            'contact_mode', 'free_clearance_mm', 'slide_mm')
    out = {k: r.get(k) for k in keep if k in r}
    out.update(chord=dict(p=r['chord']['p'], q=r['chord']['q'], length_mm=r['chord'].get('length_mm'), terms=r['chord'].get('terms'))
               if r.get('chord') else None, hand=r.get('hand'), terms=terms, gates=gates,
               opposition=r.get('opposition'), wrench=r.get('wrench'))
    hc = r.get('hand_contact')
    if hc:
        out['hand_contact'] = {k: hc.get(k) for k in ('area_cm2', 'area_vf_cm2', 'best_cm2', 'per_finger_cm2', 'curl_deg', 'closing', 'closed_pose')}
    return out
