"""The other oppositions of a multi-opposition grasp closed onto their own chords, with the wrist where the placement put it.

A placement puts the hand on ONE chord (the first annotated opposition). A quadpod also opposes the thumb to the middle
finger; where that pair lands is whatever the template's pose gives once the first pair is placed. Here, for each other
opposition: a chord near its pads -- the best chord of the affordance field (best_chord: chord energy + midpoint distance /
patch + angle / friction cone + extra length) or, without a field, an antipodal chord through the part found by rays
(ray_chord) -- then the fingers re-posed (hand_pose only) so its two pad centres sit on that chord's ends plus their skin
depths, each pad facing the chord as the annotation faces its pair axis, the first opposition's pads held where they are,
the pose as close to the placement's as that allows, every step projected into the joint bounds.

    close_others(hand, opp, field, mano_forward, device, ...) -> (hand_pose [45] float32, info, targets)
"""
from copy import copy
from functools import partial

import numpy as np
import torch

PATCH = 0.006          # chord_reach.PATCH: the midpoint distance one unit of cost buys
FRICTION_DEG = 40.     # placement.FRICTION_DEG


def group_geometry(opp, V, grp):
    n, c = opp._patch_geometry(V, opp.faces, grp.faces)
    ia, ib = grp.pairs[0]
    return n[ia], n[ib], c[ia], c[ib]


def skin_depth(opp, V, grp, k, n, c):
    tri = V[opp.faces[grp.faces[k]]].mean(1)
    return float(((tri - c) @ n).max().clamp_min(0.))


def best_chord(field, ca, cb, patch=PATCH, friction_deg=FRICTION_DEG):
    """The field's best chord for a pad pair at ca, cb; its ends ordered (end for ca, end for cb)."""
    span = float(np.linalg.norm(cb - ca))
    m2, u2 = 0.5 * (ca + cb), (cb - ca) / max(span, 1e-9)
    dm = np.linalg.norm(field['M'] - m2, axis=1)
    cosang = field['U'] @ u2
    ang = np.arccos(np.clip(np.abs(cosang), 0., 1.))
    longer = np.maximum(0., field['L'] - span) / max(span, 1e-9)
    cost = field['E'] + dm / patch + ang / np.radians(friction_deg) + longer
    j = int(np.argmin(cost))
    uj = field['U'][j] * (1. if cosang[j] >= 0 else -1.)
    a = field['M'][j] - 0.5 * field['L'][j] * uj
    b = field['M'][j] + 0.5 * field['L'][j] * uj
    return a, b, dict(chord=int(field['idx'][j]), cost=round(float(cost[j]), 3), energy=round(float(field['E'][j]), 3),
                      dist_mm=round(float(dm[j]) * 1000, 1), angle_deg=round(float(np.degrees(ang[j])), 1),
                      span_mm=round(span * 1000, 1), chord_mm=round(float(field['L'][j]) * 1000, 1),
                      ok=bool(ang[j] <= np.radians(friction_deg) and dm[j] <= 0.5 * span))


def ray_chord(part, ca, cb, na, nb, patch=PATCH, friction_deg=FRICTION_DEG, n_samples=48, min_len=0.001, max_pad_deg=60., widen=2):
    """Geometry only (no chord field): an antipodal chord through the part for a pad pair. Anchored at the pad nearer the part:
    surface points within `patch` of its closest point, rays into the part along the inward surface normal, the pad's own
    normal and their mean; the first exit wall beyond min_len is the far end. A chord counts when both walls' normals lie
    within the friction cone of it; cost = anchor distance / patch + (near + far wall angles + angle off the pad's facing) /
    cone; chords more than max_pad_deg off the pad's facing are not taken. With none found within `patch`, the search widens
    to widen x patch. Returns (end for ca, end for cb, info) or None. Computed about a local origin (float32 ray engines at
    world coordinates 10 m out)."""
    for k_ in range(int(widen)):
        out = _ray_chord(part, ca, cb, na, nb, patch * (1 + k_), friction_deg, n_samples, min_len, max_pad_deg)
        if out is not None:
            out[2]['radius_mm'] = round(patch * (1 + k_) * 1000, 1)
            return out
    return None


def _ray_chord(part, ca, cb, na, nb, patch, friction_deg, n_samples, min_len, max_pad_deg):
    import trimesh
    org = np.asarray(part.bounds, float).mean(0)
    pm = trimesh.Trimesh(np.asarray(part.vertices, float) - org, np.asarray(part.faces), process=False)
    ca_, cb_ = ca - org, cb - org
    cp, dist, tri = trimesh.proximity.closest_point(pm, np.stack([ca_, cb_]))
    k = int(np.argmin(dist))
    x, pad, n_pad = cp[k], (ca_ if k == 0 else cb_), (na if k == 0 else nb)
    n_pad = n_pad / np.linalg.norm(n_pad)
    cen = pm.triangles_center
    near = np.flatnonzero(np.linalg.norm(cen - x, axis=1) <= patch + 0.002)
    if not len(near):
        near = np.asarray([int(tri[k])])
    sub = pm.submesh([near], append=True)
    pts, fid = trimesh.sample.sample_surface(sub, n_samples, seed=0)
    pts = np.concatenate([x[None], pts]); fn = np.concatenate([pm.face_normals[int(tri[k])][None], sub.face_normals[fid]])
    keep = np.linalg.norm(pts - x, axis=1) <= patch
    pts, fn = pts[keep], fn[keep]
    fn = fn * np.where(((pad - pts) * fn).sum(1) >= 0, 1., -1.)[:, None]     # outward: towards the pad
    cand_o, cand_d, cand_s = [], [], []
    for d_ in (-fn, np.broadcast_to(n_pad, fn.shape), -fn + n_pad[None]):
        d_ = d_ / np.linalg.norm(d_, axis=1, keepdims=True)
        cand_o.append(pts); cand_d.append(d_); cand_s.append(np.arange(len(pts)))
    O, D, S = np.concatenate(cand_o), np.concatenate(cand_d), np.concatenate(cand_s)
    loc, ray_i, tri_i = pm.ray.intersects_location(O + 1e-4 * D, D, multiple_hits=True)
    if not len(loc):
        return None
    t = ((loc - O[ray_i]) * D[ray_i]).sum(1)
    ok = t > min_len
    best = None
    cone = np.radians(friction_deg)
    for r in np.unique(ray_i[ok]):
        m = np.flatnonzero(ok & (ray_i == r))
        m = m[np.argsort(t[m])]
        for j in m[:1]:                                           # the first wall beyond min_len
            q, nq = loc[j], pm.face_normals[tri_i[j]]
            a_far = np.arccos(np.clip(abs(float(nq @ D[r])), 0., 1.))
            a_near = np.arccos(np.clip(float(-fn[S[r]] @ D[r]), -1., 1.))
            a_pad = np.arccos(np.clip(float(n_pad @ D[r]), -1., 1.))
            if a_far > cone or a_near > cone or a_pad > np.radians(max_pad_deg):
                continue
            c = np.linalg.norm(O[r] - x) / PATCH + (a_far + a_near + a_pad) / cone
            if best is None or c < best[0]:
                best = (c, O[r], q, a_far, a_near, a_pad)
    if best is None:
        return None
    c, s0, q, a_far, a_near, a_pad = best
    e0, e1 = s0 + org, q + org
    a, b = (e0, e1) if k == 0 else (e1, e0)
    return a, b, dict(mode='ray', anchor='AB'[k], anchor_dist_mm=round(float(dist[k]) * 1000, 1), cost=round(float(c), 3),
                      span_ref_mm=None,
                      end_dist_mm=round(float(np.linalg.norm(s0 - x)) * 1000, 1), chord_mm=round(float(np.linalg.norm(q - s0)) * 1000, 1),
                      angle_deg=round(float(np.degrees(a_pad)), 1), wall_deg=[round(float(np.degrees(a_near)), 1), round(float(np.degrees(a_far)), 1)],
                      energy=None, ok=True)


def _closing_loss(V, opp, targets, hold, w_face, w_hold, collide, fingers):
    loss = V.new_zeros(())
    errors = [loss]
    for g, (tA, tB, uc, fa, fb) in targets.items():
        na, nb, ca, cb = group_geometry(opp, V, opp.groups[g])
        eA, eB = (ca - tA).norm(), (cb - tB).norm()
        errors.extend((eA, eB))
        loss = loss + (eA / 0.001) ** 2 + (eB / 0.001) ** 2 + w_face * ((na @ uc - fa) ** 2 + (nb @ uc - fb) ** 2)
    for g, (hA, hB) in hold.items():
        _na, _nb, ca, cb = group_geometry(opp, V, opp.groups[g])
        loss = loss + w_hold * (((ca - hA).norm() / 0.001) ** 2 + ((cb - hB).norm() / 0.001) ** 2)
    over = fover = errors[0]
    if collide is not None:
        dep = torch.relu(-collide['field'].signed_distance(V).reshape(-1) - float(collide.get('allow', 1e-3)))
        loss = loss + float(collide.get('w', 10.)) * (dep / 0.001).pow(2).sum()
        over = dep.max()
    if fingers is not None:
        model = fingers['model']
        vertices = V.reshape(-1, 3)
        depths = model.depths(vertices)
        if depths:
            ex = [torch.relu(d - float(fingers.get('allow', 1e-3))) / 0.001 for d in depths.values()]
            penalty = sum(e.pow(2).max() + e.pow(2).mean() for e in ex)
            loss = loss + float(fingers.get('w', 10.)) * penalty
            fover = torch.stack([e.max() for e in ex]).max()
    return loss, torch.stack((torch.stack(errors).max(), over, fover)).detach()


def _pair_gradient(points, triangles, nskin, allow, weight):
    """Differentiate one directed pair at its actual sample count."""
    from fulldexart.grasp_synthesis.grasp_taxonomy.primitive_sdf import closest_mesh_points

    with torch.enable_grad():
        points = points.detach().requires_grad_()
        triangles = triangles.detach().requires_grad_()
        q, face = closest_mesh_points(points.float(), triangles, chunk=256)
        depth = (points - q).norm(dim=-1) * (face < nskin)
        e = torch.relu(depth - allow) / 0.001
        loss = weight * (e.pow(2).max() + e.pow(2).mean())
        dp, dt = torch.autograd.grad(loss, (points, triangles))
        return dp, dt, e.detach().max()


def _surface_replay(model, sample):
    """Capture the skin and cap construction and its derivative once for all contacts."""
    def geometry(v):
        surfaces = model.surfaces(v.reshape(-1, 3))
        return tuple(x for points, tris, _, _ in surfaces.values() for x in (points, tris))

    with torch.cuda.device(sample.device):
        return torch.cuda.make_graphed_callables(geometry, (sample.detach().clone().requires_grad_(),), num_warmup_iters=2)


def _finger_gradient(V, fingers, cache):
    """Use the same directed contacts and reductions as FingerSurfaceCollision.depths."""
    from fulldexart.priors.models.fastgraph import Graphed

    model = fingers['model']
    hits = model.replay_hits(V.reshape(-1, 3), cache['mask'])
    if not hits:
        return torch.zeros_like(V), V.new_zeros(())
    with torch.enable_grad():
        v = V.detach().requires_grad_()
        if 'surface' not in cache:
            cache['surface'] = _surface_replay(model, v)
        data = iter(cache['surface'](v))
        surfaces = {name: (next(data), next(data), len(faces)) for name, (faces, _) in model.parts.items()}
    outputs, gradients, errors = [], [], []
    for name, (points, _, _) in surfaces.items():
        for other, (_, tris, nskin) in surfaces.items():
            ids = hits.get((name, other))
            if ids is None:
                continue
            key = ('pair', nskin, len(tris))
            if key not in cache:
                pair = partial(_pair_gradient, nskin=nskin, allow=float(fingers.get('allow', 1e-3)),
                               weight=float(fingers.get('w', 10.)))
                cache[key] = Graphed(pair, 'closing pair', min_calls=6)
            graph = cache[key]
            with torch.enable_grad():
                selected = points[torch.as_tensor(ids, device=V.device)]
            # Bound graph memory on unusual contact distributions.
            fn = graph if len(ids) <= 128 else graph.fn
            dp, dt, error = fn(selected.detach(), tris.detach())
            outputs.extend((selected, tris))
            gradients.extend((dp, dt))
            errors.append(error)
    return torch.autograd.grad(outputs, v, gradients)[0], torch.stack(errors).max()


def _closing_replay(cache, opp, targets, hold, w_face, w_hold, collide, fingers):
    """One cache per placement template with fixed geometry and weights."""
    from fulldexart.priors.models.fastgraph import Graphed

    if 'mask' not in cache:
        cache['mask'] = Graphed(fingers['model'].contact_mask, 'closing contacts')
    anchors = torch.stack([p for t in targets.values() for p in t[:3]] + [p for h in hold.values() for p in h])
    facing = tuple((g, t[3], t[4]) for g, t in targets.items())
    held = tuple(hold)
    field = collide['field']
    key = (field, getattr(field, '_fine', None), facing, held)
    if key not in cache:
        @torch.enable_grad()
        def gradient(v, points, finger_grad):
            v = v.detach().requires_grad_()
            it = iter(points.unbind())
            goals = {g: (next(it), next(it), next(it), fa, fb) for g, fa, fb in facing}
            fixed = {g: (next(it), next(it)) for g in held}
            loss, metrics = _closing_loss(v, opp, goals, fixed, w_face, w_hold, collide, None)
            # The finger term is last in the forward pass and first into V in backward.
            return torch.autograd.grad((loss, v), v, (None, finger_grad))[0], metrics
        cache[key] = Graphed(gradient, 'closing gradient')

    def evaluate(V):
        fg, fover = _finger_gradient(V, fingers, cache)
        grad, metrics = cache[key](V, anchors, fg)
        metrics[2] = fover
        return grad, metrics
    return evaluate


def close_others(hand, opp, field, mano_forward, device, select, bounds=None, facing_ref=None, steps=300, lr=0.02,
                 w_face=400., w_hold=1., w_reg=50., tol_m=2e-4, which=None, part=None, collide=None, fingers=None, replays=None):
    """hand: placed MANO params (global_orient, transl, hand_pose, ...). opp: OppositionPreservationTerm with every group.
    select 'best': each closed group's chord from field = dict(idx, M, U, E, L) of usable chords (world, best_chord);
    select 'ray': from the part's own geometry (ray_chord on `part`; a group with none stays as placed). facing_ref: per
    group (fa, fb) pad-normal . pair-axis facings to keep (default: the given hand's own). which: groups to close (default
    every group after the first).
    collide: dict(field=<the object's SceneCollision>, w=W, allow=m): every hand vertex deeper in the object than `allow`
    costs W per mm squared, and the closing stops early only once no vertex is more than 0.1 mm deeper than that
    (info['deepest_mm']: the deepest vertex at the end).
    fingers: dict(model=<finger_surface_collision.FingerSurfaceCollision>, w=WF, allow=m): finger-on-finger overlap deeper
    than `allow` costs WF per mm squared (worst + mean per finger pair, as that model's loss), and the early stop also waits
    for it (info['finger_mm']: the deepest overlap at the end).
    replays: optional CUDA cache private to one placement template, with fixed bounds, loss weights and geometry.
    Returns (hand_pose, info, targets) with info per closed group."""
    groups = opp.groups
    which = list(range(1, len(groups))) if which is None else list(which)
    th0 = torch.as_tensor(np.asarray(hand['hand_pose'], np.float32).reshape(45), device=device)

    from fulldexart.scene.native_smplx_hand import finger_vertices
    V_of = finger_vertices(hand, device, mano_forward)
    with torch.no_grad():
        V0 = V_of(th0)
        hold = {}
        targets, info = {}, {}
        for g, grp in enumerate(groups):
            if g not in which:
                _na, _nb, ca, cb = group_geometry(opp, V0, grp)
                hold[g] = (ca.clone(), cb.clone())
        for g in which:
            grp = groups[g]
            na, nb, ca, cb = group_geometry(opp, V0, grp)
            ia, ib = grp.pairs[0]
            dA, dB = skin_depth(opp, V0, grp, ia, na, ca), skin_depth(opp, V0, grp, ib, nb, cb)
            u0 = (cb - ca) / (cb - ca).norm()
            fa, fb = (facing_ref[g] if facing_ref is not None else (float(na @ u0), float(nb @ u0)))
            ci_ = None
            args_ = [x.cpu().numpy().astype(float) for x in (ca, cb, na, nb)]
            if select == 'ray':
                ci_ = ray_chord(part, *args_)
                if ci_ is None:
                    info[g] = dict(name=grp.name, chord=None, skipped='no antipodal chord through the part at its pads')
                    continue
            a, b, ci = ci_ if ci_ is not None else best_chord(field, ca.cpu().numpy().astype(float), cb.cpu().numpy().astype(float))
            uc = (b - a) / np.linalg.norm(b - a)
            tA = torch.as_tensor(a - dA * uc, dtype=torch.float32, device=device)   # the pad centre sits its skin depth off the surface
            tB = torch.as_tensor(b + dB * uc, dtype=torch.float32, device=device)
            targets[g] = (tA, tB, torch.as_tensor(uc, dtype=torch.float32, device=device), fa, fb)
            info[g] = dict(name=grp.name, chord=ci, depth_mm=[round(dA * 1000, 1), round(dB * 1000, 1)], facing_ref=[round(fa, 3), round(fb, 3)],
                           start_off_mm=[round(float((ca - tA).norm()) * 1000, 1), round(float((cb - tB).norm()) * 1000, 1)],
                           start_facing=[round(float(na @ targets[g][2]), 3), round(float(nb @ targets[g][2]), 3)])
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr)
    replay = None
    if (replays is not None and th.is_cuda and bounds is not None and targets and fingers is not None
            and len(fingers['model'].parts) > 1 and collide and getattr(collide['field'], '_grid', None) is not None):
        if 'project' not in replays:
            from fulldexart.priors.models.fastgraph import Graphed

            local = copy(bounds)
            local.basis, local.lower, local.upper = (x.to(th) for x in (bounds.basis, bounds.lower, bounds.upper))
            replays['project'] = Graphed(local.project, 'closing bounds')
        replay = _closing_replay(replays, opp, targets, hold, w_face, w_hold, collide, fingers)
    it = 0
    for it in range(int(steps)):
        V = V_of(th)
        reg = w_reg * ((th - th0) ** 2).sum()
        with torch.no_grad():
            result = replay(V.detach()) if replay else None
        if result is None:
            loss, metrics = _closing_loss(V, opp, targets, hold, w_face, w_hold, collide, fingers)
        else:
            grad, metrics = result
        if it >= 20:
            worst, over, fover = metrics.tolist()
            if worst < tol_m and over < 1e-4 and fover * 0.001 < 1e-4:
                break
        opt.zero_grad()
        if result is None:
            (reg + loss).backward()
        else:
            torch.autograd.backward((reg, V), (None, grad))
        opt.step()
        if bounds is not None:
            with torch.no_grad():
                th.copy_(replays['project'](th) if replay else bounds.project(th))
    with torch.no_grad():
        V = V_of(th)
        for g, (tA, tB, uc, fa, fb) in targets.items():
            na, nb, ca, cb = group_geometry(opp, V, groups[g])
            info[g].update(end_off_mm=[round(float((ca - tA).norm()) * 1000, 1), round(float((cb - tB).norm()) * 1000, 1)],
                           end_facing=[round(float(na @ uc), 3), round(float(nb @ uc), 3)])
        for g, (hA, hB) in hold.items():
            _na, _nb, ca, cb = group_geometry(opp, V, groups[g])
            info.setdefault('held', {})[g] = [round(float((ca - hA).norm()) * 1000, 2), round(float((cb - hB).norm()) * 1000, 2)]
        if collide is not None:
            info['deepest_mm'] = round(float(torch.relu(-collide['field'].signed_distance(V).reshape(-1)).max()) * 1000, 2)
        if fingers is not None:
            info['finger_mm'] = round(max((float(d.max()) for d in fingers['model'].depths(V.reshape(-1, 3)).values()), default=0.) * 1000, 2)
    hp = th.detach().cpu().numpy().astype(np.float32)
    info['steps'] = it + 1
    info['pose_change_rad'] = round(float(np.linalg.norm(hp - th0.cpu().numpy())), 3)
    return hp, info, {g: (t[0].cpu().numpy(), t[1].cpu().numpy()) for g, t in targets.items()}
