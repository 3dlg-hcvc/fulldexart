"""Grasp optimization: the hand of a grasp placement fitted to the part's actual geometry.

The hand starts at its seed grasp (wrist placed on the grasp chord, fingers from the template) and its finger pose, wrist
orientation and translation are optimized against the actual meshes; no primitive or proxy geometry enters the objective.
Terms: the template's painted contact pins on the part (oriented projection), the template's oppositions held on antipodal
surface points, the contacts driving the part along its motion (directional contact) and the contact-patch task term, collision
with the object's field and with the grasped part's own mesh, the part inside the hand (object in hand), clearance from the
other parts (non-target contact), self-collision and finger interpenetration, the posture prior towards the template, the pose
prior, the anatomical joint bounds, the seat anchor (each opposition patch held near its grasp chord's end) and the finger
touch term (every painted finger closes onto the part). Writes the trace of hand states (joint_grasp_trace.npz / .json) and
the feasibility decision.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# optimizer schedule
STEPS = 340                  # steps before the plateau test starts
MAX_STEPS = 1000             # longest run while the loss still falls
PLATEAU_WINDOW = 60          # the run stops when the loss fell by less than PLATEAU_REL over this many steps
PLATEAU_REL = 0.005
TRACE_STRIDE = 5             # a hand state is recorded every TRACE_STRIDE steps
# objective
DRIVE_WEIGHT = 8.            # directional contact: at least one contact pushes the part along its motion
OBJECT_IN_HAND_WEIGHT = 4000.
OBJECT_IN_HAND_SAMPLES = 4000
PART_MESH_COLLISION = 32000.
FINGER_TOUCH = 200000.
TOUCH_MARGIN = 0.0005        # gap the finger touch term leaves unpenalised (m)
COLLISION_SCALE = 4.         # the object-field collision term (8000 x depth^2) x this
COLLISION_MARGIN = 0.0005    # clearance the object-field collision term keeps (m)
POSTURE_SCALE = 0.3          # the posture prior (finger rotations towards the template) x this
PATCH_WEIGHT = 8.            # contact-patch task term: weight
PATCH_TARGET = 0.            # contact-patch task term: the best finger's patch drive is asked to reach this
PATCH_GATE_M = 0.003         # contact-patch task term: a hand vertex counts as touching the moving part within this distance
CULL_M = 0.03                # nearest-surface search: triangles near the query points first (identical result, faster)
CHUNK = 4096


def nearest_surface(PSDF, P, tris, normals):
    """Closest points on a mesh. Only the triangles whose box meets the points' box grown by CULL_M are searched first; every
    triangle nearer than CULL_M to a point is among them, so a closest point found within CULL_M is the global one (the triangle
    order is kept, so ties resolve as in the full search); points farther than CULL_M are searched over the whole mesh."""
    import torch
    if not len(P):
        return PSDF.nearest_surface_mesh(P, tris, normals, chunk=CHUNK)
    lo = P.detach().min(0).values - CULL_M
    hi = P.detach().max(0).values + CULL_M
    k = ((tris.max(1).values >= lo) & (tris.min(1).values <= hi)).all(1)
    if not bool(k.any()):
        return PSDF.nearest_surface_mesh(P, tris, normals, chunk=CHUNK)
    cl, n, sg = PSDF.nearest_surface_mesh(P, tris[k], normals[k], chunk=CHUNK)
    far = (P - cl).norm(dim=-1).detach() > CULL_M
    if bool(far.any()):
        c2, n2, s2 = PSDF.nearest_surface_mesh(P, tris, normals, chunk=CHUNK)
        cl = torch.where(far[:, None], c2, cl)
        n = torch.where(far[:, None], n2, n)
        sg = torch.where(far, s2, sg)
    return cl, n, sg


def _replay_scalar(fn):
    """Replay one scalar loss and its input gradients together.

    Each term enters the final sum with unit weight. Capture any other weight
    inside fn to preserve the original order of floating point operations.
    """
    import torch
    from fulldexart.priors.models.fastgraph import Graphed

    @torch.enable_grad()
    def evaluate(*args):
        inputs = tuple(x.detach().requires_grad_() for x in args)
        loss = fn(*inputs)
        return (loss.detach(), *torch.autograd.grad(loss, inputs))

    graph = Graphed(evaluate, 'fit ' + fn.__name__)

    class Term(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            loss, *gradients = graph(*args)
            ctx.save_for_backward(*gradients)
            return loss

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, upstream):
            return tuple(upstream * g for g in ctx.saved_tensors)

    return Term.apply


def fit(source, episode, candidate_id, output, device, seat_anchor=None, bounds_frame='bone', rigid_group=True,
        contact_patch_weight=PATCH_WEIGHT, seed=0, cache_fields=True, coarse_cache=None):
    """Optimize the seated hand of `source` (a fitting source: hand, grasp template, pins, part meshes and fields) in episode
    folder `episode`; writes the trace into `output`. seat_anchor: dict(centres=fn(v) -> [k, 3] opposition patch centres,
    targets=[k, 3], radius_m, weight) or None. bounds_frame: frame of the anatomical joint bounds ('bone' or 'mano').
    rigid_group: the grasped part's whole rigid group is the target of the non-target contact term. contact_patch_weight: weight
    of the contact-patch task term (0: off). seed: seed of the object-in-hand surface samples."""
    import torch
    import trimesh
    from fulldexart.grasp_synthesis.winding import inside as inside_mesh
    from fulldexart.grasp_synthesis.nearest import detached_surface
    from smplx.lbs import batch_rodrigues
    from fulldexart.scene import joint_grasp_optimizer as J
    from fulldexart.scene.surface_projection import project_pins
    from fulldexart.grasp_synthesis.opposition_contact_tracking import motion_velocity, select_pair
    from fulldexart.scene.native_smplx_hand import episode_context, bind_seed, fit_vertices
    from fulldexart.scene.hand_joint_bounds import HandJointBounds
    from fulldexart.scene.finger_surface_collision import FingerSurfaceCollision
    from fulldexart.scene.non_target_contact import NonTargetContact
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    native_context = source.get('native_smplx_hand') or episode_context(episode)
    source = dict(source)
    source['hand'] = bind_seed(source['hand'], native_context, device)
    hand = source['hand']
    g = source['grasp']
    hp = tensor(hand['hand_pose']).clone().requires_grad_()
    go = tensor(hand['global_orient']).clone().requires_grad_()
    tr = tensor(hand['transl']).clone().requires_grad_()
    go0 = go.detach().clone()
    params = dict(betas=tensor(hand['betas']), scale=1., is_rhand=bool(hand['is_rhand']), native_smplx_hand=native_context)
    anatomy = HandJointBounds(SimpleNamespace(params=hand, K=J.K), frame=bounds_frame)

    def forward(hp, go, tr):
        return J.K.mano_forward(dict(params, hand_pose=hp, global_orient=go, transl=tr), device)[0]
    initial = forward(hp, go, tr).detach()
    fit_hand = fit_vertices(native_context, params["is_rhand"], (hp, go, tr))
    with torch.no_grad():
        if not torch.equal(initial, fit_hand(hp, go, tr)):
            print("Hand geometry mismatch, using original forward", flush=True)
            fit_hand = forward
    faces_np = J.K.mano_faces(hand, device)
    faces = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    taxonomy = J.K.mano_faces({'is_rhand': True}, device)
    opposition_faces = taxonomy if params['is_rhand'] else taxonomy[:, [0, 2, 1]]
    pins = torch.as_tensor(source['pins'], dtype=torch.long, device=device)
    authored = tensor(g['params']['hand_pose']).reshape_as(hp)
    if bool(g['params'].get('is_rhand', True)) != params['is_rhand']:
        authored = (authored.reshape(-1, 3) * tensor([1, -1, -1])).reshape_as(hp)
    authored_rot = batch_rodrigues(authored.reshape(-1, 3)).detach()
    mesh = trimesh.Trimesh(source['fit_vertices'], source['fit_faces'], process=False)
    tris, normals = J.PSDF.mesh_tris(mesh.vertices, mesh.faces, device)
    opposition = J.OPPX.OppositionPreservationTerm.build(initial, g.get('virtual_fingers'), g.get('oppositions'),
                                                         J.K.contact_faces_of(g.get('contact_groups')), J.HR.region_of_vertex(),
                                                         opposition_faces, np.eye(3), device=device)
    # self-collision against the template's own surface at the actor's shape, in canonical orientation
    with torch.no_grad():
        reference = J.K.mano_forward(dict(params, hand_pose=authored, global_orient=torch.zeros_like(go),
                                          transl=torch.zeros_like(tr)), device)[0]
    penetration = FingerSurfaceCollision(faces_np, J.K._finger_of_vertex(), device)
    self_collision = J.K._SelfCollisionTerm(reference, device)
    optimizer = torch.optim.Adam([{'params': [hp, go], 'lr': .002}, {'params': [tr], 'lr': .00015}])
    # the fit's hand stays at its grasp: full resolution only around the seed's contact
    exclusion = NonTargetContact(episode, source.get('row', {}).get('feature_pid'), device, output if cache_fields else None,
                                 focus=initial[pins].mean(0).detach().cpu().numpy(), rigid_group=rigid_group,
                                 coarse_cache=coarse_cache)
    pair_cache = {}
    states = []
    vertices_trace = []
    poses = []
    orients = []
    translations = []
    # object in hand: part surface samples inside the hand (generalized winding number of the hand mesh, |w| > 0.5) pull the
    # nearest hand surface point onto them until they are out (a thin part can pass between hand vertices into the palm)
    oih_pts = None
    if source.get('collision_vertices') is not None:
        _pm = trimesh.Trimesh(np.asarray(source['collision_vertices'], float), np.asarray(source['collision_faces']), process=False)
        _s, _ = trimesh.sample.sample_surface_even(_pm, OBJECT_IN_HAND_SAMPLES, seed=seed)
        oih_pts = torch.as_tensor(np.asarray(_s), dtype=torch.float32, device=device)
    # part mesh collision: hand points inside the grasped part's own mesh (winding number > 0.5) are pushed out
    _pv = torch.as_tensor(np.asarray(source['collision_vertices'], float), dtype=torch.float32, device=device)
    _pf = torch.as_tensor(np.asarray(source['collision_faces'], np.int64), dtype=torch.long, device=device)
    pmc = dict(T=_pv[_pf])
    pmc['tris'], pmc['normals'] = J.PSDF.mesh_tris(np.asarray(source['collision_vertices'], float),
                                                   np.asarray(source['collision_faces']), device)

    def in_part(dense):
        """Depth of the hand points inside the grasped part's mesh (the inside test without gradient), or None."""
        with torch.no_grad():
            m = inside_mesh(dense, pmc['T'], 128)
        if not bool(m.any()):
            return None
        if dense.is_cuda:
            closest, _, _ = detached_surface(dense[m], pmc['tris'], pmc['normals'])
        else:
            closest, _, _ = nearest_surface(J.PSDF, dense[m], pmc['tris'], pmc['normals'])
        return (dense[m] - closest.detach()).norm(dim=-1) + .0005
    # finger touch: each finger carrying painted pins, by the soft maximum of its pins' gaps
    _region = np.asarray(J.HR.region_of_vertex())
    _for = {r: (0 if r <= 2 else 1 + (r - 3) // 3) if r <= 14 else 5 for r in range(17)}   # thumb, index, middle, ring, little, palm
    _fid = np.array([_for[int(_region[p_])] for p_ in np.asarray(source['pins'], int)])
    ftg = [torch.as_tensor(np.flatnonzero(_fid == f_), dtype=torch.long, device=device) for f_ in sorted(set(_fid.tolist()))]

    def finger_gaps(dpin):
        """Per finger with painted pins: the soft maximum (0.5 mm temperature) of its pins' gaps."""
        return torch.stack([.0005 * (torch.logsumexp(dpin[g_] / .0005, 0) - float(np.log(len(g_)))) for g_ in ftg])

    def object_in_hand(v):
        """(part samples inside the hand, their distance to the nearest hand point); the inside test without gradient."""
        with torch.no_grad():
            c0 = v.mean(0)
            near = oih_pts[(oih_pts - c0).norm(dim=1) < .15]
            if not len(near):
                return near, None
            inside = near[inside_mesh(near, v[faces], 512, unsigned=True)]
        if not len(inside):
            return inside, None
        dense_h = torch.cat([v, v[faces].mean(1)])
        loc = dense_h.mean(0, keepdim=True)
        d = torch.cdist(inside - loc, dense_h - loc).min(1).values
        return inside, d
    anchor_t = tensor(seat_anchor['targets']) if seat_anchor else None
    # contact-patch task term: the grasp selection's grip measure, smooth in the distances
    pdr = None
    if contact_patch_weight and source.get('articulation_context') is not None:
        from fulldexart.pipeline import finger_drive as GD
        _pm_, _M_ = GD.episode_part(Path(episode))
        pdr = dict()
        pdr['tris'], pdr['normals'] = J.PSDF.mesh_tris(np.asarray(_pm_.vertices, float), np.asarray(_pm_.faces), device)
        pdr['R'] = tensor(_M_[1:, :3, :3])
        pdr['t'] = tensor(_M_[1:, :3, 3])
        pdr['onehot'] = torch.nn.functional.one_hot(torch.as_tensor(np.asarray(GD.finger_of_vertex()), dtype=torch.long,
                                                                    device=device), 6).float()
        with torch.no_grad():
            _n0 = J.K._vertex_normals(initial, faces)
            pdr['sign'] = -1. if float((_n0 * (initial - initial.mean(0))).sum(-1).mean()) < 0 else 1.
        print(f"   contact-patch task term: part {len(_pm_.faces)} faces, {len(_M_)} motion frames, target {PATCH_TARGET:+.2f} "
              f"weight {contact_patch_weight:g}", flush=True)

    def pdr_eval(v):
        """Per finger, the weighted mean drive of its contacts (push along the inward normal . the part's start velocity);
        the loss asks the best finger's drive to reach PATCH_TARGET."""
        cl, nrm, _ = detached_surface(v, pdr['tris'], pdr['normals'])
        cl = cl.detach()
        nrm = nrm.detach()
        d = (v - cl).norm(dim=-1)
        hnv = J.K._vertex_normals(v, faces).detach() * pdr['sign']
        n = torch.where(((nrm * hnv).sum(-1) > 0)[:, None], -nrm, nrm)
        dk = torch.einsum('nj,kij->kni', cl, pdr['R']) + pdr['t'][:, None] - cl[None]
        nd = dk.norm(dim=-1)
        okk = nd >= .001
        first = okk.float().argmax(0)
        moving = okk.any(0)
        ar = torch.arange(len(cl), device=cl.device)
        vel = dk[first, ar] / nd[first, ar].clamp_min(1e-9)[:, None]
        drive = -(n * vel).sum(-1)
        w = torch.sigmoid((PATCH_GATE_M - d) / .0003) * moving / (d + .0005)
        den = (pdr['onehot'] * w[:, None]).sum(0)
        per = (pdr['onehot'] * (w * drive)[:, None]).sum(0) / (den + 1e-9)
        has = (pdr['onehot'] * ((d.detach() <= PATCH_GATE_M) & moving)[:, None]).sum(0) > 0
        # Empty contact sets have zero loss and zero gradient.
        best = per.masked_fill(~has, -torch.inf).max()
        best = torch.where(has.any(), best, best.new_full((), PATCH_TARGET))
        return float(contact_patch_weight) * torch.relu(PATCH_TARGET - best).square()

    use_graphs = hp.is_cuda and max(STEPS, MAX_STEPS) >= 80

    def preserved(v, orient):
        frame = (batch_rodrigues(orient.reshape(1, 3))[0] @ batch_rodrigues(go0.reshape(1, 3))[0].T).T
        a, b = opposition.losses(v, frame)
        return 2 * a + .1 * b

    def clearance(v):
        return 15000 * self_collision.loss(v, static=use_graphs)

    def seat_loss(v):
        drift = (seat_anchor['centres'](v) - anchor_t).norm(dim=1)
        excess = torch.relu(drift - float(seat_anchor['radius_m']))
        return float(seat_anchor['weight']) * excess.square().sum()

    mask_graph = None
    project = anatomy.project
    if use_graphs:
        from fulldexart.priors.models.fastgraph import Graphed
        project = Graphed(project, 'fit anatomy')
        if len(penetration.parts) > 1:
            mask_graph = Graphed(penetration.contact_mask, 'fit finger contacts')
        if seat_anchor:
            seat_loss = _replay_scalar(seat_loss)
        if opposition is not None:
            preserved = _replay_scalar(preserved)
        if pdr is not None:
            pdr_eval = _replay_scalar(pdr_eval)
        clearance = _replay_scalar(clearance)

    def object_loss(points):
        return source['whole_collision'].loss(points, 8000. * float(COLLISION_SCALE), float(COLLISION_MARGIN))

    def excluded_loss(v):
        return exclusion.loss(v, faces)

    if use_graphs and getattr(source['whole_collision'], '_grid', None) is not None:
        object_loss = _replay_scalar(object_loss)
    if use_graphs and getattr(exclusion.field, '_grid', None) is not None:
        excluded_loss = _replay_scalar(excluded_loss)

    # Pair targets are constant between refreshes. Keep both their CPU values
    # for correspondence tracking and their device values for the objective.
    context = source.get('articulation_context')
    if context is not None:
        axis_t, origin_t = tensor(context['axis']), tensor(context['origin'])
    pairs = []
    if opposition is not None:
        for gi, group in enumerate(opposition.groups):
            for pi, indices in enumerate(group.pairs):
                angle = 150 if len(group.faces) == 2 else max(0, float(torch.rad2deg(
                    torch.acos(group.normal_dot0[pi].clamp(-1, 1)))) - 15)
                pairs.append(((gi, pi), torch.as_tensor(indices, device=device, dtype=torch.long), angle))

    # Surface patches have fixed topology. The solver only changes their
    # vertices. Keep the host correspondence refresh outside the replay.
    patch_groups = tuple(dict.fromkeys(key[0] for key, _, _ in pairs))

    def replay_geometry(fn, *extra_inputs):
        if use_graphs:
            try:
                with torch.cuda.device(initial.device):
                    samples = (initial.clone().requires_grad_(), *extra_inputs)
                    replay = torch.cuda.make_graphed_callables(fn, samples, num_warmup_iters=2)
                return lambda *args: replay(*args) if torch.is_grad_enabled() else fn(*args)
            except RuntimeError as exc:
                print(f"Fit {fn.__name__} running eagerly ({str(exc).splitlines()[0]})", flush=True)
        return fn

    def patch_for(group):
        def geometry(vertices):
            return opposition._patch_geometry(vertices, opposition.faces, group.faces)
        return replay_geometry(geometry)

    def pin_normals(v):
        return J.K._vertex_normals(v, faces)[pins]

    def finger_touch(v, q):
        gaps = finger_gaps((v[pins] - q).norm(dim=-1))
        touch = float(FINGER_TOUCH) * torch.relu(gaps - float(TOUCH_MARGIN)).square().sum()
        return gaps, touch

    def posture_loss(pose):
        rotations = batch_rodrigues(pose.reshape(-1, 3))
        dev = (rotations - authored_rot).square().sum(dim=(-1, -2)) * .5
        return 5 * float(POSTURE_SCALE) * dev.mean()

    if use_graphs:
        pin_normals = replay_geometry(pin_normals)
        finger_touch = replay_geometry(finger_touch, initial[pins])
        posture_loss = _replay_scalar(posture_loss)

    # Keep the groups separate so their vertex gradients accumulate in the
    # same order, including when multiple groups share vertices.
    patch_eval = {gi: patch_for(opposition.groups[gi]) for gi in patch_groups}

    def targets(key, pc, pn, angle, refresh):
        if refresh or key not in pair_cache:
            prev = pair_cache[key][0] if key in pair_cache else None
            pq, normal = select_pair(mesh, pc.detach().cpu().numpy(), pn.detach().cpu().numpy(),
                                     prev, angle, motion_context=context)
            drive = None
            if context is not None:
                a, b = (normal * motion_velocity(pq, context)).sum(-1)
                drive = float(max(min(a, -b), min(-a, b)))
            pair_cache[key] = pq, tensor(pq), tensor(normal), drive
        return pair_cache[key]

    def terms(step, record=False, update=True):
        from fulldexart.scene.manipulation_contact_objectives import motion_drive_cos, opposition_motion_cos
        v = fit_hand(hp, go, tr)
        zero = v.sum() * 0
        hn = pin_normals(v)
        q, ids = project_pins(mesh, v[pins].detach().cpu().numpy(), hn.detach().cpu().numpy(),
                              distance_weight=20000., normal_weight=1.)
        q = tensor(q)
        on = tensor(mesh.face_normals[ids])
        contact = (v[pins] - q).square().sum(-1).mean()
        gaps, touch = finger_touch(v, q)
        incidence = (1 + (hn * on).sum(-1)).square().mean()
        paired = pair_normal = hand_opposition = zero
        motion_pairs = []
        motion_surfaces = []
        refresh = update and step % 5 == 0
        old_ls, old_ns = [], []
        if opposition is not None:
            ls, ns = [], []
            geometry = {gi: fn(v) for gi, fn in patch_eval.items()}
            for key, indices, angle in pairs:
                pn, pc = geometry[key[0]]
                centers, normals_ = pc[indices], pn[indices]
                # The trace describes the pose BEFORE refreshing correspondences.
                # Only these two terms depend on the previous targets.
                if record and refresh:
                    with torch.no_grad():
                        _, oq, onorm, drive = pair_cache[key]
                        old_ls.append((centers - oq).square().sum(-1).mean())
                        old_ns.append((1 + (normals_ * onorm).sum(-1)).square().mean())
                _, pq, pnormal, new_drive = targets(key, centers, normals_, angle, refresh)
                ls.append((centers - pq).square().sum(-1).mean())
                ns.append((1 + (normals_ * pnormal).sum(-1)).square().mean())
                if context is not None:
                    motion_pairs.append(opposition_motion_cos(pc[indices], axis_t, origin_t,
                                                              context['delta'], context['joint_type']))
                    motion_surfaces.append(drive if record and refresh else new_drive)
            if ls:
                paired = torch.stack(ls).mean()
                pair_normal = torch.stack(ns).mean()
            hand_opposition = preserved(v, go)
        dense = torch.cat([v, v[faces].mean(1)])
        collision = object_loss(dense)
        col_parts = dict(collision_object=collision)
        part_depth = in_part(dense)
        if part_depth is not None:
            _pmc = float(PART_MESH_COLLISION) * part_depth.square().sum()
            collision = collision + _pmc
            col_parts['collision_part_mesh'] = _pmc
        selfterm = clearance(v)
        self_parts = dict(self_collision=selfterm)
        depths = penetration.depths(v, mask_graph=mask_graph)
        _fp = 100000 * penetration.loss(v, depths=depths)
        selfterm = selfterm + _fp
        self_parts['finger_penetration'] = _fp
        posture = posture_loss(hp)
        prior = .01 * J.K.MP.pose_prior(hp)
        lever = zero
        lever_m = None
        if source.get('lever_constraint'):
            c = source['lever_constraint']
            axis = tensor(c['axis'])
            origin = tensor(c['origin'])
            projected, _, _ = J.PSDF.nearest_surface_mesh(v[pins], tris, normals, chunk=256)
            lever_m = torch.linalg.cross(projected - origin, axis.expand_as(projected), dim=1).norm(dim=1).mean()
            lever = torch.relu(c['target_lever_m'] - c['slack_m'] - lever_m).square() * 20000
        direction_loss = zero
        drive_cos = None
        if context is not None:
            # force on the object points inward; positive work means force . desired surface velocity > 0: at least one
            # contact must support it
            drive_cos = motion_drive_cos(v[pins], hn, on, axis_t, origin_t, context['delta'],
                                         context['joint_type'])
            direction_loss = torch.relu(.5 - drive_cos).square() * float(DRIVE_WEIGHT)
            if motion_pairs:
                direction_loss = direction_loss + float(DRIVE_WEIGHT) * torch.relu(.8 - torch.stack(motion_pairs)).square().mean()
        if pdr is not None:
            direction_loss = direction_loss + pdr_eval(v)
        oih = zero
        _in = _d = None
        if oih_pts is not None:
            _in, _d = object_in_hand(v)
            if _d is not None:
                oih = float(OBJECT_IN_HAND_WEIGHT) * _d.square().sum()
        seat = zero + seat_loss(v) if seat_anchor else zero
        non_target = excluded_loss(v)

        def objective(paired, pair_normal):
            return (non_target + 20000 * (contact + paired) + incidence + pair_normal + hand_opposition + collision
                    + selfterm + posture + prior + lever + direction_loss + oih + seat + touch)

        total = objective(paired, pair_normal)
        loss_terms = None
        if record:                                       # every weighted term of `total`
            if old_ls:
                paired = torch.stack(old_ls).mean()
                pair_normal = torch.stack(old_ns).mean()
            _f = lambda t_: float(t_.detach()) if torch.is_tensor(t_) else float(t_)  # noqa: E731
            loss_terms = {k_: _f(t_) for k_, t_ in dict(
                non_target=non_target, local_support=zero, surface_support=zero, contact=20000 * contact,
                opposition_pairs=20000 * paired, incidence=incidence, pair_normal=pair_normal, hand_opposition=hand_opposition,
                **col_parts, **self_parts, posture=posture, pca_prior=prior, lever=lever, patch=zero, wrist_leash=zero,
                drive=direction_loss, object_in_hand=oih, seat_anchor=seat, touch=touch).items()}
        # Snapshot metrics describe the same forward pass. Reuse its projections
        # and collision distances, including the expensive mesh inside tests.
        snapshot = dict(trace_loss=objective(paired, pair_normal).detach() if old_ls else total.detach(),
                        depths=depths, dense=dense, part_depth=part_depth, gaps=gaps, inside=_in, distances=_d) if record else {}
        return total, v, dict(**snapshot, contact=contact, posture=posture, prior=prior, lever_m=lever_m, drive_cos=drive_cos, loss_terms=loss_terms,
                              motion_opposition_cos=torch.stack(motion_pairs).min() if motion_pairs else None,
                              motion_surface_cos=min(motion_surfaces) if motion_surfaces else None)

    def record(step, evaluated=None):
        with torch.no_grad():
            _, v, values = evaluated if evaluated is not None else terms(step, record=True, update=False)
            total = values['trace_loss']
            vn = v.detach().cpu().numpy()
            gaps = J._mesh_surface_gap(vn[np.asarray(source['pins'], int)], mesh.vertices, mesh.faces) * 1000
            dense = values['dense']
            whole = source['whole_collision'].report(dense)
            closest, _, signed = detached_surface(dense, tris, normals, chunk=512)
            # interaction-surface penetration: the hand points within 1 cm of the crop, their depth read from the object's
            # field; the depth signed by the crop's own face normals is reported as interaction_surface_crop_normal_penetration_mm
            near = (dense - closest).norm(dim=1) <= .01
            field_depth = torch.relu(-source['whole_collision'].signed_distance(dense).reshape(-1))
            local = float(torch.where(near, field_depth, torch.zeros_like(field_depth)).max() * 1000)
            local_crop = float(torch.where(near, torch.relu(-signed), torch.zeros_like(signed)).max() * 1000)
            selfrep = self_collision.report(v)
            penetration_metrics = penetration.report(v, depths=values['depths'])
            m = dict(loss_total=float(total), painted_contact_max_gap_mm=float(gaps.max()), painted_contact_mean_gap_mm=float(gaps.mean()),
                     actual_contact_rmse_mm=float(values['contact'].sqrt() * 1000),
                     whole_object_max_penetration_mm=whole['max_penetration_mm'], interaction_surface_max_penetration_mm=local,
                     interaction_surface_crop_normal_penetration_mm=local_crop,
                     self_collision_count=int(selfrep['self_collision_count']), pose_prior=float(values['prior']),
                     selection_score=float(total), **penetration_metrics, **exclusion.report(v, faces))
            if oih_pts is not None:
                _in, _d = values['inside'], values['distances']
                m.update(object_in_hand_max_mm=float(_d.max() * 1000) if _d is not None else 0., object_in_hand_samples=int(len(_in)))
            m.update(seat_drift_mm=float((v[pins].mean(0) - initial[pins].mean(0)).norm() * 1000))
            m.update({f'loss_term_{k_}': v_ for k_, v_ in values['loss_terms'].items()})
            m['loss_terms_sum'] = float(sum(values['loss_terms'].values()))
            if seat_anchor:
                m.update(seat_anchor_max_mm=float((seat_anchor['centres'](v) - anchor_t).norm(dim=1).max() * 1000))
            _d = values['part_depth']
            m.update(part_mesh_penetration_mm=float((_d.max() - .0005) * 1000) if _d is not None else 0.)
            m.update(finger_touch_max_mm=float(values['gaps'].max() * 1000))
            if values['lever_m'] is not None:
                c = source['lever_constraint']
                m.update(action_lever_mm=float(values['lever_m'] * 1000),
                         action_gate_pass=bool(values['lever_m'] >= c['target_lever_m'] - c['slack_m']))
            if values['drive_cos'] is not None:
                m['motion_contact_max_drive_cos'] = float(values['drive_cos'])
            if values['motion_opposition_cos'] is not None:
                m['motion_opposition_min_cos'] = float(values['motion_opposition_cos'])
            if values['motion_surface_cos'] is not None:
                m['motion_surface_pair_min_cos'] = values['motion_surface_cos']
            anatomical = anatomy.report(hp.detach().cpu())
            m.update(finger_anatomy_valid=anatomical['valid'], finger_anatomy_max_violation_deg=anatomical['maximum_violation_deg'])
            states.append(dict(index=len(states), stage='direct_hand_update', step=step, metrics=m,
                               explanation='Hand-only fitting to actual geometry; no primitive fitting.'))
            vertices_trace.append(vn)
            poses.append(hp.cpu().numpy().copy())
            orients.append(go.cpu().numpy().copy())
            translations.append(tr.cpu().numpy().copy())
    record(0)
    with torch.no_grad():
        hp.copy_(project(hp))
    limit = max(int(STEPS), int(MAX_STEPS))
    losses = []
    for step in range(limit):
        optimizer.zero_grad()
        # The previous Adam step already projected the pose. Share this forward
        # pass with its trace, except at step zero (recorded before projection).
        snapshot = step > 0 and step % TRACE_STRIDE == 0
        evaluated = terms(step, record=snapshot)
        if snapshot:
            record(step, evaluated)
        total = evaluated[0]
        del evaluated
        if not bool(torch.isfinite(total)):
            raise RuntimeError('Nonfinite direct fitting loss')
        losses.append(float(total.detach()))
        total.backward()
        torch.nn.utils.clip_grad_norm_([hp, go, tr], 10)
        optimizer.step()
        with torch.no_grad():
            hp.copy_(project(hp))
        settled = False
        if step + 1 >= int(STEPS) and len(losses) > 2 * int(PLATEAU_WINDOW):
            before = min(losses[:-int(PLATEAU_WINDOW)])
            recent = min(losses[-int(PLATEAU_WINDOW):])
            settled = before - recent <= float(PLATEAU_REL) * abs(before)
        if step + 1 == limit or settled:
            record(step + 1)
        if settled:
            break
    steps_run = len(losses)
    # the lowest-loss recorded state is the result, re-appended as the final state
    if len(states) > 1:
        best = min(range(len(states)), key=lambda i: states[i]['metrics']['loss_total'])
        if best != len(states) - 1:
            states.append(dict(states[best], index=len(states), stage='best_iterate',
                               explanation=f"lowest-loss snapshot (step {states[best]['step']}) kept as the result"))
            vertices_trace.append(vertices_trace[best])
            poses.append(poses[best])
            orients.append(orients[best])
            translations.append(translations[best])
    final = states[-1]['metrics']
    # with the finger interpenetration reading, the proximity count is a reported metric only
    self_ok = final['self_collision_count'] == 0 if final.get('finger_penetration_max_mm') is None else True
    # pad contact: each painted pad's nearest point within 1.5 mm of the fit crop, facing it within 60 deg (the crop's faces
    # oriented by the object's field)
    from fulldexart.scene import pad_contact as PC
    contact_faces = J.K.contact_faces_for_hand(g['contact_groups'], is_rhand=params['is_rhand'], device=device)
    pcm = PC.measure(vertices_trace[-1], faces_np, contact_faces, mesh, PC.torch_field(source['whole_collision'], device),
                     J.HR.region_of_vertex())
    final.update(pad_contact_near_mm=pcm['pad_near_mm'], pad_contact_facing_deg=pcm['pad_facing_deg'], pad_contact_pads=pcm['pads'])
    feasible = (PC.ok(final) and final['whole_object_max_penetration_mm'] <= .75
                and final['interaction_surface_max_penetration_mm'] <= .75 and self_ok
                and final.get('contact_patch_gate_pass', True) and final.get('action_gate_pass', True))
    feasible = feasible and final.get('finger_penetration_max_mm', 0.) <= .1 and final.get('non_target_contact_gate_pass', True)
    feasible = feasible and final.get('finger_anatomy_valid', True)
    path = output / 'joint_grasp_trace.npz'
    np.savez_compressed(path, hand_vertices=vertices_trace, hand_faces=faces_np,
                        contact_faces=J.K.contact_faces_for_hand(g['contact_groups'], is_rhand=params['is_rhand'], device=device),
                        hand_pose=poses, hand_global_orient=orients, hand_transl=translations, hand_pose_seed=np.asarray(hand['hand_pose']),
                        native_smplx_hand_json=np.asarray(json.dumps(native_context)),
                        hand_betas=np.asarray(hand['betas']), hand_scale=params['scale'], hand_is_rhand=params['is_rhand'],
                        hand_side=source['hand_side'], frame_ids=np.arange(len(states)), state_stage=np.asarray([s['stage'] for s in states]),
                        proxy_disabled=True, state_mold_rebuild=np.zeros(len(states), int), proper_geometry_visible=np.ones(len(states), bool))
    report = dict(schema='joint_grasp_trace_v1', episode=Path(episode).name, candidate_id=candidate_id,
                  source_candidate_id=source.get('source_candidate_id', candidate_id), grasp_template=source.get('grasp_template', candidate_id),
                  hand_side=source['hand_side'], orientation_deg=source.get('orientation_deg', 0), state_count=len(states), states=states,
                  trace_npz=str(path.resolve()), final_metrics=final, decision='physically_feasible' if feasible else 'inspect',
                  mold_rebuilds=[], runtime_seconds=time.perf_counter() - started, lever_constraint=source.get('lever_constraint'),
                  optimizer=dict(fitting_mode='direct_matched',
                                 opposition_count=len(opposition.groups) if opposition is not None else 0,
                                 steps=STEPS, steps_run=steps_run, max_steps=MAX_STEPS, plateau_window=PLATEAU_WINDOW, keep_best=True,
                                 contact_scope='pins', painted_contact_gate_mm=1.5, pad_gate='contact', primitive_optimization=False,
                                 selected_triangle_queries=False, fast_contact_evaluation=True, directional_contact_weight=DRIVE_WEIGHT,
                                 contact_patch_policy=None, surface_support_weight=0., local_triangle_support_weight=0.,
                                 local_triangle_patch_radius_m=None))
    report['native_smplx_hand'] = native_context
    report['optimizer']['self_collision_mode'] = 'authored_surface'
    report['optimizer']['anatomical_joint_bounds'] = True
    report['optimizer']['pad_incidence_weight'] = 0.
    report['optimizer']['touch_mode'] = 'max'
    report['optimizer']['touch_margin_m'] = float(TOUCH_MARGIN)
    report['optimizer']['collision_scale'] = float(COLLISION_SCALE)
    report['optimizer']['collision_margin_m'] = float(COLLISION_MARGIN)
    report['optimizer']['pad_incidence_cos'] = 0.7071
    report['optimizer']['collision_release_steps'] = 0
    report['optimizer']['object_in_hand_weight'] = float(OBJECT_IN_HAND_WEIGHT)
    report['optimizer']['seat_leash'] = None
    report['optimizer']['part_mesh_collision'] = float(PART_MESH_COLLISION)
    report['optimizer']['finger_touch'] = float(FINGER_TOUCH)
    report['optimizer']['seat_anchor'] = dict(radius_m=float(seat_anchor['radius_m']), weight=float(seat_anchor['weight']),
                                              targets=np.asarray(seat_anchor['targets'], float).round(5).tolist()) if seat_anchor else None
    report['optimizer']['collision_released_points'] = 0
    report['motion_seed'] = source.get('motion_seed')
    report['optimizer']['motion_contact_contract'] = 'actual_surface_opposition_work'
    (output / 'joint_grasp_trace.json').write_text(json.dumps(report, indent=2, default=J._json_default), encoding='utf-8')
    return report
