"""The articulation-aware grasp affordance field of a grasped part: its opposition chords and their scores.

proposal_field scores every surface point's best opposition chord by fingertip reach (chord_reach: the essentials cone,
span, room, through and the free edge, with the hand on a forearm), the task wrench of the part's articulation with the pads
as patches (wrench_patch, the grip priced by the whole chord score), the support under the pads (their flat seat and their
coverage, weighted by the friction share of the task), the part's weight load and, optionally, the body term (body_bias).
The seeds of the grasp placement go round the chord families (chord_reach.score).

carriers / rigid_group: the parts that move with a part (the grasped part's rigid group).
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from fulldexart.scene import part_obstruction as O
from fulldexart.grasp_synthesis import chord_reach as CR
from fulldexart.grasp_synthesis import placement as SC
from fulldexart.grasp_synthesis.part_surface import fine_surface  # noqa: F401  (the affordance field's part surface)


_SRC = {}


def pair_geometry(c, device):
    """The grasp optimization's own grasped part and fields of a pair c = dict(pair, episode, grasp, side) (`episode`: the
    episode folder): its part, the whole object's field, the other parts' field, the articulation context with the joint
    supports, the moving part's centre of mass."""
    if c['pair'] not in _SRC:
        from fulldexart.scene import joint_grasp_optimizer as J
        from fulldexart.grasp_synthesis.other_contact import OtherContact
        from fulldexart.grasp_synthesis.opposition_spaces import moving_part_com
        ep_dir = Path(c['episode'])
        copy = ep_dir.name
        with tempfile.TemporaryDirectory() as scratch:     # the placement source's working folder (guide assets)
            src = J.fitting_source(ep_dir, c['grasp'], Path(scratch), 'cpu', hand_side=c['side'])
        whole = src['whole_collision'].to(device)
        PV, PF = np.asarray(src['collision_vertices'], float), np.asarray(src['collision_faces'], np.int64)
        part = trimesh.Trimesh(PV, PF, process=False)
        excl = OtherContact(ep_dir, part, whole, device)
        ctx = src.get('articulation_context')
        if ctx is not None:                              # the task wrench 'c': the joint supports' reaction
            sup = SC.moving_part_support(ep_dir, ctx)
            if sup is not None:
                ctx = dict(ctx, support=sup)
        com, _ = moving_part_com(ep_dir, src)
        _SRC[c['pair']] = dict(PV=PV, PF=PF, whole=whole, excl_field=excl.field, ctx=ctx, com=np.asarray(com, float),
                               copy=copy, ctxV=np.asarray(whole.vertices, float), ctxF=np.asarray(whole.faces, np.int64), ctx_from=None)
    return _SRC[c['pair']]


def carriers(a, touch=0.002, share=0.02, up=(0., 1., 0.)):
    """The part each part moves with. A jointless part that touches a moving part and cannot stay put when that part
    moves is carried by it: not standing on the ground, and either touching it more than anything else (left floating
    without it) or lying ahead of its opening motion where they touch (it would push into it); of several such movers,
    the most specific (a lid inside a lifting kettle body). Otherwise the declared parent. The data files some under the
    base or under nothing: kitchen-pot lid knobs under the pot, a kettle lid's ball knob under the body it also touches;
    a kettle's power base, which the kettle stands on, stays. Touching: a share of the part's surface samples within
    `touch` of the other's. The asset frame is Y-up."""
    pts = {p: a.posed(p, {}) for p in a.points}
    eps = max(touch, 0.75 * a.pitch)
    trees = {p: cKDTree(x) for p, x in pts.items()}
    up = np.asarray(up, float)
    floor = min(float((x @ up).min()) for x in pts.values())
    parent = {p: a.parents.get(p) for p in a.points}
    step = {}
    for m in a.movable:                                    # the opening motion: a small step of the mover's own joint
        j = a.joint(m)
        step[m] = a.transform(m, {j['id']: j['range_min'] + 0.02 * (j['range_max'] - j['range_min'])}) @ np.linalg.inv(a.transform(m, {}))
    for p in a.points:
        if O._actuated(a.own[p]) or float((pts[p] @ up).min()) <= floor + eps:
            continue
        near = {q: float(np.mean(trees[q].query(pts[p], distance_upper_bound=eps)[0] < eps)) for q in a.points if q != p}
        best = None
        for m in a.movable:
            if m == p or near.get(m, 0.) < share or m in a.descendants(p):
                continue
            rest = max([x for q, x in near.items() if q != m] or [0.])
            dg, gi = trees[m].query(pts[p], distance_upper_bound=eps)
            g_pts = trees[m].data[gi[dg < eps]]
            D = step[m]
            v = g_pts @ D[:3, :3].T + D[:3, 3] - g_pts
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            ahead = float(np.mean(((pts[p].mean(0) - g_pts) * v).sum(1))) > 0.
            if (near[m] > rest or ahead) and (best is None or m in a.descendants(best)):
                best = m
        if best is not None:
            parent[p] = best
    return parent


def rigid_group(a, pid, **kw):
    """The part and every part that moves rigidly with it (carriers: up the carried-by chain, the first part with its own
    joint is the part itself)."""
    parent = carriers(a, **kw)

    def mover(q):
        seen = set()
        while q is not None and q not in seen:
            if O._actuated(a.own.get(q, [])):
                return q
            seen.add(q); q = parent.get(q)
        return None
    return [pid] + [q for q in a.points if q != pid and mover(q) == pid]


def friction_share(P, Q, n_p, n_q, ctx, fp, fq):
    """Per chord, the share of the task wrench's opening effort that the contacts' friction carries in wrench_scores' best
    solution (fp, fq: the forces at P, Q): 0 when the pads push the part along its motion with their normals (fingers
    behind a door handle's bar pulling it open, the faces of a knob's fin turned), 1 when only friction moves it (a
    squeeze of the bar's top and bottom faces pulled sideways, a knob's round body). 1 where the chord gives no effort."""
    from fulldexart.grasp_synthesis.wrench_physics import opening_sign
    a = np.asarray(ctx['axis'], float); a = a / np.linalg.norm(a)
    sgn = opening_sign(ctx)

    def vel(x):
        if ctx.get('joint_type') in ('revolute', 'continuous'):
            return sgn * np.cross(a[None], x - np.asarray(ctx['origin'], float)[None])
        return sgn * np.broadcast_to(a, x.shape)
    vp, vq = vel(P), vel(Q)
    npi = -n_p / np.maximum(np.linalg.norm(n_p, axis=1, keepdims=True), 1e-12)   # inward: the pads push along -outward
    nqi = -n_q / np.maximum(np.linalg.norm(n_q, axis=1, keepdims=True), 1e-12)
    G = (fp * vp).sum(1) + (fq * vq).sum(1)
    Gn = (fp * npi).sum(1) * (npi * vp).sum(1) + (fq * nqi).sum(1) * (nqi * vq).sum(1)
    return np.where(G > 1e-9, np.clip((G - Gn) / np.maximum(G, 1e-9), 0., 1.), 1.)


LOAD_GRIP_N = 8.                                       # load: the grip (both pads together) a hand applies comfortably, N
                                                       # (4 N per finger on two contacts)


def body_bias(X, Vf, ego):
    """The body term: people grasp a large part closer to the hand's rest position (the middle of the body).
    exp(-(d - d_min) / L), d = the distance from X (chord midpoints or contacts) to the body point ego['h'] (the torso
    centre), d_min = the part surface's (Vf) nearest point to it, so the part's near side keeps its quality and every L metres
    farther divides it by e; a small part barely changes. L = ego['L'] (0.1 m)."""
    h = np.asarray(ego['h'], float)
    d_min = float(np.linalg.norm(np.asarray(Vf, float) - h, axis=1).min())
    d = np.linalg.norm(np.asarray(X, float) - h, axis=1)
    return np.exp(-np.maximum(d - d_min, 0.) / float(ego.get('L', 0.1)))


def stance_torso(episode_dir):
    """The body term's body point of an interaction episode: the torso centre (the SMPL-X pelvis (joint 0) / neck (12)
    midpoint) of the body at the episode's first-ranked stance, in the placement's z-up world: the body
    placement_comfort.comfort_scorer scores the hand against. A closed twin takes its original episode's body."""
    from fulldexart.scene.episode_scene import EpisodeScene
    from fulldexart.grasp_synthesis.placement_comfort import first_stance
    orig = Path(episode_dir)
    cpf = orig / 'stage3' / 'closed_plan.json'
    if cpf.exists():
        orig = orig.parent / json.loads(cpf.read_text(encoding='utf-8'))['original']
    scene = EpisodeScene(orig)
    seed = scene.seed_by_id[first_stance(orig)]
    J = np.asarray(scene.body_joints[int(seed['index'])], float)
    return np.asarray(scene.S._from_solver(scene.case, (0.5 * (J[0] + J[12])).reshape(1, 3)), float)[0]


def proposal_field(g, lifted, hand, device, n_keep=24, task_support=False, grip_margin=None, patch=None, coverage=False,
                   patch_priced=False, patch_reach=1., load=None, up=(0., 1., 0.), arm=False, ego=None):
    """The affordance field's chords on a part surface g = dict(PV, PF, Vf, Ff, Nf, ctxV, ctxF, ctx, com) and their scores.

    task_support: a pad's seat (patch support: the share of a fingertip's footprint the surface supports) counts in
    proportion to the share of the task the contacts hold by friction, support ** friction_share: area buys friction (slip
    and torsion resistance), a pad pushing the part along its motion with its normal does not need it.
    grip_margin S: the task wrench's friction-held effort costs a grip safety margin, physics x (1 - friction_share
    (1 - 1 / S)): a hand squeezes S times what keeps a friction grip from slipping, a push along the contact normal needs no
    margin (fingers hooked behind a bar pull without squeezing it).
    patch R: the task wrench with pads as patches of radius R (wrench_patch.wrench_scores_patch: each contact's force acts
    at a centre of pressure anywhere on the part of its pad the surface supports, in the surface's friction cone there), so a
    pinch across a fin turns a knob by a couple of its normal forces while a round body gains nothing; the friction share is
    taken at those centres of pressure. Revolute / continuous joints.
    coverage (with task_support): support = coverage ** (1 - rho) x flat ** rho, coverage the share of the pad's footprint
    over the part at all (pad_coverage), flat the flat seat (patch_support).
    patch_priced (with patch): the patch search takes the grip best for this whole score (its friction share priced by the
    seat for friction, the coverage and the grip margin), not the strongest raw wrench.
    patch_reach (with patch): how far a pad's centre of pressure may move, as a share of the patch radius.
    load: the moving part's weight along the motion (stage3/part_load.json: e_open, the effort the hand must add in the
    opening sense, e_hold, in the closing sense). A chord's physics is then also charged for what its grip can do against
    that load: x min(1, F e / E) per direction with a load, e the most effort per unit grip in that direction (wrench mode
    'a') and F = LOAD_GRIP_N; without a load nothing changes.
    arm (with hand): the hand on a forearm (chord_reach.Reach arm=True).
    ego: dict(h=the body's torso centre (world), L=metres) -> body_bias on the chord midpoints multiplies each chord's
    quality and total (chord_reach.score bias; term 'body')."""
    PV, PF, Vf, Ff, Nf = g['PV'], g['PF'], g['Vf'], g['Ff'], g['Nf']
    ctx, com = g['ctx'], np.asarray(g['com'], float)
    V = np.concatenate([g['ctxV'], PV]); F = np.concatenate([g['ctxF'], np.asarray(PF, np.int64) + len(g['ctxV'])])
    reach = CR.Reach(V, F, PV, hand=hand, arm=arm, device=device)
    cf = CR.chord_field(Vf, Ff, Nf, reach, friction_deg=SC.FRICTION_DEG)
    P, Q, ok = cf['P'], cf['Q'], cf['ok']
    t_ = cf['terms']
    edge_mm = np.full(len(P), np.nan)
    if hand:                                           # the squeeze within the thumb's reach of a free edge
        t_['edge'], e_ = CR.edge_terms(P, Q, cf['n_p'], cf['n_q'], ok, cf['tracer'])
        edge_mm = np.where(np.isfinite(e_), e_ * 1000., np.nan)
    usable = ok & (np.maximum.reduce([t_[k] for k in CR.ESSENTIALS if k in t_]) < 0.99)
    wrap, spread, laxis = CR.cross_section(P, Q, usable, Vf, cf['tracer'])
    sup = SC.patch_support(Vf, Ff, Nf)                 # the pad's flat seat and coverage (they do not depend on the physics)
    tree = cKDTree(np.asarray(Vf, float))
    support = np.zeros(len(P))
    if ok.any():
        support[ok] = np.sqrt(sup[tree.query(P[ok])[1]] * sup[tree.query(Q[ok])[1]])
    pad_support = support
    cov = None
    if task_support and coverage:                      # what the pads push needs the part under them (see the docstring)
        from fulldexart.grasp_synthesis.pad_coverage import pad_coverage
        need = np.unique(np.concatenate([tree.query(P[ok])[1], tree.query(Q[ok])[1]])) if ok.any() else np.zeros(0, int)
        cv = np.zeros(len(Vf)); cv[need] = pad_coverage(Vf, Nf, F=Ff, idx=need)
        cov = np.zeros(len(P))
        if ok.any():
            cov[ok] = np.sqrt(cv[tree.query(P[ok])[1]] * cv[tree.query(Q[ok])[1]])
    phys = np.zeros(len(P))
    hold_S = np.full(len(P), np.nan)
    rho = np.ones(len(P))
    load_q = np.ones(len(P))
    if ok.any():
        if lifted:                                     # held free against gravity (the asset frame is Y-up; `up`)
            # the centre of mass of the part's masses (part_load) when known, else the part's vertex mean
            com_ = np.asarray(load['com'], float) if load and load.get('com') is not None else com
            phys[ok], hold_S[ok] = CR.hold_scores(P[ok], Q[ok], com_, up, axis=laxis[ok], spread=spread[ok])
        elif ctx is not None:                          # the task wrench with the joint supports' reaction
            from fulldexart.grasp_synthesis.wrench_physics import wrench_scores
            if patch:                                  # pads as patches: the forces at their centres of pressure
                from fulldexart.grasp_synthesis.wrench_patch import wrench_scores_patch
                # the exact room: a pad's pressure moves only onto surface a pad fits on
                acc = np.asarray(cf['room_v']) < 0.99
                price = None
                if patch_priced:                       # the grip best for the whole chord score (see the docstring)
                    price = dict(flat=pad_support[ok] if task_support else np.ones(int(ok.sum())),
                                 cov=cov[ok] if cov is not None else None, margin=grip_margin, floor=CR.AREA_MIN)
                sc, _, _, fp_, fq_, cp_, cq_, ncp_, ncq_ = wrench_scores_patch(P[ok], Q[ok], cf['n_p'][ok], cf['n_q'][ok], ctx, Vf, Nf,
                                                                               radius=float(patch), mode='c', device=device,
                                                                               return_forces=True, return_cop=True, price=price,
                                                                               reach=float(patch_reach), ok_v=acc)
                rho[ok] = friction_share(cp_, cq_, ncp_, ncq_, ctx, fp_, fq_)
            elif task_support or grip_margin:
                sc, _, _, fp_, fq_ = wrench_scores(P[ok], Q[ok], cf['n_p'][ok], cf['n_q'][ok], ctx, mode='c', device=device,
                                                   return_forces=True)
                rho[ok] = friction_share(P[ok], Q[ok], cf['n_p'][ok], cf['n_q'][ok], ctx, fp_, fq_)
            else:
                sc, _, _ = wrench_scores(P[ok], Q[ok], cf['n_p'][ok], cf['n_q'][ok], ctx, mode='c', device=device)
            phys[ok] = np.maximum(sc, 0.)
            if grip_margin:                            # friction-held effort at the grip's safety margin
                phys[ok] = phys[ok] * (1. - rho[ok] * (1. - 1. / float(grip_margin)))
            if load and (float(load.get('e_open') or 0.) > 0. or float(load.get('e_hold') or 0.) > 0.):
                q_load = np.ones(int(ok.sum()))     # what the grip can do against the part's weight (see the docstring)
                for key_, sgn_ in (('e_open', 1.), ('e_hold', -1.)):
                    E_ = float(load.get(key_) or 0.)
                    if E_ <= 0.:
                        continue
                    ctx_ = ctx if sgn_ > 0 else dict(ctx, delta=-float(ctx.get('delta') or 1.))   # the closing sense
                    if patch:
                        e_ = wrench_scores_patch(P[ok], Q[ok], cf['n_p'][ok], cf['n_q'][ok], ctx_, Vf, Nf, radius=float(patch),
                                                 mode='a', device=device, reach=float(patch_reach), ok_v=acc)[1]
                    else:
                        e_ = wrench_scores(P[ok], Q[ok], cf['n_p'][ok], cf['n_q'][ok], ctx_, mode='a', device=device)[1]
                    q_load = q_load * np.minimum(1., LOAD_GRIP_N * np.maximum(e_, 0.) / E_)
                phys[ok] = phys[ok] * q_load
                load_q[ok] = q_load
        else:
            phys[ok] = 1.
    if cov is not None:
        support = np.where(ok, np.maximum(cov, CR.AREA_MIN) ** (1. - rho) * np.maximum(support, CR.AREA_MIN) ** rho, support)
    elif task_support:                                 # the seat counts for what friction holds (see the docstring)
        support = np.where(ok, np.maximum(support, CR.AREA_MIN) ** rho, support)
    spacing = max(0.006, 0.08 * float(np.linalg.norm(np.ptp(PV, 0))))
    bias = body_bias(0.5 * (P + Q), Vf, ego) if ego else None     # the body term (ego, see the docstring)
    surf = CR.score(cf, phys, support, spacing, n_keep=n_keep, wrap=wrap, wrap_floor=WRAP_FLOOR, bias=bias)
    out = dict(reach=reach, cf=cf, surf=surf, support=support, wrap=wrap, spread=spread, hold_S=hold_S, edge_mm=edge_mm,
               spacing=spacing, physics_raw=np.asarray(phys, float).copy())   # before score()'s part-relative scaling
    if bias is not None:
        out.update(body_bias=bias, ego=dict(ego))
    if task_support or grip_margin:
        out.update(pad_support=pad_support, friction_share=rho)
    if cov is not None:
        out.update(pad_coverage=cov)
    if load:
        out.update(load_q=load_q, load=load)
    return out


def part_load(episode_dir):
    """The episode's weight load: <episode>/stage3/part_load.json (the moving part's mass, its centre of mass and the efforts
    its weight asks of the hand along the motion), or None."""
    pf = Path(episode_dir) / 'stage3' / 'part_load.json'
    return (json.loads(pf.read_text(encoding='utf-8')) or None) if pf.exists() else None


WRAP_FLOOR = 0.5                                       # quality x (floor + (1 - floor) x enclosure)
