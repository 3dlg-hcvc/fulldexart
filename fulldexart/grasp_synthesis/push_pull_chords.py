"""Push and pull chords of the affordance field: contacts that move a part without gripping it.

A grasp chord (chord_reach) is a squeeze through the part: two pads pressing into the surface, opposed through the material. A
PUSH / PULL CHORD is one pad with the arm behind it: a contact at a surface point p (outward normal n) pressing with a force f in
its friction cone, f = N (-n) + t with |t| <= mu N, while the arm, not an opposing finger, takes the reaction. It is drawn
outside the part, from where the finger or hand is to p, along f.

Which way can one pad move the part? w(p) = s a x (p - o) (revolute; s a for a prismatic joint) is p's velocity per unit of
the motion. Per unit normal force the most effort a pad puts into the motion is
    e(p) = -n.w + mu |w_t|,      w_t = w - (w.n) n      (the force tilted toward the motion as far as friction allows)
With theta the angle between the push into the surface (-n) and the motion (w):
    theta <= atan mu           the force can lie along the motion itself, e = |w|: a plain push, or a pull hooked behind
    atan mu < theta < 90 deg   pressing along the normal moves it and friction adds: e = |w| cos(theta - atan mu)
    90 <= theta < 90 + atan mu the surface slides along the motion: only friction moves it (press and drag)
    theta >= 90 + atan mu      nothing a pad can do here moves the part along its motion
A PULL is a contact whose force points toward the actor (fingers hooked behind a lip or an edge); a PUSH points away from the
actor (fingertips, finger pads, knuckles or the palm). The same contact either way: every pad only pushes into the surface it
touches.

The energy is the grasp chords' term for term, with one pad in place of two:
  physics   the point-contact task wrench with both ends at p (one contact: the joint reacts the whole force), priced by the
            grip margin S for the share of the effort friction carries (a push along the normal needs no margin, a friction
            drag S times the force), times what LOAD_GRIP_N newtons at the pad do against the part's weight in each loaded
            sense (part_load: e_open, e_hold). Part-relative against the best of the part's grasp chords AND push / pull
            chords (both scored with the same point-contact wrench), so the two compare.
  room      a whole pad touches p from air a finger reaches from a hand on a forearm (chord_reach.Reach(hand, arm), the
            grasp chords' own room)
  approach  a push only: the finger lies behind the pad, back along the force: air a pad fits along -f for L_APPROACH (a
            hook reaches round an edge; room's flood fill covers that)
  contact   the pad's seat (patch support and pad coverage, priced by the friction share)
  body      the body term about the torso centre of the body at the episode's first-ranked stance (affordance_field.body_bias,
            length scale BODY_L)
One pad has no opposing finger to raise its grip, so at the cone's edge any shortfall in real friction is a slip: (1) the press
alone must not push the part against its motion, -n.w >= -NO_CLOSE |w|; (2) where the motion lies outside the friction cone
(theta > atan mu: friction must help) the force uses at most DRAG_CONE of the cone's angle; (3) such a contact still puts at
least DRAG_MIN_DRIVE of its force into the motion. Pushes and hooks with the motion inside the cone are unchanged.
Unusable where e(p) <= 0 or where room or approach is violated. quality = gate x physics x seat x body, energy 0.7 (1 - quality)
as the grasp chords' rank; candidates go round families (contacts within 2 x spacing, forces within 25 deg), then the grasp
chords' seed bound: within 0.1 of the best, 5 by farthest point.
"""
import numpy as np

from fulldexart.grasp_synthesis import affordance_field as COR
from fulldexart.grasp_synthesis import chord_reach as CR
from fulldexart.grasp_synthesis import placement as SC

L_APPROACH = 0.04          # a push: air a pad fits this far behind the pad, back along the force (the finger's distal half)
L_DRAW = 0.05              # the line of a contact's force: from the pad's centre back along the force through free air,
L_DRAW_MIN = 0.006         # at most this far, at least this far (a hook in a narrow gap)
GRIP_MARGIN = 1.5          # the grip margin S of the grasp chords
N_KEEP = 24
COS_DUP = np.cos(np.radians(25.))
DRAG_CONE = 0.5            # a friction-assisted pad uses at most this share of the cone's angle
DRAG_MIN_DRIVE = 0.2       # ... and puts at least this share of its force into the motion
NO_CLOSE = 0.05            # ... and its press alone pushes the part against its motion by at most this share
BODY_L = 0.1               # m: length scale of the body term


def opening_velocity(X, ctx):
    from fulldexart.grasp_synthesis.wrench_physics import opening_sign
    a = np.asarray(ctx['axis'], float); a = a / np.linalg.norm(a)
    s = opening_sign(ctx)
    if ctx.get('joint_type') in ('revolute', 'continuous'):
        return s * np.cross(a[None], X - np.asarray(ctx['origin'], float)[None])
    return s * np.repeat(a[None], len(X), 0)


def contact_physics(P, Q, n_p, n_q, ctx, load, device, grip_margin=GRIP_MARGIN, mu=None):
    """The grasp chords' point-contact task wrench for contacts (P, Q) with outward normals, priced by the grip margin for the
    friction share, times the load factor. A push / pull chord passes P = Q. Returns (physics, effort per unit normal force G,
    friction share, the force on the part per unit normal force, load factor)."""
    from fulldexart.grasp_synthesis.wrench_physics import wrench_scores
    kw_mu = {} if mu is None else dict(mu=float(mu))           # the narrower cone of a friction-assisted pad
    sc, G, _, fp, fq = wrench_scores(P, Q, n_p, n_q, ctx, mode='c', device=device, return_forces=True, **kw_mu)
    rho = COR.friction_share(P, Q, n_p, n_q, ctx, fp, fq)
    phys = np.maximum(sc, 0.) * (1. - rho * (1. - 1. / float(grip_margin)))
    q_load = np.ones(len(P))
    if load:
        for key_, sgn_ in (('e_open', 1.), ('e_hold', -1.)):
            E_ = float(load.get(key_) or 0.)
            if E_ <= 0.:
                continue
            ctx_ = ctx if sgn_ > 0 else dict(ctx, delta=-float(ctx.get('delta') or 1.))
            e_ = wrench_scores(P, Q, n_p, n_q, ctx_, mode='a', device=device, **kw_mu)[1]
            q_load = q_load * np.minimum(1., COR.LOAD_GRIP_N * np.maximum(e_, 0.) / E_)
    return phys * q_load, G, rho, fp + fq, q_load


def outer_field(Vf, Ff, Nf, PV, ctx, reach, load, actor, device, ref_inner=0., n_keep=N_KEEP, ego=None):
    """Every surface vertex as a push / pull chord (the module docstring): terms, energy, families, seeds. actor: the point the
    pull direction is judged against (None: every chord a push); ego: the body term's torso centre and length scale (term
    'body'), None without a stance."""
    from scipy.spatial import cKDTree
    from fulldexart.grasp_synthesis.pad_coverage import pad_coverage
    X = np.asarray(Vf, float); N = np.asarray(Nf, float); Ff = np.asarray(Ff, np.int64)
    nl = np.linalg.norm(N, axis=1)
    valid = np.isfinite(nl) & (nl > 1e-9)
    N = np.where(valid[:, None], N / np.where(valid, nl, 1.)[:, None], np.array([0., 0., 1.]))
    phys, G, rho, f, q_load = contact_physics(X, X, N, N, ctx, load, device)
    w = opening_velocity(X, ctx)
    wl = np.linalg.norm(w, axis=1)
    cos_t = (-N * w).sum(1) / np.maximum(wl, 1e-12)
    theta = np.degrees(np.arccos(np.clip(cos_t, -1., 1.)))
    # a friction-assisted pad: a narrower cone (rule 2 of the module docstring)
    fric = valid & (wl > 1e-9) & (cos_t < np.cos(np.arctan(CR.MU)))
    if fric.any():
        res_ = contact_physics(X[fric], X[fric], N[fric], N[fric], ctx, load, device,
                               mu=np.tan(DRAG_CONE * np.arctan(CR.MU)))
        for arr_, new_ in zip((phys, G, rho, f, q_load), res_):
            arr_[fric] = new_
    fhat = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    feasible = valid & (G > 1e-9) & (wl > 1e-9)
    closes = feasible & (cos_t < -NO_CLOSE)                    # (1) the press alone pushes the part against its motion
    weak = feasible & ~closes & fric & ((fhat * w).sum(1) < DRAG_MIN_DRIVE * np.maximum(wl, 1e-12))   # (3)
    n_rule = dict(press_closes=int(closes.sum()), weak_drag=int(weak.sum()), half_cone=int((feasible & fric).sum()))
    feasible = feasible & ~closes & ~weak
    if actor is not None:                              # the force toward the actor: a pull (a hook behind the surface)
        to_actor = np.asarray(actor, float)[None] - X
        pull = (fhat * to_actor).sum(1) > 0.
    else:
        pull = np.zeros(len(X), bool)
    room = reach.room_margin(X, N)
    approach = np.zeros(len(X))
    idx = np.flatnonzero(feasible & ~pull & (room < 0.99))
    if len(idx):                                       # a push: the finger behind the pad, back along the force
        c0 = X[idx] + CR.R_PAD * N[idx]
        free = np.zeros(len(idx)); open_ = np.ones(len(idx), bool)
        for s in np.linspace(L_APPROACH / 8, L_APPROACH, 8):
            open_ &= reach.pad_reachable(c0 - s * fhat[idx])
            free = np.where(open_, s, free)
        approach[idx] = np.clip(1. - free / L_APPROACH, 0., 1.)
    weakest = np.maximum(room, approach)
    usable = feasible & (weakest < 0.99)
    gate = np.where(usable, 1. - weakest, 0.)
    free = np.zeros(len(X))                            # the drawn line: air a pad fits back along the force (a hook's ends in
    iu = np.flatnonzero(usable)                        # its gap), so the chord stays outside the object
    if len(iu):
        c0 = X[iu] + CR.R_PAD * N[iu]
        open_ = np.ones(len(iu), bool)
        for s in np.linspace(L_DRAW / 10, L_DRAW, 10):
            open_ &= reach.pad_reachable(c0 - s * fhat[iu])
            free[iu] = np.where(open_, s, free[iu])
    sup = SC.patch_support(X, Ff, N)                   # the pad's seat, priced by what friction holds
    cov = np.zeros(len(X))
    if usable.any():
        cov[usable] = pad_coverage(X, N, F=Ff, idx=np.flatnonzero(usable))
    support = np.maximum(cov, CR.AREA_MIN) ** (1. - rho) * np.maximum(sup, CR.AREA_MIN) ** rho
    ref_outer = float(phys[usable].max()) if usable.any() else 0.
    ref = max(ref_outer, float(ref_inner)) or 1.
    ph = np.clip(phys / ref, 0., 1.)
    b_ = COR.body_bias(X, X, ego) if ego else np.ones(len(X))        # the body term (ego; 1 without it)
    quality = gate * ph * np.maximum(support, CR.AREA_MIN) * b_
    total = np.where(usable, 0.7 * (1. - gate * ph * b_), 1.)
    rank = np.where(usable, 0.7 * (1. - quality), 1.)
    # families and the round-robin pick (the grasp chords' own, with the contact point for the midpoint and the force, its
    # sense included, for the squeeze direction)
    spacing = max(0.006, 0.08 * float(np.linalg.norm(np.ptp(np.asarray(PV, float), 0))))
    picked, families = [], []
    if usable.any():
        qbest = float(quality[usable].max())
        cand = np.flatnonzero(usable & (quality >= CR.Q_REL * qbest))
        cand = cand[np.argsort(-quality[cand], kind='stable')]
        if len(cand):
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            k_ = min(len(cand), 24)
            dist, nb = cKDTree(X[cand]).query(X[cand], k=k_, distance_upper_bound=2. * spacing)
            dist, nb = dist.reshape(len(cand), -1), nb.reshape(len(cand), -1)
            src_, dst_ = np.nonzero(np.isfinite(dist)); nbj = nb[src_, dst_]
            keep_ = (fhat[cand[src_]] * fhat[cand[nbj]]).sum(1) > COS_DUP
            n_fam, lab = connected_components(coo_matrix((np.ones(int(keep_.sum())), (src_[keep_], nbj[keep_])),
                                                         shape=(len(cand),) * 2), directed=False)
            families = sorted([[int(i) for i in cand[lab == f_]] for f_ in range(n_fam)], key=lambda m: rank[m[0]])
            nxt = [0] * len(families)

            def dup(i):
                return bool(picked) and bool(((np.linalg.norm(X[picked] - X[i], axis=1) < spacing)
                                              & ((fhat[picked] @ fhat[i]) > COS_DUP)).any())
            while len(picked) < n_keep:
                moved = False
                for fi, fam in enumerate(families):
                    while nxt[fi] < len(fam) and dup(fam[nxt[fi]]):
                        nxt[fi] += 1
                    if nxt[fi] < len(fam):
                        picked.append(fam[nxt[fi]]); nxt[fi] += 1; moved = True
                        if len(picked) >= n_keep:
                            break
                if not moved:
                    break
    picked.sort(key=lambda i: rank[i])
    seeds = []
    if picked:                                         # the grasp chords' seed bound (5 by farthest point, pool 0.1)
        best = float(rank[picked[0]])
        pool = [i for i in picked if rank[i] <= best + 0.1]
        if len(pool) > 5:
            keep = [0]; d = np.linalg.norm(X[pool] - X[pool[0]], axis=1)
            while len(keep) < 5:
                j = int(np.argmax(d)); keep.append(j); d = np.minimum(d, np.linalg.norm(X[pool] - X[pool[j]], axis=1))
            seeds = [pool[j] for j in sorted(keep)]
        else:
            seeds = pool
    terms = dict(room=room, approach=approach, physics=np.where(usable, 1. - ph, 1.), contact=np.clip(1. - support, 0., 1.),
                 gate=1. - gate)
    if ego:
        terms['body'] = np.where(usable, 1. - b_, 1.)
    return dict(P=X, N=N, fhat=fhat, usable=usable, pull=pull, total=total, rank=rank, quality=quality, terms=terms, rho=rho, G=G, free=free,
                theta=theta, lever=wl, q_load=q_load, phys=phys, picked=picked, seeds=seeds, n_families=len(families),
                ref_outer=ref_outer, ref_inner=float(ref_inner), spacing=spacing, n_rule=n_rule)
