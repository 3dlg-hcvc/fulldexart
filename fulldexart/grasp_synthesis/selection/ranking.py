"""Body-aware ranking of grasp candidates: how naturally a standing person performs the candidate.

Per candidate, the wrist comfort model scores the candidate's wrist carried rigidly through the motion (9 frames) from every
stance on a ring around the grasp (pelvis 0.15-0.95 m away, 4 cm grid, headings every 10 deg), keeping stances whose feet clear
the scene, the object and the part's sweep, that face the grasp (within 50 deg) and the object's front (within front_deg, or,
for closings, the inner face of the open part). The rank key is the cost in nats (-log p) at the best such stance, the mean over
the motion; a prior over grasp templates (closings) adds its nats.
"""
import numpy as np

RING_STEP, RING_MIN, RING_MAX, HEAD_STEP_DEG = 0.04, 0.15, 0.95, 10.
FOOT_CLEARANCE_M = 0.15
FACE_DEG = 50.


def body_aware(ep, cands, device, front_deg, front_part):
    """Per candidate (fields '_p0', '_R0', '_side' set): nll_best = the cost at the best clear facing stance, and that stance."""
    import torch
    from scipy.spatial import cKDTree
    from fulldexart.body_motion import solver_case as FS
    from fulldexart.body_motion import stance_atlas as SFG
    from fulldexart.body_motion.stance_planning import floor_occupancy
    from fulldexart.pipeline.part_face_stances import part_face_mask
    from fulldexart.scene.episode_object import object_front
    model, ctx = ep.hc.model.to(device), ep.hc.ctx.to(device)
    idx = ep.frames
    half = len(idx) // 2
    heads = np.radians(np.arange(-180., 180., HEAD_STEP_DEG))
    fr_ = np.asarray(object_front(ep.E)['front_zup'], float)[:2]
    into = np.arctan2(-fr_[1], -fr_[0])
    g = np.arange(-RING_MAX, RING_MAX + 1e-9, RING_STEP)
    X, Y = np.meshgrid(g, g, indexing='ij')
    rr = np.hypot(X, Y)
    ring = np.stack([X[(rr >= RING_MIN) & (rr <= RING_MAX)], Y[(rr >= RING_MIN) & (rr <= RING_MAX)]], 1)
    for f in cands:
        f['_P'] = np.stack([ep.M[t][:3, :3] @ f['_p0'] + ep.M[t][:3, 3] for t in idx])
        f['_R'] = np.stack([ep.M[t][:3, :3] @ f['_R0'] for t in idx])
    union = np.concatenate([ring + f['_P'][0, :2] for f in cands])
    static_pts, sweep1, sweep2 = floor_occupancy(ep.E, union, ep.M, idx[half])
    trees = [cKDTree(p) if len(p) else None for p in (static_pts, sweep1, sweep2)]
    _, case, _ = FS._episode_case_bundle(ep.E)
    floor_z = float(np.asarray(SFG._from_solver(case, np.zeros((1, 3))))[0, 2])
    for f in cands:
        P, Rw, side = f.pop('_P'), f.pop('_R'), f['_side']
        c = P[0, :2]
        xy = ring + c
        S = len(xy) * len(heads)
        sxy, shd = np.repeat(xy, len(heads), 0), np.tile(heads, len(xy))
        Qn = np.zeros((S, len(idx)))
        for k in range(len(idx)):
            for lo in range(0, S, 65536):
                hi = min(S, lo + 65536)
                with torch.no_grad():
                    Qn[lo:hi, k] = model.score(torch.tensor(np.repeat(P[k][None] - [0, 0, floor_z], hi - lo, 0), dtype=torch.float32, device=device),
                                               torch.tensor(np.repeat(Rw[k][None], hi - lo, 0), dtype=torch.float32, device=device),
                                               torch.tensor(sxy[lo:hi], dtype=torch.float32, device=device),
                                               torch.tensor(shd[lo:hi], dtype=torch.float32, device=device),
                                               ctx.expand(hi - lo, -1), side=side, planted=True).cpu().numpy()
        mean_n = Qn.mean(1)
        d_s, d1, d2 = (t.query(xy)[0] if t is not None else np.full(len(xy), np.inf) for t in trees)
        clear = np.repeat((d_s >= FOOT_CLEARANCE_M) & (d1 >= FOOT_CLEARANCE_M) & (d2 >= FOOT_CLEARANCE_M), len(heads))
        dir_ = np.arctan2(c[1] - sxy[:, 1], c[0] - sxy[:, 0])
        clear &= np.abs(np.angle(np.exp(1j * (shd - np.pi / 2 - dir_)))) <= np.radians(FACE_DEG)
        ok_front = np.abs(np.angle(np.exp(1j * (shd - np.pi / 2 - into)))) <= np.radians(front_deg)
        if front_part:
            okp, fpi = part_face_mask(ep.E, sxy, shd, front_deg)
            f['front_part'] = dict(fpi, clear_front=int((clear & ok_front).sum()), clear_part_face=int((clear & okp).sum()))
            ok_front = ok_front | okp
        clear &= ok_front
        if clear.any():
            bn = int(np.argmin(np.where(clear, mean_n, 1e9)))
            f['nll_best'] = round(float(mean_n[bn]), 2)
            f['stance'] = dict(pelvis_xy=[round(float(v), 3) for v in sxy[bn]],
                               facing_deg=round(float((np.degrees(shd[bn]) - 90. + 180.) % 360. - 180.), 1),
                               nll_along=[round(float(v), 2) for v in Qn[bn]])
        else:
            f['nll_best'], f['stance'] = None, None


def add_template_prior(cands, prior, is_push):
    """Add a prior over grasp templates (nats) to the body cost: prior[grasp] for a template it names, else prior['prehensile']
    for a prehensile candidate (0 for an unnamed non-prehensile one). nll_body keeps the body cost."""
    for f in cands:
        if f.get('nll_best') is not None and 'nll_body' not in f:
            f['nll_body'] = f['nll_best']
            dflt = 0.0 if (f.get('variant') == 'push' or is_push(f['candidate_dir'])) else float(prior.get('prehensile', 0.0))
            f['type_prior'] = float(prior.get(f['grasp'], dflt))
            f['nll_best'] = round(f['nll_body'] + f['type_prior'], 3)


def rank_key(f):
    """Ranking: the body cost (with any prior), then the validation's violation, then the worst pad distance."""
    return (f.get('nll_best') is None, f.get('nll_best') or 0, f['violation'], f['worst_pad_mm'] or 99)
