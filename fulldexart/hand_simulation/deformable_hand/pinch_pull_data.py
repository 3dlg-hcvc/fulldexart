"""Pinch-and-pull contacts for the learned contact model: a finger pad presses an object and pulls, solved with the hand
tissue model (the press contacts' FEM steps: region rule, predictor, solver); one npz per contact in the press
contacts' layout, so learn_data turns the folder into training shards.

    python -m fulldexart.hand_simulation.deformable_hand.pinch_pull_data --out RAW/pinch_pull --start 0 --cases 3037
    python -m fulldexart.hand_simulation.deformable_hand.pinch_pull_data --out RAW/pinch_pull --start 3400 --cases 29

Contact k (drawn from (seed, k)):
  pose      every finger and the thumb flexed at random (hand_data.sample_pose)
  site      a finger segment (weights: index distal 4, middle 1.5; middle finger 3, 1.5; ring and little 2, 1;
            thumb distal 4, proximal 1.5) and a side (palmar 0.5, radial 0.2, ulnar 0.2, tip 0.1), a skin vertex by
            area; approach = its normal tilted 0-25 deg; the object backed off until nothing else touches (redrawn when
            the first contact lands more than 4 mm from the site or off the fingers)
  object    plate (0.25: a 20-40 mm rounded box face), capsule (0.35: radius 2-15 mm log-uniform, axis anywhere in
            the tangent plane), edge (0.3: a rounded box edge, radius 0.5-3 mm, 22-68 deg flanks, any direction),
            sphere (0.1: radius 5-30 mm log-uniform)
  friction  mu 0.3-1.5
  press     to 1-20 N (log-uniform; the press stops earlier at 75 % of the tissue thickness, at most 6 mm, or an
            element at J 0.12)
  slide     4-10 mm in a random tangent direction; 'depth' (0.4: the finger posture held), 'force' (0.4: the normal force
            held at the press value), 'reverse' (0.2: the press drifts 0.2-0.8 mm per mm of depth against the slide,
            +-60 deg, a closing preload; then the force-held slide)
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand import fem, obstacles
from fulldexart.hand_simulation.deformable_hand import hand_data as HD
from fulldexart.hand_simulation.deformable_hand.fem import State
from fulldexart.hand_simulation.deformable_hand.hand_region import JOINT_NAMES, SIDES, HandRegions
from fulldexart.hand_simulation.deformable_hand.pose_track import pose_predictor

CASE0 = 40_000_000                      # contact ids of this set (unique among the training sets; % 10 split kept)
SEG_W = {3: 4.0, 2: 1.5, 6: 3.0, 5: 1.5, 12: 2.0, 11: 1.0, 9: 2.0, 8: 1.0, 15: 4.0, 14: 1.5}
SIDE_W = {'palmar': 0.5, 'radial': 0.2, 'ulnar': 0.2, 'tip': 0.1}
OBJ_W = {'plate': 0.25, 'capsule': 0.35, 'edge': 0.3, 'sphere': 0.1}
PROTO_W = {'depth': 0.4, 'force': 0.4, 'reverse': 0.2}
FORCE_RANGE = (1.0, 20.0)
SLIDE_RANGE = (4.0, 10.0)
MU_RANGE = (0.3, 1.5)
PRESS_MIN_J = 0.12                      # the press stops at this element volume ratio
PRESS_STEP = 0.2e-3
SLIDE_STEP = 0.25e-3
MAX_STEPS = 100
P_ON_KPA = 2.0                          # a node carries contact above this pressure


def unit(v):
    return v / np.linalg.norm(v)


def rand_object(kind, rng, site, m):
    """An object touching `site` from the +m side (outward normal -m there)."""
    e1, e2 = HD.tangent_basis(m)
    ang = rng.uniform(0, 2 * np.pi)
    a1 = np.cos(ang) * e1 + np.sin(ang) * e2                     # a random tangent direction
    if kind == 'plate':
        half, rr = np.array([rng.uniform(10e-3, 20e-3), rng.uniform(10e-3, 20e-3), 3e-3]), 1e-3
        Rf = np.stack([a1, np.cross(-m, a1), -m], 1)
        c = site - Rf @ np.array([0.0, 0.0, half[2]])
        return obstacles.RoundedBox(c, half, Rf, rr), dict(kind='box', center=c.tolist(), half=half.tolist(), R=Rf.tolist(),
                                                            round_r=rr, mode='face')
    if kind == 'capsule':
        r = float(np.exp(rng.uniform(np.log(2e-3), np.log(15e-3))))
        half = max(15e-3, 3 * r)
        c = site + r * m
        return (obstacles.Capsule(c - half * a1, c + half * a1, r),
                dict(kind='capsule', a=(c - half * a1).tolist(), b=(c + half * a1).tolist(), radius=r))
    if kind == 'edge':
        half = np.array([rng.uniform(10e-3, 20e-3), 6e-3, 6e-3])
        rr = float(min(np.exp(rng.uniform(np.log(0.5e-3), np.log(3e-3))), 0.9 * half.min()))
        Rf = np.stack([a1, np.cross(-m, a1), -m], 1) @ Rotation.from_rotvec([rng.uniform(np.pi / 8, 3 * np.pi / 8), 0, 0]).as_matrix()
        u = Rf.T @ (-m)
        loc = np.where(np.abs(u) < 1e-9, 0.0, np.sign(u) * (half - rr))
        c = site - (Rf @ loc + rr * (-m))
        return obstacles.RoundedBox(c, half, Rf, rr), dict(kind='box', center=c.tolist(), half=half.tolist(), R=Rf.tolist(),
                                                            round_r=rr, mode='edge')
    if kind == 'sphere':
        r = float(np.exp(rng.uniform(np.log(5e-3), np.log(30e-3))))
        c = site + r * m
        return obstacles.Sphere(c, r), dict(kind='sphere', center=c.tolist(), radius=r)
    raise ValueError(kind)


def draw(hr, k, seed):
    """The random geometry of contact k (fem_case's g)."""
    rng = np.random.default_rng([seed, k])
    m_ = hr.model
    flex = HD.sample_pose(rng)
    pose = hr.pose(flex)
    ok = HD.site_candidates(hr, pose)
    x_skin = pose.x[:m_.n_skin]
    segs = np.array(list(SEG_W))
    wseg = np.array([SEG_W[j] for j in segs])
    fingers = np.isin(hr.skin_label, segs)
    for attempt in range(30):
        j = int(rng.choice(segs, p=wseg / wseg.sum()))
        sides = [s for s in SIDE_W if np.any(ok & (hr.skin_label == j) & (hr.skin_side == SIDES.index(s)))]
        if not sides:
            continue
        ws = np.array([SIDE_W[s] for s in sides])
        side = str(rng.choice(sides, p=ws / ws.sum()))
        sv = HD.sample_vertex(hr, rng, ok, j, SIDES.index(side))
        site = x_skin[sv]
        n_s = pose.skin_normals[sv]
        tilt = np.radians(rng.uniform(0, 25))
        e1, e2 = HD.tangent_basis(n_s)
        az = rng.uniform(0, 2 * np.pi)
        m = unit(np.cos(tilt) * n_s + np.sin(tilt) * (np.cos(az) * e1 + np.sin(az) * e2))
        kinds = list(OBJ_W)
        kind = str(rng.choice(kinds, p=np.array([OBJ_W[x] for x in kinds]) / sum(OBJ_W.values())))
        obj0, ospec = rand_object(kind, rng, site, m)
        try:
            shift, first = HD.back_off(obj0, x_skin, m, 0.5 * hr.contact['dhat'])
        except RuntimeError:
            continue
        if not ok[first] or not fingers[first] or np.linalg.norm(x_skin[first] - site) > 4e-3:
            continue
        break
    else:
        raise RuntimeError('no reachable finger site in 30 draws')
    obj = HD.ShiftedObstacle(obj0, shift * m)
    ospec['shift'] = (shift * m).tolist()
    e1, e2 = HD.tangent_basis(m)
    ang = rng.uniform(0, 2 * np.pi)
    sdir = np.cos(ang) * e1 + np.sin(ang) * e2
    protos = list(PROTO_W)
    proto = str(rng.choice(protos, p=np.array([PROTO_W[x] for x in protos])))
    drift = np.zeros(3)
    rho = 0.0
    if proto == 'reverse':
        rho = float(rng.uniform(0.2, 0.8))
        drift = -rho * (Rotation.from_rotvec(m * np.radians(rng.uniform(-60, 60))).as_matrix() @ sdir)
    force = float(np.exp(rng.uniform(*np.log(FORCE_RANGE))))
    slide = float(np.round(rng.uniform(*SLIDE_RANGE) * 4) / 4)
    mu = float(rng.uniform(*MU_RANGE))
    spec = dict(object=kind, protocol=proto, force=force, slide_mm=slide, mu=mu, rho=rho, segment=int(j), side=side,
                tilt_deg=float(np.degrees(tilt)))
    return dict(spec=spec, flex=flex, pose=pose, x_skin=x_skin, sv=sv, j=j, m=m, obj=obj, ospec=ospec,
                first=first, sdir=sdir, drift=drift, slide_mm=slide, mu=mu, force=force, protocol=proto, side=side,
                tilt_deg=float(np.degrees(tilt)))


def metrics(x_def, fn, ft, A_mm2, m, sdir, mu, slipping):
    """Per-step contact summary. x_def (n, 3) deformed skin (m); fn / ft (n, 3) the normal and friction force of the
    object on the hand (N); A_mm2 (n,) nodal areas; m the approach (into the object), sdir the slide direction of the
    hand; slipping (n,) bool."""
    fnm = np.linalg.norm(fn, axis=1)
    ftm = np.linalg.norm(ft, axis=1)
    p = fnm / np.maximum(A_mm2, 1e-12) * 1e3                       # kPa
    on = p > P_ON_KPA
    F = (fn + ft).sum(0)
    N = float(-F @ m)
    Ft = F - (F @ m) * m
    side = np.cross(m, sdir)
    tot_n, tot_t = float(fnm.sum()), float(ftm.sum())
    a_on = float(A_mm2[on].sum())
    w = fnm
    cen = (x_def * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else np.full(3, np.nan)
    return dict(N=N, T_pull=float(-Ft @ sdir), T_side=float(Ft @ side), T_net=float(np.linalg.norm(Ft)),
                ratio_cosim=tot_t / max(mu * tot_n, 1e-12), ratio_net=float(np.linalg.norm(Ft)) / max(mu * N, 1e-12),
                sum_n=tot_n, sum_t=tot_t, area_mm2=a_on, peak_kpa=float(p.max()) if len(p) else 0.0,
                slip_frac=float(A_mm2[on & slipping].sum() / a_on) if a_on > 0 else 0.0,
                centroid=cen.tolist(), nodes_on=int(on.sum()))


def fem_case(hr, k, g, verbose=True):
    """Press then slide for a geometry g (`draw`): press along g['m'] (drifting g['drift'] per unit depth) to
    g['force'], then g['slide_mm'] along g['sdir'] at that depth ('depth') or with the normal force held ('force' /
    'reverse'). Returns (meta, steps, arrays)."""
    spec, pose, x_skin, sv, j, m, obj, ospec, first, sdir = (g[k_] for k_ in ('spec', 'pose', 'x_skin', 'sv', 'j', 'm', 'obj',
                                                                              'ospec', 'first', 'sdir'))
    mu, slide_mm, force_t = float(g['mu']), float(g['slide_mm']), float(g['force'])
    tic0 = time.perf_counter()
    m_ = hr.model
    thick = HD.tissue_thickness(hr, pose, x_skin[first])
    depth_max = float(min(0.75 * thick, 6e-3))
    pivot = x_skin[first].copy()
    phases = [('slide', dict(dir=sdir, dist=slide_mm * 1e-3))]
    zone = np.zeros(m_.n_skin, bool)
    for R, t in HD.planned_poses(m, depth_max, phases, pivot, pivot):
        zone |= obj.query((x_skin - pivot) @ R.T + pivot + t)[0] < 0.3e-3
    if np.any(g['drift']):                          # the drifted press path too
        for d_ in np.linspace(0, depth_max, 6):
            zone |= obj.query(x_skin + d_ * m + d_ * g['drift'])[0] < 0.3e-3
            zone |= obj.query(x_skin + d_ * m + d_ * g['drift'] + slide_mm * 1e-3 * sdir)[0] < 0.3e-3
    el, segs = hr.segments(pose, x_skin[zone], neighbours=1)
    vol = hr.volume(pose, el)
    solver = hr.solver(vol, obj, mu=mu, pivot=pivot)
    HD._LIVE.append(solver)
    gid = vol.meta['global_ids']
    free = np.flatnonzero(~vol.rigid)
    cid = solver.contact.ids
    free_glob = np.zeros(len(m_.nodes), bool)
    free_glob[gid[free]] = True
    rigid_skin = np.flatnonzero(~free_glob[:m_.n_skin])
    meta = dict(case=k, spec=spec, flex={f: list(v) for f, v in g['flex'].items()},
                site=dict(drawn_vertex=int(sv), joint=int(j), joint_name=JOINT_NAMES[int(j)], side=g['side'],
                          contact_vertex=int(first), contact_joint=int(hr.skin_label[first]),
                          contact_side=SIDES[int(hr.skin_side[first])], approach=m.tolist(), tilt_deg=float(g['tilt_deg']),
                          tissue_mm=thick * 1e3, first_to_site_mm=float(np.linalg.norm(x_skin[first] - x_skin[sv]) * 1e3)),
                object=ospec, mu=mu, force_target=force_t, depth_max=depth_max, slide_dir=sdir.tolist(),
                phases=[('slide', dict(dir=sdir.tolist(), dist=slide_mm * 1e-3))], pivot=pivot.tolist(),
                region=dict(mode='segments', segments=segs, nodes=int(len(gid)), tets=int(len(vol.tets)), free=int(len(free)),
                            contact=int(len(cid))))
    if verbose:
        print(f"contact {k}: {spec} -> {JOINT_NAMES[int(hr.skin_label[first])]}/{SIDES[int(hr.skin_side[first])]} "
              f"({meta['site']['first_to_site_mm']:.1f} mm from the site), tissue {thick * 1e3:.1f} mm, region "
              f"{len(vol.tets)} tets, {len(cid)} candidates", flush=True)
    st = State(x=vol.X.copy(), t=np.zeros(3), R=np.eye(3))
    hist = [(np.eye(3), np.zeros(3), st)]
    rec = dict(R=[], t=[], u=[], fn=[], ft=[], slip=[])
    steps = []
    A = solver.contact.area
    stop = None
    n_solves = [0]

    def trial(t):
        """A solve from the accepted state to translation t (not taken): (state, J, fv, ft, metrics) or a reason."""
        R = np.eye(3)
        n_solves[0] += 1
        guess = pose_predictor(solver, hist, R, t)
        try:
            new = solver.solve_step(st, R, load=np.zeros(3), fixed_t_mask=np.array([True, True, True]), t_target=t,
                                    guess=guess, max_iter=hr.contact['max_iter'], tol=1e-8, lagging=0)
        except RuntimeError as e:
            return f'solver error {e}'
        if not new.info['converged']:
            return 'not converged'
        xr = x_skin[rigid_skin] + t
        pen = obj.query(xr)[0].min() if len(rigid_skin) else np.inf
        if pen < 0:
            return f'rigid skin {pen * 1e6:.0f} um inside the object'
        J = solver.element_J(new.x)
        if J.min() < HD.J_BROKEN:
            return f'element J {J.min():.2f}'
        fv = solver.contact_force_vectors(new)
        ft = new.ft if new.ft is not None else np.zeros_like(fv)
        if ft.shape[1] == 2:
            ft = np.c_[ft, np.zeros(len(ft))]
        slip = new.slip if new.slip is not None else np.zeros(len(cid), np.int8)
        met = metrics(new.x[cid], fv, ft, A * 1e6, m, sdir, mu, slipping=(slip == 2))
        return dict(st=new, t=np.asarray(t, float).copy(), J=J, fv=fv, ft=ft, slip=slip, met=met)

    def accept(res, phase, extra, tic):
        nonlocal st, hist
        st = res['st']
        t = res['t']
        hist = hist[-1:] + [(np.eye(3), t, st)]
        fv, ft, xc = res['fv'], res['ft'], st.x[cid]
        rec['R'].append(np.eye(3))
        rec['t'].append(t)
        rec['u'].append(((st.x[free] - t) - vol.X[free]).astype(np.float32))
        rec['fn'].append(fv.astype(np.float32))
        rec['ft'].append(ft.astype(np.float32))
        rec['slip'].append(res['slip'].astype(np.int8))
        steps.append(dict(phase=phase, **extra, force=(fv + ft).sum(0).tolist(),
                          normal_force=float(np.linalg.norm(fv, axis=1).sum()),
                          torque=np.cross(xc - (pivot + t), fv + ft).sum(0).tolist(), area_mm2=res['met']['area_mm2'],
                          peak_kpa=res['met']['peak_kpa'], min_J=float(res['J'].min()),
                          iterations=int(st.info['iterations']), seconds=round(time.perf_counter() - tic, 3), m=res['met']))

    proto = g['protocol']
    drift = np.asarray(g['drift'], float)                            # the press's tangential drift per unit depth
    d = 0.0
    while d < depth_max - 1e-9 and len(steps) < MAX_STEPS:
        d = min(d + PRESS_STEP, depth_max)
        tic = time.perf_counter()
        r_ = trial(d * m + d * drift)
        if isinstance(r_, str):
            stop = f'press: {r_}'
            break
        accept(r_, 'press', dict(depth=d), tic)
        if steps[-1]['m']['N'] >= force_t or steps[-1]['min_J'] < PRESS_MIN_J:
            break
    reached = bool(steps) and steps[-1]['m']['N'] >= 0.97 * force_t
    hold = None
    if steps and stop is None:
        t0 = d * m + d * drift
        N_hold = min(force_t, steps[-1]['m']['N'])
        hold = N_hold
        k_press = max((steps[-1]['m']['N'] - steps[-2]['m']['N']) / PRESS_STEP, 200.0) if len(steps) > 1 else 2e3   # N/m
        dl = 0.0
        n = int(round(slide_mm * 1e-3 / SLIDE_STEP))
        for i in range(1, n + 1):
            if len(steps) >= MAX_STEPS:
                break
            tic = time.perf_counter()
            t_tan = t0 + i * SLIDE_STEP * sdir
            if proto == 'depth':
                r_ = trial(t_tan)
                if isinstance(r_, str):
                    stop = f'slide: {r_}'
                    break
                accept(r_, 'slide', dict(slide_mm=i * SLIDE_STEP * 1e3, depth=d), tic)
                continue
            # the normal force held: secant on the depth correction dl (along m)
            tries = []
            for it in range(6):
                r_ = trial(t_tan + dl * m)
                if isinstance(r_, str):
                    if not tries and it == 0:
                        dl_try = dl - 0.1e-3                 # back off a little and retry once
                        r_ = trial(t_tan + dl_try * m)
                        if isinstance(r_, str):
                            break
                        dl = dl_try
                    else:
                        break
                N_ = r_['met']['N']
                tries.append((dl, N_, r_))
                if abs(N_ - N_hold) <= max(0.02 * N_hold, 0.03):
                    break
                if len(tries) >= 2 and abs(tries[-1][0] - tries[-2][0]) > 1e-9:
                    kk = (tries[-1][1] - tries[-2][1]) / (tries[-1][0] - tries[-2][0])
                    k_use = kk if kk > 50.0 else k_press
                else:
                    k_use = k_press
                dl = dl + float(np.clip((N_hold - N_) / k_use, -0.3e-3, 0.3e-3))
            if not tries:
                stop = f'slide: {r_ if isinstance(r_, str) else "no solve"}'
                break
            dl, N_, r_ = min(tries, key=lambda x: abs(x[1] - N_hold))
            accept(r_, 'slide', dict(slide_mm=i * SLIDE_STEP * 1e3, depth=d + dl, depth_correction_mm=dl * 1e3,
                                     solves=len(tries)), tic)
    solver.release()
    meta.update(stop=stop, n_steps=len(steps), seconds=round(time.perf_counter() - tic0, 2), press_depth=d,
                force_reached=reached, max_force=float(max([s['m']['N'] for s in steps], default=0.0)), n_solves=n_solves[0],
                N_hold=hold, protocol=proto, drift=drift.tolist())
    arrays = dict(global_ids=gid.astype(np.int32), global_elems=vol.meta['global_elems'].astype(np.int32),
                  rigid=vol.rigid, contact_ids=cid.astype(np.int32), free_ids=free.astype(np.int32),
                  X=vol.X.astype(np.float32), contact_area=A.astype(np.float32))
    if steps:
        arrays.update({k_: np.stack(v) for k_, v in rec.items()})
    return meta, steps, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--start', type=int, default=0, help='first contact id')
    ap.add_argument('--cases', type=int, default=3037, help='number of contacts')
    ap.add_argument('--seed', type=int, default=0, help='random seed')
    ap.add_argument('--worker', default=str(os.getpid()), help="name of this worker's index and error files")
    ap.add_argument('--time-limit', type=float, default=0.0, help='seconds: start no contact after this (0: none)')
    ap.add_argument('--solver', default='cudss', choices=['cudss', 'pardiso'],
                    help='linear solver: cudss (GPU, as the released training data) or pardiso (CPU)')
    a = ap.parse_args()
    fem.data_solver(a.solver)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    hr = HandRegions()
    for k in range(a.start, a.start + a.cases):
        if a.time_limit and time.perf_counter() - tic > a.time_limit:
            break
        f = out / f'case{k:06d}.npz'
        if f.exists() or not HD.claim(out, k):
            continue
        try:
            g = draw(hr, k, a.seed)
            meta, steps, arrays = fem_case(hr, CASE0 + k, g)
            meta.update(seed=a.seed, draw=k)
        except Exception as e:
            traceback.print_exc()
            with open(out / f'errors_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(dict(case=k, seed=a.seed, error=repr(e))) + '\n')
            (out / f'case{k:06d}.claim').unlink(missing_ok=True)
            HD.release_gpu()
            continue
        HD.release_gpu()
        tmp = out / f'case{k:06d}.tmp.npz'
        np.savez_compressed(tmp, meta=json.dumps(meta), steps=json.dumps(steps), **arrays)
        os.replace(tmp, f)
        (out / f'case{k:06d}.claim').unlink(missing_ok=True)
        with open(out / f'index_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(case=k, spec=meta['spec'], stop=meta['stop'], n_steps=meta['n_steps'],
                                     max_force=meta['max_force'], N_hold=meta.get('N_hold'), seconds=meta['seconds'],
                                     contact=[meta['site']['contact_joint'], meta['site']['contact_side']])) + '\n')
        print(f"   -> {meta['n_steps']} steps, max N {meta['max_force']:.2f}, stop: {meta['stop']}, {meta['seconds']:.0f} s",
              flush=True)


if __name__ == '__main__':
    main()
