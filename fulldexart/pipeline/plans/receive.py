"""The receiving hand of a press-and-receive interaction (a dispenser's pump): one hand presses the pump, the other is held
cupped under the spout. The cupped hand is a pose, not simulated: it touches nothing.

receive_candidates: the cupped hand under the spout, one pose per hand direction, clear of the object and of the pressing
    hand's sweep over a body motion of the episode; the stance planning chooses among them.
receive_targets: the body's own hand in the cupped finger pose laid on each candidate, and the receive spec the body motion
    generation reads (the receiving hand's target and timing).
"""
import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from fulldexart.grasp_synthesis.grasp_taxonomy import contact as hand_kinematics
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions
from fulldexart.pipeline.plans import split_episode
from fulldexart.scene import body_model, episode_frame, episode_object, pose_refinement

CLEAR, ABOVE, FLOOR, HANDS = .002, .015, .012, .008   # m: hand-object gap; hand rim below the pressed spout tip; hand above
#                                                       the counter; skin to skin between the two hands
PUMP_LABEL = 'pump_head'                              # the pressed part
LEAD_FRAMES = 2                                       # the cupped hand is in place this many frames before the press starts
AFTER_S = .6                                          # s: it stays this long after the pressing hand releases (the drop falls)
PROMPT_EVERY = 4                                      # frames between the receiving wrist's prompts over the hold
CANDIDATES_FILE, HAND_FILE, SPEC_FILE = 'receive_cands.npz', 'receive_hand.npz', 'receive_spec.json'
SEARCH_THREADS = 4                                    # torch threads of the candidate search (the hand model's forward pass
#                                                       changes in the last bits with the thread count)

# The cupped right hand (MANO, the mean hand shape, the finger pose relative to the flat hand): fingers together and flexed as
# real hands conforming to a bowl, the thumb alongside the index finger. The receiving left hand is its mirror image. The pose
# is fitted with the wrist fixed (500 steps): the four finger pads and the palm touching a sphere of 8 cm radius, adjacent
# fingertip pads 18 mm apart, the thumb pad 21 mm from the index finger's proximal phalanx, under a small pose prior.
CUP_BETAS = (0.,) * 10                                # MANO shape coefficients: the mean hand
CUP_HAND_POSE = (
    -0.1600527, -0.4567993, 0.52691144, 0.25849342, -0.018600846, 0.37770894, -0.21732113, 0.05183021, -0.074172884,
    -0.45663866, -0.28151342, 0.5429565, -0.25248793, -0.2213494, 0.3365537, 0.26664177, 0.052204043, 0.01721392,
    -0.47681752, 0.33865553, 0.38052693, -0.08819194, 0.17795736, 0.2413213, 0.1384169, 0.09559896, -0.211598,
    -0.2963597, 0.10088069, 0.53327507, -0.17394628, -0.2792054, 0.26224083, 0.12982693, 0.26099527, 0.07015738,
    0.020043485, -0.31086668, -0.2464939, -0.18035948, -0.31946155, 0.03848266, 0.15979654, -0.2778233, 0.099048495)
HOLLOW_DEPTH = .018                                   # m: the hollow of the cup above the palm, along the palm normal


@contextlib.contextmanager
def _torch_threads(n):
    """torch's thread count n inside the block, the caller's after it."""
    prev = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def cup_hand():
    """The cupped right hand in the MANO frame: skin (778, 3), the palm normal (into the cup) and the hollow's centre. The mesh
    is computed on one thread, so that it does not depend on the thread count."""
    params = dict(betas=np.asarray(CUP_BETAS, np.float32), global_orient=np.zeros(3, np.float32),
                  hand_pose=np.asarray(CUP_HAND_POSE, np.float32), transl=np.zeros(3, np.float32), scale=1., is_rhand=True)
    with _torch_threads(1), torch.no_grad():
        V, J = hand_kinematics.mano_forward(params, 'cpu')
    V, J = V.numpy().reshape(-1, 3).astype(float), J.numpy().reshape(-1, 3).astype(float)
    pads = split_episode.pad_vertices()
    palm = V[pads[15]].mean(0)
    n = np.cross(J[1] - J[0], J[7] - J[0])
    n /= np.linalg.norm(n)
    if (V[pads[5]].mean(0) - palm) @ n < 0:
        n = -n
    return V, n, palm + n * HOLLOW_DEPTH


def _rigid(A, B):
    """The least-squares rigid map of point set A onto point set B: x -> (x - ca) @ Rk.T + cb. -> (Rk, ca, cb)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    Rk = (U @ np.diag([1., 1., float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt).T
    return Rk, ca, cb


def body_cup_hand(body_run, hand_pose_right):
    """The body's own left hand in the cupped finger pose (the right hand's pose mirrored, in the body model's convention) on
    the first frame of a body motion. -> skin (778, 3), wrist and hand joints (16, 3), finger pose (1, 45)."""
    zr = np.load(Path(body_run) / 'manipulation_motion_full.npz', allow_pickle=True)
    model = body_model.full_shape_smplx('cpu', json.loads(str(zr['native_smplx_hand_json'])).get('gender', 'male'))
    betas = torch.tensor(np.asarray(zr['production_betas'], np.float32)).reshape(1, -1)[:, :model.num_betas]
    mean = np.asarray(model.left_hand_mean.detach().cpu(), float).reshape(15, 3)
    hp_l = (np.asarray(hand_pose_right, float).reshape(15, 3) * np.array([1., -1., -1.]) - mean).reshape(1, 45)

    def t_(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32)
    prep = dict(model=model, betas=betas, left_hand_pose=t_(hp_l), right_hand_pose=t_(zr['right_hand_pose'][:1]))
    with torch.no_grad():
        o = pose_refinement.body_geometry(t_(zr['body_pose'][:1]), t_(zr['global_orient'][:1]), t_(zr['transl'][:1]), prep,
                                          return_verts=True)
    rid = np.asarray(body_model.mano_smplx_vertex_ids('left'))
    return o.vertices[0, rid].numpy().astype(float), o.joints[0, [20, *range(25, 40)]].numpy().astype(float), hp_l


def pump_fields(episode_dir):
    """The episode's object in its own frame (Y up, metres) and its pump: the moving group at the start of its stroke, the
    stroke, and the signed-distance fields of the base and of the moving group (2 mm grid). -> (asset, pump)."""
    scen = json.loads((Path(episode_dir) / 'scenario.json').read_text(encoding='utf-8'))
    A = split_episode.asset(scen['object_class'], scen['asset_source'], scen['model_id'])
    return A, split_episode.bind_parts(A, PUMP_LABEL, spacing=.002)


def spout_direction(parts, labels, joint):
    """Horizontal unit vector from the pump axis to the outlet: the nozzle part where the asset has one, else the pressed
    part's own farthest reach from the axis; None when the shape is round about the axis (no outlet to read)."""
    inv = {v: k for k, v in labels.items()}
    O = np.asarray(joint.get('origin') or [0, 0, 0], float)
    src = inv.get('nozzle') or inv.get('extension_nozzle')
    if src is None:
        src = joint['pid']
    V = np.asarray(parts[src][0], float)
    r = (V - O)[:, [0, 2]]
    d = np.linalg.norm(r, axis=1)
    k = r[d >= np.percentile(d, 90)].mean(0)
    n = np.linalg.norm(k)
    if n < 0.012:                                     # within a finger pad of the axis: no measurable direction
        return None
    return np.array([k[0] / n, 0., k[1] / n])


def _footprint(Vh, Fl):
    """The palm-up hand's plan footprint (hand frame, hollow at the origin, 2 mm grid): where a falling drop lands on the
    palm and fingers (the thumb is the cup's rim), the cells at least 6 mm inside the outline in order of distance from the
    hollow, their landing heights and insets."""
    import open3d as o3d
    rov = np.asarray(hand_regions.region_of_vertex())
    sc = o3d.t.geometry.RaycastingScene()
    bowl = np.flatnonzero(~np.isin(rov[Fl].max(1), (0, 1, 2)) & ~np.isin(rov[Fl].min(1), (0, 1, 2)))
    sc.add_triangles(o3d.core.Tensor(Vh.astype(np.float32)), o3d.core.Tensor(Fl[bowl].astype(np.uint32)))
    g = np.arange(-.14, .14, .002)
    GX, GZ = np.meshgrid(g, g, indexing='ij')
    rays = np.stack([GX.ravel(), np.full(GX.size, .2), GZ.ravel(), np.zeros(GX.size), -np.ones(GX.size), np.zeros(GX.size)],
                    1).astype(np.float32)
    hit = sc.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy().reshape(GX.shape)
    inset = ndimage.distance_transform_edt(np.isfinite(hit)) * .002
    land_y = .2 - hit
    cand = np.argwhere(inset >= .006)                # at least 6 mm inside the outline: a drop stays on the hand
    cand = cand[np.argsort(np.hypot(g[cand[:, 0]], g[cand[:, 1]]))]
    return g, cand, inset, land_y


def receive_candidates(episode_dir, body_run, out=None):
    """The cupped left hand under the spout, in the object's frame. The drop line runs straight down from the spout tip with
    the pump pressed; for each hand direction (15 degree steps, the fingers pointing away from the person) and each height
    (from 15 mm under the pressed tip down to the counter, 1 cm steps) the search takes the hand position whose hollow is
    nearest the drop line with the skin at least CLEAR from the object and HANDS from the pressing hand's skin over the
    press and the release of `body_run`. The body's own hand in the cupped finger pose is laid on the template first, so the
    search clears the skin the arm shows. The best pose of every direction is kept: which one is used is the stance
    planning's choice, since the forearm must come from the body.

    Writes `out` (default <episode>/stage3/receive_cands.npz). -> {status, path, candidates: [(yaw_deg, drop_offset_mm,
    side_cos)]}; status 'failed' (no file written) when no direction has a clear pose. Runs on SEARCH_THREADS torch threads."""
    with _torch_threads(SEARCH_THREADS):
        return _candidates(Path(episode_dir), Path(body_run), out)


def _candidates(episode_dir, body_run, out):
    out = Path(out) if out is not None else episode_dir / 'stage3' / CANDIDATES_FILE
    Vr, n, hol = cup_hand()
    M = np.array([-1., 1, 1])                          # the left hand: the right hand's mirror image
    Vl, nl, hl = Vr * M, n * M, hol * M
    Fl = hand_kinematics.mano_faces(dict(is_rhand=True))[:, ::-1]
    hp_r = np.asarray(CUP_HAND_POSE, np.float32)
    Vs, Js, _ = body_cup_hand(body_run, hp_r)
    Rk, ca, cb = _rigid(Vs, Vl)
    Vb = (Vs - ca) @ Rk.T + cb
    print(f'receive: the body hand on the cupped template, rmse {np.sqrt(((Vb - Vl) ** 2).sum(1).mean()) * 1e3:.2f} mm, '
          f'max {np.linalg.norm(Vb - Vl, axis=1).max() * 1e3:.1f} mm', flush=True)
    Vl = Vb

    A, P = pump_fields(episode_dir)
    up = np.array([0, 1., 0])
    sp = spout_direction(A['parts'], A['labels'], dict(P['joint'], pid=A['inv'][PUMP_LABEL]))
    # the spout tip at rest: the farthest point of the nozzle (or of the pump head) from the pump axis, the lowest of those
    Ah = np.asarray(A['parts'][A['inv'][PUMP_LABEL]][0], float)
    Oc = np.array([Ah[:, 0].mean(), 0, Ah[:, 2].mean()])
    noz = A['inv'].get('nozzle')
    trav = P['hi'] - P['lo']
    moving = noz is None or noz in P['moving']
    if noz is not None:
        Vt = np.asarray(A['parts'][noz][0], float) + (P['lo'] * P['axis'] if moving else 0)
    else:
        Vt = P['Va']
    r = np.linalg.norm((Vt - Oc)[:, [0, 2]], axis=1)
    far = Vt[r >= np.percentile(r, 97)]
    tip = far[np.argmin(far[:, 1])]
    tip_p = tip + P['axis'] * trav if moving else tip.copy()
    y0 = min(P['Vb'][:, 1].min(), P['Va'][:, 1].min())
    # the palm-up frame: palm normal -> +Y, the hollow at the origin
    R0 = R.align_vectors(np.array([[0, 1., 0]]), np.array([nl]))[0].as_matrix()
    Vh = (Vl - hl) @ R0.T
    wr = ((Js[0] - ca) @ Rk.T + cb - hl) @ R0.T
    top, low = Vh[:, 1].max(), Vh[:, 1].min()
    y_hi = tip_p[1] - ABOVE - top
    heights = [y for y in y_hi - np.arange(0, .061, .01) if y >= y0 + FLOOR - low]
    person = sp if sp is not None else np.array([0, 0, 1.])
    left = np.cross(up, -person)                       # the person faces -person; their left
    shift = torch.tensor(P['axis'] * trav, dtype=torch.float32)

    def pen(x):                                        # the object with the pump pressed
        return torch.minimum(P['fb'](x), P['fa'](x - shift))

    # the pressing hand as the body motion moves it, press and release, while the cup is held: every second frame's skin, in the
    # object's frame, thinned on a 4 mm lattice (one point per cell)
    Mo = np.asarray(episode_object.object_world_matrix(episode_dir)[0], float)
    Moi = np.linalg.inv(Mo)
    zr = np.load(body_run / 'manipulation_motion_full.npz', allow_pickle=True)
    m0, m1 = [int(x) for x in json.loads((body_run / 'prior_motion_report.json').read_text(encoding='utf-8'))['segments']['manipulation']]
    Wmi = np.linalg.inv(np.asarray(episode_frame.world_to_solver(episode_dir), float))
    idr = np.asarray(body_model.mano_smplx_vertex_ids('right'))
    Vr_ = np.asarray(zr['smplx_vertices'], float)[max(m0 - 8, 0):min(m1 + 30, len(zr['body_pose'])):2][:, idr]
    Vp = (Vr_.reshape(-1, 3) @ Wmi[:3, :3].T + Wmi[:3, 3]) @ Moi[:3, :3].T + Moi[:3, 3]
    Vp = Vp[np.unique(np.floor(Vp / .004).astype(np.int64), axis=0, return_index=True)[1]]
    print(f'receive: pressing hand sweep {Vr_.shape[0]} frames, {len(Vp)} points', flush=True)
    sweep = cKDTree(torch.tensor(Vp, dtype=torch.float32).numpy())

    g_, cand, inset, land_y = _footprint(Vh, Fl)
    Lc = np.stack([g_[cand[:, 0]], np.zeros(len(cand)), g_[cand[:, 1]]], 1)
    sub = np.arange(0, 778, 2)
    best_y = {}
    for y_h in heights:
        for yaw in np.radians(np.arange(0, 360, 15)):
            Ry = R.from_rotvec(yaw * up).as_matrix()
            Vy = Vh @ Ry.T
            fa = -(wr @ Ry.T)
            fa[1] = 0
            fa /= np.linalg.norm(fa)                   # fingers forward (wrist -> hollow)
            side_ok = float((-fa) @ (left * .7 + person * .7) / np.linalg.norm(left * .7 + person * .7))
            if side_ok < .25:
                continue
            pos_all = np.array([tip_p[0], y_h, tip_p[2]]) - Lc @ Ry.T
            hit_i = None
            # candidates in order of distance from the hollow, tested in batches on every second vertex; the first that
            # passes is checked on all vertices
            for s0 in range(0, len(pos_all), 96):
                pc = pos_all[s0:s0 + 96]
                Xb = torch.tensor(Vy[sub][None] + pc[:, None], dtype=torch.float32)
                with torch.no_grad():
                    ok = pen(Xb.reshape(-1, 3)).reshape(len(pc), -1).min(1).values >= CLEAR
                    if ok.any():
                        io_ = torch.nonzero(ok).flatten()
                        dd_ = sweep.query(Xb[io_].reshape(-1, 3).numpy(), distance_upper_bound=HANDS * 2)[0].reshape(len(io_), -1).min(1)
                        ok = torch.zeros_like(ok)
                        ok[io_] = torch.as_tensor(dd_ >= HANDS)
                for q in torch.nonzero(ok).flatten().tolist():
                    i_ = s0 + q
                    Xt = torch.tensor(Vy + pos_all[i_], dtype=torch.float32)
                    with torch.no_grad():
                        dd = float(pen(Xt).min())
                        hh = float(sweep.query(Xt.numpy())[0].min())
                    if dd >= CLEAR and hh >= HANDS:
                        hit_i = (i_, dd, hh)
                        break
                if hit_i is not None:
                    break
            if hit_i is None:
                continue
            i_, dd, hh = hit_i
            off = float(np.linalg.norm(Lc[i_]))
            sc = off * 1e3 + (1 - side_ok) * 15 + (y_hi - y_h) * 1e3 * .15     # a little nearer the spout is better, not
            row = (sc, yaw, pos_all[i_], off, dd, side_ok, float(inset[cand[i_, 0], cand[i_, 1]]),  # at the hollow's cost
                   float(land_y[cand[i_, 0], cand[i_, 1]]), hh)
            k_ = int(round(np.degrees(yaw)))
            if k_ not in best_y or sc < best_y[k_][0]:
                best_y[k_] = row
    if not best_y:
        info = dict(tip=np.round(tip, 3).tolist(), y0=round(float(y0), 3), travel=round(trav, 4), top=round(float(top), 3),
                    low=round(float(low), 3), spout=None if sp is None else np.round(sp, 2).tolist())
        print(f'receive: no clear receive pose {json.dumps(info)}', flush=True)
        return dict(status='failed', reason='no clear receive pose', path=None, **info)
    ks = sorted(best_y)
    Xc = np.stack([(Vh @ R.from_rotvec(best_y[k_][1] * up).as_matrix().T) + best_y[k_][2] for k_ in ks])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X_local=Xc, X_world=Xc @ Mo[:3, :3].T + Mo[:3, 3], faces=Fl, hp_right=np.asarray(hp_r, float),
             betas=np.asarray(np.asarray(CUP_BETAS, np.float32), float), yaw_deg=np.array(ks, float),
             pos=np.stack([best_y[k_][2] for k_ in ks]), drop_offset_mm=np.array([best_y[k_][3] * 1e3 for k_ in ks]),
             clear_mm=np.array([best_y[k_][4] * 1e3 for k_ in ks]), side_cos=np.array([best_y[k_][5] for k_ in ks]),
             inset_mm=np.array([best_y[k_][6] * 1e3 for k_ in ks]), hands_gap_mm=np.array([best_y[k_][8] * 1e3 for k_ in ks]))
    cands = [(k_, round(best_y[k_][3] * 1e3, 1), round(best_y[k_][5], 2)) for k_ in ks]
    print(f'receive: candidates (direction deg, drop offset mm, side cos) {cands}', flush=True)
    return dict(status='ok', path=str(out), candidates=cands)


def receive_targets(episode_dir, body_run, ik_prior, candidates=None, hand_out=None, spec_out=None):
    """From the cupped-hand candidates to what the body motion generation reads: the body's own left hand in the cupped finger
    pose laid rigidly on each candidate's skin, its 16 joints in the world (the order of the two-hand stance planning) and the
    finger pose in the body model's convention; and the receive spec (the hand file, the hold's timing, the pose prior
    weight `ik_prior` of the receiving arm's key body poses).

    Writes `hand_out` (default <episode>/stage3/receive_hand.npz: X_world (C, 778, 3), hp_left_smplx, joints_world (C, 16, 3),
    yaw_deg, drop_offset_mm) and `spec_out` (default <episode>/stage3/receive_spec.json; the hand file is named relative to
    it). -> {status, hand, spec, candidates}."""
    episode_dir = Path(episode_dir)
    st3 = episode_dir / 'stage3'
    candidates = Path(candidates) if candidates is not None else st3 / CANDIDATES_FILE
    hand_out = Path(hand_out) if hand_out is not None else st3 / HAND_FILE
    spec_out = Path(spec_out) if spec_out is not None else st3 / SPEC_FILE
    z = np.load(candidates, allow_pickle=True)
    Vs, Js, hp_l = body_cup_hand(body_run, z['hp_right'])
    Xs = np.asarray(z['X_world'], float)
    Jw = []
    for X in Xs:
        Rk, ca, cb = _rigid(Vs, X)
        res = np.linalg.norm((Vs - ca) @ Rk.T + cb - X, axis=1)
        if res.max() > .01:
            return dict(status='failed', reason="the candidates are not this body's hand", hand=None, spec=None)
        Jw.append((Js - ca) @ Rk.T + cb)
    print(f'receive: {len(Xs)} candidates on the body hand, last rmse {np.sqrt((res ** 2).mean()) * 1e3:.2f} mm', flush=True)
    hand_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(hand_out, X_world=Xs, hp_left_smplx=hp_l.reshape(45), joints_world=np.stack(Jw), yaw_deg=np.asarray(z['yaw_deg'], float),
             drop_offset_mm=np.asarray(z['drop_offset_mm'], float))
    spec_out.write_text(json.dumps(dict(pose=hand_out.name if hand_out.parent == spec_out.parent else str(hand_out),
                                        lead_frames=LEAD_FRAMES, after_s=AFTER_S, every=PROMPT_EVERY, ik_prior=ik_prior), indent=1), encoding='utf-8')
    return dict(status='ok', hand=str(hand_out), spec=str(spec_out), candidates=len(Xs))
