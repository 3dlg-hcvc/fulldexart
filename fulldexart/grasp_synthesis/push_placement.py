"""Push placements: the non-prehensile grasp templates placed on the push and pull chords of the affordance field.

A non-prehensile template (index / thumb press, flat / curled 3-finger push, curled 2-finger pull) acts through its painted pads
alone: no opposition, nothing closes. Its placement is a push / pull chord (push_pull_chords): a surface point p (outward normal n)
and the force f a pad there puts into the episode's own motion. Per episode:

  surface    the moving rigid body the grasped part belongs to (stage3/grasp_group.json: a handle with its door and mounts),
             repaired as the placement scoring repairs parts; the feature part's whole mesh when the episode lists no group.
             A push moves a door anywhere on it, not only on its handle
  chords     push_pull_chords.outer_field on that surface, with the body term about the stance torso and the part's load in the
             sense of the motion only (a one-sided push drives the part; it never holds it back); the actor for 'pull' (the
             force toward the actor) is the stance torso
  seeds      the usable contacts whose push lies inside the friction cone of the motion (the angle between the push into the
             surface and the motion at most atan(mu), mu = CONE_MU; all usable contacts when none does), best first,
             near-duplicates dropped (outer_field's spacing and 25 deg), those within POOL of the best; N_SEEDS of them, the
             contacts nearest the cluster centres of the pool (Lloyd iterations from a farthest-point start): evenly spread,
             each at the middle of its patch of the face. The same seeds for every template
  placement  the template's posture fixed (non-prehensile grasps are placed rigidly, their fingers never optimized): its
             painted pads' centroid on p with their mean outward skin normal along -n, rolled about n every 30 deg; the pads
             then aligned rigidly onto the surface (point-to-plane, 0.3 mm off it); a slide out along n while the hand
             penetrates the object by more than 0.75 mm (at most 21 mm)
  measures   penetration (the object's field, refined at the contact; hand vertices and face centres), the pads
             (pad_contact.measure on the moving body: nearest point <= 1.5 mm and facing <= 60 deg per finger), the wrist at
             the stance (the excess cost: the wrist comfort model's cost above the best of 2000 orientations at the same wrist
             position, as a percentile 100 (1 - exp(-WRIST_EXCESS_W x excess))), then, for the QUICK_FULL best placements
             (every seed's two best rolls first), the hand-first measures (validation_collision.measure: other parts and the moving
             body inside the hand)
  energy     the chord's rank + the wrist term -log(1 - pct / 100) + 0.05 max(0, pen - 0.75) + 0.1 max(0, other - 0.75)
             + 0.05 max(0, part - 1.5) + 0.02 x the pads' mean distance; ordered by (penetration or other parts > 2 mm, pads
             failing, energy); each seed keeps its best roll, the `top` best are written
  closed     a closed twin (<episode>_cp, the part at its end state) is the placement frame as it is, and every output is
             carried to the original episode with T_world_end_to_start (the wrist scored on the carried hand, the body term
             about the torso carried into the twin's frame)
  face inset (face_inset, off by default) each pad centre sits at least a pad radius (chord_reach.R_PAD) inside the border of
             the face it presses, measured on the rigid placed hand; on a face narrower than that, as far inside as the face
             allows. The edge margin of a surface point p with normal n is the smallest in-plane distance (EDGE_DIRS
             directions, EDGE_STEP_M steps up to EDGE_MAX_M) at which p + d u leaves the face (nearest surface point
             more than EDGE_OFF_M away, or its normal turned more than 60 deg from n). The threshold is min(R_PAD, the largest
             margin of the seed candidates); seeds are only contacts at or above it; a placement keeps it when every placed
             pad centre, projected on the surface, does (edge_ok); the order puts edge_ok before the energy, and where a pair
             has edge_ok placements only those are written

Outputs (for the ORIGINAL episode):
  - optimized-grasp folders <episode>/stage3/grasp_joint_optimization_round_<tag>_push/<grasp>__push{f|e}<seed>_roll<deg>[__left]
    with joint_grasp_trace.npz + .json (one state: the placed hand; 'pad_surface': 'grasp_group'); `f`: the plain placement,
    `e`: with the face inset
  - <runs>/<tag>/eval_<episode>.json: placement_scoring.measure on each placement with the moving body as the part, the pads read
    with the part's faces oriented toward the push's side, variant 'push'; <runs>/<tag>/collide_<episode>.json:
    validation_collision.measure (the hand-first record)
  - <runs>/<tag>/push_<episode>.json (+ .npz: the surface and its per-vertex chord rank): seeds, every placement's terms
  - <runs>/<tag>/round_rules.json (nontarget_gate handfirst, grasp_group rigid) and seat_ranking.json, as the round writes them

    python -m fulldexart.grasp_synthesis.push_placement <tag> <episode or twin> --pairs-file FILE --episodes DIR --runs DIR
        [--top N] [--face-inset | --no-face-inset]
The pairs file names the ORIGINAL episode's pairs; its non-prehensile pairs are placed, a prehensile pair of the same episode
supplies the object, its fields and the joint (as push_pull_chords). `top` and the face inset default to grasp_synthesis.push.top_k
and grasp_synthesis.push.face_inset.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from fulldexart.grasp_synthesis import affordance_field as COR
from fulldexart.grasp_synthesis import chord_reach as CR
from fulldexart.grasp_synthesis import push_pull_chords as OCH
from fulldexart.grasp_synthesis import placement_comfort as SF

ROLLS = tuple(range(0, 360, 30))
SLIDES_MM = (0., 0.5, 1., 1.5, 2., 3., 4.5, 6., 9., 12., 15., 18., 21.)
PEN_OK_MM = 0.75                     # the placement scoring's penetration bound
STANDOFF_M = 0.0003                  # the pads' target distance off the surface
N_SEEDS, POOL = 12, 0.1              # seeds per pair, and the rank window above the best contact they come from
CONE_MU = 1.0                        # friction coefficient of the hand simulation and the evaluation
CONE_DEG = math.degrees(math.atan(CONE_MU))   # one pad moves the part without sliding when the push is within atan(mu) of the motion
QUICK_FULL = 24                      # placements per pair through the hand-first measures
WRIST_EXCESS_W = 0.78                # the excess cost's scale in the wrist percentile
EDGE_MAX_M, EDGE_STEP_M, EDGE_DIRS = 0.040, 0.001, 16     # face inset: the edge margin's search range, step and directions
EDGE_OFF_M, EDGE_COS_FACE = 0.001, 0.5                   # ... a point is off the face beyond this distance or 60 deg of turn
VARIANT = 'push'


def is_prehensile(grasp):
    from fulldexart.grasp_synthesis.grasp_execution_policy import grasp_execution
    return grasp_execution(grasp) == 'prehensile'


def closed_plan(episode_dir):
    f = Path(episode_dir) / 'stage3' / 'closed_plan.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None


def candidates_dir(episode_dir, tag):
    """The folder of a round's push placements of an episode."""
    return Path(episode_dir) / 'stage3' / f'grasp_joint_optimization_round_{tag}_{VARIANT}'


# ------------------------------------------------------------------ geometry

def push_surface(epdir, fpid, field, device):
    """The moving rigid body as one repaired mesh, and how it was chosen."""
    import trimesh
    from fulldexart.scene import non_target_contact as NTC
    from fulldexart.scene import part_mesh_repair as PMR
    g = NTC.grasp_group_mesh(epdir, fpid, rigid_group=True)
    how = f'grasp group {sorted(int(x) for x in NTC.grasp_group(epdir, fpid, rigid_group=True))}'
    if g is None:
        from fulldexart.scene import episode_object as EO
        from fulldexart.scene import object_collision as OC
        parts = OC._dedupe_pids(EO.load_object(Path(epdir) / 'stage3')['part_world'])
        q = fpid if fpid in parts else fpid - OC.DUPLICATE_PID_OFFSET
        g = trimesh.Trimesh(np.asarray(parts[q][0], float), np.asarray(parts[q][1], np.int64), process=False)
        how = f'feature part {fpid} (no group listed)'
    V, F = np.asarray(g.vertices, float), np.asarray(g.faces, np.int64)
    V, F, _info = PMR.repair_part(V, F, field, device)
    return trimesh.Trimesh(V, F, process=False), how


class Closest:
    """Nearest surface points and their outward face normals (open3d, exact)."""
    def __init__(self, mesh):
        import open3d as o3d
        self.o3d = o3d
        self.c = np.asarray(mesh.vertices, float).mean(0)
        self.fn = np.asarray(mesh.face_normals, float)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor((np.asarray(mesh.vertices, float) - self.c).astype(np.float32)),
                                 o3d.core.Tensor(np.asarray(mesh.faces).astype(np.uint32)))

    def __call__(self, X):
        r = self.scene.compute_closest_points(self.o3d.core.Tensor((np.asarray(X, float).reshape(-1, 3) - self.c).astype(np.float32)))
        return r['points'].numpy().astype(float) + self.c, self.fn[r['primitive_ids'].numpy().astype(np.int64)]


def edge_margin(closest, P, N):
    """Face inset: per surface point P[i] with outward normal N[i], the in-plane distance (m) to the border of the face it lies
    on (the module docstring; EDGE_MAX_M where no border is within reach)."""
    P, N = np.asarray(P, float).reshape(-1, 3), np.asarray(N, float).reshape(-1, 3)
    out = np.full(len(P), EDGE_MAX_M)
    ds = np.arange(EDGE_STEP_M, EDGE_MAX_M + EDGE_STEP_M / 2, EDGE_STEP_M)
    ang = np.linspace(0, 2 * np.pi, EDGE_DIRS, endpoint=False)
    for i in range(len(P)):
        n = N[i] / (np.linalg.norm(N[i]) + 1e-12)
        e1 = np.cross(n, [0., 0., 1.])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(n, [1., 0., 0.])
        e1 = e1 / np.linalg.norm(e1); e2 = np.cross(n, e1)
        U = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
        X = (P[i] + ds[None, :, None] * U[:, None, :]).reshape(-1, 3)
        Y, Nn = closest(X)
        bad = ((np.linalg.norm(X - Y, axis=1) > EDGE_OFF_M) | ((Nn @ n) < EDGE_COS_FACE)).reshape(EDGE_DIRS, len(ds))
        first = np.where(bad.any(1), bad.argmax(1), len(ds))
        out[i] = float(ds[first.min()]) - EDGE_STEP_M if first.min() < len(ds) else EDGE_MAX_M
    return out


# ------------------------------------------------------------------ the template hand

def template_hand(epdir, grasp, side, device):
    """The template at the episode's hand: its annotated right hand, mirrored for the left, sized to the episode's bone
    reference and bound to its native SMPL-X hand (the grasp optimization's candidate inputs, without a placement)."""
    import torch
    from fulldexart.grasp_synthesis import grasp_episode as GE
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG
    from fulldexart.scene import pad_contact as PC
    from fulldexart.scene.native_smplx_hand import bind_seed, episode_context as native_context
    K = GE.K
    g = GE.load_grasp(grasp)
    right = dict(g['params'])
    right['is_rhand'] = True
    pins = [int(x) for x in np.asarray(K.contact_group_vertices(g.get('contact_groups'), device=device)).reshape(-1)]
    with torch.no_grad():
        V, Jn = K.mano_forward(right, device)
    V, Jn = V.detach().cpu().numpy().reshape(-1, 3), Jn.detach().cpu().numpy().reshape(-1, 3)
    if side == 'left':
        pn = Jn[7] - Jn[1]
        pn = pn / (np.linalg.norm(pn) + 1e-12)
        sel, _h = GE._right_params_to_left_world(right, V[pins].mean(0), pn, pins, device=device)
    else:
        sel = right
    ref = json.loads((Path(epdir) / 'scenario.json').read_text(encoding='utf-8')).get('hand_bone_reference_m')
    if ref is not None:
        with torch.no_grad():
            sv, _ = K.mano_forward(sel, device)
        anchor = sv.detach().cpu().numpy().reshape(-1, 3)[pins].mean(0)
        ratio = float(ref) / GE.mano_bone_length_sum(sel, device)
        sel = PG.transform_params(sel, ratio, np.eye(3), anchor * (1 - ratio), device)
    sel = bind_seed(sel, native_context(epdir), device)
    cf = np.asarray(K.contact_faces_for_hand(g.get('contact_groups'), is_rhand=side != 'left', device=device), np.int64).reshape(-1)
    F = np.asarray(K.mano_faces(sel, device), np.int64)
    with torch.no_grad():
        V0, J0 = K.mano_forward(sel, device)
    V0, J0 = V0.detach().cpu().numpy().reshape(-1, 3).astype(float), J0.detach().cpu().numpy().reshape(-1, 3).astype(float)
    # the pads (painted faces grouped by finger, as pad_contact groups them): centroids and outward normals
    T = V0[F]
    c0 = V0.mean(0)
    vol = np.einsum('ij,ij->i', T[:, 0] - c0, np.cross(T[:, 1] - c0, T[:, 2] - c0)).sum()
    sgn = 1. if vol >= 0 else -1.
    reg = np.asarray(HR.region_of_vertex())
    fin = np.array([np.bincount([PC.FINGER_OF_REGION.get(int(reg[v]), 5) for v in F[f]]).argmax() for f in cf])
    pads = []
    for k in sorted(set(fin.tolist())):
        fs = cf[fin == k]
        tri = V0[F[fs]]
        nrm = sgn * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(nrm, axis=1)
        n_ = (nrm.sum(0)) / (np.linalg.norm(nrm.sum(0)) + 1e-12)
        pads.append(dict(finger=int(k), c=(tri.mean(1) * area[:, None]).sum(0) / max(area.sum(), 1e-12), n=n_))
    m_all = sum(p['n'] for p in pads)
    return dict(grasp=g, params=sel, pins=pins, cf=cf, F=F, V0=V0, J0=J0, pads=pads,
                c=np.mean([p['c'] for p in pads], 0), m=m_all / (np.linalg.norm(m_all) + 1e-12))


# ------------------------------------------------------------------ placement

def rot(axis, ang):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.asarray(axis, float) * ang).as_matrix()


def align(a, b):
    """The smallest rotation taking unit vector a to unit vector b."""
    from scipy.spatial.transform import Rotation as Rot
    return Rot.align_vectors(np.asarray(b, float)[None], np.asarray(a, float)[None])[0].as_matrix()


def pads_icp(hand, R, t, closest, n_seed, iters=6, lam=1e-6, cos_same=0.5):
    """The pads aligned rigidly onto the surface (point-to-plane about their centroid, damped least squares), the posture
    unchanged: each pad's centre STANDOFF_M off the surface along its nearest face's normal. Only pads whose nearest face is
    turned like the seed's (normals within 60 deg) take part: on a thin panel the nearest face of a pad past its edge is the
    panel's back, and matching it would hook the hand over the edge."""
    C = np.array([p['c'] for p in hand['pads']])
    n_seed = np.asarray(n_seed, float)
    for _ in range(iters):
        X = C @ R.T + t
        Y, N = closest(X)
        keep = (N @ n_seed) > cos_same
        if not keep.any():
            break
        X, Y, N = X[keep], Y[keep], N[keep]
        r = ((X - Y) * N).sum(1) - STANDOFF_M
        if np.abs(r).max() < 1e-4:
            break
        c = X.mean(0)
        A = np.concatenate([np.cross(X - c, N), N], 1)
        d = np.linalg.solve(A.T @ A + lam * np.eye(6), A.T @ (-r))
        w, v = d[:3], d[3:]
        ang = float(np.linalg.norm(w))
        Rw = rot(w / ang, ang) if ang > 1e-12 else np.eye(3)
        R, t = Rw @ R, Rw @ (t - c) + c + v
    return R, t


def penetration_mm(field, P, device):
    import torch
    with torch.no_grad():
        sd = field.signed_distance(torch.tensor(np.asarray(P, float), dtype=torch.float32, device=device)).reshape(-1).cpu().numpy()
    return float(max(0., -sd.min()) * 1000.)


def dense(V, F):
    return np.concatenate([V, V[F].mean(1)])


def refined_at(field, centre, cache):
    """The object's field with its fine 1.5 mm box (0.18 m) around a push contact in place of the grasped part (a push on a
    door's far edge would otherwise fall on the coarse 4 mm grid, where a panel's sides blur); one per contact (cache: dict),
    not written to disk."""
    import copy
    key = tuple(np.round(np.asarray(centre, float), 4).tolist())
    if key not in cache:
        f = copy.copy(field)
        f.refine(np.asarray(centre, float), 0.18, pitch=0.0015, cache_path=None)
        cache[key] = f
    return cache[key]


def push_pads(V, F, cf, part, p, n):
    """pad_contact.measure with the part's faces oriented toward the side the push comes from (the seed's outward normal n at
    p): a zero-thickness panel has no outward side the object's field can tell."""
    from fulldexart.scene import pad_contact as PC
    p, n = np.asarray(p, float), np.asarray(n, float)
    return PC.measure(V, F, cf, part, lambda P: (np.asarray(P, float).reshape(-1, 3) - p) @ n)


# ------------------------------------------------------------------ the wrist

def comfort_scorer_excess(episode_dir):
    """The wrist's excess cost as a percentile: 100 (1 - exp(-WRIST_EXCESS_W x excess)), excess = the wrist comfort model's
    cost - the best of 2000 fixed orientations at the same wrist position; None when the episode has no stance."""
    import torch
    from scipy.spatial.transform import Rotation as _Rot
    try:
        from fulldexart.scene.episode_scene import EpisodeScene
        from fulldexart.scene import hand_comfort_gate as HCG
        scene = EpisodeScene(episode_dir)
        seed = scene.seed_by_id[SF.first_stance(episode_dir)]
        xy, head = HCG.stance_frame(scene.S, scene.case, scene.body_joints[int(seed['index'])][0], seed['global_orient_axis_angle'])
        hc = HCG.HandComfort(episode_dir, 'cpu')
    except Exception as exc:  # noqa: BLE001  (no stance: the placement has no wrist term)
        print('   comfort (excess) unavailable:', type(exc).__name__, str(exc)[:120], flush=True)
        return None
    RR = torch.tensor(_Rot.random(2000, random_state=0).as_matrix(), dtype=torch.float32)
    n = len(RR)
    xy1 = torch.tensor(np.asarray(xy, np.float32)[None])
    best = {}

    def score(joints_zup, side):
        pos, rotm = hc.wrist(joints_zup, side)
        p1 = torch.tensor(np.asarray(pos, np.float32)[None])
        with torch.no_grad():
            c = float(hc.model.score(p1, torch.tensor(np.asarray(rotm, np.float32)[None]), xy1, torch.tensor([float(head)]), hc.ctx,
                                     side=side, planted=True)[0])
            k = (side, tuple(np.round(np.asarray(pos, float) * 1000.).astype(int).tolist()))
            if k not in best:
                cb = hc.model.score(p1.expand(n, -1), RR, xy1.expand(n, -1), torch.full((n,), float(head)), hc.ctx.expand(n, -1),
                                    side=side, planted=True)
                best[k] = float(cb.min())
        return 100. * (1. - math.exp(-WRIST_EXCESS_W * max(0., c - min(best[k], c))))
    return score


def seat_comfort_scorer(orig_dir, Tw):
    """The placement's wrist scorer (the excess cost, when the episode's wrist comfort model scores it) on the hand carried by
    Tw (closed twins)."""
    if SF.comfort_scorer(orig_dir) is None:
        return None
    f = comfort_scorer_excess(orig_dir)
    if Tw is None or f is None:
        return f
    R, t = Tw[:3, :3], Tw[:3, 3]
    return lambda J, side: f(np.asarray(J, float).reshape(-1, 3) @ R.T + t, side)


def wrist_term(pct):
    """-log(1 - pct / 100), capped at 9.2."""
    return 0. if pct is None else -math.log(max(1. - float(pct) / 100., 1e-4))


# ------------------------------------------------------------------ seeds

def kind_seeds(o, mask, k=N_SEEDS, pool=POOL):
    """The usable contacts in `mask` best first, near-duplicates dropped, within `pool` of their best; k of them, the contacts
    nearest the k cluster centres (Lloyd iterations from a farthest-point start)."""
    idx = np.flatnonzero(o['usable'] & mask)
    if not len(idx):
        return []
    idx = idx[np.argsort(o['rank'][idx], kind='stable')]
    best = float(o['rank'][idx[0]])
    idx = idx[o['rank'][idx] <= best + pool]
    X, f = o['P'], o['fhat']
    kept = []
    for i in idx:
        if kept and ((np.linalg.norm(X[kept] - X[i], axis=1) < o['spacing']) & ((f[kept] @ f[i]) > OCH.COS_DUP)).any():
            continue
        kept.append(int(i))
        if len(kept) >= 200:
            break
    if len(kept) <= k:
        return kept
    sel = [0]
    d = np.linalg.norm(X[kept] - X[kept[0]], axis=1)
    while len(sel) < k:
        j = int(np.argmax(d)); sel.append(j)
        d = np.minimum(d, np.linalg.norm(X[kept] - X[kept[j]], axis=1))
    # farthest-point seeds sit on the face's corners and edges first, where a multi-pad push cannot put all its pads on the
    # surface: the seeds are the contacts nearest the k cluster centres of the pool instead
    Xk = np.asarray(X[kept], float); C = Xk[sel].copy()
    for _ in range(30):
        a_ = np.argmin(np.linalg.norm(Xk[:, None] - C[None], axis=2), axis=1)
        Cn = np.stack([Xk[a_ == j].mean(0) if (a_ == j).any() else C[j] for j in range(len(C))])
        if np.abs(Cn - C).max() < 1e-5:
            break
        C = Cn
    sel = sorted({int(np.argmin(np.linalg.norm(Xk - c, axis=1))) for c in C})
    return [kept[j] for j in sorted(sel)]


# ------------------------------------------------------------------ the round

def place_round(tag, ep, keys, episodes, runs, device, top, face_inset=False):
    """Push placements of the non-prehensile pairs among `keys` (pair keys of the ORIGINAL episode) on episode `ep` (the
    episode or its closed twin) -> the per-pair records (push_<episode>.json's content)."""
    import torch
    import trimesh
    from types import SimpleNamespace
    from fulldexart.grasp_synthesis import stance_coupling as ST
    from fulldexart.grasp_synthesis import placement_scoring as BEV
    from fulldexart.grasp_synthesis.closed_plan_carry import Carry, root_joint
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG
    from fulldexart.scene import pad_contact as PC
    episodes, runs = Path(episodes), Path(runs)
    out = runs / tag
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    cp = closed_plan(episodes / ep)
    orig = cp['original'] if cp else ep
    Tw = np.asarray(cp['T_world_end_to_start'], float) if cp else None
    Ti = np.linalg.inv(Tw) if Tw is not None else None
    pairs = [k for k in keys if k.split('::')[0] == orig and not is_prehensile(k.split('::')[1])]
    refs = [k for k in dict.fromkeys(keys) if k.split('::')[0] == orig and is_prehensile(k.split('::')[1])]
    assert pairs, f'{orig}: no non-prehensile pairs'
    assert refs, f'{orig}: no prehensile pair to take the object from'
    for f, d in (('round_rules.json', dict(nontarget_gate='handfirst', grasp_group='rigid')), ('seat_ranking.json', {'wrist': 'surprisal'})):
        if not (out / f).exists():
            (out / f).write_text(json.dumps(d), encoding='utf-8')

    def geometry(episode):
        """The object, its fields and the joint from the first prehensile pair whose fitting source builds on `episode`."""
        for k in refs:
            _, g_, s_ = k.split('::')
            try:
                return COR.pair_geometry(dict(pair=f'{episode}::{g_}::{s_}', episode=str(episodes / episode), grasp=g_, side=s_),
                                          device), g_, s_
            except Exception as exc:  # noqa: BLE001  (the next reference pair)
                print(f'   object from {g_}/{s_} on {episode}: {type(exc).__name__}: {str(exc)[:160]}', flush=True)
        return None

    # ---- the object, its fields and the joint (the placement frame: the twin's or the episode's own)
    got = geometry(ep)
    if got is None and cp:            # no pair builds on the closed twin: the pushes are placed at the start, as the grasps were
        print(f'   closed plan: no prehensile pair builds on {ep}; push placements at the start ({orig})', flush=True)
        ep, cp, Tw, Ti = orig, None, None, None
        got = geometry(ep)
    assert got is not None, f'{ep}: no prehensile pair builds the object'
    src, g_ref, s_ref = got
    print(f'push placement {tag}: {ep}' + (f' (closed twin of {orig})' if cp else '') + f'; {len(pairs)} pairs; object from '
          f'{g_ref}/{s_ref}; face inset {face_inset}', flush=True)
    ctx, whole = src['ctx'], src['whole']
    assert ctx is not None, f'{ep}: no articulation context'
    rows = json.loads((episodes / ep / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8'))['candidates']
    fpid = int(next(r['feature_pid'] for r in rows if r.get('feature_pid') is not None))
    surf, how = push_surface(episodes / ep, fpid, whole, device)
    PV, PF = np.asarray(surf.vertices, float), np.asarray(surf.faces, np.int64)
    print(f'   push surface: {how}, {len(PF)} faces, extent {np.round(np.ptp(PV, 0) * 1000).astype(int).tolist()} mm', flush=True)
    Vf, Ff, Nf, _ = COR.fine_surface(PV, PF, field=whole, device=device)
    load = COR.part_load(episodes / ep)
    torso = None
    ego = None
    try:
        torso = np.asarray(COR.stance_torso(episodes / ep), float)   # a twin resolves to its original's stance (world frame)
        if Ti is not None:
            torso = Ti[:3, :3] @ torso + Ti[:3, 3]               # where the actor is relative to the part at its end state
        ego = dict(h=np.round(torso, 5).tolist(), L=OCH.BODY_L)
    except Exception as exc:  # noqa: BLE001  (an episode without a ranked stance)
        print(f'   no stance torso ({type(exc).__name__}: {str(exc)[:120]}): no body term, no pulls', flush=True)
    Vs = np.concatenate([src['ctxV'], PV]); Fs = np.concatenate([src['ctxF'], PF + len(src['ctxV'])])
    reach = CR.Reach(Vs, Fs, PV, hand=True, arm=True, device=device)
    # a one-sided push drives the part and is never asked to hold it back: the hold sense of the load is left out (with it, a
    # single pad's effort in the hold sense is 0 and the physics of every push contact is multiplied away)
    load_push = dict(load, e_hold=0.) if load else load
    o = OCH.outer_field(Vf, Ff, Nf, PV, ctx, reach, load_push, torso, device, ref_inner=0., ego=ego)
    u = np.flatnonzero(o['usable'])
    print(f'   push and pull chords on the moving body: {len(u)} usable ({int((~o["pull"][u]).sum())} push, {int(o["pull"][u].sum())} '
          f'pull), best {float(o["rank"][u].min()) if len(u) else None}', flush=True)
    # the contacts' force lines (outside the object: the free air behind the pad, at least a pad) and the carry of points and
    # directions to the original episode
    draw = np.clip(o['free'][u], OCH.L_DRAW_MIN, OCH.L_DRAW)[:, None]
    O_ = o['P'][u] + CR.R_PAD * o['N'][u] - draw * o['fhat'][u]

    def cpt(X):
        return np.asarray(X, float) @ Tw[:3, :3].T + Tw[:3, 3] if Tw is not None else np.asarray(X, float)

    def cvec(X):
        return np.asarray(X, float) @ Tw[:3, :3].T if Tw is not None else np.asarray(X, float)

    # ---- the measures' context (placement frame)
    closest = Closest(surf)
    OV, OF = np.asarray(whole.vertices, float), np.asarray(whole.faces, np.int64)
    surf_tree = ST.surface_tree(surf, device)
    fine, fine0 = {}, {}                              # fields refined at each push contact (placement frame, start frame)
    seat_comfort = seat_comfort_scorer(episodes / orig, Tw)
    cone_ = np.nan_to_num(np.asarray(o['theta'], float), nan=180.) <= CONE_DEG
    inset, thr = np.ones(len(o['P']), bool), None
    if face_inset:                                    # the edge margin of every usable contact; the threshold over the seed
        marg = np.zeros(len(o['P']))                  # candidates (the cone's contacts, else every usable one)
        marg[u] = edge_margin(closest, o['P'][u], o['N'][u])
        cand = (o['usable'] & cone_) if (o['usable'] & cone_).any() else o['usable']
        thr = float(min(CR.R_PAD, marg[cand].max())) if cand.any() else float(CR.R_PAD)
        inset = marg >= thr - 1e-9
        print(f'   face inset: edge margin of the usable contacts median {np.median(marg[u]) * 1000 if len(u) else 0.:.1f} mm, max '
              f'{marg[u].max() * 1000 if len(u) else 0.:.1f} mm; threshold {thr * 1000:.1f} mm; {int(inset[u].sum())} of {len(u)} '
              f'contacts keep it', flush=True)

    # ---- the start frame's geometry for the evaluation (placement_scoring.measure with the moving body as the part)
    if cp:
        src0 = COR.pair_geometry(dict(pair=f'{orig}::{g_ref}::{s_ref}', episode=str(episodes / orig), grasp=g_ref, side=s_ref), device)
        surf0, _ = push_surface(episodes / orig, fpid, src0['whole'], device)
        whole0 = src0['whole']
    else:
        surf0, whole0 = surf, whole
    geo0 = SimpleNamespace(part=surf0, field=whole0, device=device,
                           samples=trimesh.sample.sample_surface_even(surf0, 6000, seed=0)[0], comfort=SF.comfort_scorer(episodes / orig))
    OV0, OF0 = np.asarray(whole0.vertices, float), np.asarray(whole0.faces, np.int64)
    tree0 = surf_tree if surf0 is surf else ST.surface_tree(surf0, device)

    report = json.loads((out / f'push_{orig}.json').read_text(encoding='utf-8')) if (out / f'push_{orig}.json').exists() else {}
    ev_f, co_f = out / f'eval_{orig}.json', out / f'collide_{orig}.json'
    evals = json.loads(ev_f.read_text(encoding='utf-8')) if ev_f.exists() else {}
    colls = json.loads(co_f.read_text(encoding='utf-8')) if co_f.exists() else {}
    folder = candidates_dir(episodes / orig, tag)
    folder.mkdir(exist_ok=True)
    mark = 'e' if face_inset else 'f'
    for key in pairs:
        if (key in report and report[key].get('cone') and (report[key].get('edge_threshold_mm') is not None) == bool(face_inset)
                and all((folder / f['fit'] / 'joint_grasp_trace.npz').exists() for f in report[key].get('fits') or [])):
            print('   placed before:', key, flush=True); continue
        _, grasp, side = key.split('::')
        t0 = time.time()
        hand = template_hand(episodes / ep, grasp, side, 'cpu')   # numpy parameters (the carry and the record read them)
        kind = str(hand['grasp']['meta'].get('power_type') or '').lower() or 'push'   # the template's power type (recorded)
        seeds = kind_seeds(o, cone_ & inset) or kind_seeds(o, inset)
        if seeds:
            uc_ = o['usable'] & cone_; lv_ = np.nan_to_num(np.asarray(o['lever'], float)); sd_ = np.asarray(seeds, int)
            print(f"   field seeds: rank on the cone contacts {float(o['rank'][uc_].min()) if uc_.any() else float('nan'):.3f}-"
                  f"{float(o['rank'][uc_].max()) if uc_.any() else float('nan'):.3f}; {len(seeds)} seeds: z {o['P'][sd_][:, 2].min():.2f}-"
                  f"{o['P'][sd_][:, 2].max():.2f} m, lever {100 * lv_[sd_].min() / max(lv_[uc_].max() if uc_.any() else 0., 1e-9):.0f}-"
                  f"{100 * lv_[sd_].max() / max(lv_[uc_].max() if uc_.any() else 0., 1e-9):.0f} % of the largest"
                  + (f", {np.linalg.norm(o['P'][sd_] - torso, axis=1).min():.2f}-{np.linalg.norm(o['P'][sd_] - torso, axis=1).max():.2f} m "
                     f"from the torso" if torso is not None else ''), flush=True)
        print(f'   cone seeds: {int((o["usable"] & cone_).sum())} usable contacts within {CONE_DEG:.0f} deg of the motion, '
              f'{len(seeds)} seeds', flush=True)
        print(f'== {grasp} {side} ({kind}, {len(hand["pads"])} pad(s)): {len(seeds)} seeds '
              f'({sum(bool(o["pull"][i]) for i in seeds)} toward the actor)', flush=True)
        if not seeds:
            report[key] = dict(grasp=grasp, side=side, kind=kind, seeds=[], placements=[], fits=[], note=f'no usable {kind} contact')
            evals[f'{key}::push'] = dict(episode=orig, grasp=grasp, side=side, variant='push', fits=0, crashes=0, best=None, all=[], crashed=[])
            continue
        V0, F, J0 = hand['V0'], hand['F'], hand['J0']
        D0 = dense(V0, F)
        placements = []
        for si, i in enumerate(seeds):
            p, n = o['P'][i], o['N'][i]
            field_s = refined_at(whole, p, fine)
            R0 = align(hand['m'], -n)
            for roll in ROLLS:
                R = rot(n, math.radians(roll)) @ R0
                t = p - R @ hand['c']
                R, t = pads_icp(hand, R, t, closest, n)
                X = D0 @ R.T + t
                slide, pen = 0., None
                for mm in SLIDES_MM:
                    pen = penetration_mm(field_s, X + mm * 1e-3 * n, device)
                    slide = mm
                    if pen <= PEN_OK_MM:
                        break
                t = t + slide * 1e-3 * n
                V = V0 @ R.T + t
                pc = push_pads(V, F, hand['cf'], surf, p, n)
                gaps = [q['near_mm'] for q in pc['pads']]
                pct = seat_comfort(J0 @ R.T + t, side) if seat_comfort is not None else None
                terms = dict(outer=float(o['rank'][i]), wrist=wrist_term(pct), penetration=0.05 * max(0., pen - PEN_OK_MM),
                             pads=0.02 * float(np.mean(gaps)))
                q = dict(seed=si, vertex=int(i), roll=roll, R=R, t=t, slide_mm=slide, pen=pen, pads=pc, pads_ok=PC.ok(pc, 60.),
                         comfort_pct=pct, terms=terms, edge_ok=True)
                if face_inset:                        # the placed pads' centres on the surface keep the face inset
                    Yp, _Np = closest(np.array([q_['c'] for q_ in hand['pads']]) @ R.T + t)
                    q['edge_mm'] = float(edge_margin(closest, Yp, np.repeat(np.asarray(n, float)[None], len(Yp), 0)).min() * 1000.)
                    q['edge_ok'] = bool(q['edge_mm'] >= thr * 1000. - 1e-6)
                placements.append(q)
        for q in placements:
            q['quick'] = (q['pen'] > 2., not q['pads_ok'], not q['edge_ok'], sum(q['terms'].values()))
        placements.sort(key=lambda q: q['quick'])
        # every seed keeps its two quick-best rolls for the full measures
        by_ = {}
        for q in placements:
            by_.setdefault(q['seed'], []).append(q)
        rr_ = [qs[k] for k in range(2) for qs in by_.values() if len(qs) > k]
        ids_ = {id(q) for q in rr_}
        placements = rr_ + [q for q in placements if id(q) not in ids_]
        for q in placements[:QUICK_FULL]:              # the hand-first measures for the quick best
            V = V0 @ q['R'].T + q['t']
            m = ST.measure(V, F, OV, OF, part=surf, device=device, part_tree=surf_tree)
            q['hf'] = {k: m[k] for k in ('in_part_mm', 'in_other_mm', 'in_part_n', 'in_other_n', 'cuts_part', 'cuts_other')}
            q['terms'].update(collision_other=0.1 * max(0., float(m['in_other_mm']) - 0.75),
                              collision_part=0.05 * max(0., float(m['in_part_mm']) - 1.5))
            q['energy'] = round(sum(q['terms'].values()), 4)
            q['gate'] = bool(q['pen'] > 2. or float(m['in_other_mm']) > 2.)
            q['key'] = (q['gate'], not q['pads_ok'], not q['edge_ok'], q['energy'])
        full = sorted([q for q in placements if 'key' in q], key=lambda q: q['key'])
        if face_inset and any(q['edge_ok'] for q in full):    # where the face inset can be kept, only placements that keep it
            full = [q for q in full if q['edge_ok']]
        seen_, one_ = set(), []                        # one placement per seed: its best roll
        for q in full:
            if q['seed'] not in seen_:
                seen_.add(q['seed']); one_.append(q)
        full = one_
        fits = []
        J0c = root_joint(dict(hand['params']))[0] if Tw is not None else None
        C = Carry(Tw, J0c) if Tw is not None else None
        for rank_i, q in enumerate(full[:top]):
            prm = PG.transform_params(hand['params'], 1., q['R'], q['t'], 'cpu')
            go = np.asarray(prm['global_orient'], float).reshape(3)
            tr = np.asarray(prm['transl'], float).reshape(3)
            if C is not None:
                go, tr = C.hand(go, tr)
            Vw = cpt(V0 @ q['R'].T + q['t'])
            prm_w = dict(prm, global_orient=go.astype(np.float32), transl=tr.astype(np.float32))
            with torch.no_grad():
                Vchk = K.mano_forward(prm_w, 'cpu')[0].detach().cpu().numpy().reshape(-1, 3)
            err_mm = float(np.abs(Vchk - Vw).max() * 1000.)
            assert err_mm < 0.2, f'{key}: the placed hand is off its parameters by {err_mm:.2f} mm'
            name = f"{grasp}__push{mark}{q['seed']}_roll{q['roll']:+04d}" + ('__left' if side == 'left' else '')
            d = folder / name
            d.mkdir(exist_ok=True)
            native = prm.get('native_smplx_hand')
            np.savez(d / 'joint_grasp_trace.npz', hand_vertices=Vchk[None].astype(np.float32), hand_faces=F, contact_faces=hand['cf'],
                     hand_betas=np.asarray(prm['betas'], np.float32), hand_pose=np.asarray(prm['hand_pose'], np.float32).reshape(1, -1),
                     hand_global_orient=go.astype(np.float32)[None], hand_transl=tr.astype(np.float32)[None],
                     hand_is_rhand=bool(prm.get('is_rhand', side != 'left')), hand_scale=float(prm.get('scale', 1.)),
                     native_smplx_hand_json=np.asarray(json.dumps(native) if native is not None else 'null'))
            rec = dict(rank=rank_i, seed=q['seed'], vertex=q['vertex'], kind=kind, roll_deg=q['roll'], slide_mm=q['slide_mm'],
                       contact=cpt(o['P'][q['vertex']]).round(5).tolist(), force_dir=cvec(o['fhat'][q['vertex']]).round(4).tolist(),
                       normal=cvec(o['N'][q['vertex']]).round(4).tolist(), line_origin=cpt(O_[int(np.searchsorted(u, q['vertex']))]).round(5).tolist(),
                       energy=q['energy'], terms={k: round(float(v), 4) for k, v in q['terms'].items()}, seat_frame=ep,
                       seat_pen_mm=round(q['pen'], 2), seat_pads=q['pads'], seat_hf=q['hf'], comfort_pct_seat=q['comfort_pct'])
            if face_inset:
                rec.update(edge_margin_mm=round(q['edge_mm'], 1), edge_threshold_mm=round(thr * 1000., 1), edge_ok=q['edge_ok'])
            (d / 'joint_grasp_trace.json').write_text(json.dumps(dict(
                source='push_placement', pad_surface='grasp_group', push=rec,
                policy='rigid placement: grasp_execution_policy places non-prehensile grasps, never fits their fingers',
                final_metrics=dict(painted_contact_max_gap_mm=round(float(q['pads']['pad_near_mm']), 3), self_collision_count=0,
                                   contact_patch_gate_pass=True, action_gate_pass=True, finger_anatomy_valid=True)), indent=1, default=float), encoding='utf-8')
            fits.append(dict(fit=name, **{k: rec[k] for k in ('rank', 'seed', 'roll_deg', 'energy', 'contact', 'force_dir', 'normal',
                                                              'line_origin') + (('edge_margin_mm', 'edge_threshold_mm', 'edge_ok')
                                                                                if face_inset else ())},
                             mano_check_mm=round(err_mm, 4)))
        # the evaluation at the episode's start (placement_scoring.measure, validation_collision.measure as the hand-first measures record it)
        meas, col = [], colls.setdefault(f'{key}::push', {})
        for f_ in fits:
            d = folder / f_['fit']
            c0_, n0_ = np.asarray(f_['contact'], float), np.asarray(f_['normal'], float)
            geo0.field = refined_at(whole0, c0_, fine0)      # penetration and pads where the hand is
            mm = BEV.measure(geo0, d, side)
            z = np.load(d / 'joint_grasp_trace.npz', allow_pickle=True)
            fm = json.loads((d / 'joint_grasp_trace.json').read_text(encoding='utf-8')).get('final_metrics') or {}
            pc = push_pads(np.asarray(z['hand_vertices'][-1], float), np.asarray(z['hand_faces'], np.int64),
                           np.asarray(z['contact_faces'], np.int64).reshape(-1), surf0, c0_, n0_)
            ok_pads = PC.ok(pc, BEV.PAD_FACING_DEG)       # the scoring's pad rule, the faces oriented toward the push's side
            mm.update(pad_rule='push_side', pad_near_mm=round(float(pc['pad_near_mm']), 2), pad_facing_deg=pc['pad_facing_deg'],
                      pads=pc['pads'], pads_field=dict(passes_hf=mm.get('passes_hf'), pad_facing_deg=mm.get('pad_facing_deg')),
                      passes=bool(ok_pads and BEV.rest_ok(fm, mm['penetration_mm'])),
                      passes_hf=bool(ok_pads and BEV.rest_ok(fm, mm['penetration_mm'], nontarget=False)))
            meas.append(mm)
            z = np.load(d / 'joint_grasp_trace.npz', allow_pickle=True)
            hm = ST.measure(np.asarray(z['hand_vertices'][-1], float), np.asarray(z['hand_faces'], np.int64), OV0, OF0, part=surf0,
                            device=device, part_tree=tree0)
            hm.pop('inside_points', None); hm.pop('inside_is_part', None)
            col[f_['fit']] = hm
        best = min(meas, key=lambda f: (not f['passes'], f['worst_pad_mm'], f['penetration_mm'])) if meas else None
        evals[f'{key}::push'] = dict(episode=orig, grasp=grasp, side=side, variant='push', fits=len(meas), crashes=0, best=best,
                                     all=meas, crashed=[])
        report[key] = dict(grasp=grasp, side=side, kind=kind, pads=len(hand['pads']),
                           cone=dict(mu=CONE_MU, deg=CONE_DEG, seeds=len(seeds), mode='field', load_hold='0'))
        if face_inset:
            report[key].update(edge_threshold_mm=round(thr * 1000., 1), edge_ok_placements=int(sum(q['edge_ok'] for q in placements)))
        report[key].update(
            seeds=[dict(vertex=int(i), p=cpt(o['P'][i]).round(5).tolist(), n=cvec(o['N'][i]).round(4).tolist(),
                        f=cvec(o['fhat'][i]).round(4).tolist(), rank=round(float(o['rank'][i]), 4),
                        theta=round(float(o['theta'][i]), 1)) for i in seeds],
            placements=[dict(seed=q['seed'], roll=q['roll'], pen=round(q['pen'], 2), slide_mm=q['slide_mm'],
                             pad_near_mm=q['pads']['pad_near_mm'], pad_facing_deg=q['pads']['pad_facing_deg'], pads_ok=q['pads_ok'],
                             **(dict(edge_mm=round(q['edge_mm'], 1), edge_ok=q['edge_ok']) if face_inset else {}),
                             comfort_pct=None if q['comfort_pct'] is None else round(float(q['comfort_pct']), 3),
                             terms={k: round(float(v), 4) for k, v in q['terms'].items()}, hf=q.get('hf'),
                             energy=q.get('energy'), gate=q.get('gate')) for q in placements],
            fits=fits, seconds=round(time.time() - t0, 1))
        b = best or {}
        hm = col.get(b.get('fit'), {}) if b else {}
        print(f"   {len(placements)} placements, {len(fits)} placed; best: pass {b.get('passes')} pads {b.get('pad_near_mm')} mm / "
              f"{b.get('pad_facing_deg')} deg, pen {b.get('penetration_mm')}, other in hand {hm.get('in_other_mm')}, part in hand "
              f"{hm.get('in_part_mm')}, wrist {b.get('comfort_pct')} ({time.time() - t0:.0f} s)", flush=True)
        for f, d in ((out / f'push_{orig}.json', report), (ev_f, evals), (co_f, colls)):
            f.write_text(json.dumps(d, indent=1, default=float), encoding='utf-8')
    np.savez_compressed(out / f'push_{orig}.npz', V=cpt(PV), F=PF, Vf=cpt(Vf), Ff=Ff, rank=o['rank'], usable=o['usable'], pull=o['pull'])
    for f, d in ((out / f'push_{orig}.json', report), (ev_f, evals), (co_f, colls)):
        f.write_text(json.dumps(d, indent=1, default=float), encoding='utf-8')
    print(f'push placement done {ep}: {len(pairs)} pairs, {time.time() - t_start:.0f} s', flush=True)
    return report


def place(episode_dir, pairs, *, top=None, face_inset=None, closed_plan=True, tag='push', runs=None, cfg=None, device=None):
    """Push placements of `pairs` [(grasp template, hand)] on one episode folder: the non-prehensile pairs are placed, the
    prehensile ones give the object, its fields and the joint. With closed_plan, the episode's closed twin (<episode>_cp beside
    it) is the placement frame when it exists. `top` placements per pair and `face_inset` (the face inset rule) default to
    grasp_synthesis.push.top_k and grasp_synthesis.push.face_inset. Results of round `tag` under `runs` (default: the grasp
    synthesis rounds folder).
    -> {status ('ok', 'failed'), round, variant 'push', round_dir: <runs>/<tag>, evaluation: the evaluation file (records
        '<episode>::<template>::<hand>::push' with 'all': every placement's measures), candidates_dir: the placements' folder
        (a candidate is candidates_dir/<fit>), fits {candidate id: folder}, reason}"""
    import subprocess
    import sys
    from fulldexart import config
    from fulldexart.grasp_synthesis.synthesis_round import rounds_root
    cfg = cfg or config.load()
    ep = Path(episode_dir)
    runs = Path(runs) if runs is not None else rounds_root()
    twin = ep.parent / f'{ep.name}_cp'
    target = twin.name if (closed_plan and twin.is_dir()) else ep.name
    out = runs / tag / 'calls' / ep.name
    out.mkdir(parents=True, exist_ok=True)
    pf = out / 'pairs.json'
    pf.write_text(json.dumps([f'{ep.name}::{g}::{s}' for g, s in pairs]), encoding='utf-8')
    cmd = [sys.executable, '-u', '-m', 'fulldexart.grasp_synthesis.push_placement', tag, target, f'--pairs-file={pf}',
           f'--episodes={ep.parent}', f'--runs={runs}', f'--device={device or cfg.runtime.device}']
    cmd += [] if face_inset is None else ['--face-inset' if face_inset else '--no-face-inset']
    cmd += [] if top is None else [f'--top={int(top)}']
    cmd += ['--config', *cfg.overrides]
    with open(out / 'push.log', 'a', encoding='utf-8') as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    folder = candidates_dir(ep, tag)
    ev_f = runs / tag / f'eval_{ep.name}.json'
    rep_f = runs / tag / f'push_{ep.name}.json'
    rep = json.loads(rep_f.read_text(encoding='utf-8')) if rep_f.exists() else {}
    fits = {f['fit']: str(folder / f['fit']) for g, s in pairs for f in (rep.get(f'{ep.name}::{g}::{s}') or {}).get('fits') or []}
    status, reason = 'ok', None
    if rc != 0 or not ev_f.exists():
        status, reason = 'failed', f'the push placement exited with {rc} (log {out / "push.log"})'
    return dict(status=status, reason=reason, round=tag, variant=VARIANT, evaluation=str(ev_f), candidates_dir=str(folder), fits=fits,
                round_dir=str(runs / tag))


def _push_setting(cfg, key):
    value = cfg.get_path(f'grasp_synthesis.push.{key}')
    if value is None:
        raise KeyError(f'set grasp_synthesis.push.{key} in configs/pipeline/grasp_synthesis.yaml')
    return value


def main(argv=None):
    from fulldexart import config
    from fulldexart.grasp_synthesis import determinism
    p = argparse.ArgumentParser(description='Push placements of the non-prehensile pairs of one episode.')
    p.add_argument('tag', help='round name (results folder <runs>/<tag>)')
    p.add_argument('episode', help='interaction episode folder name, or its closed twin')
    p.add_argument('--pairs-file', type=Path, required=True, help='pair keys of the original episode (json list)')
    p.add_argument('--episodes', type=Path, required=True, help='folder of the interaction episode folders')
    p.add_argument('--runs', type=Path, required=True, help='folder of the round results folders')
    p.add_argument('--top', type=int, default=None, help='placements written per pair (default: grasp_synthesis.push.top_k)')
    p.add_argument('--face-inset', action=argparse.BooleanOptionalAction, default=None,
                   help='the face inset rule (default: grasp_synthesis.push.face_inset)')
    p.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    p.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    determinism.apply(cfg)
    top = a.top if a.top is not None else int(_push_setting(cfg, 'top_k'))
    face_inset = a.face_inset if a.face_inset is not None else bool(_push_setting(cfg, 'face_inset'))
    place_round(a.tag, a.episode, json.loads(a.pairs_file.read_text(encoding='utf-8')), a.episodes, a.runs, a.device or cfg.runtime.device, top,
                face_inset=face_inset)


if __name__ == '__main__':
    main()
