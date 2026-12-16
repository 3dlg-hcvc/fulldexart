"""OakInk grasps closed onto their objects with the hand tissue model: multi-contact samples for the learned contact model.

    python -m fulldexart.hand_simulation.deformable_hand.oakink_grasp --root OAKINK_SHAPE --out RAW/oakink_grasps

Grasps (oikit conventions: manotorch's ManoLayer, flat_hand_mean - the pose as stored): hand_param.pkl holds the MANO
pose (48: global orientation + 15 joints), the shape and tsl, the hand centred at its wrist joint then translated by
tsl, in the object's frame; the 1,356 grasps on OakInk's real objects (OakInkObjectsV2, <name>/align mesh).

Per grasp:
  retarget  the same pose on our hand (MANO mean-shape skeleton); the object stays where the dataset puts it; grasps
            with < 10 dataset hand vertices within 2 mm of the object (handovers, pre-grasps) are skipped
  object    signed distance on a 0.5 mm grid over the hand's surroundings (inside by a 7-ray vote: the scans are not
            watertight)
  closing   from partly opened fingers backed off along an escape direction, through the grasp to 112 % of its
            rotations, each finger under its own force control (FingerClosure); the squeeze ends before bone reaches
            the object; per-bone motion with the rest shape following the skeleton (grasp_solve.run)
  region    the touched segments plus one ring (hand_region.segments over the whole path)
Output per grasp: <out>/g<index>.npz, the press contacts' arrays (u from the posed rest at that step) plus pose_rel
(K, 16, 3, 3) / root_t (K, 3) per step, the object mesh and per-step metrics (forces per finger).
"""
import argparse
import glob
import json
import os
import pickle
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand import fem, obstacles
from fulldexart.hand_simulation.deformable_hand.grasp_solve import lerp_flex, posed, run
from fulldexart.hand_simulation.deformable_hand.hand_data import claim, release_gpu
from fulldexart.hand_simulation.deformable_hand.hand_region import HandRegions
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS
from fulldexart.hand_simulation.deformable_hand.retarget import Mano, rel_rotations, transfer_contacts

SQUEEZE = 1.12            # fingers the dataset has in contact may close to 112 % of their rotations
STEP_FAR = 0.08           # largest path step per solve (fraction of the open -> grasp rotation)
MOVE_NEAR = 0.3e-3        # smallest skin travel per solve while a finger approaches
MOVE_TOUCH = 0.15e-3      # skin travel per solve once it touches
WRIST_TOUCH = 0.15e-3     # the wrist's travel per solve while every touching finger is under half its target
BONE_CLEAR = 0.5e-3       # every move keeps the moving bones this far from the object
MAX_STEPS = 100
MAX_FORCE = 60.0          # total (the per-finger targets end the closing first)
TARGET_N = (0.5, 6.0)     # per-finger target force, log-uniform per grasp and finger (fingers the dataset has in contact)
PALM_TARGET_N = (1.0, 10.0)
FREE_TARGET_N = 0.5       # fingers without dataset contacts close to the grasp pose, stopping at this force if they touch
GRID = 0.5e-3
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')


class FingerClosure:
    """Each finger closes on its own (a grasp controller): every finger group (its three MANO joints; the thumb's
    include its CMC) has its own path parameter from the open pose (0) through the dataset grasp (1), and the wrist
    approach one more. Per solve, a finger short of its target force moves by half its gap to the object while it is
    away (rigid skin, at most STEP_FAR of the path) and by MOVE_TOUCH (skin travel) once it touches, slower near the
    target; it holds at its target and backs off above 1.3x it (twice MOVE_TOUCH, down to the open pose). The wrist
    approaches the same way (WRIST_TOUCH once anything touches, MOVE_TOUCH once a finger passes half its target)
    toward the grasp position while the palm is under its target and no finger is over 1.3x its target with no room
    left to open. Every move is checked live: a finger's (the wrist's: every) bones must stay BONE_CLEAR from the object
    at the new pose, else it holds.
    """

    def __init__(self, hr, obj, rel_open, rel_g, root_t, D, a_dir, s0, s_top, targets):
        self.R, self.m, self.obj = Rotation, hr.model, obj
        self.rel_open, self.root_t, self.D, self.a_dir = rel_open, root_t, D, a_dir
        self.d = Rotation.from_matrix(np.einsum('jba,jbc->jac', rel_open, rel_g)).as_rotvec()     # (16, 3)
        self.group = ['root'] * 16
        for g in FINGERS:
            for j in GROUPS[g]:
                self.group[j] = g
        m = self.m
        usable = hr.skin_kind == 1
        self.sel = {g: np.flatnonzero(usable & np.isin(hr.skin_label, GROUPS[g])) for g in FINGERS}
        self.sel['root'] = np.flatnonzero(usable)
        bone = (m.node_kind == 2) | (m.node_kind == 3)
        jb = m.node_weights.argmax(1)
        self.bones = {g: np.flatnonzero(bone & np.isin(jb, GROUPS[g])) for g in FINGERS}
        self.bones['root'] = np.flatnonzero(bone)
        self.s = {g: s0 for g in FINGERS + ('root',)}
        self.s_top, self.targets = s_top, targets
        self.history = []

    def pose(self, s=None):
        s = self.s if s is None else s
        sj = np.array([s[g] for g in self.group])
        rel = np.einsum('jab,jbc->jac', self.rel_open, self.R.from_rotvec(sj[:, None] * self.d).as_matrix())
        return rel, self.root_t + max(1.0 - s['root'], 0.0) * self.D * self.a_dir

    def nodes(self, s):
        rel, t = self.pose(s)
        return self.m.pose_nodes_rel(rel, root=np.eye(3), root_t=t)[0]

    def clear(self, s, g):
        """Bones of group g (all bones for the wrist) at least BONE_CLEAR from the object at pose s."""
        return self.obj.query(self.nodes(s)[self.bones[g]])[0].min() >= BONE_CLEAR

    def _ds(self, g, x0, gap, touching, frac=1.0, touch_move=MOVE_TOUCH):
        """Path increment that moves group g's skin by the wanted distance (rigid skin speed by finite difference)."""
        s_try = dict(self.s)
        s_try[g] = self.s[g] + 0.01
        v = np.linalg.norm(self.nodes(s_try)[:self.m.n_skin][self.sel[g]] - x0[self.sel[g]], axis=1).max() / 0.01
        move = touch_move * frac if touching else max(MOVE_NEAR, 0.5 * (gap - 0.2e-3))
        return float(min(STEP_FAR, move / max(v, 1e-9)))

    def __call__(self, k, rows):
        F = {g: 0.0 for g in FINGERS + ('palm',)}
        if rows:
            F.update({g: float(np.linalg.norm(v)) for g, v in rows[-1]['per_group'].items()})
        x0 = self.nodes(self.s)[:self.m.n_skin]
        d0 = self.obj.query(x0)[0]
        new = dict(self.s)
        stuck = False
        light = all(F[g] < 0.5 * self.targets[g] for g in FINGERS)
        wrist_move = WRIST_TOUCH if light else MOVE_TOUCH
        for g in FINGERS:
            t, gap, touching = self.targets[g], d0[self.sel[g]].min(), F[g] > 1e-3
            if F[g] > 1.3 * t:                       # back off faster than the wrist pushes (2x its travel)
                if self.s[g] <= 1e-6:
                    stuck = True
                new[g] = max(0.0, self.s[g] - self._ds(g, x0, gap, True, 2.0, wrist_move))
            elif F[g] < t and self.s[g] < self.s_top[g]:
                frac = float(np.clip(1.0 - F[g] / t, 0.25, 1.0)) if touching else 1.0
                cand = dict(new)
                cand[g] = min(self.s[g] + self._ds(g, x0, gap, touching, frac), self.s_top[g])
                if self.clear(cand, g):
                    new[g] = cand[g]
        if self.s['root'] < 1.0 and F['palm'] < self.targets['palm'] and not stuck:
            touching = sum(F.values()) > 1e-3
            cand = dict(new)
            cand['root'] = min(1.0, self.s['root'] + self._ds('root', x0, d0[self.sel['root']].min(), touching,
                                                                  touch_move=wrist_move))
            if self.clear(cand, 'root'):
                new['root'] = cand['root']
        if all(abs(new[g] - self.s[g]) < 1e-5 for g in new):
            return None
        self.s = new
        self.history.append(dict(self.s))
        return self.pose(), np.zeros(3)


def grasp_list(root):
    """The grasps on OakInk's real objects, sorted (a grasp's index is its position here)."""
    return sorted(glob.glob(f'{root}/oakink_shape_v2/*/*/*/hand_param.pkl'))


def object_mesh(root, code):
    real = json.load(open(f'{root}/metaV2/object_id.json', encoding='utf-8'))
    d = f"{root}/OakInkObjectsV2/{real[code]['name']}/align"
    cands = sorted(glob.glob(f'{d}/*.obj') + glob.glob(f'{d}/*.ply'))
    if len(cands) > 1:
        cands = [c for c in cands if 'align' in os.path.basename(c)] or cands
    m = trimesh.load(cands[0], force='mesh', process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), cands[0]


def grid_bounds(v, around, pad=8e-3):
    """The SDF grid's box: the object's box intersected with `around` (lo, hi), grown by pad."""
    return np.array([np.maximum(v.min(0), around[0]) - pad, np.minimum(v.max(0), around[1]) + pad])


def grid_sdf(v, f, around, pad=8e-3):
    """GridSDF over the object's box intersected with `around` (lo, hi) grown by pad (inside by a 7-ray vote)."""
    return obstacles.GridSDF.from_mesh(v, f, spacing=GRID, pad=0.0, bounds=grid_bounds(v, around, pad), nsamples=7)


def run_grasp(hr, mano, root, path, verbose=True):
    key = path.split('/oakink_shape_v2/')[1]                      # category/code/hash/hand_param.pkl
    code = key.split('/')[1]
    d = pickle.load(open(path, 'rb'))
    pose, shape, tsl = (np.asarray(d[k], float) for k in ('pose', 'shape', 'tsl'))
    v_obj, f_obj, mesh_path = object_mesh(root, code)
    # the dataset hand (oikit: relative to hands_mean, centred at the wrist, then tsl)
    v_subj, J = mano.forward(shape, pose[:3], pose[3:], np.zeros(3), add_mean=False)
    v_subj = v_subj - J[0] + tsl
    return close_grasp(hr, mano, pose, tsl, v_subj, v_obj, f_obj, key,
                       dict(dataset='oakink-shape', grasp=key, object_code=code, object_mesh=os.path.relpath(mesh_path, root)),
                       verbose=verbose, tag=os.path.basename(os.path.dirname(path)))


def close_grasp(hr, mano, pose, tsl, v_subj, v_obj, f_obj, key, meta_extra, verbose=True, tag=''):
    """One dataset grasp closed onto its object with the full model (see the module docstring): pose (48: global
    orientation + 15 joints, relative to the flat hand), tsl (the dataset wrist joint), v_subj (the dataset hand's 778
    vertices) and the object mesh (v_obj, f_obj), all in one frame; key seeds the per-finger targets; meta_extra goes
    into the meta (dataset, grasp name, ...). Returns (meta, rows, arrays) as run_grasp."""
    tic = time.perf_counter()
    m = hr.model
    hm = mano.m0['hands_mean']
    rel_g = rel_rotations(pose[:3], pose[3:], add_mean=False, hands_mean=hm)
    root_t = tsl - m.joints[0]                    # our wrist (MANO mean-shape joint 0) to the dataset wrist
    x_ours = posed(m, (rel_g, root_t))[:m.n_skin]
    around = (x_ours.min(0) - 0.015, x_ours.max(0) + 0.015)
    obj0 = grid_sdf(v_obj, f_obj, around)
    ids, s_subj = transfer_contacts(v_subj, obj0, thresh=2e-3)
    if len(ids) < 10:
        raise RuntimeError(f'only {len(ids)} dataset contact vertices: not a grasp')
    # The object stays where the dataset puts it (our posed skin is ~2 mm off the dataset hand: MANO's pose correctives,
    # our thicker pads); the simulated closing settles the fingers. Path: approach and close. The hand starts with its
    # fingers partly open and backed off along an escape direction, then moves in while closing, through the grasp to
    # a squeeze (112 % of the finger rotations); the first (opening, direction) pair whose bones stay out of the
    # object up to the grasp pose is used.
    usable = hr.skin_kind == 1
    bone = (m.node_kind == 2) | (m.node_kind == 3)
    obj = obj0
    ident = np.tile(np.eye(3), (16, 1, 1))
    _, gn = obj.query(v_subj[ids])
    n_contact = gn.mean(0)
    n_contact /= max(np.linalg.norm(n_contact), 1e-12)
    Rw_g, _ = m.global_transforms(rel_g, root_t=root_t)
    palm_dorsal = Rw_g[0] @ hr.segment_frame(0)[1]
    outward = x_ours.mean(0) - v_obj.mean(0)
    outward /= max(np.linalg.norm(outward), 1e-12)
    found = None
    ss_scan = np.linspace(0.0, SQUEEZE, 46)
    for open_frac in (0.85, 0.7, 0.5):
        rel_open = rel_g.copy()
        rel_open[1:] = lerp_flex((ident, root_t), (rel_g, root_t), open_frac)[0][1:]
        for name, a_dir in (('dorsal', palm_dorsal), ('contact normal', n_contact), ('outward', outward)):
            def pose_at(s, D, rel_open=rel_open, a_dir=a_dir):   # s in [0, 1]: approach + close; s > 1: squeeze
                rel = lerp_flex((rel_open, root_t), (rel_g, root_t), s)[0]
                return rel, root_t + max(1.0 - s, 0.0) * D * a_dir
            D = None
            for D_try in np.arange(0.0, 0.08, 0.002):
                if obj.query(posed(m, pose_at(0.0, D_try))[:m.n_skin][usable])[0].min() >= 1e-3:
                    D = float(D_try)
                    break
            if D is None:
                continue
            # the skin must touch well before any bone comes within 0.5 mm of the object (the dataset grasps sink
            # into their objects by a few mm, our bones then too): the squeeze ends just short of bone contact
            skin_g, bone_g = [], []
            for s_ in ss_scan:
                xp = posed(m, pose_at(s_, D))
                skin_g.append(obj.query(xp[:m.n_skin][usable])[0].min())
                bone_g.append(obj.query(xp[bone])[0].min())
            skin_g, bone_g = np.array(skin_g), np.array(bone_g)
            if not (skin_g < 0).any():
                continue
            k_c = int(np.argmax(skin_g < 0))
            k_b = int(np.argmax(bone_g < 0.5e-3)) if (bone_g < 0.5e-3).any() else len(ss_scan)
            margin = (ss_scan[k_b - 1] if k_b < len(ss_scan) else SQUEEZE) - ss_scan[k_c]
            if margin > 0.04 and (found is None or margin > found[-1]):
                found = (open_frac, name, a_dir, D, pose_at, ss_scan[k_b - 1] if k_b < len(ss_scan) else SQUEEZE, margin)
        if found is not None and found[-1] > 0.2:
            break
    if found is None:
        raise RuntimeError('no approach (opening x direction) gets skin contact before bone reaches the object')
    open_frac, dir_name, a_dir, D, pose_at, s_end, margin = found

    def gap(s):
        return obj.query(posed(m, pose_at(s, D))[:m.n_skin][usable])[0].min()
    s0 = 0.0
    for s_try in np.linspace(min(1.0, s_end), 0.0, 51):
        if gap(s_try) >= 1e-3:
            s0 = float(s_try)
            break
    # per finger: which fingers (and the palm) the dataset grasp has in contact, the force each closes to, and how far
    # each may close before its bones come within 0.5 mm of the object (wrist at the grasp position: conservative)
    lab = mano.m0['weights'].argmax(1)[ids]
    in_contact = {g: bool(np.isin(lab, js).any()) for g, js in GROUPS.items()}
    rng = np.random.default_rng(zlib.crc32(key.encode()))   # stable per grasp
    lu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    targets = {g: lu(*TARGET_N) if in_contact[g] else FREE_TARGET_N for g in FINGERS}
    targets['palm'] = lu(*PALM_TARGET_N) if in_contact['palm'] else 2.0
    # how far each finger may close: through the grasp to the squeeze for fingers the dataset has in contact, to the
    # grasp for the others (the bones are checked live at every move)
    s_end_g = {g: SQUEEZE if in_contact[g] else 1.0 for g in FINGERS}
    s_end_g['root'] = 1.0
    ctl = FingerClosure(hr, obj, rel_open, rel_g, root_t, D, a_dir, s0, s_end_g, targets)
    fit = dict(n_contacts=int(len(ids)), opening=open_frac, approach=dir_name, approach_mm=D * 1e3, s0=s0,
               s_end=float(s_end), s_end_finger=s_end_g, targets=targets,
               in_contact=[g for g, v in in_contact.items() if v])
    # region: the skin the object reaches with every finger anywhere on its way to its own end
    zone = np.zeros(m.n_skin, bool)
    for f_ in np.linspace(0.0, 1.0, 13):
        sv = {g: s0 + f_ * (s_end_g[g] - s0) for g in FINGERS}
        sv['root'] = s0 + f_ * (1.0 - s0)
        zone |= obj.query(posed(m, ctl.pose(sv))[:m.n_skin])[0] < 0.3e-3
    if not zone.any():
        raise RuntimeError('the closing never reaches the object')
    start = ctl.pose()
    el, segs = hr.segments(hr.pose(start), posed(m, start)[:m.n_skin][zone], reach=1e-3, neighbours=1)
    t_setup = time.perf_counter() - tic
    r = run(hr, [start], obj, el, mu=1.0, max_force=MAX_FORCE, tag=tag,
            verbose=verbose, record=True, controller=ctl, max_steps=MAX_STEPS)
    poses = r.pop('poses')
    arrays = r.pop('arrays')
    K = len(r['rows'])
    steps = arrays['step'] if arrays is not None else np.zeros(0, int)
    arrays.update(pose_rel=np.stack([poses[k][0] for k in steps]).astype(np.float32) if K else np.zeros((0, 16, 3, 3), np.float32),
                  root_t=np.stack([poses[k][1] for k in steps]).astype(np.float32) if K else np.zeros((0, 3), np.float32),
                  finger_s=np.array([[h[g] for g in FINGERS + ('root',)] for h in ctl.history[:K]], np.float32),
                  object_vertices=v_obj.astype(np.float32), object_faces=f_obj.astype(np.int32),
                  dataset_contacts=ids.astype(np.int32))
    meta = dict(meta_extra, setup=fit, s0=s0, s_end=s_end,
                steps=K, segments=segs, n_tets=r['tets'], stop=r['stop'], setup_s=round(t_setup, 2),
                solve_s=r['solve_s'], total_s=round(time.perf_counter() - tic, 2), grid=GRID,
                object=dict(kind='mesh', spacing=GRID, pad=0.0, nsamples=7, bounds=grid_bounds(v_obj, around).tolist()))
    return meta, r['rows'], arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', required=True, help='OakInk-Shape root (oakink_shape_v2/, OakInkObjectsV2/, metaV2/)')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--start', type=int, default=0, help='first grasp index')
    ap.add_argument('--count', type=int, default=100000, help='number of grasps (default: all)')
    ap.add_argument('--worker', default=str(os.getpid()), help="name of this worker's index and error files")
    ap.add_argument('--time-limit', type=float, default=0.0, help='seconds: start no grasp after this (0: none)')
    ap.add_argument('--solver', default='cudss', choices=['cudss', 'pardiso'],
                    help='linear solver: cudss (GPU, as the released training data) or pardiso (CPU)')
    a = ap.parse_args()
    fem.data_solver(a.solver)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    grasps = grasp_list(a.root)
    hr = HandRegions()
    mano = Mano()
    tic = time.perf_counter()
    for i in range(a.start, min(a.start + a.count, len(grasps))):
        if a.time_limit and time.perf_counter() - tic > a.time_limit:
            break
        f = out / f'g{i:06d}.npz'
        if f.exists() or (out / f'case{i:06d}.failed').exists() or not claim(out, i):
            continue
        try:
            meta, rows, arrays = run_grasp(hr, mano, a.root, grasps[i], verbose=False)
        except Exception as e:
            traceback.print_exc()
            with open(out / f'errors_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(dict(index=i, grasp=grasps[i], error=repr(e))) + '\n')
            # the setup failures are deterministic (not a grasp, no approach, a node starting inside): the marker keeps
            # the other workers from retrying the grasp (delete *.failed to retry)
            (out / f'case{i:06d}.failed').touch()
            (out / f'case{i:06d}.claim').unlink(missing_ok=True)
            release_gpu()
            continue
        release_gpu()
        tmp = out / f'g{i:06d}.tmp.npz'
        np.savez_compressed(tmp, meta=json.dumps(meta), steps=json.dumps(rows), **arrays)
        os.replace(tmp, f)
        (out / f'case{i:06d}.claim').unlink(missing_ok=True)
        last = rows[-1] if rows else {}
        print(f"g{i:06d} {meta['grasp'][:40]}: {len(rows)} steps, {meta['n_tets']} tets, setup "
              f"{fit_str(meta['setup'])}, final |F| by group "
              f"{ {g: round(float(np.linalg.norm(v)), 2) for g, v in last.get('per_group', {}).items()} }, stop {meta['stop']}, "
              f"{meta['total_s']:.0f} s", flush=True)
        with open(out / f'index_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(index=i, grasp=meta['grasp'], steps=len(rows), stop=meta['stop'], setup=meta['setup'],
                                     total_s=meta['total_s'], tets=meta['n_tets'])) + '\n')


def fit_str(fit):
    return f"{fit['n_contacts']} dataset contacts, open {fit['opening']:.2f}, approach {fit['approach']} {fit['approach_mm']:.0f} mm"


if __name__ == '__main__':
    main()
