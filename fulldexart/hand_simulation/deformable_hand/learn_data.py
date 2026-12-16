"""Training samples of the learned contact model: solved contacts of the hand tissue model -> one shard per contact.

    python -m fulldexart.hand_simulation.deformable_hand.learn_data --runs RAW/presses[,...] --out DATA/presses [--workers 6]

The nodes of a shard are the contact's candidate skin vertices; every vector is in the canonical frame of the vertex's
segment (the posed hand frame turned back by the segment's rotation, so a skin point reads the same at any pose):
  static   canon   (n, 3) mm   the vertex in MANO's rest pose (where on the hand)
           seg     (n,)        MANO segment (largest skin weight); side (n,) palmar / dorsal / radial / ulnar / tip
           normal  (n, 3)      rest-pose outward normal
           thick   (n,) mm     tissue thickness (distance to the nearest bone node, rest pose)
           area    (n,) mm2    lumped skin area
           edges   (2, m)      12-nearest-neighbour graph on the posed rest skin, both directions
           posed   (n, 3) mm   the vertex on the contact's posed hand (hand frame); rot (n, 3, 3) its segment's rotation
                               (canonical -> posed hand frame)
  per step phi     (K, n) mm   signed distance of the vertex moved rigidly with the skeleton (no deformation) to the
                               object: negative = the object's rigid overlap
           nobj    (K, n, 3)   the object's outward normal at the closest point
           slip    (K, n, 3) mm the vertex's rigid motion relative to the object since it came within 0.5 mm of it,
                               in the object's tangent plane
  targets  u       (K, n, 3) mm   displacement from the rigid position
           p       (K, n) kPa     normal contact pressure, |f_n| / area (float32)
           tau     (K, n, 3) kPa  friction traction, f_t / area (float32)
           fdir    (K, n, 3)      direction of the normal (barrier) force (zero where unloaded)
  contact  mu, phase per step, total force on the hand (hand frame, N), the smallest element volume ratio per step (min_j),
           the contacted segment / side / object
Closing grasps (the skeleton moves every step, the object is fixed): the rigid skin of a step is that step's posed skin,
so posed is the first step's and dposed (K, n, 3) mm the move since, rot the first step's and rseg (K, 16, 3, 3) every
step's segment rotations; phase 'close'; contact id CLOSURE_CASE0 (per dataset) + the grasp's index; joint / side_c the
most loaded segment at the last step and its side.
"""
import argparse
import glob
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fulldexart.hand_simulation.deformable_hand.hand_data import object_from_spec
from fulldexart.hand_simulation.deformable_hand.hand_region import SIDES, HandRegions

PHASES = ('press', 'slide', 'roll', 'twist', 'release', 'close')
CLOSURE_CASE0 = 10_000_000                                   # OakInk grasps
CLOSURE_CASE0_BY_DATASET = {'grab': 20_000_000, 'articulated': 30_000_000}    # contact ids stay unique, % 10 split kept
K_NEIGHBOURS = 12
_G = {}


def _init():
    hr = HandRegions()
    m = hr.model
    rest_n = hr._vertex_normals(m.skin_vertices)
    bone = m.nodes[m.node_kind == 2]
    thick, _ = cKDTree(bone).query(m.skin_vertices)
    _G.update(hr=hr, rest_n=rest_n, thick=thick)


def knn_graph(x, k):
    """Symmetric k-nearest-neighbour graph (both directions of every pair, no self loops): connected on the coarse
    palm skin (2-3 mm edges) as on the fine pads (0.5 mm), where a fixed radius is either empty or dense."""
    _, nb = cKDTree(x).query(x, k=k + 1)
    src = nb[:, 1:].ravel()
    dst = np.repeat(np.arange(len(x)), k)
    e = np.unique(np.concatenate([np.stack([dst, src], 1), np.stack([src, dst], 1)]), axis=0)
    return e.T.astype(np.int32)


def extract(args):
    f, out = args
    name = Path(f).stem
    dst = Path(out) / f'{name}_{Path(f).parent.name}.npz'
    if dst.exists():
        return None
    try:
        hr = _G['hr']
        m = hr.model
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z['meta']))
        steps = json.loads(str(z['steps']))
        if not steps:
            return None
        if 'pose_rel' in z.files:
            extract_closure(z, meta, steps, dst, int(name[1:]))
            return name
        gid, cid, free = z['global_ids'], z['contact_ids'], z['free_ids']
        gs = gid[cid]
        if (gs >= m.n_skin).any():
            raise ValueError('contact candidate that is not skin')
        flex = {k: tuple(v) for k, v in meta['flex'].items()}
        Rw, _ = m.global_transforms(m.joint_rotations(flex))
        seg = hr.skin_label[gs]
        Rb = Rw[seg]                                              # (n, 3, 3): canonical -> posed hand frame
        X = z['X'].astype(float)[cid]
        pivot = np.asarray(meta['pivot'])
        obj = object_from_spec(meta['object'], z)
        K = len(steps)
        R, t = z['R'][:K], z['t'][:K]
        c_in_free = np.searchsorted(free, cid)
        A = z['contact_area'].astype(float)
        phi = np.zeros((K, len(cid)))
        nobj = np.zeros((K, len(cid), 3))
        slip = np.zeros((K, len(cid), 3))
        onset = np.full((len(cid), 3), np.nan)
        for k in range(K):
            xr = (X - pivot) @ R[k].T + pivot + t[k]               # world (the object is fixed there)
            d, g = obj.query(xr)
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
            near = (d < 0.5e-3) & np.isnan(onset[:, 0])
            onset[near] = xr[near]
            w = np.where(np.isnan(onset), 0.0, xr - np.nan_to_num(onset))
            w = w - (w * g).sum(1, keepdims=True) * g
            # world -> hand frame (R_k^T) -> canonical (Rb^T)
            to_c = lambda v: np.einsum('nji,nj->ni', Rb, v @ R[k])
            phi[k] = d
            nobj[k] = to_c(g)
            slip[k] = to_c(w)
        u = z['u'][:K][:, c_in_free].astype(float)                # hand frame
        fn = z['fn'][:K].astype(float)
        ft = z['ft'][:K].astype(float)
        canon = lambda v: np.einsum('nji,knj->kni', Rb, v)
        u_c, fn_c, ft_c = canon(u), canon(fn), canon(ft)
        edges = knn_graph(X, K_NEIGHBOURS)
        s = meta['site']
        np.savez(dst,
                 canon=(m.skin_vertices[gs] * 1e3).astype(np.float32), seg=seg.astype(np.int8),
                 side=hr.skin_side[gs].astype(np.int8), normal=_G['rest_n'][gs].astype(np.float32),
                 thick=(_G['thick'][gs] * 1e3).astype(np.float32), area=(A * 1e6).astype(np.float32),
                 skin_ids=gs.astype(np.int32), edges=edges, posed=(X * 1e3).astype(np.float32),
                 rot=Rb.astype(np.float32),
                 phi=(phi * 1e3).astype(np.float16), nobj=nobj.astype(np.float16), slip=(slip * 1e3).astype(np.float16),
                 u=(u_c * 1e3).astype(np.float16),
                 # nodal pressures reach MPa at a node pressed to a nm gap on a sharp edge (log barrier): float32
                 p=(np.linalg.norm(fn_c, axis=2) / A * 1e-3).astype(np.float32),
                 tau=(ft_c / A[None, :, None] * 1e-3).astype(np.float32),
                 # the normal traction's own direction: the barrier force acts along the object normal where the
                 # deformed skin touches, which differs from the undeformed skin's (nobj) on curved objects, edges and
                 # slides
                 fdir=(fn_c / np.maximum(np.linalg.norm(fn_c, axis=2, keepdims=True), 1e-30)).astype(np.float16),
                 force=np.array([st['force'] for st in steps], np.float32),
                 min_j=np.array([st.get('min_J', 1.0) for st in steps], np.float32),
                 phase=np.array([PHASES.index(st['phase']) for st in steps], np.int8),
                 mu=np.float32(meta['mu']), case=np.int64(meta['case']), joint=np.int8(s['contact_joint']),
                 side_c=np.int8(SIDES.index(s['contact_side'])),
                 object=str(meta['object']['kind']))
        return name
    except Exception as e:
        return f'ERROR {name}: {e!r}'


def extract_closure(z, meta, steps, dst, index):
    hr = _G['hr']
    m = hr.model
    gid, cid, free = z['global_ids'], z['contact_ids'], z['free_ids']
    gs = gid[cid]
    if (gs >= m.n_skin).any():
        raise ValueError('contact candidate that is not skin')
    K = len(steps)
    seg = hr.skin_label[gs]
    pr, rt = z['pose_rel'][:K].astype(float), z['root_t'][:K].astype(float)
    obj = object_from_spec(meta['object'], z)
    A = z['contact_area'].astype(float)
    c_in_free = np.searchsorted(free, cid)
    n = len(cid)
    posed, Rseg = np.zeros((K, n, 3)), np.zeros((K, 16, 3, 3))
    phi, nobj, slip = np.zeros((K, n)), np.zeros((K, n, 3)), np.zeros((K, n, 3))
    u_c, fn_c, ft_c = np.zeros((K, n, 3)), np.zeros((K, n, 3)), np.zeros((K, n, 3))
    onset = np.full((n, 3), np.nan)
    u = z['u'][:K][:, c_in_free].astype(float)
    fn, ft = z['fn'][:K].astype(float), z['ft'][:K].astype(float)
    for k in range(K):
        x, Rw, _ = m.pose_nodes_rel(pr[k], root=np.eye(3), root_t=rt[k])
        xr = x[gs]                                         # rigid skin of this step (the object is fixed in this frame)
        Rb = Rw[seg]
        to_c = lambda v: np.einsum('nji,nj->ni', Rb, v)
        d, g = obj.query(xr)
        if 'offset' in z.files:                            # a part growing back to its size: its surface d + offset
            d = d + float(z['offset'][k])
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
        near = (d < 0.5e-3) & np.isnan(onset[:, 0])
        onset[near] = xr[near]
        w = np.where(np.isnan(onset), 0.0, xr - np.nan_to_num(onset))
        w = w - (w * g).sum(1, keepdims=True) * g
        posed[k], Rseg[k], phi[k], nobj[k], slip[k] = xr, Rw, d, to_c(g), to_c(w)
        u_c[k], fn_c[k], ft_c[k] = to_c(u[k]), to_c(fn[k]), to_c(ft[k])
    load = np.linalg.norm(fn[-1], axis=1)
    by_seg = np.bincount(seg, weights=load, minlength=16)
    j_main = int(by_seg.argmax())
    sel = (seg == j_main) & (load > 0)
    side_main = int(np.bincount(hr.skin_side[gs][sel], minlength=5).argmax()) if sel.any() else 0
    force = np.array([np.sum([np.asarray(v) for v in st['per_group'].values()], 0) if st['per_group'] else np.zeros(3)
                      for st in steps], np.float32)
    np.savez(dst,
             canon=(m.skin_vertices[gs] * 1e3).astype(np.float32), seg=seg.astype(np.int8),
             side=hr.skin_side[gs].astype(np.int8), normal=_G['rest_n'][gs].astype(np.float32),
             thick=(_G['thick'][gs] * 1e3).astype(np.float32), area=(A * 1e6).astype(np.float32),
             skin_ids=gs.astype(np.int32), edges=knn_graph(posed[0], K_NEIGHBOURS), posed=(posed[0] * 1e3).astype(np.float32),
             dposed=((posed - posed[:1]) * 1e3).astype(np.float16), rot=Rseg[0][seg].astype(np.float32),
             rseg=Rseg.astype(np.float32),
             phi=(phi * 1e3).astype(np.float16), nobj=nobj.astype(np.float16), slip=(slip * 1e3).astype(np.float16),
             u=(u_c * 1e3).astype(np.float16),
             p=(np.linalg.norm(fn_c, axis=2) / A * 1e-3).astype(np.float32),
             tau=(ft_c / A[None, :, None] * 1e-3).astype(np.float32),
             fdir=(fn_c / np.maximum(np.linalg.norm(fn_c, axis=2, keepdims=True), 1e-30)).astype(np.float16),
             force=force, phase=np.full(K, PHASES.index('close'), np.int8), mu=np.float32(1.0),
             min_j=np.array([st.get('min_J', 1.0) for st in steps], np.float32),
             case=np.int64(CLOSURE_CASE0_BY_DATASET.get(meta.get('dataset'), CLOSURE_CASE0) + index),
             joint=np.int8(j_main), side_c=np.int8(side_main),
             object=str(meta.get('dataset', 'closure')))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--runs', required=True, help='folders of solved contacts, comma-separated')
    ap.add_argument('--out', required=True, help='shard folder')
    ap.add_argument('--workers', type=int, default=6, help='parallel worker processes')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for r in a.runs.split(',') for pat in ('case*.npz', 'g[0-9]*.npz')
                   for f in glob.glob(str(Path(r) / pat)) if '.tmp.' not in f)
    done = errors = 0
    with Pool(a.workers, initializer=_init) as pool:
        for r in pool.imap_unordered(extract, [(f, str(out)) for f in files], chunksize=4):
            if r is None:
                continue
            if r.startswith('ERROR'):
                errors += 1
                print(r, flush=True)
            else:
                done += 1
                if done % 500 == 0:
                    print(f'{done} contacts extracted', flush=True)
    print(f'{done} extracted, {errors} errors, {len(files)} files', flush=True)


if __name__ == '__main__':
    main()
