"""GRAB grasps for the closures of grab_grasp: per sequence the frame where the right hand holds the object most (MANO
vertices of the subject's hand within 2 mm of the object), as compact records - the MANO pose, the wrist, the subject
hand's vertices and the object's pose.

    python -m fulldexart.hand_simulation.deformable_hand.grab_prep --objects GRAB_OBJECT_MESHES --out RAW/grab_grasps.npz

GRAB conventions: the right hand's `fullpose` is relative to the flat hand (MANO with flat_hand_mean), the subject's
template from tools/subject_meshes, the hand translated by `transl`; the object at V @ R(global_orient) + transl (row
vectors, GRAB's ObjectModel). Object meshes: GRAB's tools/object_meshes.zip (the contact meshes, <name>.ply).
"""
import argparse
import glob
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from fulldexart import paths
from fulldexart.hand_simulation.deformable_hand.retarget import Mano, rodrigues

EVERY = 4                 # frames scanned per sequence: every EVERY-th
MIN_CONTACTS = 25         # a grasp needs this many hand vertices within 2 mm of the object
_G = {}


def _init(objects):
    _G.update(mano=Mano(), objects=objects, trees={})


def _object(name):
    if name not in _G['trees']:
        V = np.asarray(trimesh.load(f"{_G['objects']}/{name}.ply", process=False).vertices, float)
        _G['trees'][name] = cKDTree(V)
    return _G['trees'][name]


def pick(args):
    """The sequence's best right-hand grasp frame, or None."""
    seq, grab = args
    try:
        z = np.load(seq, allow_pickle=True)
        rh = z['rhand'].item()
        p, op = rh['params'], z['object'].item()['params']
        name = str(z['obj_name'])
        vt = np.asarray(trimesh.load(f"{grab}/{rh['vtemp']}", process=False).vertices, float)
        tree = _object(name)
        mano = _G['mano']
        best = (0, None)
        for f in range(0, int(z['n_frames']), EVERY):
            v0, J = mano.forward(None, p['global_orient'][f], p['fullpose'][f], np.zeros(3), add_mean=False, vtemp=vt)
            v = v0 + p['transl'][f]
            R = np.asarray(rodrigues(np.asarray(op['global_orient'][f], float))).reshape(3, 3)
            vo = (v - op['transl'][f]) @ R.T                 # the hand in the object's frame (world = V R + t)
            n = int((tree.query(vo, distance_upper_bound=2e-3)[0] < 2e-3).sum())
            if n > best[0]:
                best = (n, f)
        if best[0] < MIN_CONTACTS:
            return None
        f = best[1]
        v0, J = mano.forward(None, p['global_orient'][f], p['fullpose'][f], np.zeros(3), add_mean=False, vtemp=vt)
        R = np.asarray(rodrigues(np.asarray(op['global_orient'][f], float))).reshape(3, 3)
        return dict(sequence='/'.join(Path(seq).parts[-2:])[:-4], frame=int(f), object=name, n_contacts=int(best[0]),
                    pose=np.r_[p['global_orient'][f], p['fullpose'][f]].astype(np.float64),
                    tsl=(J[0] + p['transl'][f]).astype(np.float64), v_subj=(v0 + p['transl'][f]).astype(np.float32),
                    R_obj=R.astype(np.float64), t_obj=np.asarray(op['transl'][f], np.float64))
    except Exception as e:
        return dict(error=f'{seq}: {e!r}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--grab', default=None, help='GRAB root with grab/ and tools/subject_meshes/ (default: grab of '
                    'configs/paths.yaml)')
    ap.add_argument('--objects', required=True, help="folder of GRAB's object meshes (<name>.ply)")
    ap.add_argument('--out', required=True, help='output npz of the grasp records')
    ap.add_argument('--workers', type=int, default=8, help='parallel worker processes')
    a = ap.parse_args()
    grab = a.grab or paths.get('grab')
    seqs = sorted(glob.glob(f'{grab}/grab/s*/*.npz'))
    recs, errors = [], []
    with Pool(a.workers, initializer=_init, initargs=(a.objects,)) as pool:
        for i, r in enumerate(pool.imap(pick, [(s, grab) for s in seqs], chunksize=4)):
            if r is None:
                continue
            if 'error' in r:
                errors.append(r['error'])
                continue
            recs.append(r)
            if (i + 1) % 100 == 0:
                print(f'{i + 1} / {len(seqs)} sequences, {len(recs)} grasps', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, meta=json.dumps([{k: r[k] for k in ('sequence', 'frame', 'object', 'n_contacts')} for r in recs]),
                        pose=np.stack([r['pose'] for r in recs]), tsl=np.stack([r['tsl'] for r in recs]),
                        v_subj=np.stack([r['v_subj'] for r in recs]), R_obj=np.stack([r['R_obj'] for r in recs]),
                        t_obj=np.stack([r['t_obj'] for r in recs]))
    print(f'{len(recs)} grasps from {len(seqs)} sequences ({len(errors)} errors) -> {a.out}', flush=True)
    for e in errors[:5]:
        print('  ', e)


if __name__ == '__main__':
    main()
