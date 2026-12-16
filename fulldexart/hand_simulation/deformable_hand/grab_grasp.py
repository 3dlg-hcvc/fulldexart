"""GRAB grasps (grab_prep's records) closed onto their objects with the hand tissue model, as oakink_grasp closes OakInk's
(oakink_grasp.close_grasp: retarget, approach, per-finger force control, record): multi-contact samples on GRAB's 51
objects, including small ones (doorknob, small cylinders, spheres, tori, cubes, pyramids; thin handles).

    python -m fulldexart.hand_simulation.deformable_hand.grab_grasp --grasps RAW/grab_grasps.npz --objects GRAB_OBJECT_MESHES \
        --out RAW/grab_grasps

Output per grasp: <out>/g<index>.npz in oakink_grasp's format (meta dataset 'grab', sequence, frame, object);
learn_data makes closure shards of it (contact ids 20,000,000 + index).
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh

from fulldexart.hand_simulation.deformable_hand import fem
from fulldexart.hand_simulation.deformable_hand.hand_data import claim, release_gpu
from fulldexart.hand_simulation.deformable_hand.hand_region import HandRegions
from fulldexart.hand_simulation.deformable_hand.oakink_grasp import close_grasp, fit_str
from fulldexart.hand_simulation.deformable_hand.retarget import Mano


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--grasps', required=True, help="grab_prep's grasp records (npz)")
    ap.add_argument('--objects', required=True, help="folder of GRAB's object meshes (<name>.ply)")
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
    g = np.load(a.grasps, allow_pickle=False)
    recs = json.loads(str(g['meta']))
    hr = HandRegions()
    mano = Mano()
    meshes = {}
    tic = time.perf_counter()
    for i in range(a.start, min(a.start + a.count, len(recs))):
        if a.time_limit and time.perf_counter() - tic > a.time_limit:
            break
        f = out / f'g{i:06d}.npz'
        if f.exists() or (out / f'case{i:06d}.failed').exists() or not claim(out, i):
            continue
        r = recs[i]
        key = f"grab/{r['sequence']}/{r['frame']}"
        try:
            if r['object'] not in meshes:
                mm = trimesh.load(f"{a.objects}/{r['object']}.ply", process=False)
                meshes[r['object']] = (np.asarray(mm.vertices, float), np.asarray(mm.faces, np.int64))
            V, F = meshes[r['object']]
            v_obj = V @ g['R_obj'][i] + g['t_obj'][i]            # GRAB's object pose (row vectors, grab_prep)
            meta, rows, arrays = close_grasp(hr, mano, g['pose'][i], g['tsl'][i], g['v_subj'][i].astype(float), v_obj, F,
                                             key, dict(dataset='grab', grasp=key, sequence=r['sequence'], frame=r['frame'],
                                                       object_name=r['object'], dataset_contacts=r['n_contacts']),
                                             verbose=False, tag=key)
        except Exception as e:
            traceback.print_exc()
            with open(out / f'errors_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(dict(index=i, grasp=key, error=repr(e))) + '\n')
            (out / f'case{i:06d}.failed').touch()               # deterministic setup failures: no retries
            (out / f'case{i:06d}.claim').unlink(missing_ok=True)
            release_gpu()
            continue
        release_gpu()
        tmp = out / f'g{i:06d}.tmp.npz'
        np.savez_compressed(tmp, meta=json.dumps(meta), steps=json.dumps(rows), **arrays)
        os.replace(tmp, f)
        (out / f'case{i:06d}.claim').unlink(missing_ok=True)
        last = rows[-1] if rows else {}
        print(f"g{i:06d} {key[:40]}: {len(rows)} steps, {meta['n_tets']} tets, setup {fit_str(meta['setup'])}, final |F| by "
              f"group { {gg: round(float(np.linalg.norm(v)), 2) for gg, v in last.get('per_group', {}).items()} }, stop "
              f"{meta['stop']}, {meta['total_s']:.0f} s", flush=True)
        with open(out / f'index_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(index=i, grasp=key, steps=len(rows), stop=meta['stop'], setup=meta['setup'],
                                     total_s=meta['total_s'], tets=meta['n_tets'])) + '\n')


if __name__ == '__main__':
    main()
