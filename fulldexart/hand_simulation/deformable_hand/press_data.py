"""Press contacts for the learned contact model: the hand in a random pose pressed on a primitive (plane, sphere, capsule,
box, torus) and then slid, rolled or twisted, solved with the hand tissue model (hand_data.run_case); one npz per contact.

    python -m fulldexart.hand_simulation.deformable_hand.press_data --out RAW/presses --start 0 --cases 24809
    python -m fulldexart.hand_simulation.deformable_hand.press_data --out RAW/unseen_shapes --cases 400 --seed 7 --unseen-shapes

Contact k draws everything from (seed, k). Any number of workers can share one output folder (each contact is claimed
by one); learn_data turns the folder into training shards.
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from fulldexart.hand_simulation.deformable_hand import fem
from fulldexart.hand_simulation.deformable_hand.hand_data import claim, release_gpu, run_case
from fulldexart.hand_simulation.deformable_hand.hand_region import HandRegions


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--start', type=int, default=0, help='first contact id')
    ap.add_argument('--cases', type=int, default=24809, help='number of contacts')
    ap.add_argument('--seed', type=int, default=0, help='random seed')
    ap.add_argument('--unseen-shapes', action='store_true',
                    help='objects of unseen shapes: procedural meshes (blobs, knurled cylinders, bumpy plates)')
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
    for case in range(a.start, a.start + a.cases):
        if a.time_limit and time.perf_counter() - tic > a.time_limit:
            break
        f = out / f'case{case:06d}.npz'
        if f.exists() or not claim(out, case):
            continue
        try:
            meta, steps, arrays = run_case(hr, case, a.seed, objects=['mesh'] if a.unseen_shapes else None)
        except Exception as e:
            traceback.print_exc()
            with open(out / f'errors_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(dict(case=case, seed=a.seed, error=repr(e))) + '\n')
            (out / f'case{case:06d}.claim').unlink(missing_ok=True)
            release_gpu()
            continue
        release_gpu()
        tmp = out / f'case{case:06d}.tmp.npz'
        np.savez_compressed(tmp, meta=json.dumps(meta), steps=json.dumps(steps), **arrays)
        os.replace(tmp, f)
        (out / f'case{case:06d}.claim').unlink(missing_ok=True)
        summary = {k: meta[k] for k in ('case', 'seed', 'stop', 'n_steps', 'seconds', 'setup_seconds', 'max_force',
                                        'near_cut_steps', 'mu', 'force_target')}
        summary.update(site=meta['site'], object=meta['object']['kind'], mode=meta['object'].get('mode'),
                       region=meta['region'], phases=[p[0] for p in meta['phases']],
                       mean_iterations=float(np.mean([s['iterations'] for s in steps])) if steps else None)
        with open(out / f'index_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(summary) + '\n')
        print(f"   -> {meta['n_steps']} steps, max force {meta['max_force']:.2f} N, stop: {meta['stop']}, "
              f"{meta['seconds']:.1f} s ({f.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == '__main__':
    main()
