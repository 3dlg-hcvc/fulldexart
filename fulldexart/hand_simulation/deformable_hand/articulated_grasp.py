"""Grasps on articulated parts settled with the hand tissue model and recorded as closures (settle.settle(mode='fem',
record=...)): samples from the parts the learned contact model is used on (knobs, handles, faucets).

    python -m fulldexart.hand_simulation.deformable_hand.articulated_grasp --inputs FITS --out RAW/articulated_grasps

FITS is the folder of settle inputs the grasp synthesis writes for its grasps (fulldexart.grasp_synthesis.deformable_inputs): per
grasp a fit npz (the MANO parameters and the settle arguments) and the grid npz it names (the part, its signed distance grid
and the pins). Output per fit (index = position in the sorted list of fit files): <out>/g<index>.npz
(learn_data: closure shards, contact ids 30,000,000 + index, so every 10th fit is held out) and <out>/s<index>.json
(settle's report).
"""
import argparse
import glob
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from fulldexart.hand_simulation.deformable_hand import fem, settle
from fulldexart.hand_simulation.deformable_hand.hand_data import claim, release_gpu

MAX_STEPS = 150           # closing steps per fit


def fit_files(inputs):
    return sorted(f for f in glob.glob(f'{inputs}/*.npz') if not f.endswith('.grid.npz'))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--inputs', required=True, help='folder of fit and grid npz files')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--start', type=int, default=0, help='first fit index')
    ap.add_argument('--count', type=int, default=100000, help='number of fits (default: all)')
    ap.add_argument('--worker', default=str(os.getpid()), help="name of this worker's error file")
    ap.add_argument('--time-limit', type=float, default=0.0, help='seconds: start no fit after this (0: none)')
    ap.add_argument('--solver', default='cudss', choices=['cudss', 'pardiso'],
                    help='linear solver: cudss (GPU, as the released training data) or pardiso (CPU)')
    a = ap.parse_args()
    fem.data_solver(a.solver)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = fit_files(a.inputs)
    tic = time.perf_counter()
    for i in range(a.start, min(a.start + a.count, len(files))):
        if a.time_limit and time.perf_counter() - tic > a.time_limit:
            break
        f = out / f'g{i:06d}.npz'
        if f.exists() or (out / f'case{i:06d}.failed').exists() or not claim(out, i):
            continue
        name = Path(files[i]).name[:-4]
        try:
            z = np.load(files[i], allow_pickle=False)
            g = np.load(f"{a.inputs}/{str(z['grid_file'])}", allow_pickle=False)
            pins = json.loads(str(g['pins_json']))
            extra = json.loads(str(z['settle_kwargs'])) if 'settle_kwargs' in z.files else {}
            r = settle.settle(z['global_orient'], z['hand_pose'], z['transl'], g['part_vertices'], g['part_faces'], pins=pins,
                              is_rhand=bool(z['is_rhand']), mode='fem', add_mean=False,
                              sdf=(g['grid_origin'], float(g['grid_spacing']), g['grid_values']), max_steps=MAX_STEPS,
                              record=str(f), record_meta=dict(dataset='articulated', fit=name), **extra)
        except Exception as e:
            traceback.print_exc()
            with open(out / f'errors_{a.worker}.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(dict(index=i, fit=name, error=repr(e))) + '\n')
            (out / f'case{i:06d}.failed').touch()
            (out / f'case{i:06d}.claim').unlink(missing_ok=True)
            release_gpu()
            continue
        release_gpu()
        rep = {k: v for k, v in r.items() if not isinstance(v, np.ndarray) and k not in ('rows', 'settled_pose')}
        (out / f's{i:06d}.json').write_text(json.dumps(dict(rep, fit=name), default=float), encoding='utf-8')
        (out / f'case{i:06d}.claim').unlink(missing_ok=True)
        print(f"g{i:06d} {name[:60]}: {r['steps']} steps, stop {r['stop']}, "
              f"{ {k: round(v['force_n'], 2) for k, v in r['groups'].items() if v['closing']} }, {r['seconds']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
