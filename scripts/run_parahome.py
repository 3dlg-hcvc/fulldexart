"""Run the pipeline on the ParaHome evaluation clips: one prediction per clip, in the evaluation's format.

    python scripts/run_parahome.py [--work DIR] [--clips ID,...] [section.key=value ...]

Per clip (DIR: scripts/prepare_parahome.py's output, DIR/clips and DIR/pipeline_inputs):
  1. the ParaHome input conversion builds the clip's interaction episode from its pipeline input (start and end states, schema)
     on the ParaHome object assets (built once under configs/paths.yaml `parahome_assets`: decimated twins, clip order, assets);
  2. the scene stages and grasp synthesis of the episode; the clips of one cell (the same object, part and task) take the grasp
     synthesis of the cell's reference clip, carried onto the clip (a carry that fails its check: the clip's own synthesis).
     The reference is chosen among all evaluation clips, so a run on some clips synthesizes the references they need. The
     candidates come from the rounds' validated sets (the grasp validation rules), the carried clips' included;
  3. the episode loop (fulldexart.pipeline.runner) from the given start pose: grasp selection, the default plan, the simulation
     validation (the own simulation against the recorded goal; the delivered hand against the object's fixed body, over the
     evaluation's own-forces replay of the run's prediction), grasp selection again;
  4. the kept run exported as DIR/predictions/<clip>.npz.
Steps 3 and 4 run in a process per clip, as many clips side by side as fit (runtime.at_once); with several clips, each writes its
output to DIR/logs/<clip>.log.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart import config  # noqa: E402

VALIDATION_CASE = 'own_forces'      # the evaluation's case whose replay gives the hand's contact frames
ONE_CLIP = dict(ram_gb=12, gpu_gb=12, cores=2)      # what the episode loop of a clip takes at most


def pin_determinism(cfg):
    """With runtime.deterministic, the environment of repeatable runs: CUBLAS_WORKSPACE_CONFIG=:4096:8 (read when torch
    initialises CUDA) and PYTHONHASHSEED=0, which takes effect only at interpreter start, so the entry restarts itself once with
    the same command."""
    if not cfg.runtime.deterministic:
        return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if os.environ.get('PYTHONHASHSEED') != '0':
        os.environ['PYTHONHASHSEED'] = '0'
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


def parahome_validation(clip, inp, work, cfg):
    """The simulation validation of a plan record on ParaHome clip `clip` (inp: its pipeline input): the own simulation against
    the recorded start and goal (the episode's stage3/parahome_clip.json), and the delivered hand against the object's fixed body
    over the contact frames of the evaluation's own-forces replay of the run's prediction."""
    from fulldexart.evaluation.parahome import evaluate, replay_inputs
    from fulldexart.pipeline import parahome_export, validation

    def check(ctx, record):
        E, run = Path(ctx.episode_dir), Path(record['final_run'])
        pc = json.loads((E / 'stage3' / 'parahome_clip.json').read_text(encoding='utf-8'))
        score = validation.own_simulation(run / 'hand_sim', pc['start_value'], pc['goal_value'])
        out = E / 'stage3' / 'validation' / record['candidate']['candidate'] / run.name
        out.mkdir(parents=True, exist_ok=True)
        pred = parahome_export.export_prediction(E, run, inp['subject'], inp['part']['joint'], out_path=out / 'prediction.npz',
                                                    cfg=cfg)
        rin = replay_inputs.build(clip, pred, os.path.join(work, 'grids'))
        np.savez(out / 'replay_input.npz', **rin)
        (out / 'settings.json').write_text(json.dumps(evaluate.replay_settings(clip['part'], VALIDATION_CASE)), encoding='utf-8')
        res = json.loads(Path(evaluate.run_replay(str(out / 'replay_input.npz'), str(out / 'settings.json'),
                                                  str(out / 'replay.json'))).read_text(encoding='utf-8'))
        pen = validation.fixed_body_penetration(rin, res['contacts']) if 'base_sdf' in rin else None
        return score, validation.validate(score, pen)
    return check


def episode_loop(clip, inp, work, cfg, episode, folders):
    """The episode loop of a clip (its record, its pipeline input) on its interaction episode, from the grasp candidates in
    `folders`, and the prediction of the run it keeps."""
    from fulldexart.pipeline import parahome_export
    from fulldexart.pipeline.runner import run_episode
    rec = run_episode(episode, cfg, mode='states', result_dirs=folders, device=cfg.runtime.device,
                      validate=parahome_validation(clip, inp, work, cfg))
    if rec.get('final_run'):
        parahome_export.export_prediction(episode, rec['final_run'], inp['subject'], inp['part']['joint'],
                                          out_path=os.path.join(work, 'predictions', f'{clip["id"]}.npz'), cfg=cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', default=None, help='evaluation folder (default: <outputs>/parahome of configs/paths.yaml)')
    ap.add_argument('--clips', default=None, help='comma-separated clip ids (default: the 72 evaluation clips)')
    ap.add_argument('--candidates', default=None, help='steps 3 and 4 alone, from the grasp candidates that this file lists per clip')
    ap.add_argument('overrides', nargs='*', help='configuration overrides section.key=value')
    a = ap.parse_args()
    cfg = config.load(a.overrides)
    pin_determinism(cfg)
    # the pipeline's modules load torch: imported once the environment is set
    from fulldexart.evaluation.parahome import clips, evaluate
    from fulldexart.parallel import Pool, out_of_memory
    from fulldexart.pipeline import build_assets, same_cell_reuse, parahome_inputs
    from fulldexart.pipeline.runner.episode import candidate_sets, scene_stages, synthesize

    device = cfg.runtime.device
    work = a.work or evaluate.default_work()
    every = sorted(i for v in clips.evaluation_clip_ids().values() for i in v)
    ids = a.clips.split(',') if a.clips else every
    inputs = {i: json.loads(Path(work, 'pipeline_inputs', f'{i}.json').read_text(encoding='utf-8')) for i in ids}
    os.makedirs(os.path.join(work, 'predictions'), exist_ok=True)
    if a.candidates:
        recs, found = evaluate.load_clips(work, ids), json.loads(Path(a.candidates).read_text(encoding='utf-8'))
        for i in ids:
            episode_loop(recs[i], inputs[i], work, cfg, found[i]['episode'], found[i]['folders'])
        return
    recs = evaluate.load_clips(work, every)

    # 1. the object assets, then the ParaHome input conversion (every evaluation clip: the cells and their reference clips span
    #    all of them)
    build_assets.build_overlay()
    episodes = {i: Path(parahome_inputs.convert(recs[i], os.path.join(work, 'episodes'))) for i in every}
    refs = same_cell_reuse.reference(list(episodes.values()))
    clip_of = {E: i for i, E in episodes.items()}
    need = set(ids) | {clip_of[refs[episodes[i]]] for i in ids if refs.get(episodes[i]) is not None}
    # 2. scene stages and grasp synthesis (the cells' reference clips first, then the clips carried from them)
    synthesized, result_dirs = {}, {}     # a clip's own synthesis results; the folders its candidate pools come from
    for i in sorted(need, key=lambda i: (refs.get(episodes[i]) is not None, i)):
        E = episodes[i]
        scene_stages(E, device, at_once=cfg.runtime.at_once)
        ref = refs.get(E)
        if ref is not None:
            carried = same_cell_reuse.carry(ref, E, result_dirs=synthesized[clip_of[ref]], device=device)
            if carried['status'] == 'carried':
                result_dirs[i] = carried['result_dirs']
                continue
        synthesized[i] = synthesize(E, cfg, device)
        result_dirs[i] = candidate_sets(E, synthesized[i], cfg, device)
    # 3. the episode loop; 4. the predictions
    listing, logs = Path(work, 'candidates.json'), Path(work, 'logs')
    listing.write_text(json.dumps({i: dict(episode=str(episodes[i]), folders=[str(d) for d in result_dirs[i]]) for i in ids}, indent=1),
                       encoding='utf-8')
    logs.mkdir(exist_ok=True)

    def loop(i, env):
        command = [sys.executable, '-u', os.path.abspath(__file__), '--work', str(work), '--clips', i, '--candidates', str(listing),
                   *a.overrides, 'runtime.device=cuda:0']
        with open(logs / f'{i}.log', 'a', encoding='utf-8') as log:
            out = {} if len(ids) == 1 else dict(stdout=log, stderr=subprocess.STDOUT)
            code = subprocess.run(command, env=env, **out).returncode
        if code:
            print(i, f'stopped (exit {code})' + (f', see {log.name}' if out else ''), flush=True)
        else:
            rec = json.loads((episodes[i] / 'stage3' / 'pipeline_run.json').read_text(encoding='utf-8'))
            print(i, 'passes' if rec.get('passes') else 'kept best attempt', rec.get('final_run'), flush=True)
        return code

    codes = {}
    for at_once in (cfg.runtime.at_once, 1):          # a clip that ran out of memory runs again alone
        left = [i for i in ids if i not in codes or out_of_memory(codes[i])]
        if left:
            with Pool(at_once, device, **ONE_CLIP) as pool:
                codes.update(zip(left, pool.map(loop, left)))
    if any(codes.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
