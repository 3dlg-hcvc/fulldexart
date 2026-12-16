"""Run the pipeline on one interaction episode of a scene.

    python scripts/run_episode.py EPISODE_DIR [section.key=value ...]

The scene stages and grasp synthesis of the episode (the candidates come from its rounds' validated sets), then the episode
loop (fulldexart.pipeline.runner): the body walks in from its start pose in the scene; the simulation validation checks the own
simulation against the scenario's start and end joint values. An episode whose interaction schema names a plan (fulldexart.pipeline.plans) runs the plan alone: the plan runs its own
scene stages and grasp steps, and its record's verdict is the validation. Writes the episode's stage3/pipeline_run.json (the
kept run and every attempt).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart import config  # noqa: E402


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('episode', type=Path, help='interaction episode folder')
    ap.add_argument('overrides', nargs='*', help='configuration overrides section.key=value')
    a = ap.parse_args()
    cfg = config.load(a.overrides)
    pin_determinism(cfg)
    # the pipeline's modules load torch: imported once the environment is set
    from fulldexart.pipeline import plans
    from fulldexart.pipeline.runner import run_episode
    from fulldexart.pipeline.runner.episode import candidate_sets, own_validation, scene_stages, synthesize

    device = cfg.runtime.device
    E = a.episode
    scenario = json.loads((E / 'scenario.json').read_text(encoding='utf-8'))
    result_dirs = None
    if plans.plan_node(json.loads((E / 'interaction_episode.json').read_text(encoding='utf-8'))) is None:
        scene_stages(E, device, at_once=cfg.runtime.at_once)
        result_dirs = candidate_sets(E, synthesize(E, cfg, device), cfg, device)
    rec = run_episode(E, cfg, mode='scene', result_dirs=result_dirs, device=device,
                      validate=own_validation(scenario['articulation_start_value'], scenario['articulation_end_value']))
    if rec.get('partner_episode'):
        print(E.name, 'runs with its partner episode', rec['partner_episode'], flush=True)
    else:
        print(E.name, 'passes' if rec.get('passes') else 'does not pass', rec.get('final_run'), flush=True)


if __name__ == '__main__':
    main()
