"""The episode loop: grasp selection, the plan, simulation validation, and grasp selection again without a failing candidate.

An episode whose interaction schema names a plan (fulldexart.pipeline.plans) runs that plan once; the plan runs its own scene
stages and selects its own grasps, and its record's verdict decides (the plan's final simulation runs through the episode). An
episode whose motion is run on its partner episode (a plan record with status 'partner') records that episode's name and no
score of its own. Every other episode runs the default plan on the selected grasp candidate, and the simulation validation
scores the simulated run. Each attempt is recorded in the episode's attempts (stage3/attempts.json); a candidate with a failing
attempt is not selected again. The loop ends with the first passing attempt, when nothing is left to select, or after
pipeline.validation.attempts attempts; without a passing attempt the selection keeps the best-scoring one, whose simulated run is
the episode's result.
"""
import json
from pathlib import Path

from fulldexart.grasp_synthesis.selection import attempts as A
from fulldexart.grasp_synthesis.selection import candidates as C
from fulldexart.grasp_synthesis.selection import select
from fulldexart.pipeline import plans, validation

from . import default_plan
from .context import EpisodeContext

BUDGET = 4      # placements per placement rule that enter the candidate pools


def scene_stages(episode_dir, device, use_recording=True, at_once='auto'):
    """The scene stages of an interaction episode: placement inputs, body-shape seed, stance atlas and stance search.
    use_recording: the placement seeds the hand orientation from the demonstration's recorded hand frame when it has one.
    at_once: the grasp templates placed at the same time (runtime.at_once)."""
    from fulldexart.scene import prepare
    return prepare.run(episode_dir, device=device, use_recording=use_recording, at_once=at_once)


def recorded_frame_used(episode_dir):
    """Whether the placement seeded a candidate from the demonstration's recorded hand frame (stage3/grasp_retargeting.json)."""
    try:
        rt = json.loads((Path(episode_dir) / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return any(c.get('orientation_source') == 'selected_real_frame' for c in rt.get('candidates') or [])


def synthesize(episode_dir, cfg, device):
    """Grasp synthesis of an episode whose scene stages ran -> its result folders (one round per hand and the closed twins'
    rounds). When a scene stage output is missing (no stance atlas or ranking) and the placement seeded a candidate from the
    recorded hand frame, the scene stages run once more (from the template's canonical frame when
    pipeline.runner.retry_canonical_frame) and grasp synthesis runs again."""
    from fulldexart.grasp_synthesis.synthesis import synthesize_episode
    try:
        return synthesize_episode(episode_dir, cfg, device=device)['result_dirs']
    except FileNotFoundError:
        if not recorded_frame_used(episode_dir):
            raise
        scene_stages(episode_dir, device, use_recording=not cfg.pipeline.runner.retry_canonical_frame, at_once=cfg.runtime.at_once)
        return synthesize_episode(episode_dir, cfg, device=device)['result_dirs']


def candidate_sets(episode_dir, result_dirs, cfg, device):
    """The folders grasp selection reads for an episode's grasp synthesis results (synthesize): per hand round its validated
    set, the grasp validation rules applied to the placement scoring's verdicts (validation_rules.validate_episode), or the
    round itself when pipeline.runner.validated_grasps is false. The closed twins' rounds are left out: their grasps are
    carried into the episode's rounds."""
    from fulldexart.pipeline.closed_state import SUFFIX
    rounds = [Path(d) for d in result_dirs if not Path(d).name.endswith(SUFFIX)]
    if not cfg.pipeline.runner.validated_grasps:
        return [str(d) for d in rounds]
    from fulldexart.grasp_synthesis.validation_rules import validate_episode, validated_dir
    for d in rounds:
        validate_episode(episode_dir, d, device=device)
    return [str(validated_dir(d)) for d in rounds]


def simulate_again(ctx, record, server=None, suffix='_again', **options):
    """The deformable hand simulation of a plan record's simulated run again, the body kept: the same body run, hand path and
    key poses, with these server options (and body options) over the run's own; run folders named with `suffix`."""
    sim = record['simulation']
    c = ctx.derive(suffix=suffix)
    c.cid, c.deformable_hand_inputs = ctx.cid, ctx.deformable_hand_inputs
    return c.step('cosim', stance_dir=sim['stance_dir'], hand_path=sim['hand_path'], grasp_keyframe_from=sim['grasp_keyframe_from'],
                  run='d', server=dict(sim['server'], **(server or {})), reuse_output=sim['body_run'],
                  **dict(sim['options'], **options))


def run_with(ctx, candidate, suffix='', server=None, body=None):
    """A full default-plan run of `candidate` from its inputs, run folders named with `suffix`; server / body: simulation and
    body motion options laid over the plan's own on every simulated pass -> the plan record."""
    c = ctx.derive(suffix=suffix)
    c.push_candidates, c.attempts_file = ctx.push_candidates, ctx.attempts_file
    return default_plan.run(c, candidate, server=server, body=body)


def own_validation(start_value, goal_value):
    """The validation of a plan record by its own simulation only: the part ends within 10 % of the goal (start / goal joint
    values in rad / m) and the body holds the simulated hand. -> callable(ctx, record) -> (score, decision)."""
    def check(ctx, record):
        score = validation.own_simulation(Path(record['final_run']) / 'hand_sim', start_value, goal_value)
        return score, validation.validate(score, None)
    return check


def _unscored(record):
    """Score and decision of a plan record without a simulated run or a verdict (the default plan's records give why, the plans'
    reason)."""
    note = record.get('why') or record.get('reason') or ('no verdict' if record.get('final_run') else None)
    why = [f"plan ended: {record['status']}" + (f" ({note})" if note else '')]
    return dict(error=why[0]), dict(own_pass=False, hand_in_fixed_body=False, passes=False, why=why)


def _plan_decision(record):
    """Score and decision of a custom plan's record: its verdict {passes, why} (the final simulation ran through the episode),
    which no own-simulation score replaces; a record without one is unscored."""
    v = record.get('verdict')
    if v is None:
        return _unscored(record)
    passes = bool(v['passes'])
    return None, dict(own_pass=passes, hand_in_fixed_body=False, passes=passes, why=[str(w) for w in v.get('why') or []])


def _kept(attempts, latest_run=None):
    """The attempt whose run is the episode's result: a passing one, else the best-scoring one, else the one with the best
    own end score (an attempt inside the fixed body), else the attempt of latest_run (the latest simulated run, which its
    validation cannot score, e.g. no clip of it is replayable: it stands as generated), else None."""
    ok = [a for a in attempts if A.passes(a)]
    if ok:
        return ok[-1]
    b = A.best(attempts)
    if b is not None:
        return b
    own = [a for a in attempts if a.get('own_travel') is not None and a.get('run')]
    if own:
        return max(own, key=lambda a: float(a['own_travel']))
    if latest_run is None:
        return None
    return next((a for a in reversed(attempts) if a.get('run') == str(latest_run)), None)


def run_episode(episode_dir, cfg, *, mode, result_dirs, validate, device=None, seed=None, max_attempts=None):
    """One interaction episode end to end. result_dirs: the folders the candidate pools come from (candidate_sets of the
    episode's grasp synthesis, or the validated sets of a carried clip; None for an episode whose schema names a plan);
    validate: callable(ctx, plan record) -> (score, decision)
    of the default plan's records (own_validation, or the ParaHome validation with the fixed-body check); mode: the input mode
    ('states' / 'scene'). -> the episode record (also written to stage3/pipeline_run.json): the kept attempt, its run, every
    attempt and plan record."""
    from fulldexart.parallel import limit_gpu_memory, stop_without_memory
    limit_gpu_memory()
    stop_without_memory()
    E = Path(episode_dir)
    ctx = EpisodeContext(E, cfg, mode=mode, device=device, seed=seed)
    out = dict(episode=E.name, mode=mode)
    node = plans.plan_node(json.loads((E / 'interaction_episode.json').read_text(encoding='utf-8')))
    if node is not None:
        rec = plans.load(node['module']).run(ctx, node)
        out.update(plan=node['module'], record=rec)
        if rec.get('status') == 'partner':
            # one motion for two episodes: the partner episode's run and validation are this episode's
            out.update(partner_episode=rec.get('partner_episode'), final_run=None, passes=None, steps=ctx.steps)
            return _write(E, out)
        score, decision = _plan_decision(rec)
        out.update(score=score, decision=decision, final_run=rec.get('final_run'), passes=bool(decision['passes']),
                   steps=ctx.steps)
        return _write(E, out)

    n_max = int(cfg.pipeline.validation.attempts if max_attempts is None else max_attempts)
    regenerate = cfg.pipeline.validation.mode == 'regenerate'
    if regenerate and n_max != 1:
        raise ValueError('pipeline.validation.mode regenerate runs the other candidates itself: pipeline.validation.attempts '
                         f'must be 1, not {n_max}')
    cands = C.pool(E, result_dirs, push=False, budget=BUDGET)
    pushes = C.pool(E, result_dirs, push=True, budget=BUDGET)
    rejected = [f for push in (False, True) for f in C.pool(E, result_dirs, push=push, budget=BUDGET, accepted=False)]
    checked = {}
    ctx.push_candidates = pushes
    ctx.attempts_file = E / 'stage3' / 'attempts.json'
    runs = []
    for _ in range(n_max):
        sel = select.select(E, cands, pushes, A.load(ctx.attempts_file), cfg.selection, ctx.device, n_max, rejected=rejected, checked=checked)
        cand = sel['candidate']
        if cand is None or cand.get('unsolved'):
            runs.append(dict(selection=dict(how=sel.get('how'), unsolved=sel.get('unsolved'), candidate=cand)))
            break
        rec = default_plan.run(ctx, cand)
        if regenerate:
            # the run's replay check and its re-runs (the hand simulation again, other candidates)
            from fulldexart.evaluation.replayability import replay
            from fulldexart.pipeline import regeneration
            rec = regeneration.regenerate(ctx, rec, candidates=cands, push_candidates=pushes, result_dirs=result_dirs,
                                          replay=replay, simulate_again=simulate_again, run_with=run_with)
            score, decision = regeneration.decision(rec)
        else:
            score, decision = validate(ctx, rec) if rec.get('final_run') else _unscored(rec)
        A.record(ctx.attempts_file, validation.attempt_record(rec['candidate'], score, decision, rec.get('final_run')))
        runs.append(dict(selection=dict(how=sel.get('how'), candidate=cand.get('candidate')), record=rec, score=score,
                         decision=decision))
        if decision['passes']:
            break
    latest = next((r['record']['final_run'] for r in reversed(runs) if (r.get('record') or {}).get('final_run')), None)
    kept = _kept(A.load(ctx.attempts_file), latest)
    out.update(plan=default_plan.NAME, kept=kept, final_run=(kept or {}).get('run'), passes=bool(kept and A.passes(kept)),
               runs=runs, steps=ctx.steps)
    return _write(E, out)


def _write(E, out):
    f = E / 'stage3' / 'pipeline_run.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1, default=str), encoding='utf-8')
    return out
