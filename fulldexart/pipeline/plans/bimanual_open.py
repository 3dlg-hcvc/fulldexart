"""Hold a bottle with one hand and open it with the other: unscrew its cap in several turns, or pull its cork, then move the
closure aside (bottles).

A bottle opening is two episodes of one schema (task.compile_episodes): the pick episode (the bottle body on its lift joint, the
holding hand) and the closure episode (the cap or cork on its own joint, the closing hand). The plan runs from the pick episode and
runs the closure episode's steps in that episode's folder; on the closure episode it returns a partner record. The scene steps of
both episodes run first (grasp placement, the body seed, the ranked stances).

The holding hand's grasp is a wrap of the bottle body (circle_wrap). The wrap kept is valid, its verified hand clear of the support
and of its own fingers, with the lowest ring rank and energy (bottle_grasps.hold_selection). When no wrap's verified hand is clear
of the support, the wrap round runs again with the support as an obstacle, and the selection keeps the best-scoring candidate when
none passes all checks. The closing hand's grips come from grasp optimization on the closure episode, ranked by the placement
checks, the worst pad distance and the penetration over both optimization variants. Body motion generation makes one motion for
both hands. The holding hand brings the bottle in front of the body, and the closing hand turns the closure in strokes, regrasping
between them, or pulls it, then takes it aside. A grip is used only when the closing arm can take the closure aside clear of the
scene; otherwise the next ranked grip is tried, at most MAX_GRIPS (a grip whose grasp candidate id another variant's grip already
holds is passed over). The deformable hand simulation runs per window, the holding hand over the hold and the closing hand over
each stroke, and the windows are composed into the final motion.
"""
import json
from pathlib import Path

from . import (bottle_compose, bottle_episode_stages, bottle_grasps, bottle_hands, bottle_sim, bottle_spec, circle_wrap, region_sq_fitting,
               step_options)

NAME = 'bimanual_open'

HOLD_GRASP = 'large_diameter'      # the holding hand's template: a wrap of the bottle body
CLOSURE_GRASP = 'power_tripod'     # the closing hand's template
MAX_GRIPS = 3                      # closure grips tried, in rank order
WRAP_SEATS = ('kept', 'palm', 'phalanx')   # the wrap round's folders: one kept closure per pair, then each seat's closures
# grasp optimization of the closure grips on the closure episode at its start state: placements seeded by farthest points
# without the stance coupling, other parts judged on the field, no contact-patch task term, the hand not held as one rigid
# group, the part cropped around the placement's midpoint
CLOSURE_FIT = dict(placement='plain', gate='field', closed_plan=False, contact_patch_weight=0.0, rigid_group=False,
                   seat_crop='midpoint')
# body motion generation of the opening: the default-plan body options, the trunk kept by the holding hand's choice
BODY = dict(step_options.BODY, select_hold_trunk='on')


class Failed(Exception):
    """A step of the plan made no result: the plan ends with a failed record."""

    def __init__(self, step, reason):
        super().__init__(step, reason)
        self.step, self.reason = step, reason


def _ok(step, res):
    if res.get('status', 'ok') not in ('ok', 'exists'):
        raise Failed(step, res.get('reason') or res.get('info') or res.get('status'))
    return res


def wrap_round(episode_dir, name, side, support_z, device):
    """One wrap round of the holding hand on the bottle body (support_z: the support below the bottle as an obstacle, or None),
    and its round with the pushed signed distance when none of its wraps is valid. -> (the round's folders [(kind, round, seat,
    folder)], its record)."""
    E = Path(episode_dir)
    dirs = {seat: E / 'stage3' / f'grasp_joint_optimization_round_{name}_{seat}' for seat in WRAP_SEATS}
    res = circle_wrap.default_round(E, HOLD_GRASP, side, out_dirs=dirs, device=device, support_z=support_z)
    rec = dict(status=res.get('status'), valid=bottle_grasps.wrap_valid(list(dirs.values()))['valid'])
    rounds = [('default', name, seat, dirs[seat]) for seat in WRAP_SEATS]
    if rec['valid'] == 0:
        push = E / 'stage3' / f'grasp_joint_optimization_round_{name}_push'
        res = circle_wrap.push_round(E, HOLD_GRASP, side, out_dir=push, device=device, support_z=support_z)
        rec.update(push_status=res.get('status'), push_valid=bottle_grasps.wrap_valid([push])['valid'])
        rounds.append(('push', name, 'push', push))
    return rounds, rec


def closure_fit(cctx, side):
    """Grasp optimization of the closure template on the closure episode. -> the rounds bottle_grasps reads [(round, variant,
    folder, evaluation)], one per optimization variant."""
    fit = _ok('fit', cctx.step('fit', pairs=[(CLOSURE_GRASP, side)], **CLOSURE_FIT))
    return [(fit['round'], v, Path(d), fit['evaluation']) for v, d in fit['folders'].items()]


def closure_grips(rounds):
    """The closing hand's grips ranked over the closure fit's variants (bottle_grasps.cap_selection) -> dict(rule, ranked [grip
    with its fit folder])."""
    folders = {v: d for _r, v, d, _e in rounds}
    caps = bottle_grasps.cap_selection(rounds)
    return dict(rule=caps['rule'], ranked=[dict(c, fit=str(folders[c['variant']] / c['cid'])) for c in caps['ranked']])


def prepare_grasp(ctx, choice, grasp, side):
    """A selected grasp's deformable hand inputs, its entry in the episode's grasp candidates, its stance plan and its hand path
    (the verified grasp carried by the part's motion). -> dict(cid, stance_dir, hand_path, stance_json)."""
    cid = choice['cid']
    fem = _ok('export', ctx.step('export', fit=choice['fit'], grasp=grasp, side=side, source=choice['round'],
                                 variant=choice['variant'], cid=cid))
    ctx.step('publish', cid=cid, round=choice['round'], variant=choice['variant'], fem_inputs=fem['fem_inputs'])
    st = _ok('stance', ctx.step('stance', cid=cid))
    stance_dir = ctx.step('stub', cid=cid, variant='nok2_comfort', stance_json=st['stance_json'])['stance_dir']
    path = _ok('hand_path', bottle_hands.grasp_path(ctx.episode_dir, cid, st['stance_json'],
                                                    ctx.candidate_outputs(cid) / ctx.layout.name('hand_path')))
    return dict(cid=cid, stance_dir=stance_dir, hand_path=path['path'], stance_json=st['stance_json'])


def run(ctx, node):
    """The plan for one episode of a bottle opening -> the plan record (the wraps and grips, the seeds, the final run, the checks;
    the closure episode: a partner record naming the pick episode, whose run makes the motion of both)."""
    ep = Path(ctx.episode_dir)
    bt = json.loads((ep / 'scenario.json').read_text(encoding='utf-8'))['bottle_task']
    if bt['task'] != 'pick':
        return dict(plan=NAME, status='partner', partner_episode=bt['partner_episode'])
    close = ep.parent / bt['partner_episode']
    record = dict(plan=NAME, status='ok', closure_episode=close.name, checks={})
    try:
        return _run(ctx, ctx.derive(episode_dir=close), node, record)
    except Failed as e:
        return dict(record, status='failed', step=e.step, reason=e.reason)


def _run(ctx, cctx, node, record):
    from fulldexart.scene.config import stance_atlas_path
    pick, close = Path(ctx.episode_dir), Path(cctx.episode_dir)
    hold_side, close_side = node['holding_hand'], node['closure_hand']
    checks = record['checks']
    work = pick / 'stage3' / NAME
    # the holding wrap is seeded from the bottle body's superquadrics
    sc = json.loads((pick / 'scenario.json').read_text(encoding='utf-8'))
    missing = region_sq_fitting.missing_decomposition(sc['object_class'], sc['asset_source'], sc['model_id'], int(sc['actuated_pid']))
    if missing:
        raise Failed('wrap', missing)
    for E in (pick, close):
        bottle_episode_stages.prepare(E, ctx.device, ctx.cfg.runtime.at_once)
    cap_rounds = closure_fit(cctx, close_side)
    rounds, rec = wrap_round(pick, 'wrap', hold_side, None, ctx.device)
    runs = dict(wrap=rec)
    fields = bottle_spec.asset_fields(pick, close, work / 'asset_fields.json')
    # a record of the grasp synthesis before the motion: both episodes' stage outputs, a valid wrap, a passing closure grip
    passing = bottle_grasps.cap_passing(cap_rounds)['passing']
    checks['ready'] = bottle_grasps.ready({E.name: bottle_grasps.episode_ready(E, stance_atlas_path(E)) for E in (pick, close)},
                                          dict(valid=rec['valid'] + rec.get('push_valid', 0)), dict(passing=passing), fields)
    hold = bottle_grasps.hold_selection(rounds, fields['support_top_z'], hold_side)
    if not hold['support_clear']:
        more, runs['wrap_support'] = wrap_round(pick, 'wrap_support', hold_side, fields['support_top_z'], ctx.device)
        rounds += more
        hold = bottle_grasps.hold_selection(rounds, fields['support_top_z'], hold_side)
    checks['hold'] = dict({k: hold[k] for k in ('rule', 'passes', 'support_clear', 'support_top_z')}, rounds=runs)
    grips = closure_grips(cap_rounds)
    checks['closure'] = dict(rule=grips['rule'], passing=passing, ranked=grips['ranked'])
    if hold['choice'] is None:
        raise Failed('hold', 'no valid wrap of the bottle body')
    if not grips['ranked']:
        raise Failed('fit', 'grasp optimization made no closure grip')
    h = prepare_grasp(ctx, hold['choice'], HOLD_GRASP, hold_side)
    p0 = _ok('plan_pass', ctx.step('plan_pass', stance_dir=h['stance_dir'], hand_path=h['hand_path'], run='p0'))['run_dir']
    seeds = dict(stroke_phase=step_options.stroke_phase_seed(close.name), behaviour=step_options.behaviour_seed(close.name, 'bottle'))
    tried, body, grip, held = [], None, None, {}
    for k, cap in enumerate(grips['ranked']):
        if sum(t['status'] != 'skipped' for t in tried) == MAX_GRIPS:
            break
        # a grasp candidate id holds one optimized grasp's outputs: the same placement optimized in another variant is passed over
        fit_of = (cap['round'], cap['variant'])
        if held.setdefault(cap['cid'], fit_of) != fit_of:
            tried.append(dict(grip=k, cid=cap['cid'], variant=cap['variant'], status='skipped', info='held by another variant'))
            continue
        c = prepare_grasp(cctx, cap, CLOSURE_GRASP, close_side)
        spec = work / f'spec_grip{k}.json'
        bottle_spec.episode_spec(fields, c['stance_dir'], c['hand_path'], seeds['stroke_phase'], seeds['behaviour'], spec)
        res = ctx.derive(suffix=f'_grip{k}').step('body_pass', stance_dir=h['stance_dir'], hand_path=h['hand_path'], grasp_keyframe_from=p0,
                                                  run='a', bimanual_spec=spec, **BODY)
        tried.append(dict(grip=k, cid=cap['cid'], variant=cap['variant'], status=res['status'], info=res.get('info')))
        if res['status'] == 'ok':
            body, grip = res, dict(c, index=k)
            break
        if res['status'] != 'cap_aside_infeasible':
            # the closing arm's drop to its rest could not be planned, or the pass failed otherwise: the plan stops
            record['grips'] = tried
            raise Failed('body_pass', res.get('info') or res['status'])
    record['grips'] = tried
    if body is None:
        n = sum(t['status'] != 'skipped' for t in tried)
        raise Failed('body_pass', f'no_cap_grip: none of the {n} tried closure grips has a drop to rest')
    body_run = Path(body['run_dir'])
    out = ctx.candidate_outputs(h['cid'])
    inputs, sim_root = out / ctx.layout.simulation_inputs(''), out / ctx.layout.name('hand_simulation')
    b = _ok('bundles', bottle_hands.bundles(body_run, inputs, close_hand_path=grip['hand_path']))
    for name, d in b['bundles'].items():
        if name.startswith('stroke'):
            _ok('fixed_grid', bottle_hands.fixed_grid(d, close))
    _ok('support_grid', bottle_hands.support_grid(b['bundles']['hold'], body_run))
    sim = bottle_sim.simulate(inputs, sim_root)
    record['simulation'] = dict(status=sim['status'], sim_root=str(sim_root), missing=sim.get('missing'), handoff=sim.get('handoff'))
    if sim['status'] != 'ok':
        raise Failed('simulate', f"windows not simulated: {sim.get('missing')}")
    final = _ok('compose', bottle_compose.compose(body_run, sim_root, Path(h['stance_dir']) / ctx.layout.run('')))
    return dict(record, hold=hold['choice'], grip=dict(grips['ranked'][grip['index']], index=grip['index']), seeds=seeds,
                body_run=str(body_run), final_run=final['out_dir'], verdict=dict(passes=True, why=[]))
