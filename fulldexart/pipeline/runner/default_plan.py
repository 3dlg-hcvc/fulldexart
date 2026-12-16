"""The default plan: one grasp candidate of an interaction episode through stance planning, body motion generation and the
deformable hand simulation.

  inputs            the candidate's deformable hand inputs (a non-prehensile candidate: one rigid one-sided press) and its entry
                    in the episode's grasp candidates
  stance planning   the comfort map of stances; the stance plan among stances facing the object and its front (a closing: the
                    front or the open part's inner face); the stance plan run; the hand path along the part's motion
  carry             a part lifted off its joint and removed or put back is carried between its joint and a put-down spot
  plan pass         the body motion's plan pass; its samples seed the key poses of the body passes
  first body pass   its wrist gives the second hand path: the grip rolled about the handle where the wrist leaves its range (a
                    non-prehensile candidate: the press path); when the second path carries the first path's grasp, the first
                    pass is the second
  second body pass  on the second hand path, with the key poses of the first pass
  arm check         a closing (or a toilet lid or seat opening) whose prehensile body makes the arm implausible: recorded; with
                    selection.arm_check_push the plan runs again from the inputs with the episode's non-prehensile candidate
  simulation        the deformable hand simulation drives the second body pass
  part stop         the motion ends where the simulated part stops: the body pass, its simulation inputs and the simulation
                    again up to the simulated part's state there (a carried part: a dropped part fails the run)
"""
import json
from pathlib import Path

import numpy as np

from fulldexart.grasp_synthesis.selection import select
from fulldexart.pipeline.plans import step_options

NAME = 'default'
FACE_MAX_DEG = 50                           # the stance faces the object within this angle
ARM_CHECK_OPENINGS = {'toilet': ('open_lid', 'open_seat')}   # openings that also take the arm check (category: tasks)


class StepFailed(Exception):
    def __init__(self, step, res):
        super().__init__(f"{step}: {res.get('status')} {res.get('reason') or res.get('info') or ''}".strip())
        self.step, self.res = step, res


def _ok(step, res):
    if res.get('status', 'ok') != 'ok':
        raise StepFailed(step, res)
    return res


def carry_mode(episode_dir):
    """'place' / 'replace' for a part lifted off its joint (a prismatic joint followed by a free one) that the task removes or
    puts back, else 'none' (from the episode's bound program)."""
    b = json.loads((Path(episode_dir) / 'bound_program.json').read_text(encoding='utf-8'))
    nodes = b.get('nodes') or []
    free = any(n.get('kind') == 'heuristic' and n.get('heuristic') == 'part_joint_kind' and n.get('expect') == 'prismatic_free'
               for n in nodes)
    acts = {str(n.get('semantic_action') or '') for n in nodes if n.get('kind') == 'action'}
    return 'place' if free and 'remove' in acts else ('replace' if free and 'replace' in acts else 'none')


def same_grasp(path_a, path_b):
    """Do two hand paths carry the same grasp, deformation and translation (the grip does not roll)?"""
    with np.load(path_a, allow_pickle=True) as a, np.load(path_b, allow_pickle=True) as b:
        return all(np.array_equal(a[k], b[k]) for k in ('G', 'deformed', 'transl'))


def arm_check_task(episode_dir):
    """Closings and the openings of ARM_CHECK_OPENINGS take the arm check (episode_identity.json)."""
    ident = json.loads((Path(episode_dir) / 'episode_identity.json').read_text(encoding='utf-8'))
    task = str(ident.get('interaction_short') or '')
    return 'close' in task or task in ARM_CHECK_OPENINGS.get(str(ident.get('category') or ''), ())


def dropped_frame(report):
    """The first simulated frame at which a carried part drops, or None."""
    frames = json.loads(Path(report).read_text(encoding='utf-8'))['frames']
    return next((int(f['frame']) for f in frames if f.get('lid_dropped')), None)


def run(ctx, candidate, check_arm=True, server=None, body=None):
    """The default plan for grasp candidate `candidate` (a grasp selection record) -> the plan record: status ('ok', no_access,
    no_carry_grasp, no_carry, carry_dropped, failed), final_run and report of the simulated run, the checks. server / body:
    simulation server options and body motion options laid over the plan's own on every simulated pass."""
    rec = dict(plan=NAME, status='ok', candidate=candidate, checks={})
    try:
        return _run(ctx, candidate, check_arm, rec, dict(server or {}), dict(body or {}))
    except StepFailed as e:
        return dict(rec, status='failed', step=e.step, why=str(e))


def _run(ctx, candidate, check_arm, rec, extra_server, extra_body):
    E = Path(ctx.episode_dir)
    cid, push = candidate['candidate'], bool(candidate.get('push'))
    ctx.step('attached_parts')
    exp = _ok('export', ctx.step('export', fit=candidate['candidate_dir'], grasp=candidate['grasp'], side=candidate['side'],
                                 source=candidate['source'], variant=candidate['variant'], push=push, cid=cid))
    ctx.step('publish', cid=cid, round=candidate['source'], variant=candidate['variant'], fem_inputs=exp['fem_inputs'])
    ctx.step('stance', cid=cid)
    front_deg, part_face = select.front_limit(select.episode_kind(E, ctx.cfg.selection)[1], ctx.cfg.selection)
    st = ctx.step('stance_face', cid=cid, out_name='stance_comfort.face', face_max_deg=FACE_MAX_DEG, front_max_deg=front_deg,
                  front_part='on' if part_face else 'off', access='on')
    if st['status'] == 'no_access':
        return dict(rec, status='no_access')
    _ok('stance_face', st)
    stance_dir = ctx.step('stub', cid=cid, variant='nok2_face', stance_json=st['stance_json'])['stance_dir']
    path = ctx.step('path', cid=cid, stance_dir=stance_dir, tag='hand_path', stance_plan=st['stance_json'])['grasp_path']

    mode = carry_mode(E)
    if mode != 'none':
        c = ctx.step('carry', cid=cid, hand_path=path, seed=step_options.carry_seed(E.name, cid), reverse=mode == 'replace')
        if c['status'] == 'no_hold':
            return dict(rec, status='no_carry_grasp', carry=c)
        if c['status'] == 'refused':
            return dict(rec, status='no_carry', carry=c)
        _ok('carry', c)
        path2 = c['grasp_path']
        body = dict(articulation_override=c['articulation_state'], manip_pelvis='budget', grasp_keyframe='program')
    p0 = _ok('plan_pass', ctx.step('plan_pass', stance_dir=stance_dir, hand_path=path, run='p0'))['run_dir']

    if mode == 'none':
        first = _ok('body_pass', ctx.step('body_pass', stance_dir=stance_dir, hand_path=path, grasp_keyframe_from=p0, run='a'))['run_dir']
        b1 = _ok('bundle', ctx.step('bundle', body_run=first, run='a'))['bundle_dir']
        if push:
            path2 = _ok('press_path', ctx.step('press_path', bundle=b1, hand_path=path, out='press'))['grasp_path']
        else:
            r = ctx.step('roll', cid=cid, bundle=b1, hand_path=path, out='roll_spec', spec_only=True)
            if r['status'] == 'ok':
                r = ctx.step('roll', cid=cid, bundle=b1, hand_path=r['grasp_path'], out='roll')
            path2 = r['grasp_path'] if r['status'] == 'ok' else path
            rec['checks']['roll'] = r['status']
        body = dict(program_carry_from=first)
        if path2 != path and same_grasp(path, path2):
            second = _ok('reuse_pass', ctx.step('reuse_pass', body_run=first, run='', hand_path=path2))['run_dir']
        else:
            second = _ok('body_pass', ctx.step('body_pass', stance_dir=stance_dir, hand_path=path2, grasp_keyframe_from=p0, run='', **body))['run_dir']
    else:
        second = _ok('body_pass', ctx.step('body_pass', stance_dir=stance_dir, hand_path=path2, grasp_keyframe_from=p0, run='', **body))['run_dir']

    if check_arm and not push and arm_check_task(E):
        chk = ctx.step('arm_check', body_run=second)
        rec['checks']['arm'] = chk
        if chk['trigger'] and ctx.cfg.selection.arm_check_push:
            alt = ctx.step('select_push')
            if alt.get('candidate') is not None:
                out = run(ctx, alt['candidate'], check_arm=False, server=extra_server, body=extra_body)
                return dict(out, switched_from=dict(candidate=candidate, arm=chk))

    b2 = _ok('bundle', ctx.step('bundle', body_run=second, run=''))['bundle_dir']
    server = dict(bundle=b2, **(dict(contact_start='path') if mode == 'replace' else {}), **extra_server)
    sim = _ok('cosim', ctx.step('cosim', stance_dir=stance_dir, hand_path=path2, grasp_keyframe_from=p0, run='d', server=server,
                                **dict(body, **extra_body)))
    final = sim
    # what simulating the run again needs (the body kept): its body run, hand path, key poses, server and body options
    rec['simulation'] = dict(stance_dir=stance_dir, hand_path=path2, grasp_keyframe_from=p0, body_run=second, server=server,
                             options=dict(body, **extra_body))
    if mode != 'none':
        f = dropped_frame(sim['report'])
        if f is not None:
            return dict(rec, status='carry_dropped', dropped_frame=f, final_run=sim['run_dir'], report=sim['report'])
    else:
        # the motion ends where the simulated part stops
        stop = ctx.step('stop', report=sim['report'])
        rec['checks']['stop'] = stop.get('point')
        if stop['status'] == 'ok' and stop['stop']:
            over = dict(body, articulation_override=stop['articulation_override'])
            rr = ctx.step('body_pass', stance_dir=stance_dir, hand_path=path2, grasp_keyframe_from=p0, run='r', **over)
            b3 = ctx.step('bundle', body_run=rr['run_dir'], run='r', spring_from=b2) if rr['status'] == 'ok' else rr
            rd = ctx.step('cosim', stance_dir=stance_dir, hand_path=path2, grasp_keyframe_from=p0, run='rd',
                          server=dict(server, bundle=b3['bundle_dir']), **dict(over, **extra_body)) if b3['status'] == 'ok' else b3
            if rd['status'] == 'ok':
                final = rd
                rec['simulation'] = dict(rec['simulation'], hand_path=path2, body_run=rr['run_dir'], options=dict(over, **extra_body),
                                         server=dict(server, bundle=b3['bundle_dir']))
            rec['checks']['stopped_run'] = rd['status']
    return dict(rec, final_run=final['run_dir'], report=final['report'])
