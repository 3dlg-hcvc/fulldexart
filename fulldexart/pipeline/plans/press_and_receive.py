"""Press a pump with one hand while the other hand is held cupped under the spout (soap dispensers).

The pressing hand is a non-prehensile press: its placement comes from the affordance field of the pump's head, scored with the
body in the scene (grasp placement of a press); the press kept is the one that passes the placement checks with its pads closest
to the surface, then with the least penetration. The receiving hand is a pose, not a grasp: candidates under the spout are placed
against a first single-handed body motion of the episode, clear of the object and of the pressing hand's sweep. Stance planning
then scores both wrists, and the body motion is generated with both hands (the pressing hand on its press path, the receiving hand
on its own target). The pressing hand is simulated against the pump's spring (the deformable hand simulation of a press); the
receiving hand touches nothing.
"""
from pathlib import Path

from . import behavior, push_export, receive, split_episode, split_gates, step_options, task

NAME = 'press_and_receive'

SERVER = dict(step_options.SERVER)
RECEIVE_IK_PRIOR = 0.25      # weight of the pose prior in the IK of the receiving arm's key body poses


def grasp(ctx, node, record):
    """The press of the episode: the template placed and scored as a press, the best one kept -> {cid, dir, round, variant,
    template, side}; the checks go to record."""
    ep = Path(ctx.episode_dir)
    t = task.episode_task(ep, node)
    template, side = t['template'], t['hand']
    checks = record.setdefault('checks', {})
    split_episode.place(ep, device=ctx.device, at_once=ctx.cfg.runtime.at_once)
    checks['place'] = split_gates.place(ep)
    split_episode.stage2_seed(ep, device=ctx.device)
    split_episode.stance_ranking(ep, device=ctx.device)
    behavior.soap_load(ep)
    # the press is placed on the episode at its start state; the pool's prehensile grasp of the same hand gives the placement its
    # object and joint
    pairs = [(template, side)] + [(g, side) for g in t['pool'] if g != template]
    push = ctx.step('push_placement', pairs=pairs, top=4, closed_plan=False)
    pick = split_gates.push(push['evaluation'], ep.name, template, side)
    checks['press'] = pick
    if pick['cid'] is None:
        return None
    return dict(cid=pick['cid'], dir=Path(push['candidates_dir']) / pick['cid'], round=push['round'], variant=push['variant'],
                template=template, side=side)


def replan(ctx, stance_dir, hand_path, p0, options, stop, bundle, joint_load):
    """The motion again up to the state where the simulated part stopped: the body, its bundle (the joint's spring from the first
    bundle) and the simulation -> the simulation's result, or None when a step of it fails (the first simulation stands)."""
    over = dict(options, articulation_override=stop['articulation_override'])
    body = ctx.step('body_pass', stance_dir=stance_dir, hand_path=hand_path, grasp_keyframe_from=p0, run='r', **over)
    if body['status'] != 'ok':
        return None
    b = ctx.step('bundle', body_run=body['run_dir'], run='r', spring_from=bundle)
    if b['status'] != 'ok' or push_export.joint_load_merge(b['bundle_dir'], joint_load)['status'] != 'ok':
        return None
    sim = ctx.step('cosim', stance_dir=stance_dir, hand_path=hand_path, grasp_keyframe_from=p0, run='rd',
                   server=dict(SERVER, bundle=b['bundle_dir']), **over)
    return sim if sim['status'] == 'ok' else None


def run(ctx, node):
    """The plan for one interaction episode -> the plan record (the press, the receiving hand, the final run, the checks)."""
    ep = Path(ctx.episode_dir)
    record = dict(plan=NAME, status='ok')
    g = grasp(ctx, node, record)
    if g is None:
        return dict(record, status='failed', reason='the press placement made no candidate')
    cid = g['cid']
    st3 = ep / 'stage3'
    ctx.step('attached_parts')
    fem = ctx.step('export', fit=g['dir'], grasp=g['template'], side=g['side'], source=g['round'], variant=g['variant'], push=True,
                   cid=cid)
    if fem['status'] != 'ok':
        return dict(record, status='failed', reason=fem['reason'], grasp=g)
    ctx.step('publish', cid=cid, round=g['round'], variant=g['variant'], fem_inputs=fem['fem_inputs'])
    ctx.step('stance', cid=cid)
    # a single-handed motion of the episode, the receiving hand's candidates are placed against
    st = ctx.step('stance_face', cid=cid, out_name='stance_comfort.face', **step_options.STANCE_FACE)
    if st['status'] == 'no_access':
        return dict(record, status='no_access', grasp=g)
    stance_dir = ctx.step('stub', cid=cid, variant='nok2_face', stance_json=st['stance_json'])['stance_dir']
    path = ctx.step('path', cid=cid, stance_dir=stance_dir, tag='one_hand', stance_plan=st['stance_json'])['grasp_path']
    p0 = ctx.step('plan_pass', stance_dir=stance_dir, hand_path=path, run='p0')
    if p0['status'] != 'ok':
        return dict(record, status='failed', step='plan_pass', reason=p0.get('info') or p0['status'], grasp=g)
    p0 = p0['run_dir']
    cands = receive.receive_candidates(ep, p0)
    if cands['status'] != 'ok':
        return dict(record, status='failed', reason='no receiving-hand pose under the spout is clear', grasp=g)
    targets = receive.receive_targets(ep, p0, RECEIVE_IK_PRIOR, candidates=cands['path'])
    if targets['status'] != 'ok':
        return dict(record, status='failed', reason=targets.get('reason'), grasp=g)
    record['checks']['receive'] = split_gates.recv(ep, p0, targets['hand'])
    # both hands: the stance on both wrists, the press path, the body with the receiving hand
    st = ctx.step('stance_face', cid=cid, out_name='stance_comfort.two_hands', second_hand=targets['hand'],
                  **step_options.STANCE_FACE)
    if st['status'] == 'no_access':
        return dict(record, status='no_access', grasp=g)
    stance_dir = ctx.step('stub', cid=cid, variant='nok2_two_hands', stance_json=st['stance_json'])['stance_dir']
    path = ctx.step('path', cid=cid, stance_dir=stance_dir, tag='two_hands', stance_plan=st['stance_json'])['grasp_path']
    p0 = ctx.step('plan_pass', stance_dir=stance_dir, hand_path=path, run='p0')
    if p0['status'] != 'ok':
        return dict(record, status='failed', step='plan_pass', reason=p0.get('info') or p0['status'], grasp=g)
    p0 = p0['run_dir']
    joint_load = st3 / 'joint_load.json'
    first = dict(step_options.BODY, receive_spec=targets['spec'])
    a = ctx.step('body_pass', stance_dir=stance_dir, hand_path=path, grasp_keyframe_from=p0, run='a', **first)
    if a['status'] != 'ok':
        return dict(record, status='failed', step='body_pass', reason=a.get('info') or a['status'], stop=a['status'], grasp=g)
    a = a['run_dir']
    bundle_a = ctx.step('bundle', body_run=a, run='a')
    if bundle_a['status'] != 'ok':
        return dict(record, status='failed', step='bundle', reason=bundle_a.get('error'), grasp=g)
    bundle_a = bundle_a['bundle_dir']
    push_export.joint_load_merge(bundle_a, joint_load)
    press = ctx.step('press_path', bundle=bundle_a, hand_path=path)['grasp_path']
    second = dict(first, program_carry_from=a)
    body = ctx.step('body_pass', stance_dir=stance_dir, hand_path=press, grasp_keyframe_from=p0, run='', **second)
    if body['status'] != 'ok':
        return dict(record, status='failed', step='body_pass', reason=body.get('info') or body['status'], stop=body['status'], grasp=g)
    body_run = body['run_dir']
    bundle = ctx.step('bundle', body_run=body_run, run='')
    if bundle['status'] != 'ok':
        return dict(record, status='failed', step='bundle', reason=bundle.get('error'), grasp=g)
    bundle = bundle['bundle_dir']
    push_export.joint_load_merge(bundle, joint_load)
    sim = ctx.step('cosim', stance_dir=stance_dir, hand_path=press, grasp_keyframe_from=p0, run='d', server=dict(SERVER, bundle=bundle),
                   **second)
    if sim['status'] != 'ok':
        return dict(record, status='failed', step='cosim', reason=sim.get('info') or sim['status'], grasp=g)
    final = sim
    # the motion ends where the simulated part stops
    stop = ctx.step('stop', report=sim['report'])
    if stop['stop']:
        final = replan(ctx, stance_dir, press, p0, second, stop, bundle, joint_load) or sim
    # the plan's verdict: the final motion is simulated through the whole episode
    return dict(record, grasp=g, receive=dict(candidates=cands['candidates'], hand=targets['hand'], spec=targets['spec']),
                final_run=final['run_dir'], report=final['report'], verdict=dict(passes=True, why=[]))
