"""Pick a tool up, actuate its part with the holding hand and put it down (spray bottles: pull the trigger; aerosol cans: press the
nozzle).

One grasp spans two parts: the holding digits hold the base, the drive digit moves the actuated part's joint. Grasp synthesis runs
as this plan needs it: the template is placed on the asset alone and checked over the part's whole travel, the episode's grasp is
optimized from that placement on a copy of the episode whose grasped part is the base's band under the holding digits, and the drive
digit is then bent onto the actuated part (a lever's pad where the face is thick enough under the pad's sink; a round can is turned
about its axis so that the wrist is on the person's side). The whole object is carried along a path: lift, the use pose, the strokes
drawn for this episode, the put-down. One body motion is generated on that path, and the deformable hand is simulated in the held
object's frame, the part's joint driven by the drive digit against its load. The held object then rides the simulated hand.
"""
from pathlib import Path

from . import behavior, hold_grasp, hold_motion, split_episode, split_gates, step_options, task, trigger_drive

NAME = 'pick_and_actuate'

# body motion generation on the carry path: the key poses from the program, the pelvis within the manipulation budget, the
# stroke timing as drawn; the whole object moves, so no part of it is fixed scene geometry
BODY = dict(step_options.BODY, grasp_keyframe='program', manip_pelvis='budget', manip_timing='authored', whole_carry=True)
# the body's hand releases 26 frames ahead of the simulated hand
CLIENT = dict(release_ahead_frames=26)
# the held-frame simulation: the hand releases over 24 frames, rigid fingertips, no press-following law, no finger relaxation
SERVER = dict(step_options.SERVER, compliant=False, release_frames=24, press=False, release_relax_deg=0.0)
FIXED_GRID = dict(plan_frames=0)


def settings(ctx, category):
    """This plan's settings for the episode's object category (configs/pipeline/plans.yaml)."""
    s = ctx.cfg.plans[NAME]
    return dict(carry_room_pitch_m=float(s.carry_room_pitch_m[category]), release_room=dict(s.release_room.get(category) or {}),
                carry_seed=s.carry_seed)


def turned_name(cid):
    """The candidate id of a grasp turned about the object's axis: the roll field marks the turn (not its angle)."""
    return cid.rsplit('_roll', 1)[0] + '_roll+180'


def grasp(ctx, node, record):
    """Grasp synthesis of the episode -> the grasp candidate {cid, dir, round, variant, template, side, category}, or None when
    the optimization made no grasp; the checks go to record (each a verdict with its values; none ends the plan)."""
    ep = Path(ctx.episode_dir)
    t = task.episode_task(ep, node)
    template, side = t['template'], t['hand']
    lever = t['joint']['type'] == 'revolute'
    work = ep / 'stage3' / NAME
    checks = record.setdefault('checks', {})
    rev = hold_grasp.review(template, (t['category'], t['source'], t['model']), work / 'review')
    checks['review'] = split_gates.review(rev['json'])
    split_episode.place(ep, device=ctx.device, at_once=ctx.cfg.runtime.at_once)
    checks['place'] = split_gates.place(ep)
    split_episode.stage2_seed(ep, device=ctx.device)
    split_episode.stance_ranking(ep, device=ctx.device)
    behavior.hold_spec(ep, template, step_options.behaviour_seed(ep.name, template), step_options.STROKES)
    twin = hold_grasp.hold_twin(ep, template)['twin']
    seats = hold_grasp.drive_seat(twin, template, rev['npz'], work / 'seats.json')['seats']
    # grasp optimization from the given placement: the band and the rest of the base one rigid group, no closed-state plan, no
    # contact-patch term, the part cropped around the placement's midpoint, other parts judged on the field
    fit = ctx.step('fit', episode=twin, pairs=[(template, side)], seats=seats, closed_plan=False, rigid_group=True,
                   contact_patch_weight=0.0, seat_crop='midpoint', gate='field')
    checks['fit'] = dict(status=fit['status'], reason=fit.get('reason'))
    if fit['status'] != 'ok':
        return None
    placed = Path(fit['fits'][(template, side)])
    # the drive digit bent onto the actuated part: the episode's candidate, under the optimized candidate's name
    out = ep / 'stage3' / placed.parent.name / placed.name
    drive = (trigger_drive.lever_drive if lever else hold_grasp.press_drive)(ep, placed, out)
    checks['drive'] = split_gates.drive(drive['fit'])
    final = Path(drive['fit'])
    if not lever:
        turn = hold_grasp.turn(ep, final, final.with_name(turned_name(final.name)))
        checks['turn'] = dict(turn, fit=str(turn['fit']))
        final = Path(turn['fit'])
    checks['seat'] = split_gates.seat(ep, final)
    return dict(cid=final.name, dir=final, round=fit['round'], variant=fit['variant'], template=template, side=side,
                category=t['category'])


def run(ctx, node):
    """The plan for one interaction episode -> the plan record (the grasp candidate, the carry seed, the final run, the checks)."""
    ep = Path(ctx.episode_dir)
    record = dict(plan=NAME, status='ok')
    try:
        g = grasp(ctx, node, record)
    except hold_motion.HoldFailed as e:          # the asset has no lever under the pad, or the placement holds a moving part
        return dict(record, status='failed', step='grasp', reason=str(e))
    if g is None:
        return dict(record, status='failed', reason='grasp optimization made no grasp')
    cid = g['cid']
    s = settings(ctx, g['category'])
    work = ep / 'stage3' / NAME
    ctx.step('attached_parts')
    try:
        fem = hold_motion.export_hold(work / 'export', ep, cid, g['dir'], device=ctx.device)
    except hold_motion.HoldFailed as e:
        return dict(record, status='failed', step='export', reason=str(e), grasp=g)
    ctx.step('publish', cid=cid, round=g['round'], variant=g['variant'], fem_inputs=fem['dir'])
    ctx.step('stance', cid=cid)
    st = ctx.step('stance_face', cid=cid, out_name='stance_comfort.face', **step_options.STANCE_FACE)
    if st['status'] == 'no_access':
        return dict(record, status='no_access', grasp=g)
    stance_dir = ctx.step('stub', cid=cid, variant='nok2_face', stance_json=st['stance_json'])['stance_dir']
    paths = ep / 'stage3' / 'continuous_grasp' / cid
    base = hold_motion.hold_base_path(ep, cid, fem['fem_inputs'], st['stance_json'], paths / NAME)['grasp_path']
    seed = step_options.carry_seed(ep.name, cid) if s['carry_seed'] is None else int(s['carry_seed'])
    try:
        carry = hold_motion.carry(ep, cid, base, paths / f'{NAME}_carry', seed, s['carry_room_pitch_m'])
    except hold_motion.HoldFailed as e:
        return dict(record, status='failed', step='carry', reason=str(e), grasp=g, seeds=dict(carry=seed))
    body = dict(BODY, **s['release_room'], articulation_override=carry['articulation_state'], hold_upright=carry['hold_table'])
    p0 = ctx.step('plan_pass', stance_dir=stance_dir, hand_path=base, run='p0')
    if p0['status'] != 'ok':
        return dict(record, status='failed', step='plan_pass', reason=p0.get('info') or p0['status'], grasp=g)
    p0 = p0['run_dir']
    res = ctx.step('body_pass', stance_dir=stance_dir, hand_path=carry['grasp_path'], grasp_keyframe_from=p0, run='', **body)
    if res['status'] != 'ok':
        return dict(record, status='failed', step='body_pass', reason=res.get('info') or res['status'], grasp=g)
    body_run = res['run_dir']
    bundle = ctx.step('bundle', body_run=body_run, run='', **FIXED_GRID)
    if bundle['status'] != 'ok':
        return dict(record, status='failed', step='bundle', reason=bundle.get('error'), grasp=g)
    bundle = bundle['bundle_dir']
    held = hold_motion.hold_bundle(bundle, ep, carry['dir'], fem['dir'], Path(f'{bundle}_hold'))
    sim = ctx.step('cosim', stance_dir=stance_dir, hand_path=carry['grasp_path'], grasp_keyframe_from=p0, run='d',
                   server=dict(SERVER, bundle=held['bundle_dir'], hold_path=held['hold_path']), **body, **CLIENT)
    if sim['status'] != 'ok':
        return dict(record, status='failed', step='cosim', reason=sim.get('info') or sim['status'], grasp=g, seeds=dict(carry=seed))
    held_object = hold_motion.compose_hold(sim['run_dir'], held['bundle_dir'], ep)
    # the plan's verdict: the final motion is simulated through the whole episode
    return dict(record, grasp=g, seeds=dict(carry=seed), final_run=sim['run_dir'], report=sim.get('report'),
                timeline=held_object['timeline'], verdict=dict(passes=True, why=[]))
