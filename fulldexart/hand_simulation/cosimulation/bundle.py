"""The simulation bundle of an interaction (written by fulldexart.hand_simulation.bundle_inputs).

load_call reads a bundle folder: the body's palm, hand and part over time, the grasp placement (seat.json), the part's signed
distance grid and the fit of the hand to the grasp. Frames are at 30 fps. check_inputs makes a missing input an error.
"""

import json
from pathlib import Path

import numpy as np

FPS = 30.0


def resolve(path, bundle_dir):
    """A file named in seat.json: the path as written when it exists, else the file of that name in the bundle folder."""
    p = Path(path)
    if p.exists():
        return p
    q = Path(bundle_dir) / p.name
    if q.exists():
        return q
    raise FileNotFoundError(f'{path} does not exist (nor {q})')


def root_track(b, root='auto'):
    """The body's hand root per frame (F, 4, 4) and its name: the rigidly moving palm skin (palm_T_world) when the
    bundle has it, else the wrist joint (wrist_T_world). The simulation uses its motion relative to the contact's first frame."""
    if root in ('auto', 'palm') and 'palm_T_world' in b:
        return (np.asarray(b['palm_T_world'], float), 'palm_T_world')
    if root == 'palm':
        raise KeyError('the bundle has no palm_T_world')
    return (np.asarray(b['wrist_T_world'], float), 'wrist_T_world')


# the fields of the fixed parts around the hand: the entry of seat.json that says the bundle has one, and its file
FIXED_FIELDS = {'grid_fixed_stats': 'grid_fixed.npz', 'grid_fixed_plan_stats': 'grid_fixed_plan.npz'}


def check_inputs(call, coupled=True, wrist_range=True, part_free=True, release_reach=True, approach_start=None):
    """Raises FileNotFoundError, naming the file and what it is for, when an input the simulation reads is missing.

    What seat.json names must exist. A bundle that does without an input has no entry for it: without hand_path_used_for_body the
    grasp is not rolled, without body_run the joint's range is the motion's own travel, without the statistics of a fixed field
    the hand moves as if only the grasped part were there. coupled, wrist_range, part_free, release_reach and approach_start are
    the simulation's options that decide what else is read."""
    d, seat = Path(call['dir']), call['seat']

    def need(path, what):
        if not Path(path).exists():
            raise FileNotFoundError(f'{what}: {path} does not exist (simulation inputs {d})')

    if seat.get('hand_path_used_for_body'):
        try:
            resolve(seat['hand_path_used_for_body'], d)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f'the hand path (seat.json, hand_path_used_for_body): {exc}') from None
    run = seat.get('body_run')
    if run:
        need(run, 'the body motion (seat.json, body_run)')
        if part_free and '/stage3/' in str(run):
            E = Path(str(run).split('/stage3/')[0])
            for f in ('stage3/articulation_state.json', 'input_state.json'):
                need(E / f, "the joint's range (from the episode of seat.json's body_run)")
    if release_reach:
        if not run:
            raise FileNotFoundError(f"release_reach needs the body motion, and {d / 'seat.json'} has no body_run")
        need(Path(run) / 'manipulation_motion_full.npz', 'the body motion (seat.json, body_run), for release_reach')
    if wrist_range and 'palm_T_world' in call['b']:
        need(d / 'wrist_extra.npz', 'the wrist range of the arm model (arm_wrist_range)')
    need(d / 'part_model.json', 'the part model')
    if not coupled or json.loads((d / 'part_model.json').read_text(encoding='utf-8')).get('joint') == 'path':
        need(d / 'tau_req_world.npz', 'the load of a part that follows its given motion')
    for entry, f in FIXED_FIELDS.items():
        if seat.get(entry):
            need(d / f, f'the field of the fixed parts (seat.json, {entry})')
    if approach_start:
        need(approach_start, 'the hand state the approach starts from (approach_start)')


def joint_range(seat):
    """The range of the part's joint in the episode of the body motion (input_state.json): (lo, hi, source), or None for a joint
    without a range or a bundle without a body motion."""
    run = str(seat.get('body_run') or '')
    if '/stage3/' not in run:
        return None
    E = Path(run.split('/stage3/')[0])
    joint = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8')).get('bound_joint_id')
    target = json.loads((E / 'input_state.json').read_text(encoding='utf-8'))['scene']['objects'].get('target') or {}
    j = (target.get('joints') or {}).get(joint) or {}
    lo, hi = j.get('range_min'), j.get('range_max')
    if lo is None or hi is None or float(hi) <= float(lo):
        return None
    return float(lo), float(hi), f'input_state joint {joint}'


def load_call(bundle_dir):
    """A bundle folder as the stepper takes it: the body's palm, hand and part per frame (b), the grasp placement (seat),
    the placement grid and fit (grid, fem), the pins, the opposing finger groups and the far field of the whole part."""
    d = Path(bundle_dir)
    seat = json.loads((d / 'seat.json').read_text(encoding='utf-8'))
    b = dict(np.load(d / 'bundle.npz', allow_pickle=True))
    grid = dict(np.load(resolve(seat['grid'], d), allow_pickle=False))
    fem = dict(np.load(resolve(seat['fem_inputs'], d), allow_pickle=True))
    grid_far = dict(np.load(resolve(seat['grid_far'], d), allow_pickle=False)) if seat.get('grid_far') else None
    hold = None
    if seat.get('hold'):
        hold = dict(seat['hold'], field=dict(np.load(resolve(seat['hold']['grid'], d), allow_pickle=False)))
    return dict(
        dir=d,
        seat=seat,
        b=b,
        grid=grid,
        grid_far=grid_far,
        hold=hold,
        fem=fem,
        is_rhand=bool(seat.get('is_rhand', seat.get('side') == 'right')),
        pins={g: [int(i) for i in v] for g, v in seat['pins'].items()},
        opposing=[list(x) for x in seat.get('opposing') or []],
    )
