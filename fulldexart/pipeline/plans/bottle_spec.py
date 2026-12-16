"""The bottle spec of the bimanual opening: the asset's fields, the closure grip's key poses and hand path, the plan's settings and
the episode's behaviour draw. Body motion generation reads it (bottle_episode.extend_window).

The asset fields come from the pick and closure episodes: the bottle's rest pose (asset to world, z up), the closure part and its
joint in the bottle's frame (a screw cap: rotation about the axis with its rise; a cork: travel along it), the holding and closing
sides, the parts' masses, the solver frame and the support's height. The behaviour draw (seeded per episode) sets the thread turns
of a screw cap, the first twist's share and the hold pose.
"""
import json
from pathlib import Path

import numpy as np

from fulldexart.scene.episode_object import placement_world_matrix

from . import behavior, step_options

# the plan's settings of the bottle opening (body motion generation reads them from the spec)
SETTINGS = dict(
    n_strokes=4,                    # twists of a screw cap at least (more while a twist exceeds motion.stroke_max_deg); a cork is one pull
    hold=dict(
        tilt_close_deg=10.0,        # the held bottle's top inclined toward the closing hand (deg)
        tilt_body_deg=0.0,          # the held bottle's top inclined toward the body (deg)
    ),
    motion=dict(
        twist=13,                   # frames of a twist
        twist_first=18,             # frames of the first twist
        regrasp=14,                 # frames of a re-grasp between two twists
        vary=0.15,                  # every twist's and re-grasp's length varied by up to this share (seeded)
        stroke_vary=0.15,           # the twists' sizes varied by up to this share (seeded)
        stroke_max_deg=89.0,        # no twist turns the cap further than this (deg)
        counter_share=0.55,         # the holding hand's share of every twist (a cork: of the pull)
        thread_pitch_m=0.00424,     # a cap rises this much per turn on its thread (m)
        grip_settle=6,              # frames on the closure before the first twist
        cap_lag=2,                  # the closure grasp this many frames after the bottle reaches the hold
        carry_peak_mps=0.87,        # peak speed of the bottle's carry from its support to the hold (m/s)
        carry_peak_dps=129.0,       # peak turning speed of that carry (deg/s)
        hold_turn_max_deg=47.0,     # the bottle's turn from its support to the hold beyond this costs a tenth of a point per degree
        hold_every=4,               # the holding wrist is prompted every this many frames after the lift
        close_every=3,              # the closing wrist is prompted every this many frames
        hold_approach_frames=16,    # frames of the holding hand's approach from above the support
        hold_approach_clear_m=0.12,  # the approach starts with the wrist this far above the support (m)
        ik_prior=3.0,               # weight of the static pose prior in the two-arm IK
        look_above_deg=20.0,        # the head's axis this far above its line to the work (deg)
        cap_rest_peak_mps=1.2,      # peak speed of the closing arm's drop to its rest (m/s)
        cap_aside_hold=20,          # frames held at the end
        cap_aside_clear_m=0.0324,   # clearance margin of the hand and the closure on their way to the rest (m)
        cap_aside_room_pitch_m=0.005,  # grid pitch of the room's columns in that test (m)
    ),
)


def _facts(ep):
    """The per-episode facts the asset fields are read from."""
    sc = json.loads((ep / 'scenario.json').read_text(encoding='utf-8'))
    acc = json.loads((ep / 'accepted_iteration.json').read_text(encoding='utf-8'))
    Mo = placement_world_matrix(acc)
    art = json.loads((ep / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    frame = json.loads((ep / 'stage2/manipulation_frame.json').read_text(encoding='utf-8'))
    j = sc['bottle_task']['joint']
    return dict(object_world_matrix_zup=np.round(Mo, 6).tolist(), base_z=acc['floor_z'],
                joint=dict(asset_type=j.get('asset_type'), axis_asset=j['axis'], origin_asset=j['origin'], range=[j['range_min'], j['range_max']],
                           trans_range=[j.get('trans_range_min'), j.get('trans_range_max')]),
                affected=art['affected_pids'], solver_frame=dict(room_centroid_bl=frame['room_centroid_bl'], floor_z_bl=frame['floor_z_bl']),
                hand=sc['hand_dominant'], masses=sc['bottle_task']['masses_kg'])


def asset_fields(pick_dir, close_dir, out_json):
    """The bottle's asset fields from its pick episode and its closure episode (unscrew or uncork); the bottle frame is the asset
    frame (y up), the joint's axis and origin are asset-local. Writes out_json. -> the fields."""
    pick_dir, close_dir = Path(pick_dir), Path(close_dir)
    fp, fc = _facts(pick_dir), _facts(close_dir)
    Tw = np.asarray(fp['object_world_matrix_zup'], np.float64)               # asset (y up) -> world (z up)
    art = json.loads((close_dir / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    jt = fc['joint']
    if art.get('joint_type') == 'screw' or jt.get('asset_type') == 'screw':
        sc = art.get('screw') or {}
        axis_a = np.asarray(sc.get('axis_local_yup', jt['axis_asset']), np.float64)
        point_a = np.asarray(sc.get('origin_local_yup', jt['origin_asset']), np.float64)
        angle = float((sc.get('rotation_range') or jt['range'])[1])
        lift = float((sc.get('translation_range') or jt['trans_range'])[1])
        kind = 'screw'
    else:
        axis_a = np.asarray(jt['axis_asset'], np.float64); point_a = np.asarray(jt['origin_asset'], np.float64)
        angle, lift, kind = 0., float(jt['range'][1]), 'pull'
    hand = fp.get('hand', 'left')
    fields = dict(pick_ep=pick_dir.name, close_ep=close_dir.name, body_rest_world=Tw.tolist(), close_pid=int(art['actuated_pid']),
                  body_pids=sorted(set([1] + [int(p) for p in (fp['affected'] or [])])), axis_body=axis_a.tolist(), axis_point_body=point_a.tolist(),
                  kind=kind, angle=angle, lift=lift, hold_side=hand, close_side=('right' if hand == 'left' else 'left'),
                  masses=dict(fp.get('masses') or {}), solver_frame=fp.get('solver_frame'), support_top_z=round(float(fp['base_z']), 4))
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(fields, indent=1), encoding='utf-8')
    return fields


def episode_spec(fields, close_stance_dir, close_hand_path, seed, behaviour_seed, out_json):
    """The bottle spec for one closure grip. fields: asset_fields' result; close_stance_dir: the closure grip's key-pose run; close_hand_path:
    its grasp path; seed: the twists' variation (step_options.stroke_phase_seed of the closure episode); behaviour_seed: the
    behaviour draw (step_options.behaviour_seed of the closure episode and 'bottle'), over step_options.BOTTLE's ranges.
    Writes out_json. -> the spec."""
    s = dict(fields, close_stance_dir=str(close_stance_dir), close_hand_path=str(close_hand_path), n_strokes=int(SETTINGS['n_strokes']), seed=int(seed),
             hold=dict(SETTINGS['hold'], work_frac=None), motion=dict(SETTINGS['motion']))
    s = behavior.bottle(s, int(behaviour_seed), step_options.BOTTLE)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(s, indent=1), encoding='utf-8')
    return s
