"""Per-episode behaviour of the held-tool plans: a seeded draw of the strokes (how many pulls or presses, their timing) and of the bottle's
motion, and the hold specification with the joint's load.

Every draw comes from one generator seeded by the caller (one seed per episode and grasp), so the same row draws the same behaviour and two
rows differ; the draw is recorded with its seed and ranges in the specification it changes. The loads: a trigger 0.8 N m at full pull
(18-21 N at 40 mm from the pivot, US 8,322,630 / 8,322,631), half at rest (a return spring's preload); an aerosol stem 10 N (EP 2953867 A1),
half at rest; a soap pump 15 N at full stroke, half at rest. The held mass is the base's convex hull full of water (an upper bound).
"""
import json
from pathlib import Path

import numpy as np
import trimesh

from fulldexart.representation.templates import read_template

STROKE_FIELDS = ('press_s', 'dwell_s', 'return_s', 'gap_s')


def _u(rng, lo, hi, nd=2):
    return round(float(rng.uniform(lo, hi)), nd)


def stroke(kind, seed, ranges):
    """The strokes of one use: kind 'revolute' (trigger pulls) or 'prismatic' (presses); ranges = {revolute: ..., prismatic: ...} of
    dict(counts, p, press_s, dwell_s, return_s, gap_s) (the plan's settings). The gap is 0 for a single stroke."""
    r = ranges[kind]
    rng = np.random.default_rng(seed)
    n = int(rng.choice(list(r['counts']), p=list(r['p'])))
    s = dict(n=n, press_s=_u(rng, *r['press_s']), dwell_s=_u(rng, *r['dwell_s']), return_s=_u(rng, *r['return_s']), gap_s=_u(rng, *r['gap_s']) if n > 1 else 0.,
             source='drawn per episode from the plan\'s stroke ranges')
    s['behavior_sample'] = dict(seed=seed, ranges=dict(n=dict(values=list(r['counts']), p=list(r['p'])), **{k: list(r[k]) for k in STROKE_FIELDS}))
    return s


def bottle(spec, seed, ranges):
    """A bottle specification with the drawn thread turns (a screw closure: angle = turns x 360 deg), first-stroke share and hold pose;
    ranges = dict(turns, stroke_first, forward_m, lateral_m, work_frac) (the plan's settings). Returns a new dict."""
    rng = np.random.default_rng(seed)
    out = json.loads(json.dumps(spec))
    rec = dict(seed=seed)
    if out.get('kind') == 'screw':
        T = round(float(rng.uniform(*ranges['turns'])), 3)
        rec['turns'] = T; rec['angle_was_deg'] = round(float(np.degrees(out['angle'])), 1)
        out['angle'] = float(T * 2. * np.pi)
    mo = out.setdefault('motion', {})
    mo['stroke_first'] = _u(rng, *ranges['stroke_first']); rec['stroke_first'] = mo['stroke_first']
    h = out.setdefault('hold', {})
    h['forward_m'] = _u(rng, *ranges['forward_m'], 3); h['lateral_m'] = _u(rng, *ranges['lateral_m'], 3)
    if 'work_frac' in h:
        h['work_frac'] = _u(rng, *ranges['work_frac'], 3)
    rec['hold'] = {k: h.get(k) for k in ('forward_m', 'lateral_m', 'work_frac')}
    rec['ranges'] = {k: list(ranges[k]) for k in ('turns', 'stroke_first', 'forward_m', 'lateral_m', 'work_frac')}
    out['behavior_sample'] = rec
    return out


def hold_spec(episode_dir, grasp, seed, stroke_ranges):
    """stage3/hold_spec.json (moving and base parts, drive digits, joint, the drawn strokes, held mass and centre) and stage3/joint_load.json
    (torque or force over the joint's range) of a held-tool episode (written over on a re-run). Returns dict(status, hold_spec, joint_load)."""
    E = Path(episode_dir)
    s = json.loads((E / 'scenario.json').read_text(encoding='utf-8'))
    j = s['split_task']['joint']
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    z = np.load(E / 'stage3/articulated_object_parts.npz', allow_pickle=True)
    pids = [int(p) for p in z['pids']]
    moving = sorted(int(p) for p in art['affected_pids'])
    V = {p: np.asarray(v, float) for p, v in zip(pids, z['vertices'])}
    base = [p for p in pids if p < 10000 and p not in moving]
    Vb = np.concatenate([V[p] for p in base]); Vm = np.concatenate([V[p] for p in moving])
    hull = trimesh.Trimesh(Vb, process=False).convex_hull
    names = {0: 'thumb', 3: 'index', 6: 'middle', 9: 'ring', 12: 'little'}
    drive = sorted({names[r // 3 * 3] for v in read_template(grasp)['virtual_fingers'] if v.get('role') == 'drive' for r in v['regions'] if r < 15})
    kind = j['type']
    lo, hi = float(j['range_min']), float(j['range_max'])
    if kind == 'revolute':
        st = stroke('revolute', seed, stroke_ranges)
        load = dict(table='tau_table', theta=[lo, hi], tau=[.4, .8], source='trigger: 18-21 N at 40 mm from the pivot (US 8,322,630 / 8,322,631) = 0.8 N m at full pull; half at rest, a return spring preload (inferred)')
    else:
        st = stroke('prismatic', seed, stroke_ranges)
        load = dict(table='f_table', s=[lo, hi], f=[5., 10.], source='aerosol stem: at least 10 N to depress (EP 2953867 A1); half at rest (inferred)')
    spec = dict(grasp=grasp, moving_pids=moving, base_pids=base, drive_groups=drive, joint=dict(kind=kind, axis=[float(x) for x in j['axis']], origin=[float(x) for x in j['origin']], lo=lo, hi=hi), stroke=st,
                mass_kg=round(float(hull.volume) * 1000., 3), com_local=[float(x) for x in hull.center_mass], part_center_local=[float(x) for x in Vm.mean(0)], part_mass_kg=.02, pin_mm=3.0,
                mass_source="the base's convex hull full of water, an upper bound")
    out = []
    for name, d in (('hold_spec.json', spec), ('joint_load.json', load)):
        p = E / 'stage3' / name
        p.write_text(json.dumps(d, indent=1), encoding='utf-8')
        out.append(p)
    return dict(status='ok', hold_spec=out[0], joint_load=out[1])


def soap_load(episode_dir):
    """stage3/joint_load.json of a soap dispenser's pump: 15 N at full stroke, half at rest. Returns dict(status, joint_load)."""
    E = Path(episode_dir)
    a = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    lo, hi = float(a['frames'][0]['value']), float(a['frames'][-1]['value'])
    d = dict(table='f_table', s=[lo, hi], f=[7.5, 15.], source='soap pump: no published number; the trigger-pump band 10-30 N (US 8,322,630 / 8,322,631) at 15 N full stroke, half at rest (a return spring); inferred')
    p = E / 'stage3/joint_load.json'
    p.write_text(json.dumps(d, indent=1), encoding='utf-8')
    return dict(status='ok', joint_load=p)
