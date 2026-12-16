"""Checks of an optimized grasp after the deformable hand settles it on the part, beside its rigid verdict.

Per optimized grasp: the rigid verdict (the hand-first checks: worst painted pin <= 1.5 mm, field penetration <= 0.75 mm, part in
hand <= 1.5 mm, other parts <= 0.75 mm, finger overlap, non-target clearance) and the settled hand's:
  - kept: the settled hand is still the optimized grasp: its palm ends within 2 mm of where it started (2.6 mm when the palm is
    annotated: the settle presses it up to 2 mm past the grasp);
  - pins: the worst painted pin on the deformed skin <= 1.5 mm (the rigid pad check, measured after the pads compress and the
    fingers close);
  - pins_finger: every annotated finger's closest painted pin <= 1.5 mm on the deformed skin (a finger may load through another
    part of itself while one far pin stays off);
  - touch: every annotated finger in contact (force >= TOUCH_N on the learned contact model, no nail contact);
  - load: every annotated finger (not the palm: hooks need no palm load) at >= LOAD_FRAC of its target force, no nail contact;
  - collide: nothing but the grasped part inside the settled hand beyond 0.75 mm (the hand-first check on other parts);
  - free: no finger jammed above twice its target (a finger that starts deep in the part and cannot back off along its pins);
  - skin (reported, not a check of the verdicts): the deformed skin at most 0.5 mm inside the part.
"""
import json
from pathlib import Path

import numpy as np

TOUCH_N, LOAD_FRAC, NAIL_OK = 0.1, 0.75, False


def finger_ok(g, thr):
    return g is not None and g['force_n'] >= thr and not g['nail_contact']


def gates(fit):
    """The checks of one settled optimized grasp (a record of the settle results: 'settled', 'rigid')."""
    s, r = fit['settled'], fit['rigid']
    out = dict(rigid=bool(r['passes']))
    if 'error' in s:
        return dict(out, kept=False, pins=False, pins_finger=False, touch=False, load=False, collide=False, free=False, skin=False,
                    deform=False, deform_load=False, deform_pf=False, error=s['error'])
    groups = s.get('groups') or {}
    annotated = list((s.get('pin_groups') or {}).keys())
    shift = s.get('wrist_final_mm')
    kept = (shift if shift is not None else s['wrist_backoff_mm']) <= (2.6 if 'palm' in annotated else 2.)
    pins = s['worst_pin_def_mm'] <= 1.5
    touch = all(finger_ok(groups.get(g), TOUCH_N) for g in annotated)
    # the palm needs no load: fingers only
    load = all(finger_ok(groups.get(g), LOAD_FRAC * (groups.get(g) or {}).get('target_n', 1.5)) for g in annotated if g != 'palm')
    collide = (s.get('in_other_mm') or 0.) <= 0.75
    free = all(v['force_n'] <= 2. * (v.get('target_n') or 1.5) for v in groups.values())
    skin = s['deformed_penetration_mm'] <= 0.5
    fmin = s.get('finger_min_def_mm') or {}
    pins_finger = bool(annotated) and all((fmin.get(g) if fmin.get(g) is not None else 99.) <= 1.5 for g in annotated)
    return dict(out, kept=kept, pins=pins, pins_finger=pins_finger, touch=touch, load=load, collide=collide, free=free, skin=skin,
                deform=bool(kept and pins and touch and collide and free), deform_load=bool(kept and pins and load and collide and free),
                deform_pf=bool(kept and pins_finger and load and collide and free))


def add_wrist_final(res, runs, tag, run, variant):
    """Each settled optimized grasp's final palm displacement (median over MANO's palm vertices, settled rigid pose vs its
    start), from the saved hands under <runs>/<tag>/deform, as s['wrist_final_mm']."""
    d = Path(runs) / tag / 'deform'
    palm = np.asarray(json.loads((d / 'palm_vertices.json').read_text(encoding='utf-8'))['palm'])
    for key, rec in res.items():
        ep = key.split('::')[0]
        for f in rec['fits']:
            s = f['settled']
            hf = d / 'hands' / run / variant / ep / f"{f['fit']}.npz"
            if 'error' in s or s.get('wrist_final_mm') is not None or not hf.exists():
                continue
            z = np.load(hf)
            s['wrist_final_mm'] = round(float(np.median(np.linalg.norm(z['settled_rigid'][palm] - z['conv'][palm], axis=1)) * 1e3), 2)
    return res


def load(runs, tag, variant, suffix='', mode='learned'):
    """The settle results of round `tag` (<runs>/<tag>/deform/settle_<mode><suffix>_<variant>.json) with the final palm
    displacements."""
    res = json.loads((Path(runs) / tag / 'deform' / f'settle_{mode}{suffix}_{variant}.json').read_text(encoding='utf-8'))
    return add_wrist_final(res, runs, tag, mode + suffix, variant)
