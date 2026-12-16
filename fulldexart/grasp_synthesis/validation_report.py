"""Grasp validation records of a round: the placement scoring's evaluations merged with the hand-first collision measures,
the placement budget, and the scalar violation that ranks optimized grasps that do not pass.

A record per (pair, variant) holds every optimized grasp's measures and the best one (passing first, then the violation, then
the worst pad). The violation v = max(0, worst pad - 1.5) + 2 max(0, penetration - 0.75) + 2 max(0, part in hand - HF_PART_MM)
+ 2 max(0, other part in hand - HF_OTHER_MM) + 1 per other failed check (finger overlap, non-target clearance).

The round's other-parts gate (round_gate: 'hand_first' when its round_rules.json names it, else 'field') orders its placements
and decides whether the placement scoring's verdict keeps the field's non-target condition.
"""
import json
from pathlib import Path

# hand-first checks: nothing but the grasped part inside the hand beyond HF_OTHER_MM; the grasped part at most HF_PART_MM
# inside (fingertip pads compress 1-2 mm)
HF_OTHER_MM = 0.75
HF_PART_MM = 1.5


def violation(b):
    """The scalar violation of one optimized grasp's record (0 when it passes every measured check)."""
    if not b:
        return float('inf')
    v = max(0., (b.get('worst_pad_mm') or 99.) - 1.5) + 2 * max(0., (b.get('penetration_mm') or 0.) - 0.75)
    # hand-first collisions (validation_round_collision), when merged: object surface inside the hand
    v += 2 * max(0., (b.get('in_part_mm') or 0.) - HF_PART_MM) + 2 * max(0., (b.get('in_other_mm') or 0.) - HF_OTHER_MM)
    fp = b.get('finger_overlap_mm')
    if fp is not None and fp > 0.1:
        v += 1.
    nt = b.get('non_target_clearance_mm')
    if nt is not None and nt < -0.75:
        v += 1.
    return v


def _placement_variant(variant):
    """The placements an optimization variant starts from (both joint-bound frames optimize the same placements)."""
    from fulldexart.grasp_synthesis.synthesis_round import SEAT_VARIANT, VARIANTS
    return SEAT_VARIANT if variant in VARIANTS else variant


def seat_ranks(runs_dir, variant, ep, grasp, side):
    """{grasp candidate id: rank} in the order the grasp optimization takes the pair's placements (the placement energy, gates
    first, under the gate of the round that holds the placements); None without a placements file. runs_dir: a results folder
    or a list of them (the first holding the variant's placements file is read)."""
    from fulldexart.grasp_synthesis import placement_energy as SE
    from fulldexart.grasp_synthesis.optimization_stage import KINDS, candidate_id
    base = _placement_variant(variant)
    f = next((Path(d) / f'seats_{base}_{ep}.json' for d in (runs_dir if isinstance(runs_dir, (list, tuple)) else [runs_dir])
              if (Path(d) / f'seats_{base}_{ep}.json').exists()), None)
    if f is None:
        return None
    rec = json.loads(f.read_text(encoding='utf-8')).get(f'{ep}::{grasp}::{side}') or {}
    rows = [r for r in rec.get('all') or [] if r.get('kind') in KINDS]
    gate = round_gate(f.parent)
    rows.sort(key=lambda r: SE.seat_energy(r, r.get('chord_energy', 0.), gate))
    out = {}
    for i, r in enumerate(rows):
        out.setdefault(candidate_id(grasp, side, r), i)
    return out


def apply_budget(res, k, runs_dir):
    """Keep only the optimized grasps whose placement ranks below k in its variant's order; the best one is recomputed.
    Records without placements (the episode's own optimized grasps, push placements) are left whole."""
    out = {}
    for rk, r in res.items():
        if r['variant'] == 'pool':
            out[rk] = r; continue
        ranks = seat_ranks(runs_dir, r['variant'], r['episode'], r['grasp'], r['side'])
        if ranks is None:
            out[rk] = r; continue
        keep = [f for f in r['all'] if ranks.get(f['fit'], 99) < k]
        best = min(keep, key=lambda f: (not f['passes'], violation(f), f['worst_pad_mm'])) if keep else None
        crashed = r.get('crashed')
        if crashed is not None:
            crashed = [c for c in crashed if ranks.get(c['fit'], 99) < k]
        out[rk] = dict(r, all=keep, fits=len(keep), best=best, crashes=len(crashed) if crashed is not None else r['crashes'])
    return out


def round_rules(d):
    """<runs>/<tag>/round_rules.json: the round's validation rules (and, for a re-judged set, `fits_of`: the folder whose
    optimized grasps it judges); {} without the file."""
    f = Path(d) / 'round_rules.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}


def round_gate(d):
    """The round's other-parts gate (placement_energy.GATES): 'hand_first' when its rules name it, else 'field'."""
    return 'hand_first' if round_rules(d).get('nontarget_gate') == 'handfirst' else 'field'


def load(paths, collide=False):
    """Merged evaluation records (eval json files, or results folders: every eval_*.json in them). With collide, each
    optimized grasp also carries its hand-first measures (collide_<episode>.json) and passes only if, besides the placement
    scoring's checks (under the round's gate 'hand_first' without the field's non-target condition, passes_hf), nothing else
    is more than HF_OTHER_MM and the grasped part not more than HF_PART_MM inside the hand (passes_field keeps the placement
    scoring's verdict); the best one is picked again. A grasp without hand-first measures keeps its verdict (hf_missing)."""
    res = {}
    for p in paths:
        p = Path(p)
        for f in ([p] if p.is_file() else sorted(p.glob('eval_*.json'))):
            recs = json.loads(f.read_text(encoding='utf-8'))
            if collide:
                hf = round_gate(f.parent) == 'hand_first'
                cf = f.parent / f.name.replace('eval_', 'collide_')
                col = json.loads(cf.read_text(encoding='utf-8')) if cf.exists() else {}
                for rk, rec in recs.items():
                    meas = col.get(rk) or {}
                    for fit in rec.get('all') or []:
                        m = meas.get(fit['fit'])
                        fit['passes_field'] = fit['passes']
                        if m is None:
                            fit['hf_missing'] = True
                            continue
                        fit.update(in_part_mm=m['in_part_mm'], in_other_mm=m['in_other_mm'], cuts_other=m['cuts_other'],
                                   cuts_part=m['cuts_part'])
                        base = fit['passes_hf'] if hf and fit.get('passes_hf') is not None else fit['passes']
                        fit['passes'] = bool(base and m['in_part_mm'] <= HF_PART_MM and m['in_other_mm'] <= HF_OTHER_MM)
                    if rec.get('all'):
                        rec['best'] = min(rec['all'], key=lambda x: (not x['passes'], violation(x), x['worst_pad_mm']))
            res.update(recs)
    return res
