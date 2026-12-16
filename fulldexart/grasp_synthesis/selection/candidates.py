"""The candidate pool of the grasp selection: every grasp of the episode that passes the grasp validation, both hands.

A validation results folder holds eval_<episode>.json and collide_<episode>.json (the validation's start-state measures) and,
for a re-judged set, round_rules.json naming the folder whose optimized grasps it judges (fits_of). The pool keeps the passing
grasps of each placement rule's top placements (the placement budget); prehensile and non-prehensile (press / push) candidates
form separate pools. The grasps of those placements that do not pass form the pool of rejected grasps.
"""
import functools
from pathlib import Path


def candidate_dir(E, source, variant, name):
    """Folder of one optimized grasp candidate in the episode."""
    return Path(E) / 'stage3' / f'grasp_joint_optimization_round_{source}_{variant}' / name


@functools.lru_cache(maxsize=None)
def _non_prehensile():
    from fulldexart.representation import templates
    return frozenset(templates.list_templates(prehensile=False))


def is_push_grasp(record):
    """Non-prehensile records: the push placements and every grasp of a non-prehensile template."""
    return record['variant'] == 'push' or record['grasp'] in _non_prehensile()


def pool(E, result_dirs, push=False, budget=4, accepted=True):
    """The candidates of episode folder E over the validation result folders (named by their source): the passing grasps of
    each placement rule's top `budget` placements (accepted=False: those that do not pass), prehensile (push=False) or
    non-prehensile (push=True)."""
    from fulldexart.grasp_synthesis import validation_report as BR
    E = Path(E)
    out = []
    for d in result_dirs:
        d = Path(d)
        f_eval = d / f'eval_{E.name}.json'
        if not f_eval.exists():
            continue
        fits_of = BR.round_rules(d).get('fits_of')
        rdirs = [str(d)] + ([str(d.parent / fits_of)] if fits_of else [])
        res = BR.apply_budget(BR.load([str(f_eval)], collide=True), budget, rdirs)
        source = fits_of or d.name
        for r in res.values():
            if is_push_grasp(r) != push:
                continue
            for f in r.get('all') or []:
                if bool(f.get('passes')) != accepted:
                    continue
                cdir = candidate_dir(E, source, r['variant'], f['fit'])
                if not (cdir / 'joint_grasp_trace.npz').exists():
                    continue
                out.append(dict(source=source, grasp=r['grasp'], side=r['side'], variant=r['variant'], candidate=f['fit'],
                                candidate_dir=str(cdir), violation=round(float(BR.violation(f)), 3), worst_pad_mm=f.get('worst_pad_mm'),
                                in_other_mm=f.get('in_other_mm'), **({'validated_by': d.name} if fits_of else {}),
                                **({} if accepted else {'accepted': False})))
    return out
