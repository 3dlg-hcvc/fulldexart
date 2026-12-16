"""Alternative grasps of a trajectory that is generated again (supplement, dataset details: simulation replayability).

Rankings over the episode's candidate pools (candidates.pool), under the selection's checks (checks.py) and its body-aware
ranking (ranking.py), each taking the first valid candidate in its order:
  other candidate   the best-ranked valid candidate that has not run yet (the trajectory's own candidate, earlier tries);
                    adduction_grip_thumb ranks after every other template. A prehensile trajectory takes the next prehensile
                    candidate, or the best valid non-prehensile one when no prehensile candidate is valid; a non-prehensile
                    trajectory takes the next non-prehensile candidate.
  hooking first     the body-aware ranking of the prehensile candidates with the candidates that hook the moving part first;
                    it runs where the hook changes the ranking's choice. Hook depth: the deepest vertex of the candidate's
                    rigid hand inside the moving part when the part lags HOOK_LAG_M behind along its start motion; a
                    candidate hooks at HOOK_MIN_MM or deeper. A hold by friction alone lets a lagging part slip.
  press             the best valid non-prehensile candidate among given placements.
"""
import copy
from pathlib import Path

import numpy as np

from .checks import check_export, check_grip, check_push, check_sweep
from .ranking import rank_key
from .select import Selector, counts, episode_kind

LAST_TEMPLATE = 'adduction_grip_thumb'      # ranks after every other template
HOOK_LAG_M = 0.010                          # the part left behind along its start motion
HOOK_MIN_MM = 3.0                           # hand depth inside the lagging part that hooks it
_PRIVATE = ('_side', '_p0', '_R0', '_V')


def hook_depth(ep, V):
    """The rigid hand V against the moving parts of SelectionEpisode ep: with the part left HOOK_LAG_M behind along its start
    motion (the hand's vertices advanced along the part's start velocity there), the deepest vertex inside a moving part (mm)
    and the vertices inside; the same with the part where it is."""
    from fulldexart.pipeline import finger_drive as GD
    V = np.asarray(V, float)
    v, _ = GD.velocity(ep.M, V)
    out = {}
    for name, P in (('hook', V + HOOK_LAG_M * v), ('static', V)):
        deep, n = 0.0, 0
        for b in ep.mov:
            inside = np.zeros(len(P), bool)
            sd = b.sdist(P, 0.05, inside)
            if inside.any():
                deep = max(deep, float(np.abs(sd[inside]).max()))
                n += int(inside.sum())
        out[name] = (round(deep * 1e3, 2), n)
    return dict(hook_mm=out['hook'][0], hook_n=out['hook'][1], static_mm=out['static'][0], hook_ok=bool(out['hook'][0] >= HOOK_MIN_MM))


def _hook(ep, f):
    """hook_depth of candidate f; a candidate whose depth cannot be measured does not hook."""
    try:
        return hook_depth(ep, f['_V'])
    except Exception as e:  # noqa: BLE001
        return dict(hook_mm=None, hook_ok=False, hook_error=f'{type(e).__name__}: {e}'[:160])


def template_order(f):
    """The selection's ranking with LAST_TEMPLATE after every other template."""
    return (f['grasp'] == LAST_TEMPLATE,) + rank_key(f)


def hooking_order(f):
    """The selection's ranking with the hooking candidates first."""
    return (not f.get('hook_ok', False),) + rank_key(f)


class RankedSelector(Selector):
    """The selection's checks with a given ranking key."""

    def first(self, cands, check, key=rank_key, measure=None, also=None):
        """The first valid candidate in the order of `key` (checked lazily: down to the first valid one), or None.
        measure(ep, f) -> values the key reads, computed on every candidate while its hand is known; also: a second key whose
        first valid candidate is returned too -> (candidate, candidate of `also`) when given."""
        if not cands:
            return (None, None) if also is not None else None
        self.rank(cands)
        ep = self.ep
        if measure is not None:
            for f in cands:
                f.update(measure(ep, f))

        def checked(f):
            if 'valid' not in f:
                if check is check_grip:
                    ok, why = check_export(Path(f['candidate_dir']).parents[2], f['grasp'], f['side'], self.device)
                    f['export_ok'] = ok
                    if not ok:
                        f.update(export_why=why, grip_ok=None, valid=False)
                        return False
                f.update(check(ep, f['candidate_dir'], self.finger))
                if f['grip_ok']:
                    f.update(check_sweep(ep, f['_V']))
                if f['grip_ok'] and f.get('sweep_ok'):
                    f.update(self.wrist(f))
                f['valid'] = bool(f['grip_ok'] and f.get('sweep_ok') and f.get('wrist_ok'))
            return f['valid']
        p = next((f for f in sorted(cands, key=key) if checked(f)), None)
        q = next((f for f in sorted(cands, key=also) if checked(f)), None) if also is not None else None
        for f in cands:
            for k in _PRIVATE:
                f.pop(k, None)
        cands.sort(key=lambda f: (not f.get('valid', False), 'valid' not in f) + key(f))
        return (p, q) if also is not None else p


def _selector(E, settings, device):
    _, closing = episode_kind(E, settings)
    return RankedSelector(E, settings, device, closing)


def _summary(f):
    return None if f is None else dict(candidate=f['candidate'], source=f['source'], variant=f['variant'], grasp=f['grasp'],
                                        side=f['side'], hook_mm=f.get('hook_mm'))


def other_candidate(E, candidates, push_candidates, ran, settings, device, push=False):
    """The best-ranked valid candidate whose id is not in `ran` (the candidates that already ran) -> the selection record:
    'candidate' (None when nothing is left), 'how', the pools with their checks. push: the trajectory's candidate is
    non-prehensile."""
    E = Path(E)
    S = _selector(E, settings, device)
    ran = set(ran)
    res = dict(episode=E.name, excluded=sorted(ran), candidate=None, how=None)
    if not push:
        cands = [f for f in copy.deepcopy(candidates) if f['candidate'] not in ran]
        q = S.first(cands, check_grip, template_order)
        res.update(candidates=cands, counts=counts(cands))
        if q is not None:
            res.update(candidate=q, how='prehensile')
            return res
    pcands = [f for f in copy.deepcopy(push_candidates) if f['candidate'] not in ran]
    q = S.first(pcands, check_push)
    res.update(push_candidates=pcands, push_counts=counts(pcands))
    if q is not None:
        res.update(candidate=dict(q, push=True), how='non-prehensile')
    return res


def hooking_first(E, candidates, settings, device):
    """The selection's ranking of the prehensile candidates with the hooking ones first -> the selection record: 'candidate',
    'replaced' (the choice of the same ranking without the hook when the hook changes it, else None), the pool."""
    E = Path(E)
    S = _selector(E, settings, device)
    cands = copy.deepcopy(candidates)
    q, q0 = S.first(cands, check_grip, hooking_order, measure=_hook, also=rank_key)
    replaced = None if (q is None or q0 is None or q0 is q) else _summary(q0)
    return dict(episode=E.name, candidate=q, replaced=replaced, candidates=cands, counts=counts(cands))


def press_candidate(E, push_candidates, settings, device):
    """The best valid non-prehensile candidate among `push_candidates` (e.g. new placements) -> the selection record."""
    E = Path(E)
    pcands = copy.deepcopy(push_candidates)
    q = _selector(E, settings, device).first(pcands, check_push) if pcands else None
    return dict(episode=E.name, candidate=None if q is None else dict(q, push=True), push_candidates=pcands, push_counts=counts(pcands))
