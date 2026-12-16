"""Grasp selection of one interaction episode.

The pool is every validated grasp of the episode (both hands). Candidates are ranked by the body-aware ranking and checked in
that order (checks.py); the selection takes the first valid one, in stages:
  closing   (a closing that is not a lid) one pool of prehensile and non-prehensile candidates, each under its own contact
            check, ranked with the prior over grasp templates of closing hands;
  grasp     the prehensile candidates (adduction_grip_thumb only when no other is valid);
  push      the non-prehensile candidates, where no prehensile candidate is valid;
  lid       (a lid opening or closing, with lid_stage) the lid family of presses and pulls: for an opening every family placement
            is checked and they are tried in a template-diverse order, a placement that fails only the drive check is verified in
            the deformable hand simulation;
            for a closing the family's candidates in the body-aware order;
  rejected  (with run_rejected) where no candidate is valid, the candidates and the grasps the validation turned down, in the order of
            how little they miss the checks by (least_rejected.py): the deformable hand simulation decides.
In a share of the furniture door and drawer closings whose selected candidate is prehensile (push_share_percent; a fixed draw
per episode name), the best valid non-prehensile candidate runs.
Candidates that failed their simulation validation are never selected again; once `max_attempts` candidates failed, the
selection keeps the best attempt.
"""
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from . import attempts as A
from .checks import (check_export, check_grip, check_mixed, check_push, check_sweep, check_wrist, hand_of,
                     is_push_candidate)
from .episode import SelectionEpisode
from .least_rejected import order as least_rejected_order
from .lid import lid_state
from .ranking import add_template_prior, body_aware, rank_key

LID_FAMILY = ('thumb_press', 'index_press', 'curled_2_finger', 'flat_3_finger')   # presses (thumb first), then pulls
FRONT_DEG = 30                                                   # the stance faces the object's front within this angle
PUSH_SHARE_TASKS = ('furniture_close_door', 'furniture_close_drawer')   # the closings that take the share of non-prehensile runs
_PRIVATE = ('_side', '_p0', '_R0', '_V')


def front_limit(closing, settings):
    """(angle in deg, part face) of the stance rule shared by the body-aware ranking and the stance maps: a closing faces the
    object's front or the open part's inner face within closing_front_deg, every other episode the object's front within 30 deg."""
    if closing and settings['closing_front_deg'] is not None:
        return settings['closing_front_deg'], True
    return FRONT_DEG, False


def episode_kind(E, settings):
    """(lid state, closing) of episode folder E: a lid opening or closing has its own stage (lid_stage); a closing is a 'close'
    action that is not such a lid."""
    lid = lid_state(E) if settings['lid_stage'] else {}
    gate0 = bool(lid.get('lid_open') or lid.get('lid_close'))
    closing = json.loads((Path(E) / 'scenario.json').read_text(encoding='utf-8')).get('action') == 'close' and not gate0
    return lid, closing


def push_share_draw(name):
    """The episode's draw in [0, 100) for the share of non-prehensile runs (sha1 of the episode name: a rerun keeps it)."""
    return int(hashlib.sha1(name.encode()).hexdigest(), 16) % 100


def counts(cands):
    done = [f for f in cands if 'valid' in f]
    return dict(candidates=len(cands), checked=len(done), valid=sum(f['valid'] for f in done),
                export_fail=sum(f.get('export_ok') is False for f in done),
                grip_fail=sum(f.get('grip_ok') is False for f in done), sweep_fail=sum(f.get('sweep_ok') is False for f in done),
                wrist_fail=sum(f.get('wrist_ok') is False for f in done),
                left=sum(f['side'] == 'left' for f in cands), right=sum(f['side'] == 'right' for f in cands))


class Selector:
    """The checks and the ranking of one episode under the selection settings."""

    def __init__(self, E, settings, device, closing):
        self.E, self.s, self.device, self.closing = Path(E), settings, device, closing
        self.prior = settings['closing_template_prior'] if (closing and settings['closing_pool']) else None
        self.front_deg, self.front_part = front_limit(closing, settings)
        from fulldexart.pipeline import finger_drive as GD
        self.finger = GD.finger_of_vertex()
        self.ep = None

    def episode(self):
        if self.ep is None:
            self.ep = SelectionEpisode(self.E, self.device, scene_check=self.s['scene_check'])
        return self.ep

    def rank(self, cands):
        ep = self.episode()
        for f in cands:
            f['_side'], f['_p0'], f['_R0'], f['_V'] = hand_of(ep, f['candidate_dir'])
        body_aware(ep, cands, self.device, self.front_deg, self.front_part)
        if self.prior is not None:
            add_template_prior(cands, self.prior, is_push_candidate)

    def wrist(self, f):
        return check_wrist(self.ep, f['_side'], f['_p0'], f['_R0'], f.get('stance'), self.s['wrist_total_deg'])

    def first(self, cands, check):
        """The first valid candidate in the body-aware order (checked lazily: down to the first valid one), or None."""
        if not cands:
            return None
        self.rank(cands)
        ep = self.ep

        def checked(f):
            if 'valid' not in f:
                if check is check_grip or (check is check_mixed and not is_push_candidate(f['candidate_dir'])):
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
        p = next((f for f in sorted(cands, key=rank_key) if checked(f)), None)
        for f in cands:
            for k in _PRIVATE:
                f.pop(k, None)
        cands.sort(key=lambda f: (not f.get('valid', False), 'valid' not in f) + rank_key(f))
        return p

    def least_rejected(self, cands, checked, tried):
        """Candidates of which none is valid, every check run on each, in the order they are simulated (least_rejected.py).
        `checked`: {candidate folder: its record}, filled here, so that a further attempt does not run the checks again; `tried`:
        {grasp template: how many of its candidates failed}."""
        push = {f['candidate_dir']: is_push_candidate(f['candidate_dir']) for f in cands}
        cands = [f for f in cands if push[f['candidate_dir']]
                 or check_export(Path(f['candidate_dir']).parents[2], f['grasp'], f['side'], self.device)[0]]
        todo = [f for f in cands if f['candidate_dir'] not in checked]
        if todo:
            self.rank(todo)
        for f in todo:
            f.update((check_push if push[f['candidate_dir']] else check_grip)(self.ep, f['candidate_dir'], self.finger))
            f.update(check_sweep(self.ep, f['_V']))
            f.update(self.wrist(f))
            f['valid'] = False
            for k in _PRIVATE:
                f.pop(k, None)
            checked[f['candidate_dir']] = f
        return least_rejected_order([dict(checked[f['candidate_dir']]) for f in cands], lambda f: push[f['candidate_dir']], tried)

    def lift_rank(self, cands):
        """A lid opening's family placements, every one checked (drive, sweep, wrist) -> {template: the placements passing sweep
        and wrist, by drive}; drive >= 0.71 is valid, a placement below it is verified in the deformable hand simulation."""
        out = {g: [] for g in LID_FAMILY}
        if not cands:
            return out
        ep = self.episode()
        for f in cands:
            f['_side'], f['_p0'], f['_R0'], f['_V'] = hand_of(ep, f['candidate_dir'])
        body_aware(ep, cands, self.device, self.front_deg, self.front_part)
        for f in cands:
            f.update(check_push(ep, f['candidate_dir'], self.finger))
            f.update(check_sweep(ep, f['_V']))
            f.update(self.wrist(f))
            f['valid'] = bool(f.get('grip_ok') and f.get('sweep_ok') and f.get('wrist_ok'))
            f['simulation_candidate'] = bool(f.get('sweep_ok') and f.get('wrist_ok'))
        for g in LID_FAMILY:
            out[g] = sorted([f for f in cands if f['grasp'] == g and f['simulation_candidate']],
                            key=lambda f: (-(f.get('grip_best') if f.get('grip_best') is not None else -9.), f.get('nll_best') or 0))
        return out


def select(E, candidates, push_candidates, attempts, settings, device, max_attempts, rejected=(), checked=None):
    """The selection record of episode folder E from its prehensile and non-prehensile candidates and the grasps the validation turned
    down (`rejected`; candidates.pool): 'candidate' (the selected candidate's record, None when nothing is selectable), 'how', the
    stages ('order'), the pools with their checks and counts, the lid stage's record. Each stage checks its own copy of the
    non-prehensile candidates. `checked`: a dict kept over an episode's attempts (Selector.least_rejected)."""
    E = Path(E)
    failed = A.failed(attempts)
    key = lambda f: (f.get('source'), f.get('variant'), f.get('candidate'))  # noqa: E731
    t0 = time.time()
    cands = copy.deepcopy(candidates)
    res = dict(episode=E.name, candidates=[], no_prehensile_candidate=not cands)
    lid, closing = episode_kind(E, settings)
    gate0 = bool(lid.get('lid_open') or lid.get('lid_close'))
    S = Selector(E, settings, device, closing)
    if cands:
        S.episode()
    excl = [list(k) for k in failed]
    order = []
    sel, how = None, None
    failed_names = {k[2] for k in failed}             # the variants of one placement share a name: one failure excludes all
    live = [f for f in cands if key(f) not in failed and f.get('candidate') not in failed_names]
    plain = [f for f in live if f['grasp'] != 'adduction_grip_thumb']
    addu = [f for f in live if f['grasp'] == 'adduction_grip_thumb']
    if closing and settings['closing_pool']:
        pfits_c = copy.deepcopy(push_candidates)
        plive_c = [f for f in pfits_c if key(f) not in failed and f.get('candidate') not in failed_names]
        pool_c = plain + plive_c
        q = S.first(pool_c, check_mixed)
        if q is not None:
            isp = is_push_candidate(q['candidate_dir'])
            sel = dict(q, push=True) if isp else q
            how = 'closing pool: ' + ('push' if isp else 'prehensile')
        order.append(dict(stage='closing pool', candidates=len(pool_c), prehensile=len(plain), push=len(plive_c), selected=(sel or {}).get('candidate')))
        res['closing_push'] = [dict(candidate=f['candidate'], side=f['side'], grasp=f['grasp'], nll_best=f.get('nll_best'), valid=f.get('valid'),
                                    grip_best=f.get('grip_best'), stance=f.get('stance'))
                               for f in sorted(plive_c, key=lambda f: (f.get('nll_best') is None, f.get('nll_best') or 0))]
        res['closing_pool'] = [dict(candidate=f['candidate'], side=f['side'], grasp=f['grasp'], variant=f['variant'], nll_best=f.get('nll_best'),
                                    valid=f.get('valid'), grip_ok=f.get('grip_ok'), grip_best=f.get('grip_best'), sweep_ok=f.get('sweep_ok'),
                                    wrist_ok=f.get('wrist_ok'))
                               for f in sorted(pool_c, key=lambda f: (f.get('nll_best') is None, f.get('nll_best') or 0))[:12]]
    if sel is None:
        sel = S.first(plain, check_grip)
        how = 'prehensile' if sel else None
    order.append(dict(stage='prehensile', candidates=len(plain), selected=(sel or {}).get('candidate')))
    if sel is None and addu:
        sel = S.first(addu, check_grip)
        how = 'prehensile adduction_grip_thumb (nothing else valid)' if sel else None
        order.append(dict(stage='adduction_grip_thumb', candidates=len(addu), selected=(sel or {}).get('candidate')))
    res['candidates'] = cands
    if S.ep is not None:
        res['part_model'] = S.ep.part_model
    res['counts'] = counts(cands)
    lp = dict(applied=False, family=list(LID_FAMILY))
    if sel is None:
        pfits = copy.deepcopy(push_candidates)
        lp['lid'] = lid
        plive = [f for f in pfits if key(f) not in failed]
        push_pool = [f for f in plive if not (gate0 and f['grasp'] in LID_FAMILY)]
        if push_pool:
            q = S.first(push_pool, check_push)
            if q is not None:
                sel, how = dict(q, push=True), 'push (no prehensile candidate valid)'
        order.append(dict(stage='push', candidates=len(push_pool), selected=(sel or {}).get('candidate')))
        grip_pass = [f['candidate'] for f in live if f.get('grip_ok') is True]
        lp['live_prehensile'], lp['live_prehensile_grip_pass'] = len(live), grip_pass
        lp['when'] = ('lid open: no prehensile candidate is valid' if lid.get('lid_open') else
                      'lid close: no live prehensile candidate' if lid.get('lid_close') else None)
        if sel is None and (lid.get('lid_open') or (lid.get('lid_close') and not live)):
            lp['applied'] = True
            lp['stages'] = []
            att = {x.get('candidate'): dict(end_score=x.get('travel'), goal_err=x.get('goal_err'), hold_mm=x.get('hold_mm'), passes=A.passes(x),
                                            why_failed=None if A.passes(x) else A.why_failed(x))
                   for x in attempts if x.get('variant') == 'push'}
            if lid.get('lid_open'):
                fam = [f for f in pfits if f['grasp'] in LID_FAMILY]
                ranked = S.lift_rank(fam)
                seq = [r[k] for k in range(max([len(r) for r in ranked.values()] + [0])) for g in LID_FAMILY for r in [ranked[g]] if k < len(r)]
                nfail = sum(1 for f in fam if key(f) in failed)
                q = next((f for f in seq if key(f) not in failed), None)
                for g in LID_FAMILY:
                    allg = [f for f in fam if f['grasp'] == g]
                    lp['stages'].append(dict(template=g, candidates=len(allg), selected=(q or {}).get('candidate') if q is not None and q['grasp'] == g else None,
                                             placements=[dict(candidate=f['candidate'], drive=f.get('grip_best'), drive_ok=bool(f.get('grip_ok')), sweep_mm=f.get('sweep_mm'),
                                                         sweep_ok=f.get('sweep_ok'), wrist_excess_deg=f.get('wrist_excess_deg'), wrist_ok=f.get('wrist_ok'),
                                                         nll_best=f.get('nll_best'), valid=f.get('valid'), simulation_candidate=f.get('simulation_candidate'),
                                                         rank_in_template=(ranked[g].index(f) + 1) if f in ranked[g] else None,
                                                         attempt=att.get(f['candidate']), failed=key(f) in failed)
                                                    for f in sorted(allg, key=lambda f: -(f.get('grip_best') if f.get('grip_best') is not None else -9.))]))
                lp['lift_order'] = [f['candidate'] for f in seq]
                order.append(dict(stage='lid lift family', candidates=len(seq), selected=(q or {}).get('candidate')))
                if q is not None:
                    lp['attempt'] = f'{nfail + 1}/{max_attempts}'
                    cv = not q.get('valid')
                    sel = dict(q, push=True, lid_press=q['grasp'], lift_order_index=seq.index(q) + 1, attempt=lp['attempt'],
                                **({'verify_in_simulation': True} if cv else {}))
                    how = (f"lid lift: template-diverse order, attempt {lp['attempt']}: {q['grasp']} drive {q.get('grip_best')}"
                           + (' < 0.71, verified in the deformable hand simulation' if cv else ' (valid)'))
            else:
                pool_l = [f for f in plive if f['grasp'] in LID_FAMILY]
                qpool = S.first(pool_l, check_push)
                for g in LID_FAMILY:
                    tcands = [f for f in plive if f['grasp'] == g]
                    q = qpool if (qpool is not None and qpool['grasp'] == g) else None
                    tried = [dict(candidate=f['candidate'], attempt=att.get(f['candidate'])) for f in pfits if f['grasp'] == g and key(f) in failed]
                    lp['stages'].append(dict(template=g, candidates=len(tcands), selected=(q or {}).get('candidate'), failed_attempts=tried or None))
                    order.append(dict(stage=f'lid press ({g})', candidates=len(tcands), selected=(q or {}).get('candidate')))
                    if q is not None:
                        sel = dict(q, push=True, lid_press=g)
                        how = f'lid family {g} (lid close, no prehensile candidate)'
                        break
            if sel is None:
                lp['why_none'] = (('no lid-family placement passes the sweep and wrist checks' if lid.get('lid_open')
                                   else 'no lid-family candidate passes the push / sweep / wrist checks') if any(s['candidates'] for s in lp['stages'])
                                  else 'no lid-family placement in the pool' if not any(s.get('failed_attempts') for s in lp['stages'])
                                  else 'every remaining lid-family placement failed its simulation')
        elif sel is None:
            lp['not_applied'] = 'not a lid opening / closing' if not gate0 else f'lid close with {len(live)} live prehensile candidate(s)'
        res['push_candidates'], res['push_counts'] = pfits, counts(pfits)
    share = settings['push_share_percent']
    if (sel is not None and not sel.get('push') and share > 0
            and json.loads((E / 'scenario.json').read_text(encoding='utf-8')).get('interaction_episode_id') in PUSH_SHARE_TASKS):
        draw, q = push_share_draw(E.name), None
        if draw < share:
            pool_s = [f for f in copy.deepcopy(push_candidates) if key(f) not in failed]
            q = S.first(pool_s, check_push)
            if q is not None:
                sel, how = dict(q, push=True), f'push share (draw {draw} < {share})'
            res['push_share_candidates'] = pool_s
        order.append(dict(stage='push share', draw=draw, share=share, selected=(q or {}).get('candidate')))
    if sel is None and settings['run_rejected'] and len(failed) < max_attempts:
        pool_r = [f for f in copy.deepcopy([*candidates, *push_candidates, *rejected]) if key(f) not in failed and f['candidate'] not in failed_names]
        ranked = S.least_rejected(pool_r, {} if checked is None else checked, Counter(k[2].split('__')[0] for k in failed))
        if ranked:
            q = ranked[0]
            sel = dict(q, verify_in_simulation=True, **({'push': True} if is_push_candidate(q['candidate_dir']) else {}))
            how = (f"least rejected of {len(ranked)}: contacts {q['contact_shortfall']:.2f}, other checks {q['other_shortfall']:.2f} past their "
                   'bounds, verified in the deformable hand simulation')
        res['rejected'] = [{k: f.get(k) for k in ('candidate', 'side', 'variant', 'contact_shortfall', 'other_shortfall', 'grip_best', 'sweep_mm',
                                                  'sweep_scene_mm', 'wrist_excess_deg', 'violation')} for f in ranked]
        order.append(dict(stage='rejected', candidates=len(pool_r), selected=(sel or {}).get('candidate')))
    unsolved = None
    if failed and (len(failed) >= max_attempts or sel is None):
        b = A.best(attempts)
        if b is not None:
            f_ = next((f for f in [*cands, *(res.get('push_candidates') or push_candidates), *rejected] if key(f) == (b.get('source'), b.get('variant'), b.get('candidate'))), None)
            if f_ is not None:
                unsolved = dict(why=f'{len(failed)} failed attempt(s)' + ('' if sel is None else f' (>= {max_attempts})'),
                                best=dict(candidate=b.get('candidate'), travel=b.get('travel'), why_failed=A.why_failed(b)))
                sel, how = dict(f_, unsolved=True, **({'push': True} if f_.get('variant') == 'push' else {})), 'best attempt'
    for f in cands + (res.get('push_candidates') or []):
        for k in _PRIVATE:
            f.pop(k, None)
    res['candidate'] = sel
    res['push'] = bool(sel and sel.get('push'))
    res['no_passing_candidate'] = bool(res['no_prehensile_candidate'] and sel is None)
    res.update(how=how, excluded_failed=excl, order=order, unsolved=unsolved, seconds=round(time.time() - t0, 1), lid_stage=lp,
               scene_open=S.ep.scene_open if S.ep is not None else None)
    return res


def select_push(E, push_candidates, settings, device):
    """The best valid non-prehensile candidate of an episode that has a prehensile one (the closing switch after the arm check):
    the push pool, the body-aware ranking and the push, sweep and wrist checks."""
    E = Path(E)
    _, closing = episode_kind(E, settings)
    pfits = copy.deepcopy(push_candidates)
    res = dict(episode=E.name, push_candidates=[], candidate=None)
    if pfits:
        S = Selector(E, settings, device, closing)
        q = S.first(pfits, check_push)
        res.update(push_candidates=pfits, push_counts=counts(pfits), part_model=S.ep.part_model)
        if q is not None:
            res['candidate'] = dict(q, push=True)
    res['push'] = res['candidate'] is not None
    return res
