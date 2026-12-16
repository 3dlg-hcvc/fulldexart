"""Simulation replayability of the generated trajectories (supplement, dataset details).

Each trajectory is replayed open loop in the simulation-based evaluation: the delivered hands, with their digit loads and the
wrist force feed-forward, drive the simulated hand against the part. The trajectory passes when the part ends within 10 % of
its goal. A failing trajectory is generated again, in two steps:
  release             the part reaches 90 % of its travel by the end of the reference motion and ends outside 10 % of the goal
                      (it coasts past the goal or comes back), or it moves after the release starts: the deformable hand
                      simulation runs again with the release options (RELEASE_SERVER, RELEASE_BODY), the body kept. The new run
                      replaces the trajectory when its hand leaves the part cleanly and the part is within 10 % of its goal
                      when the release starts. "Leaves cleanly" means that once the wrist has withdrawn WITHDRAW_MM after the
                      release start, no digit point of the delivered rigid hand is deeper than CLEAR_MM inside the part. The
                      new run itself need not pass.
  alternative grasps  a trajectory that still fails runs again on other grasp candidates, with the release options, in this order:
                      (only a non-prehensile trajectory) presses with their pads inside the face they press, placed for every
                      non-prehensile template and hand of the validation results that hold the delivered grasp; the best
                      other candidate of the selection's ranking, and a second one when the first does not pass; (only a
                      prehensile trajectory) the ranking with hooking candidates first, where the hook changes the choice. A run
                      replaces the trajectory when it passes and its pass repeats on a fresh preparation of its replay input.
                      Among several such runs, one within the human digit loads (DIGIT_LOAD_N) comes first, then the order above;
                      once a run passes within the digit loads, the later ones do not run.

The replay is a callable replay(run_dir, fresh=False) -> record of the simulation-based evaluation of one pipeline run. Its
fields: success, end_err_frac; q_sim and q_gt (part states relative to the clip start); clip (frames [first, last] and the
reference's motion pieces); input (its replay input: per side the hand rig and its targets, the part grid, part_T0,
axis, pivot, q_rel, meta); digit_load_peak_n (the active hand's peak load per digit: thumb, index, middle, ring, little);
excluded (no clip of the run is replayable). fresh=True prepares the replay input again before replaying.
"""
from pathlib import Path

import numpy as np

from fulldexart.grasp_synthesis.selection import alternatives as ALT
from fulldexart.grasp_synthesis.selection import attempts as A
from fulldexart.grasp_synthesis.selection import candidates as C

GOAL_FRAC = 0.1             # the part within this fraction of its travel from the goal
MOVE_FRAC = 0.05            # part motion after the release start, fraction of the travel
WITHDRAW_MM = 5.0           # wrist travel after the release start from which the hand must be out of the part
CLEAR_MM = 1.5              # deepest digit point of the delivered rigid hand inside the part, once the wrist has withdrawn
RELEASE_WINDOW = 24         # frames after the release start in which the hand is checked
DIGIT_LOAD_N = (25.0, 15.0, 15.0, 10.0, 10.0)   # human digit loads (N): thumb, index, middle, ring, little
RELEASE_SERVER = dict(release_reach=True, part_free=True, release_at_rest=True, release_body_turn=True, press_load=False,
                      start_depenetration=False, normal_first_release=False, approach_clearance=False, angle_from_previous=False,
                      press_need=False, unload=True, unload_margin_mm=2.0, unload_rate_deg=6.0, unload_min_frames=2,
                      unload_max_frames=3, unload_knuckle_paths=True)
RELEASE_BODY = dict(part_free_tail='on')
PRESS = dict(top=4, face_inset=True)   # presses placed with their pads inside the face


# ------------------------------------------------------------------------------------------------ the replay check
def passes(rep):
    """The replay passes: the part ends within 10 % of its goal."""
    return bool(rep and not rep.get('excluded') and rep.get('success'))


def progress(rep):
    """(simulated, reference) part progress per frame: 0 at the clip start, 1 at the reference's last state (at the furthest
    state when the reference ends where it starts)."""
    qs, qg = np.asarray(rep['q_sim'], float), np.asarray(rep['q_gt'], float)
    n = min(len(qs), len(qg))
    qs, qg = qs[:n], qg[:n]
    ext = qg[-1] - qg[0]
    if abs(ext) < 1e-9:
        ext = (qg[np.argmax(np.abs(qg - qg[0]))] - qg[0]) or 1e-9
    return (qs - qg[0]) / ext, (qg - qg[0]) / ext


def release_frame(run_dir):
    """The first release frame of a run's deformable hand simulation (an episode frame)."""
    z = np.load(Path(run_dir) / 'hand_sim' / 'follow.npz', allow_pickle=True)
    return int(np.asarray(z['frames'], int)[np.argmax(np.asarray(z['is_release'], bool))])


def arrives_then_lost(rep):
    """The part reaches 90 % of its travel by the end of the reference motion (its last motion piece) and ends outside 10 % of
    the goal: it coasts past the goal or comes back."""
    p, _ = progress(rep)
    c = rep['clip']
    m1 = min(int(c['pieces'][-1][1]) - int(c['frames'][0]), len(p) - 1)
    return bool(p[m1] >= 1.0 - GOAL_FRAC and abs(p[-1] - 1.0) > GOAL_FRAC)


def moves_after_release(rep, release):
    """At the release start (episode frame `release`) the part is within 10 % of the reference, and after it moves more than 5 %
    of the travel."""
    p, pg = progress(rep)
    r = min(release - int(rep['clip']['frames'][0]), len(p) - 2)
    if abs(p[r] - pg[r]) > GOAL_FRAC:
        return False
    return bool(np.abs(p[r:] - p[r]).max() > MOVE_FRAC)


def release_case(rep, release):
    """A failing replay whose part is lost at the release: it arrives and is lost after the motion, or it moves after the release
    starts."""
    return not passes(rep) and (arrives_then_lost(rep) or moves_after_release(rep, release))


# ------------------------------------------------------------------------------------------------ the release checks
def release_clearance(replay_input, release):
    """Deepest digit point (mm) of the delivered rigid hand (the hand rig at its targets) inside the part placed at its
    reference state, over the release window from the frame at which the wrist has withdrawn WITHDRAW_MM from its release start
    position -> (mm, None), or (None, why) when the replay does not test the release."""
    import json
    from fulldexart.evaluation.metrics.sdf import Grid
    from fulldexart.evaluation.simulation.hand_rig import HandRig
    from fulldexart.evaluation.simulation.scoring import part_poses
    z = replay_input
    meta = json.loads(str(z['meta'])) if not isinstance(z['meta'], dict) else z['meta']
    side = 'R' if meta['active_side'] == 'right' else 'L'
    Q = np.asarray(z[f'hand_{side}_targets'], float)
    n = len(Q)
    r = int(release) - int(meta['frames'][0])
    if r > n - 1:
        return None, 'the clip ends before the release starts'
    if r < 0:
        return None, 'the release starts before the clip'
    # the wrist travel is read to 0.1 mm and the depth to 0.01 mm
    w = [round(float(x), 1) for x in np.linalg.norm(Q[:, :3] - Q[r, :3], axis=1) * 1e3]
    T = range(r, min(n - 1, r + RELEASE_WINDOW) + 1)
    t5 = next((t for t in T if w[t] >= WITHDRAW_MM), None)
    if t5 is None:
        return None, f'the wrist does not withdraw {WITHDRAW_MM:g} mm in the release window'
    rig = HandRig({k[len(f'hand_{side}_'):]: z[k] for k in z if k.startswith(f'hand_{side}_') and not k.endswith('_targets')})
    digit = np.asarray(z[f'hand_{side}_skin_weights']).argmax(1) != 0
    grid = Grid(str(z['part_sdf']))
    P = part_poses(z['axis'], z['pivot'], z['part_T0'], np.asarray(z['q_rel'], float), meta['kind'] == 'revolute')
    deep = max(max(0.0, -round(float(grid.sdf(P[t], rig.vertices(Q[t]))[digit].min()) * 1e3, 2)) for t in range(t5, T[-1] + 1))
    return deep, None


def release_error(run_dir):
    """The part's distance from its goal when the release starts, as a fraction of the prescribed travel (signed), from a run's
    deformable hand simulation; None without a release."""
    z = np.load(Path(run_dir) / 'hand_sim' / 'follow.npz', allow_pickle=True)
    th, tp = np.asarray(z['theta_deg'], float), np.asarray(z['theta_presc_deg'], float)
    rel = np.asarray(z['is_release'], bool)
    if not rel.any():
        return None
    travel = tp[-1] - tp[0] if abs(tp[-1] - tp[0]) > 1e-9 else tp[np.argmax(np.abs(tp - tp[0]))] - tp[0]
    return float((th[int(np.argmax(rel))] - tp[-1]) / travel) if abs(travel) > 1e-9 else None


def release_adopted(run_dir, rep):
    """The release run replaces the trajectory: its replay is possible, its hand leaves the part cleanly and the part is within
    10 % of its goal when the release starts -> (adopted, why, clearance_mm, release_error)."""
    if rep is None or rep.get('excluded'):
        return False, f"no replay of the new run ({(rep or {}).get('excluded')})", None, None
    mm, why = release_clearance(rep['input'], release_frame(run_dir))
    e = release_error(run_dir)
    if mm is None:
        return False, why, None, e
    if abs(e or 0.0) > GOAL_FRAC:
        return False, f'the part is {e:+.3f} of its travel from the goal at the release start', mm, e
    if mm > CLEAR_MM:
        return False, f'the hand is {mm:.2f} mm inside the part after the wrist withdraws', mm, e
    return True, None, mm, e


# ------------------------------------------------------------------------------------------------ the replacement
def over_digit_loads(rep):
    """A digit's peak load exceeds its human bound."""
    pk = rep.get('digit_load_peak_n')
    return bool(pk is not None and any(float(a) > b for a, b in zip(pk, DIGIT_LOAD_N)))


def replacement(runs):
    """The run that replaces a failing trajectory among the alternative runs (dicts with order, passes, repeats, over): the
    passing runs whose pass repeats, within the digit loads first, then by order; None if none."""
    ok = [a for a in runs if a['passes'] and a['repeats']]
    return min(ok, key=lambda a: (a['over'], a['order'])) if ok else None


def _summary(rep):
    if rep is None:
        return None
    return {k: rep.get(k) for k in ('success', 'end_err_frac', 'excluded', 'digit_load_peak_n')}


def _is_push(candidate):
    """A non-prehensile trajectory: a push placement or a grasp of a non-prehensile template."""
    return bool(candidate.get('push')) or C.is_push_grasp(candidate)


def press_pairs(E, result_dirs, candidate):
    """The (template, hand) pairs of the validation results that hold the delivered candidate: every grasp they judged, passing
    or not. The press placement seats the non-prehensile ones and takes the object and its joint from a prehensile one."""
    from fulldexart.grasp_synthesis import validation_report as BR
    name = candidate.get('validated_by') or candidate.get('source')
    f = next((Path(d) / f'eval_{Path(E).name}.json' for d in result_dirs if Path(d).name == name), None)
    if f is None or not f.exists():
        return []
    return sorted({(r['grasp'], r['side']) for r in BR.load([str(f)]).values()})


# ------------------------------------------------------------------------------------------------ the entry
def regenerate(ctx, record, *, candidates, push_candidates, result_dirs, replay, simulate_again, run_with):
    """The replay check of a default-plan record and its generation again (module docstring) -> the kept plan record, with
    record['regeneration'] = {passes, kept ('delivered' / 'release phase' / 'alternative grasp'), replay (the kept run's), why,
    attempts (every run: its replay and decision)}. candidates / push_candidates: the episode's pools (candidates.pool) over
    the validation result folders result_dirs; simulate_again(ctx, record, server, suffix, **body) and run_with(ctx, candidate,
    suffix, server, body): the runner's re-runs."""
    if not record.get('final_run'):
        return dict(record, regeneration=dict(passes=False, kept='delivered', replay=None, why='no simulated run', attempts=[]))
    if replay is None:
        raise RuntimeError('regeneration needs replay(run_dir, fresh=False): the simulation-based evaluation of a pipeline run')
    E = Path(ctx.episode_dir)
    settings, device = ctx.cfg.selection, ctx.device
    rep = replay(record['final_run'])
    attempts = [dict(run='delivered', final_run=str(record['final_run']), replay=_summary(rep))]
    kept, kept_rep, how = record, rep, 'delivered'
    if rep.get('excluded'):
        return _out(kept, kept_rep, how, attempts, f"not replayable: {rep['excluded']}")

    # the release: the hand simulation again, the body kept
    if release_case(rep, release_frame(record['final_run'])):
        again = simulate_again(ctx, record, server=RELEASE_SERVER, suffix='_again', **RELEASE_BODY)
        a = dict(run='release phase', status=again.get('status'), final_run=str(again.get('run_dir')), adopted=False)
        if again.get('status') == 'ok':
            r2 = replay(again['run_dir'])
            ok, why, mm, e = release_adopted(again['run_dir'], r2)
            a.update(replay=_summary(r2), adopted=ok, why=why, clearance_mm=mm, release_error=e)
            if ok:
                sim = record.get('simulation') or {}
                kept = dict(record, final_run=again['run_dir'], report=again.get('report'),
                            simulation=dict(sim, server=dict(sim.get('server') or {}, **RELEASE_SERVER),
                                            options=dict(sim.get('options') or {}, **RELEASE_BODY)))
                kept_rep, how = r2, 'release phase'
        attempts.append(a)
    if passes(kept_rep):
        return _out(kept, kept_rep, how, attempts)

    # alternative grasps
    runs, ran = [], {record['candidate']['candidate']}

    def run(name, candidate, suffix):
        rec = run_with(ctx, candidate, suffix=suffix, server=RELEASE_SERVER, body=RELEASE_BODY)
        ran.add(candidate['candidate'])
        r = replay(rec['final_run']) if rec.get('final_run') else None
        ok = passes(r)
        r2 = replay(rec['final_run'], fresh=True) if ok else None
        a = dict(run=name, order=len(runs), candidate=candidate['candidate'], status=rec.get('status'),
                 final_run=str(rec.get('final_run')), replay=_summary(r), passes=ok, repeats=passes(r2), fresh_replay=_summary(r2),
                 over=bool(r is not None and over_digit_loads(r)))
        runs.append(dict(a, record=rec, rep=r))
        attempts.append(a)
        return a['passes'] and a['repeats']

    def none(name, why):
        attempts.append(dict(run=name, candidate=None, final_run=None, why=why))

    def settled():
        # a repeating pass within the digit loads: no later run can replace it
        return any(a['passes'] and a['repeats'] and not a['over'] for a in runs)

    push = _is_push(record['candidate'])
    if push:
        pairs = press_pairs(E, result_dirs, record['candidate'])
        press, why = None, "no non-prehensile template in the delivered grasp's validation results"
        if any(C.is_push_grasp(dict(variant=None, grasp=g)) for g, _ in pairs):
            placed = ctx.step('push_placement', pairs=pairs, **PRESS)
            why = 'no valid press' if placed.get('status', 'ok') == 'ok' else f"press placement: {placed['status']}"
            if placed.get('status', 'ok') == 'ok' and placed.get('evaluation'):
                presses = C.pool(E, [Path(placed['evaluation']).parent], push=True)
                press = ALT.press_candidate(E, presses, settings, device)['candidate']
        if press is None:
            none('press inside the face', why)
        else:
            run('press inside the face', press, '_press')
    if not settled():
        first = ALT.other_candidate(E, candidates, push_candidates, ran, settings, device, push=push)['candidate']
        if first is None:
            none('other candidate', 'no other valid candidate')
        elif not run('other candidate', first, '_other1'):
            second = ALT.other_candidate(E, candidates, push_candidates, ran, settings, device, push=push)['candidate']
            if second is None:
                none('other candidate, second', 'no other valid candidate')
            else:
                run('other candidate, second', second, '_other2')
    if not push and not settled():
        h = ALT.hooking_first(E, candidates, settings, device)
        if h['replaced'] is not None and h['candidate']['candidate'] not in ran:
            run('hooking first', h['candidate'], '_hook')
    best = replacement(runs)
    if best is not None:
        kept, kept_rep, how = best['record'], best['rep'], 'alternative grasp'
    return _out(kept, kept_rep, how, attempts)


def _out(record, rep, how, attempts, why=None):
    ok = passes(rep)
    if why is None and not ok:
        e = (rep or {}).get('end_err_frac')
        why = 'no replay of the kept run' if e is None else f'the part ends {float(e):.3f} of its travel from the goal'
    return dict(record, regeneration=dict(passes=ok, kept=how, replay=_summary(rep), why=why, attempts=attempts))


def decision(record):
    """(score, decision) of a regenerated record for the episode's attempts: the score's travel is the replay's end score
    (1 - end error), the decision passes when the kept run's replay passes."""
    g = record.get('regeneration') or {}
    rep = g.get('replay') or {}
    e = rep.get('end_err_frac')
    ok = bool(g.get('passes'))
    travel = None if e is None else 1.0 - float(e)
    if travel is not None:          # the attempt passes (attempts.passes) exactly when the replay passes
        travel = max(travel, A.MIN_TRAVEL) if ok else min(travel, float(np.nextafter(A.MIN_TRAVEL, 0.0)))
    score = dict(travel=travel, goal_err=e, hold_mm=None)
    return score, dict(own_pass=ok, hand_in_fixed_body=False, passes=ok, why=[] if ok else [str(g.get('why'))])
