"""Simulation validation of a selected grasp candidate, on the pipeline's own output.

Two checks:
  own simulation   the deformable hand simulation moves the part to within 10 % of the recorded goal (end score = 1 - end error
                   / the recorded extent >= 0.9) and the body holds the simulated hand (at the simulation's first frame the body's
                   hand is at most 30 mm from the simulated hand);
  fixed body       the delivered hand (the evaluation's hand rig posed at the exported targets) stays out of the object's fixed
                   body: over the frames where the hand touches the part (every second frame), a hand deeper than 1 mm inside the
                   fixed body on 3 or more frames fails.
A failing candidate is recorded in the episode's attempts (an attempt inside the fixed body is recorded without an end score) and
the grasp selection selects again without it.
"""
import json
from pathlib import Path

import numpy as np

DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
RIG_DIGITS = ('palm', 'index', 'middle', 'pinky', 'ring', 'thumb')     # the hand rig's link groups: palm, then MANO finger order
INSIDE_MM = 1.0
INSIDE_FRAMES = 3


def own_simulation(hand_sim, start_value, goal_value):
    """End score, hold and digit forces of one deformable hand simulation folder (follow.npz, report.json) against the episode's
    start and goal joint values (rad / m; ParaHome: the recorded clip, scene episodes: the scenario): travel = 1 - |end - goal| /
    |goal - start| in the simulation's units (deg / mm); {'error': ...} without a result."""
    from fulldexart.grasp_synthesis.selection.attempts import MAX_HOLD_MM
    hs = Path(hand_sim)
    if not (hs / 'follow.npz').exists() or not (hs / 'report.json').exists():
        return dict(error=f'no simulation result in {hs}')
    z = np.load(hs / 'follow.npz', allow_pickle=True)
    th, pr = np.asarray(z['theta_deg'], float), np.asarray(z['theta_presc_deg'], float)
    approach, release = np.asarray(z['is_approach']).astype(bool), np.asarray(z['is_release']).astype(bool)
    ct = ~(approach | release)
    if not ct.any():
        return dict(error='no contact segment')
    report = json.loads((hs / 'report.json').read_text(encoding='utf-8'))
    d = pr[ct][-1] - pr[ct][0]
    travel_contact = float((th[ct][-1] - th[ct][0]) / d) if abs(d) > 1e-9 else None
    jf = (report.get('meta') or {}).get('joint_frame') or {}
    unit = (lambda x: float(np.degrees(x))) if jf.get('kind', 'revolute') == 'revolute' else (lambda x: 1000.0 * float(x))
    g, s = unit(goal_value), unit(start_value)
    if abs(g - s) > 1e-9:
        goal_err = float(abs(th[-1] - g) / abs(g - s))
    else:
        ext = pr[int(np.argmax(np.abs(pr - pr[0])))] - pr[0]
        goal_err = float(abs(th[-1] - pr[-1]) / abs(ext)) if abs(ext) > 1e-9 else None
    travel = None if goal_err is None else 1.0 - goal_err
    hold = None
    if approach[0]:
        hold = 0.0
    else:
        try:
            pmr = json.loads((hs.parent / 'prior_motion_report.json').read_text(encoding='utf-8'))
            hold = ((pmr.get('layout_fixed') or {}).get('start_arm') or {}).get('hand_error_max_mm')
        except (OSError, ValueError):
            hold = None
    mv = np.abs(np.gradient(pr)) > 1e-3
    fr = report.get('frames') or []
    N = np.array([[float(((r.get('groups') or {}).get(g_) or {}).get('normal_n') or 0.0) for g_ in DIGITS + ('palm',)] for r in fr]) \
        if fr else np.zeros((0, len(DIGITS) + 1))
    m = mv[:len(N)] if len(mv) >= len(N) else np.r_[mv, np.zeros(len(N) - len(mv), bool)]
    press = N[:, :len(DIGITS)].max(1) if len(N) else np.zeros(0)
    out = dict(travel=None if travel is None else round(travel, 3), goal_err=None if goal_err is None else round(goal_err, 3),
               travel_contact=None if travel_contact is None else round(travel_contact, 3),
               hold_mm=None if hold is None else round(float(hold), 1), max_hold_mm=MAX_HOLD_MM,
               lag_max=round(float(np.abs(pr[ct] - th[ct]).max()), 1),
               touch_moving=round(float(np.mean(press[m[:len(press)]] > 0.25)), 2) if len(press) and m.any() else None)
    if len(N):
        mx = N.max(0)
        p95 = np.percentile(N[m], 95, axis=0) if m.any() else np.zeros(N.shape[1])
        i, j = int(np.argmax(mx[:len(DIGITS)])), int(np.argmax(p95[:len(DIGITS)]))
        out.update(peak_digit_n=round(float(mx[i]), 1), peak_digit=DIGITS[i], p95_digit_n=round(float(p95[j]), 1), p95_digit=DIGITS[j],
                   per_digit_n={g_: dict(p95=round(float(p95[k]), 1), max=round(float(mx[k]), 1)) for k, g_ in enumerate(DIGITS)},
                   palm_peak_n=round(float(mx[-1]), 1))
    return out


def fixed_body_penetration(replay_input, contacts, step=2):
    """The delivered hand against the object's fixed body: replay_input = the evaluation's simulation input of the prediction
    (replay_inputs.build: per side the hand rig and its targets, base_sdf, base_T), contacts = the per-frame contact counts of its
    replay. Per side, every `step`-th frame from the first to the last frame in contact, the signed distance (mm) of each digit's
    deepest skin vertex to the fixed body; the side with the deepest point -> dict(side, deepest_mm, digit, frames (deeper than
    INSIDE_MM), of), None without contact frames."""
    from fulldexart.evaluation.metrics.sdf import Grid
    from fulldexart.evaluation.simulation.hand_rig import HandRig
    z = replay_input
    c = np.asarray(contacts)
    fr = np.nonzero(c > 0)[0]
    if not len(fr):
        return None
    grid, T = Grid(str(z['base_sdf'])), np.asarray(z['base_T'], float)
    best = None
    for side in ('L', 'R'):
        if f'hand_{side}_targets' not in z:
            continue
        rig = HandRig({k[len(f'hand_{side}_'):]: z[k] for k in z if k.startswith(f'hand_{side}_')})
        Q = np.asarray(z[f'hand_{side}_targets'], float)
        link = np.asarray(z[f'hand_{side}_skin_weights']).argmax(1)
        dig = np.where(link == 0, 0, (link - 1) // 3 + 1)
        D = np.array([[grid.sdf(T, rig.vertices(Q[i]))[dig == k].min() * 1000 for k in range(len(RIG_DIGITS))]
                      for i in range(fr[0], min(fr[-1] + 1, len(Q)), step)])
        if best is None or D.min() < best[1].min():
            best = (side, D)
    if best is None:
        return None
    side, D = best
    k = int(np.argmin(D.min(0)))
    return dict(side=side, deepest_mm=round(float(D.min()), 1), digit=RIG_DIGITS[k], frames=int((D.min(1) < -INSIDE_MM).sum()), of=len(D))


def validate(score, penetration):
    """The validation decision of a candidate from its own simulation score and its fixed-body penetration."""
    from fulldexart.grasp_synthesis.selection import attempts as A
    own = bool(A.passes(score))
    inside = bool(penetration and penetration['frames'] >= INSIDE_FRAMES)
    why = [] if own else [str(A.why_failed(score))]
    if inside:
        why.append(f"hand inside the fixed body: {penetration['digit']} {penetration['deepest_mm']} mm, "
                   f"{penetration['frames']} / {penetration['of']} frames")
    return dict(own_pass=own, hand_in_fixed_body=inside, passes=own and not inside, why=why)


def attempt_record(candidate, score, decision, run):
    """The attempt entry of a validated candidate (an attempt inside the fixed body carries no end score: it counts as failed)."""
    a = {k: v for k, v in score.items() if k != 'error'}
    a.update(candidate=candidate['candidate'], source=candidate['source'], variant=candidate['variant'], grasp=candidate['grasp'],
             side=candidate['side'], run=str(run), own_travel=score.get('travel'), validation=decision['why'])
    if decision['hand_in_fixed_body']:
        a['travel'] = None
    return a
