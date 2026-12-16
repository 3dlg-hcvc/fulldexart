"""The order in which candidates are simulated when none passes every check.

The checks predict whether a grasp will move the part; the deformable hand simulation decides. So when no candidate is valid, the
ones that miss the checks by least run. Every check runs on every candidate, the grasps the validation turned down included, and
a failed check counts by how far it misses, in units of its own bound:
  contact     (prehensile) the best finger's drive below LIGHT_DRIVE_MIN or, where the part must be lifted, the smaller of the
              squeeze's and the best finger's shortfall, whichever is larger; (non-prehensile) the best finger's drive below
              STICK; both in units of STICK;
  sweep       the deepest hand point in another part, the floor or a still scene solid past SWEEP_MAX_MM;
  wrist       the wrist excess past WRIST_MAX_DEG;
  validation  the violation of the grasp validation over VIOLATION_MM.
Grasps the validation accepts come first, then those whose contacts can move the part, then by the contact shortfall, then by the sum
of the others (ties: the body-aware ranking). The grasp templates take turns over the episode's attempts: the best candidate of every
template, then the second of every template, so a further attempt is another kind of grasp.
"""
from .checks import LIGHT_DRIVE_MIN, STICK, SWEEP_MAX_MM, WRIST_MAX_DEG

VIOLATION_MM = 1.5            # the grasp validation's pad bound
NO_STANCE = 1000.0            # no clear stance faces the grasp: after every candidate that has one


def contact_shortfall(f, push):
    """How far the contacts are from moving the part, in units of STICK (0: the contact check passes)."""
    if f.get('grip_ok'):
        return 0.0
    best = f.get('grip_best')
    if best is None:                                  # no contact on the part, or contacts that do not move with it
        return (1.0 + STICK) / STICK
    if push:
        return max(0.0, STICK - best) / STICK
    lift = min(max(0.0, -f['grip_squeeze']), max(0.0, STICK - best)) if f.get('grip_lift') else 0.0
    return max(max(0.0, LIGHT_DRIVE_MIN - best), lift) / STICK


def other_shortfall(f):
    """The sum of the other checks' shortfalls, each in units of its bound."""
    sweep = max(f['sweep_mm'], f.get('sweep_scene_mm') or 0.0)
    wrist = f.get('wrist_excess_deg')
    return (max(0.0, sweep - SWEEP_MAX_MM) / SWEEP_MAX_MM
            + (NO_STANCE if wrist is None else max(0.0, wrist - WRIST_MAX_DEG) / WRIST_MAX_DEG)
            + (0.0 if f.get('accepted', True) else max(0.0, f.get('violation') or 0.0) / VIOLATION_MM))


def order(cands, is_push, tried):
    """The candidates (every check run on each) in the order they are simulated; is_push(f): a non-prehensile candidate; tried:
    {grasp template: how many of its candidates failed}."""
    for f in cands:
        f['contact_shortfall'] = round(float(contact_shortfall(f, is_push(f))), 3)
        f['other_shortfall'] = round(float(other_shortfall(f)), 3)

    def key(f):
        nll = f.get('nll_best')
        return (not f.get('accepted', True), not f.get('grip_ok'), f['contact_shortfall'], f['other_shortfall'], nll is None, nll or 0.0,
                f.get('violation') or 0.0)
    ranked, turn, out = sorted(cands, key=key), {g: n - 1 for g, n in tried.items()}, []
    for i, f in enumerate(ranked):
        t = turn[f['grasp']] = turn.get(f['grasp'], -1) + 1
        out.append((t, i, f))
    return [f for _, _, f in sorted(out, key=lambda x: x[:2])]
