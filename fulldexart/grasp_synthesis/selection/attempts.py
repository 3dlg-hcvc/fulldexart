"""Simulated candidates of an episode: the record the selection consults when it selects again.

Each attempt is one selected candidate run through the pipeline and scored on its own deformable hand simulation: `travel` = 1 -
the part's end error relative to the motion's extent (>= MIN_TRAVEL: the part ends within 10 % of the goal), `hold_mm` = how far
the body's hand is from the simulated hand at the simulation's first frame. A candidate with a failing attempt is never selected
again; once `max_attempts` candidates failed, the selection keeps the best attempt.
"""
import json
import os
import time
from pathlib import Path

MIN_TRAVEL = 0.9
MAX_HOLD_MM = 30.0


def load(path):
    """The episode's attempts ([] without a record)."""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8')).get('attempts') or []
    except (OSError, ValueError):
        return []


def record(path, entry):
    """Append one attempt (an entry with the same candidate / variant / run replaces the older one); returns the attempts."""
    path = Path(path)
    k = lambda a: (a.get('candidate'), a.get('variant'), a.get('run'))  # noqa: E731
    attempts = [a for a in load(path) if k(a) != k(entry)] + [dict(entry, time=entry.get('time') or time.strftime('%F %T'))]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(dict(min_travel=MIN_TRAVEL, max_hold_mm=MAX_HOLD_MM, attempts=attempts), indent=1), encoding='utf-8')
    os.replace(tmp, path)
    return attempts


def passes(a):
    """The part ends within 10 % of the goal and the body holds the simulated hand (hold_mm <= MAX_HOLD_MM, when measured)."""
    t, h = a.get('travel'), a.get('hold_mm')
    return t is not None and float(t) >= MIN_TRAVEL and (h is None or float(h) <= MAX_HOLD_MM)


def why_failed(a):
    w = []
    if a.get('travel') is None or float(a['travel']) < MIN_TRAVEL:
        w.append(f"end score {a.get('travel')} < {MIN_TRAVEL}")
    if a.get('hold_mm') is not None and float(a['hold_mm']) > MAX_HOLD_MM:
        w.append(f"hand held {a.get('hold_mm')} mm > {MAX_HOLD_MM:g} mm")
    return '; '.join(w)


def failed(attempts):
    """{(source, variant, candidate): its best failing attempt} for every candidate with a failing attempt."""
    out = {}
    for a in attempts:
        if not passes(a):
            k = (a.get('source'), a.get('variant'), a.get('candidate'))
            b = out.get(k)
            if b is None or (a.get('travel') or -9) > (b.get('travel') or -9):
                out[k] = a
    return out


def best(attempts):
    """The attempt with the best travel (holding attempts first; ties: the lower sustained digit force), or None."""
    at = [a for a in attempts if a.get('travel') is not None]
    hk = lambda a: a.get('hold_mm') is not None and float(a['hold_mm']) > MAX_HOLD_MM   # noqa: E731
    return min(at, key=lambda a: (hk(a), -float(a['travel']), a.get('p95_digit_n') or 1e9, a.get('peak_digit_n') or 1e9)) if at else None
