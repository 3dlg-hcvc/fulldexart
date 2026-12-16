"""The motion ends where the simulated part stops.

The deformable hand simulation of a body pass shows where the part stops being manipulated: the grip lets go of the part (a side
of the grip loses contact while the part stands still), or the part makes no progress toward its planned motion. The body motion
is then generated again with the part motion ending at the simulated part's value there, so the hand does not continue the
manipulation without the part. A part that completes its planned travel has no stop.

  stop_point(report)                    the stop of a simulation record (report.json), or None
  cut(articulation, frac)               the part motion ending at a fraction of its travel
  replan_stop(report, articulation, out) both, written to out/stop.json and out/articulation_state.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

TOUCH_N = 0.25       # N: a finger group below this normal force is off the part
HOLD = 6             # manipulation frames a side stays off before the grip counts as lost
STILL_DEG = 1.0      # deg: the part moves less than this over those frames
TAIL_FRAC = 0.97     # a loss with less than 3 % of the planned travel left is not a stop
MIN_FRAC = 0.03      # a grasp that never moved the part still keeps this share of the travel (the attempt)
OPPOSING = [['thumb'], ['index', 'middle', 'ring', 'little']]   # the opposing sides of the grip, by finger group


def stop_point(report, touch_n=TOUCH_N, hold=HOLD, still_deg=STILL_DEG, tail_frac=TAIL_FRAC):
    """None when the manipulation runs to its end, else dict(frame, theta_deg, theta_presc_deg, theta0_deg, frac_sim, frac_presc,
    reason). report: the simulation record (report.json path or its dict); its frames outside approach and release are the
    manipulation frames. Two tests, in this order:
      progress   with p the planned share of the travel and q the part's, the part is left behind when q < 0.25 p once p >= 0.25,
                 q < 0.5 p once p >= 0.75, or it has gone back by 8 % of the travel; the stop is the frame of its furthest progress;
      grip lost  every finger group of one opposing side below touch_n for `hold` frames, with the part moving less than still_deg
                 over them (or every digit and the palm off); the stop is the first of those frames."""
    r = json.loads(Path(report).read_text(encoding='utf-8')) if not isinstance(report, dict) else report
    F = r['frames']
    opp = (r.get('meta') or {}).get('opposing') or OPPOSING
    C = [f for f in F if not f.get('approach') and not f.get('release')]
    if len(C) < hold + 2:
        return None
    q0p, q0 = C[0].get('theta_presc_deg') or 0., C[0].get('theta_deg') or 0.
    tot_p = max(abs((f.get('theta_presc_deg') or 0.) - q0p) for f in C)
    if tot_p < 1e-6:
        return None

    def side_n(f, groups):
        g = f.get('groups') or {}
        return sum(float((g.get(k) or {}).get('normal_n') or 0.) for k in groups)

    def any_side_off(f):
        return any(side_n(f, s_) < touch_n for s_ in opp)

    def all_off(f):
        # every digit in contact and the palm count: a push carried by a digit outside the opposing groups is not a lost contact
        return sum(float((v or {}).get('normal_n') or 0.) for v in (f.get('groups') or {}).values()) < touch_n

    # a part that completes the planned travel (same direction, at least tail_frac of it) is not left behind
    q_end = C[-1].get('theta_deg') or 0.
    q_end_p = C[-1].get('theta_presc_deg') or 0.
    if (q_end - q0) * (q_end_p - q0p) > 0 and abs(q_end - q0) / tot_p >= tail_frac:
        return None
    # progress toward the plan: also catches a press that holds its force on a part that does not move, and a part running back
    sgn = 1.0 if (C[-1].get('theta_presc_deg') or 0.) >= q0p else -1.0
    run = 0.0
    for f in C:
        p_ = sgn * ((f.get('theta_presc_deg') or 0.) - q0p) / tot_p
        q_ = sgn * ((f.get('theta_deg') or 0.) - q0) / tot_p
        if q_ > run:
            run = q_
        if (p_ >= 0.25 and q_ < 0.25 * p_) or (p_ >= 0.75 and q_ < 0.5 * p_) or (run - q_ >= 0.08):
            # the furthest the part gets in the whole run (a slow part keeps moving after the test fires)
            qs_ = [sgn * ((g.get('theta_deg') or 0.) - q0) / tot_p for g in C]
            s_ = C[max(range(len(C)), key=lambda k: qs_[k])]
            return dict(frame=int(s_['frame']), theta_deg=float(s_.get('theta_deg') or 0.),
                        theta_presc_deg=float(s_.get('theta_presc_deg') or 0.), theta0_deg=float(q0),
                        frac_sim=abs((s_.get('theta_deg') or 0.) - q0) / tot_p,
                        frac_presc=abs((s_.get('theta_presc_deg') or 0.) - q0p) / tot_p,
                        reason='no progress toward the plan (plan %.0f %%, part %.0f %%, furthest %.0f %%, at frame %d)'
                               % (100 * p_, 100 * q_, 100 * run, int(f['frame'])))
    for i in range(1, len(C) - hold + 1):
        win = C[i:i + hold]
        if all(any_side_off(f) for f in win):
            th = [f.get('theta_deg') or 0. for f in win]
            if max(th) - min(th) <= still_deg or all(all_off(f) for f in win):
                done_p = abs((C[i].get('theta_presc_deg') or 0.) - q0p) / tot_p
                if done_p >= tail_frac:
                    return None
                return dict(frame=int(C[i]['frame']), theta_deg=float(C[i].get('theta_deg') or 0.),
                            theta_presc_deg=float(C[i].get('theta_presc_deg') or 0.), theta0_deg=float(q0),
                            frac_sim=abs((C[i].get('theta_deg') or 0.) - q0) / tot_p, frac_presc=done_p,
                            reason='grip lost (a side below %.2f N for %d frames)' % (touch_n, hold))
    return None


def cut(articulation, frac, min_frac=MIN_FRAC, source=None):
    """The part motion (articulation_state.json format) ending at `frac` of its value range: frames past the stop are dropped, the
    last kept frame is interpolated to exactly the stop value (rotation slerp, translation lerp between its neighbours), and
    timing.replan marks the motion as the first part of the planned one (the body motion maps it onto the hand path by part
    state). -> (cut articulation, summary)."""
    d = articulation
    fr = d['frames']
    v = np.array([float(f['value']) for f in fr])
    v0, v1 = v[0], v[-1]
    frac_req = frac
    frac = float(np.clip(max(frac, min_frac), 0., 1.))
    target = v0 + frac * (v1 - v0)
    s = np.sign(v1 - v0) if v1 != v0 else 1.
    prog = (v - v0) * s
    tgt = (target - v0) * s
    k = int(np.searchsorted(prog, tgt))            # first frame at / past the target (values are monotone along the motion)
    k = max(1, min(k, len(fr) - 1))
    lo, hi = fr[k - 1], fr[k]
    den = (float(hi['value']) - float(lo['value']))
    w = 0. if abs(den) < 1e-12 else float(np.clip((target - float(lo['value'])) / den, 0., 1.))
    T0, T1 = np.asarray(lo['transform_local_yup'], float), np.asarray(hi['transform_local_yup'], float)
    rot = Slerp([0., 1.], R.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))([w]).as_matrix()[0]
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = (1 - w) * T0[:3, 3] + w * T1[:3, 3]
    last = dict(hi, frame=k, value=float(target), transform_local_yup=T.tolist())
    if 'translation_value' in lo and 'translation_value' in hi:
        last['translation_value'] = float((1 - w) * float(lo['translation_value']) + w * float(hi['translation_value']))
    out = dict(d)
    out['frames'] = [dict(f) for f in fr[:k]] + [last]
    tm = dict(d.get('timing') or {})
    tm.update(frames=len(out['frames']), duration_s=len(out['frames']) / float(d.get('fps', 30.) or 30.),
              replan=dict(src=str(source), frac=frac, frac_requested=frac_req, value_end=float(target), value_full=float(v1),
                          note='the motion ends where the simulated part stops'))
    out['timing'] = tm
    summary = dict(frames=len(out['frames']), frames_full=len(fr), value_start=float(v0), value_end=float(target),
                   value_full=float(v1), frac=frac)
    return out, summary


def replan_stop(report, articulation, out):
    """The stop of a simulation record and, when there is one, the episode's part motion cut at the simulated part's value there.
    Writes out/stop.json (and out/articulation_state.json with a stop; the episode's own file is never written).
    -> dict(status 'ok', stop (bool), articulation_override (the cut motion, or None), point)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    st = stop_point(report)
    rec = dict(report=str(report), articulation=str(articulation), stop=st)
    if st is None:
        (out / 'stop.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
        return dict(status='ok', stop=False, articulation_override=None, point=None)
    frac = round(float(st['frac_sim']), 6)             # the cut fraction to 6 decimals
    art, summary = cut(json.loads(Path(articulation).read_text(encoding='utf-8')), frac, source=articulation)
    (out / 'articulation_state.json').write_text(json.dumps(art), encoding='utf-8')
    rec['cut'] = summary
    (out / 'stop.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return dict(status='ok', stop=True, articulation_override=str(out / 'articulation_state.json'), point=st)
