"""Lid state of an episode, from its own geometry and motion: does the motion raise a lid from its closed resting stop, or lay a
raised lid down onto it?

The lid's elevation is the angle above the horizontal of the moving part's principal direction, measured in the plane
perpendicular to the hinge (z-up world), at the motion's first and last frame. An opening starts flat (|elevation| <= 25 deg),
not below the base top (the 98th percentile height of the fixed parts above the hinge, minus 3 cm), and ends raised
(|elevation| >= 45 deg); a closing starts raised and ends flat. The hinge must be closer to horizontal than vertical (a door's
swing is not a lid elevation).
"""
import json
from pathlib import Path

import numpy as np

FLAT_DEG, RAISED_DEG, BELOW_M = 25.0, 45.0, 0.03
HINGE_HORIZONTAL_COS = float(np.cos(np.radians(45.0)))


def lid_state(E):
    """dict(lid_open, lid_close, why, elev_start_deg, elev_end_deg, lid_below_base_top_at_start, hinge_tilt_deg)."""
    from scipy.spatial.transform import Rotation as Rot
    from fulldexart.scene import episode_object as EO
    E = Path(E)
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    ob = EO.load_object(E / 'stage3')
    pids = set(int(p) for p in (art.get('affected_pids') or [art.get('actuated_pid')]))
    M = ob['object_world_matrix']
    T1 = np.asarray(art['frames'][-1]['transform_local_yup'], float)
    W1 = M @ T1 @ np.linalg.inv(M)
    rv = Rot.from_matrix(W1[:3, :3]).as_rotvec()
    out = dict(lid_open=False, lid_close=False)
    if np.linalg.norm(rv) < 1e-6:
        out['why'] = 'the motion does not rotate the part (no hinge)'
        return out
    a = rv / np.linalg.norm(rv)
    out['hinge_tilt_deg'] = round(float(np.degrees(np.arcsin(min(1.0, abs(a[2]))))), 1)
    if abs(a[2]) >= HINGE_HORIZONTAL_COS:
        out['why'] = f"hinge {out['hinge_tilt_deg']} deg from horizontal (closer to vertical): not a lid"
        return out
    p = np.linalg.lstsq(np.eye(3) - W1[:3, :3], W1[:3, 3], rcond=None)[0]
    L = np.concatenate([v for q, (v, f) in ob['part_world'].items() if int(q) in pids])
    B = [v for q, (v, f) in ob['part_world'].items() if int(q) not in pids]
    B = np.concatenate(B) if B else np.zeros((0, 3))
    L1 = (W1[:3, :3] @ L.T).T + W1[:3, 3]
    e2 = np.array([0, 0, 1.]) - a[2] * a
    e2 /= np.linalg.norm(e2)
    e1 = np.cross(e2, a)

    def elev(X):
        d = X - p
        q = np.c_[d @ e1, d @ e2]
        c = q - q.mean(0)
        ev, evec = np.linalg.eigh(c.T @ c)
        v = evec[:, -1]
        if q.mean(0) @ v < 0:
            v = -v
        return float(np.degrees(np.arctan2(v[1], max(abs(v[0]), 1e-9)))), q
    el0, q0 = elev(L)
    el1, _ = elev(L1)
    zb = float(np.percentile((B - p) @ e2, 98)) if len(B) else 0.
    below = bool(float(np.median(q0[:, 1])) < zb - BELOW_M)
    out.update(elev_start_deg=round(el0, 1), elev_end_deg=round(el1, 1), lid_below_base_top_at_start=below)
    flat0, raised1 = abs(el0) <= FLAT_DEG, abs(el1) >= RAISED_DEG
    out['lid_open'] = bool(flat0 and raised1 and not below)
    out['lid_close'] = bool(abs(el0) >= RAISED_DEG and abs(el1) <= FLAT_DEG)
    out['why'] = ('a lid raised from its resting stop: flat at the start (|%.1f| <= %g deg), raised to |%.1f| >= %g deg' % (el0, FLAT_DEG, el1, RAISED_DEG)
                  if out['lid_open'] else
                  'a lid laid down onto its resting stop: raised at the start (|%.1f| >= %g deg), flat at the end (|%.1f| <= %g deg)' % (el0, RAISED_DEG, el1, FLAT_DEG)
                  if out['lid_close'] else
                  '; '.join(x for x in (None if flat0 else f'not flat at the start (|{el0:.1f}| > {FLAT_DEG:g} deg)',
                                        None if raised1 else f'not raised (|{el1:.1f}| < {RAISED_DEG:g} deg)',
                                        'lid below the base top at the start' if below else None) if x) + ' (and not a closing lid)')
    return out
