"""The closed hand for the placement checks, closed as a grip closes.

Per finger, by where it is at the placement over its flexion sweep (-OPEN_DEG..CURL_MAX_DEG about its flexion axes, 1 deg
steps; touching = within 0.5 mm of the part, inside it, or the object field within 0.5 mm):
  obstacle   inside the rest of the object deeper than the placement check allows (its own measure and rounding: the
             field's penetration > 2 mm) -- the door behind a handle the open hand's straight fingers reach into. A finger
             with painted pads takes the bend nearest the placement's (either way, within the bound) that clears it --
             nothing of it deeper than the allowance -- with its pads on the part and their centre within TOWARD_MM of
             where the placement put them ('toward'); without such a bend, and for a finger without painted pads, it is
             opened until clear and curled to its first touch ('opened', 'fb-opened' for a finger with pads), or stays as
             placed when flexion never frees it ('stuck', 'fb-stuck')
  rests      touching, at most a press deep (1.5 mm, a pad's compression): already holding, stays as placed
  inside     deeper in the grasped part: a finger with painted pads goes to the pose nearest its placement where its pads
             land on the part within TOWARD_MM of the placement's and nothing of it is deeper than a press (stays when
             there is none); one without pads is opened until clear and curled to its first touch
  free       curls to its first touch; a finger with painted pads that touches nothing over the sweep stays as placed
             (it is the grasp's finger, placed by the chord closing); one without pads curls to its first touch (to
             CURL_MAX_DEG)
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

PRESS_MM = 1.5                   # a pad's compression: a finger this deep in the part rests on it
OBSTACLE_MM = 2.                 # the placement check's allowance in the rest of the object (penetration > 2 mm)
NEAR = 0.0101                    # the farthest part distance the closing uses (10 mm: inside tests), with a margin
OPEN_DEG = 20.                   # the sweep's opening end per joint
CURL_MAX_DEG = 20.               # the sweep's closing end per joint
TOWARD_MM = 10.                  # a finger with painted pads moves its pads at most this far to clear an obstacle


def sweep(hc, params):
    """Every finger vertex's touch flag over the flexion sweep, its depth, the part-touch flags, the placement's penetration
    of the object as the placement check measures it, and the finger vertices' positions (n_curls, n, 3)."""
    from fulldexart.grasp_synthesis.validation_geometry import gwn
    hp0 = np.asarray(params['hand_pose'], float).reshape(15, 3)
    R0 = Rot.from_rotvec(hp0)
    curls = np.radians(np.arange(-OPEN_DEG, CURL_MAX_DEG + 0.1, 1.))
    k0 = int(np.argmin(np.abs(curls)))
    poses = np.zeros((len(curls), 15, 3))
    for k, c in enumerate(curls):
        poses[k] = (R0 * Rot.from_rotvec(hc.axes * c)).as_rotvec()
    fv = np.concatenate(hc.vsets)
    V = hc._forward(params, poses.reshape(len(curls), 45))[:, fv]
    P = V.reshape(-1, 3)
    # only distances up to NEAR matter (touch 0.5 mm, inside tests and depths within 10 mm): the bounded query returns inf
    # beyond it and prunes the KD search, which unbounded walks most of a dense surface tree for points far from the part
    d = hc.tree.query(P, distance_upper_bound=NEAR)[0]
    touch = d <= 0.5e-3
    inside = np.zeros(len(P), bool)
    near = np.flatnonzero(d <= 0.01)
    if len(near):
        inside[near] = gwn(P[near], hc.PV, hc.PF, device=hc.device) > 0.5
    touch |= inside
    depth = np.where(inside, d, 0.)
    pen_gate = np.zeros(len(fv))
    if hc.field is not None:
        with torch.no_grad():
            sd = hc.field.signed_distance(torch.as_tensor(P, dtype=torch.float32, device=hc.device)).cpu().numpy()
            pen_gate = hc.field.penetration(torch.as_tensor(V[k0], dtype=torch.float32, device=hc.device), 0.).cpu().numpy() * 1000
        touch |= sd <= 0.5e-3
        depth = np.maximum(depth, -sd)
    part_touch = ((d <= 0.5e-3) | (inside & (d <= PRESS_MM * 1e-3))).reshape(len(curls), len(fv))
    return (poses, curls, k0, touch.reshape(len(curls), len(fv)), depth.reshape(len(curls), len(fv)) * 1000, part_touch,
            np.asarray(pen_gate, float), np.asarray(V, float))


def pads_near(Vsw, sl, pl, k0):
    """Per sweep pose, whether the finger's painted pads' centre is within TOWARD_MM of the seat's (k0)."""
    c = Vsw[:, sl][:, pl].mean(1)
    return np.linalg.norm(c - c[k0], axis=1) <= TOWARD_MM * 1e-3


def toward(Vsw, sl, pl, depth_all, part_touch, curls, k0, lo=0):
    """The sweep index nearest the seat's (k0; from lo on) where nothing of the finger is deeper than the
    gate's allowance, its pads touch the part and stay within TOWARD_MM; None when there is none."""
    ok = np.flatnonzero((depth_all[:, sl].max(1) <= OBSTACLE_MM) & part_touch[:, sl][:, pl].any(1) & pads_near(Vsw, sl, pl, k0))
    ok = ok[ok >= lo]
    return int(ok[np.argmin(np.abs(curls[ok] - curls[k0]))]) if len(ok) else None


def close(hc, params, pins):
    """(hand_pose (45,), curl per finger deg, why per finger) of the placed hand `params` closed with the pair's painted pads
    `pins` (hand vertex ids) -- see the module docstring."""
    poses, curls, k0, touch, depth_all, part_touch, pen_gate, Vsw = sweep(hc, params)
    out, curl, why, o = np.asarray(params['hand_pose'], float).reshape(15, 3).copy(), [], [], 0
    for fi, vs in enumerate(hc.vsets):
        sl = slice(o, o + len(vs)); o += len(vs)
        t = touch[:, sl].any(1)
        dmax = float(depth_all[k0, sl].max())
        pinned = bool(np.isin(vs, pins).any())
        k, w = None, None
        obstacle = round(float(pen_gate[sl].max()), 1) > OBSTACLE_MM
        kt = toward(Vsw, sl, np.isin(vs, pins), depth_all, part_touch, curls, k0) if obstacle and pinned else None
        if kt is not None:                                               # the bend nearest the placement's that clears it
            k, w = kt, 'toward'
        elif obstacle:                                                   # an obstacle: opened first
            clear = np.flatnonzero(~t[:k0 + 1])
            if len(clear):
                start = int(clear[-1]); hit = np.flatnonzero(t[start + 1:])
                k, w = (start + 1 + int(hit[0]) if len(hit) else len(curls) - 1), 'opened'
            else:
                k, w = k0, 'stuck'
            if pinned:                                                   # no bend clears it with the pads near
                w = 'fb-' + w
        elif t[k0] and dmax <= PRESS_MM:
            k, w = k0, 'rests'
        elif t[k0]:
            if pinned:
                pl = np.isin(vs, pins)
                okm = part_touch[:, sl][:, pl].any(1) & (depth_all[:, sl].max(1) <= PRESS_MM)
                okm = okm & pads_near(Vsw, sl, pl, k0)                   # the pads stay near the placement's
                ok = np.flatnonzero(okm)
                k, w = (int(ok[np.argmin(np.abs(curls[ok]))]), 'pads') if len(ok) else (k0, 'stays')
        else:
            hit = np.flatnonzero(t[k0 + 1:])
            if len(hit):
                k, w = k0 + 1 + int(hit[0]), 'curls'
            elif pinned:
                k, w = k0, 'misses'
        if k is None:                                                    # opened until clear, curled to its first touch
            start = k0
            if t[k0]:
                clear = np.flatnonzero(~t[:k0 + 1])
                start = int(clear[-1]) if len(clear) else 0
            hit = np.flatnonzero(t[start + 1:])
            k = start + 1 + int(hit[0]) if len(hit) else len(curls) - 1
            w = 'inside' if t[k0] else 'free'
            if t[start]:
                k, w = start, 'never-clear'
        out[fi * 3:fi * 3 + 3] = poses[k, fi * 3:fi * 3 + 3]
        curl.append(round(float(np.degrees(curls[k])), 1)); why.append(f'{w}{dmax:.1f}')
    return out.reshape(45), curl, why
