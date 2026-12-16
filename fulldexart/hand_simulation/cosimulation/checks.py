"""Checks of a planned approach or release against the simulated contact, and the state they compare.

A plan is simulated frame by frame: a finger group whose contact force exceeds its ceiling, or which enters the part deeper than
in the grip, is a failure; where a planned pose fails, the planner lifts it and tries again, and the plan with the least excess
is kept. The same check runs on every simulated release frame.
"""

import json
import time
from pathlib import Path

import numpy as np

from fulldexart.hand_simulation.cosimulation.hand_fit import M_LEFT, _hand
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS

TOL_N, TOL_D = (0.05, 0.01)
DIG = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')


def user_caps():
    """The contact force ceiling per finger group (N)."""
    c = dict(thumb=25.0, finger=15.0, palm=40.0)
    for kv in ['']:
        if '=' in kv:
            k_, v_ = kv.split('=', 1)
            c[k_.strip()] = float(v_)
    return c


def over_caps(groups):
    """The finger groups whose contact force exceeds its ceiling, with the excess (N)."""
    c = user_caps()
    out = {}
    for g, v in (groups or {}).items():
        n = float((v or {}).get('normal_n') or 0.0)
        cap = c['thumb'] if g == 'thumb' else c['palm'] if g == 'palm' else c['finger']
        if n > cap:
            out[g] = round(n - cap, 2)
    return out


def digit_depths(st, verts, pose_p):
    """Per finger group, how deep its skin is inside the part (mm; negative: clear)."""
    R_p, t_p = (np.asarray(pose_p[0], float), np.asarray(pose_p[1], float))
    d = st._part_sdf_np((np.asarray(verts, float) - t_p) @ R_p)
    return {g: round(max(0.0, -float(d[ix].min())) * 1000.0, 4) for g, ix in st._digit_vertex_groups().items() if len(ix)}


def _n(groups, g):
    return float(((groups or {}).get(g) or {}).get('normal_n') or 0.0)


def frame_state(st, groups, verts, pose_p):
    """The contact state a check compares: each group's force and depth."""
    dep = digit_depths(st, verts, pose_p)
    return {g: (_n(groups, g), float(dep.get(g, 0.0))) for g in DIG}


def frame_check(groups, state, prev):
    """The groups of a frame that fail: over their force ceiling with the force or the depth growing since the previous
    frame. Returns {group: excess}."""
    c = user_caps()
    bad = {}
    for g in DIG:
        n = _n(groups, g)
        cap = c['thumb'] if g == 'thumb' else c['palm'] if g == 'palm' else c['finger']
        if n <= cap:
            continue
        if prev is not None and g in prev and (n <= prev[g][0] + TOL_N) and (state[g][1] <= prev[g][1] + TOL_D):
            continue
        bad[g] = round(n - cap, 2)
    return bad


def grip_state(st):
    """The grip's contact state: each group's force and depth when the release starts."""
    try:
        row, out_f = st.rows[-1]
        return frame_state(st, row.get('groups') or {}, out_f['mano_vertices_deformed'], st.joint.pose(float(st.theta_prev)))
    except Exception:
        return None


def _tk(st):
    return st.ST.Tracker(sdf=st.sdf, is_rhand=st.is_r, scale=st.scale, mu=st.mu)


def check_frames(st, tk, frames, pose_p):
    """A sequence of hand poses checked frame by frame, the stick history carried along and the part where the plan
    has it: the groups that fail per frame, and the largest excess."""
    fails, worst = ([], 0.0)
    sref = grip_state(st)
    for f, go, tr, hp in frames:
        ev = tk.evaluate(_hand(go, hp, tr), part_pose=pose_p)
        s_ = frame_state(st, ev['groups'], ev['mano_vertices_deformed'], pose_p)
        ov = frame_check(ev['groups'], s_, sref)
        sref = s_
        if ov:
            fails.append((int(f), ov))
            worst = max(worst, max(ov.values()))
    return dict(ok=not fails, fails=fails, excess=round(worst, 2), n=len(frames))


def planned_release_poses(st, cand, K, f0, f1, body_root, goal_hand, J0m):
    """The release plan as (frame, root, fingers) up to the join, then the body's motion to the window's end."""
    Rot = st.Rot
    fr = []
    for k in range(1, K + 1):
        fr.append(
            (
                f0 + k,
                Rot.from_matrix(np.asarray(cand['root_R'][k], float)).as_rotvec(),
                np.asarray(cand['root_p'][k], float) - J0m,
                np.asarray(cand['hand_pose'][k], float).reshape(15, 3),
            )
        )
    for f in range(f1 + 1, int(st.m1) + int(st.release_frames)):
        Rj, pj = body_root(f)
        fr.append(
            (
                f,
                Rot.from_matrix(np.asarray(Rj, float)).as_rotvec(),
                np.asarray(pj, float) - J0m,
                np.asarray(goal_hand(f), float).reshape(15, 3),
            )
        )
    return fr


def check_release_plan(st, res, K, f0, f1, late, body_root, goal_hand, J0m, pose_p, tk, lift=None):
    """The planner's release candidates simulated and checked: the one with the least excess becomes the plan.
    Returns the check's record; the planner lifts the failing groups and plans again (lift_after_check)."""
    t0 = time.perf_counter()
    cands = res.get('cands') or [
        dict(
            name=res['chosen'],
            root_R=res['root_R'],
            root_p=res['root_p'],
            hand_pose=res['hand_pose'],
            unclear=bool(res['unclear']),
            over=bool(res['rate_ratio'] > 1.05),
            rate=float(res['rate_ratio']),
            units=0,
            motion=0.0,
            cross=float(res.get('cross_share', 0.0)),
        )
    ]
    rec, best = ([], None)
    for c in cands:
        chk = check_frames(st, tk, planned_release_poses(st, c, K, f0, f1, body_root, goal_hand, J0m), pose_p)
        key = (
            (1000000.0 if bool(c['unclear']) or late else 0.0) + float(chk['excess']),
            bool(c['over']),
            float(c['rate']) if c['over'] else 0.0,
            int(c['units']),
            float(c['motion']),
        )
        rec.append(
            dict(
                name=c['name'],
                ok=chk['ok'],
                excess=chk['excess'],
                unclear=bool(c['unclear']),
                first=chk['fails'][0] if chk['fails'] else None,
            )
        )
        if best is None or key < best[0]:
            best = (key, c, chk)
    key, c, chk = best
    orig = res['chosen']
    if c['name'] != orig:
        res.update(
            hand_pose=np.asarray(c['hand_pose'], float),
            root_R=np.asarray(c['root_R'], float),
            root_p=np.asarray(c['root_p'], float),
            comps=np.asarray(c['comps'], float),
            chosen=c['name'],
            unclear=bool(c['unclear']),
            rate_ratio=float(c['rate']),
            cross_share=round(float(c['cross']), 4),
        )
    res['plan_check'] = dict(
        ok=bool(chk['ok']),
        excess=float(chk['excess']),
        picked=c['name'],
        planner_chosen=orig,
        K=int(K),
        fails=[(f_, o_) for f_, o_ in chk['fails']][:12],
        cands=rec,
        lift=None
        if lift is None
        else {f'{int(k_)}:{DIG[int(g_)]}': round(float(lift[k_, g_]), 2) for k_, g_ in zip(*np.nonzero(lift))},
        seconds=round(time.perf_counter() - t0, 1),
    )
    return res['plan_check']


def lift_after_check(res, K, f0, lift=None):
    """The lift per plan frame and finger group after a failed check: 0.5 mm more for every failing group."""
    L = np.zeros((K + 1, len(DIG))) if lift is None or lift.shape[0] != K + 1 else lift.copy()
    n = 0
    for f_, ov in (res.get('plan_check') or {}).get('fails') or []:
        k_ = int(f_) - int(f0)
        if 1 <= k_ <= K - 1:
            for g in ov:
                L[k_, DIG.index(g)] += 0.5
                n += 1
    return (L, n)


def release_check_info(res, rounds):
    """The release plan's check record for the report."""
    fx = dict(res.get('plan_check') or {})
    fx['lift_rounds'] = rounds
    return fx


def planned_approach_poses(st, cand):
    """The approach plan as (frame, root, fingers, part pose) per approach frame."""
    J0m = st.J0 if st.is_r else M_LEFT * st.J0
    out = []
    for k in range(int(st.m0) - int(st.fa)):
        f = int(st.fa) + k
        out.append(
            (
                f,
                st.Rot.from_matrix(np.asarray(cand['root_R'][k], float)).as_rotvec(),
                np.asarray(cand['root_p'][k], float) - J0m,
                np.asarray(cand['hand_pose'][k], float).reshape(15, 3),
                st.joint.pose(float(st.theta_presc[min(f, len(st.theta_presc) - 1)])),
            )
        )
    return out


def check_approach_plan(st, tk, cand):
    """An approach plan simulated and checked; the start frame is reported apart (the plan cannot move it)."""
    fails, worst, start = ([], 0.0, None)
    for i, (f, go, tr, hp, pp) in enumerate(planned_approach_poses(st, cand)):
        ev = tk.evaluate(_hand(go, hp, tr), part_pose=pp)
        ov = over_caps(ev['groups'])
        if i == 0:
            start = ov or None
            continue
        if ov:
            fails.append((int(f), ov))
            worst = max(worst, max(ov.values()))
    return dict(ok=not fails, fails=fails, excess=round(worst, 2), start=start)


def validate_approach_plan(st, pl, ctx, res, PB, budget_s):
    """The approach plan checked; where it fails, the failing groups are lifted and the plan remade, also
    from the planner's other start candidates; the plan with the least excess is kept."""
    t0 = time.perf_counter()
    tk = _tk(st)
    K = int(st.m0) - int(st.fa)
    names = ['thumb', 'index', 'middle', 'ring', 'little']
    dj = np.zeros(15, int)
    for i_, g in enumerate(names):
        for j_ in GROUPS[g]:
            dj[j_ - 1] = i_
    ctx['digit_of_joint'] = dj
    tried, best = ([], None)

    def consider(r_, tag):
        nonlocal best
        cands = [
            dict(
                name=r_['chosen'],
                hand_pose=r_['hand_pose'],
                root_R=r_['root_R'],
                root_p=r_['root_p'],
                comps=r_.get('comps'),
                own=True,
            )
        ]
        cands += [dict(c_, own=False) for c_ in r_.get('cands') or [] if c_['name'] != r_['chosen'] or r_.get('infeasible')]
        for c_ in cands:
            chk = check_approach_plan(st, tk, c_)
            tried.append(
                dict(
                    round=tag,
                    name=c_['name'],
                    ok=chk['ok'],
                    excess=chk['excess'],
                    first=chk['fails'][0] if chk['fails'] else None,
                )
            )
            if best is None or chk['excess'] < best[1]['excess']:
                best = (c_, chk, r_)
            if chk['ok']:
                return True
        return False

    ok = consider(res, 0)
    lift = None
    r_ = 0
    while not ok and r_ < 4:
        r_ += 1
        L = np.zeros((K + 1, len(DIG))) if lift is None else lift.copy()
        n = 0
        for f_, ov in best[1]['fails']:
            k_ = int(f_) - int(st.fa)
            if 1 <= k_ <= K - 1:
                for g in ov:
                    L[k_, DIG.index(g)] += 0.5
                    n += 1
        if n == 0:
            break
        lift = L
        ctx['lift_mm'], ctx['lift_K'] = (lift, K)
        try:
            res2 = pl.plan(iters=1000, budget_s=max(30.0, 0.8 * float(budget_s)))
        finally:
            ctx.pop('lift_mm', None)
            ctx.pop('lift_K', None)
        ok = consider(res2, r_)
    c_, chk, rsrc = best
    out = dict(rsrc)
    if not c_.get('own'):
        out.update(
            hand_pose=np.asarray(c_['hand_pose'], float),
            root_R=np.asarray(c_['root_R'], float),
            root_p=np.asarray(c_['root_p'], float),
            comps=c_.get('comps'),
            chosen=c_['name'],
            infeasible=None,
            offsets_mm=c_.get('offsets_mm', out.get('offsets_mm')),
            offsets_deg=c_.get('offsets_deg', out.get('offsets_deg')),
        )
    out['approach_check'] = dict(
        ok=bool(chk['ok']),
        excess=chk['excess'],
        picked=c_['name'],
        planner_chosen=res['chosen'],
        start_over=chk['start'],
        fails=chk['fails'][:8],
        lift_rounds=r_,
        tried=tried[:40],
        seconds=round(time.perf_counter() - t0, 1),
    )
    st._approach_check_result = out['approach_check']
    print(f"approach check: {json.dumps(out['approach_check'], default=str)[:1500]}", flush=True)
    return out


def _start_state(st):
    """The given start of the approach (approach_start.json), or None."""
    return json.loads(Path(st.approach_start).read_text(encoding='utf-8')) if st.approach_start else None


def _runtime_check(st, f):
    """The check of a simulated frame: a release frame's failing groups go into its report row ('release_check')."""
    try:
        row, out_f = st.rows[-1]
        if not isinstance(row, dict) or row.get('frame') != f:
            return
        s_ = frame_state(st, row.get('groups') or {}, out_f['mano_vertices_deformed'], st.joint.pose(float(st.theta_prev)))
        if row.get('release'):
            bad = frame_check(row.get('groups') or {}, s_, getattr(st, '_last_contact_state', None))
            row['release_check'] = dict(ok=not bad, over=bad, depth_mm={g: round(v[1], 3) for g, v in s_.items() if v[1] > 0})
        if row.get('approach') and getattr(st, '_approach_check_result', None) is not None and (not row.get('approach_check')):
            row['approach_check'] = st._approach_check_result
            st._approach_check_result = None
        st._last_contact_state = s_
    except Exception as exc:
        try:
            st.rows[-1][0]['release_check'] = dict(error=f'{type(exc).__name__}: {str(exc)[:200]}')
        except Exception:
            pass
