"""The deformable hand simulation (hand-part co-simulation) of the bimanual bottle opening: one simulation per bundle of
bottle_hands.bundles, the holding hand first, then the closing hand's twists in order.

The simulation runs in its own folder: the bundles' inputs are copied there and the bundle folders stay as they are. Every twist
k >= 1 starts its approach from twist k - 1's simulated end: its window starts on the previous twist's last simulated frame L and
the simulation starts from that frame's simulated hand (root and finger pose, with the two frames before), the cap as the bundle
holds it at L. Without a previous twist the approach may start up to twice its window early. A twist followed by a re-grasp releases
by the joint release plan; when the release check fails on one of its frames the twist runs again with the escape release (the
first run kept as report_joint.json, follow_joint.npz and server_joint.log). Every approach is planned over the body's palms.
"""
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from . import step_options

OUTPUTS = ('follow.npz', 'report.json', 'server.log')
PLAN = dict(budget_s=240.)     # the approach planner's time budget (s)
CHECKS = dict(release_check=True, approach_check=True, approach_rate_limit=True, release_joint_check=True)   # every release and
                                                                   # approach frame checked, the approach's rate limited
RELEASE_CHECK = 'release_check'    # the report row's verdict on a release frame (ok)
START_RECORD = 'approach_start'    # the report meta's record of the given approach start (applied / why)


def order_key(nm):
    """hold first, then stroke0, stroke1, ... in number order."""
    m = re.fullmatch(r'stroke(\d+)', nm)
    return (0, -1) if nm == 'hold' else (1, int(m.group(1))) if m else (2, nm)


def copy_inputs(bundle_root, sim_root):
    """The bundles' inputs (every file but a simulation's outputs) copied into the simulation folder. -> the bundle names."""
    src, dst = Path(bundle_root), Path(sim_root)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / 'bundles.json', dst / 'bundles.json')
    names = []
    for b in sorted(p for p in src.iterdir() if (p / 'bundle.npz').exists()):
        (dst / b.name).mkdir(exist_ok=True)
        for f in sorted(b.iterdir()):
            if f.is_file() and f.name not in OUTPUTS:
                shutil.copy2(f, dst / b.name / f.name)
        names.append(b.name)
    return names


def _run(bd, mode, af, rf, max_frames, start, release_plan):
    """One simulation of bundle bd by the hand server (the bottle's settings: the ten behaviours off, every check on).
    -> (first frame, end, frames stepped, error, saved report)."""
    from fulldexart.hand_simulation.cosimulation import hand_server
    m0 = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))['segments']['manipulation'][0]
    options = dict(step_options.SERVER, **CHECKS, mode=mode, compliant=True, approach_frames=af, release_frames=rf, contact_start='path',
                   approach_max_frames=max_frames, arm_wrist_range=False)      # the arm model without the wrist's range
    if start:
        options['approach_start'] = str(start)
    if release_plan:
        options['release_plan'] = release_plan
    srv = hand_server.start(bd, log=bd / 'server.log', **options)
    try:
        ready = srv.ready
        fa = (ready.get('approach_segment') or [m0, m0])[0]; c0, c1 = ready['contact_segment']; rel = (ready.get('release_segment') or [c1, c1])[1]
        print(f'{bd.name}: ready {ready} approach {af} release {rf} release plan {release_plan}', flush=True)
        planned = {}
        if int(c0) > int(fa):
            PT = np.asarray(np.load(bd / 'bundle.npz', allow_pickle=True)['palm_T_world'], float)
            fr_a = list(range(int(fa), int(c0)))
            ans = srv.request(dict(cmd='plan_approach', palms_T_world=[PT[f].tolist() for f in fr_a], palm_ref_T_world=PT[int(c0)].tolist(), **PLAN))
            if 'error' in ans:
                print(f'{bd.name}: approach plan failed: {ans["error"][:200]}', flush=True)
            else:
                planned = {f: P_ for f, P_ in zip(fr_a, ans['palms_T_world'])}
                print(f'{bd.name}: approach planned in {ans.get("seconds")} s: {json.dumps(ans.get("chosen"))[:200]}', flush=True)
        err, n = None, 0
        for f in range(int(fa), int(rel)):
            ans = srv.request(dict(frame=f, **({'palm_T_world': planned[f]} if f in planned else {})))
            if 'error' in ans:
                err = f'f{f}: {ans["error"][:300]}'
                break
            n += 1
        sv = srv.save(bd)
    finally:
        srv.stop()
    return fa, rel, n, err, str(sv)


def _dT(A, B):
    """(mm, deg) between two poses."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1))))
    return round(float(np.linalg.norm(A[:3, 3] - B[:3, 3])) * 1e3, 3), round(ang, 3)


def _handoff(sim, bd, k, meta):
    """Twist k's start from twist k - 1's simulated end: writes bd/approach_start.json and seat.json with the window starting on
    that end. -> the record (applied, or why not: the previous twist has no report, or its end is not adjacent to this window)."""
    pv = sim / f'stroke{k - 1}'
    rec = dict(stroke=k, prev=pv.name, applied=False)
    rp = pv / 'report.json'
    if not rp.exists():
        return dict(rec, why='the previous twist left no report')
    rows = {int(x['frame']): x for x in json.loads(rp.read_text(encoding='utf-8'))['frames'] if x.get('pose')}
    if not rows:
        return dict(rec, why='the previous twist has no simulated frame')
    sg = meta['segments']
    L = max(rows); r0 = int(sg['reach'][0]); fa = r0 + 1
    if L != fa - 1:
        return dict(rec, why=f'the previous twist ends on f{L}, this window starts on f{fa}: not adjacent')
    bp, bn = np.load(pv / 'bundle.npz', allow_pickle=True), np.load(bd / 'bundle.npz', allow_pickle=True)
    rec['cap_at_L_mm_deg'] = _dT(bp['part_T_world'][L], bn['part_T_world'][L])
    rec['base_at_L_mm_deg'] = _dT(bp['base_T_world'][L], bn['base_T_world'][L])
    rec['theta_at_L'] = [float(np.asarray(bp['theta'])[L]), float(np.asarray(bn['theta'])[L])]

    def pose(f_):
        return dict(frame=f_, global_orient=rows[f_]['pose']['global_orient'], transl=rows[f_]['pose']['transl'], hand_pose=rows[f_]['pose']['hand_pose'])
    S = dict(pose(L), pre=[pose(f_) for f_ in (L - 2, L - 1) if f_ in rows], source=str(rp))
    (bd / 'approach_start.json').write_text(json.dumps(S), encoding='utf-8')
    sg['reach'][0] = r0 - 1                                   # the window starts on L
    meta['segments'] = sg
    (bd / 'seat.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return dict(rec, applied=True, frame=L, window_from=L, pre=len(S['pre']))


def simulate(bundle_root, sim_root, names=None):
    """Simulate both hands of a bottle opening. bundle_root: bottle_hands.bundles' folder (read only); sim_root: the simulation's
    folder (the inputs are copied there, the outputs written next to them); names: the bundles to run (default: all). Writes sim_root/handoff.json (per twist: the start
    from the previous twist, applied or why not, the release checks, the seam at the hand-off).
    -> dict(status 'ok' (every bundle saved its simulation) | 'failed', sim_root, bundles, handoff, missing)."""
    sim = Path(sim_root)
    all_names = copy_inputs(bundle_root, sim)
    names = sorted(names or all_names, key=order_key)
    hand, res = {}, {}
    hj = sim / 'handoff.json'
    for nm in names:
        bd = sim / nm; t0 = time.time()
        meta = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))
        m_ = re.fullmatch(r'stroke(\d+)', nm)
        if m_ and int(m_.group(1)) >= 1:
            hand[nm] = _handoff(sim, bd, int(m_.group(1)), meta)
            hj.write_text(json.dumps(hand, indent=1), encoding='utf-8')
            print(f'{nm}: handoff {hand[nm]}', flush=True)
        sg = meta['segments']
        m0, m1 = sg['manipulation']; r1 = sg['release'][1]; af = m0 - int(sg['reach'][0]) - 1; rf = max(0, r1 - m1)
        applied = bool(hand.get(nm, {}).get('applied'))
        mode = 'kinematic' if nm == 'hold' else 'coupled'
        max_frames = af if applied else 2 * af
        start = bd / 'approach_start.json' if applied else None
        plan = 'joint' if rf > 0 else None
        fa, rel, n, err, sv = _run(bd, mode, af, rf, max_frames, start, plan)
        if plan == 'joint' and (bd / 'report.json').exists():
            bad = [x['frame'] for x in json.loads((bd / 'report.json').read_text(encoding='utf-8'))['frames']
                   if x.get('release') and not ((x.get(RELEASE_CHECK) or {}).get('ok', True))]
            jr = hand.setdefault(nm, dict(stroke=nm))
            jr['joint_check'] = dict(failed_frames=bad)
            if bad:                                                # the escape release
                for f_ in OUTPUTS:
                    if (bd / f_).exists():
                        shutil.move(str(bd / f_), str(bd / f_.replace('.', '_joint.', 1)))
                fa, rel, n, err, sv = _run(bd, mode, af, rf, max_frames, start, 'escape')
                bad2 = ([x['frame'] for x in json.loads((bd / 'report.json').read_text(encoding='utf-8'))['frames']
                         if x.get('release') and not ((x.get(RELEASE_CHECK) or {}).get('ok', True))] if (bd / 'report.json').exists() else None)
                jr['joint_check'].update(rerun='escape', escape_failed_frames=bad2)
            hj.write_text(json.dumps(hand, indent=1), encoding='utf-8')
        if applied:                                                # the seam: this twist's first frame vs the previous twist's last
            hand[nm]['seam_vertex_mm'] = None
            if (bd / 'follow.npz').exists() and (sim / hand[nm]['prev'] / 'follow.npz').exists():
                F0 = np.load(bd / 'follow.npz', allow_pickle=True); Fp = np.load(sim / hand[nm]['prev'] / 'follow.npz', allow_pickle=True)
                L = hand[nm]['frame']; f0_, fp_ = list(F0['frames'].astype(int)), list(Fp['frames'].astype(int))
                if L in f0_ and L in fp_:
                    d = np.linalg.norm(np.asarray(F0['mano_vertices_deformed'][f0_.index(L)], float)
                                       - np.asarray(Fp['mano_vertices_deformed'][fp_.index(L)], float), axis=1) * 1e3
                    hand[nm]['seam_vertex_mm'] = dict(median=round(float(np.median(d)), 3), max=round(float(d.max()), 3))
            if (bd / 'report.json').exists():
                hand[nm]['simulation_start'] = (json.loads((bd / 'report.json').read_text(encoding='utf-8')).get('meta') or {}).get(START_RECORD)
            hj.write_text(json.dumps(hand, indent=1), encoding='utf-8')
        res[nm] = dict(frames=[int(fa), int(rel)], stepped=n, error=err, saved=sv, seconds=round(time.time() - t0, 1))
        print(f'{nm}: frames {fa}-{rel} ({n} stepped) in {time.time() - t0:.0f} s save {sv}{" ERROR " + err if err else ""}', flush=True)
    missing = [nm for nm in names if not (sim / nm / 'follow.npz').exists()]
    return dict(status='ok' if not missing else 'failed', sim_root=str(sim), bundles=res, handoff=hand, missing=missing)
