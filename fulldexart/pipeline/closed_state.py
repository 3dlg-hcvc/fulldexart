"""Closed-state planning: twin episodes.

An episode whose motion ends at its joint's closed value -- range_min, or 0 for a joint whose range runs both sides of 0 (a
faucet lever) -- and starts elsewhere (close, replace and switch-off tasks of any part: doors, drawers, lids, seats, racks, bins,
screens, switches, faucet levers) is planned on the part at that end state, then the hand is carried rigidly with the part back
to the episode's start. A closing motion that ends within `selection.closed_band_frac` x the joint's range of its nearest closed
end (a recorded closing stops a few degrees or millimetres short of it) is planned the same way, at its own last frame.
Episodes whose motion ends elsewhere (knobs and dials turned, a pole adjusted, a spout moved; openings, which start closed) are
left as they are.

The twin <episode>_cp: every entry of the episode linked, except
  - stage3/articulated_object_parts.npz: the moving parts (the articulation's affected pids, their 10000+pid mirrors and
    the fine sub-parts listed in the episode's grasp group) posed by the motion's last frame (articulation_state.json
    transform_local_yup, relative to the start);
  - stage3/part_load.json: its centre of mass carried to the end state;
  - stage3/collision_cache: empty (the object's fields are rebuilt for the closed state);
  - stage3/grasp_joint_optimization*: none (the twin's own fits go there);
  - stage3/grasp_retargeting.json + stage3/grounded_grasp_candidates_cp/<candidate>/mano_world.npz: every candidate's contact
    point and placed hand carried to the end state;
  - stage3/closed_plan.json: the record (the original episode, the joint, start / end values, the moving pids and the world
    transform T_world_end_to_start that carries the twin's hands back to the start; the grasp fit evaluates the wrist prior
    and the body term where the hand will be at the start, from the episode's own stance).

    python -m fulldexart.pipeline.closed_state <episode folder> [...]     (--list: only print which episodes get a twin)
"""
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SUFFIX = '_cp'
TOL = 1e-3


def _band_frac(cfg):
    if cfg is None:
        from fulldexart import config
        cfg = config.load()
    return float(cfg.selection.closed_band_frac)


def plan_end(episode_dir, cfg=None):
    """The end state's record when the episode's motion ends at its joint's closed end or rest (or a closing ends in the closed
    band), else None. cfg: the pipeline configuration (None: fulldexart.config.load())."""
    d = Path(episode_dir)
    st = json.loads((d / 'stage3' / 'articulation_state.json').read_text(encoding='utf-8'))
    jid, fr = st.get('bound_joint_id'), st.get('frames') or []
    if not fr or jid is None:
        return None
    js = json.loads((d / 'input_state.json').read_text(encoding='utf-8'))['scene']['objects']['target']['joints'][jid]
    lo, hi = float(js.get('range_min')), float(js.get('range_max'))
    # the closed end: range_min (what the episodes bind as closed), or 0 for a joint whose range spans 0 (a faucet lever at rest;
    # a laptop screen whose range runs -104..32 deg lies closed at -104: either value counts)
    ends = [lo] + ([0.] if lo < -TOL and hi > TOL else [])
    v0, v1 = float(fr[0]['value']), float(fr[-1]['value'])
    closed = next((c for c in ends if abs(v1 - c) <= TOL), None)
    band = None
    if closed is None:
        # a closing motion that ends in the closed band: it moves toward the nearest closed end and ends within band_frac x the
        # joint's range of it -> planned on the twin at its own last frame (the twin is posed by the last frame, the exact end state)
        frac = _band_frac(cfg)
        c_ = min(ends, key=lambda c: abs(v1 - c))
        band_ = frac * max(hi - lo, 0.)
        if abs(v1 - c_) <= band_ and abs(v0 - c_) > abs(v1 - c_) + TOL:
            closed, band = c_, dict(band=round(band_, 6), band_frac=frac, end_from_closed=round(v1 - c_, 6),
                                    rule='a closing motion ending in the closed band is planned at its exact end state')
    if closed is None or abs(v0 - closed) < TOL:          # plan at the end only when the motion ends closed
        return None
    rec = dict(joint=jid, joint_type=st.get('joint_type'), start_value=v0, end_value=v1, range_min=lo, closed_value=closed,
               T_local=np.asarray(fr[-1]['transform_local_yup'], float), affected=[int(p) for p in st.get('affected_pids') or []])
    if band is not None:
        rec['closed_band'] = band
        print(f'{d.name}: ends {v1 - closed:+.5f} from closed (band {band["band"]:.5f}) -> planned at its end state',
              flush=True)
    return rec


def kabsch(A, B):
    """(R, t) with R A + t = B (rows: points)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1., 1., d]) @ U.T
    return R, cb - R @ ca


def build(episode_dir, force=False, cfg=None):
    """The twin folder <episode>_cp beside the episode (built when missing or partial), or None when its motion does not end
    closed."""
    src = Path(episode_dir)
    rec = plan_end(src, cfg)
    if rec is None:
        return None
    twin = src.parent / f'{src.name}{SUFFIX}'
    with open(src.parent / f'.{src.name}{SUFFIX}.lock', 'w', encoding='utf-8') as lk:     # parallel fits of one episode: one builds the twin,
        fcntl.flock(lk, fcntl.LOCK_EX)                                   # the others wait and reuse it
        if (twin / 'stage3' / 'closed_plan.json').exists() and not force:
            return twin
        if twin.exists() or twin.is_symlink():
            shutil.rmtree(twin)
        _build(rec, src, twin)
    return twin


def _to_world(v, M):
    vh = np.c_[v, np.ones(len(v))]
    return (M @ vh.T).T[:, :3]


def _build(rec, src, twin):
    from fulldexart.scene import episode_object
    twin.mkdir()
    for p in src.iterdir():                               # relative links: the twin stays valid wherever the folder is mounted
        if p.name != 'stage3':
            os.symlink(os.path.relpath(p, twin), twin / p.name)
    (twin / 'stage3').mkdir()
    for p in (src / 'stage3').iterdir():
        if p.name in ('articulated_object_parts.npz', 'collision_cache', 'part_load.json') or p.name.startswith('grasp_joint_optimization'):
            continue
        os.symlink(os.path.relpath(p, twin / 'stage3'), twin / 'stage3' / p.name)
    (twin / 'stage3' / 'collision_cache').mkdir()
    z = np.load(src / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)
    pids = [int(p) for p in z['pids']]
    gg = src / 'stage3' / 'grasp_group.json'
    group = set()
    if gg.exists():
        for k, v in json.loads(gg.read_text(encoding='utf-8')).items():
            if not k.startswith('_') and set(int(x) for x in v) & set(rec['affected']):
                group |= {int(x) for x in v}
    moving = set(rec['affected']) | {p for p in pids if p >= 10000 and p - 10000 in rec['affected']} | {p for p in group if p >= 10000}
    T = rec['T_local']
    M, _ = episode_object.object_world_matrix(src)
    V_new, w0, w1 = [], [], []
    for p, v in zip(pids, z['vertices']):
        v = np.asarray(v, np.float64)
        if p in moving:
            vn = (np.c_[v, np.ones(len(v))] @ T.T)[:, :3]
            w0.append(_to_world(v, M))
            w1.append(_to_world(vn, M))
            v = vn
        V_new.append(v)
    arrs = {k: z[k] for k in z.files}
    arrs['vertices'] = np.array(V_new + [None], dtype=object)[:-1]
    np.savez(twin / 'stage3' / 'articulated_object_parts.npz', **arrs)
    A, Bw = np.concatenate(w1), np.concatenate(w0)            # end -> start, in the world
    R, t = kabsch(A, Bw)
    Tw = np.eye(4)
    Tw[:3, :3], Tw[:3, 3] = R, t
    resid = float(np.abs(A @ R.T + t - Bw).max())
    # the placement's records that sit on the part move with it (the fitting crops the part around the placed seed: left at the
    # start pose they cut empty volumes on a drawer moved 33 cm): every candidate's contact point and its placed hand
    # (mano_world.npz: wrist, joints, palm vectors and the MANO root carried; written to stage3/grounded_grasp_candidates_cp/).
    # The synthetic camera is the object's front view (the body does not move) and stays.
    Ti = np.linalg.inv(Tw)
    Ri, ti = Ti[:3, :3], Ti[:3, 3]
    gr = json.loads((src / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8'))
    if (twin / 'stage3' / 'grasp_retargeting.json').is_symlink():
        (twin / 'stage3' / 'grasp_retargeting.json').unlink()
    for row in gr.get('candidates') or []:
        if isinstance(row.get('contact_world_zup'), list) and len(row['contact_world_zup']) == 3:
            row['contact_world_zup'] = (Ri @ np.asarray(row['contact_world_zup'], float) + ti).round(7).tolist()
        mw = (row.get('artifacts') or {}).get('mano_world.npz')
        if mw:
            mw = src / mw                                   # a path in the episode folder
            if not mw.exists():
                raise FileNotFoundError(f'{src.name}: candidate hand {mw} (grasp_retargeting.json) is missing')
            m = dict(np.load(mw, allow_pickle=True))
            J0 = np.asarray(m['wrist_world'], float) - np.asarray(m['transl'], float)        # MANO turns about its root
            m['global_orient'] = Rotation.from_matrix(
                Ri @ Rotation.from_rotvec(np.asarray(m['global_orient'], float)).as_matrix()).as_rotvec().astype(np.float32)
            m['transl'] = (Ri @ np.asarray(m['wrist_world'], float) + ti - J0).astype(np.float32)
            m['wrist_world'] = (Ri @ np.asarray(m['wrist_world'], float) + ti).astype(np.float32)
            m['mano_joints_world'] = (np.asarray(m['mano_joints_world'], float) @ Ri.T + ti).astype(np.float32)
            for k in ('palm_forward_world_zup', 'across_knuckles_world_zup'):
                if k in m:
                    m[k] = (Ri @ np.asarray(m[k], float)).astype(np.float32)
            out = twin / 'stage3' / 'grounded_grasp_candidates_cp' / mw.parent.name
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / 'mano_world.npz', **m)
            row['artifacts'] = dict(row['artifacts'], **{'mano_world.npz': str((out / 'mano_world.npz').relative_to(twin))})
    (twin / 'stage3' / 'grasp_retargeting.json').write_text(json.dumps(gr, indent=1), encoding='utf-8')
    pl = src / 'stage3' / 'part_load.json'
    if pl.exists():
        d = json.loads(pl.read_text(encoding='utf-8'))
        if d.get('com') is not None:
            d['com'] = (Ri @ np.asarray(d['com'], float) + ti).round(6).tolist()
            d['closed_plan'] = 'com carried to the end state'
        (twin / 'stage3' / 'part_load.json').write_text(json.dumps(d, indent=1), encoding='utf-8')
    (twin / 'stage3' / 'closed_plan.json').write_text(json.dumps(dict(
        original=src.name, twin=twin.name, joint=rec['joint'], joint_type=rec['joint_type'], start_value=rec['start_value'],
        end_value=rec['end_value'], range_min=rec['range_min'], moving_pids=sorted(moving),
        T_local_end_from_start=rec['T_local'].round(9).tolist(), T_world_end_to_start=Tw.round(9).tolist(), fit_residual_m=resid,
        note='planned at the end state; the hands are carried back to the start with T_world_end_to_start'), indent=1), encoding='utf-8')
    return twin


if __name__ == '__main__':
    for ep in [a for a in sys.argv[1:] if not a.startswith('--')]:
        if '--list' in sys.argv:
            r = plan_end(ep)
            print(ep, '-> twin' if r else '-> as is', '' if r is None else
                  f"({r['joint_type']} {r['start_value']:.3f} -> {r['end_value']:.3f}, range_min {r['range_min']:.3f})")
            continue
        tw = build(ep, force='--force' in sys.argv)
        print(ep, '->', tw.name if tw else 'as is (its motion does not end at the closed end or rest)', flush=True)
