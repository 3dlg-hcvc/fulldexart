"""The bottle opening's motion with both shown hands from the deformable hand simulation.

Per bundle the simulated hand (follow.npz, the bundle's object frame) is carried back to the world (the bundle's base_T_world) and
the solver frame, in place of the body's hand surface (the SMPL-X region of the hand model) over that bundle's frames: a 4-frame
fade from the body's hand into each hand's first simulated window, a 2-frame cross-fade between consecutive windows, the last
simulated hand held to the run's end. Between two windows that meet in the air the step from the release's last hand to the next
approach's first hand is spread over the frames either side that touch nothing. Per vertex the simulated hand is blended toward
the body's at the wrist (weight 0 to 1 from 35 % of the way to the middle knuckle), so the wrist ring stays the body's.
"""
import json
import shutil
from pathlib import Path

import numpy as np

from fulldexart.scene import episode_frame as EF
from fulldexart.scene.body_model import mano_smplx_vertex_ids

FADE_IN, XFADE = 4, 2


def compose(body_run, sim_root, out_dir):
    """The body run's motion with the simulated hands of sim_root (bottle_sim.simulate). Writes out_dir (a new folder): the run's
    files, the motion with the hands' vertices replaced and hand_sim.json (the windows, the hand-off steps and the wrist seam).
    -> dict(status 'ok' | 'exists', out_dir, info)."""
    md, sim_root, out = Path(body_run), Path(sim_root), Path(out_dir)
    if out.exists():
        return dict(status='exists', out_dir=str(out))
    rep = json.loads((md / 'prior_motion_report.json').read_text(encoding='utf-8')); E = Path(rep['stance_dir']).parents[6]
    W4 = np.asarray(EF.world_to_solver(E), float)
    z = dict(np.load(md / 'manipulation_motion_full.npz', allow_pickle=True))
    V = np.asarray(z['smplx_vertices'], np.float32).copy(); F = len(V)
    wins = {}
    for bd in sorted(p for p in sim_root.iterdir() if (p / 'follow.npz').exists()):
        meta = json.loads((bd / 'seat.json').read_text(encoding='utf-8')); b = np.load(bd / 'bundle.npz', allow_pickle=True)
        Fz = np.load(bd / 'follow.npz', allow_pickle=True)
        Bt = np.asarray(b['base_T_world'], float); fr = Fz['frames'].astype(int); Hb = np.asarray(Fz['mano_vertices_deformed'], float)
        Hw = np.stack([Hb[i] @ Bt[f][:3, :3].T + Bt[f][:3, 3] for i, f in enumerate(fr)])          # world z-up
        Hs = (Hw @ W4[:3, :3].T + W4[:3, 3]).astype(np.float32)                                   # solver
        wins.setdefault(meta['side'], []).append((int(fr[0]), int(fr[-1]), bd.name, Hs, int(np.asarray(Fz['is_approach']).astype(bool).sum()),
                                                  int(np.asarray(Fz['is_release']).astype(bool).sum())))
    info = dict(windows={}, seam_mm={})
    for side, ws in wins.items():
        rid = np.asarray(mano_smplx_vertex_ids(side)); ws.sort()
        body = V[:, rid].copy()
        sim = np.full((F, len(rid), 3), np.nan, np.float32)
        for k, (f0, f1, nm, Hs, n_app, n_rel) in enumerate(ws):
            for i, f in enumerate(range(f0, f1 + 1)):
                if k > 0 and f <= ws[k - 1][1] + XFADE and np.isfinite(sim[f]).all():
                    w = (f - f0 + 1) / (XFADE + 1)                                 # cross-fade from the previous window
                    sim[f] = (1 - w) * sim[f] + w * Hs[i]
                else:
                    sim[f] = Hs[i]
            info['windows'].setdefault(side, []).append(dict(bundle=nm, frames=[f0, f1]))
        # the hand-off between two windows in the air: the release's last hand and the next approach's first hand are two
        # simulations of one moment; the step between them is spread over the frames either side that touch nothing (the
        # release's and the approach's), half each, on a smoothstep; a frame in contact is left alone
        for k in range(1, len(ws)):
            f1, f0 = ws[k - 1][1], ws[k][0]
            if f0 != f1 + 1:
                continue
            D = sim[f0].copy() - sim[f1]
            info.setdefault('handoff_mm', {}).setdefault(side, []).append(round(float(np.median(np.linalg.norm(D, axis=1)) * 1000), 1))
            D = D - .5 * ((sim[f1] - sim[f1 - 1]) + (sim[f0 + 1] - sim[f0]))         # the hand keeps its speed across the join
            for m_, sgn, fs in ((ws[k - 1][5], .5, lambda i: f1 - i), (ws[k][4], -.5, lambda i: f0 + i)):
                for i in range(int(m_)):
                    u_ = 1. - i / max(int(m_), 1)
                    sim[fs(i)] += sgn * (u_ * u_ * (3. - 2. * u_)) * D
        f_first, f_last = ws[0][0], max(w[1] for w in ws)
        sim[f_last + 1:] = sim[f_last]                                             # hold the last simulated hand
        has = np.isfinite(sim).all((1, 2))
        # per vertex the simulated hand toward the wrist joint's weight 0 ... 1 from 35 % of the way to the middle knuckle
        # (smoothstep), so the wrist ring stays the body's, faded in over time
        J = np.asarray(z['smplx_joints'], float); wj = 20 if side == 'left' else 21; mcp = 28 if side == 'left' else 43
        for f in range(F):
            if not has[f]:
                continue
            ax = J[f, mcp] - J[f, wj]
            s_ = (body[f] - J[f, wj]) @ ax / max(float(ax @ ax), 1e-12)
            w_v = np.clip(s_ / 0.35, 0., 1.); w_v = (w_v * w_v * (3 - 2 * w_v))[:, None]
            a_ = min(1.0, (f - f_first + 1) / FADE_IN)
            V[f, rid] = body[f] + a_ * w_v * (sim[f] - body[f])
        # the wrist seam: the simulated hand's wrist-ring vertices vs the body's (the boundary of the hand region)
        Fb = np.asarray(z['smplx_faces']); inreg = np.zeros(V.shape[1], bool); inreg[rid] = True
        ring = np.unique(Fb[(inreg[Fb].sum(1) > 0) & (inreg[Fb].sum(1) < 3)])
        ring_in = np.intersect1d(ring, rid); pos = {int(v): i for i, v in enumerate(rid)}
        idx = np.array([pos[int(v)] for v in ring_in])
        gap = np.linalg.norm(sim[has][:, idx] - body[has][:, idx], axis=2).max(1) * 1000
        info['seam_mm'][side] = dict(median=round(float(np.median(gap)), 1), max=round(float(gap.max()), 1))
    out.mkdir()
    for f in md.iterdir():
        if f.name in ('manipulation_motion_full.npz',) or f.is_dir():
            continue
        shutil.copy2(f, out / f.name)
    z['smplx_vertices'] = V
    np.savez_compressed(out / 'manipulation_motion_full.npz', **z)
    info.update(source_run=str(md), sim_root=str(sim_root),
                note='both shown hands from the hand simulation (kinematic objects: the bottle rides the holding palm, the cap follows its screw); body / bottle / cap motion unchanged')
    (out / 'hand_sim.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(json.dumps(info))
    return dict(status='ok', out_dir=str(out), info=info)
