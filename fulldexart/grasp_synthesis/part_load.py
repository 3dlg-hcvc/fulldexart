"""The moving part's weight along the task's motion (<episode>/stage3/part_load.json).

Per episode:
- mass: the actuated part's mass (articulation_state's affected parts) from the asset's mass table: mass.json, else
  mass_physics_v1.2.json (estimates, not measurements);
- centre of mass: area-weighted over those parts' meshes at the episode's initial state (stage3 object, world, z up);
- the joint context (axis, origin, type, the motion delta) from the episode's own articulation;
- the hand's effort along the motion that the weight requires, quasi-static: E(theta) = -tau_g(theta), tau_g the weight's
  generalised force along the opening sense at opening theta in [0, |delta|] (tau_g = m g . v(c(theta)), v the point
  velocity per unit opening): e_open = max(0, max E), the hand lifts (a lid, a lever raised against gravity); e_hold =
  max(0, max -E), the hand holds back (a bottom-hinged oven door falling open). N m for revolute joints, N for prismatic.
  Side-hinged doors, knobs and drawers read ~0 both ways.

Joint friction, latches and springs are unknown (the assets carry no joint dynamics), so only the weight is counted.

    python -m fulldexart.grasp_synthesis.part_load <episode dir> [...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

G = 9.81
UP = np.array([0., 0., 1.])                      # the episodes' world is z up
MIN_ANGLE = 1e-3                                 # rad: a frame that turns (the degenerate-motion check)
MIN_STEP = 1e-6                                  # rad: a step between frames that turns at all


def masses(ep, scenario, pids):
    """{part id: kg} of the parts from the asset's mass table, and the table's path."""
    from fulldexart.scene import config as scene_config
    d = Path(scene_config.asset_dir(scene_config.asset_collection(ep), scenario['object_class'], scenario['asset_source'],
                                    scenario['model_id']))
    if (d / 'mass.json').exists():
        m = json.loads((d / 'mass.json').read_text(encoding='utf-8'))
        return {int(p): float(m[str(p)]) for p in pids if str(p) in m}, str(d / 'mass.json')
    if (d / 'mass_physics_v1.2.json').exists():
        parts = json.loads((d / 'mass_physics_v1.2.json').read_text(encoding='utf-8')).get('parts') or {}
        return {int(p): float(parts[str(p)]['mass_kg']) for p in pids if str(p) in parts}, str(d / 'mass_physics_v1.2.json')
    return {}, None


def episode_ctx(ep):
    """The joint context from the episode's own articulation: the actuated part's stored pose against its last frame
    (stage3/articulation_state.json transform_local_yup), both in the world; revolute: the rigid motion's screw axis, origin and
    angle; prismatic: the direction and length of the travel.

    Two motions break the last-frame reading: a lift with no rotation (a bottle picked up: the rotation vector is ~0 and its axis
    is noise) and a turn past half a turn (a screw cap: the last frame's rotation is the net turn modulo a full one). Those, and
    only those, are read from every frame (_degenerate_ctx): no frame turning by MIN_ANGLE -> a translation to the farthest frame
    (as the prismatic branch); otherwise the turn accumulated step by step about the first step's axis, the origin from the
    frame of largest rotation."""
    ctx = _last_frame_ctx(ep)
    if ctx is None or ctx['joint_type'] == 'prismatic':
        return ctx
    return _degenerate_ctx(ep, ctx) or ctx


def _part_world(ep):
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene.episode_object import to_world
    state = json.loads((ep / 'stage3' / 'articulation_state.json').read_text(encoding='utf-8'))
    pid = int(state['actuated_pid'])
    parts = np.load(ep / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)
    pids = [int(x) for x in parts['pids']]
    Vy = np.asarray(parts['vertices'][pids.index(pid)], float)
    M = np.asarray(EO.load_object(ep / 'stage3')['object_world_matrix'], float)
    frames = []
    for f in state['frames']:
        T = np.asarray(f['transform_local_yup'], float)
        frames.append(to_world((T[:3, :3] @ Vy.T).T + T[:3, 3], M))
    return to_world(Vy, M), frames


def _rigid(A, B):
    a0, b0 = A.mean(0), B.mean(0)
    U, _S, Vt = np.linalg.svd((A - a0).T @ (B - b0))
    D = np.diag([1., 1., np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, b0 - R @ a0


def _degenerate_ctx(ep, ctx):
    """None when the last-frame reading holds (the last frame turns by MIN_ANGLE and the whole motion stays within half a
    turn); else the context read from every frame (see episode_ctx)."""
    A, frames = _part_world(ep)
    prev, a_ref, acc, angs, Rt = np.eye(3), None, 0., [], []
    for B in frames:
        R, t = _rigid(A, B)
        srv = (Rot.from_matrix(R) * Rot.from_matrix(prev).inv()).as_rotvec()
        s = float(np.linalg.norm(srv))
        if a_ref is None and s > MIN_STEP:
            a_ref = srv / s
        if a_ref is not None:
            acc += s * (1. if srv @ a_ref >= 0 else -1.)
        angs.append(float(np.linalg.norm(Rot.from_matrix(R).as_rotvec())))
        Rt.append((R, t))
        prev = R
    if angs[-1] >= MIN_ANGLE and abs(acc) <= np.pi + 1e-6:
        return None
    if max(angs) < MIN_ANGLE:
        disp = [float(np.linalg.norm(B.mean(0) - A.mean(0))) for B in frames]
        d = frames[int(np.argmax(disp))].mean(0) - A.mean(0)
        L = float(np.linalg.norm(d))
        return dict(axis=(d / max(L, 1e-12)).tolist(), origin=A.mean(0).tolist(), joint_type='prismatic', delta=L,
                    read='no frame turns: the translation to the farthest frame')
    k = int(np.argmax(angs))
    R, t = Rt[k]
    origin = np.linalg.lstsq(np.eye(3) - R, t - a_ref * (a_ref @ t), rcond=None)[0]
    return dict(axis=a_ref.tolist(), origin=origin.tolist(), joint_type=ctx['joint_type'], delta=float(acc),
                read=f'the turn accumulated over the frames ({np.degrees(acc):.1f} deg; the last frame {np.degrees(angs[-1]):.2f} deg)')


def _last_frame_ctx(ep):
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene.episode_object import to_world
    state = json.loads((ep / 'stage3' / 'articulation_state.json').read_text(encoding='utf-8'))
    if not state.get('frames'):
        return None
    pid = int(state['actuated_pid'])
    parts = np.load(ep / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)
    pids = [int(x) for x in parts['pids']]
    Vy = np.asarray(parts['vertices'][pids.index(pid)], float)
    M = np.asarray(EO.load_object(ep / 'stage3')['object_world_matrix'], float)
    T = np.asarray(state['frames'][-1]['transform_local_yup'], float)
    A = to_world(Vy, M)
    B = to_world((T[:3, :3] @ Vy.T).T + T[:3, 3], M)
    if state.get('joint_type') == 'prismatic':
        t = B.mean(0) - A.mean(0)
        L = float(np.linalg.norm(t))
        return dict(axis=(t / max(L, 1e-12)).tolist(), origin=A.mean(0).tolist(), joint_type='prismatic', delta=L)
    R, t = _rigid(A, B)
    rv = Rot.from_matrix(R).as_rotvec()
    ang = float(np.linalg.norm(rv))
    axis = rv / max(ang, 1e-12)
    origin = np.linalg.lstsq(np.eye(3) - R, t - axis * (axis @ t), rcond=None)[0]
    return dict(axis=axis.tolist(), origin=origin.tolist(), joint_type=str(state.get('joint_type', 'revolute')), delta=ang)


def area_centroid(V, F):
    T = np.asarray(V, float)[np.asarray(F, np.int64)]
    a = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    return (T.mean(1) * a[:, None]).sum(0) / max(a.sum(), 1e-12), float(a.sum())


def load_of(ep):
    """The part load record of an episode folder."""
    from fulldexart.scene import episode_object as EO
    ep = Path(ep)
    scen = json.loads((ep / 'scenario.json').read_text(encoding='utf-8'))
    state = json.loads((ep / 'stage3' / 'articulation_state.json').read_text(encoding='utf-8'))
    pids = [int(p) for p in state.get('affected_pids') or []]
    merged = [int(p) for p in state.get('merged_pids') or []]      # lids whose handle / knob is merged into the lid part
    mass_by_pid, msrc = masses(ep, scen, sorted(set(pids) | set(merged)))
    if merged and pids:
        mass_by_pid = {pids[0]: sum(mass_by_pid.get(p, 0.) for p in merged)} if any(p in mass_by_pid for p in merged) else {}
    pw = EO.load_object(ep / 'stage3').get('part_world') or {}
    cs, ws = [], []
    for p in pids:
        if p in pw:
            c, a = area_centroid(*pw[p][:2])
            cs.append(c)
            ws.append(mass_by_pid.get(p, 0.) or a)                    # parts weighted by their mass where known
    ctx = episode_ctx(ep)
    out = dict(pids=pids, mass_kg=round(sum(mass_by_pid.values()), 4) if mass_by_pid else None, mass_by_pid=mass_by_pid, mass_source=msrc)
    if not cs or ctx is None or not mass_by_pid:
        return dict(out, e_open=0., e_hold=0., note='no mass, centre of mass or joint context')
    c0 = (np.asarray(cs) * np.asarray(ws)[:, None]).sum(0) / sum(ws)
    a = np.asarray(ctx['axis'], float)
    a = a / np.linalg.norm(a)
    o = np.asarray(ctx['origin'], float)
    delta = float(ctx.get('delta') or 0.)
    sgn = 1. if delta >= 0 else -1.
    th = np.linspace(0., abs(delta), 65)
    gvec = -G * UP * out['mass_kg']
    if ctx.get('joint_type') in ('revolute', 'continuous'):
        tau = []
        for t in th:
            c = o + Rot.from_rotvec(sgn * t * a).apply(c0 - o)
            tau.append(float(gvec @ (sgn * np.cross(a, c - o))))
        unit = 'N m'
    else:
        tau = [float(gvec @ (sgn * a))] * len(th)
        unit = 'N'
    tau = np.asarray(tau)
    Eh = -tau                                                              # the hand's effort along the opening sense
    return dict(out, com=np.round(c0, 5).tolist(), joint_type=ctx.get('joint_type'), delta=delta, unit=unit,
                e_open=round(float(max(0., Eh.max())), 4), e_hold=round(float(max(0., (-Eh).max())), 4),
                theta_max_hold_deg=round(float(np.degrees(th[int(np.argmax(-Eh))])), 1),
                lever_m=round(float(np.linalg.norm(np.cross(a, c0 - o))), 4) if unit == 'N m' else None)


def write(ep):
    """Write <episode>/stage3/part_load.json. -> the record."""
    ep = Path(ep)
    r = load_of(ep)
    out = ep / 'stage3' / 'part_load.json'
    tmp = out.with_name(f'.part_load.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(r, indent=1), encoding='utf-8')
    tmp.replace(out)
    return r


def main(argv=None):
    for e in (sys.argv[1:] if argv is None else argv):
        r = write(e)
        print(f"{Path(e).name}: mass {r['mass_kg']} kg ({r.get('mass_source')}), e_open {r['e_open']}, e_hold {r['e_hold']} "
              f"{r.get('unit', '')}", flush=True)


if __name__ == '__main__':
    main()
