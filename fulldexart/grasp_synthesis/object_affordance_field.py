"""The articulation-aware grasp affordance field of an episode's object alone, at the episode's start state: the seed grasps of
the hand rule for a tied hand plan (hand_choice).

The field is the grasp placement's field (affordance_field.proposal_field) on the object alone, with no scene and no body:
the grasped part with its rigid group, repaired against the whole object's field, posed at the episode's start state (its
initial joint values). The task context is the part's joint, moved with its posed ancestors, with the episode's signed motion;
the load is the part group's weight from the start state over that motion. Settings: hand reach on a forearm, task support,
grip margin GRIP_MARGIN, the contact patch, pad coverage, the priced patch and the task load. Seeds: the picked chord families
within SEED_POOL of the best rank, SEED_FPS of them by farthest-point sampling over the chord midpoints. Everything is in the
asset's frame (y up).
"""
import json
from pathlib import Path

import numpy as np

N_KEEP = 24          # chord families the field keeps
GRIP_MARGIN = 1.5
SEED_POOL = 0.1      # seeds come from the families within this rank of the best
SEED_FPS = 5         # seeds by farthest-point sampling
G = 9.81
UP = (0., 1., 0.)    # the asset frame's up


def episode_item(episode_dir):
    """The episode's object and its collection, grasped part, start state and signed motion (scenario.json)."""
    from fulldexart.scene.config import asset_collection
    sc = json.loads((Path(episode_dir) / 'scenario.json').read_text(encoding='utf-8'))
    start, end = float(sc['articulation_start_value']), float(sc['articulation_end_value'])
    return dict(category=sc['object_class'], source=sc['asset_source'], model=sc['model_id'], pid=int(sc['actuated_pid']),
                joint=f"{sc['actuated_pid']}:{sc['articulation_index']}",
                joint_values={str(k): float(v) for k, v in (sc.get('initial_joint_values') or {}).items()},
                start=start, end=end, delta=end - start, scenario=sc, assets=asset_collection(episode_dir))


def fps_seeds(P, Q, picked, k):
    """k of the picked chords by farthest-point sampling over their midpoints, in index order."""
    M = 0.5 * (np.asarray(P, float)[picked] + np.asarray(Q, float)[picked])
    keep, d = [0], np.linalg.norm(M - M[0], axis=1)
    while len(keep) < min(k, len(picked)):
        i = int(np.argmax(d))
        keep.append(i)
        d = np.minimum(d, np.linalg.norm(M - M[i], axis=1))
    return [picked[i] for i in sorted(keep)]


def best_seeds(surf, P, Q):
    """The field's seed chords: the picked families within SEED_POOL of the best rank, SEED_FPS of them by farthest point."""
    picked = list(surf['picked'])
    if not picked:
        return []
    r = np.asarray(surf['rank'], float)
    best = min(float(r[k]) for k in picked)
    pool = [k for k in picked if float(r[k]) <= best + SEED_POOL]
    return fps_seeds(P, Q, pool, SEED_FPS) if len(pool) > SEED_FPS else pool


def part_com(PV, PF):
    """The part's centre of mass: its volume's if the surface is closed, else its surface's (area-weighted)."""
    import trimesh
    m = trimesh.Trimesh(PV, PF, process=False)
    if m.is_watertight and m.volume > 0:
        return np.asarray(m.center_mass, float)
    t = np.asarray(PV, float)[np.asarray(PF, np.int64)]
    w = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return (t.mean(1) * w[:, None]).sum(0) / max(w.sum(), 1e-12)


def object_load(episode_dir, item, g, ctx, up, span):
    """The part group's weight along the motion over the joint's travel from the start state, in the asset frame: the largest
    effort it puts against the motion (e_open) and along it (e_hold)."""
    from scipy.spatial.transform import Rotation as Rot

    from fulldexart.grasp_synthesis import part_load as PL
    group = [int(x) for x in g['group']]
    m_by, src = PL.masses(Path(episode_dir), item['scenario'], group)
    out = dict(pids=group, mass_kg=round(sum(m_by.values()), 4) if m_by else None, mass_by_pid=m_by, mass_source=src)
    T = np.asarray(g['PV'], float)[np.asarray(g['PF'], np.int64)]
    a_ = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    c0 = (T.mean(1) * a_[:, None]).sum(0) / max(a_.sum(), 1e-12)
    out['com'] = np.round(c0, 5).tolist()
    if ctx is None or not m_by:
        return dict(out, e_open=0., e_hold=0., note='no mass or joint context')
    a = np.asarray(ctx['axis'], float)
    a /= np.linalg.norm(a)
    o = np.asarray(ctx['origin'], float)
    sgn = 1. if float(ctx.get('delta') or 1.) >= 0 else -1.
    th = np.linspace(0., abs(span), 65)
    gvec = -G * np.asarray(up, float) * out['mass_kg']
    if ctx.get('joint_type') in ('revolute', 'continuous'):
        tau = np.array([float(gvec @ (sgn * np.cross(a, o + Rot.from_rotvec(sgn * t * a).apply(c0 - o) - o))) for t in th])
        unit = 'N m'
    else:
        tau = np.full(len(th), float(gvec @ (sgn * a)))
        unit = 'N'
    Eh = -tau
    return dict(out, joint_type=ctx.get('joint_type'), travel=float(span), unit=unit, e_open=round(float(max(0., Eh.max())), 4),
                e_hold=round(float(max(0., (-Eh).max())), 4))


def geometry(item, device):
    """The grasped part posed at the start state: the whole object's collision field, the part with its rigid group repaired
    against it, its fine surface, the rest of the object as context, and the joint context moved with its ancestors."""
    from fulldexart.grasp_synthesis import affordance_field as COR
    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene import object_collision as OC
    from fulldexart.scene import part_mesh_repair as PMR
    from fulldexart.scene import part_obstruction as O
    a = O.Asset(item['category'], item['source'], item['model'], assets=item['assets'])
    pid = int(item['pid'])
    group = COR.rigid_group(a, pid)
    geo = {p['pid']: p for p in H.geometry(item['source'], item['model'], item['category'], assets=item['assets'])}
    values = dict(item['joint_values'])

    def posed(pids):
        Vs, Fs, off = [], [], 0
        for p in pids:
            if p not in geo:
                continue
            M = a.transform(p, values)
            v = np.asarray(geo[p]['vertices'], float) @ M[:3, :3].T + M[:3, 3]
            Vs.append(v)
            Fs.append(np.asarray(geo[p]['faces'], np.int64) + off)
            off += len(v)
        return (np.concatenate(Vs), np.concatenate(Fs)) if Vs else (np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    AV, AF = posed(list(a.points))
    PV, PF = posed(group)
    whole = OC.SceneCollision(AV, AF, device='cpu').build_grid(pitch=0.004, pad=0.06)
    whole.refine(PV.mean(0), radius=0.18, pitch=0.0015)
    whole = whole.to(device)
    PV, PF, _ = PMR.repair_part(PV, PF, whole, device)
    j = a.joint(pid)
    chain = a.chain(pid)
    M_anc = a.transform(chain[1], values) if len(chain) > 1 else np.eye(4)
    axis = M_anc[:3, :3] @ np.asarray(j['axis'], float)
    origin = M_anc[:3, :3] @ np.asarray(j['origin'], float) + M_anc[:3, 3]
    ctx = dict(axis=axis.tolist(), origin=origin.tolist(), joint_type=j['type'], delta=float(item.get('delta') or 1.0))
    if j['type'] in ('revolute', 'continuous'):
        ax = axis / np.linalg.norm(axis)
        t = (PV - origin) @ ax
        ctx['support'] = ((origin + 0.5 * (t.min() + t.max()) * ax).tolist(), float(0.5 * (t.max() - t.min())))
    CV, CF = posed([p for p in a.points if p not in group])
    Vf, Ff, Nf, _ = COR.fine_surface(PV, PF, field=whole, device=device)
    return dict(PV=PV, PF=PF, Vf=Vf, Ff=Ff, Nf=Nf, ctxV=np.asarray(CV, float), ctxF=np.asarray(CF, np.int64),
                com=part_com(PV, PF), ctx=ctx, group=[int(x) for x in group], values=values)


def field(episode_dir, device):
    """The task sense's affordance field of the episode's object -> dict(P, Q, rank, picked, seeds, ctx, load, group, values)."""
    from fulldexart.grasp_synthesis import affordance_field as COR
    from fulldexart.grasp_synthesis import chord_reach as CR
    item = episode_item(episode_dir)
    g = geometry(item, device)
    ctx = g['ctx']
    load = object_load(episode_dir, item, g, ctx, UP, abs(float(ctx.get('delta') or 0.)))
    pf = COR.proposal_field(g, lifted=False, hand=True, device=device, n_keep=N_KEEP, task_support=True, grip_margin=GRIP_MARGIN,
                            patch=CR.PATCH, coverage=True, patch_priced=True, load=load, arm=True, ego=None)
    cf, surf = pf['cf'], pf['surf']
    return dict(P=np.asarray(cf['P'], float), Q=np.asarray(cf['Q'], float), rank=np.asarray(surf['rank'], float),
                picked=[int(k) for k in surf['picked']], seeds=best_seeds(surf, cf['P'], cf['Q']), ctx=ctx, load=load,
                group=g['group'], values=g['values'])
