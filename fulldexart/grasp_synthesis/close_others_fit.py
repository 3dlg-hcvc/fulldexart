"""The other oppositions of a multi-opposition grasp closed onto chords of their own before the grasp optimization.

A grasp placement puts the hand on one chord (the template's first opposition). Before the optimization, on the optimizer's own
hand, each other opposition gets an antipodal chord through the part anchored at its pad nearer the part, and the fingers are
re-posed (wrist fixed, joint bounds projected) so its pads sit on that chord's ends, facing it as the template faces its pair.
A grasp without a second opposition, or whose other oppositions find no chord, starts as placed. Writes close_others.json.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _opposition_term(J, hand, grasp, device):
    import torch
    with torch.no_grad():
        V, _ = J.K.mano_forward(hand, device)
    rh = bool(hand['is_rhand'])
    lab = J.K.contact_faces_for_hand(grasp.get('contact_groups'), is_rhand=rh, device=device)
    fr = J.K.mano_faces({'is_rhand': True}, device)
    return J.OPPX.OppositionPreservationTerm.build(V, grasp.get('virtual_fingers'), grasp.get('oppositions'), lab, J.HR.region_of_vertex(),
                                                  fr if rh else fr[:, [0, 2, 1]], np.eye(3), device=device), V


def close_at_start(source, episode, device, bounds_frame='bone'):
    """(source with the closed hand, info); the source unchanged with info['skipped'] when there is nothing to close."""
    import trimesh
    from fulldexart.scene import joint_grasp_optimizer as J
    from fulldexart.scene.native_smplx_hand import episode_context, bind_seed
    from fulldexart.scene.hand_joint_bounds import HandJointBounds
    from fulldexart.grasp_synthesis import close_others as CO
    hand = bind_seed(source['hand'], source.get('native_smplx_hand') or episode_context(episode), device)
    g = source['grasp']
    opp, V0 = _opposition_term(J, hand, g, device)
    if opp is None or len(opp.groups) < 2:
        return source, dict(skipped='fewer than two oppositions')
    # the template's facings (pad normal . pair axis is rigid-invariant: the authored pose at the placement's wrist)
    authored = np.asarray(g['params']['hand_pose'], np.float32).reshape(-1)
    if bool(g['params'].get('is_rhand', True)) != bool(hand['is_rhand']):
        authored = (authored.reshape(-1, 3) * np.array([1, -1, -1], np.float32)).reshape(-1)
    oT, VT = _opposition_term(J, dict(hand, hand_pose=authored), g, device)
    fref = {}
    for gi, grp in enumerate(oT.groups):
        na, nb, ca, cb = CO.group_geometry(oT, VT, grp)
        u_ = (cb - ca) / (cb - ca).norm()
        fref[gi] = (float(na @ u_), float(nb @ u_))
    bounds = HandJointBounds(SimpleNamespace(params=hand, K=J.K), frame=bounds_frame)
    part = trimesh.Trimesh(np.asarray(source['collision_vertices'], float), np.asarray(source['collision_faces']), process=False)
    hp, info, targets = CO.close_others(hand, opp, None, J.K.mano_forward, device, bounds=bounds, facing_ref=fref, part=part,
                                        select='ray')
    if not [gi for gi in sorted(targets) if gi > 0]:
        return source, dict(info, skipped='no chord for the other oppositions')
    return dict(source, hand=dict(hand, hand_pose=hp)), info


def close_and_record(source, episode, candidate_id, output, device, bounds_frame='bone'):
    """close_at_start, its record written to <output>/close_others.json; the source to optimize."""
    try:
        source, info = close_at_start(source, episode, device, bounds_frame)
    except Exception as exc:  # noqa: BLE001  (the grasp is optimized as placed)
        info = dict(skipped=f'{type(exc).__name__}: {str(exc)[:200]}')
    try:
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / 'close_others.json').write_text(json.dumps(dict(opts=[], **{str(k): v for k, v in info.items()}),
                                                                    default=str, indent=1), encoding='utf-8')
    except OSError:
        pass
    c1 = info.get(1) or {}
    print(f"   close_others {candidate_id}: " + (f"skipped ({info['skipped']})" if 'skipped' in info else
          f"chord {(c1.get('chord') or {}).get('chord_mm')} mm, pads off {c1.get('start_off_mm')} -> {c1.get('end_off_mm')} mm"),
          flush=True)
    return source
