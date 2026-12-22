"""Grasp optimization of the top grasp placements of one (episode, grasp template, hand) pair.

    python -m fulldexart.grasp_synthesis.optimization_stage <placements json> --folder <name> [--device cuda:0] [--bounds-frame mano]
        [--gate {hand_first,field}]

The placements of the pair are ranked by the placement energy (with the placement stage's other-parts gate,
placement_energy.GATES); the top ones that pass every placement gate are optimized, each from its adapted fingers (the fingers
the placement's checks closed onto the part), with the target crop rebuilt at the placement, each opposition patch anchored
near its grasp chord's end, and the other oppositions of a multi-opposition template closed onto chords of their own. Each
optimized grasp goes to <episode>/stage3/<folder>/<candidate id>/; a pair whose placements all fail the gates is reported
infeasible (<folder>/<grasp>[__left].infeasible.json).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

KINDS = ('seated', 'regrip', 'prim')     # placement kinds that are optimized
SEAT_ANCHOR_M = 0.004                    # each opposition patch is held within this distance of its grasp chord's end
SEAT_ANCHOR_WEIGHT = 2.0e4
KIND_SUFFIX = {'regrip': '_rg', 'prim': '_pr'}   # candidate id suffix of a placement kind


def adapted_starts(seats, *, log=None, return_data=False):
    """Write the adapted placements and optionally return their in-memory records instead of the path."""
    d = json.loads(seats.read_text(encoding='utf-8'))
    n = 0
    for key, rec in d.items():
        for r in (rec or {}).get('all') or []:
            hp = (r.get('adapt') or {}).get('hand_pose')
            if hp is not None and r.get('hand'):
                r['hand']['hand_pose_seat'] = r['hand'].get('hand_pose')
                r['hand']['hand_pose'] = hp
                n += 1
    out = seats.with_name(seats.stem + '.adapted.json')
    out.write_text(json.dumps(d), encoding='utf-8')
    print(f'{n} placements start from their adapted fingers ({out.name})', file=log, flush=True)
    return d if return_data else out


def candidate_id(grasp, side, r):
    """The grasp candidate id of a placement row."""
    return (f"{grasp}__seat{r['family']}_roll{int(r['roll']):+d}" + KIND_SUFFIX.get(r.get('kind'), '')
            + ('n' if r.get('axis_sign', 1.) < 0 else '') + ('__left' if side == 'left' else ''))


def ranked_candidates(key, rec, out_dir, gate, *, log=None):
    """Rank once in placement order for ties and record failures if every seat is gated."""
    from fulldexart.grasp_synthesis import placement_energy as SE

    rows = [r for r in rec['all'] if r.get('kind') in KINDS]
    rows.sort(key=lambda r: SE.seat_energy(r, r.get('chord_energy', 0.), gate))
    eligible = [r for r in rows if not SE.gates_failed(r, gate)]
    if not eligible:
        _, grasp, side = key.split('::')
        names = ('penetration_or_collision', 'opposition_not_across', 'pins_not_facing', 'non_target_clearance')
        count = {n: sum(1 for r in rows if SE.seat_energy_terms(r, r.get('chord_energy', 0.), gate)[1][n]) for n in names}
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = grasp + ('__left' if side == 'left' else '')
        (out_dir / f'{stem}.infeasible.json').write_text(json.dumps(dict(
            key=key, seats=len(rows), gate_failures=count,
            reason='no seat passes the seat gates: the grasp is reported infeasible on this part'), indent=1), encoding='utf-8')
        print(key, 'INFEASIBLE: no seat passes the gates', count, file=log, flush=True)
    return eligible


def finish_if_complete(seats, key, rec, out_dir, gate, top, log_path):
    """Avoid starting a worker when fit_pair would skip every selected seat."""
    _, grasp, side = key.split('::')
    # Adaptation changes only the starting hand pose, which the ranking ignores.
    with log_path.open('a', encoding='utf-8') as log:
        rows = ranked_candidates(key, rec, out_dir, gate, log=log)
        if any(not (out_dir / candidate_id(grasp, side, r) / 'joint_grasp_trace.json').exists()
               for r in rows[:top]):
            return False
        adapted_starts(seats, log=log)
    return True


def fit_pair(seats, folder, episodes, device, top=4, bounds_frame='bone', seat_crop_mode='midpoint', rigid_group=True,
             contact_patch_weight=None, seed=0, gate='hand_first'):
    """Optimize the top `top` gate-passing placements of each pair in the placements file `seats` (episode folders under
    `episodes`) into <episode>/stage3/<folder>/."""
    from fulldexart.scene import joint_grasp_optimizer as J
    from fulldexart.grasp_synthesis.grasp_optimization import fit
    from fulldexart.grasp_synthesis.close_others_fit import close_and_record
    from fulldexart.grasp_synthesis.optimization_crop import seat_crop
    from fulldexart.grasp_synthesis.placement import opposition_patches_of
    from fulldexart.grasp_synthesis.grasp_optimization import PATCH_WEIGHT
    contact_patch_weight = PATCH_WEIGHT if contact_patch_weight is None else contact_patch_weight
    data = adapted_starts(Path(seats), return_data=True)
    episodes = Path(episodes)
    for key, rec in data.items():
        ep, grasp, side = key.split('::')
        cands = ranked_candidates(key, rec, episodes / ep / 'stage3' / folder, gate)
        full = rec
        placement_cache = {}
        coarse_cache = {}
        for r in cands[:top]:
            # a placement row stores its hand under 'hand'; the best row's hand otherwise
            hand = r.get('hand') or (full['best'].get('hand') if full.get('best') and full['best'].get('family') == r['family']
                                     and full['best'].get('roll') == r['roll'] else None)
            if hand is None:
                print('no stored placement for', key, r['family'], r['roll'], flush=True)
                continue
            cid = candidate_id(grasp, side, r)
            out = episodes / ep / 'stage3' / folder / cid
            if (out / 'joint_grasp_trace.json').exists():
                continue
            t0 = time.time()
            src = J.fitting_source(episodes / ep, grasp, out, device, hand_side=side, placement_cache=placement_cache)
            placed_hand = src['hand']
            src['hand'] = dict(src['hand'], global_orient=np.asarray(hand['global_orient'], np.float32),
                               transl=np.asarray(hand['transl'], np.float32))
            if hand.get('hand_pose') is not None:
                src['hand']['hand_pose'] = np.asarray(hand['hand_pose'], np.float32)
            try:
                # the primitive moves with the hand from the source placement to the grasp placement
                fv, ff, prim = seat_crop(dict(src, hand=placed_hand), src['hand'], device, mode=seat_crop_mode)
            except Exception as exc:  # noqa: BLE001
                print(f"{ep[19:30]} {cid}: seat crop FAILED {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                out.mkdir(parents=True, exist_ok=True)
                (out / 'fit_error.txt').write_text(f'seat crop: {type(exc).__name__}: {exc}', encoding='utf-8')
                continue
            src = dict(src, fit_vertices=fv, fit_faces=ff, primitive=prim)
            src = dict(src, source_candidate_id=grasp, grasp_template=src['row']['grasp_template'])
            try:
                anchor = None
                if r.get('chord'):
                    pt = opposition_patches_of(src, device)
                    if pt is not None:
                        opp, group, ia, ib = pt
                        ends = np.asarray([r['chord']['p'], r['chord']['q']], float)
                        if (r.get('axis_sign') or 1.) < 0:          # the placement's sense -1 puts the first pad on q
                            ends = ends[::-1].copy()
                        fl, fc = opp.faces, group.faces
                        import torch
                        indices = torch.as_tensor([ia, ib], dtype=torch.long, device=device)
                        anchor = dict(centres=lambda v, fl=fl, fc=fc, idx=indices: J.OPPX.OppositionPreservationTerm._patch_geometry(v, fl, fc)[1][idx],
                                      targets=ends, radius_m=SEAT_ANCHOR_M, weight=SEAT_ANCHOR_WEIGHT)
                src = close_and_record(src, episodes / ep, cid, out, device, bounds_frame=bounds_frame)
                # Keep only the shared coarse grid in memory across seat fits.
                rep = fit(src, episodes / ep, cid, out, device, seat_anchor=anchor, bounds_frame=bounds_frame, rigid_group=rigid_group,
                          contact_patch_weight=contact_patch_weight, seed=seed, cache_fields=False, coarse_cache=coarse_cache)
            except Exception as exc:  # noqa: BLE001  (e.g. no opposed geometry near a far placement)
                print(f"{ep[19:30]} {cid}: FAILED {type(exc).__name__}: {str(exc)[:120]} ({time.time() - t0:.0f}s)", flush=True)
                (out / 'fit_error.txt').write_text(f'{type(exc).__name__}: {exc}', encoding='utf-8')
                continue
            m = rep.get('final_metrics', {})
            print(f"{ep[19:30]} {cid}: {rep.get('decision')} painted max gap {m.get('painted_contact_max_gap_mm', m.get('contact_max_gap_mm'))} "
                  f"pen {m.get('whole_object_max_penetration_mm')} ({time.time() - t0:.0f}s)", flush=True)


def main(argv=None):
    from fulldexart import config
    from fulldexart.grasp_synthesis import determinism
    p = argparse.ArgumentParser(description='Grasp optimization of the top grasp placements of one pair.')
    p.add_argument('seats', type=Path, help='placements json of one (episode, grasp, side) pair')
    p.add_argument('--folder', required=True, help='output folder under <episode>/stage3')
    p.add_argument('--episodes', type=Path, required=True, help='folder of the episode folders')
    p.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    p.add_argument('--bounds-frame', default='bone', choices=('bone', 'mano'), help='frame of the anatomical joint bounds')
    p.add_argument('--seat-crop', default='midpoint', choices=('moved', 'midpoint'), help='how the target crop follows the placement')
    p.add_argument('--no-rigid-group', action='store_true', help='the grasped part alone is the non-target contact target')
    p.add_argument('--contact-patch-weight', type=float, default=None, help='contact-patch task term weight (default: config)')
    p.add_argument('--gate', default='hand_first', choices=('hand_first', 'field'),
                   help='the other parts: by the hand-first collisions (hand_first) or also by the distance-field clearance (field)')
    p.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    gs = cfg.grasp_synthesis
    seed = determinism.apply(cfg)
    from fulldexart.grasp_synthesis.grasp_optimization import PATCH_WEIGHT
    weight = a.contact_patch_weight if a.contact_patch_weight is not None else (PATCH_WEIGHT if gs.optimization.contact_patch_task else 0.)
    fit_pair(a.seats, a.folder, a.episodes, a.device or cfg.runtime.device, top=int(gs.placement.top_k), bounds_frame=a.bounds_frame,
             seat_crop_mode=a.seat_crop, rigid_group=not a.no_rigid_group, contact_patch_weight=weight, seed=seed, gate=a.gate)


if __name__ == '__main__':
    main()
