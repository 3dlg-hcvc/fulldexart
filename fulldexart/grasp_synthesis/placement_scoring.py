"""Placement scoring: every optimized grasp of a pair measured the same way from its optimization trace.

Per (episode, grasp template, hand) pair and variant (a stage3 folder of optimized grasps), every optimized grasp is measured
on the repaired part and the object's field: the worst / mean painted-pad gap to the part, the penetration (the field at the
hand's vertices and face centres), how deep the part sits inside the hand (the hand's generalized winding number at part
samples), and the wrist's comfort percentile at the episode's stance. The pass rule:
  - pads: each painted pad (the contact faces grouped by finger) has its nearest point within 1.5 mm of the part and faces the
    part there (angle between the pad's outward normal and the direction to the part <= PAD_FACING_DEG);
  - penetration <= 0.75 mm, finger overlap <= 0.1 mm (no self-collision where it is not measured), the optimization's contact
    patch / action / anatomy gates, and the non-target clearance >= -0.75 mm (`passes`; `passes_hf` leaves the non-target
    condition to the hand-first collision measures, validation_round_collision; `passes_corner` is the stricter pad check with every
    painted-pad vertex within 1.5 mm, recorded beside the rule).
The variant's result for the pair is its best optimized grasp (passing first, then the worst pad, then penetration). Crashed
optimizations (fit_error.txt) are counted.

    python -m fulldexart.grasp_synthesis.placement_scoring <out json> <variants> <episode::grasp::side> ... --episodes DIR
    variants: name=folder[,name=folder...] (folders under <episode>/stage3)
"""
import argparse
import json
from pathlib import Path

import numpy as np

PAD_FACING_DEG = 60.            # a painted pad faces the part when its normal is within this angle of the direction to it


class EpisodeGeo:
    """The episode's repaired grasped part, its surface samples, the object's field and the wrist comfort scorer."""
    cache = {}

    def __init__(self, episode_dir, device, comfort=True):
        import trimesh
        from fulldexart.scene import episode_object as EO, object_collision as OC, part_mesh_repair as PMR
        from fulldexart.grasp_synthesis import grasp_transfer as GT
        d = Path(episode_dir)
        self.device = device
        rows = json.loads((d / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8'))['candidates']
        pid = int(next(r['feature_pid'] for r in rows if r.get('feature_pid') is not None))
        data = EO.load_object(d / 'stage3')
        V, F = data['part_world'][pid]
        feat = GT.grasp_feature_for_pid(d / 'stage3' / 'articulated_object_parts.npz', pid, data['object_world_matrix'], 'cylinder')
        field = OC.SceneCollision.for_episode(d / 'stage3', device=device).build_grid(pitch=0.004, pad=0.06,
                cache_path=d / 'stage3/collision_cache/whole_object_signed_4mm.npz')
        field.refine(feat['center'], radius=0.18, pitch=0.0015,
                     cache_path=d / 'stage3/collision_cache' / f"interaction_{'_'.join(f'{v:+.3f}' for v in feat['center'])}_signed_1p5mm.npz")
        self.field = field.to(device)
        Vr, Fr, _ = PMR.repair_part(V, F, self.field, device)
        self.part = trimesh.Trimesh(Vr, Fr, process=False)
        self.samples, _ = trimesh.sample.sample_surface_even(self.part, 6000, seed=0)
        self.comfort = None
        if comfort:
            try:
                from fulldexart.grasp_synthesis import placement_comfort as SF
                self.comfort = SF.comfort_scorer(d)
            except Exception:  # noqa: BLE001  (no comfort scorer for this episode: the percentile is left out)
                pass

    @classmethod
    def get(cls, episode_dir, device, comfort=True):
        key = (str(episode_dir), str(device), bool(comfort))
        if key not in cls.cache:
            cls.cache[key] = EpisodeGeo(episode_dir, device, comfort=comfort)
        return cls.cache[key]


def rest_ok(m, pen, nontarget=True):
    """Every pass condition but the pads': penetration, finger overlap (or no self-collision when unmeasured), the recorded
    patch / action / anatomy gates, other parts. nontarget=False leaves out the other-parts condition read from the
    optimization's field (non_target_min_clearance_mm >= -0.75): other parts are then judged by the hand-first measures."""
    fp = m.get('finger_penetration_max_mm')
    nt = m.get('non_target_min_clearance_mm')
    return bool(pen <= 0.75 and (fp is None or fp <= 0.1)
                and (fp is not None or int(m.get('self_collision_count') or 0) == 0)
                and m.get('contact_patch_gate_pass', True) and m.get('action_gate_pass', True) and m.get('finger_anatomy_valid', True)
                and (not nontarget or nt is None or nt >= -0.75))


def pad_contact(geo, V, F, cf):
    """The pad check (pad_contact.measure) on the repaired part, oriented by the object's field."""
    from fulldexart.scene import pad_contact as PC
    return PC.measure(V, F, cf, geo.part, PC.torch_field(geo.field, geo.device))


def measure(geo, d, side):
    """The validation record of one optimized grasp (folder d with joint_grasp_trace.npz / .json)."""
    import torch
    import trimesh
    from fulldexart.scene import pad_contact as PC
    from fulldexart.grasp_synthesis.validation_geometry import gwn
    z = np.load(d / 'joint_grasp_trace.npz', allow_pickle=True)
    V = np.asarray(z['hand_vertices'][-1], float); F = np.asarray(z['hand_faces'], np.int64)
    rep = json.loads((d / 'joint_grasp_trace.json').read_text(encoding='utf-8'))
    m = rep.get('final_metrics') or {}
    # painted pads: the trace's contact faces
    cf = np.asarray(z['contact_faces'], np.int64).reshape(-1) if 'contact_faces' in z.files else np.zeros(0, np.int64)
    pins = np.unique(F[cf]) if len(cf) else np.zeros(0, np.int64)
    gap = trimesh.proximity.closest_point(geo.part, V[pins])[1] * 1000 if len(pins) else np.array([np.nan])
    dense = np.concatenate([V, V[F].mean(1)])
    with torch.no_grad():
        sd = geo.field.signed_distance(torch.tensor(dense, dtype=torch.float32, device=geo.device)).reshape(-1).cpu().numpy() * 1000
    pen = float(max(0., -sd.min()))
    near = geo.samples[np.linalg.norm(geo.samples - V.mean(0), axis=1) < 0.15]
    depth = 0.
    if len(near):
        ins = near[np.abs(gwn(near, V, F)) > .5]
        if len(ins):
            depth = float(trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), ins)[1].max() * 1000)
    comfort = None
    if geo.comfort is not None:
        try:
            from fulldexart.scene import joint_grasp_optimizer as J
            T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
            params = dict(betas=T(z['hand_betas']), hand_pose=T(z['hand_pose'][-1]), global_orient=T(z['hand_global_orient'][-1]),
                          transl=T(z['hand_transl'][-1]), is_rhand=bool(z['hand_is_rhand']), scale=float(z['hand_scale']),
                          native_smplx_hand=json.loads(str(z['native_smplx_hand_json'])))
            with torch.no_grad():
                _v, jn = J.K.mano_forward(params, geo.device)
            comfort = geo.comfort(jn.detach().cpu().numpy().reshape(-1, 3), side)
        except Exception:  # noqa: BLE001  (a hand the comfort model cannot score: no percentile)
            comfort = None
    fp = m.get('finger_penetration_max_mm')
    nt = m.get('non_target_min_clearance_mm')
    ok = rest_ok(m, pen)
    pc = pad_contact(geo, V, F, cf)
    pads_ok = PC.ok(pc, PAD_FACING_DEG)
    return dict(fit=d.name, worst_pad_mm=round(float(np.nanmax(gap)), 2), mean_pad_mm=round(float(np.nanmean(gap)), 2),
                fitter_worst_pad_mm=round(float(m.get('painted_contact_max_gap_mm') or np.nan), 2), penetration_mm=round(pen, 2),
                part_in_hand_mm=round(depth, 2), finger_overlap_mm=fp, non_target_clearance_mm=nt, comfort_pct=comfort,
                passes=pads_ok and ok, passes_corner=bool(float(np.nanmax(gap)) <= 1.5) and ok,
                passes_hf=pads_ok and rest_ok(m, pen, nontarget=False), nt_ok=bool(nt is None or nt >= -0.75),
                pad_near_mm=round(float(pc['pad_near_mm']), 2), pad_facing_deg=pc['pad_facing_deg'], pad_rule='contact', pads=pc['pads'])


def evaluate(out, variants, pairs, episodes, device):
    """The records of every (pair, variant) into the json `out` (kept records with optimized grasps or crashes are not
    measured again): {<episode>::<grasp>::<side>::<variant>: {episode, grasp, side, variant, fits, crashes, best, all, crashed}}."""
    out, episodes = Path(out), Path(episodes)
    res = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
    for key in pairs:
        ep, grasp, side = key.split('::')
        geo = None
        for name, folder in variants:
            rk = f'{key}::{name}'
            if rk in res and (res[rk]['fits'] or res[rk]['crashes']):
                continue                                   # an empty record (no optimized grasp yet) is evaluated again
            fits, crashes, crashed = [], 0, []
            root = episodes / ep / 'stage3' / folder
            for d in (sorted(root.glob(f'{grasp}__*')) if root.exists() else []):
                if d.name.endswith('__left') != (side == 'left'):
                    continue
                if (d / 'joint_grasp_trace.npz').exists():
                    if geo is None:
                        geo = EpisodeGeo.get(episodes / ep, device)
                    try:
                        fits.append(measure(geo, d, side))
                    except Exception as exc:  # noqa: BLE001  (an unreadable trace is reported and left out)
                        print('  measure failed', d.name, type(exc).__name__, str(exc)[:100], flush=True)
                elif (d / 'fit_error.txt').exists():
                    crashes += 1
                    crashed.append(dict(fit=d.name, error=(d / 'fit_error.txt').read_text(encoding='utf-8')[:160]))
            best = min(fits, key=lambda f: (not f['passes'], f['worst_pad_mm'], f['penetration_mm'])) if fits else None
            res[rk] = dict(episode=ep, grasp=grasp, side=side, variant=name, fits=len(fits), crashes=crashes, best=best,
                           all=fits, crashed=crashed)
            b = best or {}
            print(f"{grasp:16s} {side[0]} {name:13s} fits {len(fits):2d} crash {crashes:2d} | "
                  f"best: pass {b.get('passes')} pad {b.get('worst_pad_mm')} pen {b.get('penetration_mm')} in-hand {b.get('part_in_hand_mm')} "
                  f"comfort {b.get('comfort_pct')}", flush=True)
            out.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    out.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    return res


def main(argv=None):
    from fulldexart import config
    from fulldexart.grasp_synthesis import determinism
    p = argparse.ArgumentParser(description='Placement scoring of the optimized grasps of (episode, grasp, side) pairs.')
    p.add_argument('out', type=Path, help='evaluation json (<runs>/<tag>/eval_<episode>.json)')
    p.add_argument('variants', help='name=folder[,name=folder...]: the variants and their folders under <episode>/stage3')
    p.add_argument('pairs', nargs='+', help='pair keys <episode>::<grasp template>::<hand>')
    p.add_argument('--episodes', type=Path, required=True, help='folder of the interaction episode folders')
    p.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    p.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    determinism.apply(cfg)
    evaluate(a.out, [v.split('=', 1) for v in a.variants.split(',')], a.pairs, a.episodes, a.device or cfg.runtime.device)


if __name__ == '__main__':
    main()
