"""Grasp validation rules applied to the placement scoring's records of an optimized grasp:

  * penetration: the hand-shape check (the hand-first measures): the grasped part at most PART_IN_HAND_MM inside the closed
    hand (fingertip compression), any other part at most OTHER_IN_HAND_MM (the winding number of the closed hand at the object's
    surface samples); without hand-first measures, the hand at most 0.75 mm deep in the object's signed field.
  * pads: every painted pad within NEAR_MM of the part, facing it: the part's surface there within FACING_DEG of parallel to the
    pad (best of the faces within 1 mm of the contact, |n_pad . n_face|, independent of the part mesh's orientation), and the
    part IN FRONT of the pad: the part's surface within SIDE_R of the contact not inside the hand deeper than PART_IN_HAND_MM
    (dense local samples, winding number of the closed hand); a pad touching the surface with the part behind it has that
    surface inside the finger. Only pads that fail the placement scoring's facing test are measured again (this angle is
    never larger, so passing pads stay passing).
  * finger overlap: at most OVERLAP_MM between the hand's own fingers; no self-collision where the overlap is not measured.
  * the optimization's contact patch / action / anatomy gates.
"""
import json
from pathlib import Path

import numpy as np

NEAR_MM, FACING_DEG, PART_IN_HAND_MM, OTHER_IN_HAND_MM, OVERLAP_MM, SIDE_R = 1.5, 60.0, 1.5, 0.75, 1.0, 0.010
DENSE_SAMPLES = 400000            # part-surface samples for the side check (seed 0); faces near the contact: pad_contact._PROBES (+-1 mm)


def placement_records(run_dir, ep, fit):
    """The placement scoring's record of optimized grasp fit['fit'] (variant fit['variant']) in <run_dir>/eval_<ep>.json and its
    hand-first measures (collide_<ep>.json) -> (record, measures); None where missing."""
    ev = Path(run_dir) / f'eval_{ep}.json'
    g = col = None
    key = None
    if ev.exists():
        for rk, rec in json.loads(ev.read_text(encoding='utf-8')).items():
            for h in rec.get('all') or []:
                if h['fit'] == fit['fit'] and (g is None or rk.endswith(fit['variant'])):
                    g, key = h, rk
        cf = ev.with_name(ev.name.replace('eval_', 'collide_'))
        if cf.exists() and g is not None:
            col = (json.loads(cf.read_text(encoding='utf-8')).get(key) or {}).get(fit['fit'])
    return g, col


class Geo:
    """The repaired part the placement scoring measured against (placement_scoring.EpisodeGeo of the episodes under `episodes`) and the
    hand's region map, built on first use."""

    def __init__(self, episodes, device):
        self.episodes, self.device = Path(episodes), device
        self.ready = False

    def setup(self):
        if self.ready:
            return
        from fulldexart.grasp_synthesis import placement_scoring as BE
        from fulldexart.grasp_synthesis.validation_geometry import gwn
        from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
        from fulldexart.scene import pad_contact as PC
        self.BE, self.PC, self.gwn = BE, PC, gwn
        self.reg = np.asarray(HR.region_of_vertex())
        self.ready = True

    def pad_v2(self, ep, fit_dir, finger):
        """(facing angle independent of the mesh orientation, deg; the part's depth inside the hand near the contact, mm; the
        samples it was read at) for one painted pad (finger id as the placement scoring's)."""
        import trimesh
        self.setup()
        PC = self.PC
        geo = self.BE.EpisodeGeo.get(self.episodes / ep, self.device, comfort=False)
        z = np.load(Path(fit_dir) / 'joint_grasp_trace.npz', allow_pickle=True)
        V = np.asarray(z['hand_vertices'][-1], float)
        F = np.asarray(z['hand_faces'], np.int64)
        cf = np.asarray(z['contact_faces'], np.int64).reshape(-1)
        T = V[F]
        c0 = V.mean(0)
        sgn = 1.0 if np.einsum('ij,ij->i', T[:, 0] - c0, np.cross(T[:, 1] - c0, T[:, 2] - c0)).sum() >= 0 else -1.0
        fin = np.array([np.bincount([PC.FINGER_OF_REGION.get(int(self.reg[v]), 5) for v in F[f]]).argmax() for f in cf])
        fs = cf[fin == finger]
        S = np.concatenate([PC._BARY @ V[F[f]] for f in fs])
        N = np.repeat(np.array([sgn * np.cross(V[F[f]][1] - V[F[f]][0], V[F[f]][2] - V[F[f]][0]) for f in fs]), len(PC._BARY), axis=0)
        cp, dist, tid = trimesh.proximity.closest_point(geo.part, S)
        k = int(np.argmin(dist))
        n, c = N[k] / np.linalg.norm(N[k]), cp[k]
        _, _, near = trimesh.proximity.closest_point(geo.part, c[None] + PC._PROBES)
        fn = geo.part.face_normals[np.unique(np.r_[near, tid[k]])]
        facing = float(np.degrees(np.arccos(np.clip(np.abs(fn @ n).max(), -1., 1.))))
        # the side: the part's surface around the contact must not be inside the hand (dense local samples)
        if not hasattr(geo, '_dense'):
            geo._dense = trimesh.sample.sample_surface(geo.part, DENSE_SAMPLES, seed=0)[0]
        P = geo._dense[np.linalg.norm(geo._dense - c, axis=1) < SIDE_R]
        depth = 0.0
        if len(P):
            w = self.gwn(P, V, F)
            ins = P[np.abs(w) > .5]
            if len(ins):
                depth = float(trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), ins)[1].max() * 1000)
        return facing, depth, len(P)


def rescore(run_dir, ep, f, geo):
    """(passes, failed rules, pad details) for one evaluated optimized grasp of episode `ep` whose records lie in `run_dir`. f needs
    'fit', 'variant', 'fit_dir' (joint_grasp_trace.npz / .json) and 'scoring_pass' = the verdict of validation_report.load(collide=True)
    (hand-first checks included): a grasp that passed it passes (these rules are never stricter than that verdict)."""
    if f.get('scoring_pass'):
        return True, [], []
    g, col = placement_records(run_dir, ep, f)
    if g is None:
        return False, ['no placement record'], []
    tj = Path(f['fit_dir']) / 'joint_grasp_trace.json'
    m = (json.loads(tj.read_text(encoding='utf-8')).get('final_metrics') or {}) if tj.exists() else {}
    fails, det = [], []
    for q in g.get('pads') or []:
        if q['near_mm'] > NEAR_MM:
            fails.append(f"pad off the part ({q['near_mm']:.1f} mm)")
        elif q['facing_deg'] > FACING_DEG:
            fac, depth, n = geo.pad_v2(ep, f['fit_dir'], q['finger'])
            det.append(dict(finger=q['finger'], old_facing=q['facing_deg'], facing_v2=round(fac, 1), side_depth_mm=round(depth, 2), side_samples=n))
            if fac > FACING_DEG:
                fails.append(f'pad at a grazing angle ({fac:.0f} deg)')
            elif depth > PART_IN_HAND_MM:
                fails.append(f'pad behind the surface (part {depth:.1f} mm inside the finger)')
    if not g.get('pads'):
        fails.append('no painted pads measured')
    fp = m.get('finger_penetration_max_mm')
    if fp is not None and fp > OVERLAP_MM:
        fails.append(f'fingers overlap {fp:.2f} mm')
    if fp is None and int(m.get('self_collision_count') or 0) > 0:
        fails.append('hand self-collision')
    for k, nm in (('contact_patch_gate_pass', "fitter's patch gate"), ('action_gate_pass', "fitter's action gate"),
                  ('finger_anatomy_valid', "fitter's anatomy gate")):
        if not m.get(k, True):
            fails.append(nm)
    if col is None:                                   # no hand-shape measure: the field check for this grasp
        if (g.get('penetration_mm') or 0) > 0.75:
            fails.append(f"hand {g['penetration_mm']:.1f} mm inside the object (field; no hand-shape measure)")
    else:
        if col['in_part_mm'] > PART_IN_HAND_MM:
            fails.append(f"part {col['in_part_mm']:.1f} mm inside the hand")
        if col['in_other_mm'] > OTHER_IN_HAND_MM:
            fails.append(f"another part {col['in_other_mm']:.1f} mm inside the hand")
    return not fails, fails, det


def validated_dir(round_dir):
    """The folder of round `round_dir`'s validated set: <runs>/<round>_validated."""
    d = Path(round_dir)
    return d.parent / f'{d.name}_validated'


def validate_episode(episode_dir, round_dir, out_dir=None, device=None):
    """The validation rules on one episode's evaluated grasps of round `round_dir` (<runs>/<round>): every optimized grasp of a
    prehensile record judged by rescore() (push records keep their verdict; a grasp whose folder
    <episode>/stage3/grasp_joint_optimization_round_<round>_<variant>/<fit> has no trace keeps its verdict, 'no fit folder').
    Writes the validated set into out_dir (default validated_dir(round_dir)):
      eval_<episode>.json     the evaluation with passes = passes_hf = the rules' verdict, scoring_passes / scoring_passes_hf = the
                              evaluation's verdicts and failed_rules = the failed rules (where any failed)
      collide_<episode>.json  the hand-first measures (unchanged)
      round_rules.json        the round's rules + fits_of = <round> (the folder of the optimized grasps), seat_ranking.json
    -> {record key: {fit: {scored, rules, fails, pads}}}; {} when the round has no evaluation of the episode."""
    import shutil
    from fulldexart import config
    from fulldexart.grasp_synthesis import validation_report as BR
    ep_dir, rd = Path(episode_dir), Path(round_dir)
    ep = ep_dir.name
    out = Path(out_dir) if out_dir is not None else validated_dir(rd)
    ev_f = rd / f'eval_{ep}.json'
    if not ev_f.exists():
        return {}
    geo = Geo(ep_dir.parent, device or config.load().runtime.device)
    verdicts = {}
    for rk, rec in BR.load([str(ev_f)], collide=True).items():
        if rec.get('variant') == 'push':
            continue
        for f in rec.get('all') or []:
            scored = bool(f['passes'])
            d = ep_dir / 'stage3' / f"grasp_joint_optimization_round_{rd.name}_{rec['variant']}" / f['fit']
            if not (d / 'joint_grasp_trace.npz').exists():
                verdicts.setdefault(rk, {})[f['fit']] = dict(scored=scored, rules=scored, fails=['no fit folder'], pads=[])
                continue
            try:
                ok, fails, det = rescore(rd, ep, dict(fit=f['fit'], variant=rec['variant'], fit_dir=str(d), scoring_pass=scored), geo)
            except (KeyError, OSError, ImportError):
                raise                                   # a configuration entry, a model file or an input is missing
            except Exception as exc:  # noqa: BLE001  (a grasp the rules cannot measure keeps its verdict, with the reason)
                ok, fails, det = scored, [f'rescore error {type(exc).__name__}: {exc}'[:200]], []
            verdicts.setdefault(rk, {})[f['fit']] = dict(scored=scored, rules=bool(ok), fails=fails, pads=det)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'round_rules.json').exists():
        (out / 'round_rules.json').write_text(json.dumps(dict(BR.round_rules(rd), fits_of=rd.name)), encoding='utf-8')
    if (rd / 'seat_ranking.json').exists() and not (out / 'seat_ranking.json').exists():
        shutil.copy2(rd / 'seat_ranking.json', out / 'seat_ranking.json')
    ev = json.loads(ev_f.read_text(encoding='utf-8'))
    for rk, rec in ev.items():
        for f in rec.get('all') or []:
            v = (verdicts.get(rk) or {}).get(f['fit'])
            if v is None:
                continue
            f['scoring_passes'], f['scoring_passes_hf'] = f.get('passes'), f.get('passes_hf')
            f['passes'] = f['passes_hf'] = bool(v['rules'])
            if v['fails']:
                f['failed_rules'] = v['fails']
    (out / f'eval_{ep}.json').write_text(json.dumps(ev), encoding='utf-8')
    if (rd / f'collide_{ep}.json').exists():
        shutil.copy2(rd / f'collide_{ep}.json', out / f'collide_{ep}.json')
    return verdicts
