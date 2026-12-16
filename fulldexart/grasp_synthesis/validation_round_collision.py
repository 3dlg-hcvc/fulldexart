"""Hand-first collision measures of a round's optimized grasps: the object-field penetration check misses open zero-thickness
panels (a passing pinch with a door panel through its fingers), so every optimized grasp the round evaluated is measured with
validation_collision (object surface inside the capped hand, hand edges cutting object triangles), split into the grasped part and
everything else. A round whose round_rules.json names the rigid grasp group counts the feature part's rigid group as the
grasped part. Writes <runs>/<tag>/collide_<episode>.json.

    python -m fulldexart.grasp_synthesis.validation_round_collision <episode> <tag> [<tag> ...] --episodes DIR --runs DIR
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

# the placement source's geometric infeasibility (joint_grasp_optimizer._candidate_inputs): the grasp's placed seed has no part
# geometry to fit or orient against in this scene
GEOMETRIC = ('has no semantic-part surface inside its primitive/contact observation volume',
             'has no stable geometry-to-palm orientation axis')


def recollide(ep, tags, episodes, runs, device, unsourced=None):
    """The hand-first measures of every optimized grasp in the evaluations <runs>/<tag>/eval_<ep>.json. With `unsourced` (a
    dict), a record whose grasp source the episode's scene cannot build (GEOMETRIC) is listed there ({record key: reason}) and
    left out, as is every later record of the same grasp and hand, and the measures file is written even when every record is
    left out; any other error is raised. Without it, every error is raised."""
    from fulldexart.grasp_synthesis import validation_collision as BC
    from fulldexart.grasp_synthesis import validation_meshes as BG
    from fulldexart.grasp_synthesis.validation_report import round_rules
    episodes, runs = Path(episodes), Path(runs)
    geos, done, bad = {}, {}, {}                           # the episode's own optimized grasps are shared by every round
    for tag in tags:
        ev = runs / tag / f'eval_{ep}.json'
        if not ev.exists():
            print('no evaluation', tag, ep); continue
        rigid = round_rules(runs / tag).get('grasp_group') == 'rigid'
        out_f = runs / tag / f'collide_{ep}.json'
        out = json.loads(out_f.read_text(encoding='utf-8')) if out_f.exists() else {}
        for rk, rec in json.loads(ev.read_text(encoding='utf-8')).items():
            g, s, v = rec['grasp'], rec['side'], rec['variant']
            folder = 'grasp_joint_optimization' if v == 'pool' else f'grasp_joint_optimization_round_{tag}_{v}'
            key = (g, s, rigid)
            if key in bad:
                unsourced[rk] = bad[key]
                continue
            if key not in geos:
                try:
                    geos[key] = BG.Geo(episodes / ep, g, s, device, rigid_group=rigid)
                except (RuntimeError, ValueError) as exc:
                    msg = str(exc)
                    if unsourced is None or not any(m in msg for m in GEOMETRIC):
                        raise
                    bad[key] = unsourced[rk] = f'{type(exc).__name__}: {msg[:300]}'
                    print('no grasp source', tag, rk.split('::', 1)[1], bad[key], flush=True)
                    continue
            geo = geos[key]
            res = out.setdefault(rk, {})
            for f in rec.get('all') or []:
                if f['fit'] in res:
                    continue
                if (folder, f['fit']) in done:
                    res[f['fit']] = done[(folder, f['fit'])]; continue
                d = BG.fit_dir(episodes / ep, folder, f['fit'])
                if d is None:
                    continue
                t0 = time.time()
                z = np.load(d / 'joint_grasp_trace.npz', allow_pickle=True)
                m = BC.measure(np.asarray(z['hand_vertices'][-1], float), np.asarray(z['hand_faces'], np.int64), geo.OV, geo.OF,
                               part=geo.part, device=device, part_tree=geo.part_tree)
                m.pop('inside_points', None); m.pop('inside_is_part', None)
                m['seconds'] = round(time.time() - t0, 1)
                res[f['fit']] = done[(folder, f['fit'])] = m
                print(tag, rk.split('::', 1)[1], f['fit'][-36:], {k: m[k] for k in ('in_part_mm', 'in_other_mm', 'cuts_other', 'seconds')}, flush=True)
            out_f.write_text(json.dumps(out, indent=1), encoding='utf-8')
        if unsourced is not None and not out_f.exists():
            out_f.write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('hand-first measures done', ep, flush=True)


def main(argv=None):
    from fulldexart import config
    from fulldexart.grasp_synthesis import determinism
    p = argparse.ArgumentParser(description="Hand-first collision measures of the rounds' optimized grasps of one episode.")
    p.add_argument('episode', help='interaction episode folder name')
    p.add_argument('tags', nargs='+', help='round names (results folders <runs>/<tag>)')
    p.add_argument('--episodes', type=Path, required=True, help='folder of the interaction episode folders')
    p.add_argument('--runs', type=Path, required=True, help='folder of the round results folders')
    p.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    p.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    determinism.apply(cfg)
    recollide(a.episode, a.tags, a.episodes, a.runs, a.device or cfg.runtime.device)


if __name__ == '__main__':
    main()
