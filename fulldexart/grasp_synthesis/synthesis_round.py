"""Grasp synthesis round of one interaction episode for a set of (grasp template, hand) pairs.

Per pair the round first checks that the pair can be optimized (the hand-comfort gate: the template's placement source builds and
the wrist comfort model scores the placed hand), then places the template on the grasped part (grasp placement: seed grasps on
the articulation-aware grasp affordance field, ranked by the placement energy), optimizes the top placements for each frame of
the anatomical joint bounds (grasp optimization) and measures every optimized grasp (placement scoring: the evaluation record and
the collision measures at the episode's start state).

A closing whose motion ends at the part's closed end is synthesized on the episode's closed twin (the part posed at the end of
the motion) as round <tag>_cp; its grasps are carried back with the part to the episode's start and measured there. When the
twin fails the gate, the episode is synthesized at its start.

The placement (placement_stage.PLACEMENTS: 'stance_coupled' or 'plain') and the other-parts gate (placement_energy.GATES:
'hand_first' or 'field') are inputs of the round: the placement stage takes both, the grasp optimization's placement ranking
and the round's best-first order of its optimized grasps take the gate. The round writes its gate, and whether its grasped
part is the rigid group, to round_rules.json, where the placement scoring and the collision measures read them (one set of
rules per round folder: rounds with different settings take different tags).

Results: <runs>/<tag>/ (placements, optimization jobs, evaluation, collision measures, the round record round_<episode>.json);
optimized grasps: <episode>/stage3/grasp_joint_optimization_round_<tag>_<variant>/<candidate id>/.

    python -m fulldexart.grasp_synthesis.synthesis_round <tag> <episode> --pairs-file=<json> --episodes=<dir> --runs=<dir>
        [--placement={stance_coupled,plain}] [--gate={hand_first,field}]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# the two grasp optimizations of every placement: anatomical joint bounds in the bone x palm frames and in MANO's own frames
VARIANTS = ('bone', 'mano')
BOUNDS_FRAME = {'bone': 'bone', 'mano': 'mano'}
SEAT_VARIANT = 'placement'                 # the placements both optimizations start from
POOL_FOLDER = 'grasp_joint_optimization'            # the episode's own optimized grasps, evaluated beside the round's
STAGE_FAILURES = ('placement', 'optimization')      # stages whose failure leaves a pair unsettled
GATE_RULE = dict(hand_first='handfirst', field='field')      # the gates as round_rules.json names them
PY = sys.executable


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fit_folder(tag, variant):
    """Folder (under <episode>/stage3) of the round's optimized grasps of one variant."""
    return f'grasp_joint_optimization_round_{tag}_{variant}'


def pair_key(ep, grasp, side):
    return f'{ep}::{grasp}::{side}'


def _write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')
    tmp.replace(path)


class Round:
    """One round call: the episode folders, the results folders, the device and the inputs that differ between callers."""

    def __init__(self, episodes, runs, device, cfg, threads=3, par_fit=2, seats=None, closed_plan=True, rigid_group=True,
                 contact_patch_weight=None, seat_crop='midpoint', placement='stance_coupled', gate='hand_first',
                 scoring=True):
        self.episodes, self.runs, self.cfg = Path(episodes), Path(runs), cfg
        self.device, self.threads, self.par_fit = device, int(threads), int(par_fit)
        self.seats, self.closed_plan, self.rigid_group = seats, bool(closed_plan), bool(rigid_group)
        self.contact_patch_weight, self.seat_crop = contact_patch_weight, seat_crop
        self.placement, self.nontarget_gate = placement, gate     # the module docstring
        self.scoring = bool(scoring)                              # False: placements and optimizations alone
        self.stages = []

    # ------------------------------------------------------------------------------------------------------------------
    def stage(self, name, module, args, logf, threads):
        """Run one stage as its own process; its return code and time go to the round record."""
        t0 = time.time()
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
        cmd = [PY, '-u', '-m', f'fulldexart.grasp_synthesis.{module}'] + [str(a) for a in args] + ['--config', *self.cfg.overrides]
        Path(logf).parent.mkdir(parents=True, exist_ok=True)
        with open(logf, 'a', encoding='utf-8') as fh:
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        self.stages.append(dict(stage=name, module=module, rc=rc, seconds=round(time.time() - t0, 1), log=str(logf)))
        log(f'rc {rc} ({time.time() - t0:.0f}s): {name}', ' '.join(str(a) for a in args[:3]), '...')
        return rc

    def out(self, tag):
        d = self.runs / tag
        for sub in ('logs', 'fitjobs', 'scratch'):
            (d / sub).mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------------------------------------------------------
    def gate(self, tag, ep, pairs):
        """The hand-comfort gate: every pair's placement source builds and the wrist comfort model scores its hand.
        -> (report, None) or (None, reason)."""
        import numpy as np
        import torch
        from fulldexart.scene import joint_grasp_optimizer as J
        from fulldexart.grasp_synthesis import placement_comfort as SF
        comfort = SF.comfort_scorer(self.episodes / ep)
        if comfort is None:
            log('GATE: no hand-comfort scorer for', ep)
            return None, dict(reason='no hand-comfort scorer', pair=None)
        scratch = self.runs / tag / 'scratch' / ep / 'gate'
        report = {}
        for grasp, side in pairs:
            try:
                src = J.fitting_source(self.episodes / ep, grasp, scratch, self.device, hand_side=side)
            except Exception as exc:  # noqa: BLE001  (the pair cannot be placed on this episode)
                log('GATE: fitting_source failed', grasp, side, type(exc).__name__, str(exc)[:200])
                return None, dict(reason=f'{type(exc).__name__}: {str(exc)[:300]}', pair=pair_key(ep, grasp, side))
            with torch.no_grad():
                _v, jn = J.K.mano_forward(src['hand'], self.device)
            report[f'{grasp}::{side}'] = dict(
                comfort=round(float(comfort(jn.cpu().numpy().reshape(-1, 3), side)), 3),
                transl=[round(float(x), 5) for x in np.asarray(src['hand']['transl']).reshape(-1)],
                orientation_source=src.get('orientation_source') or (src.get('row') or {}).get('orientation_source'),
                part_faces=int(len(src['collision_faces'])), repair=src.get('part_repair'))
        log('GATE ok', json.dumps(report, default=str)[:2000])
        torch.cuda.empty_cache()                      # the stages run as processes of their own
        return report, None

    def episode_round(self, tag, ep, pairs):
        """Gate, placements, optimizations and evaluation of the pairs of one episode in round `tag`.
        -> None, or the gate failure {reason, pair}."""
        out = self.out(tag)
        (out / 'fitjobs' / ep).mkdir(parents=True, exist_ok=True)
        log(f'episode {ep} pairs {pairs} variants {list(VARIANTS)} threads {self.threads}')
        g, failure = self.gate(tag, ep, pairs)
        if failure is not None:
            return failure
        _write_json(out / 'logs' / f'gate_{ep}.json', g)
        seats = out / f'seats_{SEAT_VARIANT}_{ep}.json'
        if self.seats is not None:
            if not seats.exists():                  # given placements: no placement search
                given = self.seats if isinstance(self.seats, dict) else json.loads(Path(self.seats).read_text(encoding='utf-8'))
                _write_json(seats, {k: v for k, v in given.items() if k.split('::')[0] == ep})
                log('placements given', seats.name)
        else:
            spec = ','.join(f'{g_}:{s}' for g_, s in pairs)
            # one placement run for both variants, on one variant's share of the threads (its results may depend on the count)
            self.stage('placement', 'placement_stage',
                       [seats, ep, f'--episodes={self.episodes}', f'--pairs={spec}', f'--device={self.device}',
                        f'--trace={out / f"trace_{SEAT_VARIANT}_{ep}.json"}']
                       + ([f'--placement={self.placement}'] if self.placement != 'stance_coupled' else [])
                       + ([f'--gate={self.nontarget_gate}'] if self.nontarget_gate != 'hand_first' else []),
                       out / 'logs' / f'seats_{SEAT_VARIANT}_{ep}.log', max(1, self.threads // len(VARIANTS)))
        jobs = []
        if not seats.exists():
            log('no placements for', ep)
        else:
            placed = json.loads(seats.read_text(encoding='utf-8'))
            for v in VARIANTS:
                for key, rec in placed.items():
                    if not rec or not rec.get('all'):
                        log('no placement rows for', key, v)
                        continue
                    sub = out / 'fitjobs' / ep / f'{v}__{key.replace("::", "__")}.json'
                    sub.write_text(json.dumps({key: rec}), encoding='utf-8')
                    fit_log = out / 'logs' / f'fits_{v}_{key.replace("::", "__")}.log'
                    # Even on the first pass, an entirely gated pair needs only
                    # the infeasibility report and adapted placements.
                    from fulldexart.grasp_synthesis.optimization_stage import finish_if_complete
                    fit_dir = self.episodes / key.split('::')[0] / 'stage3' / fit_folder(tag, v)
                    top = int(self.cfg.grasp_synthesis.placement.top_k)
                    if finish_if_complete(sub, key, rec, fit_dir, self.nontarget_gate, top, fit_log):
                        continue
                    args = [sub, '--folder', fit_folder(tag, v), '--episodes', self.episodes, '--device', self.device,
                            '--bounds-frame', BOUNDS_FRAME[v], '--seat-crop', self.seat_crop]
                    if self.contact_patch_weight is not None:
                        args += ['--contact-patch-weight', self.contact_patch_weight]
                    if not self.rigid_group:
                        args += ['--no-rigid-group']
                    if self.nontarget_gate != 'hand_first':
                        args += [f'--gate={self.nontarget_gate}']
                    jobs.append((args, fit_log))
        log(len(jobs), 'optimization jobs')
        with ThreadPoolExecutor(self.par_fit) as pool:
            list(pool.map(lambda j: self.stage('optimization', 'optimization_stage', j[0], j[1], max(1, self.threads // self.par_fit)),
                          jobs))
        if self.scoring:
            self.evaluate(tag, ep, [pair_key(ep, g_, s) for g_, s in pairs])
        return None

    def evaluate(self, tag, ep, keys):
        out = self.runs / tag
        spec = ','.join(f'{v}={fit_folder(tag, v)}' for v in VARIANTS) + f',pool={POOL_FOLDER}'
        self.stage('evaluation', 'placement_scoring', [out / f'eval_{ep}.json', spec] + keys + [f'--episodes={self.episodes}',
                                                                             f'--device={self.device}'],
                   out / 'logs' / f'eval_{ep}.log', self.threads)

    def recollide(self, tag, ep):
        self.stage('collision', 'validation_round_collision', [ep, tag, f'--episodes={self.episodes}', f'--runs={self.runs}',
                                                    f'--device={self.device}'],
                   self.runs / tag / 'logs' / f'collide_{ep}.log', self.threads)

    # ------------------------------------------------------------------------------------------------------------------
    def closed_round(self, tag, ep, keys):
        """The closing on the episode's closed twin, carried back to the start. -> the closed-plan record, or None when the
        episode is synthesized at its start (its motion does not end closed, or the twin fails the gate)."""
        import shutil
        from fulldexart.pipeline import closed_state as CT
        from fulldexart.grasp_synthesis import closed_plan_carry as CCP
        out = self.out(tag)
        if CT.plan_end(self.episodes / ep, cfg=self.cfg) is None:
            return None
        twin = Path(CT.build(self.episodes / ep, cfg=self.cfg))
        tw, ttag = twin.name, f'{tag}_cp'
        out_t = self.out(ttag)
        for f in ('round_rules.json', 'seat_ranking.json'):
            if (out / f).exists():
                shutil.copyfile(out / f, out_t / f)
        tkeys = [pair_key(tw, *k.split('::')[1:]) for k in keys]
        tpf = out_t / f'pairs_{tw}.json'
        tpf.write_text(json.dumps(tkeys), encoding='utf-8')
        failure = self.episode_round(ttag, tw, [tuple(k.split('::')[1:]) for k in tkeys])
        if failure is not None:
            rec = dict(twin=tw, twin_round=ttag, planned='start', why='the twin failed the hand-comfort gate', gate=failure)
            _write_json(out / f'closed_plan_{ep}.json', rec)
            log(f'closed plan: {tw} fails the gate -> {ep} synthesized at the start')
            return None
        if not self.scoring:                           # the carry follows with the scoring
            return dict(twin=tw, twin_round=ttag, planned='closed')
        self.recollide(ttag, tw)
        carry = CCP.carry_episode(ttag, tag, tw, runs=self.runs, episodes=self.episodes)
        freed = 0
        for c in (self.episodes / tw / 'stage3').glob(f'grasp_joint_optimization_round_{ttag}_*/*/non_target_sdf*.npz'):
            try:
                freed += c.stat().st_size
                c.unlink()
            except OSError:
                pass
        self.evaluate(tag, ep, keys)
        self.recollide(tag, ep)
        rec = dict(twin=tw, twin_round=ttag, planned='closed', carry=carry, freed_twin_sdf_mb=round(freed / 2 ** 20))
        _write_json(out / f'closed_plan_{ep}.json', rec)
        log(f'closed plan: {ep} synthesized on {tw} (round {ttag}), carried back into {tag}: {carry}')
        return rec

    def run(self, tag, ep, pairs_file):
        """The round of the episode's pairs in `pairs_file` (pair keys <episode>::<grasp>::<side>). -> the round record."""
        t0 = time.time()
        out = self.out(tag)
        rules = dict(nontarget_gate=GATE_RULE[self.nontarget_gate], grasp_group='rigid' if self.rigid_group else 'part')
        cur = json.loads((out / 'round_rules.json').read_text(encoding='utf-8')) if (out / 'round_rules.json').exists() else {}
        if any(cur.get(k) != v for k, v in rules.items()):
            _write_json(out / 'round_rules.json', dict(cur, **rules))
        if not (out / 'seat_ranking.json').exists():   # the placement ranking's wrist term (read by the placement scoring)
            _write_json(out / 'seat_ranking.json', {'wrist': 'surprisal'})
        keys = [k for k in json.loads(Path(pairs_file).read_text(encoding='utf-8')) if k.split('::')[0] == ep]
        pairs = [tuple(k.split('::')[1:]) for k in keys]
        record = dict(tag=tag, episode=ep, pairs=keys, status='ok', planned='start')
        closed = self.closed_round(tag, ep, keys) if self.closed_plan else None
        if closed is not None:
            record.update(planned='closed', twin=closed['twin'], twin_round=closed['twin_round'])
        else:
            failure = self.episode_round(tag, ep, pairs)
            if failure is not None:
                record.update(status='gate_failed', gate=failure)
            elif self.scoring:
                self.recollide(tag, ep)
        record['stages'] = self.stages
        record['stage_failures'] = [s for s in self.stages if s['rc'] != 0 and s['stage'] in STAGE_FAILURES]
        record['fits'] = fits_of(self.episodes, self.runs, tag, ep, keys, gate=self.nontarget_gate) if record['status'] == 'ok' else {}
        record['seconds'] = round(time.time() - t0, 1)
        _write_json(out / f'round_{ep}.json', record)
        return record


def fits_of(episodes, runs, tag, ep, keys, gate='hand_first'):
    """{pair key: {variant: [optimized grasp folders]}} of the round's pairs, best placement first (the placement energy's order
    under the round's gate; a closing's grasps carried from its twin follow the twin's placements, carried with them)."""
    from fulldexart.grasp_synthesis import optimization_stage as FS
    from fulldexart.grasp_synthesis import placement_energy as SE
    f = Path(runs) / tag / f'seats_{SEAT_VARIANT}_{ep}.json'
    placed = json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}
    out = {}
    for k in keys:
        _ep, grasp, side = k.split('::')
        rows = [r for r in ((placed.get(k) or {}).get('all') or []) if r.get('kind') in FS.KINDS]
        rows.sort(key=lambda r: SE.seat_energy(r, r.get('chord_energy', 0.), gate))
        order = list(dict.fromkeys(FS.candidate_id(grasp, side, r) for r in rows))
        per = {}
        for v in VARIANTS:
            d = Path(episodes) / ep / 'stage3' / fit_folder(tag, v)
            done = {p.name for p in d.iterdir() if (p / 'joint_grasp_trace.npz').exists()} if d.is_dir() else set()
            mine = {c for c in done if c.startswith(grasp + '__') and c.endswith('__left') == (side == 'left')}
            ranked = [c for c in order if c in mine] + sorted(mine - set(order))
            per[v] = [str(d / c) for c in ranked]
        out[k] = per
    return out


def rounds_root():
    """Default folder of the round results folders."""
    from fulldexart import paths
    return Path(paths.get('outputs')) / 'grasp_synthesis' / 'rounds'


def fit(episode_dir, pairs, *, seats=None, closed_plan=True, rigid_group=True, contact_patch_weight=None, seat_crop='midpoint',
        placement='stance_coupled', gate='hand_first', tag='fit', runs=None, cfg=None, device=None, threads=3,
        par_fit=2):
    """The grasp optimization step of the interaction plans: the round of `pairs` [(grasp template, hand)] on the episode folder
    `episode_dir`, with the inputs the plans set: given placements `seats` (a placements file, or its mapping
    {'<episode>::<template>::<hand>': {best, all}}; no placement search), the closed-state plan, the rigid group as the grasped
    part, the contact-patch task term weight (None: the configuration's), the target crop ('midpoint': the template's primitive
    centred on the placement's opposition midpoint; 'moved': the primitive carried rigidly with the palm from the template's own
    placement), the placement ('stance_coupled' or 'plain'; with given placements nothing is placed and it has no effect) and
    the other-parts gate ('hand_first' or 'field'; the module docstring). Results of round `tag` under `runs`. A pair whose
    placement source cannot be built on the episode fails the gate ('gate_failed') and has no optimized grasp; an episode
    without a hand-comfort scorer is 'failed'.
    -> {status ('ok', 'gate_failed', 'failed'), round, variant, fits: {(template, hand): the best placement's optimized grasp
        folder}, dir: the first pair's folder, fits_all: {(template, hand): {variant: [folders, best first]}} (every variant,
        [] when it has none), folders: {variant: its optimized grasps' folder}, round_dir: <runs>/<tag>, evaluation: the
        placement scoring's file (records '<episode>::<template>::<hand>::<variant>'), reason, record}.
    The folders in `fits` and `dir` are those of `variant` (joint bounds in the bone x palm frames)."""
    from fulldexart import config
    cfg = cfg or config.load()
    ep = Path(episode_dir)
    runs = Path(runs) if runs is not None else rounds_root()
    out = runs / tag / 'calls' / ep.name
    out.mkdir(parents=True, exist_ok=True)
    keys = [pair_key(ep.name, g, s) for g, s in pairs]
    pf = out / 'pairs.json'
    pf.write_text(json.dumps(keys), encoding='utf-8')
    cmd = [sys.executable, '-u', '-m', 'fulldexart.grasp_synthesis.synthesis_round', tag, ep.name, f'--pairs-file={pf}',
           f'--episodes={ep.parent}', f'--runs={runs}', f'--device={device or cfg.runtime.device}', f'--threads={threads}',
           f'--par-fit={par_fit}', f'--seat-crop={seat_crop}']
    if seats is not None:
        sf = out / 'seats.json' if isinstance(seats, dict) else Path(seats)
        if isinstance(seats, dict):
            sf.write_text(json.dumps(seats), encoding='utf-8')
        cmd.append(f'--seats={sf}')
    cmd += [] if closed_plan else ['--no-closed-plan']
    cmd += [] if rigid_group else ['--no-rigid-group']
    cmd += [] if contact_patch_weight is None else [f'--contact-patch-weight={contact_patch_weight}']
    cmd += [] if placement == 'stance_coupled' else [f'--placement={placement}']
    cmd += [] if gate == 'hand_first' else [f'--gate={gate}']
    cmd += ['--config', *cfg.overrides]
    with open(out / 'round.log', 'a', encoding='utf-8') as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    rf = runs / tag / f'round_{ep.name}.json'
    rec = json.loads(rf.read_text(encoding='utf-8')) if rf.exists() else {}
    variant = VARIANTS[0]
    fits_all, fits = {}, {}
    for (g, s), k in zip(pairs, keys):
        per = (rec.get('fits') or {}).get(k) or {}
        fits_all[(g, s)] = per
        if per.get(variant):
            fits[(g, s)] = per[variant][0]
    status, reason = 'ok', None
    if rc not in (0, 3) or not rec:
        status, reason = 'failed', f'the round exited with {rc} (log {out / "round.log"})'
    elif rec.get('status') == 'gate_failed' and (rec.get('gate') or {}).get('pair') is None:
        status, reason = 'failed', f"the episode has no hand-comfort scorer ({(rec.get('gate') or {}).get('reason')})"
    elif rec.get('status') == 'gate_failed':
        status, reason = 'gate_failed', (rec.get('gate') or {}).get('reason')
    elif rec.get('stage_failures'):
        status, reason = 'failed', 'stage failures: ' + ', '.join(f"{x['stage']} rc {x['rc']}" for x in rec['stage_failures'])
    elif len(fits) < len(pairs):
        status, reason = 'failed', 'no optimized grasp for ' + ', '.join(f'{g}::{s}' for g, s in pairs if (g, s) not in fits)
    first = fits.get(tuple(pairs[0])) if pairs else None
    return dict(status=status, reason=reason, round=tag, variant=variant, fits=fits, dir=first, fits_all=fits_all, record=rec,
                round_dir=str(runs / tag), evaluation=str(runs / tag / f'eval_{ep.name}.json'),
                folders={v: str(ep / 'stage3' / fit_folder(tag, v)) for v in VARIANTS})


def main(argv=None):
    from fulldexart import config
    from fulldexart.parallel import stop_without_memory
    p = argparse.ArgumentParser(description='Grasp synthesis round of one interaction episode.')
    p.add_argument('tag', help='round name: results folder <runs>/<tag>')
    p.add_argument('episode', help='interaction episode folder name')
    p.add_argument('--pairs-file', required=True, type=Path, help='json list of pair keys <episode>::<grasp template>::<hand>')
    p.add_argument('--episodes', required=True, type=Path, help='folder of the interaction episode folders')
    p.add_argument('--runs', required=True, type=Path, help='folder of the round results folders')
    p.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    p.add_argument('--threads', type=int, default=3, help='CPU threads of the round')
    p.add_argument('--par-fit', type=int, default=2, help='grasp optimizations run at a time')
    p.add_argument('--seats', type=Path, default=None, help='given placements (json by pair key): no placement search')
    p.add_argument('--no-closed-plan', action='store_true', help='synthesize closings at the episode start')
    p.add_argument('--no-rigid-group', action='store_true', help='the grasped part alone, not its rigid group, is the target')
    p.add_argument('--contact-patch-weight', type=float, default=None, help='contact-patch task term weight (default: config)')
    p.add_argument('--seat-crop', default='midpoint', choices=('moved', 'midpoint'),
                   help='target crop of the optimization: at the placement\'s opposition midpoint, or moved with the placement')
    p.add_argument('--placement', default='stance_coupled', choices=('stance_coupled', 'plain'),
                   help="seed selection: per pair at its own stance, or the episode's seeds at its first-ranked stance")
    p.add_argument('--gate', default='hand_first', choices=('hand_first', 'field'),
                   help='the other parts: by the hand-first collisions, or also by the distance-field clearance')
    p.add_argument('--no-scoring', action='store_true',
                   help="place and optimize only: the scoring, and a closing's carry from its twin, are left to a later call")
    p.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = p.parse_args(argv)
    cfg = config.load(a.config)
    stop_without_memory()                             # else the gate would take it for a grasp that does not fit
    r = Round(a.episodes, a.runs, a.device or cfg.runtime.device, cfg, threads=a.threads, par_fit=a.par_fit, seats=a.seats,
              closed_plan=not a.no_closed_plan, rigid_group=not a.no_rigid_group, contact_patch_weight=a.contact_patch_weight,
              seat_crop=a.seat_crop, placement=a.placement, gate=a.gate, scoring=not a.no_scoring)
    rec = r.run(a.tag, a.episode, a.pairs_file)
    log('round', a.tag, a.episode, rec['status'], rec['planned'], f"{len(rec['stage_failures'])} stage failures")
    sys.exit(3 if rec['status'] == 'gate_failed' else 0)


if __name__ == '__main__':
    main()
