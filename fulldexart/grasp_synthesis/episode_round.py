"""Grasp synthesis rounds of one interaction episode: every prehensile grasp template of the episode's pool for the hands of each
round, then the push placements of its non-prehensile templates.

The (grasp template, hand) pairs of all rounds are placed and optimized side by side, as many at once as fit (fulldexart.parallel),
each in a results folder of its own (<runs>/<tag>/pairs/<template>__<hand>/); one call per round then scores every optimized grasp.
For pairs that this leaves unsettled (a stage that failed or ran out of memory), the round runs once per pair, each call with the
pairs settled so far plus the next one (placements and optimized grasps already made are kept, the evaluation covers every pair so
far). The optimization's regenerable collision caches are deleted after each call. A pair whose hand-comfort gate fails is recorded
and left out of later calls. The part's load along the motion (stage3/part_load.json) and the grasped part's rigid group
(stage3/grasp_group.json) are written first when missing.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PY = sys.executable
ONE_PAIR = dict(ram_gb=8, gpu_gb=6.5, cores=2)     # what a pair takes at most: its two optimizations and the call that runs them


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def _save(path, obj):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')
    os.replace(tmp, path)


def run(cmd, logf, env=None):
    """One step as its own process; -> its return code."""
    logf = Path(logf)
    logf.parent.mkdir(parents=True, exist_ok=True)
    with open(logf, 'a', encoding='utf-8') as fh:
        fh.write(f'\n{time.strftime("%F %T")} $ {" ".join(map(str, cmd))}\n')
        fh.flush()
        return subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode


def episode_pool(episode_dir, exclude=()):
    """The grasp templates of the episode's interaction that its object supports, split by execution mode, without the
    excluded templates -> (prehensile, non-prehensile, scenario). The episode's own interaction record is compiled on its
    object, and its grasp pool is the one the bound action draws from."""
    from fulldexart.representation.schemas import POOL_KINDS, grasp_pool
    from fulldexart.scene import config as scene_config
    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene import compile_episode as P
    from fulldexart.grasp_synthesis.grasp_execution_policy import grasp_execution
    ep = Path(episode_dir)
    sc = json.loads((ep / 'scenario.json').read_text(encoding='utf-8'))
    record = json.loads((ep / 'interaction_episode.json').read_text(encoding='utf-8'))
    assets, category = scene_config.asset_collection(ep), sc['object_class']
    row = H.catalog_row(sc['asset_id'], assets=assets, category=category)
    bound = P.compile_episode(record, row, category, assets=assets, episode_name=ep.name)[ep.name]
    episode, program, action = bound['episode'], bound['program'], bound['action']
    nodes = {n['id']: n for n in program['nodes']}
    pool_id = next(x['from'] for x in program['edges'] if x['to'] == action['id'] and nodes[x['from']]['kind'] in POOL_KINDS)
    supported, _ = P.supported_grasps(episode, grasp_pool(episode, bound['classes'], pool_id=pool_id), row, category)
    modes = dict(prehensile=[], nonprehensile=[])
    for g in sorted({x['grasp_template'] for x in supported} - set(exclude)):
        modes[grasp_execution(g)].append(g)
    return modes['prehensile'], modes['nonprehensile'], sc


def plan_sides(episode_dir, device='cpu', tie_rule=True):
    """The hands of the episode's hand plan: the plan's first side; when the hand rule has no
    preference (a seeded draw) the wrist-cost rule at the affordance field's seed grasps decides (hand_choice), both hands
    within its margin. -> (sides, record)."""
    ep = Path(episode_dir)
    sc = json.loads((ep / 'scenario.json').read_text(encoding='utf-8'))
    plan = {}
    try:
        plan = json.loads((ep / 'stage3' / 'on_demand' / 'on_demand_report.json').read_text(encoding='utf-8'))['hand']
        side = (plan.get('order') or [None])[0] or sc.get('hand_dominant') or 'right'
    except (OSError, ValueError, KeyError):
        side = sc.get('hand_dominant') or 'right'
    rec = dict(hand_plan=dict(rule=plan.get('rule'), order=plan.get('order'), reason=plan.get('reason')))
    sides = [side]
    if tie_rule and 'seeded draw' in (plan.get('reason') or ''):
        from fulldexart.grasp_synthesis import hand_choice as HC
        try:
            picked, choice = HC.choose(ep, device=device)
            if picked:
                sides = picked
        except Exception as exc:  # noqa: BLE001  (no affordance-field seeds for the rule: the plan's side)
            choice = dict(error=f'{type(exc).__name__}: {exc}'[:300])
        choice.update(coin_flip=side, used=sides)
        rec['hand_choice'] = choice
    return sides, rec


def push_templates(cfg, pool_push):
    """The non-prehensile templates the push placement places: the configured list, or the episode pool's ('pool'), without the
    excluded templates."""
    t = cfg.grasp_synthesis.push.templates
    exclude = set(cfg.grasp_synthesis.exclude_templates or ())
    return [g for g in (pool_push if t == 'pool' else t) if g not in exclude]


def _free_caches(ep, tag, pair=None):
    """Deletes the collision caches of the round's optimized grasps (of one pair's, when given). -> the bytes freed."""
    _ep, grasp, side = pair.split('::') if pair else (None, None, None)
    freed = 0
    for c in (ep / 'stage3').glob(f'grasp_joint_optimization_round_{tag}_*/{grasp + "__" if pair else ""}*/non_target_sdf*.npz'):
        if pair is None or c.parent.name.endswith('__left') == (side == 'left'):
            freed += c.stat().st_size
            c.unlink()
    return freed


def _drop_grasps(ep, tag, pair):
    """Deletes the round's optimized grasps of a pair."""
    _ep, grasp, side = pair.split('::')
    for c in (ep / 'stage3').glob(f'grasp_joint_optimization_round_{tag}_*/{grasp}*'):
        name = c.name.removesuffix('.infeasible.json')
        if (name.split('__')[0] == grasp) and name.endswith('__left') == (side == 'left'):
            shutil.rmtree(c) if c.is_dir() else c.unlink()


def _join(parts, runs, tag):
    """Joins the placements, their traces and the seed selections of pairs placed side by side (their results folders `parts`, in
    the order of the pairs) into the files of round `tag`."""
    for t in (tag, f'{tag}_cp'):
        joined = {}
        for part in parts:
            for f in sorted((part / t).glob('*_placement_*')):
                (runs / t).mkdir(parents=True, exist_ok=True)
                if f.suffix == '.npz':                  # the part's chord field, the same for every pair
                    shutil.copyfile(f, runs / t / f.name)
                elif f.name.startswith(('seats_', 'trace_', 'seedwrist_')):
                    mine = runs / t / f.name
                    if f.name not in joined:
                        joined[f.name] = json.loads(mine.read_text(encoding='utf-8')) if mine.exists() else {}
                    joined[f.name].update(json.loads(f.read_text(encoding='utf-8')))
        for name, d in joined.items():
            (runs / t / name).write_text(json.dumps(d, indent=1), encoding='utf-8')


class EpisodeRound:
    """The round `tag` of one episode for the hands `sides`: the grasp templates `prehensile` (and `push`) of its pool, results in
    <runs>/<tag>/, the episode record `st` in <runs>/<tag>/synthesis_<episode>.json."""

    def __init__(self, ep, tag, sides, runs, cfg, *, prehensile, nonprehensile, threads, par_fit, closed_plan):
        self.ep, self.tag, self.sides, self.runs, self.cfg = ep, tag, list(sides), runs, cfg
        self.threads, self.par_fit, self.closed_plan = threads, par_fit, closed_plan
        self.out = runs / tag / 'calls' / ep.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.record = runs / tag / f'synthesis_{ep.name}.json'
        self.st = json.loads(self.record.read_text(encoding='utf-8')) if self.record.exists() else {}
        self.st.pop('error', None)
        self.push = push_templates(cfg, nonprehensile)
        load = json.loads((ep / 'stage3' / 'part_load.json').read_text(encoding='utf-8'))
        self.st.update(episode=ep.name, tag=tag,
                       part_load={k: load.get(k) for k in ('mass_kg', 'e_open', 'e_hold', 'unit', 'mass_source', 'note')},
                       pool=dict(prehensile=prehensile, nonprehensile=nonprehensile, push=self.push), sides=self.sides)
        self.pairs = [f'{ep.name}::{g}::{sd}' for sd in self.sides for g in prehensile]
        self.done = self.st.setdefault('pairs_done', [])
        self.gate_failed = self.st.setdefault('gate_failed', {})
        self.alone = {}                              # pair -> (return code, round record) of its placement and optimizations
        _save(self.out / 'pairs.json', self.pairs)
        self.save()

    def save(self):
        _save(self.record, self.st)

    def unsettled(self):
        return [x for x in self.pairs if x not in self.done and x not in self.gate_failed]

    def folder(self, pair):
        """The results folder of a pair's own placement and optimizations."""
        return self.runs / self.tag / 'pairs' / '__'.join(pair.split('::')[1:])

    def call(self, keys, pairs_file, where, logf, env, pair=None, options=()):
        """One call of the round for the pairs `keys`, results under `where` -> (return code, the round record); `pair`: the
        pair the call settles, recorded with its time and, when a stage fails, its failure."""
        ep, tag = self.ep, self.tag
        _save(pairs_file, keys)
        t1 = time.time()
        cmd = [PY, '-u', '-m', 'fulldexart.grasp_synthesis.synthesis_round', tag, ep.name, f'--pairs-file={pairs_file}',
               f'--episodes={ep.parent}', f'--runs={where}', '--device=cuda:0', f'--threads={self.threads}', f'--par-fit={self.par_fit}']
        cmd += list(options) + ([] if self.closed_plan else ['--no-closed-plan'])
        cmd += ['--config', *self.cfg.overrides]
        rc = run(cmd, logf, env)
        if options:                                 # other pairs are still being optimized: this pair's caches only
            freed = _free_caches(ep, tag, pair) + _free_caches(ep.parent / f'{ep.name}_cp', f'{tag}_cp', pair)
        else:
            freed = _free_caches(ep, tag)
        rf = where / tag / f'round_{ep.name}.json'
        rec = json.loads(rf.read_text(encoding='utf-8')) if rf.exists() else {}
        if rc == 0 and rec.get('stage_failures'):
            rc = 1                                  # a placement / optimization stage failed: the pair is not settled
            self.st.setdefault('stage_failures', []).append(dict(pair=pair, stages=rec['stage_failures'], at=round(time.time())))
        self.st.setdefault('pair_runs', []).append(dict(pair=pair, rc=rc, s=round(time.time() - t1, 1), freed_mb=round(freed / 2 ** 20)))
        return rc, rec

    def synthesize_pair(self, pair, env):
        """Places and optimizes one pair in its own results folder; its scoring follows with the others'."""
        d = self.folder(pair)
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        self.alone[pair] = self.call([pair], d / 'pair.json', d, d / 'round.log', env, pair, ['--no-scoring'])
        log(f'{pair}: placed and optimized, rc {self.alone[pair][0]} ({time.time() - t0:.0f}s)')

    def gate_verdict(self, pair, rec):
        """Records a pair that fails the hand-comfort gate (a missing comfort scorer is not the pair's verdict)."""
        gate = rec.get('gate') or {}
        if gate.get('pair') is not None or gate.get('reason') != 'no hand-comfort scorer':
            self.gate_failed[pair] = str(gate.get('reason'))[-400:]

    def score(self, env):
        """Scores every pair that was placed and optimized, in one call."""
        for x, (rc, rec) in self.alone.items():
            if rc == 3:
                self.gate_verdict(x, rec)
        ok = [x for x in self.pairs if x in self.alone and self.alone[x][0] == 0]
        # a closing is scored in one call only when its pairs were all synthesized at the same state (the twin, or the start)
        if ok and len({self.alone[x][1].get('planned') for x in ok}) == 1:
            _join([self.folder(x) for x in ok], self.runs, self.tag)
            rc, _rec = self.call([x for x in self.pairs if x in self.done or x in ok], self.out / 'pairs_all.json', self.runs,
                                 self.out / 'rounds.log', env)
            if rc == 0:
                self.done.extend(ok)
        for x in self.unsettled():                  # made again from the start, so that no grasp of another state stays
            _drop_grasps(self.ep, self.tag, x)
            _drop_grasps(self.ep.parent / f'{self.ep.name}_cp', f'{self.tag}_cp', x)
        self.save()

    def settle(self, pair, env):
        """The round of the pairs settled so far and `pair`: for a pair that was not settled beside the others."""
        rc, rec = self.call([x for x in self.pairs if x in self.done or x == pair], self.out / f'pairs_{self.pairs.index(pair) + 1:02d}.json',
                            self.runs, self.out / 'rounds.log', env, pair)
        if rc == 0:
            self.done.append(pair)
        elif rc == 3:
            self.gate_verdict(pair, rec)
        self.save()

    def finish(self, env):
        """The push placements, then the record of the round."""
        if self.push and not (self.st.get('push') or {}).get('rc') == 0:
            self.place_pushes(env)
        evaluated = (self.runs / self.tag / f'eval_{self.ep.name}.json').exists()
        self.st.update(done=evaluated and len(self.done) == len(self.pairs) - len(self.gate_failed) > 0, settled=True, pairs=self.pairs)
        self.save()
        log(f'{self.ep.name} round {self.tag}: optimized {len(self.done)}/{len(self.pairs)} pairs (gate failed '
            f'{len(self.gate_failed)}), push rc {(self.st.get("push") or {}).get("rc")}')

    def place_pushes(self, env):
        """The push placements of the non-prehensile templates, on the closed twin when the round built one."""
        ep, tag, episodes = self.ep, self.tag, self.ep.parent
        push_pairs = [f'{ep.name}::{g}::{sd}' for sd in self.sides for g in self.push]
        _save(self.out / 'pairs_push.json', ([x for x in self.pairs if x in self.done] or self.pairs) + push_pairs)
        twin = episodes / f'{ep.name}_cp'
        target = twin.name if (self.closed_plan and twin.exists()) else ep.name
        t0 = time.time()
        top = int(self.cfg.grasp_synthesis.push.top_k)
        rc = run([PY, '-u', '-m', 'fulldexart.grasp_synthesis.push_placement', tag, target, f'--pairs-file={self.out / "pairs_push.json"}',
                  f'--episodes={episodes}', f'--runs={self.runs}', '--device=cuda:0', f'--top={top}', '--config', *self.cfg.overrides],
                 self.out / 'push.log', env)
        self.st['push'] = dict(rc=rc, s=round(time.time() - t0, 1), pairs=push_pairs, episode=target, top=top)
        self.save()


def _placement_order(jobs):
    """Start multi-opposition grasps early. Each extra opposition can require another closing solve."""
    from fulldexart.representation.templates import read_template

    counts = {}
    for _, pair in jobs:
        name = pair.split('::')[1]
        if name not in counts:
            counts[name] = len(read_template(name).get('oppositions') or ())
    # Stable sorting changes dispatch only. Scoring and retries still use each round's original pair order.
    return sorted(jobs, key=lambda job: -counts[job[1].split('::')[1]])


def _place_and_score(pool, rounds, jobs, cache):
    """A round may score in its last placement slot while other rounds drain."""
    from collections import Counter, deque
    from threading import Lock

    remaining = Counter(r for r, _ in jobs)
    lock = Lock()
    ready = deque()
    early = set()
    started = 0

    def place(job, env):
        nonlocal started
        r, pair = job
        with lock:
            started += 1
        r.synthesize_pair(pair, dict(env, FULLDEXART_CHORD_CACHE=cache))
        with lock:
            remaining[r] -= 1
            # Give pending placement jobs priority. All writers of this
            # round's tag must have exited before joining its files.
            if not remaining[r]:
                ready.append(r)
            if pool.at_once == 1 or not ready or started < len(jobs):
                return
            completed = ready.popleft()
            early.add(completed)
        completed.score(env)

    pool.map(place, jobs)
    pool.map(lambda r, env: r.score(env), [r for r in rounds if r not in early])


def synthesize(episode_dir, rounds, runs, cfg, *, device='cuda:0', threads=3, par_fit=2, closed_plan=True):
    """The rounds {tag: hands} of one episode (each with its results in <runs>/<tag>/). -> {tag: the episode record}"""
    from fulldexart.scene import config as scene_config
    from fulldexart.grasp_synthesis import grasp_group as GG
    from fulldexart.grasp_synthesis import part_load as PL
    from fulldexart.parallel import Pool
    t0 = time.time()
    ep, runs = Path(episode_dir), Path(runs)
    atlas, ranking = Path(scene_config.stance_atlas_path(ep)), ep / 'stage3' / 'on_demand' / 'stance_ranking.json'
    if not (atlas.exists() and ranking.exists()):
        raise FileNotFoundError(f'{ep.name}: the scene stages (placement .. stance ranking) have not run: '
                                f'stance atlas {atlas.exists()}, stance ranking {ranking.exists()}')
    if not (ep / 'stage3' / 'part_load.json').exists():
        PL.write(ep)
    if not (ep / 'stage3' / 'grasp_group.json').exists():
        GG.write(ep)
    prehensile, nonprehensile, _sc = episode_pool(ep, exclude=cfg.grasp_synthesis.exclude_templates or ())
    rounds = [EpisodeRound(ep, tag, sides, runs, cfg, prehensile=prehensile, nonprehensile=nonprehensile, threads=threads,
                           par_fit=par_fit, closed_plan=closed_plan) for tag, sides in rounds.items()]
    def unsettled():
        return [(r, pair) for r in rounds for pair in r.unsettled()]
    # Match the thread split in Round.episode_round. At most two fit variants
    # run together, each using threads // par_fit CPU threads.
    parallel_fits = min(2, max(1, par_fit))
    fit_cpus = parallel_fits * max(1, threads // max(1, par_fit))
    pair_resources = dict(ONE_PAIR, cores=max(ONE_PAIR['cores'], fit_cpus))
    # Pair subprocesses evaluate the same part before hand-specific seed selection.
    # The private field cache lives only for this parallel placement round.
    with tempfile.TemporaryDirectory(prefix='fulldexart-chords-') as cache, Pool(cfg.runtime.at_once, device, **pair_resources) as pool:
        log(f'{ep.name}: {len(unsettled())} pairs to place and optimize, {min(len(unsettled()), pool.at_once)} at once')
        jobs = unsettled()
        if 1 < pool.at_once < len(jobs):
            jobs = _placement_order(jobs)
        _place_and_score(pool, rounds, jobs, cache)
    with Pool(1, device, **ONE_PAIR) as pool:
        pool.map(lambda job, env: job[0].settle(job[1], env), unsettled())
    with Pool(cfg.runtime.at_once, device, **ONE_PAIR) as pool:
        pool.map(lambda r, env: r.finish(env), rounds)
    for r in rounds:
        r.st['seconds'] = round(time.time() - t0, 1)
        r.save()
    return {r.tag: r.st for r in rounds}
