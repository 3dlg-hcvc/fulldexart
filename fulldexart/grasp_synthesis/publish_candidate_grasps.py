#!/usr/bin/env python3
"""Publish optimized grasps as the grasp candidates the motion stages run on (the interaction plans' 'publish' step).

`add` copies the optimized grasp of candidate `cid` from its round's fit folder
(<episode>/stage3/grasp_joint_optimization_round_<round>_<variant>/<cid>/, publish_verified_grasps.copy_fit) into
<episode>/stage3/grasp_joint_optimization_candidates/<cid>/ with candidate.json, copies its trace into the episode's grasp
pool (stage3/grasp_joint_optimization/<cid>/, the contact faces the motion stages read) and records the entry in the
registry of the round (grasp_fits: <rounds>/<round>/registry.json).

    python -m fulldexart.grasp_synthesis.publish_candidate_grasps --add <episode> <cid> --round <round> --variant <variant>
        --fem-inputs-dir <folder> [--source-episode <episode>] [--remark text] [--package-fit <folder>] [--dry-run]
    python -m fulldexart.grasp_synthesis.publish_candidate_grasps --list <round>
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from fulldexart.grasp_synthesis import synthesis_round as CFR
from fulldexart.grasp_synthesis import grasp_fits as GF
from fulldexart.scene import publish_verified_grasps as PV


def _own_writable(path):
    """Add the owner's write bit to a path (recursively for a directory); a missing path is a no-op."""
    import stat
    path = str(path)
    if not os.path.lexists(path) or os.path.islink(path):
        return
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    if os.path.isdir(path):
        for root_, dirs_, files_ in os.walk(path):
            for n_ in dirs_ + files_:
                q_ = os.path.join(root_, n_)
                if not os.path.islink(q_):
                    os.chmod(q_, os.stat(q_).st_mode | stat.S_IWUSR)


def _register(entry, round, runs=None):
    """Add `entry` to the registry of `round` (replacing an entry of the same episode and cid) under an exclusive lock;
    the file is replaced atomically, so readers never see a partial registry."""
    path = GF.registry_path(round, runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + '.lock'), 'w', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reg = GF._read_registry(path) if path.exists() else dict(round=round, grasps=[])
        reg['grasps'] = [x for x in reg['grasps'] if not (x['episode'] == entry['episode'] and x['cid'] == entry['cid'])]
        reg['grasps'].append(entry)
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(reg, indent=1), encoding='utf-8')
        os.replace(tmp, path)
    return path


def add(episode_dir, cid, round, variant, fem_inputs, *, source_episode=None, remark=None, package_fit=None, runs=None,
        dry_run=False) -> dict:
    """Publish candidate `cid` of the episode folder `episode_dir` from round `round`, variant `variant`, with its deformable
    hand simulation inputs `fem_inputs` (folder of <episode>__<cid>.npz and its grid). The source is the round's fit folder
    of `source_episode` (default: this episode) or `package_fit` (an unpacked grasp package's fit folder, NPZ only).
    -> {status 'ok' | 'dry_run', entry, fit_dir, pool_dir, registry, source_fit}."""
    E = Path(episode_dir)
    episode = E.name
    src_episode = source_episode or episode
    src = (Path(package_fit) if package_fit else
           E.parent / src_episode / 'stage3' / CFR.fit_folder(round, variant) / cid)
    if not (src / 'joint_grasp_trace.npz').exists():
        raise FileNotFoundError(f'missing optimized grasp {src}')
    dst = GF.fit_dir(E, cid)
    pool = E / 'stage3' / 'grasp_joint_optimization' / cid
    out = dict(fit_dir=str(dst), pool_dir=str(pool), registry=str(GF.registry_path(round, runs)), source_fit=str(src))
    if dry_run:
        print(f'[dry-run] {episode} {cid}: {src} -> {dst} + pool {pool}; round {round} variant {variant} '
              f'fem_inputs_dir {str(fem_inputs)!r}')
        return dict(out, status='dry_run', entry=None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _own_writable(dst)                               # an existing copy of the candidate
    report = PV.copy_fit(src, dst, src_episode, episode)
    # copy_fit keeps the source's modes and write-protected source fits would give a read-only copy: the copy is made
    # owner-writable (the source is left as it is)
    _own_writable(dst)
    import numpy as np
    with np.load(dst / 'joint_grasp_trace.npz', allow_pickle=True) as zt:
        # push placement traces carry no hand_side, only hand_is_rhand
        side = (str(np.asarray(zt['hand_side']).reshape(())) if 'hand_side' in zt.files else
                ('right' if bool(np.asarray(zt['hand_is_rhand']).reshape(())) else 'left'))
    entry = dict(episode=episode, cid=cid, grasp=cid.split('__')[0], side=side, status='candidate')
    if remark is not None:
        entry['remark'] = remark
    if src_episode != episode:
        entry['source_episode'] = src_episode
    entry.update(round=round, variant=variant, fem_inputs_dir=str(fem_inputs), source_fit=str(src),
                 published_at=datetime.now(timezone.utc).isoformat())
    (dst / 'candidate.json').write_text(json.dumps(dict(entry, report=str(report)), indent=1, default=str), encoding='utf-8')
    # the pool copy the motion stages read (stage3/grasp_joint_optimization/<cid>, the contact faces); grasp packages
    # ship the NPZ only
    pool.mkdir(parents=True, exist_ok=True)
    for name in ('joint_grasp_trace.npz', 'joint_grasp_trace.json'):
        if (dst / name).exists():
            if (pool / name).exists():
                _own_writable(pool / name)
            shutil.copy2(dst / name, pool / name)
            _own_writable(pool / name)
    _register(entry, round, runs)
    print(f'candidate {episode} {cid} <- {src}', flush=True)
    return dict(out, status='ok', entry=entry)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--add', nargs=2, action='append', metavar=('EPISODE', 'CID'), default=[])
    ap.add_argument('--episodes', default=None, help='folder of the episode folders (default: <outputs>/episodes)')
    ap.add_argument('--runs', default=None, help='folder of the grasp optimization rounds (default: chord_fit_round.rounds_root())')
    ap.add_argument('--source-episode', action='append', default=[], help='per --add, in order (default: the episode itself)')
    ap.add_argument('--remark', action='append', default=[], help='per --add, in order')
    ap.add_argument('--round', action='append', default=[], help='per --add, in order: the grasp optimization round of the grasp')
    ap.add_argument('--variant', action='append', default=[], help='per --add, in order: the round variant of the grasp')
    ap.add_argument('--fem-inputs-dir', action='append', default=[], help='per --add, in order: the deformable hand simulation '
                    'inputs (<episode>__<cid>.npz with grid_file and the grid npz)')
    ap.add_argument('--package-fit', action='append', default=[], help='per --add, in order: the fit folder of an unpacked grasp '
                    'package (fits/<variant>/<cid>/, NPZ only) as the source (default: the round\'s fit folder)')
    ap.add_argument('--dry-run', action='store_true', help='print what would be copied / registered, write nothing')
    ap.add_argument('--list', metavar='ROUND', default=None, help='print the registry of a round')
    a = ap.parse_args()
    if a.list:
        reg = GF._read_registry(GF.registry_path(a.list, a.runs))
        for g in reg['grasps']:
            print(g['episode'], g['cid'], g['status'], g.get('remark', ''))
        return
    if a.episodes:
        episodes = Path(a.episodes)
    else:
        from fulldexart import paths
        episodes = Path(paths.get('outputs')) / 'episodes'

    def nth(values, i):
        return values[i] if i < len(values) and values[i] else None

    for i, (episode, cid) in enumerate(a.add):
        if not (nth(a.round, i) and nth(a.variant, i) and nth(a.fem_inputs_dir, i)):
            raise SystemExit(f'--add {episode} {cid}: --round, --variant and --fem-inputs-dir are required per --add')
        add(episodes / episode, cid, nth(a.round, i), nth(a.variant, i), nth(a.fem_inputs_dir, i),
            source_episode=nth(a.source_episode, i), remark=nth(a.remark, i), package_fit=nth(a.package_fit, i),
            runs=a.runs, dry_run=a.dry_run)


if __name__ == '__main__':
    main()
