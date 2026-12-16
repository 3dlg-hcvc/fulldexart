"""Published grasp candidates: where an optimized grasp that the motion stages run on lives, and its registry entry.

Publishing a candidate (publish_candidate_grasps.add) copies its optimized grasp from the round's fit folder into

  <episode>/stage3/grasp_joint_optimization_candidates/<cid>/      joint_grasp_trace.{npz,json}, candidate.json

and records it in the registry of its grasp optimization round, one file per round:

  <rounds>/<round>/registry.json      {"round": <round>, "grasps": [entry, ...]}
  entry: episode, cid, grasp (template), side, status, round, variant, fem_inputs_dir (the deformable hand simulation
         inputs <episode>__<cid>.npz and their grid), source_fit, published_at; source_episode / remark when given

<rounds> is the rounds folder of the grasp optimization (synthesis_round.rounds_root(): <outputs>/grasp_synthesis/rounds).
"""
from __future__ import annotations

import errno
import json
import time
from pathlib import Path

CANDIDATES = 'grasp_joint_optimization_candidates'
REGISTRY_FILE = 'registry.json'


def fit_dir(episode_dir, cid: str) -> Path:
    """The published optimized grasp of candidate `cid` in this episode folder."""
    return Path(episode_dir) / 'stage3' / CANDIDATES / cid


def rounds_folder(runs=None) -> Path:
    """The folder of the grasp optimization rounds (`runs`, default synthesis_round.rounds_root())."""
    if runs is not None:
        return Path(runs)
    from fulldexart.grasp_synthesis import synthesis_round
    return synthesis_round.rounds_root()


def registry_path(round: str, runs=None) -> Path:
    """The registry file of grasp optimization round `round`."""
    return rounds_folder(runs) / round / REGISTRY_FILE


def _read_registry(path: Path, tries: int = 8) -> dict:
    """Read a registry that a publish on another node may be replacing (tmp + rename): a handle opened just before the
    rename gives ESTALE on NFS, so a read is retried."""
    for k in range(tries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            if k == tries - 1 or (isinstance(e, OSError) and e.errno not in (errno.ESTALE, errno.EIO, errno.ENOENT)):
                raise
            time.sleep(0.5 * (k + 1))
    raise RuntimeError('unreachable')


def registry_entry(episode: str, cid: str, round: str | None = None, *, runs=None) -> tuple[dict, dict]:
    """(registry, entry) of candidate `cid` of episode `episode` (the episode folder name): from the registry of `round`,
    else the most recently published entry over the registries of all rounds."""
    if round is not None:
        paths = [registry_path(round, runs)]
    else:
        base = rounds_folder(runs)
        paths = sorted(base.glob(f'*/{REGISTRY_FILE}')) if base.is_dir() else []
    found = []
    for path in paths:
        if not path.exists():
            continue
        reg = _read_registry(path)
        found += [(e.get('published_at', ''), str(path), reg, e) for e in reg['grasps']
                  if e['cid'] == cid and e['episode'] == episode]
    if not found:
        raise KeyError(f'no registry entry for {episode} {cid} in {", ".join(map(str, paths)) or "no round registry"}')
    _, _, reg, e = max(found, key=lambda x: (x[0], x[1]))
    return reg, e
