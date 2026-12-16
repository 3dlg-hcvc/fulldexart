"""Simulation replayability of generated interaction episodes (supplement, "Dataset construction details"): the share of trajectories
whose replay in simulation brings the part within 10 % of the motion range from its generated end state, and their trajectory error,
for the first run of every episode and for the run the episode keeps.

    python scripts/evaluate_replayability.py EPISODES_DIR [--workers N] [--out FILE]

EPISODES_DIR holds the episode folders that scripts/run_episode.py ran (stage3/pipeline_run.json). The replays run on the CPU.
"""
import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart.evaluation.replayability import replay, replayability  # noqa: E402
from fulldexart.parallel import fitting_jobs  # noqa: E402


def episode_runs(episode):
    """(first simulated run, kept run) of an episode, or None when no run was simulated."""
    record = json.loads((episode / "stage3" / "pipeline_run.json").read_text(encoding="utf-8"))
    runs = [r["record"] for r in record.get("runs") or [] if (r.get("record") or {}).get("final_run")]
    if not record.get("final_run"):
        return None
    if not runs:
        return record["final_run"], record["final_run"]
    tried = (runs[0].get("regeneration") or {}).get("attempts") or [runs[0]]
    return tried[0]["final_run"], record["final_run"]


def scores(run):
    r = replay(run)
    return {k: r.get(k) for k in ("success", "end_err_frac", "trajectory_error", "excluded", "error")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("episodes", type=Path, help="folder of episode folders")
    ap.add_argument("--workers", type=int, default=None, help="runs replayed in parallel (default: as many as the free memory and the CPU cores allow)")
    ap.add_argument("--out", type=Path, default=None, help="every run's scores and the summary (.json)")
    a = ap.parse_args()
    runs = {p.parent.parent.name: episode_runs(p.parent.parent) for p in sorted(a.episodes.glob("*/stage3/pipeline_run.json"))}
    runs = {name: r for name, r in runs.items() if r is not None}
    paths = sorted({run for r in runs.values() for run in r})
    with ProcessPoolExecutor(a.workers or fitting_jobs(ram_gb=3, cores=2), mp_context=multiprocessing.get_context("spawn")) as pool:
        done = dict(zip(paths, pool.map(scores, paths)))
    summary = dict(first_runs=replayability([done[r[0]] for r in runs.values()]), kept_runs=replayability([done[r[1]] for r in runs.values()]))
    if a.out:
        a.out.write_text(json.dumps(dict(summary=summary, episodes={n: dict(first=done[r[0]], kept=done[r[1]]) for n, r in runs.items()}), indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
