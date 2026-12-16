"""The ParaHome evaluation of one prediction set: kinematic metrics and simulation-based metrics per clip, and the summary row.

Per clip: the replay input (replay_inputs.py) is simulated by simulation/replay.py in the SuperDex environment (a subprocess of
the configured interpreter), then scored (success, trajectory error, hand on part in simulation); the kinematic metrics are
computed meanwhile, in `workers` processes. A clip without a prediction or whose replay diverges counts as a failure; it has no
trajectory error.
"""
import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from ...parallel import fitting_jobs
from ..simulation import scoring
from . import clips as clip_rules
from . import config, dataset, kinematic, predictions, replay_inputs

KINEMATIC = ("hand_part_penetration_mm", "body_part_penetration_mm", "hand_scene_penetration_mm", "body_scene_penetration_mm",
             "floor_penetration_mm", "hand_on_part")


def load_clips(work, ids):
    """clip records: <work>/clips/<id>.json (scripts/prepare_parahome.py), rebuilt from ParaHome when missing."""
    out, pending = {}, []
    for i in ids:
        p = os.path.join(work, "clips", f"{i}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out[i] = json.load(f)
        else:
            pending.append(i)
    for c in clip_rules.clip_records(pending) if pending else []:
        os.makedirs(os.path.join(work, "clips"), exist_ok=True)
        with open(os.path.join(work, "clips", f"{c['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1)
        out[c["id"]] = c
    return out


def replay_settings(part, case):
    s = config.settings()
    mass = config.data_file(s["parahome"]["part_masses"])["parts"][part]["mass_kg"]
    return dict(s["simulation"], case=case, mass_kg=mass)


def run_replay(inp, settings_file, out):
    """simulation/replay.py in the SuperDex environment (run as a file: it needs only its own folder, numpy, scipy and SuperDex)."""
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    script = os.path.join(config.REPO, "fulldexart", "evaluation", "simulation", "replay.py")
    r = subprocess.run([config.location("superdex_python"), script, "--input", inp, "--settings", settings_file, "--out", out],
                       env=env, capture_output=True, text=True, encoding="utf-8")
    if r.returncode or not os.path.exists(out):
        raise RuntimeError(f"replay of {inp} failed: {r.stderr[-1500:]}")
    return out


def simulation_scores(clip, replay_input, res):
    """success, trajectory error and hand on part of one replay result."""
    if "error" in res:
        return dict(success=False, diverged=True, error=res["error"])
    s = config.settings()["simulation"]
    own = res.get("own_timing", False)
    out = {k: res[k] for k in ("success", "final_err", "gt_extent", "progress", "end_err_frac", "unit")}
    own_q = np.asarray(replay_input["part_state"], float) if own else None
    te = scoring.trajectory_error(res["q_sim"], res["q_gt"], own_q, s["onset_fraction"])
    out["trajectory_error"] = te
    if own:
        moving = scoring.moving_frames(own_q)
    else:
        moving = np.zeros(len(res["q_sim"]), bool)
        for a, b in clip["pieces"]:
            moving[max(0, a - clip["frames"][0]): b - clip["frames"][0] + 1] = True
    obj, pname = clip["part"].rsplit("_", 1)
    cache = os.path.dirname(str(replay_input["part_sdf"]))
    on = scoring.hand_on_part(res, replay_input, moving, dataset.load_obj(dataset.mesh_path(obj, pname)), kinematic.grid(cache, obj, pname),
                              config.settings()["kinematic"]["hand_on_part_m"])
    out["hand_on_part"] = on["hand_on_part"]
    return out


def evaluate(pred_dir, method, case, work, ids=None, workers=None, with_kinematic=True, log=print):
    """per-clip results <work>/results/<method>/<case>/<clip>.json and the summary; returns the summary. workers: the simulations, and
    beside them the kinematic metrics, computed at the same time (None: as many as the free memory and the CPU cores allow)."""
    workers = workers or fitting_jobs(ram_gb=3, cores=2)
    groups = clip_rules.evaluation_clip_ids()
    interaction_of = {i: g for g, v in groups.items() for i in v}
    ids = ids or sorted(interaction_of)
    recs = load_clips(work, ids)
    cache = os.path.join(work, "grids")
    res_dir = os.path.join(work, "results", method, case)
    inp_dir = os.path.join(work, "replay_inputs", method)
    run_dir = os.path.join(work, "replays", method, case)
    for d in (res_dir, inp_dir, run_dir):
        os.makedirs(d, exist_ok=True)
    preds, pending = {}, []
    for i in ids:
        p = os.path.join(pred_dir, f"{i}.npz")
        if os.path.exists(os.path.join(res_dir, f"{i}.json")):
            continue
        if not os.path.exists(p):
            with open(os.path.join(res_dir, f"{i}.json"), "w", encoding="utf-8") as f:
                json.dump(dict(clip=i, interaction=interaction_of.get(i), missing_prediction=True,
                               simulation=dict(success=False, diverged=False)), f)
            continue
        preds[i] = predictions.load(p)
        if config.settings()["simulation"]["cases"][case].get("own_forces") and not all(f"finger_force_{s}" in preds[i] for s in ("left", "right")):
            raise ValueError(f"{p}: the own_forces case needs finger_force_left and finger_force_right")
        pending.append(i)
    # replay inputs (sequential: torch's own threading keeps them reproducible), then the replays in the background
    for i in pending:
        inp = os.path.join(inp_dir, f"{i}.npz")
        if not os.path.exists(inp):
            replay_inputs.write(recs[i], preds[i], cache, inp)
            log(f"{i}: replay input")
    pool = ThreadPoolExecutor(workers)
    jobs = {}
    for i in pending:
        out = os.path.join(run_dir, f"{i}.json")
        if os.path.exists(out):
            continue
        sf = os.path.join(run_dir, f"{i}.settings.json")
        with open(sf, "w", encoding="utf-8") as f:
            json.dump(replay_settings(recs[i]["part"], case), f)
        jobs[i] = pool.submit(run_replay, os.path.join(inp_dir, f"{i}.npz"), sf, out)
    kin_pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if with_kinematic else None
    kin_jobs = {i: kin_pool.submit(kinematic.evaluate, recs[i], preds[i], cache) for i in pending} if with_kinematic else {}
    for i in pending:
        kin = kin_jobs[i].result() if with_kinematic else None
        if i in jobs:
            jobs[i].result()
        with open(os.path.join(run_dir, f"{i}.json"), encoding="utf-8") as f:
            res = json.load(f)
        sim = simulation_scores(recs[i], np.load(os.path.join(inp_dir, f"{i}.npz")), res)
        row = dict(clip=i, interaction=interaction_of.get(i), method=method, case=case, simulation=sim,
                   kinematic=None if kin is None else {k: kin[k] for k in KINEMATIC})
        with open(os.path.join(res_dir, f"{i}.json"), "w", encoding="utf-8") as f:
            json.dump(row, f, indent=1)
        log(f"{i}: success {sim.get('success')} TE {sim.get('trajectory_error')}")
    pool.shutdown()
    if kin_pool:
        kin_pool.shutdown()
    return summarize(res_dir, ids, method, case)


def summarize(res_dir, ids, method, case):
    rows = []
    for i in ids:
        with open(os.path.join(res_dir, f"{i}.json"), encoding="utf-8") as f:
            rows.append(json.load(f))
    mean = lambda v: float(np.mean(v)) if len(v) else None          # noqa: E731
    kin = [r["kinematic"] for r in rows if r.get("kinematic")]
    sim = [r["simulation"] for r in rows]
    out = dict(method=method, case=case, clips=len(rows), missing_predictions=sum(bool(r.get("missing_prediction")) for r in rows),
               diverged=sum(bool(s.get("diverged")) for s in sim), success=mean([bool(s.get("success")) for s in sim]),
               sim_hand_on_part=mean([s["hand_on_part"] for s in sim if s.get("hand_on_part") is not None]),
               trajectory_error=mean([s["trajectory_error"] for s in sim if s.get("trajectory_error") is not None]))
    for k in KINEMATIC:
        out[k] = mean([x[k] for x in kin if x.get(k) is not None])
    with open(os.path.join(res_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def table(rows):
    """the paper's table layout (penetration in mm, the rest in %)."""
    head = ("Method", "Hand-part", "Body-part", "Hand-scene", "Body-scene", "Floor", "On part (kin.)", "Success", "On part (sim.)", "TE")
    f1 = lambda v, s=1.0: "--" if v is None else f"{s * v:.1f}"     # noqa: E731
    lines = [" | ".join(head)]
    for r in rows:
        lines.append(" | ".join([f"{r['method']} ({r['case']})", f1(r["hand_part_penetration_mm"]), f1(r["body_part_penetration_mm"]),
                                 f1(r["hand_scene_penetration_mm"]), f1(r["body_scene_penetration_mm"]), f1(r["floor_penetration_mm"]),
                                 f1(r["hand_on_part"], 100), f1(r["success"], 100), f1(r["sim_hand_on_part"], 100), f1(r["trajectory_error"], 100)]))
    return "\n".join(lines)


def default_work():
    return os.path.join(config.location("outputs"), "parahome")


if __name__ == "__main__":
    sys.exit("use scripts/evaluate_parahome.py")
