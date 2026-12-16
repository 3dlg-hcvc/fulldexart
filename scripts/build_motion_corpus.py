"""Build the motion corpus of the priors from the public motion datasets (locations: configs/paths.yaml).

    python scripts/build_motion_corpus.py manifest     # index the datasets -> manifest/clips.parquet
    python scripts/build_motion_corpus.py identities   # SMPL-X shape of every SEED actor -> identities/seed_smplx.npz
    python scripts/build_motion_corpus.py convert      # one SMPL-X clip per take -> clips/<source>/<clip_id>.npz
    python scripts/build_motion_corpus.py splits       # train / val / test split -> manifest/splits.parquet
    python scripts/build_motion_corpus.py qc           # motion quality check -> qc/<source>/<clip_id>.npz, manifest/qc.parquet

All outputs go to the folder of paths entry `motion_corpus`. Settings: configs/training/corpus.yaml (override with
corpus.<key>=<value>).
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fulldexart import config, paths  # noqa: E402
from fulldexart.paths import REPO  # noqa: E402
from fulldexart.priors.data.sources import SOURCES  # noqa: E402
from fulldexart.priors.training_data import corpus  # noqa: E402


def root() -> str:
    return paths.get("motion_corpus")


def clip_file(source: str, clip_id: str) -> str:
    return corpus.clip_file(root(), source, clip_id)


def write_table(df: pd.DataFrame, name: str):
    p = os.path.join(root(), "manifest", name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    print(f"{p}: {len(df)} rows", flush=True)


def read_manifest() -> pd.DataFrame:
    return corpus.manifest(root())


def _set_device(device: str):
    import torch
    if device.startswith("cuda:"):
        torch.cuda.set_device(int(device.split(":")[1]))


def _chunks(rows: list, devices: list, size: int = 64) -> list:
    return [(devices[i % len(devices)], rows[s:s + size]) for i, s in enumerate(range(0, len(rows), size))]


def _run(fn, jobs: list, devices: list):
    """fn over the jobs, one worker process per entry of `devices`; results in job order."""
    with mp.get_context("spawn").Pool(len(devices)) as pool:
        return pool.map(fn, jobs, chunksize=1)


# ------------------------------------------------------------------ steps

def run_manifest(a, cfg):
    from fulldexart.priors.data import manifest
    write_table(manifest.build(a.sources), "clips.parquet")


def run_identities(a, cfg):
    from fulldexart.priors.data import identity
    c = read_manifest()
    s = c[c.source == "seed"]
    table = identity.build_seed_smplx(dict(zip(s.subject, s.gender)), device=a.devices[0])
    identity.save_table(table)


def _convert_job(job):
    device, rows = job
    _set_device(device)
    from fulldexart.priors.data.conversion import convert
    from fulldexart.priors.models.format import save_clip
    ok = fail = 0
    for r in rows:
        t = time.time()
        try:
            save_clip(convert(r, device), clip_file(r["source"], r["clip_id"]))
            ok += 1
            print(f"OK  {r['uid']} {time.time() - t:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"ERR {r['uid']} {repr(e)[:300]}", flush=True)
    return ok, fail


def run_convert(a, cfg):
    c = read_manifest()
    c = c[c.source.isin(a.sources) & ~c.is_mirror.fillna(False)
          & ~c.quality_flags.fillna("").str.contains("unreadable")]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        h = c.subject.fillna("").map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % n)
        c = c[h == i]
    rows = [r for r in c.to_dict("records") if not os.path.exists(clip_file(r["source"], r["clip_id"]))]
    print(f"{len(rows)} takes to convert ({len(c) - len(rows)} done)", flush=True)
    res = _run(_convert_job, _chunks(rows, a.devices), a.devices)
    print(f"converted {sum(r[0] for r in res)}, failed {sum(r[1] for r in res)}", flush=True)


def run_splits(a, cfg):
    from fulldexart.priors.data import splits
    c = read_manifest()
    conv = pd.Series([splits.converted_duration(clip_file(s, cid)) for s, cid in zip(c.source, c.clip_id)],
                     index=c.uid.values)
    if a.draw:
        table = splits.draw(c, conv.values, val=cfg.split.val, test=cfg.split.test, seed=a.seed)
    else:
        table = splits.shipped(c)
    write_table(table, "splits.parquet")
    print(splits.report(table, conv), flush=True)


def _qc_job(job):
    device, rows = job
    _set_device(device)
    from fulldexart.priors.data import qc
    from fulldexart.priors.models.format import load_clip
    out = []
    for source, clip_id in rows:
        try:
            arrays, row = qc.check_clip(load_clip(clip_file(source, clip_id)), device=device)
            p = corpus.qc_file(root(), source, clip_id)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p[:-len(".npz")] + f".tmp{os.getpid()}.npz"
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, p)
        except Exception as e:  # noqa: BLE001
            row = {"uid": f"{source}:{clip_id}", "qc_decision": "error", "qc_error": repr(e)[:200]}
        out.append(row)
    return out


def run_qc(a, cfg):
    from fulldexart.priors.data.tiers import TIER_ORDER, group_of, tier_of
    c = read_manifest()
    run = c[c.source.isin(a.sources)]
    jobs = [(s, cid) for s, cid in zip(run.source, run.clip_id)
            if tier_of(group_of(s, cid)) in TIER_ORDER and os.path.exists(clip_file(s, cid))]
    print(f"{len(jobs)} clips to check", flush=True)
    rows = [r for part in _run(_qc_job, _chunks(jobs, a.devices), a.devices) for r in part]
    # the rows of the datasets outside this run are kept; the table is in manifest order
    p = os.path.join(root(), "manifest", "qc.parquet")
    old = pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame({"uid": pd.Series([], dtype=str)})
    old = old[~old.uid.str.split(":").str[0].isin(a.sources)]
    table = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    order = pd.Series(range(len(c)), index=c.uid.values)
    table = table[table.uid.isin(order.index)]
    table = table.iloc[np.argsort(order[table.uid].values, kind="stable")].reset_index(drop=True)
    write_table(table, "qc.parquet")
    if len(table):
        print(table.qc_decision.value_counts().to_string(), flush=True)


STEPS = {"manifest": run_manifest, "identities": run_identities, "convert": run_convert, "splits": run_splits,
         "qc": run_qc}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("overrides", nargs="*", help="settings as corpus.<key>=<value>")
    ap.add_argument("--sources", nargs="*", default=list(SOURCES),
                    help="datasets to index / convert / check (default: all; qc keeps the rows of the others)")
    ap.add_argument("--devices", nargs="*", default=["cuda"], help="one worker per entry (e.g. cuda:0 cuda:1)")
    ap.add_argument("--shard", default="", help="i/n: convert the takes of the subjects whose hash is i mod n")
    ap.add_argument("--draw", action="store_true", help="draw a new split (default: data/motion_corpus/splits.parquet)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the drawn split")
    a = ap.parse_args()
    cfg = config.load(a.overrides, config_dir=os.path.join(REPO, "configs", "training")).corpus
    STEPS[a.step](a, cfg)


if __name__ == "__main__":
    main()
