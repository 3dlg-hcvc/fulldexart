"""Behaviour split of the motion-prior data (<prior_training_data>/motion_behaviour/ and text_behaviour/).

Kimodo's split of Bones-SEED (configs/paths.yaml `kimodo_splits`: train_split_paths, test_content_split_paths and
test_repetition_split_paths .txt) holds out two kinds of data:
  content      novel behaviours: every take of a held-out behaviour, and its mirror, is tested
  repetition   seen behaviours: one version of a take (original or mirror) is tested, the other one is trained on
The split uses Kimodo's lists as they are for SEED's test split and the same design for every other source and for the
validation split:
  SEED test        Kimodo's content and repetition takes, unfiltered (every frame as one run, without the validity or QC
                   mask, as the benchmark evaluates them); a test take whose other version Kimodo trains on is trained on
                   with its orientation fixed (mirror_mode 1: always mirrored, 2: never)
  SEED val         content: whole behaviours without test takes; repetition: single takes, the original validated and the
                   mirror trained on
  other sources    test and val, content and repetition, the same way
  ParaHome         every take of the performers of the ParaHome evaluation is a content take of the test split
Behaviour units: SEED the move (the take name without take number and actor), OMOMO and GRAB the object, CIRCLE the room
and reach target, AMASS the capture session, ParaHome the performer. Sizes, as fractions of a source's takes: test content
and test repetition as in Kimodo's SEED lists, validation half of each; content units are drawn at random until their
takes reach the fraction.
Every entry except SEED's test comes from the motion-prior arrays (motion/, with the text arrays of text/: runs and text
segments carried over). Per entry: mirror_mode (train), split_kind (val / test: 1 content, 2 repetition), eval_mirror (the
evaluated version is the mirror) and kimodo (the take is in Kimodo's test lists). Run sampling masses are recomputed per
split as in motion.py, the increment scales from the train split of the behaviour split; text ids are those of text/.
The split ships as data/motion_corpus/behaviour_splits.parquet, one row per entry (uid, split, split_kind, mirror_mode,
eval_mirror, kimodo), grouped by split in the order of the arrays; `draw` draws it from the corpus and Kimodo's lists.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fulldexart import paths
from fulldexart.priors.data.splits import evaluation_performers
from fulldexart.priors.models.motion import LAGS, increment_scales

from . import corpus
from .motion import clip_runs
from .pose import SPLITS
from .text import clip_sentence

BEHAVIOUR_SPLITS = os.path.join(paths.REPO, "data", "motion_corpus", "behaviour_splits.parquet")
COLUMNS = ["uid", "split", "split_kind", "mirror_mode", "eval_mirror", "kimodo"]
FRAME_KEYS = ("root_h", "root_tilt", "rot", "heading", "pos")
SEG_KEYS = ("seg_run", "seg_start", "seg_end", "seg_text", "seg_chain", "seg_mid")
VAL_SCALE = 0.5                       # validation fractions relative to the test fractions


def kimodo_split(d):
    """-> {take (lower case, no _M): {"train": {...}, "content": {...}, "repetition": {...}}}: the versions (True =
    mirror) of each take in each of Kimodo's lists (in folder `d`)."""
    out = {}
    for name, key in (("train_split_paths", "train"), ("test_content_split_paths", "content"),
                      ("test_repetition_split_paths", "repetition")):
        with open(os.path.join(d, f"{name}.txt"), encoding="utf-8") as f:
            for line in f:
                b = line.strip().split("/")[-1]
                if not b:
                    continue
                mir = b.endswith("_M")
                out.setdefault((b[:-2] if mir else b).lower(), {"train": set(), "content": set(), "repetition": set()})[key].add(mir)
    return out


def unit_of(source, clip_id, subject, cat2, cat3):
    """The behaviour unit a take belongs to (content split)."""
    if source == "seed":
        return re.sub(r"_\d{3}__a\d+$", "", clip_id.lower())
    if source == "omomo":
        return str(cat2)
    if source == "grab":
        return str(cat3)
    if source == "circle":
        return clip_id.split("/")[1]
    return str(subject)                                                             # amass session, parahome performer


def load_pool(motion_dir, text_dir):
    """every clip of the motion-prior arrays with its frames, runs and text, in array order (train, val, test)."""
    clips = {}
    for sp in SPLITS:
        with np.load(os.path.join(motion_dir, f"{sp}.npz")) as f:
            z = {k: f[k] for k in f.files}                                       # materialise once (NpzFile re-reads per access)
        with np.load(os.path.join(text_dir, f"{sp}.npz")) as f:
            tz = {k: f[k] for k in f.files}
        segs = {}
        for i, r in enumerate(tz["seg_run"]):
            segs.setdefault(int(r), []).append(i)
        rs, rl = z["run_start"], z["run_len"]
        runs_of = {}
        for r, c in enumerate(z["run_clip"]):
            runs_of.setdefault(int(c), []).append(r)
        for c, uid in enumerate(z["uids"]):
            rr = runs_of.get(c, [])
            if not rr:
                continue
            f0, f1 = int(rs[rr[0]]), int(rs[rr[-1]] + rl[rr[-1]])
            assert f1 - f0 == int(rl[rr].sum()), "runs of a clip must be contiguous"
            clips[str(uid)] = {"uid": str(uid), "frames": {k: z[k][f0:f1] for k in FRAME_KEYS}, "run_len": rl[rr].copy(),
                               "ctx": z["ctx"][c], "wrist_ok": bool(z["wrist_ok"][c]), "group": int(z["group"][c]),
                               "clip_text": int(tz["clip_text"][c]),
                               "segs": [[tuple(int(tz[k][i]) for k in SEG_KEYS[1:]) for i in segs.get(r, [])] for r in rr]}
    print(f"{len(clips)} clips of the motion-prior arrays", flush=True)
    return clips


def draw(uids, man, kimodo, seed_clip_ids, performers, seed=0):
    """The behaviour split of the clips `uids` (array order) -> table (COLUMNS), grouped by split in the order of the arrays.

    man: manifest indexed by uid (source, clip_id, subject, cat2, cat3); kimodo: kimodo_split(); seed_clip_ids: SEED
    clip id by lower-case take name (the clips of the corpus); performers: the ParaHome evaluation performers."""
    K = kimodo
    n_all = len(K)
    f_content = sum(bool(k["content"]) for k in K.values()) / n_all
    f_rep = sum(bool(k["repetition"]) and not k["content"] for k in K.values()) / n_all
    frac = {("test", 1): f_content, ("test", 2): f_rep, ("val", 1): f_content * VAL_SCALE, ("val", 2): f_rep * VAL_SCALE}
    print(f"Kimodo: {n_all} takes; content {f_content:.4f}, repetition {f_rep:.4f} of takes", flush=True)
    rng = np.random.default_rng(seed)
    rows = {sp: [] for sp in SPLITS}
    by_source = {}
    for u in uids:
        by_source.setdefault(u.split(":", 1)[0], []).append(u)

    def carve(uids, fixed_test=frozenset()):
        """Content and repetition for val (and test, unless the source's test is fixed) -> {uid: (split, kind)}."""
        uids = sorted(uids)
        n = len(uids)
        unit = {u: unit_of(man.loc[u, "source"], man.loc[u, "clip_id"], man.loc[u, "subject"], man.loc[u, "cat2"], man.loc[u, "cat3"])
                for u in uids}
        blocked = {unit[u] for u in uids if u in fixed_test}                    # units with fixed test takes stay seen
        units = sorted({unit[u] for u in uids} - blocked)
        rng.shuffle(units)
        members = {}
        for u in uids:
            members.setdefault(unit[u], []).append(u)
        kinds = ("val",) if fixed_test else ("test", "val")
        out, i = {}, 0
        for sp in kinds:
            got = 0
            while got < frac[(sp, 1)] * n and i < len(units):
                for u in members[units[i]]:
                    out[u] = (sp, 1)
                got += len(members[units[i]]); i += 1
        rest = [u for u in uids if u not in out and u not in fixed_test]
        rng.shuffle(rest)
        j = 0
        for sp in kinds:
            k = int(round(frac[(sp, 2)] * n))
            for u in rest[j:j + k]:
                out[u] = (sp, 2)
            j += k
        return out

    # SEED: Kimodo's test (rebuilt unfiltered); its val carved from the rest
    seed_test = frozenset(u for u in by_source.get("seed", [])
                          if (k := K.get(u.split(":", 1)[1].lower())) and (k["content"] | k["repetition"]))
    stats = {}
    for source, us in sorted(by_source.items()):
        assign = carve(us, seed_test if source == "seed" else frozenset())
        if source == "parahome":                                                # the evaluation performers: test, content
            for u in us:
                if str(man.loc[u, "subject"]) in performers:
                    assign[u] = ("test", 1)
        for u in us:
            if u in seed_test:
                k = K[u.split(":", 1)[1].lower()]
                if k["train"]:                                                  # Kimodo trains on the other version
                    rows["train"].append((u, "train", 0, 0 if k["train"] == {False, True} else (1 if k["train"] == {True} else 2),
                                          False, False))
                continue
            sp, kind = assign.get(u, ("train", 0))
            rows[sp].append((u, sp, kind, 0, False, False))
            if kind == 2:                                                       # repetition: the mirror is trained on
                rows["train"].append((u, "train", 0, 1, False, False))
            stats[(source, sp, kind)] = stats.get((source, sp, kind), 0) + 1
    for (source, sp, kind), v in sorted(stats.items()):
        print(f"  {source:9s} {sp:5s} {['all', 'content', 'repetition'][kind]:10s} {v}", flush=True)
    # SEED test: every take of Kimodo's test lists
    for t in sorted(t for t, k in K.items() if k["content"] | k["repetition"]):
        k = K[t]
        rows["test"].append((f"seed:{seed_clip_ids[t]}", "test", 1 if k["content"] else 2, 0,
                             (k["content"] | k["repetition"]) == {True}, True))
    table = pd.DataFrame([r for sp in SPLITS for r in rows[sp]], columns=COLUMNS)
    return table.astype({"split_kind": np.int8, "mirror_mode": np.int8, "eval_mirror": bool, "kimodo": bool})


def _unfiltered_runs(job):
    return clip_runs(*job, unfiltered=True)


def build(out, text_out, motion_dir, text_dir, pose_dir, root, behaviour_splits=None, redraw=False, workers=16):
    """the behaviour-split arrays of the motion-prior arrays in `motion_dir` / `text_dir` (pose-prior clips in `pose_dir`,
    corpus at `root`) -> `out` / `text_out`. The split: the table `behaviour_splits` (default: the shipped one) or, with
    `redraw`, `draw` from the corpus and Kimodo's lists."""
    with open(os.path.join(motion_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    groups = meta["groups"]
    info = pd.read_parquet(os.path.join(pose_dir, "clips.parquet")).set_index("uid")
    man = corpus.manifest(root, ["uid", "source", "clip_id", "subject", "cat2", "cat3", "text"]).set_index("uid")
    clips = load_pool(motion_dir, text_dir)
    if redraw:
        seed_clip_ids = {q.stem.lower(): q.stem for q in Path(root, "clips", "seed").glob("*.npz")}
        table = draw(list(clips), man, kimodo_split(paths.get("kimodo_splits")), seed_clip_ids, evaluation_performers())
    else:
        table = pd.read_parquet(behaviour_splits or BEHAVIOUR_SPLITS)
    missing = sum(not k and u not in clips for u, k in zip(table.uid, table.kimodo))
    if missing:
        print(f"warning: {missing} entries of the behaviour split are not in the motion-prior arrays; skipped", flush=True)
    unused = len(set(clips) - set(table.uid))
    if unused:
        print(f"warning: {unused} clips of the motion-prior arrays have no entry in the behaviour split", flush=True)

    # SEED test: Kimodo's takes, unfiltered
    kim = table[table.kimodo]
    jobs = [(corpus.clip_file(root, "seed", u.split(":", 1)[1]), corpus.qc_file(root, "seed", u.split(":", 1)[1])) for u in kim.uid]
    with ProcessPoolExecutor(workers) as ex:
        rebuilt = dict(zip(kim.index, ex.map(_unfiltered_runs, jobs, chunksize=16)))
    with open(os.path.join(text_dir, "texts.json"), encoding="utf-8") as f:
        tindex = {t: i for i, t in enumerate(json.load(f))}
    n_emb = np.load(os.path.join(text_dir, "emb_llm2vec.npy"), mmap_mode="r").shape[0]
    new = {sp: [] for sp in SPLITS}
    for i, e in zip(table.index, table.itertuples(index=False)):
        tags = {"mirror_mode": int(e.mirror_mode), "split_kind": int(e.split_kind), "eval_mirror": bool(e.eval_mirror),
                "kimodo": bool(e.kimodo)}
        if not e.kimodo:
            if e.uid in clips:
                new[e.split].append(dict(clips[e.uid], **tags))
            continue
        r = rebuilt[i]
        if r is None:
            print("unreadable test take", e.uid, flush=True)
            continue
        ct = clips[e.uid]["clip_text"] if e.uid in clips else -1
        if ct < 0 and e.uid in man.index and isinstance(man.loc[e.uid, "text"], str):
            ct = tindex.get(clip_sentence("seed", man.loc[e.uid, "text"]), -1)
        new[e.split].append({"uid": e.uid, "frames": {f: r[f] for f in FRAME_KEYS}, "run_len": np.asarray(r["run_len"]),
                             "ctx": r["ctx"], "wrist_ok": True, "group": groups.index("seed"), "clip_text": ct if ct < n_emb else -1,
                             "segs": [[] for _ in r["run_len"]], **tags})
    print(f"SEED test (Kimodo, unfiltered): {sum(c['kimodo'] for c in new['test'])} takes", flush=True)

    os.makedirs(out, exist_ok=True)
    os.makedirs(text_out, exist_ok=True)
    for f in ("emb_llm2vec.npy", "mirror.npy", "texts.json"):
        shutil.copy2(os.path.join(text_dir, f), os.path.join(text_out, f))
    with open(os.path.join(text_dir, "stats.json"), encoding="utf-8") as f:
        tstats = {"texts": json.load(f).get("texts")}
    for sp, cs in new.items():
        n = np.array([int(c["run_len"].sum()) for c in cs])
        subj = [info.subject.get(c["uid"], c["uid"].rsplit("__", 1)[-1]) for c in cs]    # SEED test takes: the actor
        md = pd.DataFrame({"group": [groups[c["group"]] for c in cs], "subject": subj, "n": n})
        md["h"] = md.n / 30 / 3600
        gH = md.groupby("group").h.sum(); sH = md.groupby(["group", "subject"]).h.sum()
        gmass = np.sqrt(gH) / np.sqrt(gH).sum()
        run_clip, run_len, run_mass, seg = [], [], [], {k: [] for k in SEG_KEYS}
        for ci, (c, m) in enumerate(zip(cs, md.itertuples())):
            smass = np.sqrt(sH.loc[(m.group, m.subject)]) / np.sqrt(sH.loc[m.group]).sum()
            per_frame = gmass[m.group] * smass / m.n
            for L, ss in zip(c["run_len"], c["segs"]):
                for s_ in ss:
                    for k, v in zip(SEG_KEYS, (len(run_len),) + tuple(s_)):
                        seg[k].append(v)
                run_clip.append(ci); run_len.append(int(L)); run_mass.append(per_frame * L)
        run_len = np.array(run_len, np.int64)
        mass = np.array(run_mass); mass /= mass.sum()
        np.savez(os.path.join(out, f"{sp}.npz"), **{k: np.concatenate([c["frames"][k] for c in cs]) for k in FRAME_KEYS},
                 run_start=np.concatenate([[0], np.cumsum(run_len)[:-1]]), run_len=run_len, run_clip=np.array(run_clip, np.int32),
                 run_mass=mass, ctx=np.stack([c["ctx"] for c in cs]), wrist_ok=np.array([c["wrist_ok"] for c in cs]),
                 group=np.array([c["group"] for c in cs], np.int16), uids=np.array([c["uid"] for c in cs]).astype(str),
                 mirror_mode=np.array([c["mirror_mode"] for c in cs], np.int8), split_kind=np.array([c["split_kind"] for c in cs], np.int8),
                 eval_mirror=np.array([c["eval_mirror"] for c in cs]), kimodo=np.array([c["kimodo"] for c in cs]))
        np.savez(os.path.join(text_out, f"{sp}.npz"), clip_text=np.array([c["clip_text"] for c in cs], np.int64),
                 **{k: np.array(v, bool if k == "seg_chain" else np.int64) for k, v in seg.items()})
        tstats[sp] = {"clips": len(cs), "clips_with_text": int(sum(c["clip_text"] >= 0 for c in cs)), "segments": len(seg["seg_run"]),
                      "chains": int(np.sum(seg["seg_chain"]))}
        print(f"{sp}: {len(cs)} clips, {len(run_len)} runs, {run_len.sum()} frames ({run_len.sum() / 30 / 3600:.1f} h); "
              f"mirror fixed {sum(c['mirror_mode'] > 0 for c in cs)}; content {sum(c['split_kind'] == 1 for c in cs)}, "
              f"repetition {sum(c['split_kind'] == 2 for c in cs)}, Kimodo {sum(c['kimodo'] for c in cs)}", flush=True)
    with open(os.path.join(text_out, "stats.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(tstats, indent=1))
    meta["inc_scale"] = increment_scales(np.load(os.path.join(out, "train.npz")), meta, LAGS).tolist()
    meta["split"] = ("behaviour split: SEED test = Kimodo's test lists, unfiltered; content and repetition hold-outs in test "
                     f"and val for every source, val = {VAL_SCALE} x the test fractions; the ParaHome evaluation performers "
                     "in test")
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=1))
    print("wrote", out, text_out, flush=True)
