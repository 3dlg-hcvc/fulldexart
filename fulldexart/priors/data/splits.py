"""Train / val / test split of the corpus, with the training tier and wrist trust of every clip.

data/motion_corpus/splits.parquet holds the split of the clips of the training tiers (paths entry `motion_corpus_split`).
`draw` draws a new one per source group of those tiers (the source, or the AMASS subset) so that every group has its share
of converted hours in val and test:
  * subject-disjoint: whole subjects are assigned greedily to the split furthest below its hour target, in a seeded
    random order (groups with at least 3 subjects);
  * groups with fewer subjects, or whose few subjects cannot be balanced within TOL of the targets, are split by take
    (split_unit "take"); a SEED mirror shares its original's take.
The clips of the ParaHome performers of the evaluation clips are always in test.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fulldexart import paths

from .tiers import TIER_ORDER, WRIST_UNTRUSTED, group_of, tier_of

SPLITS = ("train", "val", "test")
TOL = 0.03          # max deviation from the hour target of val and test for a subject-level split
COLUMNS = ["uid", "group", "tier", "wrist_trusted", "split", "split_unit"]


def evaluation_performers() -> set[str]:
    """ParaHome performers of the evaluation clips (data/parahome/evaluation_clips.json, clip id <sequence>_...)."""
    from fulldexart.evaluation.parahome import clips, dataset
    seqs = {c.split("_")[0] for ids in clips.evaluation_clip_ids().values() for c in ids}
    return {dataset.performers()[s] for s in seqs}


def hold_out_evaluation(clips: pd.DataFrame, split: pd.Series) -> pd.Series:
    """`split` (indexed like `clips`) with every clip of the ParaHome evaluation performers in test."""
    held = (clips.source == "parahome") & clips.subject.isin(evaluation_performers())
    return split.where(~held.values, "test")


def assign(units: pd.Series, target: dict, rng: np.random.Generator) -> dict:
    """units: hours per unit -> {unit: split}, greedy fill towards the hour targets."""
    order = list(units.index)
    rng.shuffle(order)
    order.sort(key=lambda u: -units[u])              # big units first, ties in random order
    total = units.sum()
    got = {s: 0.0 for s in SPLITS}
    out = {}
    # val and test get at least one unit when there are enough
    for s in ("test", "val"):
        if len(order) - len(out) >= 3:
            small = [u for u in reversed(order) if u not in out][0]
            out[small] = s
            got[s] += units[small]
    for u in order:
        if u in out:
            continue
        s = max(SPLITS, key=lambda k: target[k] * total - got[k])
        out[u] = s
        got[s] += units[u]
    return out


def converted_duration(path: str) -> float:
    """Duration (s) of the valid frames of a converted clip; nan when the clip does not exist."""
    if not os.path.exists(path):
        return float("nan")
    with np.load(path) as z:
        valid, fps, T = z["valid"], float(z["fps"]), len(z["transl"])
    n = int(valid.sum()) if valid.sum() > 1 else T
    return (n - 1) / fps if n > 1 else 0.0


def _groups(clips: pd.DataFrame) -> pd.DataFrame:
    c = clips[["uid", "source", "clip_id", "subject", "mirror_of"]].copy()
    c["group"] = [group_of(s, cid) for s, cid in zip(c.source, c.clip_id)]
    c["tier"] = c.group.map(tier_of)
    c["wrist_trusted"] = ~c.group.isin(WRIST_UNTRUSTED)
    return c


def draw(clips: pd.DataFrame, converted_s, val: float = 0.05, test: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """A new split of the clips of the training tiers in the manifest `clips`; converted_s: converted duration (s) per
    manifest row (NaN: not converted)."""
    target = {"train": 1 - val - test, "val": val, "test": test}
    c = _groups(clips)
    c["h"] = np.asarray(converted_s, np.float64)
    c = c[c.tier.isin(TIER_ORDER)]
    # take = the clip without the SEED mirror suffix, so that a take and its mirror stay together
    c["take"] = c.mirror_of.fillna(c.clip_id).astype(str)
    c["h"] = c.h.fillna(0) / 3600
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=c.index)
    unit_kind = pd.Series("subject", index=c.index)
    for g, d in c.groupby("group"):
        subj = d.subject.fillna("?").astype(str)
        ok = False
        if subj.nunique() >= 3:
            hrs = d.groupby(subj).h.sum() + 1e-6
            m = assign(hrs, target, rng)
            sp = subj.map(m)
            got = d.h.groupby(sp.values).sum() / max(d.h.sum(), 1e-9)
            # subject-disjoint only within TOL of the targets (a few large subjects cannot be balanced)
            ok = all(abs(got.get(k, 0.0) - target[k]) <= TOL for k in ("val", "test"))
            if ok:
                split[d.index] = sp.values
        if not ok:
            hrs = d.groupby("take").h.sum() + 1e-6
            m = assign(hrs, target, rng)
            split[d.index] = d["take"].map(m).values
            unit_kind[d.index] = "take"
    c["split"] = hold_out_evaluation(c, split)
    c["split_unit"] = unit_kind
    return c[COLUMNS].reset_index(drop=True)


def shipped(clips: pd.DataFrame) -> pd.DataFrame:
    """The split of data/motion_corpus/splits.parquet for the manifest `clips`, in manifest order (clips it does not list
    are in no split)."""
    s = pd.read_parquet(paths.get("motion_corpus_split")).drop(columns="source")
    c = clips[["uid", "source", "subject"]].merge(s, on="uid", how="inner")
    c["split"] = hold_out_evaluation(c, c["split"])
    return c[COLUMNS].reset_index(drop=True)


def report(table: pd.DataFrame, converted_s: pd.Series) -> str:
    """Converted hours per tier and split; converted_s: converted duration (s) by uid."""
    t = table.assign(h=table.uid.map(converted_s) / 3600)
    t = t[t.h.notna()]
    return t.pivot_table(index="tier", columns="split", values="h", aggfunc="sum").fillna(0).round(1).to_string()
