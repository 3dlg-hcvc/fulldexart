"""The motion corpus the priors train on (configs/paths.yaml `motion_corpus`; scripts/build_motion_corpus.py).

  <motion_corpus>/clips/<source>/<clip_id>.npz   one SMPL-X clip (fulldexart.priors.models.format)
  <motion_corpus>/qc/<source>/<clip_id>.npz      per-frame QC masks: keep (pose-prior frames), keep_motion (motion runs)
  <motion_corpus>/manifest/clips.parquet         one row per clip, uid = <source>:<clip_id>; the row order sets the order
                                                 of the training arrays
  <motion_corpus>/manifest/splits.parquet        source group and train / val / test split of each clip
  <motion_corpus>/manifest/qc.parquet            QC decision of each clip: keep, partial, drop or error
"""
from __future__ import annotations

import os

import pandas as pd

from fulldexart.priors.data.tiers import TIER_ORDER, WRIST_UNTRUSTED, tier_of


def clip_file(root, source, clip_id):
    """the clip file of `source`:`clip_id` in the corpus at `root` (clip ids may contain '/')."""
    return os.path.join(root, "clips", source, f"{clip_id}.npz")


def qc_file(root, source, clip_id):
    """the QC mask file of `source`:`clip_id` in the corpus at `root`."""
    return os.path.join(root, "qc", source, f"{clip_id}.npz")


def manifest(root, columns=None):
    """manifest/clips.parquet of the corpus at `root`."""
    return pd.read_parquet(os.path.join(root, "manifest", "clips.parquet"), columns=columns)


def training_clips(root, splits=None):
    """the clips the priors train on, in manifest order, with uid, source, clip_id, subject, group, split, wrist_trusted.

    A clip is used when its group is in a training tier (the nested tiers A, A+, B, C: the priors train on tier C, which
    holds all four), it is not a mirrored take (mirroring is a training-time augmentation), its QC decision is keep or
    partial (clips without a decision are not used) and its SMPL-X clip file exists. `splits`: the split table (uid,
    group, split; default: the corpus's manifest/splits.parquet). A missing subject reads as "—"."""
    c = manifest(root, ["uid", "source", "clip_id", "subject", "is_mirror"])
    s = pd.read_parquet(splits or os.path.join(root, "manifest", "splits.parquet"), columns=["uid", "group", "split"])
    q = pd.read_parquet(os.path.join(root, "manifest", "qc.parquet"), columns=["uid", "qc_decision"])
    c = c.merge(s, on="uid", how="left").merge(q, on="uid", how="left")
    for k in ("subject", "group", "split"):
        c[k] = c[k].fillna("—").astype(str)
    use = (c.group.map(tier_of).isin(TIER_ORDER) & ~c.is_mirror.fillna(False).astype(bool)
           & ~c.qc_decision.fillna("unchecked").isin(["drop", "error", "unchecked"]))
    c = c[use]
    c = c[[os.path.exists(clip_file(root, s_, k)) for s_, k in zip(c.source, c.clip_id)]]
    c = c.assign(wrist_trusted=~c.group.isin(WRIST_UNTRUSTED))
    return c[["uid", "source", "clip_id", "subject", "group", "split", "wrist_trusted"]].reset_index(drop=True)
