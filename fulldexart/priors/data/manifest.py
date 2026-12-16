"""Manifest of the corpus (manifest/clips.parquet): one row per take of the datasets, sources in alphabetical order,
each in its reader's order; uid = "<source>:<clip_id>"."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .sources import SOURCES, get

NUMERIC = ("fps_src", "n_frames_src", "duration_s", "height_m", "weight_kg", "age")
TEXT = ("gender", "subject", "cat1", "cat2", "cat3", "text", "extra", "mirror_of", "hand_quality", "quality_flags",
        "dataset")


def _index(name: str):
    return name, get(name).index()


def source_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in TEXT:
        if c in df:
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and v != v) else str(v))
    return df


def build(sources=SOURCES) -> pd.DataFrame:
    """The manifest table of `sources`; the datasets are indexed in parallel, one process each."""
    names = [s for s in SOURCES if s in sources]
    with ProcessPoolExecutor(len(names)) as ex:
        rows = dict(ex.map(_index, names))
    for name in names:
        print(f"{name:10s} {len(rows[name]):7d} takes", flush=True)
    allc = pd.concat([source_table(rows[s]) for s in names if rows[s]], ignore_index=True)
    allc["uid"] = allc["source"] + ":" + allc["clip_id"].astype(str)
    return allc
