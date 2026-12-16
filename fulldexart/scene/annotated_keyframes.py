"""Annotated keyframes of egocentric recordings: where people grasp objects, and how the grasping hand is oriented.

<annotations>/keyframes.json (the `annotations` entry of configs/paths.yaml) lists one entry per annotated hand:

  keyframe          index under which the interaction schemas cite the keyframe (source_observations)
  grasp_template    the grasp the hand makes
  hand, frame       the hand and its frame; n_involved is the number of hands on the object
  object_label      the annotated object name
  object_categories the object categories the annotation is about: its own, and those its object name or action text names
  part, action      the part grasped, and what the hand does with it (open, close, press) when the annotation says so
  hand_frame        the orientation of the hand relative to gravity and the viewing direction, as the axes of a right hand
                    (columns: lateral, palm normal, finger direction); null when the hand could not be measured

A grasp placed from a keyframe starts in that orientation.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from fulldexart import paths


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, list[dict]]:
    by_template: dict[str, list[dict]] = {}
    for entry in json.loads(Path(path).read_text(encoding="utf-8"))["keyframes"]:
        by_template.setdefault(entry["grasp_template"], []).append(entry)
    return by_template


def select_keyframe(
    grasp_template: str,
    object_category: str | None,
    action: str | None,
    semantic_part: str | None = None,
    *,
    source_observations: list | None = None,
    cited_only: bool = False,
    any_object: bool = False,
) -> dict | None:
    """The keyframe a grasp template is placed from, or None.

    Among the keyframes cited in `source_observations` (or all keyframes of the template when none are cited, unless
    `cited_only`), the ones that show `semantic_part` of an object of `object_category` (not required of cited keyframes
    when `any_object`) and, without citations, the `action`; a hand on its own before two hands, a right hand before a left
    one, then the earliest frame.
    """
    if cited_only and not source_observations:
        return None
    rows = _load(str(Path(paths.get("annotations")) / "keyframes.json")).get(grasp_template, [])
    if source_observations:
        cited = {o.get("keyframe") for o in source_observations}
        rows = [r for r in rows if r["keyframe"] in cited]
    match_object = not (any_object and source_observations)
    if semantic_part and match_object:
        part = semantic_part.split("/")[-1]
        rows = [r for r in rows if (r["part"] or "") == part]
    if object_category and match_object:
        rows = [r for r in rows if object_category in r["object_categories"]]
    if action and not source_observations:
        rows = [r for r in rows if r["action"] == action]
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: (r["n_involved"] > 1, r["hand"] != "right", r["frame"]))
    return dict(rows[0])


def orientation(keyframe: dict | None) -> np.ndarray | None:
    """The hand orientation of a keyframe (3x3, columns lateral, palm normal, finger direction), or None."""
    if not keyframe or keyframe.get("hand_frame") is None:
        return None
    return np.asarray(keyframe["hand_frame"], float)
