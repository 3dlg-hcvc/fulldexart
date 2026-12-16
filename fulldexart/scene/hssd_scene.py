"""Labels of the models in HSSD scenes (semantics/objects.csv of the HSSD habitat release, paths.yaml `hssd`)."""

from __future__ import annotations
import csv
from functools import lru_cache
from pathlib import Path
import re
from fulldexart import paths


@lru_cache(maxsize=1)
def fp_object_metadata() -> dict:
    """{model id: its row of objects.csv}."""
    with open(Path(paths.get("hssd")) / "semantics/objects.csv", newline="", encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def animate_model_reason(model_id) -> str | None:
    """The label that makes a model a person or an animal, or None."""
    row = fp_object_metadata().get(model_id) or {}
    if row.get("main_category") in ("person", "animal"):
        return row["main_category"]
    if row.get("super_category") == "animate_object":
        return "animate_object"
    tags = {t.strip().lower() for t in row.get("floorplanner-category-tags", "").split(",")}
    return "floorplanner_people_animals" if tags & {"people", "animals", "people & animals"} else None


def _camel(text) -> str:
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[\s_\-/]+", str(text or "").strip()) if p) or "Object"


def factory_type_for(model_id, object_type, name=None) -> str:
    """The object type of a scene's metadata (<Category>Factory): from the model's label, else from the first words of its name."""
    if object_type in ("door", "window"):
        return f"{_camel(object_type)}Factory"
    row = fp_object_metadata().get(model_id) or {}
    label = row.get("main_category") or row.get("super_category")
    if not label and name:
        label = " ".join(str(name).replace(",", " ").split()[:3])
    return f"{_camel(label or 'object')}Factory"
