"""The mass of an object's moving part, from the masses annotated for its parts.

Artiverse gives a mass per part: mass_physics_v1.2.json holds curated values, mass.json uncurated ones. A curated mass is used
as it is. An uncurated one is compared with the curated parts of the same category and label (data/part_mass): inside their range
it is kept, up to ten times outside it is clamped to the range, and beyond that, or when it is missing, the mass is estimated
(part_estimate)."""

from __future__ import annotations
import json
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
from fulldexart import paths
from fulldexart.scene import config

MAX_DENSITY = 8000.0  # kg/m3: a part heavier than its convex hull filled with steel is not plausible


@lru_cache(maxsize=4)
def _table(name: str) -> dict:
    return json.loads((Path(paths.get("part_mass_bands")) / name).read_text(encoding="utf-8"))


def _bands() -> dict:
    return _table("curated_mass_bands.json")


def curated_band(category, label):
    """(range of the curated masses, its name) for a part label: of the category when it has at least five curated parts, else of
    the label in all categories, else (None, None). A range has n, p5, median, p95, lo and hi (kg)."""
    label = str(label or "").strip().lower()
    if not label:
        return (None, None)
    band = _bands()["by_category"].get(f"{category}/{label}")
    if band:
        return (band, f"{category}/{label}")
    band = _bands()["by_label"].get(label)
    return (band, f"*/{label}") if band else (None, None)


def similar_band(category, label):
    """The range of a label that shares a word with this one (its last word first), the category's own before all categories,
    with the most curated parts."""
    words = [w for w in str(label or "").lower().split("_") if w]
    if not words:
        return (None, None)
    for wanted in ([words[-1]], words):
        for own in (True, False):
            best = None
            for key, band in _bands()["by_category" if own else "by_label"].items():
                (cat, name) = key.split("/", 1) if own else (category, key)
                if cat == category and any(w in name.split("_") for w in wanted) and (best is None or band["n"] > best[0]["n"]):
                    best = (band, f"{key if own else '*/' + key} (~{label})")
            if best:
                return best
    return (None, None)


def _scenario(episode_dir) -> dict:
    f = Path(episode_dir) / "scenario.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def object_folder(episode_dir):
    """The folder of the episode's object in its collection, or None."""
    s = _scenario(episode_dir)
    (category, source, model) = (s.get("object_class"), s.get("asset_source"), s.get("model_id"))
    if category and source and model:
        d = config.asset_dir(config.asset_collection(episode_dir), str(category), str(source), str(model))
        if d.exists():
            return d
    return None


def part_masses(episode_dir):
    """({part: dict(mass_kg, range_kg, confidence, label)}, source): the masses stored in the episode (stage3/part_mass.json), else
    the object's curated file, else its uncurated one; (None, reason) without any."""
    stored = Path(episode_dir) / "stage3/part_mass.json"
    if stored.exists():
        d = json.loads(stored.read_text(encoding="utf-8"))
        return ({int(k): v for (k, v) in (d.get("parts") or {}).items()}, str(d.get("source") or stored))
    folder = object_folder(episode_dir)
    if folder is None:
        return (None, "the object folder was not found")
    f = folder / "mass_physics_v1.2.json"
    if f.exists():
        parts = json.loads(f.read_text(encoding="utf-8")).get("parts") or {}
        return (
            {
                int(k): dict(
                    mass_kg=float(v["mass_kg"]),
                    range_kg=v.get("mass_range_kg"),
                    confidence=v.get("confidence"),
                    label=v.get("label"),
                )
                for (k, v) in parts.items()
                if isinstance(v, dict) and v.get("mass_kg") is not None
            },
            str(f),
        )
    f = folder / "mass.json"
    if f.exists():
        return ({int(k): dict(mass_kg=float(v)) for (k, v) in json.loads(f.read_text(encoding="utf-8")).items()}, str(f))
    return (None, f"no part masses in {folder}")


def hull_volume_m3(points):
    """The volume of the convex hull of the points (0 when they are flat)."""
    from scipy.spatial import ConvexHull

    try:
        return float(ConvexHull(np.asarray(points, float).reshape(-1, 3)).volume)
    except Exception:
        return 0.0


@lru_cache(maxsize=64)
def _labels(episode_dir: str) -> dict:
    labels = {}
    folder = object_folder(episode_dir)
    if folder is not None and (folder / "part_names.json").exists():
        for k, v in (json.loads((folder / "part_names.json").read_text(encoding="utf-8")).get("by_pid") or {}).items():
            for level in ("fine_segmentation", "fin_segmentation", "segmentation"):
                if isinstance(v.get(level), dict) and v[level].get("label"):
                    labels[int(k)] = str(v[level]["label"]).strip().lower()
                    break
    if folder is not None and (folder / "mass_physics_v1.2.json").exists():
        for k, v in (json.loads((folder / "mass_physics_v1.2.json").read_text(encoding="utf-8")).get("parts") or {}).items():
            if isinstance(v, dict) and v.get("label"):
                labels.setdefault(int(k), str(v["label"]).strip().lower())
    s = _scenario(episode_dir)
    if s.get("actuated_pid") is not None and s.get("interaction_semantic_part"):
        labels.setdefault(int(s["actuated_pid"]), str(s["interaction_semantic_part"]).strip().lower())
    return labels


def part_labels(episode_dir) -> dict:
    """{part: label}: from the object's part names (the finer label first), its mass file, and the part the episode moves."""
    return _labels(str(episode_dir))


def part_box_area(episode_dir, part):
    """The surface area of the part's bounding box in the object frame (m2), or None."""
    f = Path(episode_dir) / "stage3/articulated_object_parts.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=True) as z:
        for p, v in zip(z["pids"], z["vertices"]):
            if int(p) == int(part):
                (a, b, c) = np.sort(np.ptp(np.asarray(v, float), axis=0))
                return float(2 * (a * b + b * c + c * a))
    return None


def part_estimate(episode_dir, part, band, scope, label):
    """(kg, how) for a part without a usable mass.

    Two estimates: the median of the curated range, and the label's median mass per box area times the part's box area, kept within
    the range. With a range of the category itself, their geometric mean; with one of another category or label, the second alone;
    without an area, the median."""
    name = scope.split("/", 1)[1].split(" ")[0] if "~" in scope else str(label or "").strip().lower()
    areal = _table("curated_mass_bands.json")["areal_by_label"].get(name)
    area = part_box_area(episode_dir, part)
    median = float(band["median"])
    if not (areal and area):
        return (median, f"median of {scope} ({band['n']} parts)")
    by_area = min(max(float(areal["median"]) * area, float(band["lo"])), float(band["hi"]))
    if scope.startswith("*/") or "~" in scope:
        return (by_area, f"{float(areal['median']):.3g} kg/m2 x {area:.3g} m2 within {scope} ({band['n']} parts)")
    return (
        math.sqrt(median * by_area),
        f"mean of the median {median:.3g} and {float(areal['median']):.3g} kg/m2 x {area:.3g} m2 = {by_area:.3g}, {scope} ({band['n']} parts)",
    )


def part_mass(episode_dir, part, masses, curated):
    """(kg or None, how) of one part, by the rule of the module."""
    label = part_labels(episode_dir).get(int(part))
    category = _scenario(episode_dir).get("object_class")
    (band, scope) = curated_band(category, label)
    if band is None:
        (band, scope) = similar_band(category, label)
    v = masses.get(int(part)) if masses else None
    if v is not None and curated:
        return (float(v["mass_kg"]), "curated")
    if v is None:
        if band is None:
            return (None, f"no mass, and no curated parts like {label!r}")
        (kg, how) = part_estimate(episode_dir, part, band, scope, label)
        return (kg, f"no mass: {how}")
    kg = float(v["mass_kg"])
    if band is None:
        return (kg, "annotated")
    (lo, hi) = (float(band["lo"]), float(band["hi"]))
    if lo <= kg <= hi:
        return (kg, f"annotated, within {scope}")
    if lo / 10.0 <= kg <= 10.0 * hi:
        return (min(max(kg, lo), hi), f"annotated {kg:.4g}, clamped to {scope} [{lo:.3g}, {hi:.3g}]")
    (estimate, how) = part_estimate(episode_dir, part, band, scope, label)
    return (estimate, f"annotated {kg:.4g} is far outside {scope}: {how}")


def moving_part_mass(episode_dir, parts, V=None):
    """(kg, info): the summed mass of the moving parts; (None, info) when a part has none. With the parts' vertices `V` (m), a mass
    beyond MAX_DENSITY times their convex hull is rejected (info['implausible'])."""
    (masses, source) = part_masses(episode_dir)
    parts = sorted(int(p) for p in parts)
    curated = "mass_physics_v1.2" in str(source) or (
        bool(masses) and all(v.get("confidence") is not None for v in masses.values())
    )
    (by, how) = ({}, {})
    for p in parts:
        (kg, why) = part_mass(episode_dir, p, masses or {}, curated and p in (masses or {}))
        how[str(p)] = why
        if kg is None:
            return (None, dict(source=source, missing_pids=[p], how=how))
        by[str(p)] = kg
    total = float(sum(by.values()))
    info = dict(source=source, by_pid=by, how=how, labels={str(p): part_labels(episode_dir).get(p) for p in parts})
    if V is not None:
        hull = hull_volume_m3(V)
        info["hull_l"] = round(hull * 1000.0, 3)
        if hull > 0 and total > MAX_DENSITY * hull:
            info["implausible"] = f"{total:.4g} kg in a hull of {hull * 1000.0:.3g} L (more than {MAX_DENSITY:.0f} kg/m3)"
            return (None, info)
    return (total, info)
