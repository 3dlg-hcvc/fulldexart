"""Stances of the stance atlas that the scene allows, and the change between the episode's frame and the solver's."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def accepted_atlas_seeds(episode: Path) -> tuple[list[dict], Path]:
    from fulldexart.scene.config import stance_atlas_path

    path = stance_atlas_path(episode)
    payload = json.loads(path.read_text(encoding="utf-8"))
    from fulldexart.scene.circle_radius import CIRCLE_FACING_CONTRACT
    from fulldexart.body_motion.body_clearance import SEED_FILTER_CONTRACT

    if (payload.get("seed_contract") or {}).get("facing") != CIRCLE_FACING_CONTRACT or any(
        ((row.get("filter") or {}).get("policy") != SEED_FILTER_CONTRACT for row in payload.get("seeds", []))
    ):
        raise RuntimeError("the stance atlas was made with other settings: build it again")
    filtered = episode / "stage1/filtered_scene/filter_report.json"
    if filtered.exists():
        current = json.loads(filtered.read_text(encoding="utf-8")).get("signature")
        if (payload.get("scene_filter") or {}).get("signature") != current:
            raise RuntimeError("the stance atlas is older than the scene: build it again")
    seeds = [row for row in payload.get("seeds") or [] if bool((row.get("filter") or {}).get("accepted"))]
    if not seeds:
        raise RuntimeError("no stance of the atlas is clear of the scene")
    return (seeds, path)


def _to_solver(case: dict, points_zup: np.ndarray) -> np.ndarray:
    from fulldexart.scene.episode_frame import points_to_solver

    return points_to_solver(case["episode_dir"], points_zup)


def _from_solver(case: dict, points_yup: np.ndarray) -> np.ndarray:
    from fulldexart.scene.episode_frame import load_room_frame

    ((cx, cy), floor) = load_room_frame(case["approach_params"])
    points = np.asarray(points_yup, np.float64)
    return np.stack([points[..., 0] + cx, -points[..., 2] + cy, points[..., 1] + floor], axis=-1)


def _vector_to_solver(case: dict, vectors_zup: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors_zup, np.float64)
    return np.stack([vectors[..., 0], vectors[..., 2], -vectors[..., 1]], axis=-1)


def hand_follows_fit(episode) -> bool:
    scenario = json.loads((Path(episode) / "scenario.json").read_text(encoding="utf-8"))
    return (scenario.get("hand_resolution") or {}).get("hand") == "rule"
