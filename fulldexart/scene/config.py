"""Locations the scene stages share: the object collections, an episode's stance atlas and the output root.

An object collection is a configs/paths.yaml entry whose folder holds the objects in the Artiverse layout
(meshes_processed/<category>/<source>/<model id>/) and, for any collection other than the Artiverse, its split.json. An
episode names its collection in episode_identity.json (`asset_root`); episodes without one use the Artiverse.
"""

import json
from pathlib import Path

from fulldexart import paths


def asset_collection(episode_dir) -> str:
    """The paths.yaml entry of the object collection an episode uses."""
    path = Path(episode_dir) / "episode_identity.json"
    identity = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return identity.get("asset_root") or "artiverse"


def meshes_root(assets: str) -> Path:
    """The object folders of a collection: <category>/<source>/<model id>/."""
    return Path(paths.get(assets)) / "meshes_processed"


def asset_dir(assets: str, category: str, source: str, model_id: str) -> Path:
    """The folder of one object of a collection."""
    return meshes_root(assets) / category / source / model_id


def split_path(assets: str) -> Path:
    """The split of a collection (train / val / test lists of <category>/<source>-<model id>)."""
    return Path(paths.get("artiverse_split")) if assets == "artiverse" else Path(paths.get(assets)) / "split.json"


def stance_atlas_path(episode_dir) -> Path:
    """The episode's stance atlas, written by the stance planning stage."""
    return Path(episode_dir) / "stage3" / "on_demand" / "stance_atlas.json"


def output_root() -> Path:
    """The output root (configs/paths.yaml `outputs`)."""
    return Path(paths.get("outputs"))
