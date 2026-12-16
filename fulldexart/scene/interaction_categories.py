"""Object categories that share interaction schemas.

A group (furniture) serves every category in it with one schema file. A component is an object that others mount: a sink cabinet
carries a faucet, whose switch and spout take the faucet's schemas while its doors keep the furniture's. The members are listed in
category_groups.json beside the interaction schemas."""

import json
from functools import lru_cache
from pathlib import Path
from fulldexart import paths


@lru_cache(maxsize=4)
def _read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _groups(kind: str) -> dict:
    return _read(str(Path(paths.get("interaction_schemas")) / "category_groups.json"))[kind]


def is_group(category: str) -> bool:
    """Whether the name stands for a group of categories."""
    return category in _groups("groups")


def members(category: str) -> tuple:
    """The object categories that a schema category covers (itself when it is neither a group nor a component)."""
    for kind in ("components", "groups"):
        if category in _groups(kind):
            return tuple(_groups(kind)[category]["members"])
    return (category,)


def component_parts(component: str, category: str):
    """The part labels of `category` that belong to the component; None for the component itself (all of them)."""
    return None if category == component else tuple(_groups("components")[component]["parts"])
