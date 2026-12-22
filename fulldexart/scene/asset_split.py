"""The objects a collection may use: those of its split (train, val and test lists)."""

import json
from fulldexart.scene import config


def allowed_assets(category, assets):
    """{(source, model id)} of a category in the collection's split (a configs/paths.yaml entry)."""
    return split_by_category(assets).get(category, set())


def split_by_category(assets):
    """Read and validate the split once for a multi-category lookup."""
    path = config.split_path(assets)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected named split lists")
    allowed = {}
    for split, entries in data.items():
        if not isinstance(entries, list):
            raise ValueError(f"{path}: split {split} must contain a list")
        for entry in entries:
            if not isinstance(entry, str) or "/" not in entry:
                raise ValueError(f"{path}: invalid asset identity {entry!r}")
            (cat, identity) = entry.split("/", 1)
            if "-" not in identity:
                raise ValueError(f"{path}: invalid source/model identity {entry!r}")
            (source, model) = identity.split("-", 1)
            if not source or not model or "/" in identity:
                raise ValueError(f"{path}: invalid asset identity {entry!r}")
            allowed.setdefault(cat, set()).add((source, model))
    return allowed


def require_allowed_asset(category, source, model, *, assets):
    """Raise a ValueError unless the object is in the collection's split."""
    if (source, model) not in allowed_assets(category, assets):
        raise ValueError(f"object {category}/{source}-{model} is not in the split {config.split_path(assets)}")
