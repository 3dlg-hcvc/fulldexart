"""Locations of everything outside the repository (configs/paths.yaml).

The environment variable named in brackets in an entry's comment takes precedence over the entry's value. Relative paths are
resolved against the repository root.
"""
import functools
import os
import re

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(REPO, "configs", "paths.yaml")
_ENTRY = re.compile(r"^\s*([A-Za-z_]\w*)\s*:.*#\s*\[(\w+)\]")


@functools.lru_cache(maxsize=1)
def _entries():
    with open(FILE, encoding="utf-8") as f:
        text = f.read()
    values = yaml.safe_load(text) or {}
    env = {m.group(1): m.group(2) for m in map(_ENTRY.match, text.splitlines()) if m}
    return values, env


def get(key):
    """the location configured for `key`; raises KeyError naming the entry and its environment variable when it is not set."""
    values, env = _entries()
    if key not in values:
        raise KeyError(f"'{key}' is not an entry of configs/paths.yaml")
    var = env.get(key)
    value = (os.environ.get(var) if var else None) or values.get(key)
    if not value:
        raise KeyError(f"set '{key}' in configs/paths.yaml" + (f" or the environment variable {var}" if var else ""))
    value = os.path.expanduser(str(value))
    return value if os.path.isabs(value) else os.path.join(REPO, value)
