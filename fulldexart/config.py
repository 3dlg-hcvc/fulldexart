"""Pipeline configuration.

The settings live in configs/pipeline/<section>.yaml, one file per part of the pipeline (e.g. grasp_synthesis.yaml); the file
name is the top-level key. Any setting can be overridden from the command line as `section.key=value` (the value is read as YAML).
"""
import glob
import os

import yaml

from .paths import REPO

CONFIG_DIR = os.path.join(REPO, "configs", "pipeline")


class Config(dict):
    """A nested dictionary with attribute access (cfg.grasp_synthesis.selection.attempts)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def get_path(self, dotted, default=None):
        node = self
        for k in dotted.split("."):
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node


def _wrap(x):
    if isinstance(x, dict):
        return Config({k: _wrap(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_wrap(v) for v in x]
    return x


def load(overrides=(), config_dir=CONFIG_DIR):
    """All sections merged, then `section.key=value` overrides applied in order."""
    tree = {}
    for f in sorted(glob.glob(os.path.join(config_dir, "*.yaml"))):
        with open(f, encoding="utf-8") as fh:
            tree[os.path.splitext(os.path.basename(f))[0]] = yaml.safe_load(fh) or {}
    for item in overrides:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"override '{item}' is not of the form section.key=value")
        node = tree
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        if parts[-1] not in node:
            raise KeyError(f"unknown setting '{key}'")
        node[parts[-1]] = yaml.safe_load(value)
    cfg = _wrap(tree)
    object.__setattr__(cfg, "overrides", list(overrides))          # for the processes started with this configuration (--config)
    return cfg
