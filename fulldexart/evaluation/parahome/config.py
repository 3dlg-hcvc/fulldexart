"""Settings of the ParaHome evaluation (configs/evaluation.yaml) and the locations of its external data (configs/paths.yaml)."""
import json
import os

import yaml

from ... import paths

REPO = paths.REPO


def settings():
    with open(os.path.join(REPO, "configs", "evaluation.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def location(key):
    """an entry of configs/paths.yaml: parahome, parahome_digital_twins, smplx_models, mano_models, mano_smplx_vertex_ids,
    superdex_python, outputs."""
    return paths.get(key)


def data_file(rel):
    """a JSON file of the repository (path relative to the repository root, as evaluation.yaml gives it)."""
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return json.load(f)


def smplx_file(gender):
    return os.path.join(location("smplx_models"), f"SMPLX_{str(gender).upper()}.npz")


def mano_file(side):
    return os.path.join(location("mano_models"), "MANO_RIGHT.pkl" if side == "R" else "MANO_LEFT.pkl")
