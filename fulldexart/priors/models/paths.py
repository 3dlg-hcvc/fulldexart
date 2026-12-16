"""Model files the priors read: the SMPL-X body model and the learned weights (configs/paths.yaml)."""
from pathlib import Path

from fulldexart import paths


def smplx_file(gender="neutral"):
    """The SMPL-X model file of a gender ("neutral", "male" or "female")."""
    return Path(paths.get("smplx_models")) / f"SMPLX_{gender.upper()}.npz"


def weights_file(name):
    """A learned weight file of the priors, by its path under the weights folder."""
    return Path(paths.get("weights")) / name
